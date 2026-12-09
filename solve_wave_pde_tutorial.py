"""
Wave-Layer PDE Finetuning Tutorial (Option A — Custom Self-Contained Script)
============================================================================

This single script demonstrates how to finetune a pretrained Poseidon-T
(scOT architecture) foundation model on the Wave-Layer acoustic wave
equation PDE dataset, using a simple hand-written PyTorch training loop.

It does NOT use W&B, accelerate, or the scOT Trainer class — only:
  - scOT model architecture (ScOT) + dataset loaders (get_dataset)
  - Standard PyTorch training loop
  - matplotlib for visualization

Usage:
    E:\\poseidon_env\\Scripts\\python.exe solve_wave_pde_tutorial.py
"""

import os
os.environ["CURL_CA_BUNDLE"] = ""
os.environ["REQUESTS_CA_BUNDLE"] = ""
os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

import time, random, math
import numpy as np
import torch
import torch.nn as nn
import urllib3
from pathlib import Path

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

try:
    import requests
    _orig = requests.Session.request
    def _patched(self, *a, **k):
        k["verify"] = False
        return _orig(self, *a, **k)
    requests.Session.request = _patched
except ImportError:
    pass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scOT.model import ScOT, ScOTConfig, LayerNorm, ConditionalLayerNorm
from scOT.problems.base import get_dataset, BaseTimeDataset
from scOT.metrics import relative_lp_error

# === Config ===
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = str(SCRIPT_DIR / "data")
RESULTS_DIR = str(SCRIPT_DIR / "results")
CHECKPOINT_DIR = str(SCRIPT_DIR / "checkpoints")
MODEL_NAME = "camlab-ethz/Poseidon-T"
MODEL_MAP_T = {"num_heads":[3,6,12,24],"skip_connections":[2,2,2,0],
    "window_size":16,"patch_size":4,"mlp_ratio":4.0,"depths":[4,4,4,4],"embed_dim":48}
NUM_EPOCHS = 5
BATCH_SIZE = 8
LEARNING_RATE = 5e-5
LR_EMBEDDING_RECOVERY = 5e-4
LR_TIME_EMBEDDING = 5e-4
WEIGHT_DECAY = 1e-6
MAX_GRAD_NORM = 5.0
WARMUP_RATIO = 0.0
SEED = 0
DATASET_NAME = "wave.Layer"
NUM_TRAJECTORIES = 128
DATASET_REPO = "camlab-ethz/Wave-Layer"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)

# === Step 1: Download & Assemble Data ===
def download_and_assemble_data():
    print("=" * 70)
    print("[Step 1] Download & Assemble Wave-Layer Dataset")
    print("=" * 70)
    assembled = os.path.join(DATA_DIR, "Wave-Layer.nc")
    if os.path.exists(assembled):
        print(f"  Already exists: {assembled}"); return assembled
    os.makedirs(DATA_DIR, exist_ok=True)
    from netCDF4 import Dataset
    import subprocess
    base_url = f"https://huggingface.co/datasets/{DATASET_REPO}/resolve/main"
    dl_files = ["solution_0.nc", "solution_1.nc", "solution_2.nc", "c_0.nc"]
    for fname in dl_files:
        path = os.path.join(DATA_DIR, fname)
        # Check if file already exists and is valid
        if os.path.exists(path):
            try:
                with _h5py.File(path, "r") as f:
                    _ = list(f.keys())
                print(f"  {fname}: already downloaded")
                continue
            except:
                print(f"  {fname}: exists but invalid, re-downloading")
                os.remove(path)
        print(f"  Downloading {fname} via curl (resumable) ...")
        url = f"{base_url}/{fname}"
        subprocess.run(
            ["curl", "-L", "-k", "-C", "-", "-o", path, url],
            check=True
        )
    print("  Assembling .nc files via virtual datasets ...")
    import h5py as _h5py
    nc_files = sorted([f for f in os.listdir(DATA_DIR)
                       if f.endswith(".nc") and not f.startswith("c_") and f != "Wave-Layer.nc"])
    c_files = sorted([f for f in os.listdir(DATA_DIR)
                     if f.endswith(".nc") and f.startswith("c_")])
    with _h5py.File(os.path.join(DATA_DIR, nc_files[0]), "r") as f:
        s0 = f["solution"].shape
    per_file = s0[0]; num_samples = per_file * len(nc_files)
    num_times, x_size, y_size = s0[1], s0[2], s0[3]
    print(f"  Total: {num_samples} samples, {num_times} time steps, {x_size}x{y_size}")
    # Virtual dataset: creates pointers to source files (no data copy, avoids flushing issues)
    layout_sol = _h5py.VirtualLayout(shape=(num_samples, num_times, x_size, y_size), dtype=_h5py.h5t.NATIVE_FLOAT)
    offset = 0
    for nf in nc_files:
        src_path = os.path.abspath(os.path.join(DATA_DIR, nf))
        with _h5py.File(src_path, "r") as f:
            n = f["solution"].shape[0]
        vs = _h5py.VirtualSource(src_path, "solution", shape=(n, num_times, x_size, y_size))
        layout_sol[offset:offset+n] = vs
        offset += n
    with _h5py.File(os.path.join(DATA_DIR, c_files[0]), "r") as f:
        c_shape = f["c"].shape
    layout_c = _h5py.VirtualLayout(shape=c_shape, dtype=_h5py.h5t.NATIVE_FLOAT)
    src_path = os.path.abspath(os.path.join(DATA_DIR, c_files[0]))
    layout_c[:] = _h5py.VirtualSource(src_path, "c", shape=c_shape)
    with _h5py.File(assembled, "w", libver="latest") as out:
        out.create_virtual_dataset("solution", layout_sol, fillvalue=0.0)
        out.create_virtual_dataset("c", layout_c, fillvalue=0.0)
    print(f"  Saved: {assembled}")
    return assembled

# === Step 2: Load Pretrained Model ===
def load_model(dataset):
    print("\n" + "=" * 70)
    print("[Step 2] Load Pretrained Poseidon-T Model")
    print("=" * 70)
    res = dataset.resolution; ind = dataset.input_dim; outd = dataset.output_dim
    csl = dataset.channel_slice_list
    print(f"  Resolution: {res}x{res}, In/Out channels: {ind}/{outd}")
    cfg = ScOTConfig(image_size=res, patch_size=MODEL_MAP_T["patch_size"],
        num_channels=ind, num_out_channels=outd, embed_dim=MODEL_MAP_T["embed_dim"],
        depths=MODEL_MAP_T["depths"], num_heads=MODEL_MAP_T["num_heads"],
        skip_connections=MODEL_MAP_T["skip_connections"], window_size=MODEL_MAP_T["window_size"],
        mlp_ratio=MODEL_MAP_T["mlp_ratio"], qkv_bias=True, hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0, drop_path_rate=0.0, hidden_act="gelu",
        use_absolute_embeddings=False, initializer_range=0.02, layer_norm_eps=1e-5,
        p=1, channel_slice_list_normalized_loss=None, residual_model="convnext",
        use_conditioning=True, learn_residual=False)
    print(f"  Loading: {MODEL_NAME}")
    model = ScOT.from_pretrained(MODEL_NAME, config=cfg, ignore_mismatched_sizes=True)
    model.to(DEVICE)
    np_total = sum(p.numel() for p in model.parameters())
    np_no_embed = sum(p.numel() for n,p in model.named_parameters() if "embeddings" not in n and "patch_recovery" not in n)
    print(f"  Params: {np_total:,} ({np_total/1e6:.2f}M), excl embed: {np_no_embed:,} ({np_no_embed/1e6:.2f}M)")
    return model

# === Step 3: Build Optimizer ===
def get_parameter_names(model, forbidden_layers):
    result = []
    for name, module in model.named_modules():
        if module.__class__ in forbidden_layers: continue
        for pn, _ in module.named_parameters(recurse=False):
            result.append(f"{name}.{pn}" if name else pn)
    return result

def build_optimizer(model):
    print("\n" + "=" * 70)
    print("[Step 3] Build Optimizer (Parameter-Group-Aware)")
    print("=" * 70)
    ALL_LN = [torch.nn.LayerNorm, LayerNorm, ConditionalLayerNorm]
    decay_params = get_parameter_names(model, ALL_LN)
    decay_params = [n for n in decay_params if "bias" not in n]
    time_emb_params = []
    for name, module in model.named_modules():
        if isinstance(module, ConditionalLayerNorm):
            for pn, _ in module.named_parameters(recurse=False):
                time_emb_params.append(f"{name}.{pn}" if name else pn)
    groups = {"standard":[], "no_weight_decay":[], "embeddings":[], "time_embedding":[]}
    for n, p in model.named_parameters():
        if not p.requires_grad: continue
        if "embeddings" in n or "patch_recovery" in n: groups["embeddings"].append(p)
        elif n in decay_params: groups["standard"].append(p)
        elif n in time_emb_params: groups["time_embedding"].append(p)
        else: groups["no_weight_decay"].append(p)
    for gn in ["standard","no_weight_decay","embeddings","time_embedding"]:
        n = sum(p.numel() for p in groups[gn])
        print(f"  {gn}: {len(groups[gn])} tensors, {n:,} params")
    opt_params = [
        {"params": groups["standard"], "weight_decay": WEIGHT_DECAY, "lr": LEARNING_RATE},
        {"params": groups["no_weight_decay"], "weight_decay": 0.0, "lr": LEARNING_RATE},
        {"params": groups["embeddings"], "lr": LR_EMBEDDING_RECOVERY, "weight_decay": WEIGHT_DECAY},
        {"params": groups["time_embedding"], "lr": LR_TIME_EMBEDDING, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(opt_params, betas=(0.9, 0.999), eps=1e-8)

def build_scheduler(optimizer, num_steps, warmup_ratio=0.0):
    nw = int(warmup_ratio * num_steps)
    from torch.optim.lr_scheduler import LambdaLR
    def lr_lambda(step):
        if step < nw: return float(step) / float(max(1, nw))
        progress = float(step - nw) / float(max(1, num_steps - nw))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
    return LambdaLR(optimizer, lr_lambda)

# === Step 4: Finetune (Custom Training Loop) ===
def finetune(model, train_ds, val_ds, optimizer, num_epochs):
    print("\n" + "=" * 70)
    print("[Step 4] Finetune (Custom PyTorch Training Loop)")
    print("=" * 70)
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=BATCH_SIZE,
        shuffle=True, num_workers=0, pin_memory=True, drop_last=True)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=BATCH_SIZE,
        shuffle=False, num_workers=0, pin_memory=True)
    num_steps = num_epochs * len(train_loader)
    scheduler = build_scheduler(optimizer, num_steps, WARMUP_RATIO)
    print(f"  Train: {len(train_ds)}, Val: {len(val_ds)}, Batches/epoch: {len(train_loader)}")
    print(f"  Epochs: {num_epochs}, Batch size: {BATCH_SIZE}, Device: {DEVICE}\n")
    best_val = float("inf"); best_sd = None
    for epoch in range(num_epochs):
        model.train()
        t_sum = 0.0; t_cnt = 0; t0 = time.time()
        for batch in train_loader:
            pv = batch["pixel_values"].to(DEVICE, non_blocking=True)
            lb = batch["labels"].to(DEVICE, non_blocking=True)
            tv = batch["time"].to(DEVICE, non_blocking=True)
            optimizer.zero_grad()
            out = model(pixel_values=pv, time=tv, labels=lb)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            optimizer.step(); scheduler.step()
            t_sum += out.loss.item(); t_cnt += 1
        avg_train = t_sum / max(1, t_cnt); elapsed = time.time() - t0
        model.eval()
        v_sum = 0.0; v_cnt = 0
        with torch.no_grad():
            for batch in val_loader:
                pv = batch["pixel_values"].to(DEVICE, non_blocking=True)
                lb = batch["labels"].to(DEVICE, non_blocking=True)
                tv = batch["time"].to(DEVICE, non_blocking=True)
                out = model(pixel_values=pv, time=tv, labels=lb)
                v_sum += out.loss.item(); v_cnt += 1
        avg_val = v_sum / max(1, v_cnt)
        cur_lr = optimizer.param_groups[0]["lr"]
        if avg_val < best_val:
            best_val = avg_val
            best_sd = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            marker = " *"
        else:
            marker = ""
        print(f"  Epoch {epoch+1:3d}/{num_epochs} | Train: {avg_train:.6f} | "
              f"Val: {avg_val:.6f} | LR: {cur_lr:.2e} | {elapsed:.1f}s{marker}", flush=True)
    if best_sd is not None:
        model.load_state_dict(best_sd); model.to(DEVICE)
        print(f"\n  Restored best (val: {best_val:.6f})")
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    ckpt = os.path.join(CHECKPOINT_DIR, "wave_layer_finetuned.pt")
    torch.save(model.state_dict(), ckpt)
    print(f"  Checkpoint: {ckpt}")
    return model

# === Step 5: Evaluate ===
def evaluate(model, test_ds):
    print("\n" + "=" * 70)
    print("[Step 5] Evaluate on Test Set")
    print("=" * 70)
    test_loader = torch.utils.data.DataLoader(test_ds, batch_size=BATCH_SIZE,
        shuffle=False, num_workers=0, pin_memory=True)
    print(f"  Test samples: {len(test_ds)}")
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in test_loader:
            pv = batch["pixel_values"].to(DEVICE, non_blocking=True)
            lb = batch["labels"].to(DEVICE, non_blocking=True)
            tv = batch["time"].to(DEVICE, non_blocking=True)
            out = model(pixel_values=pv, time=tv)
            all_preds.append(out.output.cpu().numpy())
            all_labels.append(lb.cpu().numpy())
    preds = np.concatenate(all_preds, axis=0)
    targets = np.concatenate(all_labels, axis=0)
    print(f"  Predictions: {preds.shape}, Targets: {targets.shape}")
    csl = test_ds.channel_slice_list
    pcd = test_ds.printable_channel_description
    print("\n  Per-channel Relative L1 Error (%):")
    print("  " + "-" * 50)
    all_errs = []
    for i in range(len(csl) - 1):
        ch_name = pcd[i] if i < len(pcd) else f"ch{i}"
        errs = relative_lp_error(preds[:, csl[i]:csl[i+1]],
            targets[:, csl[i]:csl[i+1]], p=1, return_percent=True)
        me = np.mean(errs, axis=0); md = np.median(errs, axis=0)
        se = np.std(errs, axis=0); mn = np.min(errs, axis=0); mx = np.max(errs, axis=0)
        print(f"  [{ch_name}] Mean:{me:.4f}% Median:{md:.4f}% Std:{se:.4f}% Min:{mn:.4f}% Max:{mx:.4f}%")
        all_errs.append(me)
    print(f"\n  Overall Mean Relative L1 Error: {np.mean(all_errs):.4f}%")
    return preds, targets

# === Step 6: Visualize ===
def visualize(preds, targets, test_ds, num_samples=4):
    print("\n" + "=" * 70)
    print("[Step 6] Visualize Predictions")
    print("=" * 70)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    n = min(num_samples, preds.shape[0])
    indices = np.linspace(0, preds.shape[0]-1, n, dtype=int)
    c = test_ds.constants
    mean_u, std_u = c["mean"], c["std"]
    mean_c, std_c = c["mean_c"], c["std_c"]
    fig, axes = plt.subplots(n, 5, figsize=(20, 4*n))
    if n == 1: axes = axes[np.newaxis, :]
    cols = ["Input u(t)", "Coeff c", "Target u(t+dt)", "Predicted u(t+dt)", "|Error|"]
    for row, idx in enumerate(indices):
        pu = preds[idx, 0] * std_u + mean_u
        tu = targets[idx, 0] * std_u + mean_u
        cf = targets[idx, 1] * std_c + mean_c
        im0 = axes[row,0].imshow(tu, cmap="RdBu_r", origin="lower", aspect="auto")
        axes[row,0].set_title(cols[0] if row==0 else ""); plt.colorbar(im0, ax=axes[row,0], fraction=0.046, pad=0.04)
        im1 = axes[row,1].imshow(cf, cmap="viridis", origin="lower", aspect="auto")
        axes[row,1].set_title(cols[1] if row==0 else ""); plt.colorbar(im1, ax=axes[row,1], fraction=0.046, pad=0.04)
        vmax = max(abs(tu).max(), abs(pu).max()); vmin = -vmax
        im2 = axes[row,2].imshow(tu, cmap="RdBu_r", origin="lower", aspect="auto", vmin=vmin, vmax=vmax)
        axes[row,2].set_title(cols[2] if row==0 else ""); plt.colorbar(im2, ax=axes[row,2], fraction=0.046, pad=0.04)
        im3 = axes[row,3].imshow(pu, cmap="RdBu_r", origin="lower", aspect="auto", vmin=vmin, vmax=vmax)
        axes[row,3].set_title(cols[3] if row==0 else ""); plt.colorbar(im3, ax=axes[row,3], fraction=0.046, pad=0.04)
        em = np.abs(pu - tu)
        im4 = axes[row,4].imshow(em, cmap="hot", origin="lower", aspect="auto")
        axes[row,4].set_title(cols[4] if row==0 else ""); plt.colorbar(im4, ax=axes[row,4], fraction=0.046, pad=0.04)
        axes[row,0].set_ylabel(f"Sample {idx}", fontsize=10)
    plt.suptitle("Wave-Layer PDE: Poseidon-T Finetuning Results\n"
        f"(Predicting wave field u from t=0 to t=14, 128x128 grid)", fontsize=13, y=1.02)
    plt.tight_layout()
    pp = os.path.join(RESULTS_DIR, "wave_layer_predictions.png")
    plt.savefig(pp, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Saved: {pp}")
    fig2, ax = plt.subplots(1, 1, figsize=(8, 5))
    ue = relative_lp_error(preds[:, 0:1], targets[:, 0:1], p=1, return_percent=True).flatten()
    ax.hist(ue, bins=30, edgecolor="black", alpha=0.7, color="steelblue")
    ax.axvline(np.mean(ue), color="red", linestyle="--", linewidth=2, label=f"Mean: {np.mean(ue):.2f}%")
    ax.axvline(np.median(ue), color="green", linestyle="--", linewidth=2, label=f"Median: {np.median(ue):.2f}%")
    ax.set_xlabel("Relative L1 Error (%)"); ax.set_ylabel("Count")
    ax.set_title("Wave-Layer Test Set: Error Distribution (u channel)"); ax.legend()
    plt.tight_layout()
    hp = os.path.join(RESULTS_DIR, "wave_layer_error_distribution.png")
    plt.savefig(hp, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Saved: {hp}")

# === Main ===
def main():
    print("=" * 70)
    print("Wave-Layer PDE Finetuning Tutorial")
    print(f"  Model: Poseidon-T | Dataset: Wave-Layer | Device: {DEVICE}")
    if torch.cuda.is_available():
        gm = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"  GPU: {torch.cuda.get_device_name(0)} ({gm:.1f} GB)")
    print("=" * 70)

    # Step 1: Data
    download_and_assemble_data()

    # Step 2: Load datasets
    print("\n" + "=" * 70)
    print("[Step 2] Load Datasets")
    print("=" * 70)
    train_ds = get_dataset(dataset=DATASET_NAME, which="train",
        num_trajectories=NUM_TRAJECTORIES, data_path=DATA_DIR)
    val_ds = get_dataset(dataset=DATASET_NAME, which="val",
        num_trajectories=NUM_TRAJECTORIES, data_path=DATA_DIR)
    test_ds = get_dataset(dataset=DATASET_NAME, which="test",
        num_trajectories=NUM_TRAJECTORIES, data_path=DATA_DIR,
        max_num_time_steps=1, time_step_size=14, allowed_time_transitions=[1])
    print(f"  Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")

    # Step 3: Load model & optimizer
    model = load_model(train_ds)
    optimizer = build_optimizer(model)

    # Step 4: Finetune
    model = finetune(model, train_ds, val_ds, optimizer, NUM_EPOCHS)

    # Step 5: Evaluate
    preds, targets = evaluate(model, test_ds)

    # Step 6: Visualize
    visualize(preds, targets, test_ds)

    print("\n" + "=" * 70)
    print("Tutorial Complete!")
    print(f"  Results: {RESULTS_DIR}/")
    print(f"  Checkpoint: {CHECKPOINT_DIR}/")
    print("=" * 70)

if __name__ == "__main__":
    main()
