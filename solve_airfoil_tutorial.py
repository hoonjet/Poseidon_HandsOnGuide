"""
SE-AF Airfoil Finetuning Tutorial (Steady-State Compressible Euler)
===================================================================

This single script demonstrates how to finetune a pretrained Poseidon-T
(scOT architecture) foundation model on the SE-AF (Airfoil) dataset:

    Steady compressible Euler flow over 10,869 airfoil geometries.
    Airfoil shape (geometry mask)  -->  steady-state density field rho(x, y)

This is the most "CAE-like" Poseidon example: a geometry-parameterized
steady-state CFD surrogate — the same workflow as a design-stage aero
solver replacement. It is a STEADY-STATE (time-independent) problem:
  - the model is created with use_conditioning=False
  - the forward pass takes no `time` argument
  - the dataset provides pixel_mask: pixels where input == 1 are
    masked (their prediction is replaced by the label in the loss,
    i.e. excluded from training/evaluation)

It does NOT use W&B, accelerate, or the scOT Trainer class — only:
  - scOT model architecture (ScOT) + dataset loader (get_dataset)
  - Standard PyTorch training loop
  - matplotlib for visualization

Usage:
    E:\\poseidon_env\\Scripts\\python.exe solve_airfoil_tutorial.py
"""

import os
os.environ["CURL_CA_BUNDLE"] = ""
os.environ["REQUESTS_CA_BUNDLE"] = ""
os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

import time, random, math
import numpy as np
import torch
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
from scOT.problems.base import get_dataset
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
WEIGHT_DECAY = 1e-6
MAX_GRAD_NORM = 5.0
WARMUP_RATIO = 0.0
SEED = 0
DATASET_NAME = "fluids.compressible.steady.Airfoil"
NUM_TRAJECTORIES = -8          # (10869-360)//8 = 1313 train samples; -1 = full 10,509
DATASET_REPO = "camlab-ethz/SE-AF"
DATA_FILE = "SE-AF.nc"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)

# === Step 1: Download Data (single file, no assembly needed) ===
def download_data():
    print("=" * 70)
    print("[Step 1] Download SE-AF (Airfoil) Dataset (~1.4 GB)")
    print("=" * 70)
    os.makedirs(DATA_DIR, exist_ok=True)
    path = os.path.join(DATA_DIR, DATA_FILE)
    if os.path.exists(path):
        try:
            import h5py
            with h5py.File(path, "r") as f:
                _ = list(f.keys())
            print(f"  Already downloaded: {path}")
            return
        except Exception:
            print(f"  Exists but invalid, re-downloading")
            os.remove(path)
    import subprocess
    url = f"https://huggingface.co/datasets/{DATASET_REPO}/resolve/main/{DATA_FILE}"
    print(f"  Downloading {url} via curl (resumable) ...")
    subprocess.run(["curl", "-L", "-k", "-C", "-", "-o", path, url], check=True)
    import h5py
    with h5py.File(path, "r") as f:
        print(f"  Verified: variables = {list(f.keys())}")
    print(f"  Saved: {path}")

# === Step 2: Load Datasets (steady-state: no time kwargs) ===
def load_datasets():
    print("\n" + "=" * 70)
    print("[Step 2] Load SE-AF Datasets")
    print("=" * 70)
    train_ds = get_dataset(dataset=DATASET_NAME, which="train",
        num_trajectories=NUM_TRAJECTORIES, data_path=DATA_DIR)
    val_ds = get_dataset(dataset=DATASET_NAME, which="val",
        num_trajectories=NUM_TRAJECTORIES, data_path=DATA_DIR)
    test_ds = get_dataset(dataset=DATASET_NAME, which="test",
        num_trajectories=NUM_TRAJECTORIES, data_path=DATA_DIR)
    print(f"  Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")
    print(f"  Input: airfoil shape mask (1ch), Output: density rho (1ch)")
    return train_ds, val_ds, test_ds

# === Step 3: Load Pretrained Poseidon-T (use_conditioning=False: steady problem) ===
def load_model(train_ds):
    print("\n" + "=" * 70)
    print("[Step 3] Load Pretrained Poseidon-T Model")
    print("=" * 70)
    res = train_ds.resolution; ind = train_ds.input_dim; outd = train_ds.output_dim
    print(f"  Resolution: {res}x{res}, In/Out channels: {ind}/{outd}")
    cfg = ScOTConfig(image_size=res, patch_size=MODEL_MAP_T["patch_size"],
        num_channels=ind, num_out_channels=outd, embed_dim=MODEL_MAP_T["embed_dim"],
        depths=MODEL_MAP_T["depths"], num_heads=MODEL_MAP_T["num_heads"],
        skip_connections=MODEL_MAP_T["skip_connections"], window_size=MODEL_MAP_T["window_size"],
        mlp_ratio=MODEL_MAP_T["mlp_ratio"], qkv_bias=True, hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0, drop_path_rate=0.0, hidden_act="gelu",
        use_absolute_embeddings=False, initializer_range=0.02, layer_norm_eps=1e-5,
        p=1, channel_slice_list_normalized_loss=None, residual_model="convnext",
        use_conditioning=False, learn_residual=False)
    print(f"  Loading: {MODEL_NAME} (use_conditioning=False: steady-state problem)")
    model = ScOT.from_pretrained(MODEL_NAME, config=cfg, ignore_mismatched_sizes=True)
    model.to(DEVICE)
    np_total = sum(p.numel() for p in model.parameters())
    print(f"  Params: {np_total:,} ({np_total/1e6:.2f}M)")
    return model


# === Step 4: Build Optimizer (Parameter-Group-Aware) ===
def get_parameter_names(model, forbidden_layers):
    result = []
    for name, module in model.named_modules():
        if module.__class__ in forbidden_layers: continue
        for pn, _ in module.named_parameters(recurse=False):
            result.append(f"{name}.{pn}" if name else pn)
    return result

def build_optimizer(model):
    print("\n" + "=" * 70)
    print("[Step 4] Build Optimizer (Parameter-Group-Aware)")
    print("=" * 70)
    ALL_LN = [torch.nn.LayerNorm, LayerNorm, ConditionalLayerNorm]
    decay_params = get_parameter_names(model, ALL_LN)
    decay_params = [n for n in decay_params if "bias" not in n]
    time_emb_params = []
    for name, module in model.named_modules():
        if isinstance(module, ConditionalLayerNorm):
            for pn, _ in module.named_parameters(recurse=False):
                time_emb_params.append(f"{name}.{pn}" if name else pn)
    groups = {"standard": [], "no_weight_decay": [], "embeddings": [], "time_embedding": []}
    for n, p in model.named_parameters():
        if not p.requires_grad: continue
        if "embeddings" in n or "patch_recovery" in n: groups["embeddings"].append(p)
        elif n in decay_params: groups["standard"].append(p)
        elif n in time_emb_params: groups["time_embedding"].append(p)
        else: groups["no_weight_decay"].append(p)
    for gn in ["standard", "no_weight_decay", "embeddings", "time_embedding"]:
        n = sum(p.numel() for p in groups[gn])
        print(f"  {gn}: {len(groups[gn])} tensors, {n:,} params")
    opt_params = [
        {"params": groups["standard"], "weight_decay": WEIGHT_DECAY, "lr": LEARNING_RATE},
        {"params": groups["no_weight_decay"], "weight_decay": 0.0, "lr": LEARNING_RATE},
        {"params": groups["embeddings"], "lr": LR_EMBEDDING_RECOVERY, "weight_decay": WEIGHT_DECAY},
        {"params": groups["time_embedding"], "lr": LR_EMBEDDING_RECOVERY, "weight_decay": 0.0},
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

# === Step 5: Finetune (Custom Training Loop — pixel_mask aware, no time) ===
def forward_step(model, batch, compute_loss=True):
    """Steady-state forward: no `time`. Passes pixel_mask when the dataset provides it,
    so that airfoil-interior pixels (input == 1) are excluded from the loss."""
    pv = batch["pixel_values"].to(DEVICE, non_blocking=True)
    lb = batch["labels"].to(DEVICE, non_blocking=True)
    kwargs = {"pixel_values": pv}
    if compute_loss: kwargs["labels"] = lb
    if "pixel_mask" in batch:
        kwargs["pixel_mask"] = batch["pixel_mask"].to(DEVICE, non_blocking=True)
    return model(**kwargs), pv, lb

# === Step 6: Finetune (Custom Training Loop) ===
def finetune(model, train_ds, val_ds, optimizer, num_epochs):
    print("\n" + "=" * 70)
    print("[Step 6] Finetune (Custom PyTorch Training Loop)")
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
            out, _, _ = forward_step(model, batch)
            optimizer.zero_grad()
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            optimizer.step(); scheduler.step()
            t_sum += out.loss.item(); t_cnt += 1
        avg_train = t_sum / max(1, t_cnt); elapsed = time.time() - t0
        model.eval()
        v_sum = 0.0; v_cnt = 0
        with torch.no_grad():
            for batch in val_loader:
                out, _, _ = forward_step(model, batch)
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
    ckpt = os.path.join(CHECKPOINT_DIR, "airfoil_finetuned.pt")
    torch.save(model.state_dict(), ckpt)
    print(f"  Checkpoint: {ckpt}")
    return model

# === Step 7: Evaluate ===
def evaluate(model, test_ds):
    print("\n" + "=" * 70)
    print("[Step 7] Evaluate on Test Set")
    print("=" * 70)
    test_loader = torch.utils.data.DataLoader(test_ds, batch_size=BATCH_SIZE,
        shuffle=False, num_workers=0, pin_memory=True)
    print(f"  Test samples: {len(test_ds)}")
    model.eval()
    all_inputs, all_preds, all_labels, all_masks = [], [], [], []
    with torch.no_grad():
        for batch in test_loader:
            out, pv, lb = forward_step(model, batch)
            all_inputs.append(pv.cpu().numpy())
            all_preds.append(out.output.cpu().numpy())
            all_labels.append(lb.cpu().numpy())
            if "pixel_mask" in batch:
                all_masks.append(batch["pixel_mask"].numpy())
            else:
                all_masks.append(np.zeros(pv.shape, dtype=bool))
    inputs = np.concatenate(all_inputs, axis=0)
    preds = np.concatenate(all_preds, axis=0)
    targets = np.concatenate(all_labels, axis=0)
    masks = np.concatenate(all_masks, axis=0)
    print(f"  Inputs: {inputs.shape}, Predictions: {preds.shape}, Targets: {targets.shape}")
    # Masked pixels (airfoil interior) carry dummy labels; exclude them from the error.
    if masks.any():
        preds_e = preds.copy(); targets_e = targets.copy()
        preds_e[masks] = 0.0; targets_e[masks] = 0.0
        errs = relative_lp_error(preds_e, targets_e, p=1, return_percent=True)
    else:
        errs = relative_lp_error(preds, targets, p=1, return_percent=True)
    print("\n  Relative L1 Error (%):")
    print("  " + "-" * 50)
    print(f"  [rho] Mean:{np.mean(errs):.4f}% Median:{np.median(errs):.4f}% "
          f"Std:{np.std(errs):.4f}% Min:{np.min(errs):.4f}% Max:{np.max(errs):.4f}%")
    return inputs, preds, targets, masks

# === Step 8: Visualize ===
def visualize(inputs, preds, targets, masks, test_ds, num_samples=4):
    print("\n" + "=" * 70)
    print("[Step 8] Visualize Predictions")
    print("=" * 70)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    n = min(num_samples, preds.shape[0])
    indices = np.linspace(0, preds.shape[0] - 1, n, dtype=int)
    c = test_ds.constants
    mean_r, std_r = c["mean"], c["std"]
    fig, axes = plt.subplots(n, 4, figsize=(16, 4 * n))
    if n == 1: axes = axes[np.newaxis, :]
    cols = ["Airfoil geometry (input)", "Target rho", "Predicted rho", "|Error|"]
    for row, idx in enumerate(indices):
        geom = np.ma.masked_where(inputs[idx, 0] == 1, inputs[idx, 0])
        tu = targets[idx, 0] * std_r + mean_r   # denormalize to physical density
        pu = preds[idx, 0] * std_r + mean_r
        em = np.abs(pu - tu)
        if masks[idx].any():
            em = np.ma.masked_where(masks[idx, 0], em)
        vmin, vmax = tu.min(), tu.max()
        im0 = axes[row, 0].imshow(geom, cmap="gray_r", origin="lower", aspect="auto")
        axes[row, 0].set_title(cols[0] if row == 0 else "")
        plt.colorbar(im0, ax=axes[row, 0], fraction=0.046, pad=0.04)
        im1 = axes[row, 1].imshow(tu, cmap="viridis", origin="lower", aspect="auto", vmin=vmin, vmax=vmax)
        axes[row, 1].set_title(cols[1] if row == 0 else "")
        plt.colorbar(im1, ax=axes[row, 1], fraction=0.046, pad=0.04)
        im2 = axes[row, 2].imshow(pu, cmap="viridis", origin="lower", aspect="auto", vmin=vmin, vmax=vmax)
        axes[row, 2].set_title(cols[2] if row == 0 else "")
        plt.colorbar(im2, ax=axes[row, 2], fraction=0.046, pad=0.04)
        im3 = axes[row, 3].imshow(em, cmap="hot", origin="lower", aspect="auto")
        axes[row, 3].set_title(cols[3] if row == 0 else "")
        plt.colorbar(im3, ax=axes[row, 3], fraction=0.046, pad=0.04)
        axes[row, 0].set_ylabel(f"Sample {idx}", fontsize=10)
    plt.suptitle("SE-AF Airfoil: Poseidon-T Finetuning Results\n"
                 "(Steady compressible Euler: airfoil geometry -> density field, 128x128 grid)",
                 fontsize=13, y=1.02)
    plt.tight_layout()
    pp = os.path.join(RESULTS_DIR, "airfoil_predictions.png")
    plt.savefig(pp, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Saved: {pp}")
    fig2, ax = plt.subplots(1, 1, figsize=(8, 5))
    # Per-sample relative L1 error (exclude masked airfoil-interior pixels)
    preds_e = preds.copy(); targets_e = targets.copy()
    if masks.any():
        preds_e[masks] = 0.0; targets_e[masks] = 0.0
    ue = relative_lp_error(preds_e, targets_e, p=1, return_percent=True).flatten()
    ax.hist(ue, bins=30, edgecolor="black", alpha=0.7, color="steelblue")
    ax.axvline(np.mean(ue), color="red", linestyle="--", linewidth=2, label=f"Mean: {np.mean(ue):.2f}%")
    ax.axvline(np.median(ue), color="green", linestyle="--", linewidth=2, label=f"Median: {np.median(ue):.2f}%")
    ax.set_xlabel("Relative L1 Error (%)"); ax.set_ylabel("Count")
    ax.set_title("SE-AF Test Set: Error Distribution (rho channel)"); ax.legend()
    plt.tight_layout()
    hp = os.path.join(RESULTS_DIR, "airfoil_error_distribution.png")
    plt.savefig(hp, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Saved: {hp}")

# === Main ===
def main():
    print("=" * 70)
    print("SE-AF Airfoil Finetuning Tutorial (Steady Compressible Euler)")
    print(f"  Model: Poseidon-T | Dataset: {DATASET_NAME} | Device: {DEVICE}")
    if torch.cuda.is_available():
        gm = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"  GPU: {torch.cuda.get_device_name(0)} ({gm:.1f} GB)")
    print("=" * 70)

    download_data()
    train_ds, val_ds, test_ds = load_datasets()
    model = load_model(train_ds)
    optimizer = build_optimizer(model)
    model = finetune(model, train_ds, val_ds, optimizer, NUM_EPOCHS)
    inputs, preds, targets, masks = evaluate(model, test_ds)
    visualize(inputs, preds, targets, masks, test_ds)

    print("\n" + "=" * 70)
    print("Tutorial Complete!")
    print(f"  Results: {RESULTS_DIR}/")
    print(f"  Checkpoint: {CHECKPOINT_DIR}/")
    print("=" * 70)

if __name__ == "__main__":
    main()

