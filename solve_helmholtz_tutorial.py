"""
Helmholtz Equation Tutorial (T5) — Heterogeneous Data Layout
============================================================

Finetunes Poseidon-T on the elliptic Helmholtz dataset — a frequency-domain
wave/scattering problem closely related to structural vibration analysis.

What is NEW in this tutorial (not covered by Tutorials 1-3):
  - HETEROGENEOUS HDF5 LAYOUT: samples are stored as per-sample groups
    (Sample_i/a, Sample_i/bc, Sample_i/u) instead of one big "solution"
    array — how to read them.
  - BOUNDARY-CONDITION CHANNEL: the Dirichlet boundary value `bc` (a scalar)
    is broadcast into a second input channel that conditions the solution.
  - A STEADY problem with 2 input channels / 1 output channel and 512 test
    samples for statistically robust evaluation.

Dataset: camlab-ethz/Helmholtz (single file Helmholtz.h5, ~5.2 GB).
Physics: -Laplacian(u) - a(x,y)*u = 0 on the domain, u|boundary = bc.

Usage:
    E:\\poseidon_env\\Scripts\\python.exe solve_helmholtz_tutorial.py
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
DATASET_NAME = "elliptic.Helmholtz"
NUM_TRAJECTORIES = -8              # (19675 - 128 - 512) // 8 = 2379 train samples
DATASET_REPO = "camlab-ethz/Helmholtz"
DATA_FILE = "Helmholtz.h5"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Normalization constants (scOT/problems/elliptic/Helmholtz.py)
MEAN_U, STD_U = 0.11523915668552, 0.8279975746000605

torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)

# === Step 1: Download Data (single-file dataset) ===
def download_data():
    print("=" * 70)
    print("[Step 1] Download Helmholtz Dataset (~5.2 GB, single file)")
    print("=" * 70)
    path = os.path.join(DATA_DIR, DATA_FILE)
    if os.path.exists(path):
        try:
            import h5py
            with h5py.File(path, "r") as f:
                _ = list(f.keys())
            print(f"  Already exists and is valid: {path}")
            return path
        except Exception:
            print("  Exists but is invalid (truncated/corrupted) — re-downloading")
            os.remove(path)
    os.makedirs(DATA_DIR, exist_ok=True)
    import subprocess
    url = f"https://huggingface.co/datasets/{DATASET_REPO}/resolve/main/{DATA_FILE}"
    print(f"  Downloading via curl (resumable): {url}")
    subprocess.run(["curl", "-L", "-k", "-C", "-", "-o", path, url], check=True)
    # Validate after download; a corrupted partial file must be re-downloaded fresh
    import h5py
    try:
        with h5py.File(path, "r") as f:
            n = len(f.keys())
        print(f"  Valid HDF5 with {n} sample groups: {path}")
    except Exception as e:
        print(f"  Validation FAILED ({e}) — deleting partial file, re-download fresh")
        os.remove(path)
        subprocess.run(["curl", "-L", "-k", "-o", path, url], check=True)
    return path

# === Step 2: Load Pretrained Model (steady — no time conditioning) ===
def load_model(dataset):
    print("\n" + "=" * 70)
    print("[Step 2] Load Pretrained Poseidon-T Model")
    print("=" * 70)
    res = dataset.resolution; ind = dataset.input_dim; outd = dataset.output_dim
    print(f"  Resolution: {res}x{res}, In/Out channels: {ind}/{outd}")
    cfg = ScOTConfig(image_size=res, patch_size=MODEL_MAP_T["patch_size"],
        num_channels=ind, num_out_channels=outd, embed_dim=MODEL_MAP_T["embed_dim"],
        depths=MODEL_MAP_T["depths"], num_heads=MODEL_MAP_T["num_heads"],
        skip_connections=MODEL_MAP_T["skip_connections"], window_size=MODEL_MAP_T["window_size"],
        mlp_ratio=MODEL_MAP_T["mlp_ratio"], qkv_bias=True, hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0, drop_path_rate=0.0, hidden_act="gelu",
        use_absolute_embeddings=False, initializer_range=0.02, layer_norm_eps=1e-5,
        p=1, channel_slice_list_normalized_loss=None, residual_model="convnext",
        use_conditioning=False, learn_residual=False)   # steady problem: no time
    print(f"  Loading: {MODEL_NAME}")
    model = ScOT.from_pretrained(MODEL_NAME, config=cfg, ignore_mismatched_sizes=True)
    model.to(DEVICE)
    return model

# === Step 3: Build Optimizer (steady — no time-embedding group) ===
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
    decay_params = [n for n in get_parameter_names(model, ALL_LN) if "bias" not in n]
    groups = {"standard":[], "no_weight_decay":[], "embeddings":[]}
    for n, p in model.named_parameters():
        if not p.requires_grad: continue
        if "embeddings" in n or "patch_recovery" in n: groups["embeddings"].append(p)
        elif n in decay_params: groups["standard"].append(p)
        else: groups["no_weight_decay"].append(p)
    for gn, ps in groups.items():
        print(f"  {gn}: {len(ps)} tensors, {sum(p.numel() for p in ps):,} params")
    opt_params = [
        {"params": groups["standard"], "weight_decay": WEIGHT_DECAY, "lr": LEARNING_RATE},
        {"params": groups["no_weight_decay"], "weight_decay": 0.0, "lr": LEARNING_RATE},
        {"params": groups["embeddings"], "lr": LR_EMBEDDING_RECOVERY, "weight_decay": WEIGHT_DECAY},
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

def forward_step(model, batch, compute_loss=True):
    """Steady-state forward: no `time` argument (use_conditioning=False)."""
    pv = batch["pixel_values"].to(DEVICE, non_blocking=True)
    lb = batch["labels"].to(DEVICE, non_blocking=True)
    kwargs = {"pixel_values": pv}
    if compute_loss: kwargs["labels"] = lb
    if "pixel_mask" in batch:
        kwargs["pixel_mask"] = batch["pixel_mask"].to(DEVICE, non_blocking=True)
    return model(**kwargs), pv, lb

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
    print(f"  Train: {len(train_ds)}, Val: {len(val_ds)}, Epochs: {num_epochs}, Device: {DEVICE}\n")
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
        if avg_val < best_val:
            best_val = avg_val
            best_sd = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            marker = " *"
        else:
            marker = ""
        print(f"  Epoch {epoch+1:3d}/{num_epochs} | Train: {avg_train:.6f} | "
              f"Val: {avg_val:.6f} | {elapsed:.1f}s{marker}", flush=True)
    if best_sd is not None:
        model.load_state_dict(best_sd); model.to(DEVICE)
        print(f"\n  Restored best (val: {best_val:.6f})")
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    ckpt = os.path.join(CHECKPOINT_DIR, "helmholtz_finetuned.pt")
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
            out, _, lb = forward_step(model, batch, compute_loss=False)
            all_preds.append(out.output.cpu().numpy())
            all_labels.append(lb.cpu().numpy())
    preds = np.concatenate(all_preds, axis=0)
    targets = np.concatenate(all_labels, axis=0)
    errs = relative_lp_error(preds, targets, p=1, return_percent=True).flatten()
    print(f"\n  Relative L1 Error (%): Mean {errs.mean():.4f} | Median {np.median(errs):.4f} | "
          f"Std {errs.std():.4f} | Min {errs.min():.4f} | Max {errs.max():.4f}")
    return preds, targets, errs

# === Step 6: Visualize ===
def visualize(preds, targets, errs, num_samples=4):
    print("\n" + "=" * 70)
    print("[Step 6] Visualize Predictions")
    print("=" * 70)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    n = min(num_samples, preds.shape[0])
    indices = np.linspace(0, preds.shape[0] - 1, n, dtype=int)
    cols = ["Input coeff a (x,y)", "Target u", "Predicted u", "|Error|"]
    fig, axes = plt.subplots(n, 4, figsize=(16, 4 * n))
    if n == 1: axes = axes[np.newaxis, :]
    vmax = max(abs(targets[:, 0].max()), abs(targets[:, 0].min())); vmin = -vmax
    # Test split starts at N_max - N_test = 19675 - 512
    TEST_START = 19675 - 512
    # First column: input coefficient field from the source file
    import h5py
    with h5py.File(os.path.join(DATA_DIR, DATA_FILE), "r") as f:
        for row, idx in enumerate(indices):
            a = f[f"Sample_{idx + TEST_START}"]["a"][:]
            im0 = axes[row,0].imshow(a, cmap="magma", origin="lower", aspect="auto")
            axes[row,0].set_title(cols[0] if row == 0 else "")
            plt.colorbar(im0, ax=axes[row,0], fraction=0.046, pad=0.04)
            axes[row,0].set_ylabel(f"Test sample {idx}", fontsize=9)
    for row, idx in enumerate(indices):
        tu = targets[idx, 0] * STD_U + MEAN_U          # de-normalized u
        pu = preds[idx, 0] * STD_U + MEAN_U
        im1 = axes[row,1].imshow(tu, cmap="viridis", origin="lower", aspect="auto")
        axes[row,1].set_title(cols[1] if row == 0 else "")
        plt.colorbar(im1, ax=axes[row,1], fraction=0.046, pad=0.04)
        im2 = axes[row,2].imshow(pu, cmap="viridis", origin="lower", aspect="auto")
        axes[row,2].set_title(cols[2] if row == 0 else "")
        plt.colorbar(im2, ax=axes[row,2], fraction=0.046, pad=0.04)
        em = np.abs(pu - tu)
        im3 = axes[row,3].imshow(em, cmap="hot", origin="lower", aspect="auto")
        axes[row,3].set_title(cols[3] if row == 0 else "")
        plt.colorbar(im3, ax=axes[row,3], fraction=0.046, pad=0.04)
    plt.suptitle("Helmholtz: Poseidon-T Finetuning Results\n"
        "(2-channel input [a-1, bc] -> steady solution u, 128x128)", fontsize=13, y=1.02)
    plt.tight_layout()
    pp = os.path.join(RESULTS_DIR, "helmholtz_predictions.png")
    plt.savefig(pp, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Saved: {pp}")

    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    ax.hist(errs, bins=40, edgecolor="black", alpha=0.7, color="steelblue")
    ax.axvline(errs.mean(), color="red", linestyle="--", linewidth=2, label=f"Mean: {errs.mean():.2f}%")
    ax.axvline(np.median(errs), color="green", linestyle="--", linewidth=2, label=f"Median: {np.median(errs):.2f}%")
    ax.set_xlabel("Relative L1 Error (%)"); ax.set_ylabel("Count")
    ax.set_title("Helmholtz Test Set (512 samples): Error Distribution"); ax.legend()
    plt.tight_layout()
    hp = os.path.join(RESULTS_DIR, "helmholtz_error_distribution.png")
    plt.savefig(hp, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Saved: {hp}")

# === Main ===
def main():
    print("=" * 70)
    print("Helmholtz PDE Finetuning Tutorial")
    print(f"  Model: Poseidon-T | Dataset: elliptic.Helmholtz | Device: {DEVICE}")
    if torch.cuda.is_available():
        gm = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"  GPU: {torch.cuda.get_device_name(0)} ({gm:.1f} GB)")
    print("=" * 70)

    download_data()

    print("\n" + "=" * 70)
    print("[Step 2b] Load Datasets")
    print("=" * 70)
    train_ds = get_dataset(dataset=DATASET_NAME, which="train",
        num_trajectories=NUM_TRAJECTORIES, data_path=DATA_DIR)
    val_ds = get_dataset(dataset=DATASET_NAME, which="val",
        num_trajectories=NUM_TRAJECTORIES, data_path=DATA_DIR)
    test_ds = get_dataset(dataset=DATASET_NAME, which="test",
        num_trajectories=NUM_TRAJECTORIES, data_path=DATA_DIR)
    print(f"  Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")

    model = load_model(train_ds)
    optimizer = build_optimizer(model)
    model = finetune(model, train_ds, val_ds, optimizer, NUM_EPOCHS)
    preds, targets, errs = evaluate(model, test_ds)
    visualize(preds, targets, errs)

    print("\n" + "=" * 70)
    print("Helmholtz Tutorial Complete!")
    print(f"  Results: {RESULTS_DIR}/")
    print(f"  Checkpoint: {CHECKPOINT_DIR}/helmholtz_finetuned.pt")
    print("=" * 70)

if __name__ == "__main__":
    main()



