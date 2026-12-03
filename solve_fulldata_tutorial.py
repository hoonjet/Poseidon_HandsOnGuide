"""
Full-Data Production Finetuning Tutorial (T8)
=============================================

Reuses the Poisson-Gauss dataset already downloaded by Tutorial 2 (zero extra
download) and demonstrates the PRODUCTION finetuning recipe — the gap between
the quick smoke-test runs of Tutorials 1-3 and paper-quality results:

  - FULL training set: NUM_TRAJECTORIES = -1 (all 19,640 training
    trajectories, vs 128 in Tutorial 2 — a 150x larger dataset).
  - LONGER training: 20 epochs with cosine LR decay + linear warmup.
  - EARLY STOPPING: patience-based cutoff that restores the best checkpoint.

Expected effect: Tutorial 2's quick run (128 trajectories, 5 epochs) reaches
~14% relative L1 error; the full recipe pushes Poisson-Gauss well below that.
Runtime is the price: expect a few hours on an 8 GB GPU instead of minutes.

Usage:
    E:\\poseidon_env\\Scripts\\python.exe solve_fulldata_tutorial.py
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
NUM_EPOCHS = 20                     # production run (Tutorial 2 used 5)
EARLY_STOPPING_PATIENCE = 5         # stop after 5 epochs without val improvement
BATCH_SIZE = 8
LEARNING_RATE = 5e-5
LR_EMBEDDING_RECOVERY = 5e-4
WEIGHT_DECAY = 1e-6
MAX_GRAD_NORM = 5.0
WARMUP_RATIO = 0.03                 # linear warmup (quick runs used 0.0)
SEED = 0
DATASET_NAME = "elliptic.poisson.Gaussians"
NUM_TRAJECTORIES = -1               # FULL training set (19,640 trajectories)
DATASET_REPO = "camlab-ethz/Poisson-Gauss"
DATA_FILE = "Poisson-Gauss.nc"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Normalization constants (scOT/problems/elliptic/poisson.py)
MEAN_U, STD_U = 0.0005603458434937093, 0.02401226126952699

torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)

# === Step 1: Reuse Poisson-Gauss Dataset ===
def ensure_data():
    print("=" * 70)
    print("[Step 1] Reuse Poisson-Gauss Dataset (no new download)")
    print("=" * 70)
    path = os.path.join(DATA_DIR, DATA_FILE)
    if not os.path.exists(path):
        # Fall back to downloading (same logic as Tutorial 2)
        os.makedirs(DATA_DIR, exist_ok=True)
        import subprocess
        url = f"https://huggingface.co/datasets/{DATASET_REPO}/resolve/main/{DATA_FILE}"
        print(f"  Not found — downloading via curl (resumable): {url}")
        subprocess.run(["curl", "-L", "-k", "-C", "-", "-o", path, url], check=True)
    import h5py
    with h5py.File(path, "r") as f:
        s = f["solution"].shape
    print(f"  Using: {path}")
    print(f"  Shape: {s}")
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

def build_scheduler(optimizer, num_steps, warmup_ratio):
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
    return model(**kwargs), pv, lb

# === Step 4: Finetune with Early Stopping (Production Loop) ===
def finetune(model, train_ds, val_ds, optimizer, num_epochs):
    print("\n" + "=" * 70)
    print("[Step 4] Production Finetune (full data + early stopping)")
    print("=" * 70)
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=BATCH_SIZE,
        shuffle=True, num_workers=0, pin_memory=True, drop_last=True)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=BATCH_SIZE,
        shuffle=False, num_workers=0, pin_memory=True)
    num_steps = num_epochs * len(train_loader)
    scheduler = build_scheduler(optimizer, num_steps, WARMUP_RATIO)
    print(f"  Train: {len(train_ds)} (FULL dataset), Val: {len(val_ds)}")
    print(f"  Epochs: {num_epochs} (patience {EARLY_STOPPING_PATIENCE}), "
          f"Batches/epoch: {len(train_loader)}, Device: {DEVICE}")
    print("  NOTE: this is a multi-hour run on a single 8 GB GPU.\n")
    best_val = float("inf"); best_sd = None; epochs_no_improve = 0
    history = []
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
        history.append((avg_train, avg_val))
        if avg_val < best_val:
            best_val = avg_val
            best_sd = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
            marker = " *"
        else:
            epochs_no_improve += 1
            marker = f" ({epochs_no_improve}/{EARLY_STOPPING_PATIENCE} no improve)"
        print(f"  Epoch {epoch+1:3d}/{num_epochs} | Train: {avg_train:.6f} | "
              f"Val: {avg_val:.6f} | {elapsed:.1f}s{marker}", flush=True)
        if epochs_no_improve >= EARLY_STOPPING_PATIENCE:
            print(f"\n  Early stopping triggered after {epoch+1} epochs "
                  f"(no val improvement for {EARLY_STOPPING_PATIENCE} epochs)")
            break
    if best_sd is not None:
        model.load_state_dict(best_sd); model.to(DEVICE)
        print(f"\n  Restored best (val: {best_val:.6f})")
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    ckpt = os.path.join(CHECKPOINT_DIR, "poisson_gauss_fulldata_finetuned.pt")
    torch.save(model.state_dict(), ckpt)
    print(f"  Checkpoint: {ckpt}")
    return model, history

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
    print("  (Tutorial 2 quick run — 128 trajectories, 5 epochs — reached ~14%. "
          "The full-data recipe should land clearly below that.)")
    return preds, targets, errs

# === Step 6: Visualize Learning Curves ===
def visualize(history, errs):
    print("\n" + "=" * 70)
    print("[Step 6] Visualize Learning Curves")
    print("=" * 70)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    ep = np.arange(1, len(history) + 1)
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    ax.plot(ep, [h[0] for h in history], "o-", label="Train loss", color="steelblue")
    ax.plot(ep, [h[1] for h in history], "s-", label="Val loss", color="firebrick")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss (normalized L1)")
    ax.set_title("Full-Data Production Finetuning: Learning Curves")
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    p1 = os.path.join(RESULTS_DIR, "fulldata_learning_curve.png")
    plt.savefig(p1, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Saved: {p1}")

    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    ax.hist(errs, bins=40, edgecolor="black", alpha=0.7, color="steelblue")
    ax.axvline(errs.mean(), color="red", linestyle="--", linewidth=2, label=f"Mean: {errs.mean():.2f}%")
    ax.axvline(np.median(errs), color="green", linestyle="--", linewidth=2, label=f"Median: {np.median(errs):.2f}%")
    ax.set_xlabel("Relative L1 Error (%)"); ax.set_ylabel("Count")
    ax.set_title("Full-Data Run: Test Error Distribution (Poisson-Gauss)"); ax.legend()
    plt.tight_layout()
    p2 = os.path.join(RESULTS_DIR, "fulldata_error_distribution.png")
    plt.savefig(p2, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Saved: {p2}")

# === Main ===
def main():
    print("=" * 70)
    print("Full-Data Production Finetuning Tutorial (Poisson-Gauss)")
    print(f"  Model: Poseidon-T | Dataset: {DATASET_NAME} | Device: {DEVICE}")
    if torch.cuda.is_available():
        gm = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"  GPU: {torch.cuda.get_device_name(0)} ({gm:.1f} GB)")
    print("=" * 70)

    ensure_data()

    print("\n" + "=" * 70)
    print("[Step 2b] Load Datasets (NUM_TRAJECTORIES=-1 -> FULL training set)")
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
    model, history = finetune(model, train_ds, val_ds, optimizer, NUM_EPOCHS)
    preds, targets, errs = evaluate(model, test_ds)
    visualize(history, errs)

    print("\n" + "=" * 70)
    print("Full-Data Tutorial Complete!")
    print(f"  Results: {RESULTS_DIR}/")
    print(f"  Checkpoint: {CHECKPOINT_DIR}/poisson_gauss_fulldata_finetuned.pt")
    print("=" * 70)

if __name__ == "__main__":
    main()



