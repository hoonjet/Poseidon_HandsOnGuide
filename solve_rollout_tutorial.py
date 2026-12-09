"""
Autoregressive Multi-Step Rollout Tutorial (T4)
===============================================

Reuses the Wave-Layer dataset already downloaded by Tutorial 1 (zero extra
download) and teaches LONG-HORIZON prediction:

  1. Finetune Poseidon-T on `wave.Layer.out` — same data, but exposing ALL
     single-step transitions t -> t+2 across the full horizon (t = 0 ... 20).
  2. Evaluate TEACHER-FORCED single-step error at every horizon position.
  3. Perform TRUE AUTOREGRESSIVE ROLLOUT: start from t=0, predict t=2, feed
     the prediction back, predict t=4, ... up to t=20 (10 steps).
  4. Plot the error-growth curve: teacher-forced vs autoregressive — the
     key quality metric for deployed neural PDE surrogates.

Usage:
    E:\\poseidon_env\\Scripts\\python.exe solve_rollout_tutorial.py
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
NUM_EPOCHS = 3
BATCH_SIZE = 8
LEARNING_RATE = 5e-5
LR_EMBEDDING_RECOVERY = 5e-4
LR_TIME_EMBEDDING = 5e-4
WEIGHT_DECAY = 1e-6
MAX_GRAD_NORM = 5.0
WARMUP_RATIO = 0.0
SEED = 0
DATASET_NAME = "wave.Layer.out"   # same files as wave.Layer, full horizon
NUM_TRAJECTORIES = 128
TIME_STEP_SIZE = 2                # dt between stored frames
MAX_NUM_TIME_STEPS = 10           # rollout horizon: 10 * 2 = 20 time units
NUM_ROLLOUT_TRAJ = 32             # test trajectories used for the rollout demo
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Normalization constants (scOT/problems/wave/acoustic.py, class Layer)
MEAN_U, STD_U = 0.03467443221585092, 0.10442421752963911
MEAN_C, STD_C = 3498.5644380917424, 647.843958567462
TIME_HORIZON = 20.0               # constants["time"] in the dataset class

torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)

# === Step 1: Reuse Wave-Layer Dataset ===
def ensure_data():
    print("=" * 70)
    print("[Step 1] Reuse Wave-Layer Dataset (no new download)")
    print("=" * 70)
    assembled = os.path.join(DATA_DIR, "Wave-Layer.nc")
    if not os.path.exists(assembled):
        raise FileNotFoundError(
            f"{assembled} not found. Run solve_wave_pde_tutorial.py first — "
            "it downloads and assembles the Wave-Layer dataset.")
    import h5py
    with h5py.File(assembled, "r") as f:
        s = f["solution"].shape
    print(f"  Using: {assembled}")
    print(f"  Shape: {s}  (samples, times, x, y)")
    return assembled

# === Step 2: Load Pretrained Model ===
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
        use_conditioning=True, learn_residual=False)
    print(f"  Loading: {MODEL_NAME}")
    model = ScOT.from_pretrained(MODEL_NAME, config=cfg, ignore_mismatched_sizes=True)
    model.to(DEVICE)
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
    decay_params = [n for n in get_parameter_names(model, ALL_LN) if "bias" not in n]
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

# === Step 4: Finetune on all single-step transitions ===
def finetune(model, train_ds, val_ds, optimizer, num_epochs):
    print("\n" + "=" * 70)
    print("[Step 4] Finetune on ALL single-step transitions (t -> t+2)")
    print("=" * 70)
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=BATCH_SIZE,
        shuffle=True, num_workers=0, pin_memory=True, drop_last=True)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=BATCH_SIZE,
        shuffle=False, num_workers=0, pin_memory=True)
    num_steps = num_epochs * len(train_loader)
    scheduler = build_scheduler(optimizer, num_steps, WARMUP_RATIO)
    print(f"  Train: {len(train_ds)} ({NUM_TRAJECTORIES} traj x {len(train_ds.time_indices)} "
          f"transitions incl. multi-step jumps)")
    print(f"  Val: {len(val_ds)}, Epochs: {num_epochs}, Device: {DEVICE}\n")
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
    ckpt = os.path.join(CHECKPOINT_DIR, "rollout_finetuned.pt")
    torch.save(model.state_dict(), ckpt)
    print(f"  Checkpoint: {ckpt}")
    return model

# === Step 5a: Teacher-forced single-step error at every horizon position ===
def evaluate_teacher_forced(model, test_ds):
    print("\n" + "=" * 70)
    print("[Step 5a] Teacher-Forced Single-Step Error (all horizon positions)")
    print("=" * 70)
    test_loader = torch.utils.data.DataLoader(test_ds, batch_size=BATCH_SIZE,
        shuffle=False, num_workers=0, pin_memory=True)
    print(f"  Test samples: {len(test_ds)} ({test_ds.N_test} traj x {MAX_NUM_TIME_STEPS} positions)")
    model.eval()
    all_errs = []
    with torch.no_grad():
        for batch in test_loader:
            pv = batch["pixel_values"].to(DEVICE, non_blocking=True)
            lb = batch["labels"].to(DEVICE, non_blocking=True)
            tv = batch["time"].to(DEVICE, non_blocking=True)
            out = model(pixel_values=pv, time=tv)
            errs = relative_lp_error(out.output[:, 0:1].cpu().numpy(),
                lb[:, 0:1].cpu().numpy(), p=1, return_percent=True)
            all_errs.append(errs.flatten())
    errs = np.concatenate(all_errs)          # ordered: trajectory-major, position-minor
    n_pos = MAX_NUM_TIME_STEPS
    curve = np.array([errs[k::n_pos].mean() for k in range(n_pos)])
    print("\n  Teacher-forced relative L1 error (%) by position:")
    for k in range(n_pos):
        print(f"    t = {TIME_STEP_SIZE*(k+1):2d} -> {curve[k]:7.3f}%")
    print(f"  Mean over horizon: {curve.mean():.3f}%")
    return curve

# === Step 5b: TRUE autoregressive rollout ===
def autoregressive_rollout(model, assembled):
    print("\n" + "=" * 70)
    print(f"[Step 5b] Autoregressive Rollout ({MAX_NUM_TIME_STEPS} steps, "
          f"{NUM_ROLLOUT_TRAJ} test trajectories)")
    print("=" * 70)
    import h5py
    start = 10512 - 240                       # N_max - N_test (test split start)
    gidx = start + np.arange(NUM_ROLLOUT_TRAJ)
    model.eval()
    with h5py.File(assembled, "r") as f:
        u0 = f["solution"][gidx, 0].astype(np.float32)    # (B, x, y) at t=0
        cch = f["c"][gidx].astype(np.float32)             # (B, x, y) constant channel
        truths = f["solution"][gidx][:, TIME_STEP_SIZE::TIME_STEP_SIZE].astype(np.float32)
    # truths: (B, MAX_NUM_TIME_STEPS, x, y) at t = 2, 4, ..., 20
    B, H, W = u0.shape
    inputs = torch.from_numpy(
        np.stack([(u0 - MEAN_U) / STD_U, (cch - MEAN_C) / STD_C], axis=1)
    ).to(DEVICE)
    preds = np.zeros((B, MAX_NUM_TIME_STEPS, H, W), dtype=np.float32)
    with torch.no_grad():
        for step in range(1, MAX_NUM_TIME_STEPS + 1):
            tv = torch.full((B,), TIME_STEP_SIZE * step / TIME_HORIZON, device=DEVICE)
            out = model(pixel_values=inputs, time=tv)
            u_norm = out.output[:, 0:1]                   # predicted u (normalized)
            preds[:, step - 1] = u_norm[:, 0].cpu().numpy() * STD_U + MEAN_U
            inputs = torch.cat([u_norm, inputs[:, 1:2]], dim=1)   # feed prediction back
    print("  Rollout complete. Computing error-growth curve ...")
    errs = np.zeros((B, MAX_NUM_TIME_STEPS))
    for k in range(MAX_NUM_TIME_STEPS):
        errs[:, k] = relative_lp_error(preds[:, k][:, None], truths[:, k][:, None],
            p=1, return_percent=True).flatten()
    curve = errs.mean(axis=0)
    print("\n  Autoregressive relative L1 error (%) by rollout step:")
    for k in range(MAX_NUM_TIME_STEPS):
        print(f"    step {k+1:2d} (t={TIME_STEP_SIZE*(k+1):2d}) -> {curve[k]:7.3f}%")
    return preds, truths, errs, curve

# === Step 6: Visualize error growth + filmstrip ===
def visualize(tf_curve, ar_curve, ar_errs, preds, truths):
    print("\n" + "=" * 70)
    print("[Step 6] Visualize Error Growth & Rollout Filmstrip")
    print("=" * 70)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    steps = np.arange(1, MAX_NUM_TIME_STEPS + 1) * TIME_STEP_SIZE

    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    ax.plot(steps, tf_curve, "o-", label="Teacher-forced (true input each step)", color="steelblue")
    ax.plot(steps, ar_curve, "s-", label="Autoregressive (own prediction fed back)", color="firebrick")
    ax.fill_between(steps, ar_curve - ar_errs.std(axis=0), ar_curve + ar_errs.std(axis=0),
        color="firebrick", alpha=0.15)
    ax.set_xlabel("Time t"); ax.set_ylabel("Relative L1 Error (%)")
    ax.set_title("Error Growth: Teacher-Forced vs Autoregressive Rollout")
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    p1 = os.path.join(RESULTS_DIR, "rollout_error_growth.png")
    plt.savefig(p1, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Saved: {p1}")

    # Filmstrip: test trajectory 0 at several rollout steps
    rows = sorted(set([0, 2, 4, 6, 8, MAX_NUM_TIME_STEPS - 1]))[:6]
    fig, axes = plt.subplots(len(rows), 3, figsize=(12, 3.4 * len(rows)))
    if len(rows) == 1: axes = axes[np.newaxis, :]
    vmax = max(abs(truths[0, rows].max()), abs(truths[0, rows].min())); vmin = -vmax
    for r, k in enumerate(rows):
        im = axes[r,0].imshow(truths[0, k], cmap="RdBu_r", origin="lower", aspect="auto", vmin=vmin, vmax=vmax)
        axes[r,0].set_title(f"Truth u (t={TIME_STEP_SIZE*(k+1)})" if r == 0 else "")
        plt.colorbar(im, ax=axes[r,0], fraction=0.046, pad=0.04)
        im = axes[r,1].imshow(preds[0, k], cmap="RdBu_r", origin="lower", aspect="auto", vmin=vmin, vmax=vmax)
        axes[r,1].set_title("Rolled-out prediction" if r == 0 else "")
        plt.colorbar(im, ax=axes[r,1], fraction=0.046, pad=0.04)
        im = axes[r,2].imshow(np.abs(preds[0, k] - truths[0, k]), cmap="hot", origin="lower", aspect="auto")
        axes[r,2].set_title(f"|Error| ({ar_errs[0, k]:.1f}%)" if r == 0 else "")
        plt.colorbar(im, ax=axes[r,2], fraction=0.046, pad=0.04)
    plt.suptitle("Autoregressive Rollout Filmstrip (test trajectory 0)", fontsize=13, y=1.0)
    plt.tight_layout()
    p2 = os.path.join(RESULTS_DIR, "rollout_filmstrip.png")
    plt.savefig(p2, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Saved: {p2}")

# === Main ===
def main():
    print("=" * 70)
    print("Autoregressive Rollout Tutorial (Wave-Layer .out)")
    print(f"  Model: Poseidon-T | Dataset: wave.Layer.out | Device: {DEVICE}")
    if torch.cuda.is_available():
        gm = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"  GPU: {torch.cuda.get_device_name(0)} ({gm:.1f} GB)")
    print("=" * 70)

    assembled = ensure_data()

    print("\n" + "=" * 70)
    print("[Step 2] Load Datasets (wave.Layer.out: 10 transitions x dt=2)")
    print("=" * 70)
    train_ds = get_dataset(dataset=DATASET_NAME, which="train",
        num_trajectories=NUM_TRAJECTORIES, data_path=DATA_DIR)
    val_ds = get_dataset(dataset=DATASET_NAME, which="val",
        num_trajectories=NUM_TRAJECTORIES, data_path=DATA_DIR)
    test_ds = get_dataset(dataset=DATASET_NAME, which="test",
        num_trajectories=NUM_TRAJECTORIES, data_path=DATA_DIR,
        allowed_time_transitions=[1])     # exactly one transition per position
    print(f"  Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")

    model = load_model(train_ds)
    optimizer = build_optimizer(model)
    model = finetune(model, train_ds, val_ds, optimizer, NUM_EPOCHS)

    tf_curve = evaluate_teacher_forced(model, test_ds)
    preds, truths, ar_errs, ar_curve = autoregressive_rollout(model, assembled)
    visualize(tf_curve, ar_curve, ar_errs, preds, truths)

    print("\n" + "=" * 70)
    print("Rollout Tutorial Complete!")
    print(f"  Results: {RESULTS_DIR}/")
    print(f"  Checkpoint: {CHECKPOINT_DIR}/rollout_finetuned.pt")
    print("=" * 70)

if __name__ == "__main__":
    main()




