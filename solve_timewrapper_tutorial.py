"""
TimeWrapper Tutorial (T9) — Steady Data Through the Time-Conditioned Path
==========================================================================

Reuses the Poisson-Gauss dataset already downloaded by Tutorial 2 (zero extra
download) and teaches the `.time` suffix / `TimeWrapper` class:

  scOT's `TimeWrapper` wraps ANY steady (BaseDataset) problem so that every
  sample carries `time = 1.0`, letting you push time-independent data through
  the time-conditioned model path (`use_conditioning=True` + a `time`
  argument in the forward call) — the path originally built for transient PDEs.

This script runs a CONTROLLED COMPARISON on identical data (Poisson-Gauss):
  - Variant A: plain steady dataset, model WITHOUT time conditioning
               (the Tutorial 2 setup).
  - Variant B: `.time`-wrapped dataset, model WITH time conditioning.

Both are finetuned for the same number of epochs on the same trajectories and
evaluated on the same test set. The final bar chart shows which conditioning
strategy fits the data better — a decision you will face for your own PDEs.

Usage:
    E:\\poseidon_env\\Scripts\\python.exe solve_timewrapper_tutorial.py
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
MODEL_NAME = "camlab-ethz/Poseidon-T"
MODEL_MAP_T = {"num_heads":[3,6,12,24],"skip_connections":[2,2,2,0],
    "window_size":16,"patch_size":4,"mlp_ratio":4.0,"depths":[4,4,4,4],"embed_dim":48}
NUM_EPOCHS = 3                      # same budget for BOTH variants (fair comparison)
BATCH_SIZE = 8
LEARNING_RATE = 5e-5
LR_EMBEDDING_RECOVERY = 5e-4
LR_TIME_EMBEDDING = 5e-4
WEIGHT_DECAY = 1e-6
MAX_GRAD_NORM = 5.0
WARMUP_RATIO = 0.0
SEED = 0
DATASET_NAME = "elliptic.poisson.Gaussians"   # .time suffix appended for variant B
NUM_TRAJECTORIES = 128
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Normalization constants (scOT/problems/elliptic/poisson.py)
MEAN_U, STD_U = 0.0005603458434937093, 0.02401226126952699

torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)

# === Model Builder (conditioning flag decides the model variant) ===
def build_model(dataset, use_conditioning):
    tag = "B (TimeWrapper, conditioning)" if use_conditioning else "A (steady, no conditioning)"
    print(f"\n  Building model variant {tag}")
    res = dataset.resolution; ind = dataset.input_dim; outd = dataset.output_dim
    cfg = ScOTConfig(image_size=res, patch_size=MODEL_MAP_T["patch_size"],
        num_channels=ind, num_out_channels=outd, embed_dim=MODEL_MAP_T["embed_dim"],
        depths=MODEL_MAP_T["depths"], num_heads=MODEL_MAP_T["num_heads"],
        skip_connections=MODEL_MAP_T["skip_connections"], window_size=MODEL_MAP_T["window_size"],
        mlp_ratio=MODEL_MAP_T["mlp_ratio"], qkv_bias=True, hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0, drop_path_rate=0.0, hidden_act="gelu",
        use_absolute_embeddings=False, initializer_range=0.02, layer_norm_eps=1e-5,
        p=1, channel_slice_list_normalized_loss=None, residual_model="convnext",
        use_conditioning=use_conditioning, learn_residual=False)
    model = ScOT.from_pretrained(MODEL_NAME, config=cfg, ignore_mismatched_sizes=True)
    model.to(DEVICE)
    return model

def get_param_names(model, forbidden_layers):
    result = []
    for name, module in model.named_modules():
        if module.__class__ in forbidden_layers: continue
        for pn, _ in module.named_parameters(recurse=False):
            result.append(f"{name}.{pn}" if name else pn)
    return result

def build_optimizer(model, use_conditioning):
    ALL_LN = [torch.nn.LayerNorm, LayerNorm, ConditionalLayerNorm]
    decay_params = [n for n in get_param_names(model, ALL_LN) if "bias" not in n]
    time_emb_params = []
    if use_conditioning:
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

def forward_step(model, batch, use_conditioning, compute_loss=True):
    pv = batch["pixel_values"].to(DEVICE, non_blocking=True)
    lb = batch["labels"].to(DEVICE, non_blocking=True)
    kwargs = {"pixel_values": pv}
    if compute_loss: kwargs["labels"] = lb
    if use_conditioning:
        kwargs["time"] = batch["time"].to(DEVICE, non_blocking=True)
    return model(**kwargs), pv, lb

def finetune_variant(model, train_ds, val_ds, use_conditioning, num_epochs):
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=BATCH_SIZE,
        shuffle=True, num_workers=0, pin_memory=True, drop_last=True)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=BATCH_SIZE,
        shuffle=False, num_workers=0, pin_memory=True)
    optimizer = build_optimizer(model, use_conditioning)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer,
        lambda s: max(0.0, 0.5 * (1.0 + math.cos(math.pi * s / max(1, num_epochs * len(train_loader))))))
    print(f"  Train: {len(train_ds)}, Val: {len(val_ds)}, Epochs: {num_epochs}")
    for epoch in range(num_epochs):
        model.train()
        t_sum = 0.0; t0 = time.time()
        for batch in train_loader:
            out, _, _ = forward_step(model, batch, use_conditioning)
            optimizer.zero_grad()
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            optimizer.step(); scheduler.step()
            t_sum += out.loss.item()
        model.eval()
        v_sum = 0.0; v_cnt = 0
        with torch.no_grad():
            for batch in val_loader:
                out, _, _ = forward_step(model, batch, use_conditioning)
                v_sum += out.loss.item(); v_cnt += 1
        print(f"  Epoch {epoch+1}/{num_epochs} | Train: {t_sum/max(1,len(train_loader)):.6f} | "
              f"Val: {v_sum/max(1,v_cnt):.6f} | {time.time()-t0:.1f}s", flush=True)
    return model

def evaluate_variant(model, test_ds, use_conditioning):
    loader = torch.utils.data.DataLoader(test_ds, batch_size=BATCH_SIZE,
        shuffle=False, num_workers=0, pin_memory=True)
    model.eval()
    errs = []
    with torch.no_grad():
        for batch in loader:
            out, _, lb = forward_step(model, batch, use_conditioning, compute_loss=False)
            e = relative_lp_error(out.output.cpu().numpy(), lb.cpu().numpy(),
                p=1, return_percent=True)
            errs.append(e.flatten())
    return np.concatenate(errs)

# === Main: the controlled comparison ===
def main():
    print("=" * 70)
    print("TimeWrapper Tutorial: Steady vs Time-Conditioned Path (Poisson-Gauss)")
    print(f"  Model: Poseidon-T | Device: {DEVICE}")
    if torch.cuda.is_available():
        gm = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"  GPU: {torch.cuda.get_device_name(0)} ({gm:.1f} GB)")
    print("=" * 70)

    # Variant A: plain steady datasets (no .time suffix)
    dsA_train = get_dataset(dataset=DATASET_NAME, which="train",
        num_trajectories=NUM_TRAJECTORIES, data_path=DATA_DIR)
    dsA_val = get_dataset(dataset=DATASET_NAME, which="val",
        num_trajectories=NUM_TRAJECTORIES, data_path=DATA_DIR)
    dsA_test = get_dataset(dataset=DATASET_NAME, which="test",
        num_trajectories=NUM_TRAJECTORIES, data_path=DATA_DIR)
    # Variant B: .time-wrapped datasets (TimeWrapper adds time=1.0 to every sample)
    name_t = DATASET_NAME + ".time"
    dsB_train = get_dataset(dataset=name_t, which="train",
        num_trajectories=NUM_TRAJECTORIES, data_path=DATA_DIR)
    dsB_val = get_dataset(dataset=name_t, which="val",
        num_trajectories=NUM_TRAJECTORIES, data_path=DATA_DIR)
    dsB_test = get_dataset(dataset=name_t, which="test",
        num_trajectories=NUM_TRAJECTORIES, data_path=DATA_DIR)
    sB = dsB_train[0]
    print(f"\n  TimeWrapper sample keys: {sorted(sB.keys())}, time value: {sB['time']}")
    print(f"  Dataset sizes: A train {len(dsA_train)}, B train {len(dsB_train)}")

    print("\n" + "=" * 70)
    print("[Variant A] Steady model, no time conditioning (Tutorial 2 setup)")
    print("=" * 70)
    modelA = build_model(dsA_train, use_conditioning=False)
    modelA = finetune_variant(modelA, dsA_train, dsA_val, False, NUM_EPOCHS)
    errsA = evaluate_variant(modelA, dsA_test, False)
    print(f"  Variant A test relative L1 error: mean {errsA.mean():.4f}% | "
          f"median {np.median(errsA):.4f}%")

    print("\n" + "=" * 70)
    print("[Variant B] TimeWrapper + time-conditioned model (time = 1.0)")
    print("=" * 70)
    modelB = build_model(dsB_train, use_conditioning=True)
    modelB = finetune_variant(modelB, dsB_train, dsB_val, True, NUM_EPOCHS)
    errsB = evaluate_variant(modelB, dsB_test, True)
    print(f"  Variant B test relative L1 error: mean {errsB.mean():.4f}% | "
          f"median {np.median(errsB):.4f}%")

    # Comparison chart
    os.makedirs(RESULTS_DIR, exist_ok=True)
    fig, ax = plt.subplots(1, 1, figsize=(7, 5))
    names = ["A: steady\n(no conditioning)", "B: TimeWrapper\n(conditioning, time=1.0)"]
    means = [errsA.mean(), errsB.mean()]
    medians = [np.median(errsA), np.median(errsB)]
    x = np.arange(2)
    ax.bar(x - 0.15, means, 0.3, label="Mean", color="steelblue")
    ax.bar(x + 0.15, medians, 0.3, label="Median", color="firebrick")
    for i, v in enumerate(means):
        ax.text(i - 0.15, v + 0.05, f"{v:.2f}%", ha="center", fontsize=9)
    for i, v in enumerate(medians):
        ax.text(i + 0.15, v + 0.05, f"{v:.2f}%", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(names)
    ax.set_ylabel("Relative L1 Error (%)")
    ax.set_title("Poisson-Gauss: Steady vs Time-Conditioned Finetuning Path\n"
                 f"({NUM_TRAJECTORIES} trajectories, {NUM_EPOCHS} epochs each)")
    ax.legend(); ax.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    p = os.path.join(RESULTS_DIR, "timewrapper_comparison.png")
    plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close()
    print(f"\n  Saved: {p}")

    winner = "A (steady)" if errsA.mean() < errsB.mean() else "B (TimeWrapper)"
    print(f"  Winner on this dataset: {winner}")
    print("  Takeaway: TimeWrapper exists so time-independent data can ride the")
    print("  conditioned code path when convenient (e.g. mixing steady and")
    print("  transient datasets in one pipeline) — measure both on YOUR data.")

    print("\n" + "=" * 70)
    print("TimeWrapper Tutorial Complete!")
    print(f"  Results: {RESULTS_DIR}/")
    print("=" * 70)

if __name__ == "__main__":
    main()



