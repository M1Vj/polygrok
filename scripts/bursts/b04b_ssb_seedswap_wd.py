"""Burst B04b: Fast dedicated SSB Seed-Swap Jaccard Control + WD Sweep (0.3, 1.0, 3.0)."""

from __future__ import annotations

from pathlib import Path
import os
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np
import torch
import torch.nn.functional as F

from polygrok.manifest import write_manifest
from polygrok.metrics import gini_coefficient, hartigan_dip_test, seed_swap_jaccard
from polygrok.models import BatchedTwoBlockResidualMLP
from polygrok.tasks import make_task_xor_k_data
from polygrok.trainers import train_batched_xor_k

OUT_DIR = Path(os.environ.get("POLYGROK_OUT_DIR", str(REPO_ROOT / "results" / "manifests")))
OUT_DIR.mkdir(parents=True, exist_ok=True)
T_START = time.monotonic()
DEADLINE = T_START + 2100.0

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
USE_BF16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
print(f"[B04b] Starting SSB Seed-Swap Jaccard + WD Sweep on {gpu_name}", flush=True)

# 1. Seed-Swap Symmetry-Breaking Control: 5 distinct PRNG init seeds on 100% IDENTICAL task set & train/val split
ssb_runs = []
ssb_jaccard = {}
for d_val, K_ssb in [(32, 32), (64, 56)]:
    if time.monotonic() >= DEADLINE - 400:
        break
    ds = make_task_xor_k_data(D=96, K=K_ssb, d=d_val, degree=2, n_tr=640, n_val=512, seed=0, device=device)
    fx = ds.x_train.reshape(-1, 96)
    fy = (ds.y_train.reshape(-1) + 1.0) * 0.5
    fu = ds.codes.unsqueeze(1).expand(K_ssb, 640, d_val).reshape(-1, d_val)
    bm = BatchedTwoBlockResidualMLP(5, D=96, d=d_val, use_layernorm=True, seeds=[101, 202, 303, 404, 505]).to(device)
    decay_p = [bm.W_x, bm.W_in_1, bm.W_out_1, bm.W_in_2, bm.W_out_2, bm.w_head]
    nodecay_p = [p for p in bm.parameters() if not any(p is dp for dp in decay_p)]
    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": 0.5}, {"params": nodecay_p, "weight_decay": 0.0}],
        lr=1.5e-3,
        betas=(0.9, 0.98),
    )
    xb = torch.empty((5, 1024, 96), device=device)
    ub = torch.empty((5, 1024, d_val), device=device)
    yb = torch.empty((5, 1024), device=device)
    pool = fx.shape[0]
    for step in range(1, 35_001):
        for m in range(5):
            idx = torch.randint(0, pool, (1024,), device=device)
            xb[m], ub[m], yb[m] = fx[idx], fu[idx], fy[idx]
        opt.zero_grad(set_to_none=True)
        if USE_BF16:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = F.binary_cross_entropy_with_logits(bm(xb, ub), yb, reduction="mean") * 5
        else:
            loss = F.binary_cross_entropy_with_logits(bm(xb, ub), yb, reduction="mean") * 5
        loss.backward()
        opt.step()
        if time.monotonic() >= DEADLINE - 300:
            break

    win_sets = []
    with torch.no_grad():
        vx = ds.x_val.reshape(-1, 96)
        vy = ds.y_val.reshape(-1)
        vu = ds.codes.unsqueeze(1).expand(K_ssb, 512, d_val).reshape(-1, d_val)
        for m in range(5):
            sm = bm.extract_single_model(m)
            preds = sm(vx, vu)
            corr = ((preds > 0) == (vy > 0)).float().view(K_ssb, 512).mean(dim=1).cpu().tolist()
            wins = [i for i, a in enumerate(corr) if a >= 0.85]
            win_sets.append(wins)
            dip = hartigan_dip_test(corr, n_boot=500, seed=m)
            ssb_runs.append(
                {
                    "d": d_val,
                    "init_seed": (m + 1) * 101,
                    "K": K_ssb,
                    "n_wins": len(wins),
                    "gini": round(gini_coefficient(corr), 5),
                    "dip": round(dip["dip"], 5),
                    "dip_p": round(dip["p_value"], 5),
                    "win_indices": wins,
                    "per_task_accs": [round(a, 4) for a in corr],
                }
            )
    jac = seed_swap_jaccard(win_sets, K_total=K_ssb)
    ssb_jaccard[f"d{d_val}_K{K_ssb}"] = jac
    print(f"[B04b-SSB] d={d_val} K={K_ssb} n_wins={[len(w) for w in win_sets]} jaccard={jac}", flush=True)

# 2. Weight-Decay Confound Sweep: wd in {0.3, 1.0, 3.0} at d=64
wd_runs = []
for wd_val in (0.3, 1.0, 3.0):
    if time.monotonic() >= DEADLINE - 90:
        break
    cfgs = [{"K": k, "seed": s} for k in (1, 8, 24, 36) for s in (0, 1)]
    res, _ = train_batched_xor_k(
        cfgs,
        D=96,
        d=64,
        degree=2,
        n_tr=640,
        n_val=512,
        steps=35_000,
        batch_size=1024,
        lr=1.5e-3,
        weight_decay=wd_val,
        use_layernorm=True,
        eval_every=1000,
        eq_post_grok_steps=10_000,
        eq_window_steps=10_000,
        device=device,
        deadline_monotonic=DEADLINE - 60,
    )
    wd_runs.extend(res)
    print(f"[B04b-WD] wd={wd_val} completed {len(res)} runs", flush=True)

out_path = write_manifest(
    OUT_DIR / "B04b_ssb_seedswap_wd.json",
    burst_id="B04b_SSB_SeedSwap_WD",
    payload={
        "ssb_seed_swap_runs": ssb_runs,
        "ssb_jaccard": ssb_jaccard,
        "wd_sweep_runs": wd_runs,
    },
    metadata={"gpu": gpu_name, "elapsed_sec": round(time.monotonic() - T_START, 2)},
)
print(f"[B04b] DONE in {time.monotonic() - T_START:.1f}s -> {out_path}", flush=True)
