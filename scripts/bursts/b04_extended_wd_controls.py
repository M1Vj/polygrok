"""Burst B04: Extended-Horizon Critical Slowing Down (160k steps), WD Sweep, No-LN Full, Shared-Basis, & Seed-Swap SSB."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np
import torch

from polygrok.manifest import write_manifest
from polygrok.metrics import fit_critical_slowing_down, seed_swap_jaccard
from polygrok.trainers import train_batched_xor_k

OUT_DIR = Path(os.environ.get("POLYGROK_OUT_DIR", str(REPO_ROOT / "results" / "manifests")))
OUT_DIR.mkdir(parents=True, exist_ok=True)
T_START = time.monotonic()
DEADLINE = T_START + 2200.0

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

WD = float(os.environ.get("POLYGROK_WD", "0.5"))
N_TR = int(os.environ.get("POLYGROK_NTR", "640"))
LR = float(os.environ.get("POLYGROK_LR", "1.5e-3"))
print(f"[B04] Starting Extended-Horizon + Controls on {gpu_name} (D=96, n_tr={N_TR}, wd={WD})", flush=True)

# 1. Extended 160k-step Critical Slowing Down (Law 2: t_grok = t0 * (1 - K / Kc_dyn)^(-gamma))
csd_runs = []
csd_fits = {}
csd_grids = {
    32: [1, 4, 8, 12, 16, 20, 22, 24, 26, 28],
    64: [1, 4, 12, 20, 28, 34, 40, 44, 48, 56],
}
for d_val, k_list in csd_grids.items():
    if time.monotonic() >= DEADLINE - 900:
        break
    cfgs = [{"K": k, "seed": s} for k in k_list for s in (0, 1, 2)]
    res, _ = train_batched_xor_k(
        cfgs,
        D=96,
        d=d_val,
        degree=2,
        n_tr=N_TR,
        n_val=512,
        steps=160_000,
        batch_size=1024,
        lr=LR,
        weight_decay=WD,
        use_layernorm=True,
        eval_every=1000,
        eq_post_grok_steps=12_000,
        eq_window_steps=10_000,
        device=device,
        deadline_monotonic=DEADLINE - 850,
    )
    csd_runs.extend(res)
    ks_fit, ts_fit = [], []
    for k in k_list:
        ts = [r["summary"]["t_grok"] for r in res if r["config"]["K"] == k and r["summary"]["t_grok"] is not None]
        if len(ts) >= 2:
            ks_fit.append(k)
            ts_fit.append(float(np.mean(ts)))
    csd_fits[str(d_val)] = fit_critical_slowing_down(ks_fit, ts_fit)
    print(f"[B04-CSD] d={d_val} fit={csd_fits[str(d_val)]}", flush=True)

# 2. Weight-Decay Confound Sweep: lambda in {0.1, 0.3, 1.0, 3.0} at d=64
wd_runs = []
for wd_val in (0.1, 0.3, 1.0, 3.0):
    if time.monotonic() >= DEADLINE - 550:
        break
    cfgs = [{"K": k, "seed": s} for k in (1, 4, 16, 32, 48) for s in (0, 1)]
    res, _ = train_batched_xor_k(
        cfgs,
        D=96,
        d=64,
        degree=2,
        n_tr=N_TR,
        n_val=512,
        steps=45_000,
        batch_size=1024,
        lr=LR,
        weight_decay=wd_val,
        use_layernorm=True,
        eval_every=1000,
        eq_post_grok_steps=12_000,
        eq_window_steps=10_000,
        device=device,
        deadline_monotonic=DEADLINE - 500,
    )
    wd_runs.extend(res)
    print(f"[B04-WD] wd={wd_val} completed {len(res)} runs", flush=True)

# 3. No-LayerNorm Full Contrast across d in {32, 64, 128} (converged t_eq)
noln_runs = []
for d_val, k_list in [(32, [1, 4, 12, 24]), (64, [1, 4, 16, 32, 48]), (128, [1, 4, 24, 64, 96])]:
    if time.monotonic() >= DEADLINE - 300:
        break
    cfgs = [{"K": k, "seed": s} for k in k_list for s in (0, 1, 2)]
    res, _ = train_batched_xor_k(
        cfgs,
        D=96,
        d=d_val,
        degree=2,
        n_tr=N_TR,
        n_val=512,
        steps=50_000,
        batch_size=1024,
        lr=LR,
        weight_decay=WD,
        use_layernorm=False,
        eval_every=1000,
        eq_post_grok_steps=12_000,
        eq_window_steps=10_000,
        device=device,
        deadline_monotonic=DEADLINE - 260,
    )
    noln_runs.extend(res)
    print(f"[B04-NoLN] d={d_val} completed {len(res)} runs", flush=True)

# 4. Shared-Basis Positive Control (proves wall vanishes & Delta PR < 0 when orthogonality removed)
shared_runs = []
if time.monotonic() < DEADLINE - 180:
    cfgs = [{"K": k, "seed": s, "shared_basis": True} for k in (1, 16, 48, 96, 160) for s in (0, 1, 2)]
    shared_runs, _ = train_batched_xor_k(
        cfgs,
        D=96,
        d=64,
        degree=2,
        n_tr=N_TR,
        n_val=512,
        steps=35_000,
        batch_size=1024,
        lr=LR,
        weight_decay=WD,
        use_layernorm=True,
        eval_every=1000,
        eq_post_grok_steps=10_000,
        eq_window_steps=10_000,
        device=device,
        deadline_monotonic=DEADLINE - 140,
    )
    print(f"[B04-SharedBasis] completed {len(shared_runs)} runs", flush=True)

# 5. Seed-Swap Symmetry-Breaking Control: 5 init seeds on 100% IDENTICAL task set & split near K_c
# Using identical data_seed=0 by building 5 runs at K=48, 64 on d=64 where only model init differs
ssb_runs = []
ssb_jaccard = {}
if time.monotonic() < DEADLINE - 60:
    # Train 5 different model init seeds on identical dataset seed=0 for K in {48, 64} at d=64
    for K_ssb in (48, 64):
        cfgs = [{"K": K_ssb, "seed": 0, "init_seed_tag": s} for s in range(5)]
        # Make distinct init seeds by varying BatchedTwoBlockResidualMLP seeds manually via distinct cfg seed
        # Wait: train_batched_xor_k uses cfg["seed"] for BOTH data & init! So run single shared dataset directly:
        from polygrok.models import BatchedTwoBlockResidualMLP
        from polygrok.tasks import make_task_xor_k_data
        from polygrok.metrics import gini_coefficient, hartigan_dip_test
        import torch.nn.functional as F

        ds = make_task_xor_k_data(D=96, K=K_ssb, d=64, degree=2, n_tr=N_TR, n_val=512, seed=0, device=device)
        fx = ds.x_train.reshape(-1, 96)
        fy = (ds.y_train.reshape(-1) + 1.0) * 0.5
        fu = ds.codes.unsqueeze(1).expand(K_ssb, N_TR, 64).reshape(-1, 64)
        bm = BatchedTwoBlockResidualMLP(5, D=96, d=64, use_layernorm=True, seeds=[10, 20, 30, 40, 50]).to(device)
        decay_p = [bm.W_x, bm.W_in_1, bm.W_out_1, bm.W_in_2, bm.W_out_2, bm.w_head]
        nodecay_p = [p for p in bm.parameters() if not any(p is dp for dp in decay_p)]
        opt = torch.optim.AdamW(
            [{"params": decay_p, "weight_decay": WD}, {"params": nodecay_p, "weight_decay": 0.0}],
            lr=LR, betas=(0.9, 0.98),
        )
        xb = torch.empty((5, 1024, 96), device=device)
        ub = torch.empty((5, 1024, 64), device=device)
        yb = torch.empty((5, 1024), device=device)
        pool = fx.shape[0]
        for step in range(1, 35_001):
            for m in range(5):
                idx = torch.randint(0, pool, (1024,), device=device)
                xb[m], ub[m], yb[m] = fx[idx], fu[idx], fy[idx]
            opt.zero_grad(set_to_none=True)
            if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss = F.binary_cross_entropy_with_logits(bm(xb, ub), yb, reduction="mean") * 5
            else:
                loss = F.binary_cross_entropy_with_logits(bm(xb, ub), yb, reduction="mean") * 5
            loss.backward()
            opt.step()
            if time.monotonic() >= DEADLINE - 20:
                break

        # Evaluate per-task validation accuracy for all 5 seeds on identical held-out split
        win_sets = []
        seed_entries = []
        with torch.no_grad():
            vx = ds.x_val.reshape(-1, 96)
            vy = ds.y_val.reshape(-1)
            vu = ds.codes.unsqueeze(1).expand(K_ssb, 512, 64).reshape(-1, 64)
            for m in range(5):
                sm = bm.extract_single_model(m)
                preds = sm(vx, vu)
                corr = ((preds > 0) == (vy > 0)).float().view(K_ssb, 512).mean(dim=1).cpu().tolist()
                wins = [i for i, a in enumerate(corr) if a >= 0.85]
                win_sets.append(wins)
                dip = hartigan_dip_test(corr, n_boot=500, seed=m)
                seed_entries.append({
                    "init_seed": (m + 1) * 10,
                    "K": K_ssb,
                    "n_wins": len(wins),
                    "gini": round(gini_coefficient(corr), 5),
                    "dip": round(dip["dip"], 5),
                    "dip_p": round(dip["p_value"], 5),
                    "win_indices": wins,
                    "per_task_accs": [round(a, 4) for a in corr],
                })
        jac = seed_swap_jaccard(win_sets, K_total=K_ssb)
        ssb_runs.extend(seed_entries)
        ssb_jaccard[str(K_ssb)] = jac
        print(f"[B04-SSB] K={K_ssb} jaccard={jac}", flush=True)

out_path = write_manifest(
    OUT_DIR / "B04_extended_wd_noln_controls.json",
    burst_id="B04_TaskXOR_ExtendedHorizon_WD",
    payload={
        "csd_runs": csd_runs,
        "csd_fits": csd_fits,
        "wd_sweep_runs": wd_runs,
        "noln_runs": noln_runs,
        "shared_basis_runs": shared_runs,
        "ssb_seed_swap_runs": ssb_runs,
        "ssb_jaccard": ssb_jaccard,
    },
    metadata={"gpu": gpu_name, "elapsed_sec": round(time.monotonic() - T_START, 2)},
)
print(f"[B04] DONE in {time.monotonic() - T_START:.1f}s -> {out_path}", flush=True)
