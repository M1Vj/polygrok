"""Burst B08: Joint TASK-XOR-K + MEM-M Coupled Crowding Phase Boundary K_c(d, M) (50/50 Batch Ratio)."""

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
from polygrok.metrics import fit_crowding_frontier, fit_logistic_kc
from polygrok.trainers import train_joint_crowding_batch

OUT_DIR = Path(os.environ.get("POLYGROK_OUT_DIR", str(REPO_ROOT / "results" / "manifests")))
OUT_DIR.mkdir(parents=True, exist_ok=True)
T_START = time.monotonic()
DEADLINE = T_START + 2200.0

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

WD = float(os.environ.get("POLYGROK_WD", "0.3"))
N_TR = int(os.environ.get("POLYGROK_NTR", "640"))
LR = float(os.environ.get("POLYGROK_LR", "1.5e-3"))
print(f"[B08] Starting Coupled Algorithm-Memory Crowding Grid on {gpu_name} (ratio=0.5, wd={WD})", flush=True)

# 3 widths x (6 K x 6 M) x 3 seeds; M counts individual random 1-bit KV associations
grids = {
    64: {
        "K": [1, 8, 16, 28, 40, 56],
        "M": [0, 8192, 24576, 49152, 81920, 114688],
    },
    128: {
        "K": [1, 16, 36, 64, 96, 128],
        "M": [0, 32768, 98304, 196608, 327680, 458752],
    },
}

all_runs = []
frontier_fits = {}
for d_val, g in grids.items():
    if time.monotonic() >= DEADLINE - 120:
        break
    cfgs = [{"K": k, "M": m, "seed": s} for m in g["M"] for k in g["K"] for s in (0, 1, 2)]
    d_res = []
    chunk_sz = 18 if d_val <= 128 else 12
    for i in range(0, len(cfgs), chunk_sz):
        if time.monotonic() >= DEADLINE - 120:
            break
        res = train_joint_crowding_batch(
            cfgs[i : i + chunk_sz],
            D=96,
            d=d_val,
            n_tr=N_TR,
            n_val=512,
            steps=35_000,
            batch_size=1024,
            alg_mem_batch_ratio=0.5,
            lr=LR,
            weight_decay=WD,
            use_layernorm=True,
            eval_every=2500,
            device=device,
            deadline_monotonic=DEADLINE - 90,
        )
        d_res.extend(res)
    all_runs.extend(d_res)

    # Fit K_c(d, M) for each M slice
    kc_by_m = {}
    ms_fit, ks_fit = [], []
    for m_val in g["M"]:
        sub = [r for r in d_res if r["config"]["M"] == m_val]
        ks_done = [k for k in g["K"] if any(r["config"]["K"] == k for r in sub)]
        if len(ks_done) >= 3:
            rates = [float(np.mean([r["alg_grokked"] for r in sub if r["config"]["K"] == k])) for k in ks_done]
            f = fit_logistic_kc(ks_done, rates)
            kc_by_m[str(m_val)] = f
            ms_fit.append(m_val)
            ks_fit.append(f["K_c"])
    kc0 = kc_by_m.get("0", {}).get("K_c", max(ks_fit) if ks_fit else 1.0)
    mc0_est = max(g["M"]) * 1.1
    frontier_fits[str(d_val)] = {
        "kc_by_m": kc_by_m,
        "crowding_law": fit_crowding_frontier(ms_fit, ks_fit, Kc0=kc0, Mc0=mc0_est),
    }
    print(f"[B08] d={d_val} frontier={frontier_fits[str(d_val)]['crowding_law']}", flush=True)

out_path = write_manifest(
    OUT_DIR / "B08_algomem_crowding_grid.json",
    burst_id="B08_AlgoMem_Crowding_Grid",
    payload={
        "unit_definition": "M counts individual random 1-bit KV associations; alg_mem_batch_ratio=0.50 (50% TASK-XOR-K, 50% MEM-M)",
        "runs": all_runs,
        "frontier_fits": frontier_fits,
    },
    metadata={"gpu": gpu_name, "elapsed_sec": round(time.monotonic() - T_START, 2)},
)
print(f"[B08] DONE in {time.monotonic() - T_START:.1f}s -> {out_path}", flush=True)
