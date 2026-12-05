"""Burst B03d: Dedicated atomic burst for TASK-XOR-K intermediate widths d in {96, 128} (3 seeds, D=96)."""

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
from polygrok.metrics import fit_logistic_kc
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
print(f"[B03d] Starting TASK-XOR-K d=96, 128 on {gpu_name} (D=96, n_tr={N_TR}, wd={WD}, lr={LR})", flush=True)

width_k_grids = {
    96: [1, 8, 24, 48, 64, 80, 96, 112, 144],
    128: [1, 8, 32, 64, 96, 120, 144, 176, 208],
}

xor_runs = []
kc_by_d = {}
for d_val, k_list in width_k_grids.items():
    if time.monotonic() >= DEADLINE - 90:
        break
    all_cfgs = [{"K": k, "seed": s} for k in k_list for s in (0, 1, 2)]
    d_res = []
    chunk_sz = 15
    for i in range(0, len(all_cfgs), chunk_sz):
        if time.monotonic() >= DEADLINE - 90:
            break
        res, _ = train_batched_xor_k(
            all_cfgs[i : i + chunk_sz],
            D=96,
            d=d_val,
            degree=2,
            n_tr=N_TR,
            n_val=512,
            steps=40_000,
            batch_size=1024,
            lr=LR,
            weight_decay=WD,
            use_layernorm=True,
            eval_every=1000,
            eq_post_grok_steps=10_000,
            eq_window_steps=10_000,
            device=device,
            deadline_monotonic=DEADLINE - 60,
        )
        d_res.extend(res)
    xor_runs.extend(d_res)
    ks_done = [k for k in k_list if any(r["config"]["K"] == k for r in d_res)]
    if ks_done:
        rates = [float(np.mean([r["summary"]["grokked"] for r in d_res if r["config"]["K"] == k])) for k in ks_done]
        kc_by_d[str(d_val)] = fit_logistic_kc(ks_done, rates)
        print(f"[B03d] d={d_val:3d} K_c={kc_by_d[str(d_val)]['K_c']:.1f} rates={[round(x,2) for x in rates]}", flush=True)

out_path = write_manifest(
    OUT_DIR / "B03d_taskxor_maingrid_d96_128.json",
    burst_id="B03d_TaskXOR_MainGrid_d96_128",
    payload={
        "xor_runs": xor_runs,
        "kc_by_d": kc_by_d,
        "hyperparams": {"D": 96, "n_tr": N_TR, "wd": WD, "lr": LR},
    },
    metadata={"gpu": gpu_name, "elapsed_sec": round(time.monotonic() - T_START, 2)},
)
print(f"[B03d] DONE in {time.monotonic() - T_START:.1f}s -> {out_path}", flush=True)
