"""Burst B05: SPARSE-CIRCUIT-K (D=128, s in {3, 4, 6}) direct gradient-trained Adler-Shavit/Hanni scaling law."""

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

from polygrok.manifest import write_manifest
from polygrok.metrics import fit_logistic_kc, fit_power_law_bootstrap
from polygrok.trainers import train_sparse_circuit

OUT_DIR = Path(os.environ.get("POLYGROK_OUT_DIR", str(REPO_ROOT / "results" / "manifests")))
OUT_DIR.mkdir(parents=True, exist_ok=True)
T_START = time.monotonic()
DEADLINE = T_START + 2200.0

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
print(f"[B05] Starting SPARSE-CIRCUIT-K on {device} ({gpu_name})", flush=True)

# Sweep 6 widths x K grid x 3 seeds for primary sparsity s=4, plus s in {3, 6} sensitivity at d in {24, 48, 64}
primary_grid = {
    16: [8, 16, 24, 36, 48, 64, 96],
    24: [16, 24, 36, 48, 72, 96, 128],
    32: [16, 32, 48, 72, 96, 128, 192],
    48: [32, 48, 72, 112, 160, 224, 320],
    64: [48, 72, 112, 160, 240, 360, 512],
    96: [64, 112, 192, 288, 432, 640, 960],
}

runs_s4 = []
for d_val, k_list in primary_grid.items():
    for K in k_list:
        if time.monotonic() >= DEADLINE - 400:
            break
        for seed in (0, 1, 2):
            res = train_sparse_circuit(
                D=128,
                K=K,
                d=d_val,
                s=4,
                steps=8_000,
                batch_size=2048,
                lr=2e-3,
                weight_decay=1e-2,
                seed=seed,
                device=device,
            )
            runs_s4.append(res)
    # Print width summary
    sub_d = [r for r in runs_s4 if r["config"]["d"] == d_val]
    if sub_d:
        rates = [
            float(np.mean([r["solved"] for r in sub_d if r["config"]["K"] == k]))
            for k in k_list
            if any(r["config"]["K"] == k for r in sub_d)
        ]
        ks_done = [k for k in k_list if any(r["config"]["K"] == k for r in sub_d)]
        fit_d = fit_logistic_kc(ks_done, rates)
        print(f"[B05-s4] d={d_val:2d} K_c={fit_d['K_c']:.1f} rates={[round(x,2) for x in rates]}", flush=True)

# Sparsity sensitivity check (s=3, s=6) across d in {24, 48, 64}
runs_sens = []
for s_val in (3, 6):
    for d_val in (24, 48, 64):
        k_list = primary_grid[d_val]
        for K in k_list:
            if time.monotonic() >= DEADLINE - 60:
                break
            for seed in (0, 1):
                res = train_sparse_circuit(
                    D=128,
                    K=K,
                    d=d_val,
                    s=s_val,
                    steps=8_000,
                    batch_size=2048,
                    lr=2e-3,
                    weight_decay=1e-2,
                    seed=seed,
                    device=device,
                )
                runs_sens.append(res)

# Fit K_c(d) power law for s=4
kc_by_d = {}
ds_fit, ks_fit = [], []
for d_val, k_list in primary_grid.items():
    ks_done = [k for k in k_list if any(r["config"]["d"] == d_val and r["config"]["K"] == k for r in runs_s4)]
    if len(ks_done) >= 3:
        rates = [
            float(np.mean([r["solved"] for r in runs_s4 if r["config"]["d"] == d_val and r["config"]["K"] == k]))
            for k in ks_done
        ]
        # Also fit soft threshold (active_sign_acc >= 0.90) for robustness
        soft_rates = [
            float(np.mean([r["active_sign_acc"] >= 0.90 for r in runs_s4 if r["config"]["d"] == d_val and r["config"]["K"] == k]))
            for k in ks_done
        ]
        f_strict = fit_logistic_kc(ks_done, rates)
        f_soft = fit_logistic_kc(ks_done, soft_rates)
        kc_by_d[str(d_val)] = {"strict": f_strict, "soft_90": f_soft}
        ds_fit.append(d_val)
        ks_fit.append(f_strict["K_c"])

nu_sim = fit_power_law_bootstrap(ds_fit, ks_fit) if len(ds_fit) >= 3 else {}

out_path = write_manifest(
    OUT_DIR / "B05_sparse_circuit_adlershavit.json",
    burst_id="B05_SparseCircuit_AdlerShavit",
    payload={
        "runs_s4": runs_s4,
        "runs_sparsity_sensitivity": runs_sens,
        "kc_by_d_s4": kc_by_d,
        "nu_sim_fit": nu_sim,
    },
    metadata={"gpu": gpu_name, "elapsed_sec": round(time.monotonic() - T_START, 2), "D": 128},
)
print(f"[B05] DONE in {time.monotonic() - T_START:.1f}s -> {out_path} | nu_sim={nu_sim}", flush=True)
