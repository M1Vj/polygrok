"""Burst B07: Matched-Architecture MEM-M Capacity Scaling Law M_c(d) across all 7 widths d in [32..256].

Exact MEM-M unit definition: M explicitly counts M individual random 1-bit key-value associations
{(x_m, u_mem), y_m}_{m=1}^M in the exact same TwoBlockResidualMLP (D=96) as TASK-XOR-K.
Tests both parameter-limit low-WD (lambda=0.01) AND matched-WD (lambda=0.5) memorization capacity.
"""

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
from polygrok.trainers import train_batched_mem_m

OUT_DIR = Path(os.environ.get("POLYGROK_OUT_DIR", str(REPO_ROOT / "results" / "manifests")))
OUT_DIR.mkdir(parents=True, exist_ok=True)
T_START = time.monotonic()
DEADLINE = T_START + 2200.0

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
print(f"[B07] Starting MEM-M Matched Capacity across 7 widths on {device} ({gpu_name})", flush=True)

# 2-block MLP params: P(d) = 16*d^2 + 109*d. Memorization capacity is typically ~0.5x to 2x P(d) bits.
# Center M grid cleanly around [0.15 * P(d) .. 2.5 * P(d)]
def _m_grid_for_d(d: int) -> list[int]:
    p_d = 16 * d * d + 109 * d
    mults = [0.10, 0.20, 0.35, 0.55, 0.80, 1.15, 1.60, 2.20, 3.00]
    return [max(256, int(round(p_d * m / 64.0) * 64)) for m in mults]

widths = [32, 48, 64, 96, 128, 192, 256]
runs_low_wd = []
for d_val in widths:
    if time.monotonic() >= DEADLINE - 400:
        break
    m_list = _m_grid_for_d(d_val)
    # Run in chunks of 15 models (3 seeds x 5 M values) for fast VRAM-safe batching
    all_cfgs = [{"M": m, "seed": s} for m in m_list for s in (0, 1, 2)]
    d_runs = []
    for i in range(0, len(all_cfgs), 15):
        if time.monotonic() >= DEADLINE - 400:
            break
        chunk = all_cfgs[i : i + 15]
        res = train_batched_mem_m(
            chunk,
            D=96,
            d=d_val,
            steps=14_000 if d_val <= 128 else 18_000,
            batch_size=1024 if d_val <= 128 else 2048,
            lr=3e-3,
            weight_decay=0.01,
            use_layernorm=True,
            eval_every=2000,
            device=device,
            deadline_monotonic=DEADLINE - 350,
        )
        d_runs.extend(res)
    runs_low_wd.extend(d_runs)
    rates = [float(np.mean([r["memorized_95"] for r in d_runs if r["config"]["M"] == m])) for m in m_list]
    fit = fit_logistic_kc(m_list, rates)
    print(f"[B07-wd0.01] d={d_val:3d} M_c={fit['K_c']:,.0f} rates={[round(x,2) for x in rates]}", flush=True)

# Also measure matched-WD (wd=0.3) memorization capacity on d in {32, 64, 96, 128, 192}
runs_matched_wd = []
for d_val in [32, 64, 96, 128, 192]:
    if time.monotonic() >= DEADLINE - 60:
        break
    p_d = 16 * d_val * d_val + 109 * d_val
    m_list = [max(256, int(round(p_d * mult / 64.0) * 64)) for mult in (0.05, 0.12, 0.25, 0.50, 0.85, 1.30)]
    cfgs = [{"M": m, "seed": s} for m in m_list for s in (0, 1)]
    res = train_batched_mem_m(
        cfgs,
        D=96,
        d=d_val,
        steps=12_000,
        batch_size=1024,
        lr=3e-3,
        weight_decay=0.3,
        use_layernorm=True,
        eval_every=2000,
        device=device,
        deadline_monotonic=DEADLINE - 30,
    )
    runs_matched_wd.extend(res)
    rates = [float(np.mean([r["memorized_95"] for r in res if r["config"]["M"] == m])) for m in m_list]
    fit = fit_logistic_kc(m_list, rates)
    print(f"[B07-wd0.30] d={d_val:3d} M_c={fit['K_c']:,.0f} rates={[round(x,2) for x in rates]}", flush=True)

# Fit power laws
mc_low_by_d = {}
ds_l, ms_l = [], []
for d_val in widths:
    sub = [r for r in runs_low_wd if r["config"]["d"] == d_val]
    m_list = sorted({r["config"]["M"] for r in sub})
    if len(m_list) >= 3:
        rates = [float(np.mean([r["memorized_95"] for r in sub if r["config"]["M"] == m])) for m in m_list]
        f = fit_logistic_kc(m_list, rates)
        mc_low_by_d[str(d_val)] = f
        ds_l.append(d_val)
        ms_l.append(f["K_c"])
nu_mem_low = fit_power_law_bootstrap(ds_l, ms_l)

mc_match_by_d = {}
ds_m, ms_m = [], []
for d_val in [32, 64, 96, 128, 192]:
    sub = [r for r in runs_matched_wd if r["config"]["d"] == d_val]
    m_list = sorted({r["config"]["M"] for r in sub})
    if len(m_list) >= 3:
        rates = [float(np.mean([r["memorized_95"] for r in sub if r["config"]["M"] == m])) for m in m_list]
        f = fit_logistic_kc(m_list, rates)
        mc_match_by_d[str(d_val)] = f
        ds_m.append(d_val)
        ms_m.append(f["K_c"])
nu_mem_match = fit_power_law_bootstrap(ds_m, ms_m) if len(ds_m) >= 3 else {}

out_path = write_manifest(
    OUT_DIR / "B07_mem_m_matched_capacity.json",
    burst_id="B07_MemM_MatchedCapacity",
    payload={
        "unit_definition": "M individual random 1-bit key-value associations {(x_m, u_mem), y_m}",
        "runs_low_wd": runs_low_wd,
        "runs_matched_wd": runs_matched_wd,
        "mc_low_wd_by_d": mc_low_by_d,
        "mc_matched_wd_by_d": mc_match_by_d,
        "nu_mem_low_wd": nu_mem_low,
        "nu_mem_matched_wd": nu_mem_match,
    },
    metadata={"gpu": gpu_name, "elapsed_sec": round(time.monotonic() - T_START, 2), "D": 96},
)
print(f"[B07] DONE in {time.monotonic() - T_START:.1f}s -> {out_path} | nu_mem={nu_mem_low}", flush=True)
