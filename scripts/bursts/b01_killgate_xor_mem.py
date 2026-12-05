"""Burst B01: Early Kill-Gate Pilot for TASK-XOR-K (D=96, 2-block MLP, LN & No-LN, t_eq) + MEM-M Pilot."""

from __future__ import annotations

import json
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
from polygrok.metrics import fit_logistic_kc, fit_power_law_bootstrap
from polygrok.trainers import train_batched_mem_m, train_batched_xor_k

OUT_DIR = Path(os.environ.get("POLYGROK_OUT_DIR", str(REPO_ROOT / "results" / "manifests")))
OUT_DIR.mkdir(parents=True, exist_ok=True)
T_START = time.monotonic()
DEADLINE = T_START + 2200.0  # Strict <= 36.7m internal guard (burst timeout 2700s)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
print(f"[B01] Starting on {device} ({gpu_name}), D=96 TwoBlockResidualMLP", flush=True)

# Step 1: Fast D=96 hyperparameter calibration (memorize -> grok cleanliness check)
calib_cfgs = [
    {"K": 1, "seed": 0, "n_tr": 1536, "tag": "calib_k1_wd0.5"},
    {"K": 4, "seed": 0, "n_tr": 1536, "tag": "calib_k4_wd0.5"},
    {"K": 1, "seed": 0, "n_tr": 2048, "tag": "calib_k1_n2048"},
    {"K": 4, "seed": 0, "n_tr": 2048, "tag": "calib_k4_n2048"},
]
calib_res_05, _ = train_batched_xor_k(
    calib_cfgs,
    D=96,
    d=64,
    degree=2,
    steps=15_000,
    batch_size=1024,
    lr=3e-3,
    weight_decay=0.5,
    use_layernorm=True,
    eval_every=1000,
    eq_post_grok_steps=4000,
    device=device,
    deadline_monotonic=DEADLINE,
)
calib_res_10, _ = train_batched_xor_k(
    calib_cfgs,
    D=96,
    d=64,
    degree=2,
    steps=15_000,
    batch_size=1024,
    lr=3e-3,
    weight_decay=1.0,
    use_layernorm=True,
    eval_every=1000,
    eq_post_grok_steps=4000,
    device=device,
    deadline_monotonic=DEADLINE,
)
for r in calib_res_05 + calib_res_10:
    c = r["config"]
    s = r["summary"]
    print(
        f"[B01-calib] {c['tag']} wd={c['weight_decay']} grok={s['grokked']} "
        f"t_mem={s['t_mem']} t_grok={s['t_grok']} val={s['final_val_acc']:.3f}",
        flush=True,
    )

# Pick best (wd, n_tr) that groks both K=1 and K=4 cleanly and fastest
def _score_pair(res_list, n_tr_val):
    pair = [r for r in res_list if r["config"]["n_tr"] == n_tr_val]
    if all(r["summary"]["grokked"] for r in pair):
        return sum(r["summary"]["t_grok"] for r in pair)
    return 1e9 - 1e6 * sum(r["summary"]["final_val_acc"] for r in pair)

candidates = [
    (0.5, 1536, _score_pair(calib_res_05, 1536)),
    (0.5, 2048, _score_pair(calib_res_05, 2048)),
    (1.0, 1536, _score_pair(calib_res_10, 1536)),
    (1.0, 2048, _score_pair(calib_res_10, 2048)),
]
candidates.sort(key=lambda x: x[2])
BEST_WD, BEST_NTR, _ = candidates[0]
print(f"[B01] Selected calibrated regime: D=96, n_tr={BEST_NTR}, wd={BEST_WD}, lr=3e-3", flush=True)

# Step 2: Pilot grid across d in {32, 64, 128} x 6-7 K values x 3 seeds (with LN) + DDS/cond_act
pilot_specs = {
    32: [1, 4, 8, 16, 24, 36, 48],
    64: [1, 4, 12, 24, 48, 72, 96],
    128: [1, 4, 16, 36, 72, 128, 192],
}
xor_runs = []
for d_val, k_list in pilot_specs.items():
    if time.monotonic() >= DEADLINE - 180:
        break
    cfgs = [{"K": k, "seed": s} for k in k_list for s in (0, 1, 2)]
    print(f"[B01] Running TASK-XOR-K d={d_val} ({len(cfgs)} models, LN=True)...", flush=True)
    res, _ = train_batched_xor_k(
        cfgs,
        D=96,
        d=d_val,
        degree=2,
        n_tr=BEST_NTR,
        n_val=512,
        steps=45_000,
        batch_size=1024,
        lr=3e-3,
        weight_decay=BEST_WD,
        use_layernorm=True,
        eval_every=1000,
        eq_post_grok_steps=12_000,
        eq_window_steps=10_000,
        compute_dds_at_transitions=(d_val == 64),
        device=device,
        deadline_monotonic=DEADLINE - 240,
    )
    xor_runs.extend(res)
    # Log concise per-K summary
    for k in k_list:
        sub = [r for r in res if r["config"]["K"] == k]
        gr = np.mean([r["summary"]["grokked"] for r in sub])
        va = np.mean([r["summary"]["final_val_acc"] for r in sub])
        dpr_eq = [
            r["summary"]["deltas_eq"]["W_in_1"]["delta_pr"]
            for r in sub
            if "W_in_1" in r["summary"].get("deltas_eq", {})
        ]
        dpr_out_eq = [
            r["summary"]["deltas_eq"]["W_out_1"]["delta_pr"]
            for r in sub
            if "W_out_1" in r["summary"].get("deltas_eq", {})
        ]
        print(
            f"  d={d_val:3d} K={k:3d} grok_rate={gr:.2f} val={va:.3f} "
            f"dPR_eq(Win1)={np.mean(dpr_eq) if dpr_eq else float('nan'):+.2f} "
            f"dPR_eq(Wout1)={np.mean(dpr_out_eq) if dpr_out_eq else float('nan'):+.2f}",
            flush=True,
        )

# Step 3: Mandatory No-LayerNorm ablation at d=64
noln_runs = []
if time.monotonic() < DEADLINE - 180:
    noln_cfgs = [{"K": k, "seed": s} for k in [1, 4, 12, 24, 48, 72] for s in (0, 1, 2)]
    print(f"[B01] Running No-LayerNorm ablation d=64 ({len(noln_cfgs)} models)...", flush=True)
    noln_runs, _ = train_batched_xor_k(
        noln_cfgs,
        D=96,
        d=64,
        degree=2,
        n_tr=BEST_NTR,
        n_val=512,
        steps=45_000,
        batch_size=1024,
        lr=3e-3,
        weight_decay=BEST_WD,
        use_layernorm=False,
        eval_every=1000,
        eq_post_grok_steps=12_000,
        eq_window_steps=10_000,
        compute_dds_at_transitions=True,
        device=device,
        deadline_monotonic=DEADLINE - 120,
    )
    for k in [1, 4, 12, 24, 48, 72]:
        sub = [r for r in noln_runs if r["config"]["K"] == k]
        gr = np.mean([r["summary"]["grokked"] for r in sub])
        dpr_eq = [
            r["summary"]["deltas_eq"]["W_in_1"]["delta_pr"]
            for r in sub
            if "W_in_1" in r["summary"].get("deltas_eq", {})
        ]
        print(
            f"  [No-LN] d=64 K={k:3d} grok_rate={gr:.2f} "
            f"dPR_eq(Win1)={np.mean(dpr_eq) if dpr_eq else float('nan'):+.2f}",
            flush=True,
        )

# Step 4: Matched-architecture MEM-M pilot across d in {32, 64, 128}
mem_runs = []
mem_grids = {
    32: [2000, 4000, 8000, 12000, 18000, 26000],
    64: [8000, 16000, 32000, 48000, 72000, 100000],
    128: [32000, 64000, 128000, 200000, 300000, 420000],
}
for d_val, m_list in mem_grids.items():
    if time.monotonic() >= DEADLINE - 40:
        break
    m_cfgs = [{"M": m, "seed": s} for m in m_list for s in (0, 1)]
    print(f"[B01] Running MEM-M pilot d={d_val} ({len(m_cfgs)} models)...", flush=True)
    m_res = train_batched_mem_m(
        m_cfgs,
        D=96,
        d=d_val,
        steps=10_000,
        batch_size=1024,
        lr=3e-3,
        weight_decay=0.01,
        use_layernorm=True,
        eval_every=1000,
        device=device,
        deadline_monotonic=DEADLINE,
    )
    mem_runs.extend(m_res)
    for m_val in m_list:
        sub = [r for r in m_res if r["config"]["M"] == m_val]
        acc = np.mean([r["best_mem_acc"] for r in sub])
        print(f"  [MEM-M] d={d_val:3d} M={m_val:6d} best_acc={acc:.3f}", flush=True)

# Summarize pilot K_c(d) and M_c(d)
kc_by_d = {}
for d_val, k_list in pilot_specs.items():
    rates = [
        float(np.mean([r["summary"]["grokked"] for r in xor_runs if r["config"]["d"] == d_val and r["config"]["K"] == k]))
        for k in k_list
    ]
    kc_by_d[str(d_val)] = fit_logistic_kc(k_list, rates)

mc_by_d = {}
for d_val, m_list in mem_grids.items():
    rates = [
        float(np.mean([r["memorized_95"] for r in mem_runs if r["config"]["d"] == d_val and r["config"]["M"] == m]))
        for m in m_list
    ]
    mc_by_d[str(d_val)] = fit_logistic_kc(m_list, rates)

nu_alg_pilot = fit_power_law_bootstrap([32, 64, 128], [kc_by_d[str(x)]["K_c"] for x in (32, 64, 128)])
nu_mem_pilot = fit_power_law_bootstrap([32, 64, 128], [mc_by_d[str(x)]["K_c"] for x in (32, 64, 128)])

payload = {
    "calibration": {"best_wd": BEST_WD, "best_n_tr": BEST_NTR, "runs": calib_res_05 + calib_res_10},
    "xor_pilot_ln": xor_runs,
    "xor_pilot_noln": noln_runs,
    "mem_pilot": mem_runs,
    "pilot_fits": {
        "kc_by_d": kc_by_d,
        "mc_by_d": mc_by_d,
        "nu_alg_pilot": nu_alg_pilot,
        "nu_mem_pilot": nu_mem_pilot,
    },
}
out_path = write_manifest(
    OUT_DIR / "B01_killgate_xor_mem.json",
    burst_id="B01_KillGate_TaskXOR_Pilot",
    payload=payload,
    metadata={"gpu": gpu_name, "elapsed_sec": round(time.monotonic() - T_START, 2), "D": 96},
)
print(f"[B01] DONE in {time.monotonic() - T_START:.1f}s -> {out_path}", flush=True)
print(f"[B01] Pilot nu_alg={nu_alg_pilot['nu']:.3f} vs nu_mem={nu_mem_pilot['nu']:.3f}", flush=True)
