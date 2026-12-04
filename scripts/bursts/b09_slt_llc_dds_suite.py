"""Burst B09: Full SGLD-LLC + Fisher-Gram DDS + Conditional Activation Rank + Random-Spectrum & SVD-Truncation Controls."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import time

sys.path.insert(0, "/content/polygrok/src")

import numpy as np
import torch

from polygrok.manifest import write_manifest
from polygrok.metrics import (
    compute_dds,
    compute_sgld_llc,
    conditional_activation_rank,
    norm_matched_random_spectrum_control,
    spectral_metrics,
    svd_truncation_control,
)
from polygrok.tasks import make_task_xor_k_data
from polygrok.trainers import train_batched_xor_k

OUT_DIR = Path("/content/polygrok/results/manifests")
OUT_DIR.mkdir(parents=True, exist_ok=True)
T_START = time.monotonic()
DEADLINE = T_START + 2200.0

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

WD = float(os.environ.get("POLYGROK_WD", "0.5"))
N_TR = int(os.environ.get("POLYGROK_NTR", "1536"))
print(f"[B09] Starting Full SLT-LLC, DDS, Cond-Act-Rank & Controls Suite on {gpu_name}", flush=True)


def _eval_model_val(model, ds) -> float:
    model.eval()
    with torch.no_grad():
        K = ds.K
        n_v = ds.x_val.shape[1]
        vx = ds.x_val.reshape(-1, ds.D)
        vy = ds.y_val.reshape(-1)
        vu = ds.codes.unsqueeze(1).expand(K, n_v, ds.d).reshape(-1, ds.d)
        logits = model(vx, vu)
        return float(((logits > 0.0) == (vy > 0.0)).float().mean().item())


# Sweep 3 widths x (sub-superposition Pi < 1 through superposition Pi > 1) x both LN=True and LN=False
suite_specs = [
    # (d, K_list, use_ln)
    (32, [1, 2, 8, 16, 24], True),
    (64, [1, 2, 8, 24, 40], True),
    (64, [1, 2, 16, 32], False),  # Mandatory No-LN SLT/DDS decoupling verification!
    (128, [1, 4, 24, 64], True),
]

records = []
for d_val, k_list, use_ln in suite_specs:
    for K_val in k_list:
        if time.monotonic() >= DEADLINE - 90:
            break
        ds = make_task_xor_k_data(D=96, K=K_val, d=d_val, degree=2, n_tr=N_TR, n_val=512, seed=0, device=device)
        fx = ds.x_train.reshape(-1, 96)
        fy = ds.y_train.reshape(-1)
        fu = ds.codes.unsqueeze(1).expand(K_val, N_TR, d_val).reshape(-1, d_val)

        # Stage 1: Memorization checkpoint (1500 steps)
        res_mem, bm_mem = train_batched_xor_k(
            [{"K": K_val, "seed": 0}],
            D=96, d=d_val, n_tr=N_TR, n_val=512, steps=1500, batch_size=1024, lr=3e-3, weight_decay=WD,
            use_layernorm=use_ln, eval_every=500, eq_post_grok_steps=100_000, device=device,
        )
        m_mem = bm_mem.extract_single_model(0)
        llc_mem = compute_sgld_llc(m_mem, fx, fu, fy, n_chains=4, n_draws=800, burn_in=200, batch_size=256, seed=0)
        dds_mem = compute_dds(m_mem, fx, fu, fy, n_samples=128)
        act_mem = conditional_activation_rank(m_mem, ds.x_val, ds.codes, max_tasks=min(K_val, 16))
        spec_mem = {k: spectral_metrics(v, max_rank_bound=(96 + K_val if k == "W_in_1" else d_val)) for k, v in m_mem.spectral_weight_matrices().items()}

        # Stage 2: Converged-equilibrium checkpoint (up to 45k steps, >=12k post-grok)
        res_eq, bm_eq = train_batched_xor_k(
            [{"K": K_val, "seed": 0}],
            D=96, d=d_val, n_tr=N_TR, n_val=512, steps=45_000, batch_size=1024, lr=3e-3, weight_decay=WD,
            use_layernorm=use_ln, eval_every=1000, eq_post_grok_steps=12_000, eq_window_steps=10_000, device=device,
        )
        m_eq = bm_eq.extract_single_model(0)
        llc_eq = compute_sgld_llc(m_eq, fx, fu, fy, n_chains=4, n_draws=800, burn_in=200, batch_size=256, seed=0)
        dds_eq = compute_dds(m_eq, fx, fu, fy, n_samples=128)
        act_eq = conditional_activation_rank(m_eq, ds.x_val, ds.codes, max_tasks=min(K_val, 16))
        spec_eq = {k: spectral_metrics(v, max_rank_bound=(96 + K_val if k == "W_in_1" else d_val)) for k, v in m_eq.spectral_weight_matrices().items()}

        # Stage 3: Negative Controls on Equilibrium Model (Norm-Matched Random Spectrum + SVD Truncation 95% & 80%)
        val_clean = _eval_model_val(m_eq, ds)
        m_rand = norm_matched_random_spectrum_control(m_eq, seed=42)
        val_rand = _eval_model_val(m_rand, ds)
        m_svd95, kept95 = svd_truncation_control(m_eq, energy_keep=0.95)
        val_svd95 = _eval_model_val(m_svd95, ds)
        m_svd80, kept80 = svd_truncation_control(m_eq, energy_keep=0.80)
        val_svd80 = _eval_model_val(m_svd80, ds)

        rec = {
            "d": d_val,
            "K": K_val,
            "use_layernorm": use_ln,
            "grok_summary": res_eq[0]["summary"],
            "spec_mem": spec_mem,
            "spec_eq": spec_eq,
            "llc_mem": llc_mem,
            "llc_eq": llc_eq,
            "dds_mem": dds_mem,
            "dds_eq": dds_eq,
            "act_mem": act_mem,
            "act_eq": act_eq,
            "controls": {
                "val_clean": round(val_clean, 4),
                "val_norm_matched_random_spectrum": round(val_rand, 4),
                "val_svd_95_energy": round(val_svd95, 4),
                "svd_95_kept_ranks": kept95,
                "val_svd_80_energy": round(val_svd80, 4),
                "svd_80_kept_ranks": kept80,
            },
        }
        records.append(rec)
        print(
            f"[B09] d={d_val:3d} K={K_val:2d} LN={int(use_ln)} val={val_clean:.3f} | "
            f"PR(Win1):{spec_mem['W_in_1']['pr']:.1f}->{spec_eq['W_in_1']['pr']:.1f} "
            f"PR(Wout1):{spec_mem['W_out_1']['pr']:.1f}->{spec_eq['W_out_1']['pr']:.1f} | "
            f"LLC:{llc_mem['llc_mean']:.1f}->{llc_eq['llc_mean']:.1f} "
            f"DDS:{dds_mem['dds_active_dim']:.1f}->{dds_eq['dds_active_dim']:.1f} "
            f"Act:{act_mem['act_h1_r_eff']:.1f}->{act_eq['act_h1_r_eff']:.1f} | "
            f"rand={val_rand:.2f} svd80={val_svd80:.2f}",
            flush=True,
        )

out_path = write_manifest(
    OUT_DIR / "B09_slt_llc_dds_controls.json",
    burst_id="B09_SLT_LLC_and_DDS_Suite",
    payload={"records": records},
    metadata={"gpu": gpu_name, "elapsed_sec": round(time.monotonic() - T_START, 2), "D": 96},
)
print(f"[B09] DONE in {time.monotonic() - T_START:.1f}s -> {out_path}", flush=True)
