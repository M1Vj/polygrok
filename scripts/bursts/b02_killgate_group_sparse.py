"""Burst B02: Early Kill-Gate Pilot for GROUP-K (p=53, 1L vs 2L + Mediation), SPARSE-CIRCUIT-K, & SGLD-LLC/DDS Calibration."""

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
from polygrok.metrics import compute_dds, compute_sgld_llc, conditional_activation_rank, spectral_metrics
from polygrok.tasks import make_task_xor_k_data
from polygrok.trainers import train_batched_xor_k, train_group_k, train_sparse_circuit

OUT_DIR = Path(os.environ.get("POLYGROK_OUT_DIR", str(REPO_ROOT / "results" / "manifests")))
OUT_DIR.mkdir(parents=True, exist_ok=True)
T_START = time.monotonic()
DEADLINE = T_START + 2200.0

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
print(f"[B02] Starting on {device} ({gpu_name})", flush=True)

# 1. GROUP-K (p=53) 1L vs 2L Pilot + Layer-1 Activation-Patching Mediation
group_runs = []
for num_layers in (1, 2):
    for d_val in (64, 128):
        for K in (1, 2, 4, 8):
            if time.monotonic() >= DEADLINE - 500:
                break
            for seed in (0, 1):
                res = train_group_k(
                    p=53,
                    K=K,
                    d=d_val,
                    num_layers=num_layers,
                    steps=25_000,
                    batch_size=1024,
                    lr=1e-3,
                    weight_decay=1.0,
                    eval_every=1000,
                    seed=seed,
                    run_layer1_mediation=(num_layers == 2 and K >= 2),
                    device=device,
                )
                group_runs.append(res)
                print(
                    f"[B02-GROUP] {num_layers}L d={d_val} K={K} s={seed} grok={res['grokked']} "
                    f"t_grok={res['t_grok']} val={res['best_val_acc']:.3f} med={res['layer1_mediation']}",
                    flush=True,
                )

# 2. SPARSE-CIRCUIT-K (D=128, s=4) Convergence Pilot
sparse_runs = []
for d_val, k_list in [(32, [16, 32, 64, 96, 128]), (64, [32, 64, 128, 192, 256])]:
    for K in k_list:
        if time.monotonic() >= DEADLINE - 300:
            break
        for seed in (0, 1):
            res = train_sparse_circuit(
                D=128,
                K=K,
                d=d_val,
                s=4,
                steps=10_000,
                batch_size=2048,
                lr=2e-3,
                weight_decay=1e-2,
                seed=seed,
                device=device,
            )
            sparse_runs.append(res)
            print(
                f"[B02-SPARSE] d={d_val} K={K:3d} s={seed} solved={res['solved']} "
                f"act_sign={res['active_sign_acc']:.3f} act_r2={res['active_r2']:.3f} inact={res['inactive_exact_acc']:.3f}",
                flush=True,
            )

# 3. SGLD-LLC + DDS + Conditional Activation Rank Calibration (K=1 vs K=16 at d=64, D=96)
slt_calib = []
if time.monotonic() < DEADLINE - 60:
    print("[B02-SLT] Calibrating SGLD-LLC & DDS at K=1 vs K=16 (d=64, D=96)...", flush=True)
    # Train K=1 and K=16 to memorization (~1500 steps) and to equilibrium (~25000 steps)
    for K_val in (1, 16):
        ds = make_task_xor_k_data(D=96, K=K_val, d=64, degree=2, n_tr=1536, n_val=512, seed=0, device=device)
        fx = ds.x_train.reshape(-1, 96)
        fy = ds.y_train.reshape(-1)
        fu = ds.codes.unsqueeze(1).expand(K_val, 1536, 64).reshape(-1, 64)

        # Snapshot 1: memorization checkpoint (step 1500)
        res_mem, mod_mem = train_batched_xor_k(
            [{"K": K_val, "seed": 0}],
            D=96, d=64, n_tr=1536, n_val=512, steps=1500, batch_size=1024, lr=3e-3, weight_decay=0.5,
            use_layernorm=True, eval_every=500, eq_post_grok_steps=100_000, device=device,
        )
        m_mem = mod_mem.extract_single_model(0)
        llc_mem = compute_sgld_llc(m_mem, fx, fu, fy, n_chains=4, n_draws=500, burn_in=100, batch_size=256, seed=0)
        dds_mem = compute_dds(m_mem, fx, fu, fy, n_samples=128)
        act_mem = conditional_activation_rank(m_mem, ds.x_val, ds.codes, max_tasks=min(K_val, 16))
        spec_mem = {k: spectral_metrics(v) for k, v in m_mem.spectral_weight_matrices().items()}

        # Snapshot 2: converged equilibrium checkpoint (step 30000)
        res_eq, mod_eq = train_batched_xor_k(
            [{"K": K_val, "seed": 0}],
            D=96, d=64, n_tr=1536, n_val=512, steps=30_000, batch_size=1024, lr=3e-3, weight_decay=0.5,
            use_layernorm=True, eval_every=1000, eq_post_grok_steps=12_000, device=device,
        )
        m_eq = mod_eq.extract_single_model(0)
        llc_eq = compute_sgld_llc(m_eq, fx, fu, fy, n_chains=4, n_draws=500, burn_in=100, batch_size=256, seed=0)
        dds_eq = compute_dds(m_eq, fx, fu, fy, n_samples=128)
        act_eq = conditional_activation_rank(m_eq, ds.x_val, ds.codes, max_tasks=min(K_val, 16))
        spec_eq = {k: spectral_metrics(v) for k, v in m_eq.spectral_weight_matrices().items()}

        rec = {
            "K": K_val,
            "d": 64,
            "mem_summary": res_mem[0]["summary"],
            "eq_summary": res_eq[0]["summary"],
            "llc_mem": llc_mem,
            "llc_eq": llc_eq,
            "dds_mem": dds_mem,
            "dds_eq": dds_eq,
            "act_mem": act_mem,
            "act_eq": act_eq,
            "spec_mem": spec_mem,
            "spec_eq": spec_eq,
        }
        slt_calib.append(rec)
        print(
            f"[B02-SLT] K={K_val:2d} val_eq={res_eq[0]['summary']['final_val_acc']:.3f} | "
            f"PR(Win1): {spec_mem['W_in_1']['pr']:.2f}->{spec_eq['W_in_1']['pr']:.2f} | "
            f"LLC: {llc_mem['llc_mean']:.2f}->{llc_eq['llc_mean']:.2f} | "
            f"DDS: {dds_mem['dds_active_dim']:.2f}->{dds_eq['dds_active_dim']:.2f} | "
            f"ActRank: {act_mem['act_h1_r_eff']:.2f}->{act_eq['act_h1_r_eff']:.2f}",
            flush=True,
        )

out_path = write_manifest(
    OUT_DIR / "B02_killgate_group_sparse.json",
    burst_id="B02_KillGate_Group1L2L_SparseXOR",
    payload={
        "group_pilot": group_runs,
        "sparse_pilot": sparse_runs,
        "slt_calibration": slt_calib,
    },
    metadata={"gpu": gpu_name, "elapsed_sec": round(time.monotonic() - T_START, 2)},
)
print(f"[B02] DONE in {time.monotonic() - T_START:.1f}s -> {out_path}", flush=True)
