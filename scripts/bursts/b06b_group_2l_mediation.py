"""Burst B06b: Focused 2-Layer GROUP-K (p=53) + Layer-1 Activation-Patching Mediation contrast."""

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
from polygrok.trainers import train_group_k

OUT_DIR = Path(os.environ.get("POLYGROK_OUT_DIR", str(REPO_ROOT / "results" / "manifests")))
OUT_DIR.mkdir(parents=True, exist_ok=True)
T_START = time.monotonic()
DEADLINE = T_START + 2100.0

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
print(f"[B06b] Starting 2-Layer GROUP-K + Layer-1 Mediation on {gpu_name}", flush=True)

width_grids = {
    32: [1, 2, 4, 6],
    48: [1, 2, 4, 8],
    64: [1, 2, 4, 8],
    128: [1, 2, 4, 8, 12],
}

runs = []
for d_val, k_list in width_grids.items():
    if time.monotonic() >= DEADLINE - 90:
        break
    for K in k_list:
        if time.monotonic() >= DEADLINE - 90:
            break
        for seed in (0, 1):
            res = train_group_k(
                p=53,
                K=K,
                d=d_val,
                num_layers=2,
                steps=22_000,
                batch_size=1024,
                lr=1e-3,
                weight_decay=1.0,
                eval_every=1000,
                seed=seed,
                run_layer1_mediation=(K >= 2),
                device=device,
            )
            runs.append(res)
            print(
                f"[B06b-2L] d={d_val:3d} K={K:2d} s={seed} grok={res['grokked']} "
                f"t_grok={res['t_grok']} val={res['best_val_acc']:.3f} med={res['layer1_mediation']}",
                flush=True,
            )

kc_map = {}
ds_v, ks_v = [], []
for d_val, k_list in width_grids.items():
    sub_d = [r for r in runs if r["config"]["d"] == d_val]
    ks_done = [k for k in k_list if any(r["config"]["K"] == k for r in sub_d)]
    if len(ks_done) >= 3:
        rates = [float(np.mean([r["grokked"] for r in sub_d if r["config"]["K"] == k])) for k in ks_done]
        f = fit_logistic_kc(ks_done, rates)
        kc_map[str(d_val)] = f
        ds_v.append(d_val)
        ks_v.append(f["K_c"])

out_path = write_manifest(
    OUT_DIR / "B06b_group_k_2l_mediation.json",
    burst_id="B06b_GroupK_2L_Mediation",
    payload={
        "runs": runs,
        "fits": {
            "2L": {
                "kc_by_d": kc_map,
                "power_law": fit_power_law_bootstrap(ds_v, ks_v) if len(ds_v) >= 3 else {},
            }
        },
    },
    metadata={"gpu": gpu_name, "elapsed_sec": round(time.monotonic() - T_START, 2), "p": 53},
)
print(f"[B06b] DONE in {time.monotonic() - T_START:.1f}s -> {out_path}", flush=True)
