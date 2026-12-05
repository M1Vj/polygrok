"""POLYGROK v1.1 Manifest Verification, 4-Law Aggregation, and Summary Table Pipeline.

Loads and SHA-256/privacy-verifies burst manifests (B01-B11), computes aggregated
statistics for Laws 1-4 (gracefully supporting incremental/partial burst arrivals),
and emits:
  - results/manifests/SUMMARY_aggregate.json (SHA-256 verified via write_manifest)
  - results/summary_tables.md (publication-ready markdown summary tables)
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from polygrok.manifest import privacy_scan_text, verify_manifest, write_manifest
from polygrok.metrics import (
    fit_critical_slowing_down,
    fit_crowding_frontier,
    fit_logistic_kc,
    fit_power_law_bootstrap,
)


EXPECTED_BURSTS: Tuple[str, ...] = (
    "B01",
    "B02",
    "B03a",
    "B03b",
    "B04",
    "B05",
    "B06",
    "B07",
    "B08",
    "B09",
    "B10",
    "B11",
)

PRIMARY_MATRICES: Tuple[str, ...] = ("W_in_1", "W_out_1", "W_in_2")
LAW1_WIDTHS: Tuple[int, ...] = (32, 48, 64, 96, 128, 192, 256)
HF_MODELS: Tuple[str, ...] = (
    "EleutherAI/pythia-70m",
    "HuggingFaceTB/SmolLM2-135M",
    "EleutherAI/pythia-160m",
    "Qwen/Qwen2.5-0.5B",
)

_BURST_KEY_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("B03a", re.compile(r"^B03a\b", re.IGNORECASE)),
    ("B03b", re.compile(r"^B03b\b", re.IGNORECASE)),
    ("B03c", re.compile(r"^B03c\b", re.IGNORECASE)),
    ("B03d", re.compile(r"^B03d\b", re.IGNORECASE)),
    ("B01", re.compile(r"^B01\b", re.IGNORECASE)),
    ("B02", re.compile(r"^B02\b", re.IGNORECASE)),
    ("B04b", re.compile(r"^B04b\b", re.IGNORECASE)),
    ("B04", re.compile(r"^B04\b", re.IGNORECASE)),
    ("B05", re.compile(r"^B05\b", re.IGNORECASE)),
    ("B06b", re.compile(r"^B06b\b", re.IGNORECASE)),
    ("B06", re.compile(r"^B06\b", re.IGNORECASE)),
    ("B07", re.compile(r"^B07\b", re.IGNORECASE)),
    ("B08", re.compile(r"^B08\b", re.IGNORECASE)),
    ("B09", re.compile(r"^B09\b", re.IGNORECASE)),
    ("B10c", re.compile(r"^B10c\b", re.IGNORECASE)),
    ("B10b", re.compile(r"^B10b\b", re.IGNORECASE)),
    ("B10", re.compile(r"^B10\b", re.IGNORECASE)),
    ("B11", re.compile(r"^B11\b", re.IGNORECASE)),
)


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert numpy types and replace NaN/Inf with None for strict JSON."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, (np.integer, int)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _safe_mean(vals: Sequence[float]) -> Optional[float]:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return float(np.mean(clean)) if clean else None


def _safe_std(vals: Sequence[float]) -> Optional[float]:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return float(np.std(clean)) if clean else None


def _fmt(val: Optional[float], digits: int = 3, signed: bool = False) -> str:
    if val is None or not math.isfinite(val):
        return "—"
    return f"{val:+.{digits}f}" if signed else f"{val:.{digits}f}"


def classify_burst_key(burst_id: str, filename: str = "") -> Optional[str]:
    """Map a manifest's burst_id or filename to its canonical key in EXPECTED_BURSTS."""
    candidates = [burst_id.split("_")[0] if burst_id else "", Path(filename).stem.split("_")[0] if filename else ""]
    for cand in candidates:
        for key, pat in _BURST_KEY_PATTERNS:
            if pat.match(cand):
                return key
    return None


def _bootstrap_exponent_gap(
    x_alg: Sequence[float],
    y_alg: Sequence[float],
    x_mem: Sequence[float],
    y_mem: Sequence[float],
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Optional[float]]:
    """Bootstrap 95% CI for Delta nu = nu_mem - nu_alg."""
    xa, ya = np.asarray(x_alg, dtype=np.float64), np.asarray(y_alg, dtype=np.float64)
    xm, ym = np.asarray(x_mem, dtype=np.float64), np.asarray(y_mem, dtype=np.float64)
    ma = (xa > 0) & (ya > 0)
    mm = (xm > 0) & (ym > 0)
    if ma.sum() < 2 or mm.sum() < 2:
        return {"delta_nu": None, "ci_low": None, "ci_high": None, "p_gap_gt_zero": None}

    lxa, lya = np.log(xa[ma]), np.log(ya[ma])
    lxm, lym = np.log(xm[mm]), np.log(ym[mm])
    nu_a = float(np.polyfit(lxa, lya, 1)[0])
    nu_m = float(np.polyfit(lxm, lym, 1)[0])
    point_gap = nu_m - nu_a

    rng = np.random.default_rng(seed)
    gaps: List[float] = []
    for _ in range(n_boot):
        ia = rng.integers(0, lxa.size, size=lxa.size)
        im = rng.integers(0, lxm.size, size=lxm.size)
        if np.unique(lxa[ia]).size < 2 or np.unique(lxm[im]).size < 2:
            continue
        ba = float(np.polyfit(lxa[ia], lya[ia], 1)[0])
        bm = float(np.polyfit(lxm[im], lym[im], 1)[0])
        gaps.append(bm - ba)

    if not gaps:
        return {"delta_nu": point_gap, "ci_low": point_gap, "ci_high": point_gap, "p_gap_gt_zero": float(point_gap > 0)}
    arr = np.asarray(gaps, dtype=np.float64)
    return {
        "delta_nu": point_gap,
        "ci_low": float(np.percentile(arr, 2.5)),
        "ci_high": float(np.percentile(arr, 97.5)),
        "p_gap_gt_zero": float(np.mean(arr > 0.0)),
    }


def _extract_xor_ln_runs(bursts: Dict[str, Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], str]:
    """Collect main TASK-XOR-K LN=True runs (B03a + B03b), falling back to B01 pilot if absent."""
    runs: List[Dict[str, Any]] = []
    sources: List[str] = []
    for key in ("B03a", "B03b", "B03c", "B03d"):
        if key in bursts:
            sub = bursts[key].get("payload", {}).get("xor_runs", [])
            if sub:
                runs.extend(sub)
                sources.append(key)
    if runs:
        return runs, "+".join(sources)
    if "B01" in bursts:
        pilot = bursts["B01"].get("payload", {}).get("xor_pilot_ln", [])
        if pilot:
            return list(pilot), "B01_pilot_fallback"
    return [], "none"


def _extract_xor_noln_runs(bursts: Dict[str, Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], str]:
    """Collect TASK-XOR-K No-LN runs (B04 primary + non-overlapping B01 supplement)."""
    seen: set[Tuple[int, int, int]] = set()
    runs: List[Dict[str, Any]] = []
    sources: List[str] = []
    if "B04" in bursts:
        sub = bursts["B04"].get("payload", {}).get("noln_runs", [])
        if sub:
            sources.append("B04")
            for r in sub:
                c = r.get("config", {})
                sig = (int(c.get("d", -1)), int(c.get("K", -1)), int(c.get("seed", -1)))
                seen.add(sig)
                runs.append(r)
    if "B01" in bursts:
        sub = bursts["B01"].get("payload", {}).get("xor_pilot_noln", [])
        added = 0
        for r in sub:
            c = r.get("config", {})
            sig = (int(c.get("d", -1)), int(c.get("K", -1)), int(c.get("seed", -1)))
            if sig not in seen:
                seen.add(sig)
                runs.append(r)
                added += 1
        if added > 0:
            sources.append("B01")
    return runs, "+".join(sources) if sources else "none"


def _fit_kc_by_width(
    runs: Sequence[Dict[str, Any]],
    *,
    x_key: str,
    success_fn: Any,
    width_key: str = "d",
) -> Dict[str, Dict[str, Any]]:
    """Group runs by width d and x_key (K or M), compute rates, and fit logistic transition."""
    by_d_x: Dict[int, Dict[int, List[float]]] = defaultdict(lambda: defaultdict(list))
    for r in runs:
        cfg = r.get("config", {})
        if width_key not in cfg or x_key not in cfg:
            continue
        d_val = int(cfg[width_key])
        x_val = int(cfg[x_key])
        by_d_x[d_val][x_val].append(float(success_fn(r)))

    out: Dict[str, Dict[str, Any]] = {}
    for d_val in sorted(by_d_x.keys()):
        xs = sorted(by_d_x[d_val].keys())
        rates = [float(np.mean(by_d_x[d_val][x])) for x in xs]
        n_seeds = [len(by_d_x[d_val][x]) for x in xs]
        fit = fit_logistic_kc(xs, rates)
        out[str(d_val)] = {
            "d": d_val,
            "K_c": fit["K_c"],
            "slope": fit["slope"],
            "r2": fit["r2"],
            "censored": fit.get("censored"),
            "x_grid": xs,
            "rates": [round(r, 4) for r in rates],
            "n_seeds": n_seeds,
        }
    return out


def compute_law1_scaling(bursts: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Compute Law 1 scaling walls: TASK-XOR-K, MEM-M, TASK-PARITY-K (deg-3), SPARSE-CIRCUIT-K, GROUP-K 1L/2L."""
    result: Dict[str, Any] = {"available": False}

    # 1a. TASK-XOR-K K_c(d) across d in {32, 48, 64, 96, 128, 192, 256}
    xor_runs, xor_src = _extract_xor_ln_runs(bursts)
    if xor_runs:
        kc_by_d = _fit_kc_by_width(xor_runs, x_key="K", success_fn=lambda r: r.get("summary", {}).get("grokked", False))
        kc90_by_d = _fit_kc_by_width(
            xor_runs,
            x_key="K",
            success_fn=lambda r: max(
                float(r.get("summary", {}).get("final_val_acc", 0.0) or 0.0),
                float(r.get("summary", {}).get("best_val_acc", 0.0) or 0.0),
            ) >= 0.90,
        )
        kc75_by_d = _fit_kc_by_width(
            xor_runs,
            x_key="K",
            success_fn=lambda r: max(
                0.0,
                min(
                    1.0,
                    (
                        max(
                            float(r.get("summary", {}).get("final_val_acc", 0.5) or 0.5),
                            float(r.get("summary", {}).get("best_val_acc", 0.5) or 0.5),
                        )
                        - 0.5
                    )
                    / 0.5,
                ),
            ),
        )
        ds = [int(k) for k in sorted(kc_by_d.keys(), key=int)]
        kcs = [kc_by_d[str(d)]["K_c"] for d in ds]
        kcs90 = [kc90_by_d[str(d)]["K_c"] for d in ds]
        kcs75 = [kc75_by_d[str(d)]["K_c"] for d in ds]
        nu_alg = fit_power_law_bootstrap(ds, kcs, n_boot=2000, seed=42) if len(ds) >= 2 else {}
        nu_alg_90 = fit_power_law_bootstrap(ds, kcs90, n_boot=2000, seed=42) if len(ds) >= 2 else {}
        nu_alg_75 = fit_power_law_bootstrap(ds, kcs75, n_boot=2000, seed=42) if len(ds) >= 2 else {}
        result["task_xor_k"] = {
            "source": xor_src,
            "widths_covered": ds,
            "widths_expected": list(LAW1_WIDTHS),
            "kc_by_d": kc_by_d,
            "kc_val90_by_d": kc90_by_d,
            "kc_val75_midpoint_by_d": kc75_by_d,
            "nu_alg": nu_alg,
            "nu_alg_val90": nu_alg_90,
            "nu_alg_val75_midpoint": nu_alg_75,
        }
        result["available"] = True
    else:
        ds, kcs = [], []
        result["task_xor_k"] = None

    # 1b. MEM-M M_c(d) (low-WD & matched-WD)
    mem_low_runs: List[Dict[str, Any]] = []
    mem_match_runs: List[Dict[str, Any]] = []
    mem_src = "none"
    if "B07" in bursts:
        p07 = bursts["B07"].get("payload", {})
        mem_low_runs = list(p07.get("runs_low_wd", []))
        mem_match_runs = list(p07.get("runs_matched_wd", []))
        mem_src = "B07"
    elif "B01" in bursts:
        mem_low_runs = list(bursts["B01"].get("payload", {}).get("mem_pilot", []))
        if mem_low_runs:
            mem_src = "B01_pilot_fallback"

    if mem_low_runs or mem_match_runs:
        mc_low = _fit_kc_by_width(mem_low_runs, x_key="M", success_fn=lambda r: r.get("memorized_95", False)) if mem_low_runs else {}
        mc_match = _fit_kc_by_width(mem_match_runs, x_key="M", success_fn=lambda r: r.get("memorized_95", False)) if mem_match_runs else {}
        ds_low = [int(k) for k in sorted(mc_low.keys(), key=int)]
        ms_low = [mc_low[str(d)]["K_c"] for d in ds_low]
        nu_mem_low = fit_power_law_bootstrap(ds_low, ms_low, n_boot=2000, seed=42) if len(ds_low) >= 2 else {}

        ds_match = [int(k) for k in sorted(mc_match.keys(), key=int)]
        ms_match = [mc_match[str(d)]["K_c"] for d in ds_match]
        nu_mem_match = fit_power_law_bootstrap(ds_match, ms_match, n_boot=2000, seed=42) if len(ds_match) >= 2 else {}

        gap_low = _bootstrap_exponent_gap(ds, kcs, ds_low, ms_low) if (len(ds) >= 2 and len(ds_low) >= 2) else None
        gap_match = _bootstrap_exponent_gap(ds, kcs, ds_match, ms_match) if (len(ds) >= 2 and len(ds_match) >= 2) else None

        # Uncensored low-WD fit (widths with >= 2.5 epochs/sample under fixed step budget, i.e., d <= 96 in B07)
        ds_low_unc = [d for d in ds_low if d <= 96]
        ms_low_unc = [mc_low[str(d)]["K_c"] for d in ds_low_unc]
        nu_mem_low_unc = (
            fit_power_law_bootstrap(ds_low_unc, ms_low_unc, n_boot=2000, seed=42)
            if len(ds_low_unc) >= 3
            else {}
        )
        gap_low_unc = (
            _bootstrap_exponent_gap(ds, kcs, ds_low_unc, ms_low_unc)
            if (len(ds) >= 2 and len(ds_low_unc) >= 3)
            else None
        )

        # Bits per parameter for TwoBlockResidualMLP(D=96, d): exact parameter count P(d)
        bits_per_param_low: Dict[str, float] = {}
        for d_val in ds_low:
            # Exact TwoBlockResidualMLP(D=96, d, mult=4) param count
            p_approx = int(96 * d_val + d_val + 2 * (d_val * 4 * d_val + 4 * d_val + 4 * d_val * d_val + d_val) + 4 * d_val + d_val + 1)
            # Use exact count from model if available
            try:
                from polygrok.models import TwoBlockResidualMLP
                p_exact = sum(p.numel() for p in TwoBlockResidualMLP(D=96, d=d_val).parameters())
            except Exception:
                p_exact = p_approx
            bits_per_param_low[str(d_val)] = round(float(mc_low[str(d_val)]["K_c"]) / max(p_exact, 1), 4)

        result["mem_m"] = {
            "source": mem_src,
            "mc_low_wd_by_d": mc_low,
            "mc_matched_wd_by_d": mc_match,
            "nu_mem_low_wd": nu_mem_low,
            "nu_mem_low_wd_uncensored": nu_mem_low_unc,
            "uncensored_widths": ds_low_unc,
            "bits_per_param_low_wd": bits_per_param_low,
            "nu_mem_matched_wd": nu_mem_match,
            "delta_nu_low_wd": gap_low,
            "delta_nu_low_wd_uncensored": gap_low_unc,
            "delta_nu_matched_wd": gap_match,
        }
        result["available"] = True
    else:
        result["mem_m"] = None

    # 1c. Degree-3 TASK-PARITY-K
    deg3_runs = bursts.get("B03a", {}).get("payload", {}).get("deg3_runs", [])
    if deg3_runs:
        kc_deg3 = _fit_kc_by_width(deg3_runs, x_key="K", success_fn=lambda r: r.get("summary", {}).get("grokked", False))
        ds3 = [int(k) for k in sorted(kc_deg3.keys(), key=int) if kc_deg3[k].get("censored") is None]
        ks3 = [kc_deg3[str(d)]["K_c"] for d in ds3]
        nu_deg3 = fit_power_law_bootstrap(ds3, ks3, n_boot=2000, seed=42) if len(ds3) >= 2 else {}
        result["task_parity_deg3"] = {
            "source": "B03a",
            "kc_by_d": kc_deg3,
            "nu_deg3": nu_deg3,
            "all_left_censored": len(ds3) == 0,
        }
        result["available"] = True
    else:
        result["task_parity_deg3"] = None

    # 1d. SPARSE-CIRCUIT-K (nu_sim + sparsity sensitivity; guard right-censored all-1.0 grids)
    sparse_s4: List[Dict[str, Any]] = []
    sparse_sens: List[Dict[str, Any]] = []
    sparse_src = "none"
    if "B05" in bursts:
        p05 = bursts["B05"].get("payload", {})
        sparse_s4 = list(p05.get("runs_s4", []))
        sparse_sens = list(p05.get("runs_sparsity_sensitivity", []))
        sparse_src = "B05"
    elif "B02" in bursts:
        sparse_s4 = list(bursts["B02"].get("payload", {}).get("sparse_pilot", []))
        if sparse_s4:
            sparse_src = "B02_pilot_fallback"

    if sparse_s4:
        kc_strict = _fit_kc_by_width(sparse_s4, x_key="K", success_fn=lambda r: r.get("solved", False))
        kc_soft = _fit_kc_by_width(
            sparse_s4, x_key="K", success_fn=lambda r: float(r.get("active_sign_acc", 0.0)) >= 0.90
        )
        ds_s = [int(k) for k in sorted(kc_strict.keys(), key=int)]
        right_censored = [d for d in ds_s if kc_strict[str(d)].get("censored") in ("right", "right_nonmonotonic")]
        ds_unc = [d for d in ds_s if kc_strict[str(d)].get("censored") is None]
        ks_unc = [kc_strict[str(d)]["K_c"] for d in ds_unc]
        nu_sim = fit_power_law_bootstrap(ds_unc, ks_unc, n_boot=2000, seed=42) if len(ds_unc) >= 3 else {}
        solved_ratios = [
            float(r["config"]["K"]) / max(float(r["config"]["d"]), 1.0)
            for r in sparse_s4
            if r.get("solved") and "config" in r and "K" in r["config"] and "d" in r["config"]
        ]
        max_solved_k_over_d = max(solved_ratios) if solved_ratios else None

        sens_by_s: Dict[str, Any] = {}
        if sparse_sens:
            by_s: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
            for r in sparse_sens:
                by_s[int(r.get("config", {}).get("s", 0))].append(r)
            for s_val, s_runs in sorted(by_s.items()):
                kc_s = _fit_kc_by_width(s_runs, x_key="K", success_fn=lambda r: r.get("solved", False))
                ds_sv = [int(k) for k in sorted(kc_s.keys(), key=int) if kc_s[k].get("censored") is None]
                ks_sv = [kc_s[str(d)]["K_c"] for d in ds_sv]
                sens_by_s[str(s_val)] = {
                    "kc_by_d": kc_s,
                    "nu_sim": fit_power_law_bootstrap(ds_sv, ks_sv, n_boot=1000, seed=42) if len(ds_sv) >= 3 else {},
                }

        result["sparse_circuit_k"] = {
            "source": sparse_src,
            "kc_by_d_strict": kc_strict,
            "kc_by_d_soft_90": kc_soft,
            "nu_sim": nu_sim,
            "grid_censored": len(right_censored) > 0,
            "right_censored_widths": right_censored,
            "uncensored_widths": ds_unc,
            "max_solved_k_over_d": max_solved_k_over_d,
            "sparsity_sensitivity": sens_by_s,
        }
        result["available"] = True
    else:
        result["sparse_circuit_k"] = None

    # 1e. GROUP-K 1L vs 2L (Delta nu_depth + Layer-1 mediation)
    group_runs: List[Dict[str, Any]] = []
    group_srcs: List[str] = []
    seen_grp: set[Tuple[int, int, int, int]] = set()
    for gkey, field_name in (("B06", "runs"), ("B06b", "runs"), ("B02", "group_pilot")):
        if gkey in bursts:
            added_g = 0
            for r in bursts[gkey].get("payload", {}).get(field_name, []):
                c = r.get("config", {})
                sig = (int(c.get("num_layers", 0)), int(c.get("d", 0)), int(c.get("K", 0)), int(c.get("seed", 0)))
                if sig not in seen_grp:
                    seen_grp.add(sig)
                    group_runs.append(r)
                    added_g += 1
            if added_g > 0:
                group_srcs.append(gkey)
    group_src = "+".join(group_srcs) if group_srcs else "none"

    if group_runs:
        runs_1l = [r for r in group_runs if int(r.get("config", {}).get("num_layers", 0)) == 1]
        runs_2l = [r for r in group_runs if int(r.get("config", {}).get("num_layers", 0)) == 2]
        kc_1l = _fit_kc_by_width(runs_1l, x_key="K", success_fn=lambda r: r.get("grokked", False))
        kc_2l = _fit_kc_by_width(runs_2l, x_key="K", success_fn=lambda r: r.get("grokked", False))

        ds_1 = [int(k) for k in sorted(kc_1l.keys(), key=int)]
        ks_1 = [kc_1l[str(d)]["K_c"] for d in ds_1]
        ds_2 = [int(k) for k in sorted(kc_2l.keys(), key=int)]
        ks_2 = [kc_2l[str(d)]["K_c"] for d in ds_2]

        nu_1l = fit_power_law_bootstrap(ds_1, ks_1, n_boot=2000, seed=42) if len(ds_1) >= 2 else {}
        nu_2l = fit_power_law_bootstrap(ds_2, ks_2, n_boot=2000, seed=42) if len(ds_2) >= 2 else {}
        delta_nu_depth = _bootstrap_exponent_gap(ds_1, ks_1, ds_2, ks_2) if (len(ds_1) >= 2 and len(ds_2) >= 2) else None

        med_all = [r["layer1_mediation"] for r in runs_2l if r.get("layer1_mediation")]
        med_grokked = [r["layer1_mediation"] for r in runs_2l if r.get("grokked") and r.get("layer1_mediation")]

        def _agg_med(items: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
            if not items:
                return None
            return {
                "n_runs": len(items),
                "match_task0_mean": _safe_mean([m.get("match_task0_acc") for m in items]),
                "match_task0_std": _safe_std([m.get("match_task0_acc") for m in items]),
                "match_task1_mean": _safe_mean([m.get("match_task1_acc") for m in items]),
                "match_task1_std": _safe_std([m.get("match_task1_acc") for m in items]),
                "match_shared_adder_mean": _safe_mean([m.get("match_shared_adder_acc") for m in items]),
                "match_shared_adder_std": _safe_std([m.get("match_shared_adder_acc") for m in items]),
            }

        result["group_k"] = {
            "source": group_src,
            "kc_by_d_1L": kc_1l,
            "kc_by_d_2L": kc_2l,
            "nu_1L": nu_1l,
            "nu_2L": nu_2l,
            "delta_nu_depth": delta_nu_depth,
            "layer1_mediation_all": _agg_med(med_all),
            "layer1_mediation_grokked": _agg_med(med_grokked),
        }
        result["available"] = True
    else:
        result["group_k"] = None

    return result


def compute_law2_critical_slowing_down(
    bursts: Dict[str, Dict[str, Any]],
    law1: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute Law 2 critical slowing down: K_c_dyn(d) vs logistic K_c(d), gamma, and Delta AIC."""
    csd_runs = bursts.get("B04", {}).get("payload", {}).get("csd_runs", [])
    source = "B04"
    if not csd_runs:
        # Fallback to B03a/B03b if B04 not yet present
        csd_runs, fallback_src = _extract_xor_ln_runs(bursts)
        source = f"{fallback_src}_fallback" if csd_runs else "none"

    if not csd_runs:
        return {"available": False, "source": "none", "by_width": {}, "summary": None}

    law1_kc_map = (law1 or {}).get("task_xor_k", {}) or {}
    law1_kc_by_d = law1_kc_map.get("kc_by_d", {})

    by_d_k: Dict[int, Dict[int, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in csd_runs:
        cfg = r.get("config", {})
        if "d" in cfg and "K" in cfg:
            by_d_k[int(cfg["d"])][int(cfg["K"])].append(r)

    by_width: Dict[str, Dict[str, Any]] = {}
    rel_diffs: List[float] = []
    gammas: List[float] = []
    delta_aics: List[float] = []

    for d_val in sorted(by_d_k.keys()):
        ks_all = sorted(by_d_k[d_val].keys())
        rates_all = [
            float(np.mean([r.get("summary", {}).get("grokked", False) for r in by_d_k[d_val][k]])) for k in ks_all
        ]
        series: List[Dict[str, Any]] = []
        ks_fit_all: List[float] = []
        ts_fit_all: List[float] = []
        ks_fit_maj: List[float] = []
        ts_fit_maj: List[float] = []
        for k in ks_all:
            sub = by_d_k[d_val][k]
            ts = [
                float(r["summary"]["t_grok"])
                for r in sub
                if r.get("summary", {}).get("t_grok") is not None
            ]
            t_mean = float(np.mean(ts)) if ts else None
            t_std = float(np.std(ts)) if ts else None
            series.append(
                {
                    "K": k,
                    "t_grok_mean": t_mean,
                    "t_grok_std": t_std,
                    "n_grokked": len(ts),
                    "n_total": len(sub),
                }
            )
            if t_mean is not None and len(ts) >= 1:
                ks_fit_all.append(float(k))
                ts_fit_all.append(t_mean)
                if len(ts) >= 2 or len(sub) == 1:
                    ks_fit_maj.append(float(k))
                    ts_fit_maj.append(t_mean)

        # Prefer uncensored majority-grokked points (>=2 seeds) to avoid single-seed survival bias
        ks_fit = ks_fit_maj if len(ks_fit_maj) >= 3 else ks_fit_all
        ts_fit = ts_fit_maj if len(ts_fit_maj) >= 3 else ts_fit_all

        fit = fit_critical_slowing_down(ks_fit, ts_fit) if len(ks_fit) >= 3 else {}
        fit_all = (
            fit_critical_slowing_down(ks_fit_all, ts_fit_all)
            if (len(ks_fit_all) > len(ks_fit) and len(ks_fit_all) >= 3)
            else None
        )
        has_same_horizon_transition = bool(rates_all) and (min(rates_all) < 0.5 < max(rates_all))
        kc_same_horizon = float(fit_logistic_kc(ks_all, rates_all)["K_c"]) if len(ks_all) >= 2 else None
        kc_logistic_entry = law1_kc_by_d.get(str(d_val))
        kc_law1_ref = float(kc_logistic_entry["K_c"]) if kc_logistic_entry is not None else None
        # For B04 extended-horizon CSD with an observed transition, compare K_c_dyn against matched-horizon B04 logistic K_c!
        if (
            source == "B04"
            and has_same_horizon_transition
            and kc_same_horizon is not None
            and math.isfinite(kc_same_horizon)
            and kc_same_horizon > 0
        ):
            kc_logistic = kc_same_horizon
            kc_logistic_source = "b04_same_horizon_logistic"
        elif kc_law1_ref is not None:
            kc_logistic = kc_law1_ref
            kc_logistic_source = "law1_logistic"
        else:
            kc_logistic = float(kc_same_horizon or 0.0)
            kc_logistic_source = "csd_grid_logistic"

        kc_dyn = fit.get("K_c_dyn")
        rel_diff: Optional[float] = None
        if kc_dyn is not None and math.isfinite(kc_dyn) and kc_logistic > 0:
            rel_diff = abs(kc_dyn - kc_logistic) / kc_logistic
            rel_diffs.append(rel_diff)
        if fit.get("gamma") is not None and math.isfinite(fit["gamma"]):
            gammas.append(float(fit["gamma"]))
        if fit.get("delta_aic_vs_exp") is not None and math.isfinite(fit["delta_aic_vs_exp"]):
            delta_aics.append(float(fit["delta_aic_vs_exp"]))

        by_width[str(d_val)] = {
            "d": d_val,
            "series": series,
            "fit": fit,
            "fit_all_seeds": fit_all,
            "K_c_logistic": kc_logistic,
            "K_c_logistic_source": kc_logistic_source,
            "K_c_logistic_law1_ref": kc_law1_ref,
            "rel_diff_kc_dyn_vs_logistic": rel_diff,
        }

    return {
        "available": bool(by_width),
        "source": source,
        "by_width": by_width,
        "summary": {
            "n_widths": len(by_width),
            "mean_gamma": _safe_mean(gammas),
            "std_gamma": _safe_std(gammas),
            "mean_delta_aic_vs_exp": _safe_mean(delta_aics),
            "mean_rel_diff_kc": _safe_mean(rel_diffs),
            "max_rel_diff_kc": float(max(rel_diffs)) if rel_diffs else None,
        },
    }


def _aggregate_spectral_regime(
    runs: Sequence[Dict[str, Any]],
    *,
    r0: float = 2.0,
) -> Dict[str, Any]:
    """Aggregate transient (deltas_grok) and converged-equilibrium (deltas_eq) spectral stats by (d, K)."""
    grouped: Dict[Tuple[int, int], List[Dict[str, Any]]] = defaultdict(list)
    for r in runs:
        cfg = r.get("config", {})
        if "d" in cfg and "K" in cfg:
            grouped[(int(cfg["d"]), int(cfg["K"]))].append(r)

    rows: List[Dict[str, Any]] = []
    for (d_val, k_val) in sorted(grouped.keys()):
        sub = grouped[(d_val, k_val)]
        grokked_sub = [r for r in sub if r.get("summary", {}).get("grokked", False)]
        eq_conv = [bool(r.get("summary", {}).get("eq_converged", False)) for r in grokked_sub]
        pi_val = (k_val * r0) / max(d_val, 1)

        matrices: Dict[str, Dict[str, Optional[float]]] = {}
        for mname in PRIMARY_MATRICES:
            dg_pr, de_pr, de_pr_norm, de_pr_cap, de_reff, drift_pr = [], [], [], [], [], []
            pr_mem_l, pr_grok_l, pr_eq_l = [], [], []
            for r in grokked_sub:
                summ = r.get("summary", {})
                dg = summ.get("deltas_grok", {}).get(mname)
                de = summ.get("deltas_eq", {}).get(mname)
                if dg:
                    dg_pr.append(dg.get("delta_pr"))
                    pr_grok_l.append(dg.get("pr_grok"))
                if de:
                    de_pr.append(de.get("delta_pr"))
                    de_pr_norm.append(de.get("delta_pr_norm"))
                    de_pr_cap.append(de.get("delta_pr_cap_norm"))
                    de_reff.append(de.get("delta_r_eff"))
                    drift_pr.append(de.get("post_grok_drift_pr"))
                    pr_mem_l.append(de.get("pr_mem"))
                    pr_eq_l.append(de.get("pr_eq"))
            matrices[mname] = {
                "delta_pr_grok_mean": _safe_mean(dg_pr),
                "delta_pr_grok_std": _safe_std(dg_pr),
                "delta_pr_eq_mean": _safe_mean(de_pr),
                "delta_pr_eq_std": _safe_std(de_pr),
                "delta_pr_norm_eq_mean": _safe_mean(de_pr_norm),
                "delta_pr_cap_norm_eq_mean": _safe_mean(de_pr_cap),
                "delta_r_eff_eq_mean": _safe_mean(de_reff),
                "post_grok_drift_pr_mean": _safe_mean(drift_pr),
                "pr_mem_mean": _safe_mean(pr_mem_l),
                "pr_grok_mean": _safe_mean(pr_grok_l),
                "pr_eq_mean": _safe_mean(pr_eq_l),
                "n_grokked": len(de_pr),
            }
        rows.append(
            {
                "d": d_val,
                "K": k_val,
                "pi_congestion": round(pi_val, 5),
                "k_over_d": round(k_val / max(d_val, 1), 5),
                "grok_rate": round(len(grokked_sub) / max(len(sub), 1), 4),
                "eq_converged_rate": round(float(np.mean(eq_conv)), 4) if eq_conv else None,
                "n_total": len(sub),
                "n_grokked": len(grokked_sub),
                "matrices": matrices,
            }
        )

    # Identify empirical sign-inversion crossover Pi* and low-K vs high-K contrast per matrix
    inversions: Dict[str, Dict[str, Any]] = {}
    for mname in PRIMARY_MATRICES:
        valid_eq = [
            (row["pi_congestion"], row["matrices"][mname]["delta_pr_eq_mean"])
            for row in rows
            if row["matrices"][mname]["delta_pr_eq_mean"] is not None and row.get("grok_rate", 0.0) >= 0.5
        ]
        valid_grok = [
            (row["pi_congestion"], row["matrices"][mname]["delta_pr_grok_mean"])
            for row in rows
            if row["matrices"][mname]["delta_pr_grok_mean"] is not None and row.get("grok_rate", 0.0) >= 0.5
        ]
        valid_eq.sort(key=lambda t: t[0])
        valid_grok.sort(key=lambda t: t[0])

        def _estimate_crossing(pairs: List[Tuple[float, float]]) -> Optional[float]:
            for (p1, v1), (p2, v2) in zip(pairs, pairs[1:]):
                if v1 <= 0.0 < v2:
                    frac = (0.0 - v1) / max(v2 - v1, 1e-12)
                    return float(p1 + frac * (p2 - p1))
            return None

        low_eq = [v for p, v in valid_eq if p <= 0.25]
        high_eq = [v for p, v in valid_eq if p >= 0.50]
        low_gr = [v for p, v in valid_grok if p <= 0.25]
        high_gr = [v for p, v in valid_grok if p >= 0.50]

        inversions[mname] = {
            "pi_star_eq": _estimate_crossing(valid_eq),
            "pi_star_grok": _estimate_crossing(valid_grok),
            "low_pi_delta_pr_eq_mean": _safe_mean(low_eq),
            "high_pi_delta_pr_eq_mean": _safe_mean(high_eq),
            "low_pi_delta_pr_grok_mean": _safe_mean(low_gr),
            "high_pi_delta_pr_grok_mean": _safe_mean(high_gr),
            "sign_inversion_eq_observed": bool(
                low_eq and high_eq and np.mean(low_eq) < 0.0 and np.mean(high_eq) > 0.0
            ),
            "sign_inversion_grok_observed": bool(
                low_gr and high_gr and np.mean(low_gr) < 0.0 and np.mean(high_gr) > 0.0
            ),
        }

    return {"rows": rows, "inversions": inversions}


def compute_law3_welch_inversion(bursts: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Compute Law 3: Welch-Frame Rank-Complexity Inversion across t_grok & t_eq, LN & No-LN, SLT/DDS, controls."""
    result: Dict[str, Any] = {"available": False}

    # 3a. LN & No-LN spectral rank trajectories across W_in_1, W_out_1, W_in_2
    ln_runs, ln_src = _extract_xor_ln_runs(bursts)
    noln_runs, noln_src = _extract_xor_noln_runs(bursts)

    if ln_runs:
        result["spectral_ln"] = {"source": ln_src, **_aggregate_spectral_regime(ln_runs)}
        result["available"] = True
    else:
        result["spectral_ln"] = None

    if noln_runs:
        result["spectral_noln"] = {"source": noln_src, **_aggregate_spectral_regime(noln_runs)}
        result["available"] = True
    else:
        result["spectral_noln"] = None

    # 3b. SGLD-LLC, Fisher-Gram DDS, Task-Conditioned Activation Rank, & Negative Controls (B09; fallback B02)
    slt_records: List[Dict[str, Any]] = []
    slt_src = "none"
    if "B09" in bursts:
        slt_records = list(bursts["B09"].get("payload", {}).get("records", []))
        slt_src = "B09"
    elif "B02" in bursts:
        slt_records = list(bursts["B02"].get("payload", {}).get("slt_calibration", []))
        if slt_records:
            slt_src = "B02_calibration_fallback"

    if slt_records:
        parsed_slt: List[Dict[str, Any]] = []
        decoupled_superpos = 0
        total_superpos = 0
        controls_rows: List[Dict[str, Any]] = []

        for rec in slt_records:
            d_val = int(rec["d"])
            k_val = int(rec["K"])
            use_ln = bool(rec.get("use_layernorm", True))
            pi_val = (k_val * 2.0) / max(d_val, 1)

            spec_mem = rec.get("spec_mem", {})
            spec_eq = rec.get("spec_eq", {})
            dpr_eq: Dict[str, Optional[float]] = {}
            for mname in PRIMARY_MATRICES:
                if mname in spec_mem and mname in spec_eq:
                    dpr_eq[mname] = float(spec_eq[mname]["pr"] - spec_mem[mname]["pr"])
                else:
                    dpr_eq[mname] = None

            llc_m = rec.get("llc_mem", {}).get("llc_mean")
            llc_e = rec.get("llc_eq", {}).get("llc_mean")
            delta_llc = (float(llc_e) - float(llc_m)) if (llc_m is not None and llc_e is not None) else None

            dds_m = rec.get("dds_mem", {}).get("dds_active_dim")
            dds_e = rec.get("dds_eq", {}).get("dds_active_dim")
            delta_dds = (float(dds_e) - float(dds_m)) if (dds_m is not None and dds_e is not None) else None

            act1_m = rec.get("act_mem", {}).get("act_h1_r_eff")
            act1_e = rec.get("act_eq", {}).get("act_h1_r_eff")
            delta_act1 = (float(act1_e) - float(act1_m)) if (act1_m is not None and act1_e is not None) else None

            act2_m = rec.get("act_mem", {}).get("act_h2_r_eff")
            act2_e = rec.get("act_eq", {}).get("act_h2_r_eff")
            delta_act2 = (float(act2_e) - float(act2_m)) if (act2_m is not None and act2_e is not None) else None

            grok_sum = rec.get("grok_summary") or rec.get("eq_summary") or {}
            grokked = bool(grok_sum.get("grokked", True))
            ctrl_rec = rec.get("controls") or {}
            val_clean_rec = ctrl_rec.get("val_clean")
            grokked_clean = bool(grokked and (val_clean_rec is None or float(val_clean_rec) >= 0.90))
            in_superpos = (dpr_eq.get("W_in_1") is not None and dpr_eq["W_in_1"] > 0.0 and grokked_clean)
            simultaneous_drop = bool(
                in_superpos
                and (delta_llc is not None and delta_llc < 0.0)
                and (delta_dds is not None and delta_dds < 0.0)
                and (delta_act1 is not None and delta_act1 < 0.0)
            )
            if in_superpos:
                total_superpos += 1
                if simultaneous_drop:
                    decoupled_superpos += 1

            parsed_slt.append(
                {
                    "d": d_val,
                    "K": k_val,
                    "pi_congestion": round(pi_val, 5),
                    "use_layernorm": use_ln,
                    "grokked": grokked,
                    "grokked_clean": grokked_clean,
                    "val_clean": val_clean_rec,
                    "delta_pr_eq": dpr_eq,
                    "pr_mem_win1": spec_mem.get("W_in_1", {}).get("pr"),
                    "pr_eq_win1": spec_eq.get("W_in_1", {}).get("pr"),
                    "llc_mem": llc_m,
                    "llc_eq": llc_e,
                    "delta_lambda_llc": delta_llc,
                    "dds_mem": dds_m,
                    "dds_eq": dds_e,
                    "delta_dds_active_dim": delta_dds,
                    "act_h1_mem": act1_m,
                    "act_h1_eq": act1_e,
                    "delta_act_h1_r_eff": delta_act1,
                    "delta_act_h2_r_eff": delta_act2,
                    "simultaneous_rank_complexity_inversion": simultaneous_drop,
                }
            )

            ctrl = rec.get("controls")
            if ctrl:
                controls_rows.append(
                    {
                        "d": d_val,
                        "K": k_val,
                        "pi_congestion": round(pi_val, 5),
                        "use_layernorm": use_ln,
                        "val_clean": ctrl.get("val_clean"),
                        "val_norm_matched_random_spectrum": ctrl.get("val_norm_matched_random_spectrum"),
                        "val_svd_95_energy": ctrl.get("val_svd_95_energy"),
                        "svd_95_kept_ranks": ctrl.get("svd_95_kept_ranks", {}),
                        "val_svd_80_energy": ctrl.get("val_svd_80_energy"),
                        "svd_80_kept_ranks": ctrl.get("svd_80_kept_ranks", {}),
                    }
                )

        clean_ctrl = [c for c in controls_rows if (c.get("val_clean") or 0.0) >= 0.90]
        k1_clean = [c for c in clean_ctrl if int(c["K"]) == 1]
        kge2_clean = [c for c in clean_ctrl if int(c["K"]) >= 2]
        low_ctrl = [c for c in (clean_ctrl or controls_rows) if c["pi_congestion"] <= 0.25]
        high_ctrl = [c for c in (clean_ctrl or controls_rows) if c["pi_congestion"] >= 0.50]

        clean_slt = [r for r in parsed_slt if r.get("grokked_clean")]
        noln_clean = [r for r in clean_slt if not r.get("use_layernorm", True)]
        result["slt_dds_act"] = {
            "source": slt_src,
            "records": parsed_slt,
            "n_total_records": len(parsed_slt),
            "n_grokked_clean": len(clean_slt),
            "n_dds_drop_clean": sum(1 for r in clean_slt if (r.get("delta_dds_active_dim") or 0.0) < 0.0),
            "n_act_drop_clean": sum(1 for r in clean_slt if (r.get("delta_act_h1_r_eff") or 0.0) < 0.0),
            "n_noln_clean": len(noln_clean),
            "n_noln_llc_drop_clean": sum(1 for r in noln_clean if (r.get("delta_lambda_llc") or 0.0) < 0.0),
            "n_superposition_records": total_superpos,
            "n_simultaneous_inversion": decoupled_superpos,
            "inversion_consistency_rate": (decoupled_superpos / total_superpos) if total_superpos > 0 else None,
        }
        result["negative_controls"] = (
            {
                "source": slt_src,
                "records": controls_rows,
                "n_clean_converged": len(clean_ctrl),
                "mean_val_clean": _safe_mean([c["val_clean"] for c in (clean_ctrl or controls_rows)]),
                "mean_val_clean_all": _safe_mean([c["val_clean"] for c in controls_rows]),
                "mean_val_random_spectrum": _safe_mean([c["val_norm_matched_random_spectrum"] for c in controls_rows]),
                "k1_svd80_acc": _safe_mean([c["val_svd_80_energy"] for c in k1_clean]),
                "kge2_svd80_acc": _safe_mean([c["val_svd_80_energy"] for c in kge2_clean]),
                "low_pi_svd80_acc": _safe_mean([c["val_svd_80_energy"] for c in low_ctrl]),
                "high_pi_svd80_acc": _safe_mean([c["val_svd_80_energy"] for c in high_ctrl]),
                "low_pi_svd95_acc": _safe_mean([c["val_svd_95_energy"] for c in low_ctrl]),
                "high_pi_svd95_acc": _safe_mean([c["val_svd_95_energy"] for c in high_ctrl]),
            }
            if controls_rows
            else None
        )
        result["available"] = True
    else:
        result["slt_dds_act"] = None
        result["negative_controls"] = None

    # 3c. WD sweep invariance (B04)
    wd_runs = list(bursts.get("B04", {}).get("payload", {}).get("wd_sweep_runs", [])) + list(
        bursts.get("B04b", {}).get("payload", {}).get("wd_sweep_runs", [])
    )
    if wd_runs:
        by_wd: Dict[float, List[Dict[str, Any]]] = defaultdict(list)
        for r in wd_runs:
            by_wd[float(r.get("config", {}).get("weight_decay", 0.0))].append(r)
        wd_summary: Dict[str, Any] = {}
        for wd_val in sorted(by_wd.keys()):
            agg = _aggregate_spectral_regime(by_wd[wd_val])
            wd_summary[f"{wd_val:g}"] = {
                "weight_decay": wd_val,
                "inversions": agg["inversions"],
                "rows": agg["rows"],
            }
        result["wd_sweep_invariance"] = {"source": "B04", "by_wd": wd_summary}
        result["available"] = True
    else:
        result["wd_sweep_invariance"] = None

    # 3d. Shared-basis positive control (B04)
    shared_runs = bursts.get("B04", {}).get("payload", {}).get("shared_basis_runs", [])
    if shared_runs:
        agg_shared = _aggregate_spectral_regime(shared_runs)
        max_k_row = max(agg_shared["rows"], key=lambda r: r["K"]) if agg_shared["rows"] else None
        result["shared_basis_positive_control"] = {
            "source": "B04",
            "rows": agg_shared["rows"],
            "max_K_tested": max_k_row["K"] if max_k_row else None,
            "max_K_grok_rate": max_k_row["grok_rate"] if max_k_row else None,
            "max_K_delta_pr_eq_win1": (
                max_k_row["matrices"]["W_in_1"]["delta_pr_eq_mean"] if max_k_row else None
            ),
            "wall_vanished": bool(max_k_row and max_k_row["grok_rate"] >= 0.8),
        }
        result["available"] = True
    else:
        result["shared_basis_positive_control"] = None

    return result


def compute_law4_ssb_crowding_llm(
    bursts: Dict[str, Dict[str, Any]],
    law1: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute Law 4: SSB, Coupled TASK-XOR-K + MEM-M crowding frontier, and LLM-CROWD across 4 HF models."""
    result: Dict[str, Any] = {"available": False}

    # 4a. Spontaneous Symmetry Breaking (from B03a/B03b/B01 ssb fields + B04 seed-swap)
    xor_runs, xor_src = _extract_xor_ln_runs(bursts)
    law1_kc_by_d = ((law1 or {}).get("task_xor_k") or {}).get("kc_by_d", {})
    ssb_seed_swap = list(bursts.get("B04", {}).get("payload", {}).get("ssb_seed_swap_runs", [])) + list(
        bursts.get("B04b", {}).get("payload", {}).get("ssb_seed_swap_runs", [])
    )
    ssb_jaccard = dict(bursts.get("B04", {}).get("payload", {}).get("ssb_jaccard", {}))
    ssb_jaccard.update(bursts.get("B04b", {}).get("payload", {}).get("ssb_jaccard", {}))

    if xor_runs or ssb_seed_swap:
        regime_bins: Dict[str, List[Dict[str, Any]]] = {"sub_critical": [], "critical_band": [], "overloaded": []}
        best_bimodal_example: Optional[Dict[str, Any]] = None
        best_bimodal_sig: Optional[Dict[str, Any]] = None
        best_true_bimodal: Optional[Dict[str, Any]] = None
        best_gini = -1.0
        best_sig_score = -1.0
        best_valley_score = -1.0

        def _check_valley_bimodal(cand: Dict[str, Any]) -> None:
            nonlocal best_valley_score, best_true_bimodal
            pts = cand.get("per_task_val_accs") or []
            if len(pts) < 24:
                return
            arr = np.asarray(pts, dtype=float)
            hi = int((arr >= 0.85).sum())
            lo = int((arr <= 0.60).sum())
            mid = len(arr) - hi - lo
            # True valley-separated bimodality: >=10 clear winners, >=10 clear losers, <=5 intermediate
            if hi >= 10 and lo >= 10 and mid <= 5:
                balance = min(hi, lo) / max(len(arr), 1)
                untrunc_bonus = 1.5 if len(pts) == int(cand["K"]) else 1.0
                vscore = float(cand.get("gini") or 0.0) * balance * math.log1p(len(arr)) * untrunc_bonus
                if vscore > best_valley_score:
                    best_valley_score = vscore
                    best_true_bimodal = {**cand, "winners": hi, "intermediate": mid, "losers": lo}

        for r in xor_runs:
            ssb = r.get("ssb")
            cfg = r.get("config", {})
            if not ssb or "d" not in cfg or "K" not in cfg:
                continue
            d_val = int(cfg["d"])
            k_val = int(cfg["K"])
            kc_est = float(law1_kc_by_d.get(str(d_val), {}).get("K_c", d_val * 0.75))
            ratio = k_val / max(kc_est, 1e-6)
            if ratio < 0.7:
                bucket = "sub_critical"
            elif ratio <= 1.5:
                bucket = "critical_band"
            else:
                bucket = "overloaded"
            regime_bins[bucket].append(ssb)
            g = float(ssb.get("gini", 0.0))
            pts = ssb.get("per_task_val_accs", [])
            dip_p = ssb.get("hartigan_p")
            cand = {
                "source": xor_src,
                "d": d_val,
                "K": k_val,
                "seed": cfg.get("seed"),
                "gini": g,
                "hartigan_dip": ssb.get("hartigan_dip"),
                "hartigan_p": dip_p,
                "per_task_val_accs": pts,
            }
            _check_valley_bimodal(cand)
            if len(pts) >= 24 and dip_p is not None and float(dip_p) < 0.05:
                score = g * math.log1p(len(pts))
                if score > best_sig_score:
                    best_sig_score = score
                    best_bimodal_sig = cand
            if len(pts) >= 8 and g > best_gini:
                best_gini = g
                best_bimodal_example = cand

        # Also inspect B01 pilot LN runs for clean valley-separated bimodal showcases (un-truncated n == K)
        if "B01" in bursts:
            for r in bursts["B01"].get("payload", {}).get("xor_pilot_ln", []):
                ssb = r.get("ssb")
                cfg = r.get("config", {})
                if not ssb or "d" not in cfg or "K" not in cfg:
                    continue
                cand_p = {
                    "source": "B01 (pilot)",
                    "d": int(cfg["d"]),
                    "K": int(cfg["K"]),
                    "seed": cfg.get("seed"),
                    "gini": float(ssb.get("gini", 0.0)),
                    "hartigan_dip": ssb.get("hartigan_dip"),
                    "hartigan_p": ssb.get("hartigan_p"),
                    "per_task_val_accs": ssb.get("per_task_val_accs", []),
                }
                _check_valley_bimodal(cand_p)

        if best_true_bimodal is not None:
            best_bimodal_example = best_true_bimodal
        elif best_bimodal_sig is not None:
            best_bimodal_example = best_bimodal_sig

        def _agg_ssb_bin(items: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
            if not items:
                return None
            pvals = [float(x["hartigan_p"]) for x in items if x.get("hartigan_p") is not None]
            return {
                "n_runs": len(items),
                "gini_mean": _safe_mean([x.get("gini") for x in items]),
                "gini_max": float(max(float(x.get("gini", 0.0)) for x in items)),
                "dip_mean": _safe_mean([x.get("hartigan_dip") for x in items]),
                "dip_p_median": float(np.median(pvals)) if pvals else None,
                "frac_dip_p_lt_0_05": float(np.mean([p < 0.05 for p in pvals])) if pvals else None,
            }

        seed_swap_by_k: Dict[str, Any] = {}
        if ssb_seed_swap:
            by_k: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
            for entry in ssb_seed_swap:
                by_k[int(entry["K"])].append(entry)
            for k_val, entries in sorted(by_k.items()):
                jac = ssb_jaccard.get(str(k_val)) or next(
                    (v for jk, v in ssb_jaccard.items() if jk.endswith(f"_K{k_val}")), {}
                )
                seed_swap_by_k[str(k_val)] = {
                    "K": k_val,
                    "n_seeds": len(entries),
                    "gini_mean": _safe_mean([e.get("gini") for e in entries]),
                    "dip_mean": _safe_mean([e.get("dip") for e in entries]),
                    "dip_p_min": float(min(float(e.get("dip_p", 1.0)) for e in entries)),
                    "dip_p_median": float(np.median([float(e.get("dip_p", 1.0)) for e in entries])),
                    "jaccard": jac,
                    "sample_per_task_accs": entries[0].get("per_task_accs", []),
                }
                if best_bimodal_example is None and entries[0].get("per_task_accs"):
                    best_bimodal_example = {
                        "d": 64,
                        "K": k_val,
                        "seed": entries[0].get("init_seed"),
                        "gini": entries[0].get("gini"),
                        "hartigan_dip": entries[0].get("dip"),
                        "hartigan_p": entries[0].get("dip_p"),
                        "per_task_val_accs": entries[0].get("per_task_accs", []),
                    }

        result["ssb"] = {
            "grid_source": xor_src,
            "seed_swap_source": "B04" if ssb_seed_swap else None,
            "regimes": {k: _agg_ssb_bin(v) for k, v in regime_bins.items()},
            "seed_swap_by_K": seed_swap_by_k,
            "representative_bimodal": best_bimodal_example,
        }
        result["available"] = True
    else:
        result["ssb"] = None

    # 4b. Coupled TASK-XOR-K + MEM-M crowding frontier (B08)
    if "B08" in bursts:
        p08 = bursts["B08"].get("payload", {})
        runs_08 = p08.get("runs", [])
        mc_match_by_d = ((law1 or {}).get("mem_m") or {}).get("mc_matched_wd_by_d", {})
        by_d: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        for r in runs_08:
            cfg = r.get("config", {})
            if "d" in cfg:
                by_d[int(cfg["d"])].append(r)

        width_frontiers: Dict[str, Any] = {}
        beta_ks, beta_ms, r2s = [], [], []
        for d_val in sorted(by_d.keys()):
            sub_d = by_d[d_val]
            ks = sorted({int(r["config"]["K"]) for r in sub_d})
            ms = sorted({int(r["config"]["M"]) for r in sub_d})
            heatmap_grok: List[List[Optional[float]]] = []
            heatmap_alg_val: List[List[Optional[float]]] = []
            heatmap_mem_acc: List[List[Optional[float]]] = []

            kc_by_m: Dict[str, Any] = {}
            ms_fit, kcs_fit = [], []
            for m_val in ms:
                row_g, row_a, row_m = [], [], []
                ks_present, rates_present = [], []
                for k_val in ks:
                    cell = [r for r in sub_d if int(r["config"]["M"]) == m_val and int(r["config"]["K"]) == k_val]
                    if cell:
                        g_rate = float(np.mean([bool(r.get("alg_grokked", False)) for r in cell]))
                        row_g.append(round(g_rate, 4))
                        row_a.append(round(float(np.mean([float(r.get("best_alg_val_acc", 0.0)) for r in cell])), 4))
                        row_m.append(round(float(np.mean([float(r.get("best_mem_acc", 0.0)) for r in cell])), 4))
                        ks_present.append(k_val)
                        rates_present.append(g_rate)
                    else:
                        row_g.append(None)
                        row_a.append(None)
                        row_m.append(None)
                heatmap_grok.append(row_g)
                heatmap_alg_val.append(row_a)
                heatmap_mem_acc.append(row_m)
                if len(ks_present) >= 2:
                    f_m = fit_logistic_kc(ks_present, rates_present)
                    kc_by_m[str(m_val)] = f_m
                    ms_fit.append(float(m_val))
                    kcs_fit.append(float(f_m["K_c"]))

            kc0 = float(kc_by_m.get("0", {}).get("K_c", max(kcs_fit) if kcs_fit else 1.0))
            if str(d_val) in mc_match_by_d and mc_match_by_d[str(d_val)].get("K_c"):
                mc0 = float(mc_match_by_d[str(d_val)]["K_c"])
                mc0_source = "B07_matched_wd"
            else:
                mc0 = max(ms) * 1.1 if ms and max(ms) > 0 else 1.0
                mc0_source = "B08_grid_bound"

            c_fit = fit_crowding_frontier(ms_fit, kcs_fit, Kc0=kc0, Mc0=mc0) if len(ms_fit) >= 2 else {}
            # Sub-threshold active-memorization regime (M <= 1.05 * Mc0) vs super-threshold re-entrant rebound
            sub_pairs = [(m, k) for m, k in zip(ms_fit, kcs_fit) if m <= 1.05 * mc0]
            sup_pairs = [(m, k) for m, k in zip(ms_fit, kcs_fit) if m > 1.05 * mc0]
            c_fit_sub = (
                fit_crowding_frontier([p[0] for p in sub_pairs], [p[1] for p in sub_pairs], Kc0=kc0, Mc0=mc0)
                if len(sub_pairs) >= 2
                else {}
            )
            mem_acc_by_m = {
                str(m_val): _safe_mean([float(r.get("best_mem_acc", 0.0)) for r in sub_d if int(r["config"]["M"]) == m_val])
                for m_val in ms
            }
            reentrant_info: Optional[Dict[str, Any]] = None
            if sub_pairs:
                trough_m, trough_kc = min(sub_pairs, key=lambda p: p[1])
                drop_pct = round(100.0 * (kc0 - trough_kc) / max(kc0, 1e-6), 2)
                rebound_m, rebound_kc = (max(sup_pairs, key=lambda p: p[1]) if sup_pairs else (None, None))
                rebound_pct = (
                    round(100.0 * (rebound_kc - trough_kc) / max(trough_kc, 1e-6), 2)
                    if (rebound_kc is not None and trough_kc > 0)
                    else None
                )
                reentrant_info = {
                    "trough_M": trough_m,
                    "trough_K_c": trough_kc,
                    "trough_mem_acc": mem_acc_by_m.get(str(int(trough_m))),
                    "antagonistic_drop_pct": drop_pct,
                    "rebound_M": rebound_m,
                    "rebound_K_c": rebound_kc,
                    "rebound_mem_acc": mem_acc_by_m.get(str(int(rebound_m))) if rebound_m is not None else None,
                    "rebound_recovery_pct": rebound_pct,
                    "reentrant_observed": bool(rebound_kc is not None and rebound_kc > trough_kc + 1e-6),
                }

            fit_for_summary = c_fit_sub if (reentrant_info and reentrant_info["reentrant_observed"] and c_fit_sub) else c_fit
            if fit_for_summary.get("beta_K") is not None and math.isfinite(fit_for_summary["beta_K"]):
                beta_ks.append(float(fit_for_summary["beta_K"]))
            if fit_for_summary.get("beta_M") is not None and math.isfinite(fit_for_summary["beta_M"]):
                beta_ms.append(float(fit_for_summary["beta_M"]))
            if fit_for_summary.get("r2") is not None and math.isfinite(fit_for_summary["r2"]):
                r2s.append(float(fit_for_summary["r2"]))

            width_frontiers[str(d_val)] = {
                "d": d_val,
                "K_grid": ks,
                "M_grid": ms,
                "heatmap_grok_rate": heatmap_grok,
                "heatmap_alg_val_acc": heatmap_alg_val,
                "heatmap_mem_acc": heatmap_mem_acc,
                "mem_acc_by_m": mem_acc_by_m,
                "kc_by_m": kc_by_m,
                "mc0_source": mc0_source,
                "crowding_law": c_fit,
                "sub_threshold_crowding_law": c_fit_sub,
                "reentrant_rebound": reentrant_info,
                "manifest_frontier_fit": p08.get("frontier_fits", {}).get(str(d_val), {}).get("crowding_law"),
            }

        result["coupled_crowding"] = {
            "source": "B08",
            "unit_definition": p08.get("unit_definition"),
            "by_width": width_frontiers,
            "summary": {
                "mean_beta_K": _safe_mean(beta_ks),
                "mean_beta_M": _safe_mean(beta_ms),
                "mean_r2": _safe_mean(r2s),
            },
        }
        result["available"] = True
    else:
        result["coupled_crowding"] = None

    # 4c. LLM-CROWD across all 4 HF models (B10 + B11)
    llm_models_raw: Dict[str, Dict[str, Any]] = {}
    for bkey in ("B10", "B10b", "B10c"):
        if bkey in bursts:
            for mid, mdata in bursts[bkey].get("payload", {}).get("models", {}).items():
                if mid not in llm_models_raw:
                    llm_models_raw[mid] = {
                        "source": bkey,
                        "base_wikitext_ppl": mdata.get("base_wikitext_ppl"),
                        "base_gsm8k": None,
                        "runs": list(mdata.get("runs", [])),
                        "lora_svd_controls": list(mdata.get("lora_svd_controls", [])),
                    }
                else:
                    llm_models_raw[mid]["source"] = f"{llm_models_raw[mid]['source']}+{bkey}"
                    llm_models_raw[mid]["runs"].extend(list(mdata.get("runs", [])))
                    llm_models_raw[mid]["lora_svd_controls"].extend(list(mdata.get("lora_svd_controls", [])))
    if "B11" in bursts:
        p11 = bursts["B11"].get("payload", {})
        mid = str(p11.get("model_id", "Qwen/Qwen2.5-0.5B"))
        llm_models_raw[mid] = {
            "source": "B11",
            "base_wikitext_ppl": p11.get("base_wikitext_ppl"),
            "base_gsm8k": p11.get("base_gsm8k"),
            "runs": list(p11.get("runs", [])),
            "lora_svd_controls": list(p11.get("lora_svd_controls", [])),
        }

    if llm_models_raw:
        models_out: Dict[str, Any] = {}
        for mid, mdata in llm_models_raw.items():
            runs = mdata["runs"]
            base_ppl = mdata["base_wikitext_ppl"]
            if base_ppl is None and runs:
                base_ppl = runs[0].get("wikitext_ppl_base")

            ranks = sorted({int(r["r_lora"]) for r in runs})
            ks = sorted({int(r["K"]) for r in runs})
            ms = sorted({int(r["M_squad"]) for r in runs})

            # Linear LoRA param scaling check
            params_by_r = {}
            for rv in ranks:
                sub_r = [r for r in runs if int(r["r_lora"]) == rv]
                if sub_r and sub_r[0].get("lora_trainable_params") is not None:
                    params_by_r[str(rv)] = int(sub_r[0]["lora_trainable_params"])

            # Fixed-r_LoRA crowding curves & K_c(r, M)
            crowding_by_r: Dict[str, Any] = {}
            welch_by_r: Dict[str, Any] = {}
            ppl_ratios: List[float] = []
            gsm8k_probes: List[Dict[str, Any]] = []

            for rv in ranks:
                sub_r = [r for r in runs if int(r["r_lora"]) == rv]
                by_m_curves: Dict[str, Any] = {}
                for mv in ms:
                    sub_rm_raw = [r for r in sub_r if int(r["M_squad"]) == mv]
                    if not sub_rm_raw:
                        continue
                    # Group by K (average if multiple bursts covered the same (r, M, K) cell)
                    by_k_cell: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
                    for x in sub_rm_raw:
                        by_k_cell[int(x["K"])].append(x)
                    k_list = sorted(by_k_cell.keys())
                    alg_accs = [float(np.mean([float(x["alg_val_acc"]) for x in by_k_cell[kv]])) for kv in k_list]
                    mem_accs = [float(np.mean([float(x.get("mem_squad_acc", 1.0)) for x in by_k_cell[kv]])) for kv in k_list]
                    pr_ratios = [
                        float(np.nanmean([float(x.get("lora_spectra", {}).get("mean_pr_over_r", float("nan"))) for x in by_k_cell[kv]]))
                        for kv in k_list
                    ]
                    kc_est = fit_logistic_kc(k_list, alg_accs) if len(k_list) >= 2 else {"K_c": float(k_list[0]), "slope": 0.0, "r2": 0.0}
                    by_m_curves[str(mv)] = {
                        "K_grid": k_list,
                        "alg_val_acc": alg_accs,
                        "mem_squad_acc": mem_accs,
                        "mean_pr_over_r": pr_ratios,
                        "K_c_eff": kc_est["K_c"],
                    }
                crowding_by_r[str(rv)] = by_m_curves

                # Welch flattening at M=0 (or smallest available M), deduplicated by K
                m0 = ms[0] if ms else 0
                sub_w_raw = [r for r in sub_r if int(r["M_squad"]) == m0]
                if sub_w_raw:
                    by_k_w: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
                    for x in sub_w_raw:
                        by_k_w[int(x["K"])].append(x)
                    k_w = sorted(by_k_w.keys())
                    pr_w = [
                        float(np.nanmean([float(x.get("lora_spectra", {}).get("mean_pr_over_r", float("nan"))) for x in by_k_w[kv]]))
                        for kv in k_w
                    ]
                    iso_w = [
                        float(np.nanmean([float(x.get("lora_spectra", {}).get("mean_welch_iso_error", float("nan"))) for x in by_k_w[kv]]))
                        for kv in k_w
                    ]
                    welch_by_r[str(rv)] = {
                        "M_ref": m0,
                        "K_grid": k_w,
                        "mean_pr_over_r": pr_w,
                        "mean_welch_iso_error": iso_w,
                        "pr_over_r_gain_min_to_max_K": (
                            float(pr_w[-1] - pr_w[0]) if (len(pr_w) >= 2 and math.isfinite(pr_w[-1]) and math.isfinite(pr_w[0])) else None
                        ),
                    }

            ppl_ratios_m0: List[float] = []
            ppl_ratios_mpos: List[float] = []
            for r in runs:
                pa = r.get("wikitext_ppl_after")
                run_base = r.get("wikitext_ppl_base") or base_ppl
                if run_base and pa is not None and math.isfinite(float(pa)) and float(run_base) > 0:
                    rat = float(pa) / float(run_base)
                    ppl_ratios.append(rat)
                    if int(r.get("M_squad", 0)) == 0:
                        ppl_ratios_m0.append(rat)
                    else:
                        ppl_ratios_mpos.append(rat)
                if r.get("gsm8k_after"):
                    gsm8k_probes.append(
                        {
                            "r_lora": int(r["r_lora"]),
                            "M_squad": int(r["M_squad"]),
                            "K": int(r["K"]),
                            **r["gsm8k_after"],
                        }
                    )

            # Crowding accuracy drop at MATCHED highest common K from M_min to peak crowding M > M_min
            crowding_drops: List[float] = []
            peak_crowding_drops: List[float] = []
            if len(ms) >= 2 and ks:
                m_lo = str(ms[0])
                for rv in ranks:
                    c_lo = crowding_by_r.get(str(rv), {}).get(m_lo)
                    if not c_lo or not c_lo.get("K_grid"):
                        continue
                    lo_map = dict(zip(c_lo["K_grid"], c_lo["alg_val_acc"]))
                    # Find highest M with overlapping K >= 2 (or any overlapping K)
                    best_drop_for_r: Optional[float] = None
                    last_m_drop_for_r: Optional[float] = None
                    for mv in ms[1:]:
                        c_m = crowding_by_r.get(str(rv), {}).get(str(mv))
                        if not c_m or not c_m.get("K_grid"):
                            continue
                        m_map = dict(zip(c_m["K_grid"], c_m["alg_val_acc"]))
                        common_ks = sorted(set(lo_map.keys()) & set(m_map.keys()))
                        if not common_ks:
                            continue
                        k_ref = common_ks[-1]
                        drop_v = float(lo_map[k_ref] - m_map[k_ref])
                        if best_drop_for_r is None or drop_v > best_drop_for_r:
                            best_drop_for_r = drop_v
                        if len(common_ks) >= 2 or last_m_drop_for_r is None:
                            last_m_drop_for_r = drop_v
                    if last_m_drop_for_r is not None:
                        crowding_drops.append(last_m_drop_for_r)
                    if best_drop_for_r is not None:
                        peak_crowding_drops.append(best_drop_for_r)

            distinct_bases = sorted(
                {
                    round(float(r.get("wikitext_ppl_base") or base_ppl), 2)
                    for r in runs
                    if (r.get("wikitext_ppl_base") or base_ppl)
                },
                reverse=True,
            )
            models_out[mid] = {
                "source": mdata["source"],
                "n_runs": len(runs),
                "ranks": ranks,
                "K_grid": ks,
                "M_grid": ms,
                "lora_params_by_r": params_by_r,
                "base_wikitext_ppl": base_ppl,
                "base_wikitext_ppls": distinct_bases,
                "mean_ppl_after": _safe_mean([r.get("wikitext_ppl_after") for r in runs]),
                "mean_ppl_ratio": _safe_mean(ppl_ratios),
                "mean_ppl_ratio_m0": _safe_mean(ppl_ratios_m0),
                "mean_ppl_ratio_mpos": _safe_mean(ppl_ratios_mpos),
                "median_ppl_ratio": float(np.median(ppl_ratios)) if ppl_ratios else None,
                "max_ppl_ratio": float(max(ppl_ratios)) if ppl_ratios else None,
                "mean_crowding_drop_maxK": _safe_mean(crowding_drops),
                "mean_peak_crowding_drop_matchedK": _safe_mean(peak_crowding_drops),
                "crowding_by_r": crowding_by_r,
                "welch_flattening_by_r": welch_by_r,
                "base_gsm8k": mdata["base_gsm8k"],
                "gsm8k_probes": gsm8k_probes,
                "lora_svd_controls": mdata["lora_svd_controls"],
            }

        result["llm_crowd"] = {
            "models_expected": list(HF_MODELS),
            "models_present": [m for m in HF_MODELS if m in models_out] + [m for m in models_out if m not in HF_MODELS],
            "models": models_out,
        }
        result["available"] = True
    else:
        result["llm_crowd"] = None

    return result


def compute_all_laws(bursts: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Compute aggregated statistics for all 4 POLYGROK laws from verified burst payloads."""
    law1 = compute_law1_scaling(bursts)
    law2 = compute_law2_critical_slowing_down(bursts, law1=law1)
    law3 = compute_law3_welch_inversion(bursts)
    law4 = compute_law4_ssb_crowding_llm(bursts, law1=law1)
    return _sanitize_json(
        {
            "law1_scaling": law1,
            "law2_critical_slowing_down": law2,
            "law3_welch_inversion": law3,
            "law4_ssb_crowding_llm": law4,
        }
    )


def load_and_verify_manifests(
    manifests_dir: str | Path,
    *,
    strict: bool = True,
) -> Dict[str, Any]:
    """Load all *.json manifests, verify SHA-256 and 0 privacy hits on every file, and return summary tables."""
    mdir = Path(manifests_dir)
    if not mdir.is_dir():
        raise FileNotFoundError(f"Manifests directory does not exist: {mdir}")

    json_files = sorted(mdir.glob("*.json"))
    verified_files: List[Dict[str, Any]] = []
    bursts: Dict[str, Dict[str, Any]] = {}

    for p in json_files:
        ok, info = verify_manifest(p)
        if not ok:
            if strict:
                raise ValueError(f"Manifest verification failed for {p.name}: {info}")
            verified_files.append({"file": p.name, "verified": False, "error": info})
            continue

        data = json.loads(p.read_text(encoding="utf-8"))
        burst_id = str(data.get("burst_id", ""))
        if p.name == "SUMMARY_aggregate.json" or burst_id == "SUMMARY_aggregate":
            # Skip embedding prior SUMMARY_aggregate.json inside verified_files to prevent stale self-referential hashes
            continue

        bkey = classify_burst_key(burst_id, p.name)
        verified_files.append(
            {"file": p.name, "burst_id": burst_id, "burst_key": bkey, "sha256": info, "verified": True}
        )
        if bkey is not None:
            bursts[bkey] = data

    present = [b for b in EXPECTED_BURSTS if b in bursts]
    missing = [b for b in EXPECTED_BURSTS if b not in bursts]
    coverage = {
        "expected_bursts": list(EXPECTED_BURSTS),
        "present_bursts": present,
        "missing_bursts": missing,
        "n_present": len(present),
        "n_expected": len(EXPECTED_BURSTS),
        "coverage_fraction": round(len(present) / len(EXPECTED_BURSTS), 4),
    }
    summary_tables = compute_all_laws(bursts)

    return _sanitize_json(
        {
            "manifests_dir": str(mdir),
            "coverage": coverage,
            "verified_files": verified_files,
            "summary_tables": summary_tables,
        }
    )


def render_summary_markdown(aggregate: Dict[str, Any], *, summary_sha256: Optional[str] = None) -> str:
    """Render structured markdown summary tables for Laws 1-4."""
    cov = aggregate["coverage"]
    st = aggregate["summary_tables"]
    lines: List[str] = [
        "# POLYGROK v1.1 — Aggregated Results & Summary Tables",
        "",
        f"**Burst Coverage:** {cov['n_present']} / {cov['n_expected']} "
        f"({cov['coverage_fraction'] * 100:.1f}%) — "
        f"Present: `{', '.join(cov['present_bursts']) or 'none'}` | "
        f"Missing: `{', '.join(cov['missing_bursts']) or 'none'}`",
        "",
        "## Manifest SHA-256 Verification",
        "",
        "| File | Burst Key | Burst ID | SHA-256 (prefix) | Status |",
        "|---|---|---|---|---|",
    ]
    for vf in aggregate.get("verified_files", []):
        sha = str(vf.get("sha256", ""))[:16]
        status = "PASS" if vf.get("verified") else f"FAIL ({vf.get('error', '')})"
        lines.append(f"| `{vf['file']}` | `{vf.get('burst_key', '—')}` | `{vf.get('burst_id', '—')}` | `{sha}` | {status} |")
    if summary_sha256:
        lines.append(f"| `SUMMARY_aggregate.json` | `SUMMARY` | `SUMMARY_aggregate` | `{summary_sha256[:16]}` | PASS |")

    # Law 1
    l1 = st["law1_scaling"]
    lines.extend(["", "## Law 1 — Algorithmic Superposition vs. Memorization Scaling Walls", ""])
    if not l1.get("available"):
        lines.append("_No Law 1 manifests present yet._")
    else:
        lines.extend(
            [
                "| Substrate / Regime | Source | Exponent $\\nu$ | 95% Bootstrap CI | $R^2$ | Gap $\\Delta\\nu$ (95% CI) |",
                "|---|---|---:|---|---:|---|",
            ]
        )
        tx = l1.get("task_xor_k")
        if tx and tx.get("nu_alg"):
            f = tx["nu_alg"]
            lines.append(
                f"| TASK-XOR-K (deg-2, strict $\\ge 0.95$) | `{tx['source']}` | {_fmt(f.get('nu'))} | "
                f"[{_fmt(f.get('ci_low'))}, {_fmt(f.get('ci_high'))}] | {_fmt(f.get('r2'))} | — |"
            )
            f90 = tx.get("nu_alg_val90") or {}
            if f90:
                lines.append(
                    f"| TASK-XOR-K (deg-2, $\\ge 0.90$) | `{tx['source']}` | {_fmt(f90.get('nu'))} | "
                    f"[{_fmt(f90.get('ci_low'))}, {_fmt(f90.get('ci_high'))}] | {_fmt(f90.get('r2'))} | — |"
                )
            f75 = tx.get("nu_alg_val75_midpoint") or {}
            if f75:
                lines.append(
                    f"| TASK-XOR-K (deg-2, $0.75$ midpoint) | `{tx['source']}` | {_fmt(f75.get('nu'))} | "
                    f"[{_fmt(f75.get('ci_low'))}, {_fmt(f75.get('ci_high'))}] | {_fmt(f75.get('r2'))} | — |"
                )
        mm = l1.get("mem_m")
        if mm:
            fl_u = mm.get("nu_mem_low_wd_uncensored") or {}
            gl_u = mm.get("delta_nu_low_wd_uncensored") or {}
            if fl_u:
                gap_s = f"{_fmt(gl_u.get('delta_nu'), signed=True)} [{_fmt(gl_u.get('ci_low'))}, {_fmt(gl_u.get('ci_high'))}]" if gl_u else "—"
                lines.append(
                    f"| MEM-M (low-WD, uncensored $d\\le 96$) | `{mm['source']}` | {_fmt(fl_u.get('nu'))} | "
                    f"[{_fmt(fl_u.get('ci_low'))}, {_fmt(fl_u.get('ci_high'))}] | {_fmt(fl_u.get('r2'))} | {gap_s} |"
                )
            fl = mm.get("nu_mem_low_wd") or {}
            gl = mm.get("delta_nu_low_wd") or {}
            if fl:
                gap_s = f"{_fmt(gl.get('delta_nu'), signed=True)} [{_fmt(gl.get('ci_low'))}, {_fmt(gl.get('ci_high'))}]" if gl else "—"
                lines.append(
                    f"| MEM-M (low-WD, all widths) | `{mm['source']}` | {_fmt(fl.get('nu'))} | "
                    f"[{_fmt(fl.get('ci_low'))}, {_fmt(fl.get('ci_high'))}] | {_fmt(fl.get('r2'))} | {gap_s} |"
                )
            fm = mm.get("nu_mem_matched_wd") or {}
            gm = mm.get("delta_nu_matched_wd") or {}
            if fm:
                gap_s = f"{_fmt(gm.get('delta_nu'), signed=True)} [{_fmt(gm.get('ci_low'))}, {_fmt(gm.get('ci_high'))}]" if gm else "—"
                lines.append(
                    f"| MEM-M (matched-WD) | `{mm['source']}` | {_fmt(fm.get('nu'))} | "
                    f"[{_fmt(fm.get('ci_low'))}, {_fmt(fm.get('ci_high'))}] | {_fmt(fm.get('r2'))} | {gap_s} |"
                )
        d3 = l1.get("task_parity_deg3")
        if d3 and d3.get("nu_deg3"):
            f = d3["nu_deg3"]
            lines.append(
                f"| TASK-PARITY-K (deg-3) | `{d3['source']}` | {_fmt(f.get('nu'))} | "
                f"[{_fmt(f.get('ci_low'))}, {_fmt(f.get('ci_high'))}] | {_fmt(f.get('r2'))} | — |"
            )
        sp = l1.get("sparse_circuit_k")
        if sp:
            f = sp.get("nu_sim") or {}
            if f.get("nu") is not None:
                lines.append(
                    f"| SPARSE-CIRCUIT-K ($\\nu_{{sim}}$, s=4) | `{sp['source']}` | {_fmt(f.get('nu'))} | "
                    f"[{_fmt(f.get('ci_low'))}, {_fmt(f.get('ci_high'))}] | {_fmt(f.get('r2'))} | — |"
                )
            elif sp.get("max_solved_k_over_d") is not None:
                lines.append(
                    f"| SPARSE-CIRCUIT-K (s=4, right-censored) | `{sp['source']}` | — *(grid-censored)* | "
                    f"Max solved: $\\ge {sp['max_solved_k_over_d']:.2f}\\times d$ | — | — |"
                )
        gk = l1.get("group_k")
        if gk:
            f1 = gk.get("nu_1L") or {}
            f2 = gk.get("nu_2L") or {}
            gd = gk.get("delta_nu_depth") or {}
            if f1:
                lines.append(
                    f"| GROUP-K (1-Layer) | `{gk['source']}` | {_fmt(f1.get('nu'))} | "
                    f"[{_fmt(f1.get('ci_low'))}, {_fmt(f1.get('ci_high'))}] | {_fmt(f1.get('r2'))} | — |"
                )
            if f2:
                gap_s = f"{_fmt(gd.get('delta_nu'), signed=True)} [{_fmt(gd.get('ci_low'))}, {_fmt(gd.get('ci_high'))}]" if gd else "—"
                lines.append(
                    f"| GROUP-K (2-Layer) | `{gk['source']}` | {_fmt(f2.get('nu'))} | "
                    f"[{_fmt(f2.get('ci_low'))}, {_fmt(f2.get('ci_high'))}] | {_fmt(f2.get('r2'))} | {gap_s} |"
                )
            med_g = gk.get("layer1_mediation_grokked")
            med_a = gk.get("layer1_mediation_all")
            if med_g:
                lines.extend(
                    [
                        "",
                        f"**GROUP-K 2L Layer-1 Activation-Patching Mediation (grokked, $n={med_g['n_runs']}$):** "
                        f"Task-0 match = {_fmt(med_g.get('match_task0_mean'))}, "
                        f"Task-1 match = {_fmt(med_g.get('match_task1_mean'))}, "
                        f"Shared-Adder conjugated match = {_fmt(med_g.get('match_shared_adder_mean'))}.",
                    ]
                )
            elif med_a:
                lines.extend(
                    [
                        "",
                        f"**GROUP-K 2L Layer-1 Activation-Patching Mediation:** `0 / {med_a['n_runs']}` 2-Layer $K \\ge 2$ runs grokked "
                        f"(unpatched models stayed at uniform chance $1/53 = 0.019$); Layer-1 patching mediation is therefore "
                        f"inapplicable on converged circuits (ungrokked raw diagnostic: shared-adder = {_fmt(med_a.get('match_shared_adder_mean'))}).",
                    ]
                )

    # Law 2
    l2 = st["law2_critical_slowing_down"]
    lines.extend(["", "## Law 2 — Critical Slowing Down & Dynamical Wall Agreement", ""])
    if not l2.get("available"):
        lines.append("_No Law 2 manifests present yet._")
    else:
        lines.extend(
            [
                "| Width $d$ | $K_{c,\\mathrm{dyn}}$ | Logistic $K_c$ | $\\lvert K_{c,\\mathrm{dyn}} - K_c\\rvert / K_c$ | Exponent $\\gamma$ | $\\Delta\\mathrm{AIC}$ | $\\Delta\\mathrm{AIC}_c$ | $R^2_{\\log}$ |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for d_str, entry in sorted(l2["by_width"].items(), key=lambda kv: int(kv[0])):
            f = entry.get("fit") or {}
            lines.append(
                f"| {d_str} | {_fmt(f.get('K_c_dyn'), 2)} | {_fmt(entry.get('K_c_logistic'), 2)} | "
                f"{_fmt(entry.get('rel_diff_kc_dyn_vs_logistic'), 3)} | {_fmt(f.get('gamma'), 3)} | "
                f"{_fmt(f.get('delta_aic_vs_exp'), 2, signed=True)} | {_fmt(f.get('delta_aicc_vs_exp'), 2, signed=True)} | {_fmt(f.get('r2_log'), 3)} |"
            )

    # Law 3
    l3 = st["law3_welch_inversion"]
    lines.extend(["", "## Law 3 — Welch-Frame Rank-Complexity Decoupling (Transient $t_{\\mathrm{grok}}$ & Converged $t_{\\mathrm{eq}}$)", ""])
    if not l3.get("available"):
        lines.append("_No Law 3 manifests present yet._")
    else:
        lines.extend(
            [
                "| Norm Mode | Matrix | Low-$\\Pi$ $\\Delta\\mathrm{PR}_{\\mathrm{grok}}$ | High-$\\Pi$ $\\Delta\\mathrm{PR}_{\\mathrm{grok}}$ | Low-$\\Pi$ $\\Delta\\mathrm{PR}_{\\mathrm{eq}}$ | High-$\\Pi$ $\\Delta\\mathrm{PR}_{\\mathrm{eq}}$ | Crossover $\\Pi^*_{\\mathrm{eq}}$ | Strict Overshoot ($>0$)? |",
                "|---|---|---:|---:|---:|---:|---:|---|",
            ]
        )
        for label, key in (("LayerNorm", "spectral_ln"), ("No-LayerNorm", "spectral_noln")):
            block = l3.get(key)
            if not block:
                continue
            for mname in PRIMARY_MATRICES:
                inv = block["inversions"][mname]
                lines.append(
                    f"| {label} | `{mname}` | {_fmt(inv.get('low_pi_delta_pr_grok_mean'), 2, signed=True)} | "
                    f"{_fmt(inv.get('high_pi_delta_pr_grok_mean'), 2, signed=True)} | "
                    f"{_fmt(inv.get('low_pi_delta_pr_eq_mean'), 2, signed=True)} | "
                    f"{_fmt(inv.get('high_pi_delta_pr_eq_mean'), 2, signed=True)} | "
                    f"{_fmt(inv.get('pi_star_eq'), 3)} | {'YES' if inv.get('sign_inversion_eq_observed') else 'NO'} |"
                )

        slt = l3.get("slt_dds_act")
        if slt:
            n_clean = slt.get("n_grokked_clean", 0)
            lines.extend(
                [
                    "",
                    f"**SLT-LLC / Fisher-Gram DDS / Conditional Activation Rank Decoupling** (`{slt['source']}`, "
                    f"$n={n_clean}$ cleanly grokked / {slt.get('n_total_records', len(slt.get('records', [])))} total probes): "
                    f"Strict $\\Delta\\mathrm{{PR}}_{{\\mathrm{{eq}}}}(W_{{in,1}})>0$ overshoot above MP $t_{{\\mathrm{{mem}}}}$ bulk = "
                    f"`{slt['n_superposition_records']} / {n_clean}` (falsified); "
                    f"complexity drops on cleanly grokked runs: Fisher-Gram $\\Delta\\mathrm{{DDS}}<0$ in "
                    f"`{slt.get('n_dds_drop_clean', 0)} / {n_clean}`, activation rank $\\Delta r_{{\\mathrm{{eff}}}}(H_1|u_k)<0$ in "
                    f"`{slt.get('n_act_drop_clean', 0)} / {n_clean}`, No-LN $\\Delta\\lambda_{{\\mathrm{{LLC}}}}<0$ in "
                    f"`{slt.get('n_noln_llc_drop_clean', 0)} / {slt.get('n_noln_clean', 0)}`.",
                ]
            )
        nc = l3.get("negative_controls")
        if nc:
            lines.append(
                f"**Negative Controls:** Clean val = {_fmt(nc.get('mean_val_clean'))}, "
                f"Norm-matched random spectrum = {_fmt(nc.get('mean_val_random_spectrum'))}, "
                f"SVD-80% low-$\\Pi$ = {_fmt(nc.get('low_pi_svd80_acc'))} vs high-$\\Pi$ = {_fmt(nc.get('high_pi_svd80_acc'))}."
            )
        sb = l3.get("shared_basis_positive_control")
        if sb:
            lines.append(
                f"**Shared-Basis Positive Control:** At $K={sb.get('max_K_tested')}$, "
                f"grok rate = {_fmt(sb.get('max_K_grok_rate'))}, "
                "$\\Delta\\mathrm{PR}_{\\mathrm{eq}}(W_{in,1})$ = "
                f"{_fmt(sb.get('max_K_delta_pr_eq_win1'), 2, signed=True)}."
            )

    # Law 4
    l4 = st["law4_ssb_crowding_llm"]
    lines.extend(["", "## Law 4 — Spontaneous Symmetry Breaking, Coupled Crowding & LLM-CROWD", ""])
    if not l4.get("available"):
        lines.append("_No Law 4 manifests present yet._")
    else:
        ssb = l4.get("ssb")
        if ssb and ssb.get("seed_swap_by_K"):
            lines.extend(
                [
                    "### 4a. Seed-Swap Spontaneous Symmetry Breaking",
                    "",
                    "| $K$ | Seeds | Mean Gini $G_{\\mathrm{SSB}}$ | Mean Dip | Median Dip $p$ | Mean Jaccard | Random Exp. | Ratio |",
                    "|---:|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for k_str, entry in sorted(ssb["seed_swap_by_K"].items(), key=lambda kv: int(kv[0])):
                jac = entry.get("jaccard") or {}
                lines.append(
                    f"| {k_str} | {entry['n_seeds']} | {_fmt(entry.get('gini_mean'))} | "
                    f"{_fmt(entry.get('dip_mean'))} | {_fmt(entry.get('dip_p_median'), 4)} | "
                    f"{_fmt(jac.get('mean_jaccard'))} | {_fmt(jac.get('expected_random_jaccard'))} | "
                    f"{_fmt(jac.get('ratio_to_random'), 2)} |"
                )
        elif ssb and ssb.get("regimes"):
            lines.extend(
                [
                    "### 4a. Spontaneous Symmetry Breaking Across Capacity Regimes",
                    "",
                    "| Regime | Runs | Mean Gini $G_{\\mathrm{SSB}}$ | Peak Gini $G_{\\mathrm{SSB}}$ |",
                    "|---|---:|---:|---:|",
                ]
            )
            for rk, rlbl in (
                ("sub_critical", "Sub-Critical ($K < 0.7 K_c$)"),
                ("critical_band", "Critical Band ($0.7\\text{–}1.5 K_c$)"),
                ("overloaded", "Overloaded ($K > 1.5 K_c$)"),
            ):
                rb = ssb["regimes"].get(rk)
                if rb:
                    lines.append(
                        f"| {rlbl} | {rb['n_runs']} | {_fmt(rb.get('gini_mean'))} | {_fmt(rb.get('gini_max'))} |"
                    )
            rep_b = ssb.get("representative_bimodal")
            if rep_b and rep_b.get("winners") is not None:
                lines.append(
                    f"\n> **Representative Bimodal Showcase (`{rep_b.get('source', 'B01')}`, $d={rep_b['d']}, K={rep_b['K']}$):** "
                    f"winners/mid/losers = `{rep_b['winners']}/{rep_b['intermediate']}/{rep_b['losers']}`, "
                    f"$G_{{\\mathrm{{SSB}}}} = {_fmt(rep_b.get('gini'))}$, Hartigan $p = {_fmt(rep_b.get('hartigan_p'), 4)}$."
                )

        cc = l4.get("coupled_crowding")
        if cc:
            lines.extend(
                [
                    "",
                    "### 4b. Coupled TASK-XOR-K + MEM-M Crowding Frontier",
                    "",
                    "| Width $d$ | $K_{c,0}$ | $M_{c,0}$ | $\\beta_K$ | $\\beta_M$ | $R^2$ | Note |",
                    "|---:|---:|---:|---:|---:|---:|---|",
                ]
            )
            for d_str, entry in sorted(cc["by_width"].items(), key=lambda kv: int(kv[0])):
                cl = entry.get("sub_threshold_crowding_law") or entry.get("crowding_law") or {}
                note = "lower bound hit ($\\beta_M=0.15$)" if cl.get("bound_hit_beta_M") else "interior fit"
                lines.append(
                    f"| {d_str} | {_fmt(cl.get('Kc0'), 1)} | {_fmt(cl.get('Mc0'), 0)} | "
                    f"{_fmt(cl.get('beta_K'))} | {_fmt(cl.get('beta_M'))} | {_fmt(cl.get('r2'))} | {note} |"
                )
                re_info = entry.get("reentrant_rebound")
                if re_info and re_info.get("reentrant_observed"):
                    lines.append(
                        f"\n> **Re-Entrant Memory Crowding ($d={d_str}$):** Sub-threshold active memorization "
                        f"($M \\le {re_info['trough_M']:.0f}$, mem acc = {_fmt(re_info['trough_mem_acc'])}) drops "
                        f"$K_c$ by **{re_info['antagonistic_drop_pct']:.1f}%** to {re_info['trough_K_c']:.1f}; "
                        f"above $M_c$ ($M={re_info['rebound_M']:.0f}$, mem acc = {_fmt(re_info['rebound_mem_acc'])}), "
                        f"$K_c$ **rebounds +{re_info['rebound_recovery_pct']:.1f}%** to {re_info['rebound_K_c']:.1f}."
                    )

        llm = l4.get("llm_crowd")
        if llm:
            lines.extend(
                [
                    "",
                    "### 4c. LLM-CROWD (Fixed-$r_{\\mathrm{LoRA}}$ Crowding & $\\Delta W$ Welch Flattening)",
                    "",
                    "| Model | Runs | Base WikiText-2 PPL | Mean PPL Ratio | Mean Crowding Drop (max $K$) | Max $\\Delta(\\mathrm{PR}/r)$ |",
                    "|---|---:|---:|---:|---:|---:|",
                ]
            )
            for mid in llm["models_present"]:
                md = llm["models"][mid]
                gains = [
                    w.get("pr_over_r_gain_min_to_max_K")
                    for w in md.get("welch_flattening_by_r", {}).values()
                    if w.get("pr_over_r_gain_min_to_max_K") is not None
                ]
                max_gain = max(gains) if gains else None
                bases_list = md.get("base_wikitext_ppls") or []
                base_str = " / ".join(f"{b:.2f}" for b in bases_list) if len(bases_list) > 1 else _fmt(md.get("base_wikitext_ppl"), 2)
                lines.append(
                    f"| `{mid}` | {md['n_runs']} | {base_str} | "
                    f"{_fmt(md.get('mean_ppl_ratio'), 3)} | {_fmt(md.get('mean_crowding_drop_maxK'), 3)} | "
                    f"{_fmt(max_gain, 3, signed=True)} |"
                )

    lines.append("")
    return _github_safe_markdown_math("\n".join(lines))


def _github_safe_markdown_math(md: str) -> str:
    """Wrap GitHub-fragile inline `$...$` expressions in `$`...`$` so GFM never mangles `_`, `%`, or `-`."""
    out: List[str] = []
    in_fence = False
    in_display = False
    for line in md.splitlines(keepends=True):
        stripped = line.lstrip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            out.append(line)
            continue
        if in_fence:
            out.append(line)
            continue
        if stripped.startswith("$$"):
            if stripped.rstrip().endswith("$$") and len(stripped.strip()) > 4:
                inner_d = stripped.strip()[2:-2].strip()
                out.append(f"$$\n{inner_d}\n$$\n")
            else:
                in_display = not in_display
                out.append(line)
            continue
        if in_display:
            out.append(line)
            continue
        res: List[str] = []
        i, n = 0, len(line)
        while i < n:
            if line[i : i + 2] == "$`":
                end = line.find("`$", i + 2)
                if end != -1:
                    res.append(line[i : end + 2])
                    i = end + 2
                    continue
            if line[i] == "`":
                j = i
                while j < n and line[j] == "`":
                    j += 1
                ticks = line[i:j]
                end = line.find(ticks, j)
                if end != -1:
                    res.append(line[i : end + len(ticks)])
                    i = end + len(ticks)
                    continue
            if line[i] == "$" and (i == 0 or line[i - 1] != "\\"):
                j = i + 1
                found = -1
                while j < n:
                    if line[j] == "\\" and j + 1 < n:
                        j += 2
                        continue
                    if line[j] == "$":
                        found = j
                        break
                    j += 1
                if found != -1 and found > i + 1:
                    inner = line[i + 1 : found]
                    if "`" not in inner and not inner[0].isspace() and not inner[-1].isspace():
                        prev_ch = line[i - 1] if i > 0 else " "
                        next_ch = line[found + 1] if found + 1 < n else " "
                        needs = (
                            any(c in inner for c in ("_", "%", "*", "{", "}", "\\", "|"))
                            or prev_ch == "-"
                            or prev_ch.isalnum()
                            or next_ch == "-"
                            or next_ch.isalnum()
                        )
                        res.append(f"$`{inner}`$" if needs else line[i : found + 1])
                        i = found + 1
                        continue
            res.append(line[i])
            i += 1
        out.append("".join(res))
    return "".join(out)


def run_analysis(
    manifests_dir: str | Path = "results/manifests",
    summary_json_path: Optional[str | Path] = None,
    summary_md_path: Optional[str | Path] = "results/summary_tables.md",
    *,
    strict: bool = True,
) -> Dict[str, Any]:
    """Run full verification + 4-law aggregation and write verified JSON and Markdown outputs."""
    mdir = Path(manifests_dir)
    aggregate = load_and_verify_manifests(mdir, strict=strict)

    json_out = Path(summary_json_path) if summary_json_path is not None else (mdir / "SUMMARY_aggregate.json")
    write_manifest(
        json_out,
        burst_id="SUMMARY_aggregate",
        payload=aggregate,
        metadata={
            "n_bursts_present": aggregate["coverage"]["n_present"],
            "n_bursts_expected": aggregate["coverage"]["n_expected"],
        },
    )
    ok, digest = verify_manifest(json_out)
    if not ok:
        raise RuntimeError(f"Written SUMMARY_aggregate.json failed self-verification: {digest}")

    md_path_str: Optional[str] = None
    if summary_md_path is not None:
        md_path = Path(summary_md_path)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_text = render_summary_markdown(aggregate, summary_sha256=digest)
        hits = privacy_scan_text(md_text)
        if hits:
            raise ValueError(f"Refusing to write {md_path}: privacy/secret pattern matched: {hits}")
        md_path.write_text(md_text, encoding="utf-8")
        md_path_str = str(md_path)

    return {
        "aggregate": aggregate,
        "summary_json_path": str(json_out),
        "summary_json_sha256": digest,
        "summary_md_path": md_path_str,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Verify POLYGROK manifests and compute 4-law summary tables.")
    parser.add_argument("--manifests-dir", default="results/manifests", help="Directory containing B01-B11 *.json manifests.")
    parser.add_argument("--summary-json", default=None, help="Output path for SHA-256 verified SUMMARY_aggregate.json.")
    parser.add_argument("--summary-md", default="results/summary_tables.md", help="Output path for Markdown summary tables.")
    args = parser.parse_args(argv)

    out = run_analysis(
        manifests_dir=args.manifests_dir,
        summary_json_path=args.summary_json,
        summary_md_path=args.summary_md,
        strict=True,
    )
    cov = out["aggregate"]["coverage"]
    print(
        f"[POLYGROK analysis] Verified {cov['n_present']}/{cov['n_expected']} bursts | "
        f"JSON={out['summary_json_path']} (sha256={out['summary_json_sha256'][:12]}) | "
        f"MD={out['summary_md_path']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
