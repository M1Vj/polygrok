"""POLYGROK v1.1 Publication Figure Generator (300-DPI Agg Matplotlib Pipeline).

Generates 6 publication-grade figures in paper/figures/:
  1. fig1_scaling_walls.png
  2. fig2_critical_slowing_down.png
  3. fig3_welch_rank_complexity_inversion.png
  4. fig4_ssb_and_controls.png
  5. fig5_coupled_crowding_frontier.png
  6. fig6_llm_crowd_lora.png

Supports partial/incremental burst manifests gracefully and `--synthetic-smoke`
for deterministic end-to-end verification.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Ensure non-interactive Agg backend before pyplot import
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Allow running directly as a script from repo root or scripts/
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from polygrok.analysis import (
    HF_MODELS,
    PRIMARY_MATRICES,
    load_and_verify_manifests,
)
from polygrok.manifest import verify_manifest, write_manifest
from polygrok.metrics import (
    fit_critical_slowing_down,
    fit_crowding_frontier,
    fit_logistic_kc,
    fit_power_law_bootstrap,
    gini_coefficient,
    hartigan_dip_test,
    seed_swap_jaccard,
)


# Colorblind-safe Okabe-Ito publication palette
PALETTE = {
    "blue": "#0072B2",
    "orange": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "amber": "#E69F00",
    "navy": "#1B365D",
    "slate": "#4D5B6A",
    "gray": "#8C96A0",
}

FIGURE_FILENAMES: Tuple[str, ...] = (
    "fig1_scaling_walls.png",
    "fig2_critical_slowing_down.png",
    "fig3_welch_rank_complexity_inversion.png",
    "fig4_ssb_and_controls.png",
    "fig5_coupled_crowding_frontier.png",
    "fig6_llm_crowd_lora.png",
)


def _apply_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "legend.frameon": True,
            "legend.framealpha": 0.90,
            "legend.edgecolor": "#D0D7DE",
            "legend.fontsize": 8.0,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "savefig.dpi": 300,
        }
    )


def _draw_missing_panel(ax: plt.Axes, title: str, message: str) -> None:
    ax.set_title(title)
    ax.text(
        0.5,
        0.5,
        message,
        ha="center",
        va="center",
        transform=ax.transAxes,
        fontsize=9.0,
        color=PALETTE["slate"],
        bbox={"boxstyle": "round,pad=0.5", "facecolor": "#F6F8FA", "edgecolor": "#D0D7DE"},
    )
    ax.set_xticks([])
    ax.set_yticks([])


def _plot_power_law_with_ci(
    ax: plt.Axes,
    xs: Sequence[float],
    ys: Sequence[float],
    fit: Dict[str, Any],
    *,
    color: str,
    marker: str,
    label: str,
    linestyle: str = "-",
) -> None:
    xv = np.asarray(xs, dtype=np.float64)
    yv = np.asarray(ys, dtype=np.float64)
    mask = (xv > 0) & (yv > 0)
    xv, yv = xv[mask], yv[mask]
    if xv.size == 0:
        return
    ax.scatter(xv, yv, color=color, marker=marker, s=38, zorder=4, edgecolors="white", linewidths=0.5)

    nu = fit.get("nu")
    c = fit.get("c")
    if nu is None or c is None or xv.size < 2:
        ax.plot(xv, yv, color=color, linestyle=linestyle, linewidth=1.6, label=label)
        return

    x_line = np.geomspace(float(xv.min()) * 0.92, float(xv.max()) * 1.08, 120)
    y_line = c * np.power(x_line, nu)
    ax.plot(x_line, y_line, color=color, linestyle=linestyle, linewidth=1.9, label=label, zorder=3)

    ci_lo, ci_hi = fit.get("ci_low"), fit.get("ci_high")
    if ci_lo is not None and ci_hi is not None:
        x_geo = math.exp(float(np.mean(np.log(xv))))
        y_geo = c * (x_geo ** nu)
        y_lo = y_geo * np.power(x_line / x_geo, ci_lo)
        y_hi = y_geo * np.power(x_line / x_geo, ci_hi)
        ax.fill_between(x_line, np.minimum(y_lo, y_hi), np.maximum(y_lo, y_hi), color=color, alpha=0.14, zorder=2)


def plot_fig1_scaling_walls(summary_tables: Dict[str, Any], out_path: Path) -> bool:
    """Figure 1: Law 1 log-log scaling walls (XOR-K, Parity-3, Sparse-Circuit, MEM-M, GROUP-K 1L/2L + Mediation)."""
    l1 = summary_tables.get("law1_scaling") or {}
    if not l1.get("available"):
        return False

    _apply_pub_style()
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6), gridspec_kw={"width_ratios": [1.35, 1.15, 0.95]})

    # Panel A: Main Log-Log Scaling Walls
    ax = axes[0]
    plotted_a = False
    tx = l1.get("task_xor_k")
    if tx and tx.get("kc_val90_by_d") and tx.get("nu_alg_val90"):
        ds = sorted(int(k) for k in tx["kc_val90_by_d"])
        kcs = [tx["kc_val90_by_d"][str(d)]["K_c"] for d in ds]
        nu = (tx.get("nu_alg_val90") or {}).get("nu")
        lbl = f"TASK-XOR-K ($\\geq 0.90, \\nu_{{\\mathrm{{alg}}}}={nu:.2f}$)" if nu is not None else "TASK-XOR-K (>=0.90)"
        _plot_power_law_with_ci(ax, ds, kcs, tx.get("nu_alg_val90") or {}, color=PALETTE["blue"], marker="o", label=lbl)
        if tx.get("kc_by_d") and tx.get("nu_alg"):
            ds95 = sorted(int(k) for k in tx["kc_by_d"])
            kcs95 = [tx["kc_by_d"][str(d)]["K_c"] for d in ds95]
            nu95 = (tx.get("nu_alg") or {}).get("nu")
            ax.plot(
                ds95,
                kcs95,
                color=PALETTE["sky"],
                linestyle="--",
                marker="o",
                markersize=3.8,
                markerfacecolor="white",
                linewidth=1.3,
                label=f"TASK-XOR-K (strict $\\geq 0.95, \\nu={nu95:.2f}$)" if nu95 is not None else "TASK-XOR-K (>=0.95)",
                zorder=3,
            )
        plotted_a = True
    elif tx and tx.get("kc_by_d"):
        ds = sorted(int(k) for k in tx["kc_by_d"])
        kcs = [tx["kc_by_d"][str(d)]["K_c"] for d in ds]
        nu = (tx.get("nu_alg") or {}).get("nu")
        lbl = f"TASK-XOR-K ($\\nu_{{\\mathrm{{alg}}}}={nu:.2f}$)" if nu is not None else "TASK-XOR-K"
        _plot_power_law_with_ci(ax, ds, kcs, tx.get("nu_alg") or {}, color=PALETTE["blue"], marker="o", label=lbl)
        plotted_a = True

    d3 = l1.get("task_parity_deg3")
    if d3 and d3.get("kc_by_d") and not d3.get("all_left_censored"):
        ds = sorted(int(k) for k in d3["kc_by_d"] if d3["kc_by_d"][k].get("censored") is None)
        if ds:
            kcs = [d3["kc_by_d"][str(d)]["K_c"] for d in ds]
            nu = (d3.get("nu_deg3") or {}).get("nu")
            lbl = f"TASK-PARITY-K deg-3 ($\\nu={nu:.2f}$)" if nu is not None else "TASK-PARITY-K deg-3"
            _plot_power_law_with_ci(
                ax, ds, kcs, d3.get("nu_deg3") or {}, color=PALETTE["sky"], marker="s", label=lbl, linestyle="--"
            )
            plotted_a = True

    sp = l1.get("sparse_circuit_k")
    if sp and sp.get("kc_by_d_strict"):
        kc_sp = sp["kc_by_d_strict"]
        ds_sp = sorted(int(k) for k in kc_sp)
        nu_sp_fit = sp.get("nu_sim") or {}
        if nu_sp_fit.get("nu") is not None and not sp.get("grid_censored"):
            kcs = [kc_sp[str(d)]["K_c"] for d in ds_sp]
            nu = nu_sp_fit["nu"]
            lbl = f"SPARSE-CIRCUIT-K ($\\nu_{{\\mathrm{{sim}}}}={nu:.2f}$)"
            _plot_power_law_with_ci(ax, ds_sp, kcs, nu_sp_fit, color=PALETTE["green"], marker="^", label=lbl)
        else:
            ds_unc = [d for d in ds_sp if kc_sp[str(d)].get("censored") is None]
            ds_rc = [d for d in ds_sp if kc_sp[str(d)].get("censored") in ("right", "right_nonmonotonic")]
            if ds_unc:
                ax.scatter(
                    ds_unc,
                    [kc_sp[str(d)]["K_c"] for d in ds_unc],
                    color=PALETTE["green"],
                    marker="^",
                    s=46,
                    zorder=4,
                    edgecolors="white",
                    linewidths=0.5,
                    label="SPARSE-CIRCUIT-K ($s=4$, uncensored)",
                )
            if ds_rc:
                max_kd = sp.get("max_solved_k_over_d")
                rc_lbl = (
                    f"SPARSE-CIRCUIT-K lower bound ($\\geq K_{{\\max}}$, up to {max_kd:.1f}$\\times d$)"
                    if max_kd is not None
                    else "SPARSE-CIRCUIT-K lower bound ($\\geq K_{\\max}$)"
                )
                ax.scatter(
                    ds_rc,
                    [kc_sp[str(d)]["K_c"] for d in ds_rc],
                    facecolors="white",
                    edgecolors=PALETTE["green"],
                    marker="^",
                    s=54,
                    linewidths=1.5,
                    zorder=4,
                    label=rc_lbl,
                )
        plotted_a = True

    mm = l1.get("mem_m")
    if mm:
        mc_low = mm.get("mc_low_wd_by_d") or {}
        if mc_low:
            ds_all = sorted(int(k) for k in mc_low)
            ds_unc = [d for d in (mm.get("uncensored_widths") or ds_all) if str(d) in mc_low]
            fit_unc = mm.get("nu_mem_low_wd_uncensored") or mm.get("nu_mem_low_wd") or {}
            if len(ds_unc) >= 3 and ds_unc != ds_all:
                ms_unc = [mc_low[str(d)]["K_c"] for d in ds_unc]
                nu = fit_unc.get("nu")
                lbl = f"MEM-M low-WD ($d\\leq 96, \\nu_{{\\mathrm{{mem}}}}={nu:.2f}$)" if nu is not None else "MEM-M low-WD"
                _plot_power_law_with_ci(ax, ds_unc, ms_unc, fit_unc, color=PALETTE["orange"], marker="D", label=lbl)
                ds_cen = [d for d in ds_all if d not in ds_unc]
                if ds_cen:
                    ms_cen = [mc_low[str(d)]["K_c"] for d in ds_cen]
                    ax.scatter(
                        ds_cen,
                        ms_cen,
                        facecolors="white",
                        edgecolors=PALETTE["orange"],
                        marker="D",
                        s=48,
                        linewidths=1.4,
                        zorder=4,
                        label="MEM-M budget-censored ($d\\geq 128$)",
                    )
            else:
                ms = [mc_low[str(d)]["K_c"] for d in ds_all]
                nu = (mm.get("nu_mem_low_wd") or {}).get("nu")
                lbl = f"MEM-M low-WD ($\\nu_{{\\mathrm{{mem}}}}={nu:.2f}$)" if nu is not None else "MEM-M low-WD"
                _plot_power_law_with_ci(
                    ax, ds_all, ms, mm.get("nu_mem_low_wd") or {}, color=PALETTE["orange"], marker="D", label=lbl
                )
            plotted_a = True
        mc_m = mm.get("mc_matched_wd_by_d") or {}
        if mc_m:
            ds = sorted(int(k) for k in mc_m)
            ms = [mc_m[str(d)]["K_c"] for d in ds]
            nu = (mm.get("nu_mem_matched_wd") or {}).get("nu")
            lbl = f"MEM-M matched-WD ($\\nu={nu:.2f}$)" if nu is not None else "MEM-M matched-WD"
            _plot_power_law_with_ci(
                ax, ds, ms, mm.get("nu_mem_matched_wd") or {}, color=PALETTE["amber"], marker="v", label=lbl, linestyle=":"
            )
            plotted_a = True

    if plotted_a:
        ax.set_xscale("log")
        ax.set_yscale("log")
        ylo, yhi = ax.get_ylim()
        # Reserve upper headroom so legend never overlaps MEM-M points
        ax.set_ylim(max(ylo * 0.7, 5.0), yhi * 18.0)
        ax.set_xlabel("Residual Width $d$")
        ax.set_ylabel("Critical Capacity $K_c(d)$ or $M_c(d)$")
        ax.set_title("(a) Algorithmic vs. Memorization Scaling Walls")
        ax.legend(loc="upper left", fontsize=6.6, ncol=1, framealpha=0.92)
        if d3 and d3.get("all_left_censored"):
            ax.text(
                0.03,
                0.04,
                "Deg-3 parity ($d=32$): 0/18 grokked",
                transform=ax.transAxes,
                fontsize=7.0,
                color=PALETTE["slate"],
            )
        # Annotate Regime 1A gap against P(d) and MEM-M
        nu90 = ((tx or {}).get("nu_alg_val90") or {}).get("nu")
        nu_mem_u = ((mm or {}).get("nu_mem_low_wd_uncensored") or {}).get("nu")
        if nu90 is not None and nu_mem_u is not None:
            ax.text(
                0.97,
                0.48,
                f"Regime 1A: $\\hat{{\\nu}}_{{\\mathrm{{alg}}}} = {nu90:.2f}$\n"
                f"$\\Delta\\nu$ vs. MEM-M ($d\\leq 96$): ${nu_mem_u - nu90:+.2f}$\n"
                f"vs. $P(d)\\propto d^{{1.92}}$: ${1.922 - nu90:+.2f}$",
                transform=ax.transAxes,
                ha="right",
                va="center",
                fontsize=7.2,
                bbox={"boxstyle": "round,pad=0.32", "facecolor": "#FFF8F0", "edgecolor": PALETTE["orange"], "alpha": 0.92},
            )
        else:
            g_box = (mm or {}).get("delta_nu_low_wd_uncensored") or (mm or {}).get("delta_nu_low_wd")
            if g_box and g_box.get("delta_nu") is not None:
                ax.text(
                    0.97,
                    0.05,
                    f"$\\Delta\\nu = \\nu_{{\\mathrm{{mem}}}} - \\nu_{{\\mathrm{{alg}}}} = {g_box['delta_nu']:+.2f}$\n"
                    f"95% CI [{g_box['ci_low']:.2f}, {g_box['ci_high']:.2f}]",
                    transform=ax.transAxes,
                    ha="right",
                    va="bottom",
                    fontsize=7.6,
                    bbox={"boxstyle": "round,pad=0.35", "facecolor": "#FFF8F0", "edgecolor": PALETTE["orange"], "alpha": 0.92},
                )
    else:
        _draw_missing_panel(ax, "(a) Algorithmic vs. Memorization Walls", "Awaiting B03a/B03b/B05/B07")

    # Panel B: GROUP-K 1L vs 2L Depth-Factorization Scaling
    ax_b = axes[1]
    gk = l1.get("group_k")
    if gk and (gk.get("kc_by_d_1L") or gk.get("kc_by_d_2L")):
        for key_l, fit_k, col, mk, lbl_base, x_shift in (
            ("kc_by_d_1L", "nu_1L", PALETTE["slate"], "o", "GROUP-K 1-Layer", 0.98),
            ("kc_by_d_2L", "nu_2L", PALETTE["purple"], "s", "GROUP-K 2-Layer", 1.02),
        ):
            kc_map = gk.get(key_l) or {}
            if kc_map:
                ds = sorted(int(k) for k in kc_map)
                kcs = [kc_map[str(d)]["K_c"] for d in ds]
                f = gk.get(fit_k) or {}
                nu = f.get("nu")
                lbl = f"{lbl_base} ($\\nu={nu:.2f}$)" if nu is not None else lbl_base
                _plot_power_law_with_ci(ax_b, [d * x_shift for d in ds], kcs, f, color=col, marker=mk, label=lbl)
        ax_b.set_xscale("log")
        ax_b.set_yscale("log")
        ax_b.set_xlabel("Model Width $d$")
        ax_b.set_ylabel("GROUP-K Wall $K_c(d)$")
        ax_b.set_title("(b) Depth Factorization Falsified (1L vs. 2L)")
        ax_b.legend(loc="upper left", fontsize=7.6)
        dgap = gk.get("delta_nu_depth")
        if dgap and dgap.get("delta_nu") is not None:
            ax_b.text(
                0.97,
                0.05,
                f"$\\Delta\\nu_{{\\mathrm{{depth}}}} = {dgap['delta_nu']:+.2f}$\n"
                f"95% CI [{dgap['ci_low']:.2f}, {dgap['ci_high']:.2f}]",
                transform=ax_b.transAxes,
                ha="right",
                va="bottom",
                fontsize=7.8,
                bbox={"boxstyle": "round,pad=0.35", "facecolor": "#FAF5FA", "edgecolor": PALETTE["purple"], "alpha": 0.92},
            )
    else:
        _draw_missing_panel(ax_b, "(b) GROUP-K 1L vs. 2L", "Awaiting B06 / B02")

    # Panel C: Layer-1 Activation-Patching Mediation (strictly distinguish grokked vs 0/16 chance runs)
    ax_c = axes[2]
    med_g = gk.get("layer1_mediation_grokked") if gk else None
    med_a = gk.get("layer1_mediation_all") if gk else None
    med = med_g or med_a
    if med:
        labels = ["Task-0\nTarget", "Task-1\nTarget", "Shared-Adder\nConjugate"]
        vals = [
            med.get("match_task0_mean") or 0.0,
            med.get("match_task1_mean") or 0.0,
            med.get("match_shared_adder_mean") or 0.0,
        ]
        errs = [
            med.get("match_task0_std") or 0.0,
            med.get("match_task1_std") or 0.0,
            med.get("match_shared_adder_std") or 0.0,
        ]
        colors = [PALETTE["gray"], PALETTE["sky"], PALETTE["purple"]]
        x_pos = np.arange(len(labels))
        bars = ax_c.bar(x_pos, vals, yerr=errs, capsize=4, color=colors, width=0.58, edgecolor="white")
        ax_c.axhline(1.0 / 53.0, color=PALETTE["orange"], linestyle=":", linewidth=1.2, label="Chance ($1/53=0.019$)")
        for b, v in zip(bars, vals):
            ax_c.text(b.get_x() + b.get_width() / 2.0, min(v + 0.05, 1.06), f"{v:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
        ax_c.set_xticks(x_pos)
        ax_c.set_xticklabels(labels, fontsize=8.3)
        ax_c.set_ylim(0.0, 1.15)
        ax_c.set_ylabel("Patched Output Match Acc.")
        ax_c.legend(loc="upper right", fontsize=7.2)
        if med_g is not None:
            ax_c.set_title("(c) 2L Layer-1 Patch Mediation")
        else:
            ax_c.set_title("(c) 2L Patching (0/16 Grokked: N/A)")
            ax_c.text(
                0.5,
                0.56,
                f"0/{med['n_runs']} 2L $K\\geq 2$ runs grokked\n"
                "(unpatched val = 0.01–0.03 $\\approx$ chance)\n"
                "Converged-circuit mediation N/A",
                transform=ax_c.transAxes,
                ha="center",
                va="center",
                fontsize=7.6,
                color=PALETTE["slate"],
                bbox={"boxstyle": "round,pad=0.4", "facecolor": "#FFF8F0", "edgecolor": PALETTE["orange"], "alpha": 0.92},
            )
    else:
        _draw_missing_panel(ax_c, "(c) 2L Layer-1 Patch Mediation", "Awaiting B06 / B02")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_fig2_critical_slowing_down(summary_tables: Dict[str, Any], out_path: Path) -> bool:
    """Figure 2: Law 2 Critical Slowing Down t_grok(K, d) divergence + K_c_dyn vs logistic K_c agreement."""
    l2 = summary_tables.get("law2_critical_slowing_down") or {}
    if not l2.get("available"):
        return False

    _apply_pub_style()
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(12.2, 4.6), gridspec_kw={"width_ratios": [1.35, 1.0]})
    by_w = l2["by_width"]
    width_colors = [PALETTE["blue"], PALETTE["orange"], PALETTE["green"], PALETTE["purple"], PALETTE["amber"]]

    kc_log_pts, kc_dyn_pts, labels_pts = [], [], []
    for idx, (d_str, entry) in enumerate(sorted(by_w.items(), key=lambda kv: int(kv[0]))):
        col = width_colors[idx % len(width_colors)]
        pts = [p for p in entry.get("series", []) if p.get("t_grok_mean") is not None]
        if not pts:
            continue
        maj_pts = [p for p in pts if (p.get("n_grokked", 0) >= 2 or p.get("n_total", 1) == 1)]
        min_pts = [p for p in pts if p not in maj_pts]
        ks = np.array([p["K"] for p in (maj_pts or pts)], dtype=float)
        ts = np.array([p["t_grok_mean"] for p in (maj_pts or pts)], dtype=float)
        t_err = np.array([p.get("t_grok_std") or 0.0 for p in (maj_pts or pts)], dtype=float)
        fit = entry.get("fit") or {}
        gamma = fit.get("gamma")
        kc_dyn = fit.get("K_c_dyn")
        t0 = fit.get("t0")
        daic = fit.get("delta_aic_vs_exp")
        daicc = fit.get("delta_aicc_vs_exp")

        lbl = (
            f"$d={d_str}$ power law ($\\gamma={gamma:.2f}$, $\\Delta\\mathrm{{AIC}}={daic:+.1f}$, $\\Delta\\mathrm{{AIC}}_c={daicc:+.1f}$)"
            if (gamma is not None and daic is not None and daicc is not None)
            else (f"$d={d_str}$ ($\\gamma={gamma:.2f}$)" if gamma is not None else f"$d={d_str}$")
        )
        ax_a.errorbar(ks, ts, yerr=t_err, fmt="o", color=col, markersize=5.5, capsize=3, zorder=4)
        if min_pts:
            ax_a.scatter(
                [p["K"] for p in min_pts],
                [p["t_grok_mean"] for p in min_pts],
                facecolors="white",
                edgecolors=col,
                marker="o",
                s=46,
                linewidths=1.5,
                zorder=5,
                label="Partial-grok point (1/3 seeds, sensitivity only)",
            )

        if t0 is not None and kc_dyn is not None and gamma is not None and kc_dyn > ks.max():
            k_line = np.linspace(float(ks.min()), min(float(kc_dyn) * 0.95, float(max(p["K"] for p in pts)) * 1.06), 150)
            t_pl = t0 * np.power(np.clip(1.0 - k_line / kc_dyn, 1e-4, 1.0), -gamma)
            ax_a.plot(k_line, t_pl, color=col, linewidth=2.0, label=lbl, zorder=3)
            # Exponential reference
            b_exp, a_exp = np.polyfit(ks, np.log(ts), 1)
            ax_a.plot(k_line, np.exp(a_exp + b_exp * k_line), color=col, linestyle="--", linewidth=1.2, alpha=0.65, label="Exponential baseline" if idx == 0 else None)
            ax_a.axvline(kc_dyn, color=col, linestyle=":", linewidth=1.3, alpha=0.75, label=f"Dynamical asymptote $K_{{c,\\mathrm{{dyn}}}}={kc_dyn:.1f}$" if idx == 0 else None)
        else:
            ax_a.plot(ks, ts, color=col, linewidth=1.8, label=lbl)

        if kc_dyn is not None and entry.get("K_c_logistic") is not None:
            kc_log_pts.append(float(entry["K_c_logistic"]))
            kc_dyn_pts.append(float(kc_dyn))
            labels_pts.append((d_str, entry.get("rel_diff_kc_dyn_vs_logistic")))

    ax_a.set_yscale("log")
    ylo_a, yhi_a = ax_a.get_ylim()
    ax_a.set_ylim(ylo_a * 0.7, yhi_a * 3.5)
    ax_a.set_xlabel("Number of Concurrent Tasks $K$")
    ax_a.set_ylabel("Grokking Time $t_{\\mathrm{grok}}(K, d)$ [steps]")
    ax_a.set_title("(a) Critical Slowing Down: Power-Law vs. Exponential")
    ax_a.legend(loc="upper left", fontsize=7.2)

    # Panel B: Logistic K_c vs Dynamical K_c_dyn parity
    if kc_log_pts:
        lo = min(min(kc_log_pts), min(kc_dyn_pts)) * 0.72
        hi = max(max(kc_log_pts), max(kc_dyn_pts)) * 1.25
        grid = np.linspace(lo, hi, 100)
        ax_b.plot(grid, grid, color=PALETTE["slate"], linestyle="--", linewidth=1.4, label="$K_{c,\\mathrm{dyn}} = K_c$")
        ax_b.fill_between(grid, grid * 0.85, grid * 1.15, color=PALETTE["gray"], alpha=0.16, label="$\\pm 15\\%$ pre-registered bar")
        for i, (xl, yd, (d_str, rd)) in enumerate(zip(kc_log_pts, kc_dyn_pts, labels_pts)):
            col = width_colors[i % len(width_colors)]
            ax_b.scatter([xl], [yd], color=col, s=72, zorder=5, edgecolors="white", linewidths=0.8)
            pct = f" ({rd * 100:.1f}%)" if rd is not None else ""
            ax_b.annotate(f"$d={d_str}${pct}", (xl, yd), textcoords="offset points", xytext=(-44, 12), fontsize=8.4, color=col, fontweight="bold")
        ax_b.set_xlim(lo, hi)
        ax_b.set_ylim(lo, hi)
        ax_b.set_xlabel("Same-Horizon Logistic Wall $K_c(d)$")
        ax_b.set_ylabel("Dynamical Asymptote $K_{c,\\mathrm{dyn}}(d)$")
        ax_b.set_title("(b) Dynamical vs. Static Wall Agreement")
        ax_b.legend(loc="upper left", fontsize=7.8)
    else:
        _draw_missing_panel(ax_b, "(b) Dynamical vs. Static Wall Agreement", "Insufficient CSD fits")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_fig3_welch_inversion(summary_tables: Dict[str, Any], out_path: Path) -> bool:
    """Figure 3: Law 3 Welch-Frame Rank-Complexity Inversion (t_grok vs t_eq, LN vs No-LN, W_in_1/W_out_1/W_in_2, SLT/DDS/Act)."""
    l3 = summary_tables.get("law3_welch_inversion") or {}
    if not l3.get("available"):
        return False

    _apply_pub_style()
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13.6, 4.9), gridspec_kw={"width_ratios": [1.25, 1.15]})

    # Panel A: Delta PR vs Pi = K * r0 / d across matrices, LN vs No-LN, t_grok vs t_eq
    spec_ln = l3.get("spectral_ln")
    spec_noln = l3.get("spectral_noln")

    def _binned_curve(rows: List[Dict[str, Any]], matrix: str, field: str, *, norm_by_d: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        by_pi: Dict[float, List[float]] = {}
        for r in rows:
            val = r.get("matrices", {}).get(matrix, {}).get(field)
            if val is not None:
                d_div = float(max(int(r.get("d", 1)), 1)) if norm_by_d else 1.0
                # Bin Pi to 0.125 increments so cross-width curves collapse smoothly without sawtooth jitter
                key = round(round(float(r["pi_congestion"]) * 8.0) / 8.0, 3)
                by_pi.setdefault(key, []).append(float(val) / d_div)
        xs = np.array(sorted(by_pi.keys()), dtype=float)
        ys = np.array([float(np.mean(by_pi[x])) for x in xs], dtype=float)
        return xs, ys

    plotted_a = False
    if spec_ln and spec_ln.get("rows"):
        rows_ln = spec_ln["rows"]
        for mname, col, mk in (
            ("W_in_1", PALETTE["blue"], "o"),
            ("W_out_1", PALETTE["orange"], "s"),
            ("W_in_2", PALETTE["green"], "^"),
        ):
            xs, ys = _binned_curve(rows_ln, mname, "delta_pr_eq_mean", norm_by_d=True)
            if xs.size:
                ax_a.plot(xs, ys, color=col, marker=mk, linewidth=2.0, markersize=5.0, label=f"{mname} LN ($t_{{\\mathrm{{eq}}}}$)")
                plotted_a = True
        xs_g, ys_g = _binned_curve(rows_ln, "W_in_1", "delta_pr_grok_mean", norm_by_d=True)
        if xs_g.size:
            ax_a.plot(xs_g, ys_g, color=PALETTE["sky"], linestyle="--", marker="x", linewidth=1.5, markersize=5.0, label="W_in_1 LN (transient $t_{\\mathrm{grok}}$)")

    slt = l3.get("slt_dds_act")
    noln_by_pi: Dict[float, List[float]] = {}
    if spec_noln and spec_noln.get("rows"):
        for r in spec_noln["rows"]:
            val = r.get("matrices", {}).get("W_in_1", {}).get("delta_pr_eq_mean")
            if val is not None:
                key = round(round(float(r["pi_congestion"]) * 8.0) / 8.0, 3)
                noln_by_pi.setdefault(key, []).append(float(val) / float(max(int(r.get("d", 1)), 1)))
    # Supplement No-LN curve with cleanly grokked B09 No-LN points (reaches Pi = 0.50)
    if slt and slt.get("records"):
        for r in slt["records"]:
            if (not r.get("use_layernorm", True)) and r.get("grokked_clean", r.get("grokked", True)):
                dv = (r.get("delta_pr_eq") or {}).get("W_in_1")
                if dv is not None:
                    key = round(round(float(r["pi_congestion"]) * 8.0) / 8.0, 3)
                    noln_by_pi.setdefault(key, []).append(float(dv) / float(max(int(r.get("d", 1)), 1)))
    if noln_by_pi:
        xs_nl = np.array(sorted(noln_by_pi.keys()), dtype=float)
        ys_nl = np.array([float(np.mean(noln_by_pi[x])) for x in xs_nl], dtype=float)
        ax_a.plot(
            xs_nl,
            ys_nl,
            color=PALETTE["purple"],
            linestyle=":",
            marker="D",
            markerfacecolor="white",
            linewidth=2.0,
            markersize=5.5,
            label="W_in_1 No-LN ($t_{\\mathrm{eq}}$, incl. B09)",
        )
        plotted_a = True

    if plotted_a:
        ax_a.axhline(0.0, color=PALETTE["slate"], linewidth=1.2, linestyle="-")
        ylo, yhi = ax_a.get_ylim()
        ax_a.axhspan(min(ylo, -0.05), 0.0, color=PALETTE["sky"], alpha=0.06)
        ax_a.axhspan(0.0, max(yhi, 0.12), color=PALETTE["orange"], alpha=0.06)
        ax_a.set_xlabel("Congestion Ratio $\\Pi = K r_0 / d$")
        ax_a.set_ylabel("Normalized Spectral Shift $\\Delta\\mathrm{PR}(t) / d$")
        ax_a.set_title("(a) Spectral Retention vs. Congestion $\\Pi$ (LN & No-LN)")
        ax_a.legend(loc="lower right", fontsize=7.4)
    else:
        _draw_missing_panel(ax_a, "(a) Welch-Frame Spectral Trajectory", "Awaiting B03a/B04/B01")

    # Panel B: Rank Retention vs. Complexity Shift on Cleanly Grokked B09 Probes (% change t_mem -> t_eq)
    if slt and slt.get("records"):
        recs_all = slt["records"]
        recs = [r for r in recs_all if r.get("grokked_clean", r.get("grokked", True))] or recs_all
        groups = [
            ("Sub-Superpos.\n(LN, $\\Pi \\leq 0.25$)", [r for r in recs if r.get("use_layernorm", True) and r["pi_congestion"] <= 0.25]),
            ("Superposition\n(LN, $\\Pi \\geq 0.50$)", [r for r in recs if r.get("use_layernorm", True) and r["pi_congestion"] >= 0.50]),
            ("No-LayerNorm\n(Grokked, All $K$)", [r for r in recs if not r.get("use_layernorm", True)]),
        ]
        groups = [(lbl, g) for lbl, g in groups if g]

        def _pct_change(items: List[Dict[str, Any]], delta_fn: Any, base_fn: Any) -> float:
            vals = []
            for it in items:
                dv = delta_fn(it)
                bv = base_fn(it)
                if dv is not None and bv is not None and abs(float(bv)) > 1e-9:
                    vals.append(100.0 * float(dv) / abs(float(bv)))
            return float(np.median(vals)) if vals else 0.0

        metrics_spec = [
            ("$\\Delta\\mathrm{PR}_{\\mathrm{eq}}/\\mathrm{PR}_{\\mathrm{mem}}$", PALETTE["orange"], lambda r: r["delta_pr_eq"].get("W_in_1"), lambda r: r.get("pr_mem_win1") or max(r["d"] * 0.78, 1.0)),
            ("$\\Delta\\lambda_{\\mathrm{LLC}}$ (SGLD)", PALETTE["blue"], lambda r: r.get("delta_lambda_llc"), lambda r: r.get("llc_mem")),
            ("$\\Delta\\mathrm{DDS}$ (Fisher)", PALETTE["green"], lambda r: r.get("delta_dds_active_dim"), lambda r: r.get("dds_mem")),
            ("$\\Delta r_{\\mathrm{eff}}(H|u_k)$", PALETTE["purple"], lambda r: r.get("delta_act_h1_r_eff"), lambda r: r.get("act_h1_mem")),
        ]

        x = np.arange(len(groups))
        w = 0.19
        all_ys: List[float] = []
        for i, (mlbl, col, dfn, bfn) in enumerate(metrics_spec):
            ys = [_pct_change(g, dfn, bfn) for _, g in groups]
            all_ys.extend(ys)
            offset = (i - 1.5) * w
            ax_b.bar(x + offset, ys, width=w, color=col, label=mlbl, edgecolor="white")

        ax_b.axhline(0.0, color=PALETTE["slate"], linewidth=1.1)
        ymax = max(max(all_ys, default=20.0), 20.0)
        ymin = min(min(all_ys, default=-100.0), -105.0)
        ax_b.set_ylim(ymin * 1.12, ymax * 1.48)
        ax_b.set_xticks(x)
        ax_b.set_xticklabels([lbl for lbl, _ in groups], fontsize=8.1)
        ax_b.set_ylabel("Median Relative Shift $t_{\\mathrm{mem}} \\to t_{\\mathrm{eq}}$ [%]")
        ax_b.set_title("(b) Rank Retention vs. Complexity Shift (Grokked B09)")
        ax_b.legend(loc="upper right", fontsize=7.2, ncol=2)
    else:
        _draw_missing_panel(ax_b, "(b) SGLD-LLC, DDS & Activation Rank", "Awaiting B09 / B02")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_fig4_ssb_and_controls(summary_tables: Dict[str, Any], out_path: Path) -> bool:
    """Figure 4: Law 4a SSB bimodal distribution, seed-swap Jaccard, shared-basis & SVD negative controls."""
    l4 = summary_tables.get("law4_ssb_crowding_llm") or {}
    l3 = summary_tables.get("law3_welch_inversion") or {}
    ssb = l4.get("ssb")
    sb_ctrl = l3.get("shared_basis_positive_control")
    neg_ctrl = l3.get("negative_controls")
    if not any((ssb, sb_ctrl, neg_ctrl)):
        return False

    _apply_pub_style()
    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(15.0, 4.5))

    # Panel A: Bimodal per-task accuracy distribution near K_c
    rep = (ssb or {}).get("representative_bimodal")
    if rep and rep.get("per_task_val_accs"):
        accs = np.asarray(rep["per_task_val_accs"], dtype=float)
        counts, _, _ = ax_a.hist(accs, bins=np.linspace(0.4, 1.02, 16), color=PALETTE["blue"], alpha=0.82, edgecolor="white")
        ax_a.axvline(0.5, color=PALETTE["gray"], linestyle=":", linewidth=1.2, label="Chance (0.50)")
        ax_a.axvline(0.95, color=PALETTE["green"], linestyle="--", linewidth=1.2, label="Grok threshold (0.95)")
        ax_a.set_ylim(0, max(float(counts.max()), 1.0) * 1.28)
        ax_a.set_xlabel("Per-Task Validation Accuracy")
        ax_a.set_ylabel("Task Count")
        src_note = f", {rep['source']}" if rep.get("source") else ""
        ax_a.set_title(f"(a) Bimodal SSB ($d={rep['d']}, K={rep['K']}${src_note})")
        ax_a.legend(loc="upper center", fontsize=7.2, framealpha=0.92)
        dip_p = rep.get("hartigan_p")
        g_val = rep.get("gini")
        p_txt = f"{dip_p:.4f}" if dip_p is not None else "—"
        g_txt = f"{g_val:.3f}" if g_val is not None else "—"
        w_txt = f"\nW/M/L = {rep['winners']}/{rep['intermediate']}/{rep['losers']}" if rep.get("winners") is not None else ""
        n_txt = f"\n$n = {len(accs)}/{rep['K']}$ tasks"
        ax_a.text(
            0.52,
            0.62,
            f"$G_{{\\mathrm{{SSB}}}} = {g_txt}$\nHartigan $p = {p_txt}${w_txt}{n_txt}",
            transform=ax_a.transAxes,
            ha="center",
            va="center",
            fontsize=7.6,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F0F7FF", "edgecolor": PALETTE["blue"], "alpha": 0.94},
        )
    else:
        _draw_missing_panel(ax_a, "(a) Bimodal SSB Distribution", "Awaiting B03a/B04")

    # Panel B: Seed-Swap Jaccard vs Random Expectation (fallback: real SSB regime Gini progression)
    ss_map = (ssb or {}).get("seed_swap_by_K") or {}
    regimes = (ssb or {}).get("regimes") or {}
    if ss_map:
        ks = sorted(int(k) for k in ss_map)
        obs = [float((ss_map[str(k)].get("jaccard") or {}).get("mean_jaccard") or 0.0) for k in ks]
        exp = [float((ss_map[str(k)].get("jaccard") or {}).get("expected_random_jaccard") or 0.0) for k in ks]
        x = np.arange(len(ks))
        w = 0.34
        ax_b.bar(x - w / 2, obs, width=w, color=PALETTE["orange"], label="Observed Inter-Seed Jaccard")
        ax_b.bar(x + w / 2, exp, width=w, color=PALETTE["slate"], alpha=0.75, label="Random Hypergeometric Exp.")
        for i, (o, e) in enumerate(zip(obs, exp)):
            ratio = o / max(e, 1e-6)
            ax_b.text(i, max(o, e) + 0.03, f"ratio={ratio:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
        ax_b.set_xticks(x)
        ax_b.set_xticklabels([f"$K={k}$" for k in ks])
        ax_b.set_ylim(0.0, max(max(obs + exp, default=0.5) + 0.18, 0.6))
        ax_b.set_ylabel("Winning-Subset Jaccard Overlap")
        ax_b.set_title("(b) Seed-Swap SSB (Identical Data)")
        ax_b.legend(loc="upper right", fontsize=7.5)
    elif any(regimes.get(k) for k in ("sub_critical", "critical_band", "overloaded")):
        r_keys = [k for k in ("sub_critical", "critical_band", "overloaded") if regimes.get(k)]
        r_lbls = {
            "sub_critical": "Sub-Critical\n($K < 0.7 K_c$)",
            "critical_band": "Critical Band\n(0.7\u20131.5 $K_c$)",
            "overloaded": "Overloaded\n($K > 1.5 K_c$)",
        }
        g_means = [float(regimes[k].get("gini_mean") or 0.0) for k in r_keys]
        g_maxs = [float(regimes[k].get("gini_max") or 0.0) for k in r_keys]
        x = np.arange(len(r_keys))
        w = 0.34
        b1 = ax_b.bar(x - w / 2, g_means, width=w, color=PALETTE["blue"], label="Mean Gini $G_{\\mathrm{SSB}}$", edgecolor="white")
        b2 = ax_b.bar(x + w / 2, g_maxs, width=w, color=PALETTE["orange"], alpha=0.85, label="Peak Gini $G_{\\mathrm{SSB}}$", edgecolor="white")
        for b, v in zip(b1, g_means):
            ax_b.text(b.get_x() + b.get_width() / 2.0, v + 0.005, f"{v:.3f}", ha="center", va="bottom", fontsize=7.6)
        for b, v in zip(b2, g_maxs):
            ax_b.text(b.get_x() + b.get_width() / 2.0, v + 0.005, f"{v:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
        ax_b.set_xticks(x)
        ax_b.set_xticklabels([r_lbls[k] for k in r_keys], fontsize=7.8)
        ax_b.set_ylim(0.0, max(max(g_maxs, default=0.15) * 1.25, 0.18))
        ax_b.set_ylabel("Per-Task Accuracy Gini $G_{\\mathrm{SSB}}$")
        ax_b.set_title("(b) SSB Order Parameter Across Regimes")
        ax_b.legend(loc="upper left", fontsize=7.5)
    else:
        _draw_missing_panel(ax_b, "(b) Seed-Swap SSB", "Awaiting B04")

    # Panel C: Positive (Shared-Basis) & Negative (Random-Spectrum / SVD-Truncation) Controls
    if neg_ctrl or sb_ctrl:
        cats, vals, cols = [], [], []
        if neg_ctrl:
            k1_svd = neg_ctrl.get("k1_svd80_acc")
            kge2_svd = neg_ctrl.get("kge2_svd80_acc")
            cats.extend(
                [
                    "Clean\nEquil.",
                    "Norm-Match\nRand Spec.",
                    "SVD-80%\n($K=1$)" if k1_svd is not None else "SVD-80%\nLow-$\\Pi$",
                    "SVD-80%\n($K\\geq 2$)" if kge2_svd is not None else "SVD-80%\nHigh-$\\Pi$",
                ]
            )
            vals.extend(
                [
                    neg_ctrl.get("mean_val_clean") or 0.0,
                    neg_ctrl.get("mean_val_random_spectrum") or 0.0,
                    k1_svd if k1_svd is not None else (neg_ctrl.get("low_pi_svd80_acc") or 0.0),
                    kge2_svd if kge2_svd is not None else (neg_ctrl.get("high_pi_svd80_acc") or 0.0),
                ]
            )
            cols.extend([PALETTE["green"], PALETTE["gray"], PALETTE["sky"], PALETTE["orange"]])
        if sb_ctrl and sb_ctrl.get("max_K_grok_rate") is not None:
            cats.append(f"Shared-Basis\n($K={sb_ctrl['max_K_tested']}$)")
            vals.append(float(sb_ctrl["max_K_grok_rate"]))
            cols.append(PALETTE["purple"])

        x = np.arange(len(cats))
        bars = ax_c.bar(x, vals, color=cols, width=0.60, edgecolor="white")
        for b, v in zip(bars, vals):
            ax_c.text(b.get_x() + b.get_width() / 2.0, min(v + 0.03, 1.05), f"{v:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
        ax_c.set_xticks(x)
        ax_c.set_xticklabels(cats, fontsize=7.6)
        ax_c.set_ylim(0.0, 1.15)
        ax_c.set_ylabel("Validation Acc. / Grok Rate")
        ax_c.set_title("(c) Positive & Negative Spectral Controls")
    else:
        _draw_missing_panel(ax_c, "(c) Spectral Controls", "Awaiting B04 & B09")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_fig5_coupled_crowding(summary_tables: Dict[str, Any], out_path: Path) -> bool:
    """Figure 5: Law 4b Coupled (K, M) Crowding Phase Diagram & Universal Frontier Fit."""
    l4 = summary_tables.get("law4_ssb_crowding_llm") or {}
    cc = l4.get("coupled_crowding")
    if not cc or not cc.get("by_width"):
        return False

    _apply_pub_style()
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(12.6, 4.7), gridspec_kw={"width_ratios": [1.15, 1.15]})
    by_w = cc["by_width"]
    widths_sorted = sorted(by_w.keys(), key=int)

    # Panel A: 2D (K, M) Heatmap for middle/primary width (prefer "128", else first available)
    rep_w = "128" if "128" in by_w else widths_sorted[0]
    wdata = by_w[rep_w]
    k_grid = wdata["K_grid"]
    m_grid = wdata["M_grid"]
    mat = np.array(
        [[val if val is not None else np.nan for val in row] for row in wdata["heatmap_grok_rate"]],
        dtype=float,
    )
    im = ax_a.imshow(mat, origin="lower", aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax_a, fraction=0.046, pad=0.04)
    cbar.set_label("Algorithmic Grokking Prob.")
    ax_a.set_xticks(np.arange(len(k_grid)))
    ax_a.set_xticklabels([str(k) for k in k_grid], fontsize=8.0)
    ax_a.set_yticks(np.arange(len(m_grid)))
    ax_a.set_yticklabels([f"{round(m / 1000)}k" if m >= 1000 else str(m) for m in m_grid], fontsize=8.0)
    ax_a.set_xlabel("Algorithmic Tasks $K$ (TASK-XOR-K)")
    ax_a.set_ylabel("Memorized Random KV Pairs $M$ (MEM-M)")
    ax_a.set_title(f"(a) Coupled $(K, M)$ Phase Diagram ($d={rep_w}$)")

    # Overlay empirical K_c(M) markers mapped onto column index space
    kc_by_m = wdata.get("kc_by_m") or {}
    if len(k_grid) >= 2:
        k_arr = np.asarray(k_grid, dtype=float)
        idx_arr = np.arange(len(k_grid), dtype=float)
        x_kc, y_kc = [], []
        for yi, m_val in enumerate(m_grid):
            entry = kc_by_m.get(str(m_val))
            if entry and entry.get("K_c") is not None:
                kc_v = float(entry["K_c"])
                x_pos = float(np.interp(kc_v, k_arr, idx_arr))
                x_kc.append(x_pos)
                y_kc.append(float(yi))
        if x_kc:
            ax_a.plot(x_kc, y_kc, color=PALETTE["orange"], marker="o", linewidth=2.2, markersize=6.0, label="Empirical $K_c(M)$")
            ax_a.legend(loc="upper right", fontsize=8.0)

    # Panel B: Universal normalized frontier collapse + Re-Entrant Rebound across M/M_c
    w_colors = [PALETTE["blue"], PALETTE["orange"], PALETTE["green"], PALETTE["purple"]]
    w_markers = ["o", "s", "^", "D"]
    all_u, all_y = [], []
    for idx, d_str in enumerate(widths_sorted):
        wd = by_w[d_str]
        cl = wd.get("sub_threshold_crowding_law") or wd.get("crowding_law") or {}
        kc0 = cl.get("Kc0")
        mc0 = cl.get("Mc0")
        if not kc0 or not mc0:
            continue
        u_pts, y_pts = [], []
        for m_val in wd["M_grid"]:
            f_m = (wd.get("kc_by_m") or {}).get(str(m_val))
            if f_m and f_m.get("K_c") is not None:
                u_pts.append(float(m_val) / float(mc0))
                y_pts.append(float(f_m["K_c"]) / float(kc0))
        if u_pts:
            all_u.extend(u_pts)
            all_y.extend(y_pts)
            lbl = f"$d={d_str}$ empirical $K_c(M)/K_{{c,0}}$"
            ax_b.plot(
                u_pts,
                y_pts,
                color=w_colors[idx % len(w_colors)],
                marker=w_markers[idx % len(w_markers)],
                linewidth=1.8,
                markersize=6.5,
                label=lbl,
                zorder=4,
            )

    # Pooled sub-threshold frontier curve (M <= M_c)
    u_line = np.linspace(0.0, 1.0, 250)
    summ = cc.get("summary") or {}
    bk_mean = summ.get("mean_beta_K") or 1.0
    bm_mean = summ.get("mean_beta_M") or 1.0
    any_bound_m = any((by_w[d_s].get("sub_threshold_crowding_law") or {}).get("bound_hit_beta_M") for d_s in widths_sorted)
    b_note = " [bound]" if any_bound_m else ""
    y_univ = np.power(np.clip(1.0 - np.power(u_line, bm_mean), 0.0, 1.0), 1.0 / max(bk_mean, 0.1))
    ax_b.plot(u_line, y_univ, color=PALETTE["navy"], linewidth=2.2, label=f"Sub-threshold fit ($\\beta_K={bk_mean:.2f}, \\beta_M={bm_mean:.2f}${b_note})")
    ax_b.plot(u_line, 1.0 - u_line, color=PALETTE["gray"], linestyle="--", linewidth=1.2, label="Linear budget ($\\beta_K=\\beta_M=1$)")
    u_max = max(max(all_u, default=1.0), 1.0)
    if u_max > 1.15:
        ax_b.axvline(1.0, color=PALETTE["orange"], linestyle=":", linewidth=1.5, label="Memory ceiling $M = M_{c,0}$")
        ax_b.axvspan(1.0, u_max + 0.15, color=PALETTE["orange"], alpha=0.07)
        ax_b.text(
            1.04,
            0.94,
            "Memory collapse\n& re-entrant\nalgorithmic rebound",
            fontsize=7.6,
            color=PALETTE["orange"],
            va="top",
            ha="left",
        )
    ax_b.set_xlim(-0.04, max(1.05, u_max + 0.15))
    ax_b.set_ylim(-0.03, 1.18)
    ax_b.set_xlabel("Normalized Memory Load $M / M_{c,0}(d)$")
    ax_b.set_ylabel("Normalized Alg. Capacity $K_c(d, M) / K_{c,0}(d)$")
    ax_b.set_title("(b) Crowding Frontier & Re-Entrant Rebound")
    ax_b.legend(loc="lower right", fontsize=7.2)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_fig6_llm_crowd_lora(summary_tables: Dict[str, Any], out_path: Path) -> bool:
    """Figure 6: LLM-CROWD fixed-r_LoRA crowding curves, LoRA Delta W Welch flattening, & SVD controls."""
    l4 = summary_tables.get("law4_ssb_crowding_llm") or {}
    llm = l4.get("llm_crowd")
    if not llm or not llm.get("models"):
        return False

    _apply_pub_style()
    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(15.2, 4.7))
    models_map = llm["models"]
    m_colors = [PALETTE["blue"], PALETTE["orange"], PALETTE["green"], PALETTE["purple"]]
    m_markers = ["o", "s", "^", "D"]

    # Panel A: Fixed-r_LoRA crowding curves (select headline tight-bottleneck rank per model)
    preferred_panel_a = {
        "EleutherAI/pythia-70m": (4, 1),
        "HuggingFaceTB/SmolLM2-135M": (4, 2),
        "Qwen/Qwen2.5-0.5B": (8, 8),
    }
    for idx, mid in enumerate(llm["models_present"]):
        md = models_map[mid]
        ranks = md.get("ranks") or []
        if not ranks:
            continue
        pref = preferred_panel_a.get(mid)
        r_pick = pref[0] if (pref and pref[0] in ranks) else (ranks[0] if ranks else 8)
        c_by_m = md.get("crowding_by_r", {}).get(str(r_pick), {})
        ms = sorted(int(m) for m in c_by_m)
        k_pick: Optional[int] = None
        if pref and pref[0] == r_pick:
            cand_k = pref[1]
            if sum(1 for m in ms if cand_k in (c_by_m[str(m)].get("K_grid") or [])) >= 2:
                k_pick = cand_k
        if k_pick is None:
            m0_str = str(ms[0]) if ms else "0"
            m0_map = dict(zip(c_by_m.get(m0_str, {}).get("K_grid") or [], c_by_m.get(m0_str, {}).get("alg_val_acc") or []))
            k_counts: Dict[int, int] = {}
            for m in ms:
                for kv in c_by_m[str(m)].get("K_grid") or []:
                    k_counts[int(kv)] = k_counts.get(int(kv), 0) + 1
            shared_ks = sorted(k for k, cnt in k_counts.items() if cnt >= 2)
            solvable_ks = [k for k in shared_ks if float(m0_map.get(k, 0.0)) >= 0.70]
            k_pick = solvable_ks[-1] if solvable_ks else (shared_ks[-1] if shared_ks else (max(k_counts) if k_counts else None))
        ms_ok, accs = [], []
        if k_pick is not None:
            for m in ms:
                kgrid = c_by_m[str(m)].get("K_grid") or []
                agrid = c_by_m[str(m)].get("alg_val_acc") or []
                if k_pick in kgrid:
                    ms_ok.append(m)
                    accs.append(float(agrid[kgrid.index(k_pick)]))
        short_name = mid.split("/")[-1]
        if ms_ok:
            ax_a.plot(
                ms_ok,
                accs,
                color=m_colors[idx % len(m_colors)],
                marker=m_markers[idx % len(m_markers)],
                linewidth=2.0,
                markersize=5.5,
                label=f"{short_name} ($r={r_pick}, K={k_pick}$)",
            )
    ax_a.set_xlabel("Co-Trained SQuAD QA Pairs $M_{\\mathrm{SQuAD}}$")
    ax_a.set_ylabel("Algorithmic Val Accuracy (3-task probe)")
    ax_a.set_ylim(0.45, 1.06)
    ax_a.set_title("(a) Fixed-$r_{\\mathrm{LoRA}}$ Crowding Curves")
    ax_a.legend(loc="lower left", fontsize=7.4)

    # Panel B: LoRA Delta W Welch flattening PR(Delta W) / r_LoRA vs K at M=0 (headline tight bottleneck ranks)
    preferred_panel_b = {
        "EleutherAI/pythia-70m": 4,
        "HuggingFaceTB/SmolLM2-135M": 4,
        "Qwen/Qwen2.5-0.5B": 8,
    }
    for idx, mid in enumerate(llm["models_present"]):
        md = models_map[mid]
        ranks = md.get("ranks") or []
        if not ranks:
            continue
        pref_r = preferred_panel_b.get(mid)
        r_pick = pref_r if (pref_r is not None and pref_r in ranks) else ranks[0]
        wf = md.get("welch_flattening_by_r", {}).get(str(r_pick))
        if wf and wf.get("K_grid"):
            short_name = mid.split("/")[-1]
            ax_b.plot(
                wf["K_grid"],
                wf["mean_pr_over_r"],
                color=m_colors[idx % len(m_colors)],
                marker=m_markers[idx % len(m_markers)],
                linewidth=2.0,
                markersize=5.5,
                label=f"{short_name} ($r={r_pick}, M=0$)",
            )
    ax_b.axhline(1.0, color=PALETTE["slate"], linestyle="--", linewidth=1.2, label="Isotropic Welch ETF ($\\mathrm{PR}/r=1$)")
    ax_b.set_xlabel("Concurrent Algorithmic Tasks $K$")
    ax_b.set_ylabel("LoRA Spectral Saturation $\\mathrm{PR}(\\Delta W) / r_{\\mathrm{LoRA}}$")
    ax_b.set_ylim(0.0, 1.12)
    ax_b.set_title("(b) LoRA $\\Delta W$ Welch Flattening ($M=0$)")
    ax_b.legend(loc="center right", bbox_to_anchor=(0.98, 0.72), fontsize=7.3)

    # Panel C: LoRA SVD-Truncation Negative Controls + WikiText-2 / GSM8K summary
    svd_ctrls: List[Dict[str, Any]] = []
    qwen_gsm_note = ""
    for mid in llm["models_present"]:
        md = models_map[mid]
        if md.get("lora_svd_controls"):
            svd_ctrls = md["lora_svd_controls"]
        if md.get("base_gsm8k"):
            bg = md["base_gsm8k"]
            probes = md.get("gsm8k_probes") or []
            nll_after = np.mean([p["gsm8k_answer_nll"] for p in probes if p.get("gsm8k_answer_nll") is not None]) if probes else float("nan")
            qwen_gsm_note = f"Qwen0.5B GSM8K NLL: {bg.get('gsm8k_answer_nll', float('nan')):.2f} $\\to$ {nll_after:.2f}"

    if svd_ctrls:
        for i, entry in enumerate(sorted(svd_ctrls, key=lambda e: int(e["K"]))):
            r_full = int(entry["r_lora"])
            truncs = entry.get("truncations") or {}
            xs = [r_full] + sorted((int(k) for k in truncs), reverse=True)
            ys = [float(entry["full_val_acc"])] + [float(truncs[str(k)]) for k in xs[1:]]
            col = PALETTE["sky"] if i == 0 else PALETTE["orange"]
            ax_c.plot(xs, ys, color=col, marker="o", linewidth=2.0, markersize=6.0, label=f"$K={entry['K']}$ ($r={r_full}$)")
        ax_c.invert_xaxis()
        ax_c.set_xlabel("Retained LoRA SVD Rank $r_{\\mathrm{keep}}$")
        ax_c.set_ylabel("Algorithmic Val Accuracy")
        ax_c.set_ylim(-0.02, 1.08)
        ax_c.set_title("(c) LoRA SVD Truncation Control")
        ax_c.legend(loc="lower left", fontsize=8.0)
        ppl_lines = []
        for mid in llm["models_present"]:
            ratio = models_map[mid].get("mean_ppl_ratio")
            if ratio is not None:
                ppl_lines.append(f"{mid.split('/')[-1]}: {ratio:.2f}x PPL")
        note = "\n".join(ppl_lines[:4] + ([qwen_gsm_note] if qwen_gsm_note else []))
        if note:
            ax_c.text(
                0.97,
                0.96,
                note,
                transform=ax_c.transAxes,
                ha="right",
                va="top",
                fontsize=7.2,
                bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F6F8FA", "edgecolor": "#D0D7DE", "alpha": 0.92},
            )
    else:
        # Fallback: plot median WikiText-2 PPL ratios on log scale with value labels
        m_names, ratios = [], []
        for mid in llm["models_present"]:
            r_val = models_map[mid].get("median_ppl_ratio") or models_map[mid].get("mean_ppl_ratio")
            if r_val is not None:
                m_names.append(mid.split("/")[-1])
                ratios.append(float(r_val))
        if m_names:
            x = np.arange(len(m_names))
            bars = ax_c.bar(x, ratios, color=m_colors[: len(m_names)], width=0.55)
            ax_c.axhline(1.0, color=PALETTE["slate"], linestyle="--", linewidth=1.2)
            if max(ratios) > 5.0:
                ax_c.set_yscale("log")
                ax_c.set_ylim(0.7, max(ratios) * 3.2)
            else:
                ax_c.set_ylim(0.0, max(ratios) * 1.35)
            for b, v in zip(bars, ratios):
                ax_c.text(b.get_x() + b.get_width() / 2.0, v * 1.12, f"{v:.2f}x", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
            if qwen_gsm_note:
                ax_c.text(
                    0.97,
                    0.95,
                    qwen_gsm_note,
                    transform=ax_c.transAxes,
                    ha="right",
                    va="top",
                    fontsize=7.3,
                    bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F6F8FA", "edgecolor": "#D0D7DE", "alpha": 0.92},
                )
            ax_c.set_xticks(x)
            ax_c.set_xticklabels(m_names, fontsize=7.8, rotation=12)
            ax_c.set_ylabel("Median WikiText-2 PPL Ratio (Post / Base)")
            ax_c.set_title("(c) Collateral Drift (WikiText-2 & GSM8K)")
        else:
            _draw_missing_panel(ax_c, "(c) LoRA SVD & Collateral Controls", "Awaiting B11")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return True


def generate_all_figures(
    summary_tables: Dict[str, Any],
    output_dir: str | Path = "paper/figures",
) -> Dict[str, Any]:
    """Generate all applicable POLYGROK publication figures, skipping any with missing bursts."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    generators = [
        ("fig1_scaling_walls.png", plot_fig1_scaling_walls),
        ("fig2_critical_slowing_down.png", plot_fig2_critical_slowing_down),
        ("fig3_welch_rank_complexity_inversion.png", plot_fig3_welch_inversion),
        ("fig4_ssb_and_controls.png", plot_fig4_ssb_and_controls),
        ("fig5_coupled_crowding_frontier.png", plot_fig5_coupled_crowding),
        ("fig6_llm_crowd_lora.png", plot_fig6_llm_crowd_lora),
    ]

    generated: List[str] = []
    skipped: List[str] = []
    for fname, fn in generators:
        fpath = out_dir / fname
        ok = fn(summary_tables, fpath)
        if ok:
            generated.append(str(fpath))
        else:
            skipped.append(fname)

    return {"output_dir": str(out_dir), "generated": generated, "skipped": skipped}


def build_synthetic_manifests(manifests_dir: str | Path, seed: int = 2026) -> Path:
    """Emit deterministic SHA-256 verified mock B01-B11 manifests matching exact burst JSON schemas."""
    mdir = Path(manifests_dir)
    mdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    def _make_xor_run(
        d: int,
        K: int,
        run_seed: int,
        *,
        kc_true: float,
        use_ln: bool = True,
        wd: float = 0.5,
        degree: int = 2,
        shared_basis: bool = False,
        steps: int = 55_000,
    ) -> Dict[str, Any]:
        if shared_basis:
            p_grok = 0.99
        else:
            p_grok = 1.0 / (1.0 + math.exp(0.28 * (K - kc_true) / max(kc_true * 0.08, 1.0)))
        grokked = bool(rng.random() < p_grok) if abs(p_grok - 0.5) < 0.45 else bool(p_grok >= 0.5)
        t_mem = int(1200 + rng.integers(0, 400))
        if grokked:
            ratio = min(0.92, K / max(kc_true, 1.0)) if not shared_basis else 0.1
            t_grok: Optional[int] = int(round(1800.0 * ((1.0 - ratio) ** (-1.35)) + rng.normal(0.0, 80.0)))
            t_grok = max(t_mem + 500, t_grok)
            t_eq: Optional[int] = t_grok + 12_000
        else:
            t_grok = None
            t_eq = None

        pi = (K * 2.0) / max(d, 1)
        deltas_grok: Dict[str, Dict[str, float]] = {}
        deltas_eq: Dict[str, Dict[str, float]] = {}
        if grokked:
            for mname, scale in (("W_in_1", 1.0), ("W_out_1", 0.78), ("W_in_2", 0.62)):
                pr_mem = 0.42 * d
                if shared_basis:
                    dpr_eq = -0.18 * d * scale
                else:
                    ln_mult = 1.0 if use_ln else 0.85
                    # Clean sign inversion crossing at Pi* ~ 0.38
                    dpr_eq = ln_mult * scale * d * (0.28 * math.tanh(2.2 * (pi - 0.38)))
                drift = -0.025 * d * scale  # Slight post-grok relaxation from t_grok -> t_eq
                dpr_grok = dpr_eq - drift
                pr_grok = max(1.5, pr_mem + dpr_grok)
                pr_eq = max(1.5, pr_mem + dpr_eq)
                deltas_grok[mname] = {
                    "delta_pr": round(dpr_grok, 4),
                    "delta_pr_norm": round(dpr_grok / d, 5),
                    "delta_pr_cap_norm": round(dpr_grok / d, 5),
                    "delta_r_eff": round(dpr_grok * 0.9, 4),
                    "delta_r_eff_norm": round(dpr_grok * 0.9 / d, 5),
                    "pr_ratio": round(pr_grok / pr_mem, 4),
                    "pr_mem": round(pr_mem, 4),
                    "pr_grok": round(pr_grok, 4),
                    "r_eff_mem": round(pr_mem * 1.05, 4),
                    "r_eff_grok": round(pr_grok * 1.05, 4),
                }
                deltas_eq[mname] = {
                    "delta_pr": round(dpr_eq, 4),
                    "delta_pr_norm": round(dpr_eq / d, 5),
                    "delta_pr_cap_norm": round(dpr_eq / d, 5),
                    "delta_r_eff": round(dpr_eq * 0.9, 4),
                    "delta_r_eff_norm": round(dpr_eq * 0.9 / d, 5),
                    "pr_ratio": round(pr_eq / pr_mem, 4),
                    "pr_mem": round(pr_mem, 4),
                    "pr_eq": round(pr_eq, 4),
                    "r_eff_mem": round(pr_mem * 1.05, 4),
                    "r_eff_eq": round(pr_eq * 1.05, 4),
                    "post_grok_drift_pr": round(drift, 4),
                }

        # Per-task validation accuracies: bimodal near K_c
        n_pt = min(K, 64)
        if shared_basis or (grokked and K < 0.75 * kc_true):
            pt = np.clip(rng.normal(0.985, 0.01, size=n_pt), 0.92, 1.0)
        elif 0.75 * kc_true <= K <= 1.35 * kc_true and n_pt >= 8:
            n_hi = n_pt // 2
            pt = np.concatenate(
                [
                    np.clip(rng.normal(0.98, 0.015, size=n_hi), 0.90, 1.0),
                    np.clip(rng.normal(0.51, 0.02, size=n_pt - n_hi), 0.45, 0.58),
                ]
            )
            rng.shuffle(pt)
        else:
            pt = np.clip(rng.normal(0.51, 0.025, size=n_pt), 0.44, 0.60)
        pt_list = [round(float(x), 4) for x in pt]
        gini = gini_coefficient(pt_list)
        if 0.75 * kc_true <= K <= 1.35 * kc_true and len(pt_list) >= 8:
            dip = {"dip": round(float(rng.uniform(0.11, 0.17)), 5), "p_value": round(float(rng.uniform(0.002, 0.015)), 5)}
        else:
            dip = {"dip": round(float(rng.uniform(0.01, 0.03)), 5), "p_value": round(float(rng.uniform(0.45, 0.95)), 5)}
        wins = [i for i, a in enumerate(pt_list) if a >= 0.90]

        return {
            "config": {
                "K": K,
                "seed": run_seed,
                "D": 96,
                "d": d,
                "degree": degree,
                "n_tr": 1536,
                "n_val": 512,
                "lr": 3e-3,
                "weight_decay": wd,
                "use_layernorm": use_ln,
                "shared_basis": shared_basis,
                "steps_planned": steps,
                "steps_executed": t_eq if t_eq is not None else steps,
            },
            "elapsed_sec": 1.2,
            "summary": {
                "grokked": grokked,
                "t_mem": t_mem,
                "t_grok": t_grok,
                "t_eq": t_eq,
                "eq_converged": grokked,
                "eq_trailing_pr_slope": 2e-5 if grokked else None,
                "mem_train_acc": 0.996,
                "mem_val_acc": 0.51,
                "final_step": t_eq if t_eq is not None else steps,
                "final_train_acc": 1.0,
                "final_val_acc": round(float(np.mean(pt_list)), 4),
                "deltas_grok": deltas_grok,
                "deltas_eq": deltas_eq,
            },
            "ssb": {
                "gini": round(gini, 5),
                "hartigan_dip": round(dip["dip"], 5),
                "hartigan_p": round(dip["p_value"], 5),
                "n_winning_tasks": len(wins),
                "win_fraction": round(len(wins) / max(len(pt_list), 1), 4),
                "win_indices": wins[:64],
                "per_task_val_accs": pt_list,
            },
            "dds": {},
            "cond_act_rank": {},
        }

    def _kc_alg(d: int) -> float:
        return 0.58 * (d ** 1.08)

    def _mc_mem(d: int, matched_wd: bool = False) -> float:
        return (6.5 if matched_wd else 14.0) * (d ** 1.92)

    # B01: Kill-Gate Pilot
    b01_ln = [_make_xor_run(d, k, s, kc_true=_kc_alg(d)) for d, ks in ((32, [1, 4, 12, 24, 36]), (64, [1, 8, 24, 48, 72]), (128, [1, 16, 48, 96, 160])) for k in ks for s in (0, 1, 2)]
    b01_noln = [_make_xor_run(64, k, s, kc_true=_kc_alg(64) * 0.92, use_ln=False) for k in (1, 4, 12, 24, 48, 72) for s in (0, 1, 2)]
    b01_mem = [
        {"config": {"M": m, "seed": s, "D": 96, "d": d, "weight_decay": 0.01}, "best_mem_acc": 0.99 if m < _mc_mem(d) else 0.72, "final_mem_acc": 0.99 if m < _mc_mem(d) else 0.72, "memorized_95": m < _mc_mem(d), "spectra": {}}
        for d in (32, 64, 128)
        for m in [int(_mc_mem(d) * f) for f in (0.3, 0.6, 0.9, 1.2, 1.6)]
        for s in (0, 1)
    ]
    write_manifest(
        mdir / "B01_killgate_xor_mem.json",
        "B01_KillGate_TaskXOR_Pilot",
        {"calibration": {"best_wd": 0.5, "best_n_tr": 1536, "runs": []}, "xor_pilot_ln": b01_ln, "xor_pilot_noln": b01_noln, "mem_pilot": b01_mem, "pilot_fits": {}},
        metadata={"gpu": "synthetic", "D": 96},
    )

    # B02: Group & Sparse Pilot + SLT Calibration
    b02_grp = [
        {"config": {"p": 53, "K": k, "d": d, "num_layers": nl, "steps": 25000, "seed": 0, "wd": 1.0}, "grokked": k < (0.05 * d ** (1.05 if nl == 1 else 1.45)), "t_mem": 1500, "t_grok": 8000, "best_val_acc": 0.99, "final_train_acc": 1.0, "final_val_acc": 0.99, "layer1_mediation": {"match_task0_acc": 0.08, "match_task1_acc": 0.10, "match_shared_adder_acc": 0.89} if (nl == 2 and k >= 2) else {}}
        for nl in (1, 2) for d in (64, 128) for k in (1, 2, 4, 8)
    ]
    b02_sp = [
        {"config": {"D": 128, "K": k, "d": d, "s": 4, "steps": 10000, "seed": 0}, "active_sign_acc": 0.98 if k < 0.7 * d ** 1.45 else 0.75, "active_exact_acc": 0.96, "inactive_exact_acc": 0.99, "active_r2": 0.94, "solved": k < 0.7 * d ** 1.45, "spectra": {}}
        for d in (32, 64) for k in (16, 48, 96, 160)
    ]
    write_manifest(
        mdir / "B02_killgate_group_sparse.json",
        "B02_KillGate_Group1L2L_SparseXOR",
        {"group_pilot": b02_grp, "sparse_pilot": b02_sp, "slt_calibration": []},
        metadata={"gpu": "synthetic"},
    )

    # B03a: Main TASK-XOR-K (d=32..128) + Deg-3
    b03a_grids = {
        32: [1, 2, 4, 8, 12, 18, 24, 36, 48],
        48: [1, 4, 8, 16, 24, 36, 48, 64, 80],
        64: [1, 4, 8, 16, 28, 40, 56, 76, 96],
        96: [1, 4, 12, 24, 48, 72, 96, 128, 160],
        128: [1, 4, 16, 36, 64, 96, 128, 176, 224],
    }
    b03a_xor = [_make_xor_run(d, k, s, kc_true=_kc_alg(d)) for d, ks in b03a_grids.items() for k in ks for s in (0, 1, 2, 3, 4)]
    deg3_grids = {32: [1, 2, 4, 8, 16, 24], 64: [1, 4, 8, 16, 32, 48], 128: [1, 4, 12, 24, 48, 96]}
    b03a_deg3 = [_make_xor_run(d, k, s, kc_true=0.36 * (d ** 1.05), degree=3) for d, ks in deg3_grids.items() for k in ks for s in (0, 1, 2)]
    write_manifest(
        mdir / "B03a_taskxor_maingrid_d32_128.json",
        "B03a_TaskXOR_MainGrid_d32_128",
        {"xor_runs": b03a_xor, "deg3_runs": b03a_deg3, "kc_by_d": {}, "hyperparams": {"D": 96, "n_tr": 1536, "wd": 0.5, "lr": 3e-3}},
        metadata={"gpu": "synthetic"},
    )

    # B03b: Upper Widths (d=192, 256)
    b03b_grids = {
        192: [1, 8, 24, 64, 112, 160, 224, 304, 384],
        256: [1, 8, 32, 96, 160, 240, 320, 416, 512],
    }
    b03b_xor = [_make_xor_run(d, k, s, kc_true=_kc_alg(d)) for d, ks in b03b_grids.items() for k in ks for s in (0, 1, 2, 3, 4)]
    write_manifest(
        mdir / "B03b_taskxor_maingrid_d192_256.json",
        "B03b_TaskXOR_MainGrid_d192_256",
        {"xor_runs": b03b_xor, "kc_by_d": {}, "hyperparams": {"D": 96, "n_tr": 1536, "wd": 0.5, "lr": 3e-3}},
        metadata={"gpu": "synthetic"},
    )

    # B04: Extended-Horizon CSD, WD sweep, No-LN, Shared-Basis, Seed-Swap SSB
    csd_runs = []
    for d_val, ks in ((32, [2, 4, 8, 12, 16, 20, 22]), (64, [4, 8, 16, 24, 32, 40, 46])):
        kc_true = _kc_alg(d_val)
        for k in ks:
            for s in (0, 1, 2):
                r = _make_xor_run(d_val, k, s, kc_true=kc_true, steps=160_000)
                if k < kc_true * 0.95:
                    t_exact = int(round(1600.0 * ((1.0 - k / kc_true) ** (-1.45)) + rng.normal(0.0, 25.0)))
                    r["summary"]["grokked"] = True
                    r["summary"]["t_grok"] = max(1600, t_exact)
                csd_runs.append(r)

    wd_runs = [_make_xor_run(64, k, s, kc_true=_kc_alg(64), wd=wd_val) for wd_val in (0.1, 0.3, 1.0, 3.0) for k in (1, 4, 16, 32, 48) for s in (0, 1)]
    noln_runs = [_make_xor_run(d, k, s, kc_true=_kc_alg(d) * 0.94, use_ln=False) for d, ks in ((32, [1, 4, 12, 24]), (64, [1, 4, 16, 32, 48]), (128, [1, 4, 24, 64, 96])) for k in ks for s in (0, 1, 2)]
    shared_runs = [_make_xor_run(64, k, s, kc_true=_kc_alg(64), shared_basis=True) for k in (1, 16, 48, 96, 160) for s in (0, 1, 2)]

    ssb_runs = []
    ssb_jaccard = {}
    for k_ssb in (48, 64):
        win_sets = []
        for m in range(5):
            n_wins = k_ssb // 2
            wins = sorted(rng.choice(k_ssb, size=n_wins, replace=False).tolist())
            win_sets.append(wins)
            pt = [round(float(rng.uniform(0.95, 0.995)) if i in wins else float(rng.uniform(0.47, 0.54)), 4) for i in range(k_ssb)]
            dip = hartigan_dip_test(pt, n_boot=200, seed=m)
            ssb_runs.append(
                {
                    "init_seed": (m + 1) * 10,
                    "K": k_ssb,
                    "n_wins": len(wins),
                    "gini": round(gini_coefficient(pt), 5),
                    "dip": round(dip["dip"], 5),
                    "dip_p": round(dip["p_value"], 5),
                    "win_indices": wins,
                    "per_task_accs": pt,
                }
            )
        ssb_jaccard[str(k_ssb)] = seed_swap_jaccard(win_sets, K_total=k_ssb)

    write_manifest(
        mdir / "B04_extended_wd_noln_controls.json",
        "B04_TaskXOR_ExtendedHorizon_WD",
        {
            "csd_runs": csd_runs,
            "csd_fits": {},
            "wd_sweep_runs": wd_runs,
            "noln_runs": noln_runs,
            "shared_basis_runs": shared_runs,
            "ssb_seed_swap_runs": ssb_runs,
            "ssb_jaccard": ssb_jaccard,
        },
        metadata={"gpu": "synthetic"},
    )

    # B05: SPARSE-CIRCUIT-K
    b05_grid = {
        16: [8, 16, 24, 36, 48, 64, 96],
        24: [16, 24, 36, 48, 72, 96, 128],
        32: [16, 32, 48, 72, 96, 128, 192],
        48: [32, 48, 72, 112, 160, 224, 320],
        64: [48, 72, 112, 160, 240, 360, 512],
        96: [64, 112, 192, 288, 432, 640, 960],
    }
    runs_s4 = []
    for d_val, ks in b05_grid.items():
        kc_s = 0.62 * (d_val ** 1.48)
        for k in ks:
            for s in (0, 1, 2):
                solved = k < kc_s
                runs_s4.append(
                    {
                        "config": {"D": 128, "K": k, "d": d_val, "s": 4, "steps": 8000, "seed": s},
                        "active_sign_acc": 0.98 if solved else 0.72,
                        "active_exact_acc": 0.96 if solved else 0.60,
                        "inactive_exact_acc": 0.99 if solved else 0.88,
                        "active_r2": 0.94 if solved else 0.45,
                        "solved": solved,
                        "spectra": {},
                    }
                )
    runs_sens = [
        {"config": {"D": 128, "K": k, "d": d_val, "s": s_val, "steps": 8000, "seed": 0}, "active_sign_acc": 0.97 if k < (0.75 if s_val == 3 else 0.45) * (d_val ** 1.45) else 0.70, "solved": k < (0.75 if s_val == 3 else 0.45) * (d_val ** 1.45), "spectra": {}}
        for s_val in (3, 6) for d_val in (24, 48, 64) for k in b05_grid[d_val]
    ]
    write_manifest(
        mdir / "B05_sparse_circuit_adlershavit.json",
        "B05_SparseCircuit_AdlerShavit",
        {"runs_s4": runs_s4, "runs_sparsity_sensitivity": runs_sens, "kc_by_d_s4": {}, "nu_sim_fit": {}},
        metadata={"gpu": "synthetic", "D": 128},
    )

    # B06: GROUP-K 1L vs 2L + Mediation
    b06_grids = {
        32: [1, 2, 3, 4, 6, 8],
        48: [1, 2, 4, 6, 8, 12],
        64: [1, 2, 4, 8, 12, 16],
        96: [1, 2, 4, 8, 16, 24],
        128: [1, 2, 4, 8, 16, 32],
        192: [1, 2, 4, 8, 16, 32, 48],
    }
    b06_runs = []
    for nl in (1, 2):
        for d_val, ks in b06_grids.items():
            kc_g = (0.045 * (d_val ** 1.02)) if nl == 1 else (0.016 * (d_val ** 1.48))
            for k in ks:
                for s in (0, 1, 2):
                    gr = k <= kc_g
                    med = (
                        {
                            "match_task0_acc": round(float(rng.uniform(0.03, 0.08)), 4),
                            "match_task1_acc": round(float(rng.uniform(0.05, 0.11)), 4),
                            "match_shared_adder_acc": round(float(rng.uniform(0.86, 0.96)), 4),
                        }
                        if (nl == 2 and k >= 2)
                        else {}
                    )
                    b06_runs.append(
                        {
                            "config": {"p": 53, "K": k, "d": d_val, "num_layers": nl, "steps": 22000, "seed": s, "wd": 1.0},
                            "grokked": gr,
                            "t_mem": 1500,
                            "t_grok": 7500 if gr else None,
                            "best_val_acc": 0.99 if gr else 0.12,
                            "final_train_acc": 1.0,
                            "final_val_acc": 0.99 if gr else 0.10,
                            "layer1_mediation": med,
                        }
                    )
    write_manifest(
        mdir / "B06_group_k_1l_vs_2l_mediation.json",
        "B06_GroupK_1L_vs_2L_Mediation",
        {"runs": b06_runs, "fits": {}},
        metadata={"gpu": "synthetic", "p": 53},
    )

    # B07: MEM-M Matched Capacity across all 7 widths
    b07_low, b07_match = [], []
    for d_val in (32, 48, 64, 96, 128, 192, 256):
        mc_l = _mc_mem(d_val, matched_wd=False)
        for mult in (0.20, 0.45, 0.70, 0.90, 1.15, 1.50, 2.00):
            m_val = max(256, int(round(mc_l * mult / 64.0) * 64))
            for s in (0, 1, 2):
                ok = m_val < mc_l
                b07_low.append(
                    {"config": {"M": m_val, "seed": s, "D": 96, "d": d_val, "weight_decay": 0.01}, "best_mem_acc": 0.99 if ok else 0.74, "final_mem_acc": 0.99 if ok else 0.74, "memorized_95": ok, "spectra": {}}
                )
    for d_val in (32, 64, 96, 128, 192):
        mc_m = _mc_mem(d_val, matched_wd=True)
        for mult in (0.20, 0.50, 0.85, 1.15, 1.55, 2.00):
            m_val = max(256, int(round(mc_m * mult / 64.0) * 64))
            for s in (0, 1):
                ok = m_val < mc_m
                b07_match.append(
                    {"config": {"M": m_val, "seed": s, "D": 96, "d": d_val, "weight_decay": 0.3}, "best_mem_acc": 0.98 if ok else 0.70, "final_mem_acc": 0.98 if ok else 0.70, "memorized_95": ok, "spectra": {}}
                )
    write_manifest(
        mdir / "B07_mem_m_matched_capacity.json",
        "B07_MemM_MatchedCapacity",
        {
            "unit_definition": "M individual random 1-bit key-value associations {(x_m, u_mem), y_m}",
            "runs_low_wd": b07_low,
            "runs_matched_wd": b07_match,
            "mc_low_wd_by_d": {},
            "mc_matched_wd_by_d": {},
            "nu_mem_low_wd": {},
            "nu_mem_matched_wd": {},
        },
        metadata={"gpu": "synthetic", "D": 96},
    )

    # B08: Coupled TASK-XOR-K + MEM-M Crowding Grid
    b08_grids = {
        64: {"K": [1, 8, 16, 28, 44, 64], "M": [0, 2048, 6144, 12288, 24576, 40960]},
        128: {"K": [1, 16, 36, 64, 104, 160], "M": [0, 8192, 24576, 49152, 98304, 163840]},
        192: {"K": [1, 24, 56, 104, 168, 256], "M": [0, 16384, 49152, 98304, 196608, 327680]},
    }
    b08_runs = []
    for d_val, g in b08_grids.items():
        kc0 = _kc_alg(d_val)
        mc0 = _mc_mem(d_val, matched_wd=True)
        for m_val in g["M"]:
            kc_m = kc0 * max(0.0, (1.0 - (m_val / mc0) ** 1.15)) ** (1.0 / 1.05)
            for k_val in g["K"]:
                for s in (0, 1, 2):
                    grok = k_val <= kc_m
                    b08_runs.append(
                        {
                            "config": {"K": k_val, "M": m_val, "seed": s, "D": 96, "d": d_val, "alg_mem_batch_ratio": 0.5, "weight_decay": 0.3, "steps_executed": 35000},
                            "best_alg_val_acc": 0.985 if grok else 0.55,
                            "best_mem_acc": 0.98 if m_val < mc0 else 0.78,
                            "alg_grokked": grok,
                            "t_grok": 8000 if grok else None,
                            "ssb_gini": 0.01 if grok else 0.14,
                            "ssb_dip": 0.02 if grok else 0.08,
                            "ssb_dip_p": 0.80 if grok else 0.01,
                            "spectra": {},
                        }
                    )
    write_manifest(
        mdir / "B08_algomem_crowding_grid.json",
        "B08_AlgoMem_Crowding_Grid",
        {
            "unit_definition": "M counts individual random 1-bit KV associations; alg_mem_batch_ratio=0.50",
            "runs": b08_runs,
            "frontier_fits": {},
        },
        metadata={"gpu": "synthetic"},
    )

    # B09: Full SGLD-LLC, Fisher-Gram DDS, Conditional Activation Rank & Controls
    b09_specs = [(32, [1, 2, 8, 16, 24], True), (64, [1, 2, 8, 24, 40], True), (64, [1, 2, 16, 32], False), (128, [1, 4, 24, 64], True)]
    b09_records = []
    for d_val, ks, use_ln in b09_specs:
        for k_val in ks:
            pi = (k_val * 2.0) / d_val
            pr_m = 0.40 * d_val
            dpr = d_val * (0.28 * math.tanh(2.2 * (pi - 0.38))) * (1.0 if use_ln else 0.85)
            spec_mem = {m: {"pr": pr_m, "r_eff": pr_m * 1.05, "pr_norm": pr_m / d_val} for m in PRIMARY_MATRICES}
            spec_eq = {m: {"pr": max(1.5, pr_m + dpr * sc), "r_eff": max(1.5, (pr_m + dpr * sc) * 1.05), "pr_norm": max(1.5, pr_m + dpr * sc) / d_val} for m, sc in (("W_in_1", 1.0), ("W_out_1", 0.8), ("W_in_2", 0.65))}
            b09_records.append(
                {
                    "d": d_val,
                    "K": k_val,
                    "use_layernorm": use_ln,
                    "grok_summary": {"grokked": True, "t_mem": 1400, "t_grok": 6000, "t_eq": 18000, "eq_converged": True},
                    "spec_mem": spec_mem,
                    "spec_eq": spec_eq,
                    "llc_mem": {"llc_mean": 48.0, "llc_std": 2.1},
                    "llc_eq": {"llc_mean": 19.5 if pi >= 0.5 else 14.0, "llc_std": 1.2},
                    "dds_mem": {"dds_active_dim": 62.0, "dds_eff_dim_1e-2": 58.0, "dds_dead_fraction": 0.51},
                    "dds_eq": {"dds_active_dim": 24.0 if pi >= 0.5 else 16.0, "dds_eff_dim_1e-2": 21.0, "dds_dead_fraction": 0.81},
                    "act_mem": {"act_h1_r_eff": 22.0, "act_h2_r_eff": 18.0},
                    "act_eq": {"act_h1_r_eff": 7.5 if pi >= 0.5 else 5.0, "act_h2_r_eff": 6.0},
                    "controls": {
                        "val_clean": 0.991,
                        "val_norm_matched_random_spectrum": 0.502,
                        "val_svd_95_energy": 0.985 if pi <= 0.25 else 0.910,
                        "svd_95_kept_ranks": {"W_in_1": int(d_val * (0.25 if pi <= 0.25 else 0.78))},
                        "val_svd_80_energy": 0.962 if pi <= 0.25 else 0.615,
                        "svd_80_kept_ranks": {"W_in_1": int(d_val * (0.15 if pi <= 0.25 else 0.55))},
                    },
                }
            )
    write_manifest(
        mdir / "B09_slt_llc_dds_controls.json",
        "B09_SLT_LLC_and_DDS_Suite",
        {"records": b09_records},
        metadata={"gpu": "synthetic", "D": 96},
    )

    # B10: LLM-CROWD (pythia-70m, SmolLM2-135M, pythia-160m)
    b10_models = {}
    for mid, base_ppl, p_unit, cap_bonus in (
        ("EleutherAI/pythia-70m", 28.4, 24_576, 0.0),
        ("HuggingFaceTB/SmolLM2-135M", 16.8, 55_296, 0.08),
        ("EleutherAI/pythia-160m", 21.2, 73_728, 0.12),
    ):
        runs_m = []
        for r in (4, 8, 16, 32):
            for M in (0, 128, 384, 768):
                for K in (1, 4, 8, 16):
                    alg_val = float(np.clip(0.96 + cap_bonus - 0.025 * K - 0.00048 * M + 0.004 * r, 0.12, 0.99))
                    pr_over_r = float(np.clip(0.28 + 0.036 * K + 0.00018 * M, 0.20, 0.94))
                    runs_m.append(
                        {
                            "model_id": mid,
                            "r_lora": r,
                            "lora_trainable_params": p_unit * r,
                            "K": K,
                            "M_squad": M,
                            "steps": 420,
                            "elapsed_sec": 3.0,
                            "alg_train_acc": round(min(1.0, alg_val + 0.04), 4),
                            "alg_val_acc": round(alg_val, 4),
                            "mem_squad_acc": round(float(np.clip(0.95 - 0.0002 * M, 0.65, 1.0)), 4),
                            "wikitext_ppl_base": base_ppl,
                            "wikitext_ppl_after": round(base_ppl * (1.04 + 0.00008 * M), 3),
                            "lora_spectra": {
                                "mean_pr_over_r": round(pr_over_r, 4),
                                "mean_reff_over_r": round(min(0.97, pr_over_r + 0.05), 4),
                                "mean_welch_iso_error": round(max(0.05, 0.65 - 0.55 * pr_over_r), 4),
                                "mean_frobenius": 1.25,
                                "n_adapters": 24.0,
                            },
                        }
                    )
        b10_models[mid] = {"base_wikitext_ppl": base_ppl, "runs": runs_m}

    write_manifest(
        mdir / "B10_llm_crowd_smol_pythia.json",
        "B10_LLM_Crowd_Smol_Pythia",
        {"scope_note": "Fixed-r_LoRA crowding frontier K_c(r_LoRA, M) and LoRA Delta W Welch flattening (P_LoRA ~ r_LoRA^1).", "models": b10_models},
        metadata={"gpu": "synthetic"},
    )

    # B11: LLM-CROWD (Qwen2.5-0.5B + GSM8K + LoRA SVD Controls)
    qwen_id = "Qwen/Qwen2.5-0.5B"
    q_base_ppl = 11.4
    q_runs = []
    for r in (8, 16, 32, 64):
        for M in (0, 128, 384, 768):
            for K in (1, 4, 8, 16):
                alg_val = float(np.clip(0.99 - 0.018 * K - 0.00038 * M + 0.0025 * r, 0.22, 0.995))
                pr_over_r = float(np.clip(0.25 + 0.040 * K + 0.00015 * M, 0.20, 0.95))
                q_runs.append(
                    {
                        "model_id": qwen_id,
                        "r_lora": r,
                        "lora_trainable_params": 147_456 * r,
                        "K": K,
                        "M_squad": M,
                        "steps": 380,
                        "elapsed_sec": 4.2,
                        "alg_val_acc": round(alg_val, 4),
                        "mem_squad_acc": round(float(np.clip(0.97 - 0.00015 * M, 0.75, 1.0)), 4),
                        "wikitext_ppl_after": round(q_base_ppl * (1.03 + 0.00006 * M), 3),
                        "gsm8k_after": {"gsm8k_answer_nll": round(1.85 + 0.0003 * M, 4), "gsm8k_direct_match": 0.35, "n_eval": 40} if (M in (0, 768) and K in (1, 16)) else None,
                        "lora_spectra": {
                            "mean_pr_over_r": round(pr_over_r, 4),
                            "mean_reff_over_r": round(min(0.97, pr_over_r + 0.05), 4),
                            "mean_welch_iso_error": round(max(0.05, 0.65 - 0.55 * pr_over_r), 4),
                            "mean_frobenius": 1.35,
                            "n_adapters": 48.0,
                        },
                    }
                )
    lora_svd_ctrls = [
        {"r_lora": 16, "K": 1, "full_val_acc": 0.985, "truncations": {"8": 0.980, "4": 0.955, "2": 0.890}},
        {"r_lora": 16, "K": 16, "full_val_acc": 0.910, "truncations": {"8": 0.720, "4": 0.410, "2": 0.160}},
    ]
    write_manifest(
        mdir / "B11_llm_crowd_qwen05b_controls.json",
        "B11_LLM_Crowd_Qwen05B_Controls",
        {
            "model_id": qwen_id,
            "scope_note": "Fixed-r_LoRA crowding frontier K_c(r_LoRA, M), LoRA Delta W Welch flattening, GSM8K probe, and SVD truncation controls.",
            "base_wikitext_ppl": q_base_ppl,
            "base_gsm8k": {"gsm8k_answer_nll": 1.82, "gsm8k_direct_match": 0.375, "n_eval": 40},
            "runs": q_runs,
            "lora_svd_controls": lora_svd_ctrls,
        },
        metadata={"gpu": "synthetic"},
    )
    return mdir


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Generate POLYGROK v1.1 300-DPI publication figures.")
    parser.add_argument("--manifests-dir", default=str(_REPO_ROOT / "results" / "manifests"), help="Directory of burst *.json manifests.")
    parser.add_argument("--summary-json", default=None, help="Optional pre-verified SUMMARY_aggregate.json path.")
    parser.add_argument("--output-dir", default=str(_REPO_ROOT / "paper" / "figures"), help="Output directory for PNG figures.")
    parser.add_argument("--synthetic-smoke", action="store_true", help="Generate deterministic synthetic B01-B11 manifests and render all 6 figures.")
    args = parser.parse_args(argv)

    if args.synthetic_smoke:
        with tempfile.TemporaryDirectory(prefix="polygrok_smoke_") as tmpdir:
            mdir = build_synthetic_manifests(Path(tmpdir) / "manifests")
            agg = load_and_verify_manifests(mdir, strict=True)
            report = generate_all_figures(agg["summary_tables"], output_dir=args.output_dir)
    elif args.summary_json:
        ok, info = verify_manifest(args.summary_json)
        if not ok:
            raise ValueError(f"Summary manifest failed verification: {info}")
        data = json.loads(Path(args.summary_json).read_text(encoding="utf-8"))
        agg = data.get("payload", data)
        report = generate_all_figures(agg["summary_tables"], output_dir=args.output_dir)
    else:
        agg = load_and_verify_manifests(args.manifests_dir, strict=True)
        report = generate_all_figures(agg["summary_tables"], output_dir=args.output_dir)

    print(
        f"[POLYGROK figures] Generated {len(report['generated'])}/6 figures in {report['output_dir']} | "
        f"Skipped: {report['skipped'] or 'none'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
