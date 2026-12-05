"""Unit tests for POLYGROK v1.1 spectral, t_eq equilibrium, SLT/DDS, SSB, fitters, and SHA-256 manifests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from polygrok.manifest import verify_manifest, write_manifest
from polygrok.metrics import (
    EquilibriumTracker,
    compute_dds,
    compute_sgld_llc,
    conditional_activation_rank,
    fit_critical_slowing_down,
    fit_crowding_frontier,
    fit_logistic_kc,
    fit_power_law_bootstrap,
    gini_coefficient,
    hartigan_dip_test,
    norm_matched_random_spectrum_control,
    seed_swap_jaccard,
    spectral_metrics,
    svd_truncation_control,
)
from polygrok.models import TwoBlockResidualMLP
from polygrok.tasks import make_task_xor_k_data


def test_welch_etf_and_normalized_saturation():
    """Verify isotropic Welch ETF hits PR/d == 1.0 and cap-normalized saturation works."""
    d = 16
    Q, _ = torch.linalg.qr(torch.randn(4 * d, d))
    spec = spectral_metrics(Q, max_rank_bound=10)
    assert abs(spec["pr_norm"] - 1.0) < 1e-5
    assert abs(spec["r_eff_norm"] - 1.0) < 1e-5
    assert spec["welch_iso_error"] < 1e-5
    assert abs(spec["pr_cap_norm"] - (16.0 / 10.0)) < 1e-4


def test_equilibrium_tracker_distinguishes_t_grok_and_t_eq():
    """Verify converged equilibrium tracking (arXiv:2607.06639v1): tracks transient t_grok AND t_eq."""
    tracker = EquilibriumTracker(eq_window_steps=10_000, eq_slope_threshold=1e-4)

    def _mk_spec(pr_val: float) -> dict:
        return {
            m: {"pr": pr_val, "pr_norm": pr_val / 32.0, "pr_cap_norm": pr_val / 32.0, "r_eff": pr_val, "r_eff_norm": pr_val / 32.0}
            for m in ("W_in_1", "W_out_1", "W_in_2")
        }

    # Memorization phase (PR drops to 5.0), transient grok at 10k (PR still relaxing at 18.0 -> 14.0),
    # then plateaus at 12.0 from 20k to 32k
    rows = [
        (0, 0.50, 0.50, 24.0),
        (2000, 0.995, 0.51, 5.0),     # t_mem
        (10000, 1.0, 0.96, 18.0),     # t_grok (transient!)
        (15000, 1.0, 0.99, 14.0),     # still relaxing (slope 4/5000 = 8e-4 > 1e-4)
        (20000, 1.0, 0.995, 12.1),    # plateau begins
        (25000, 1.0, 0.995, 12.02),
        (30000, 1.0, 0.995, 12.00),   # t_eq: |12.00 - 12.10| / 10000 = 1e-5 < 1e-4!
    ]
    for step, tr, va, pr in rows:
        tracker.record(step, tr, va, 0.1, 0.1, _mk_spec(pr))

    s = tracker.summarize()
    assert s["grokked"] is True
    assert s["t_mem"] == 2000
    assert s["t_grok"] == 10000
    assert s["t_eq"] == 30000
    assert s["eq_converged"] is True
    assert abs(s["deltas_grok"]["W_in_1"]["delta_pr"] - 13.0) < 1e-6
    assert abs(s["deltas_eq"]["W_in_1"]["delta_pr"] - 7.0) < 1e-6
    assert abs(s["deltas_eq"]["W_in_1"]["post_grok_drift_pr"] - (-6.0)) < 1e-6


def test_dds_sgld_llc_cond_act_and_negative_controls():
    """Verify DDS, SGLD-LLC, conditional activation rank, random-spectrum & SVD truncation controls."""
    torch.manual_seed(0)
    ds = make_task_xor_k_data(D=32, K=4, d=16, degree=2, n_tr=64, n_val=32, seed=1)
    model = TwoBlockResidualMLP(D=32, d=16, use_layernorm=True)
    fx = ds.x_train.reshape(-1, 32)
    fy = ds.y_train.reshape(-1)
    fu = ds.codes.unsqueeze(1).expand(4, 64, 16).reshape(-1, 16)

    dds = compute_dds(model, fx, fu, fy, n_samples=32)
    assert dds["dds_active_dim"] >= 0.0 and dds["fisher_trace"] > 0.0

    llc = compute_sgld_llc(model, fx, fu, fy, n_chains=2, n_draws=30, burn_in=10, batch_size=32)
    assert llc["llc_mean"] >= 0.0 and llc["beta"] > 0.0

    act = conditional_activation_rank(model, ds.x_val, ds.codes, max_tasks=4)
    assert act["act_h1_r_eff"] >= 1.0 and act["act_h2_pr"] >= 1.0

    # Norm-matched random spectrum preserves exact singular values
    ctrl_rand = norm_matched_random_spectrum_control(model, seed=7)
    s_orig = torch.linalg.svdvals(model.W_in_1.weight)
    s_rand = torch.linalg.svdvals(ctrl_rand.W_in_1.weight)
    assert torch.allclose(s_orig, s_rand, atol=1e-4)

    ctrl_svd, kept = svd_truncation_control(model, energy_keep=0.80)
    assert kept["W_in_1"] <= 16
    assert torch.linalg.matrix_rank(ctrl_svd.W_in_1.weight).item() <= kept["W_in_1"]


def test_ssb_and_statistical_fitters():
    """Verify Gini, Hartigan dip bimodal detection, seed-swap Jaccard, and Law 1/2/4 curve fits."""
    unimodal = np.linspace(0.95, 0.99, 40)
    bimodal = np.concatenate([np.full(20, 0.50), np.full(20, 0.99)])
    assert gini_coefficient(bimodal) > gini_coefficient(unimodal) * 10
    d_uni = hartigan_dip_test(unimodal, n_boot=200, seed=0)
    d_bi = hartigan_dip_test(bimodal, n_boot=200, seed=0)
    assert d_bi["dip"] > d_uni["dip"] * 2
    assert d_bi["p_value"] < 0.05

    jac = seed_swap_jaccard([[0, 1, 2, 3], [2, 3, 4, 5], [1, 4, 6, 7]], K_total=10)
    assert jac["mean_jaccard"] > 0.0 and jac["expected_random_jaccard"] > 0.0

    # Law 1 power law recovery
    ds = [32, 48, 64, 96, 128, 192, 256]
    ks = [0.6 * (d ** 1.35) for d in ds]
    fit = fit_power_law_bootstrap(ds, ks, n_boot=300, seed=0)
    assert abs(fit["nu"] - 1.35) < 1e-3 and fit["r2"] > 0.999

    # Logistic K_c recovery
    k_grid = [4, 8, 16, 24, 32, 48, 64]
    rates = [1.0, 1.0, 1.0, 0.8, 0.2, 0.0, 0.0]
    lfit = fit_logistic_kc(k_grid, rates)
    assert 24.0 < lfit["K_c"] < 32.0

    # Law 2 critical slowing down recovery
    k_dyn = np.array([4, 8, 12, 16, 20, 24, 28], dtype=float)
    t_dyn = 1000.0 * np.power(1.0 - k_dyn / 32.0, -1.5)
    csd = fit_critical_slowing_down(k_dyn, t_dyn)
    assert abs(csd["K_c_dyn"] - 32.0) < 0.5 and abs(csd["gamma"] - 1.5) < 0.1

    # Law 4 crowding frontier recovery
    ms = np.array([0, 100, 200, 300, 400], dtype=float)
    kc_m = 50.0 * np.power(1.0 - np.power(ms / 500.0, 1.0), 1.0)
    cf = fit_crowding_frontier(ms, kc_m, Kc0=50.0, Mc0=500.0)
    assert abs(cf["beta_K"] - 1.0) < 0.1 and abs(cf["beta_M"] - 1.0) < 0.1
    assert cf["bound_hit_beta_M"] is False


def test_statistical_regression_guards():
    """Verify discrete-tie Hartigan FPR control, right-censored logistic bounds, constant-y R2, and AICc."""
    # 1. Discrete unimodal Binomial(256, 0.995)/256 must NOT suffer 100% false-positive rate
    rng = np.random.default_rng(123)
    false_pos = 0
    for s in range(20):
        samp = rng.binomial(256, 0.995, size=16) / 256.0
        res = hartigan_dip_test(samp, n_boot=200, seed=s)
        if res["p_value"] < 0.05:
            false_pos += 1
    assert false_pos <= 3, f"Excessive discrete-tie FPR: {false_pos}/20"

    # 2. Right-censored all-1.0 logistic grid returns K_max lower bound, never unidentifiable extrapolation
    rc = fit_logistic_kc([16, 32, 64, 128, 192], [1.0, 1.0, 1.0, 1.0, 1.0])
    assert rc["censored"] == "right" and rc["K_c"] == 192.0

    # 3. Constant y power-law fit returns NaN R^2 rather than floating-point noise
    pl_const = fit_power_law_bootstrap([32, 48, 64], [1.5, 1.5, 1.5], n_boot=100, seed=0)
    assert np.isnan(pl_const["r2"])

    # 4. Critical slowing down exposes finite-sample AICc
    k_dyn = np.array([1, 4, 8, 12, 16, 20, 22], dtype=float)
    t_dyn = np.array([2000, 5667, 4333, 6333, 12667, 39000, 58333], dtype=float)
    csd = fit_critical_slowing_down(k_dyn, t_dyn)
    assert "delta_aicc_vs_exp" in csd and np.isfinite(csd["delta_aicc_vs_exp"])


def test_manifest_sha256_and_privacy_gate(tmp_path: Path):
    """Verify SHA-256 verification, tamper detection, and strict privacy leak blocking."""
    p = write_manifest(tmp_path / "m.json", "TEST_BURST", {"val": 123})
    ok, digest = verify_manifest(p)
    assert ok and len(digest) == 64

    # Tamper payload -> must fail SHA-256
    data = json.loads(p.read_text())
    data["payload"]["val"] = 999
    p.write_text(json.dumps(data))
    ok2, msg2 = verify_manifest(p)
    assert not ok2 and "mismatch" in msg2

    # Attempt to write private email -> must raise ValueError
    fake_email = "private.user" + "@" + "example.org"
    with pytest.raises(ValueError, match="privacy"):
        write_manifest(tmp_path / "bad.json", "TEST", {"email": fake_email})
