"""Unit tests for POLYGROK v1.1 analysis aggregation and 6-figure publication pipeline."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

from polygrok.analysis import (
    EXPECTED_BURSTS,
    HF_MODELS,
    LAW1_WIDTHS,
    PRIMARY_MATRICES,
    load_and_verify_manifests,
    run_analysis,
)
from polygrok.manifest import privacy_scan_text, verify_manifest, write_manifest

REPO_ROOT = Path(__file__).resolve().parents[1]
FIG_SCRIPT = REPO_ROOT / "scripts" / "generate_paper_figures.py"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _load_fig_module():
    spec = importlib.util.spec_from_file_location("generate_paper_figures", FIG_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_full_4law_aggregation_and_verified_outputs(tmp_path: Path):
    """Verify full B01-B11 SHA-256 manifest verification, 4-law statistics, and idempotent outputs."""
    fig_mod = _load_fig_module()
    mdir = fig_mod.build_synthetic_manifests(tmp_path / "manifests", seed=2026)

    out = run_analysis(
        manifests_dir=mdir,
        summary_json_path=mdir / "SUMMARY_aggregate.json",
        summary_md_path=tmp_path / "summary_tables.md",
        strict=True,
    )
    agg = out["aggregate"]

    # Coverage: all 12 expected bursts verified
    cov = agg["coverage"]
    assert cov["n_present"] == len(EXPECTED_BURSTS) == 12
    assert cov["missing_bursts"] == []
    assert cov["coverage_fraction"] == 1.0
    assert all(v["verified"] for v in agg["verified_files"])

    st = agg["summary_tables"]

    # Law 1 checks
    l1 = st["law1_scaling"]
    assert l1["available"] is True
    tx = l1["task_xor_k"]
    assert tx["widths_covered"] == list(LAW1_WIDTHS)
    assert 0.85 < tx["nu_alg"]["nu"] < 1.35
    assert tx["nu_alg"]["ci_low"] <= tx["nu_alg"]["nu"] <= tx["nu_alg"]["ci_high"]

    mm = l1["mem_m"]
    assert 1.65 < mm["nu_mem_low_wd"]["nu"] < 2.15
    assert 1.65 < mm["nu_mem_matched_wd"]["nu"] < 2.15
    assert mm["delta_nu_low_wd"]["delta_nu"] > 0.5
    assert mm["delta_nu_matched_wd"]["delta_nu"] > 0.5

    assert l1["task_parity_deg3"] is not None
    assert l1["task_parity_deg3"]["nu_deg3"]["nu"] > 0.7

    sp = l1["sparse_circuit_k"]
    assert 1.2 < sp["nu_sim"]["nu"] < 1.8
    assert set(sp["sparsity_sensitivity"].keys()) == {"3", "6"}

    gk = l1["group_k"]
    assert gk["delta_nu_depth"]["delta_nu"] > 0.2
    med = gk["layer1_mediation_grokked"]
    assert med["match_shared_adder_mean"] > 0.8

    # Law 2 checks
    l2 = st["law2_critical_slowing_down"]
    assert l2["available"] is True
    assert set(l2["by_width"].keys()) == {"32", "64"}
    for d_str in ("32", "64"):
        entry = l2["by_width"][d_str]
        assert entry["fit"]["gamma"] > 0.8
        assert entry["fit"]["delta_aic_vs_exp"] > 0.0
        assert entry["rel_diff_kc_dyn_vs_logistic"] < 0.25

    # Law 3 checks (t_grok & t_eq, W_in_1/W_out_1/W_in_2, LN & No-LN, SLT/DDS/Act, WD, Shared-Basis, Controls)
    l3 = st["law3_welch_inversion"]
    assert l3["available"] is True
    for key in ("spectral_ln", "spectral_noln"):
        inv = l3[key]["inversions"]
        for mname in PRIMARY_MATRICES:
            assert inv[mname]["sign_inversion_eq_observed"] is True
            assert inv[mname]["sign_inversion_grok_observed"] is True
            assert inv[mname]["low_pi_delta_pr_eq_mean"] < 0.0
            assert inv[mname]["high_pi_delta_pr_eq_mean"] > 0.0

    slt = l3["slt_dds_act"]
    assert slt["n_superposition_records"] > 0
    assert slt["inversion_consistency_rate"] == 1.0

    nc = l3["negative_controls"]
    assert nc["mean_val_clean"] > 0.95
    assert nc["mean_val_random_spectrum"] < 0.60
    assert nc["low_pi_svd80_acc"] > nc["high_pi_svd80_acc"] + 0.2

    assert set(l3["wd_sweep_invariance"]["by_wd"].keys()) == {"0.1", "0.3", "1", "3"}
    assert l3["shared_basis_positive_control"]["wall_vanished"] is True
    assert l3["shared_basis_positive_control"]["max_K_delta_pr_eq_win1"] < 0.0

    # Law 4 checks (SSB, Coupled Crowding, LLM-CROWD across all 4 HF models)
    l4 = st["law4_ssb_crowding_llm"]
    assert l4["available"] is True
    ssb = l4["ssb"]
    assert ssb["representative_bimodal"] is not None
    assert set(ssb["seed_swap_by_K"].keys()) == {"48", "64"}
    assert ssb["seed_swap_by_K"]["48"]["dip_p_median"] < 0.05
    assert ssb["seed_swap_by_K"]["48"]["jaccard"]["mean_jaccard"] > 0.0

    cc = l4["coupled_crowding"]
    assert set(cc["by_width"].keys()) == {"64", "128", "192"}
    assert 0.5 < cc["summary"]["mean_beta_K"] < 2.0
    assert 0.5 < cc["summary"]["mean_beta_M"] < 2.0

    llm = l4["llm_crowd"]
    assert set(llm["models_present"]) == set(HF_MODELS)
    for mid in HF_MODELS:
        md = llm["models"][mid]
        assert md["mean_crowding_drop_maxK"] > 0.1
        r_any = str(md["ranks"][0])
        assert md["welch_flattening_by_r"][r_any]["pr_over_r_gain_min_to_max_K"] > 0.2
    qwen = llm["models"]["Qwen/Qwen2.5-0.5B"]
    assert qwen["base_gsm8k"] is not None
    assert len(qwen["gsm8k_probes"]) > 0
    assert len(qwen["lora_svd_controls"]) == 2

    # Written outputs: SHA-256 verified, zero privacy leaks, and idempotent re-load
    summary_json = Path(out["summary_json_path"])
    summary_md = Path(out["summary_md_path"])
    ok, digest = verify_manifest(summary_json)
    assert ok and len(digest) == 64
    assert privacy_scan_text(summary_json.read_text(encoding="utf-8")) == []
    assert privacy_scan_text(summary_md.read_text(encoding="utf-8")) == []
    assert "Law 1" in summary_md.read_text(encoding="utf-8")
    assert "Qwen/Qwen2.5-0.5B" in summary_md.read_text(encoding="utf-8")

    # Re-loading directory that now includes SUMMARY_aggregate.json must remain clean & 12/12
    agg2 = load_and_verify_manifests(mdir, strict=True)
    assert agg2["coverage"]["n_present"] == 12


def test_partial_bursts_graceful_and_incremental(tmp_path: Path):
    """Verify incremental execution when only a subset of bursts (e.g., B01 & B10) has arrived."""
    fig_mod = _load_fig_module()
    full_dir = fig_mod.build_synthetic_manifests(tmp_path / "full", seed=7)
    partial_dir = tmp_path / "partial"
    partial_dir.mkdir()
    for fname in ("B01_killgate_xor_mem.json", "B10_llm_crowd_smol_pythia.json"):
        (partial_dir / fname).write_text((full_dir / fname).read_text(encoding="utf-8"), encoding="utf-8")

    agg = load_and_verify_manifests(partial_dir, strict=True)
    assert agg["coverage"]["present_bursts"] == ["B01", "B10"]
    assert agg["coverage"]["n_present"] == 2
    assert len(agg["coverage"]["missing_bursts"]) == 10
    assert agg["summary_tables"]["law1_scaling"]["task_xor_k"]["source"] == "B01_pilot_fallback"
    assert agg["summary_tables"]["law4_ssb_crowding_llm"]["coupled_crowding"] is None

    fig_out = fig_mod.generate_all_figures(agg["summary_tables"], output_dir=tmp_path / "figs_partial")
    # fig5 (coupled crowding) requires B08, so it must be cleanly skipped
    assert "fig5_coupled_crowding_frontier.png" in fig_out["skipped"]
    assert len(fig_out["generated"]) >= 4
    for fpath in fig_out["generated"]:
        raw = Path(fpath).read_bytes()
        assert raw.startswith(PNG_MAGIC) and len(raw) > 10_000


def test_manifest_tamper_and_privacy_rejection(tmp_path: Path):
    """Verify load_and_verify_manifests fails closed on tampered SHA-256 or privacy leaks."""
    good = write_manifest(tmp_path / "B01_killgate_xor_mem.json", "B01_KillGate_TaskXOR_Pilot", {"ok": True})
    data = json.loads(good.read_text(encoding="utf-8"))
    data["payload"]["ok"] = False
    good.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_and_verify_manifests(tmp_path, strict=True)

    # Privacy leak injection (construct synthetic token dynamically so test source stays privacy-clean)
    pdir = tmp_path / "priv"
    pdir.mkdir()
    synthetic_secret = "AKIA" + "0123456789ABCDEF"
    (pdir / "B01_bad.json").write_text(
        json.dumps({"burst_id": "B01", "payload": {"token": synthetic_secret}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Privacy violation"):
        load_and_verify_manifests(pdir, strict=True)


def test_generate_all_six_publication_figures_and_smoke_cli(tmp_path: Path):
    """Verify all 6 publication PNGs generate cleanly into tmp_path via both API and --synthetic-smoke CLI."""
    fig_mod = _load_fig_module()
    mdir = fig_mod.build_synthetic_manifests(tmp_path / "manifests", seed=99)
    agg = load_and_verify_manifests(mdir, strict=True)

    out_dir = tmp_path / "figures_api"
    report = fig_mod.generate_all_figures(agg["summary_tables"], output_dir=out_dir)
    assert report["skipped"] == []
    assert len(report["generated"]) == 6

    for fname in fig_mod.FIGURE_FILENAMES:
        fpath = out_dir / fname
        assert fpath.is_file(), f"Missing generated figure: {fname}"
        data = fpath.read_bytes()
        assert data.startswith(PNG_MAGIC), f"Invalid PNG header in {fname}"
        assert len(data) > 15_000, f"Unexpectedly small PNG {fname}: {len(data)} bytes"

    # Also test CLI --synthetic-smoke end-to-end
    cli_out = tmp_path / "figures_cli"
    proc = subprocess.run(
        [sys.executable, str(FIG_SCRIPT), "--synthetic-smoke", "--output-dir", str(cli_out)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Generated 6/6 figures" in proc.stdout
    for fname in fig_mod.FIGURE_FILENAMES:
        fpath = cli_out / fname
        assert fpath.is_file()
        assert fpath.read_bytes().startswith(PNG_MAGIC)
        assert fpath.stat().st_size > 15_000


def test_all_burst_scripts_have_zero_undefined_globals():
    """Verify every burst script compiles cleanly with zero undefined global names (e.g., missing imports)."""
    import builtins
    import py_compile
    import symtable

    burst_dir = REPO_ROOT / "scripts" / "bursts"
    scripts = sorted(burst_dir.glob("b*.py"))
    assert len(scripts) >= 12
    builtin_names = set(dir(builtins)) | {"__file__", "__name__", "__package__", "__spec__", "__cached__"}

    def _find_undef(tbl: symtable.SymbolTable, scope_def: set[str]) -> list[str]:
        local_def = set(scope_def)
        for sym in tbl.get_symbols():
            if sym.is_assigned() or sym.is_imported() or sym.is_parameter() or sym.is_declared_global() or sym.is_namespace():
                local_def.add(sym.get_name())
        undef = []
        for sym in tbl.get_symbols():
            name = sym.get_name()
            if sym.is_referenced() and not (
                sym.is_assigned()
                or sym.is_imported()
                or sym.is_parameter()
                or sym.is_local()
                or sym.is_free()
                or name in local_def
                or name in builtin_names
            ):
                undef.append(name)
        for ch in tbl.get_children():
            undef.extend(_find_undef(ch, local_def))
        return undef

    for sp in scripts:
        py_compile.compile(str(sp), doraise=True)
        code = sp.read_text(encoding="utf-8")
        undefs = _find_undef(symtable.symtable(code, str(sp), "exec"), set())
        assert not undefs, f"Undefined globals in {sp.name}: {undefs}"


def test_all_markdown_tables_are_gfm_valid():
    """Verify every Markdown table in the repo has balanced columns and zero unescaped pipes in cells."""
    import re

    md_files = [p for p in sorted(REPO_ROOT.rglob("*.md")) if ".git" not in p.parts and ".venv" not in p.parts]
    assert len(md_files) >= 3
    for p in md_files:
        lines = p.read_text(encoding="utf-8").splitlines()
        i = 0
        while i < len(lines):
            if lines[i].lstrip().startswith("|"):
                block = []
                while i < len(lines) and lines[i].lstrip().startswith("|"):
                    block.append((i + 1, lines[i]))
                    i += 1
                col_counts = []
                for ln, row in block:
                    parts = re.split(r"(?<!\\)\|", row.strip())
                    if parts and parts[0] == "":
                        parts = parts[1:]
                    if parts and parts[-1] == "":
                        parts = parts[:-1]
                    col_counts.append((ln, len(parts)))
                unique_cols = {c for _, c in col_counts}
                assert len(unique_cols) == 1, f"Unbalanced GFM table columns in {p.relative_to(REPO_ROOT)}: {col_counts[:5]}"
            else:
                i += 1
