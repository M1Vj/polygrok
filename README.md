# POLYGROK

**Algorithmic Superposition Walls, Welch-Frame Rank–Complexity Decoupling, and Re-Entrant Memory-Crowding Phase Boundaries in Gradient-Trained Neural Networks and LLMs**

> A reproducible software environment, **16 SHA-256 verified experimental manifests (1,047 total runs)**, publication figures, and a full paper for **POLYGROK v1.1**.
>
> **AI Involvement Disclosure:** This project, codebase, experimental pipeline, audit loop, and paper were developed with **heavy AI involvement** under human direction and approval. Full details can be found in [AI Involvement & Transparency Disclosure](#ai-involvement--transparency-disclosure) below.

[![Manifests](https://img.shields.io/badge/SHA--256%20Manifests-16%20%2F%2016%20PASS-brightgreen)](#sha-256-verified-manifest-registry)
[![Burst Coverage](https://img.shields.io/badge/Burst%20Coverage-12%20%2F%2012%20%28100%25%29-brightgreen)](#sha-256-verified-manifest-registry)
[![Total Runs](https://img.shields.io/badge/Verified%20Runs-1%2C047-blue)](#executive-summary-of-verified-results)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Executive Summary of Verified Results

POLYGROK v1.1 investigates four pre-registered quantitative laws within gradient-trained models (no trainable task-embedding parameters; strictly $`L^2`$-orthogonal Walsh–Fourier circuits and permuted modular groups) pushed to their algorithmic superposition and factual-memory crowding limits across **1,047 verified GPU runs**:

| Law / Substrate | Verified Outcome | Key Quantitative Evidence (`SUMMARY_aggregate.json`) |
|---|---|---|
| **Law 1 — `TASK-XOR-K` (7 widths $`d \in [32, 256]`$)** | **Regime 1A Confirmed** (super-linear, sub-quadratic) | $`\hat{\nu}_{\text{alg}} = \mathbf{1.316}`$ ($[1.053, 1.576]$, $R^2 = 0.980$ at $`\mathrm{val} \ge 0.90`$); $`\mathbf{1.254}`$ ($[1.098, 1.525]$, $R^2 = 0.979$ at $0.75$ midpoint) — strictly $> 1.0$ and strictly $`< P(d) \propto d^{1.922}`$. Strict $`\ge 0.95`$: $1.199$ ($R^2 = 0.839$, reflecting a clean 1-factorization matching-boundary dip at $`K = D/2 = 48\text{–}64`$). |
| **Law 1 — `MEM-M` (`B07`)** | **Confirmed ($`d \le 96`$)**; optimization-limited at $`d \ge 128`$ | Low-WD ($`\lambda=0.01`$, $`d \in \{32,48,64,96\}`$, $`14\text{k}`$ steps): **$`1.37\text{–}1.90`$ bits/param**, $`\hat{\nu}_{\text{mem}} = \mathbf{1.539}`$ ($R^2 = 0.983$); all 6 widths ($d=192$ deadline-capped at $`8\text{k}`$ steps): $1.167$; matched-WD ($`\lambda=0.30`$): $`M_c = \{21.4\text{k}, 48.9\text{k}, 59.2\text{k}\}`$, $`\hat{\nu} = 0.957`$. |
| **Law 1 — `SPARSE-CIRCUIT-K` (`B05`, $s=4$)** | **Confirmed** (right-censored lower bounds) | Solves **$`100\%`$ (`3/3`) up to $`K_{\max} = 320`$ at $d=48$ ($`6.67\times d`$)** and $`K_{\max} = 192`$ at $d=32$ ($`6.00\times d`$), with $`K_c(16)=48.5`$ ($`3.03\times d`$) and $`K_c(64) \ge 240`$ ($`3.75\times d`$). Because $`d \in \{32,48,64\}`$ grids are right-censored (`100%` solved), we report exact tested lower bounds rather than extrapolating $`\nu_{\text{sim}}`$. |
| **Law 1 — `TASK-PARITY-K` (deg-3) & `GROUP-K` 2L** | **Honest Falsifications / Negatives** | Deg-3 parity (`B03a`, $d=32$, $`n_{\text{tr}}=640`$): $0/18$ grokked (chance $0.502$). `GROUP-K` ($p=53$, `B02+B06+B06b`): 2-Layer does *not* beat 1-Layer ($`\hat{\nu}^{(2\text{L})} = 0.000`$ vs. $`\hat{\nu}^{(1\text{L})} = 0.567`$, $`\Delta\hat{\nu}_{\text{depth}} = -0.567`$); `0/16` 2L $`K \ge 2`$ runs grokked (unpatched val $`0.011\text{–}0.030 \approx 1/53`$), making Layer-1 patching mediation inapplicable on converged circuits. |
| **Law 2 — Critical Slowing Down (`B04`, $d=32$)** | **Confirmed (single width $d=32$)** | $`t_{\text{grok}}`$ diverges $`2.0\text{k} \to 58.3\text{k}`$ ($K=22$) $`\to 91.0\text{k}`$ ($K=24, 1/3$) $`\to \infty`$ ($`K \ge 26`$); $`\hat{\gamma} = \mathbf{1.842}`$, $`R^2_{\log} = \mathbf{0.950}`$, $`\Delta\mathrm{AIC} = +2.84`$ (small-sample $`\Delta\mathrm{AIC}_c = -2.16`$ at $n=7$ favors exponential), $`K_c^{\text{dyn}} = 26.61`$ matches same-horizon logistic $23.92$ within **$`11.3\%`$** ($`\le 15\%`$ bar; $30.69$ including $K=24$). |
| **Law 3 — Welch Saturation & Complexity Collapse (`B09`)** | **Refined** (MP overshoot falsified; decoupling confirmed) | Strict $`\Delta_{\text{eq}}\mathrm{PR} > +0.05d`$ above $`t_{\text{mem}}`$ is **falsified** (`0/11` cleanly grokked probes; $`t_{\text{mem}}`$ starts near MP bulk $`\mathrm{PR}_{\text{mem}}/d \approx 0.78\text{–}0.81`$). Across cleanly grokked equilibria (`val >= 0.90`, $n=11$), converged $`\mathrm{PR}_{\text{eq}}(W_{\text{in}}^{(1)})`$ & $`\mathrm{PR}_{\text{eq}}(W_{\text{out}}^{(1)})`$ expand linearly in $K$ in both LN and No-LN while unnormalized Fisher-Gram $`\widehat{\mathrm{DDS}}_{\text{active}}`$ drops in `10/11` (`14/15` all), task-conditioned activation rank drops in `11/11` (`14/15` all), and No-LN SGLD-LLC drops **$`-50\%`$ to $`-72\%`$** (`3/3` grokked; LN SGLD-LLC inflates at low $K$, validating Li 2026's curvature effect). Controls: shared-basis `15/15` up to $K=160$ ($`\Delta_{\text{eq}}\mathrm{PR} = -44.37`$, val `0.986–1.000`); random spectrum `15/15` chance (`0.488`); $`80\%`$-SVD retains **$0.989$** at $K=1$ vs. **$0.595$** for $`K \ge 2`$. |
| **Law 4a — Spontaneous Symmetry Breaking (`B01`, `B03`, `B08`)** | **Confirmed** (bimodality; seed-swap Jaccard deferred) | Sharp winner-take-all bifurcation above $`K_c(d)`$: e.g., `B01` ($d=64, K=96$): `47/1/48` winners/mid/losers ($`G_{\text{SSB}} = 0.186`$, Hartigan $p = 0.0025$, $n=96/96$); `B01` ($d=32, K=36$): `24/0/12`; `B03a–d` mean Gini rises $`3.5\times`$ from sub-critical (`0.022`) to overloaded (`0.077`). |
| **Law 4b — Coupled Algorithm–Memory Crowding (`B08`, $d=64$)** | **Unexpected Discovery: Re-Entrant Crowding** | Sub-threshold active memorization ($`M \le 49{,}152 \approx M_c(64)`$) triggers a **$`64.8\%`$ antagonistic collapse** ($`K_c: 34.0 \to 12.0`$; sub-threshold parametric fit hits lower bound $`\hat{\beta}_M = 0.150, \hat{\beta}_K = 3.387, R^2 = 0.647`$); above $`M_c`$ ($`M \ge 81{,}920`$, `mem_acc` drops `0.786 -> 0.563`), unmemorizable KV pairs release subspace and $`K_c`$ **rebounds $`+83.5\%`$** ($`12.0 \to 22.0`$), falsifying naive monotonic crowding. |
| **Substrate D — `LLM-CROWD` (`B10`, `B10b`, `B11`, 104 LoRA runs)** | **Confirmed across 3 Open-Weight LLMs** (`pythia-160m` deferred) | 8-bit textual XOR parity ($`\alpha = r_{\text{LoRA}}`$, 3-task probe $`k \in \{0,1,2\}`$ for $`K \ge 4`$) co-trained with SQuAD QA: `pythia-70m` ($64$ runs) shows single-seed non-monotonic crowding ($`1.000 \to 0.672 \to 0.969`$ at $r=4, K=1$ under severe SQuAD PPL collapse) and $`+4.1\text{–}7.1\%`$ $M=0$ LoRA $`\mathrm{PR}/r`$ gain at $`r \in \{4,8\}`$; `SmolLM2-135M` ($27$ runs) shows $`+5.3\text{–}5.6\%`$ $M=0$ flattening, $`-4.4\text{ to }-6.2\text{ pp}`$ crowding at $r=4$, and corrected per-run WikiText-2 PPL ratio **$`1.19\times`$ mean / $`1.21\times`$ median** ($`1.01\times`$ at $M=0$, $`1.33\times`$ with SQuAD); `Qwen2.5-0.5B` ($13$ runs, $r=8$) shows matched-$`K`$ drops of **$`-16.2\text{ pp}`$** ($K=8$) and **$`-15.1\text{ pp}`$** ($K=16$), strict monotonic $M=0$ flattening ($`0.2886 \to 0.3387`$, $`+17.3\%`$, deepening to $0.4037$ at $M=128$), WikiText-2 PPL $`22.66 \to 39.06`$ ($`1.35\times`$ median), and GSM8K answer NLL $`1.401 \to 2.120`$ (mean $1.73$). |

---

## Publication Figures & Manuscript

- **Complete Research Manuscript:** [paper/polygrok.md](paper/polygrok.md) · **Bibliography (47 verified citations):** [paper/references.bib](paper/references.bib)
- **Aggregated Summary Tables:** [results/summary_tables.md](results/summary_tables.md) · [results/manifests/SUMMARY_aggregate.json](results/manifests/SUMMARY_aggregate.json)
- **Publication Figures (`paper/figures/`):**
  1. [Figure 1: Scaling Walls (`TASK-XOR-K`, `SPARSE-CIRCUIT-K`, `MEM-M`, `GROUP-K` 1L vs. 2L)](paper/figures/fig1_scaling_walls.png)
  2. [Figure 2: Critical Slowing Down (`B04`, 152k-Step Horizon)](paper/figures/fig2_critical_slowing_down.png)
  3. [Figure 3: Welch Saturation, Fisher-Gram DDS & LN/No-LN SGLD-LLC Decoupling](paper/figures/fig3_welch_rank_complexity_inversion.png)
  4. [Figure 4: Spontaneous Symmetry Breaking & Positive/Negative Spectral Controls](paper/figures/fig4_ssb_and_controls.png)
  5. [Figure 5: Coupled Algorithm–Memory Re-Entrant Crowding Phase Boundary (`B08`)](paper/figures/fig5_coupled_crowding_frontier.png)
  6. [Figure 6: `LLM-CROWD` Fixed-$`r_{\text{LoRA}}`$ Crowding, Welch Flattening & Collateral Drift (`B10`–`B11`)](paper/figures/fig6_llm_crowd_lora.png)

---

## SHA-256 Verified Manifest Registry

The 16 burst manifests and the aggregate summary are all checked for strict payload SHA-256 integrity and privacy (`src/polygrok/manifest.py`):

| Burst | Manifest File | Runs / Records | SHA-256 Prefix | Status |
|---|---|---:|---|---|
| `B01` | `results/manifests/B01_killgate_xor_mem.json` | 95 | `33ecd890cd52c697` | PASS |
| `B02` | `results/manifests/B02_killgate_group_sparse.json` | 26 | `f6e80e444446e4e6` | PASS |
| `B03a` | `results/manifests/B03a_taskxor_maingrid_d32_128.json` | 153 | `f52df11f44c47d3a` | PASS |
| `B03b` | `results/manifests/B03b_taskxor_maingrid_d192_256.json` | 27 | `81d4145b0500e533` | PASS |
| `B03c` | `results/manifests/B03c_taskxor_maingrid_d256.json` | 24 | `ed8e5fc99f2a9369` | PASS |
| `B03d` | `results/manifests/B03d_taskxor_maingrid_d96_128.json` | 54 | `2d59eb88b40742fe` | PASS |
| `B04` | `results/manifests/B04_extended_wd_noln_controls.json` | 82 | `ae41f8b75e36f5db` | PASS |
| `B05` | `results/manifests/B05_sparse_circuit_adlershavit.json` | 115 | `902debf5cecb22d1` | PASS |
| `B06` | `results/manifests/B06_group_k_1l_vs_2l_mediation.json` | 36 | `7b7b4df77ddb733d` | PASS |
| `B06b` | `results/manifests/B06b_group_k_2l_mediation.json` | 22 | `70c96b5fb8bc728f` | PASS |
| `B07` | `results/manifests/B07_mem_m_matched_capacity.json` | 186 | `7caeadaa65f31745` | PASS |
| `B08` | `results/manifests/B08_algomem_crowding_grid.json` | 108 | `289c0f28035db67a` | PASS |
| `B09` | `results/manifests/B09_slt_llc_dds_controls.json` | 15 | `c13d7d73c292f958` | PASS |
| `B10` | `results/manifests/B10_llm_crowd_smol_pythia.json` | 70 | `e5936d2545ce0fb0` | PASS |
| `B10b` | `results/manifests/B10b_llm_crowd_smol_pythia160m.json` | 21 | `2a03602683c07d4f` | PASS |
| `B11` | `results/manifests/B11_llm_crowd_qwen05b_controls.json` | 13 | `36ae339275bb2cb4` | PASS |
| `SUMMARY` | `results/manifests/SUMMARY_aggregate.json` | **1,047 total** | `80fbf5df0bb8ee55` | PASS |

---

### Strict JSON export for B01

The [archived B01 manifest](results/manifests/B01_killgate_xor_mem.json) contains one
non-finite fit statistic, `payload.pilot_fits.mc_by_d["128"].r2`. The Python
manifest verifier accepts this archival representation, but strict JSON
readers reject its bare `NaN`. To create a separate strict-JSON copy, run:

```bash
python3 scripts/export_b01_strict_json.py B01.strict.json
```

The export writes `null` for that statistic (unavailable, not zero) and leaves
all other data and the archived file unchanged. It refuses a changed source
digest or an existing output. The output has a distinct export schema;
`source_integrity` and `source_file_sha256` identify the archive, not the
derivative. Keep exports outside `results/manifests/`; use the archive for
the existing manifest verifier. No experiments are rerun.

If a write fails (for example, the disk fills up), it can leave a partial
export at the new path. Do not consume that file. Resolve the storage
problem and retry with a fresh output filename. Do not overwrite the archive.

## Reproduction Commands

```bash
# 0. Create virtual environment and install dependencies (add ".[llm]" for B10-B11)
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# 1. Verify unit tests (combinatorial regular graphs, rank-1 collapse prevention, metrics, manifest integrity)
pytest -q

# 2. Re-verify SHA-256 integrity and re-aggregate all manifests into SUMMARY_aggregate.json + summary_tables.md
PYTHONPATH=src python3 -m polygrok.analysis

# 3. Regenerate all 6 publication figures (300-DPI Agg Matplotlib) from verified manifests
PYTHONPATH=src python3 scripts/generate_paper_figures.py

# 4. Run individual portable GPU bursts (override output dir via POLYGROK_OUT_DIR if desired)
PYTHONPATH=src python3 scripts/bursts/b01_killgate_xor_mem.py
```

*(Optional continuation scripts `scripts/bursts/b04b_ssb_seedswap_wd.py` and `scripts/bursts/b10c_llm_crowd_pythia160m.py` are supplied for future runs.)*

---

## Repository Layout

- `src/polygrok/`: Core task substrates (`tasks.py`); 2-block residual MLP and 1L/2L Transformer models (`models.py`); spectral, SLT-LLC, and Fisher-Gram DDS and SSB metrics (`metrics.py`); equilibrium trainers (`trainers.py`); aggregation and analysis (`analysis.py`); SHA-256 and privacy manifest signing (`manifest.py`); and the `LLM-CROWD` LoRA harness (`llm_crowd.py`).
- `tests/`: Local CPU automated tests covering 1-factorization and cyclic difference-triple packings, rank-1 collapse elimination, equilibrium tracking, and statistical estimators.
- `configs/`: Deterministic burst setups (`configs/bursts.yaml`).
- `scripts/`: Individual GPU burst runner scripts (`scripts/bursts/b01_*.py`–`b11_*.py`) and paper figure generation (`scripts/generate_paper_figures.py`).
- `results/manifests/`: 16 SHA-256 verified experimental manifests and `SUMMARY_aggregate.json`.
- `paper/`: Full paper ([paper/polygrok.md](paper/polygrok.md)), reference list ([paper/references.bib](paper/references.bib)), and figures (`paper/figures/`).

## AI Involvement & Transparency Disclosure

This repository and paper were developed with **heavy AI involvement** across idea generation, literature analysis, experimental design, code development, remote GPU management, statistical verification, figure generation, adversarial auditing, and writing and editing. The work was directed, supervised, and approved for release by the human author. All quantitative claims come from executed code and SHA-256 verified manifests in `results/manifests/`.

## License

MIT (see [LICENSE](LICENSE)).
