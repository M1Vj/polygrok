# POLYGROK

**Algorithmic Superposition Walls, Welch-Frame Rank–Complexity Decoupling, and Re-Entrant Memory-Crowding Phase Boundaries in Gradient-Trained Neural Networks and LLMs**

> Reproducible research codebase, **16 SHA-256 verified experimental manifests (1,047 total runs)**, publication figures, and complete manuscript for **POLYGROK v1.1**.

[![Manifests](https://img.shields.io/badge/SHA--256%20Manifests-16%20%2F%2016%20PASS-brightgreen)](#sha-256-verified-manifest-registry)
[![Burst Coverage](https://img.shields.io/badge/Burst%20Coverage-12%20%2F%2012%20%28100%25%29-brightgreen)](#sha-256-verified-manifest-registry)
[![Total Runs](https://img.shields.io/badge/Verified%20Runs-1%2C047-blue)](#executive-summary-of-verified-results)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Executive Summary of Verified Results

POLYGROK v1.1 tests four pre-registered quantitative laws when gradient-trained networks (zero trainable task-embedding parameters; strictly $L^2$-orthogonal Walsh–Fourier circuits and permuted modular groups) are pushed to their algorithmic superposition and factual-memory crowding limits across **1,047 verified GPU runs**:

| Law / Substrate | Verified Outcome | Key Quantitative Evidence (`SUMMARY_aggregate.json`) |
|---|---|---|
| **Law 1 — `TASK-XOR-K` (7 widths $d \in [32, 256]$)** | **Regime 1A Confirmed** (super-linear, sub-quadratic) | $\hat{\nu}_{\text{alg}} = \mathbf{1.316}$ ($[1.053, 1.576]$, $R^2 = 0.980$ at $\mathrm{val} \ge 0.90$); $\mathbf{1.254}$ ($[1.098, 1.525]$, $R^2 = 0.979$ at $0.75$ midpoint) — strictly $> 1.0$ and strictly $< P(d) \propto d^{1.922}$. Strict $\ge 0.95$: $1.199$ ($R^2 = 0.839$, reflecting a clean 1-factorization matching-boundary dip at $K = D/2 = 48\text{–}64$). |
| **Law 1 — `MEM-M` (`B07`)** | **Confirmed ($d \le 96$)**; budget-censored at $d \ge 128$ | Uncensored low-WD ($\lambda=0.01$, $d \in \{32,48,64,96\}$): **$1.37\text{–}1.90$ bits/param**, $\hat{\nu}_{\text{mem}} = \mathbf{1.539}$ ($R^2 = 0.983$); raw 6-width $1.167$; matched-WD ($\lambda=0.30$): $M_c = \{21.4\text{k}, 48.9\text{k}, 59.2\text{k}\}$, $\hat{\nu} = 0.957$. |
| **Law 1 — `SPARSE-CIRCUIT-K` (`B05`, $s=4$)** | **Confirmed** (grid-censored lower bound) | Solves up to **$9.9\times$ width $d$** ($K_c = 48.5, 146.2, \ge 289.1, \ge 476.2, \ge 342.4$ for $d=16..64$); fitted $\hat{\nu}_{\text{sim}} = \mathbf{1.490}$ ($R^2 = 0.815$). |
| **Law 1 — `TASK-PARITY-K` (deg-3) & `GROUP-K` 2L** | **Honest Falsifications / Negatives** | Deg-3 parity (`B03a`, $d=32$): $0/18$ grokked (chance $0.502$). `GROUP-K` ($p=53$, `B02+B06+B06b`): 2-Layer does *not* beat 1-Layer ($\hat{\nu}^{(2\text{L})} = 0.000$ vs. $\hat{\nu}^{(1\text{L})} = 0.567$, $\Delta\hat{\nu}_{\text{depth}} = -0.567$; Layer-1 shared-adder patching match $0.018$ vs. chance $1/53 = 0.019$). |
| **Law 2 — Critical Slowing Down (`B04`, $d=32$)** | **Confirmed** ($152\text{k}$-step horizon) | $t_{\text{grok}}$ diverges $2.0\text{k} \to 58.3\text{k}$ ($K=22$) $\to 91.0\text{k}$ ($K=24, 1/3$) $\to \infty$ ($K \ge 26$); $\hat{\gamma} = \mathbf{1.842}$, $R^2_{\log} = \mathbf{0.950}$, $\Delta\mathrm{AIC} = \mathbf{+2.84}$ vs. Exp, $K_c^{\text{dyn}} = 26.61$ matches same-horizon logistic $23.92$ within **$11.3\%$** ($\le 15\%$ bar). |
| **Law 3 — Welch Saturation & Complexity Collapse (`B09`)** | **Refined** (MP overshoot falsified; decoupling confirmed) | Strict $\Delta_{\text{eq}}\mathrm{PR} > +0.05d$ above $t_{\text{mem}}$ is **falsified** ($t_{\text{mem}}$ starts near MP bulk $\mathrm{PR}_{\text{mem}}/d \approx 0.78\text{–}0.81$). Converged $\mathrm{PR}_{\text{eq}}(W_{\text{in}}^{(1)})$ & $\mathrm{PR}_{\text{eq}}(W_{\text{out}}^{(1)})$ expand linearly in $K$ in both LN and No-LN while Fisher-Gram $\widehat{\mathrm{DDS}}_{\text{active}}$ drops in $14/15$ runs ($2.0\times\text{–}6.1\times$ at high $K$, `fisher_trace` down up to $5{,}958\times$) and No-LN SGLD-LLC drops **$-18\%$ to $-72\%$** across all $K$ (LN SGLD-LLC inflates at low $K$, validating Li 2026's scale-invariance curvature effect). Controls: shared-basis $15/15$ grok up to $K=160$ ($\Delta_{\text{eq}}\mathrm{PR} = -44.37$); random spectrum $15/15$ chance ($0.488$); $80\%$-SVD retains **$0.989$** at $K=1$ vs. collapses to **$0.595$** for $K \ge 2$. |
| **Law 4a — Spontaneous Symmetry Breaking (`B01`, `B03`, `B08`)** | **Confirmed** (bimodality; seed-swap Jaccard deferred) | Sharp winner-take-all bifurcation near/above $K_c(d)$: $G_{\text{SSB}} = 0.121\text{–}0.188$, Hartigan dip $p = 0.0025\text{–}0.0050$ (e.g., `B01` winners/mid/losers $24/0/12$, $45/2/25$, $88/3/37$; `B03b` $d=192, K=256$: $G=0.132, p=0.0025$). |
| **Law 4b — Coupled Algorithm–Memory Crowding (`B08`, $d=64$)** | **Unexpected Discovery: Re-Entrant Crowding** | Sub-threshold active memorization ($M \le 49{,}152 \approx M_c(64)$) triggers a **$64.8\%$ antagonistic collapse** ($K_c: 34.0 \to 12.0$, $\hat{\beta}_K = 3.387, \hat{\beta}_M = 0.150, R^2 = 0.647$); above $M_c$ ($M \ge 81{,}920$, `mem_acc` drops $0.786 \to 0.563$), unmemorizable KV pairs release subspace and $K_c$ **rebounds $+83.5\%$** ($12.0 \to 22.0$), falsifying naive monotonic crowding. |
| **Substrate D — `LLM-CROWD` (`B10`, `B10b`, `B11`, 104 LoRA runs)** | **Confirmed across 3 Open-Weight LLMs** (`pythia-160m` deferred) | `pythia-70m` ($64$ runs) replicates re-entrant crowding ($1.000 \to 0.672 \to 0.969$ at $r=4, K=1$) & $+27\%\text{–}138\%$ LoRA $\mathrm{PR}/r$ flattening; `SmolLM2-135M` ($27$ runs) shows $\mathrm{PR}/r$ flattening ($0.348 \to 0.378$) with $1.01\times$ base PPL at $M=0$; `Qwen2.5-0.5B` ($13$ runs, $r=8$) shows matched-$K$ crowding drops of **$-16.2\text{ pp}$** ($K=8$) and **$-15.1\text{ pp}$** ($K=16$), strict monotonic $\mathrm{PR}/r$ flattening ($0.2886 \to 0.3387$, deepening to $0.4037$ at $M=128$), WikiText-2 PPL $22.66 \to 39.06$, and GSM8K answer NLL $1.401 \to 2.120$. |

---

## Publication Figures & Manuscript

- **Complete Research Manuscript:** [paper/polygrok.md](paper/polygrok.md) · **Bibliography (47 verified citations):** [paper/references.bib](paper/references.bib)
- **Aggregated Summary Tables:** [results/summary_tables.md](results/summary_tables.md) · [results/manifests/SUMMARY_aggregate.json](results/manifests/SUMMARY_aggregate.json)
- **Publication Figures (`paper/figures/`):**
  1. [Figure 1 — Scaling Walls (`TASK-XOR-K`, `SPARSE-CIRCUIT-K`, `MEM-M`)](paper/figures/fig1_scaling_walls.png)
  2. [Figure 2 — Critical Slowing Down (`B04`, 152k-Step Horizon)](paper/figures/fig2_critical_slowing_down.png)
  3. [Figure 3 — Welch Saturation, Fisher-Gram DDS & LN/No-LN SGLD-LLC Decoupling](paper/figures/fig3_welch_rank_complexity_inversion.png)
  4. [Figure 4 — Spontaneous Symmetry Breaking, Causal Controls & `GROUP-K` 1L vs. 2L Mediation](paper/figures/fig4_ssb_and_controls.png)
  5. [Figure 5 — Coupled Algorithm–Memory Re-Entrant Crowding Phase Boundary (`B08`)](paper/figures/fig5_coupled_crowding_frontier.png)
  6. [Figure 6 — `LLM-CROWD` Fixed-$r_{\text{LoRA}}$ Crowding & LoRA $\Delta W$ Welch Flattening (`B10`–`B11`)](paper/figures/fig6_llm_crowd_lora.png)

---

## SHA-256 Verified Manifest Registry

All 16 burst manifests and the aggregate summary pass strict payload SHA-256 integrity and privacy scanning (`src/polygrok/manifest.py`):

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
| `SUMMARY` | `results/manifests/SUMMARY_aggregate.json` | **1,047 total** | `ef5f6a515287647b` | PASS |

---

## Reproduction Commands

```bash
# 1. Verify unit tests (combinatorial regular graphs, rank-1 collapse prevention, metrics, manifest integrity)
pytest -q

# 2. Re-verify SHA-256 integrity and re-aggregate all manifests into SUMMARY_aggregate.json + summary_tables.md
PYTHONPATH=src python3 -m polygrok.analysis

# 3. Regenerate all 6 publication figures (300-DPI Agg Matplotlib) from verified manifests
PYTHONPATH=src python3 scripts/generate_paper_figures.py

# 4. Run individual GPU bursts (e.g., on Colab A100/H100/L4)
PYTHONPATH=src python3 scripts/bursts/b01_killgate_xor_mem.py
```

---

## Repository Layout

- `src/polygrok/` — Core substrates (`tasks.py`), 2-block residual MLP & 1L/2L Transformers (`models.py`), spectral / SLT-LLC / Fisher-Gram DDS / SSB metrics (`metrics.py`), equilibrium trainers (`trainers.py`), aggregation (`analysis.py`), SHA-256 + privacy manifest signing (`manifest.py`), and `LLM-CROWD` LoRA harness (`llm_crowd.py`)
- `tests/` — Local CPU unit tests verifying 1-factorization & cyclic difference-triple packings, rank-1 collapse elimination, equilibrium tracking, and statistical estimators
- `configs/` — Deterministic burst configurations (`configs/bursts.yaml`)
- `scripts/` — Atomic GPU burst runners (`scripts/bursts/b01_*.py`–`b11_*.py`) and publication figure generation (`scripts/generate_paper_figures.py`)
- `results/manifests/` — 16 SHA-256 verified experimental manifests + `SUMMARY_aggregate.json`
- `paper/` — Complete manuscript ([paper/polygrok.md](paper/polygrok.md)), bibliography ([paper/references.bib](paper/references.bib)), and figures (`paper/figures/`)

## License

MIT — see [LICENSE](LICENSE).
