# POLYGROK v1.1 — Aggregated Results & Summary Tables

**Burst Coverage:** 12 / 12 (100.0%) — Present: `B01, B02, B03a, B03b, B04, B05, B06, B07, B08, B09, B10, B11` | Missing: `none`

## Manifest SHA-256 Verification

| File | Burst Key | Burst ID | SHA-256 (prefix) | Status |
|---|---|---|---|---|
| `B01_killgate_xor_mem.json` | `B01` | `B01_KillGate_TaskXOR_Pilot` | `33ecd890cd52c697` | PASS |
| `B02_killgate_group_sparse.json` | `B02` | `B02_KillGate_Group1L2L_SparseXOR` | `f6e80e444446e4e6` | PASS |
| `B03a_taskxor_maingrid_d32_128.json` | `B03a` | `B03a_TaskXOR_MainGrid_d32_128` | `f52df11f44c47d3a` | PASS |
| `B03b_taskxor_maingrid_d192_256.json` | `B03b` | `B03b_TaskXOR_MainGrid_d192_256` | `81d4145b0500e533` | PASS |
| `B03c_taskxor_maingrid_d256.json` | `B03c` | `B03c_TaskXOR_MainGrid_d256` | `ed8e5fc99f2a9369` | PASS |
| `B03d_taskxor_maingrid_d96_128.json` | `B03d` | `B03d_TaskXOR_MainGrid_d96_128` | `2d59eb88b40742fe` | PASS |
| `B04_extended_wd_noln_controls.json` | `B04` | `B04_TaskXOR_ExtendedHorizon_WD` | `ae41f8b75e36f5db` | PASS |
| `B05_sparse_circuit_adlershavit.json` | `B05` | `B05_SparseCircuit_AdlerShavit` | `902debf5cecb22d1` | PASS |
| `B06_group_k_1l_vs_2l_mediation.json` | `B06` | `B06_GroupK_1L_vs_2L_Mediation` | `7b7b4df77ddb733d` | PASS |
| `B06b_group_k_2l_mediation.json` | `B06b` | `B06b_GroupK_2L_Mediation` | `70c96b5fb8bc728f` | PASS |
| `B07_mem_m_matched_capacity.json` | `B07` | `B07_MemM_MatchedCapacity` | `7caeadaa65f31745` | PASS |
| `B08_algomem_crowding_grid.json` | `B08` | `B08_AlgoMem_Crowding_Grid` | `289c0f28035db67a` | PASS |
| `B09_slt_llc_dds_controls.json` | `B09` | `B09_SLT_LLC_and_DDS_Suite` | `c13d7d73c292f958` | PASS |
| `B10_llm_crowd_smol_pythia.json` | `B10` | `B10_LLM_Crowd_Smol_Pythia` | `e5936d2545ce0fb0` | PASS |
| `B10b_llm_crowd_smol_pythia160m.json` | `B10b` | `B10b_LLM_Crowd_Smol_Pythia160M` | `2a03602683c07d4f` | PASS |
| `B11_llm_crowd_qwen05b_controls.json` | `B11` | `B11_LLM_Crowd_Qwen05B_Controls` | `36ae339275bb2cb4` | PASS |
| `SUMMARY_aggregate.json` | `SUMMARY` | `SUMMARY_aggregate` | `ef5f6a515287647b` | PASS |

## Law 1 — Algorithmic Superposition vs. Memorization Scaling Walls

| Substrate / Regime | Source | Exponent $\nu$ | 95% Bootstrap CI | $R^2$ | Gap $\Delta\nu$ (95% CI) |
|---|---|---:|---|---:|---|
| TASK-XOR-K (deg-2, strict $\ge 0.95$) | `B03a+B03b+B03c+B03d` | 1.199 | [0.433, 1.820] | 0.839 | — |
| TASK-XOR-K (deg-2, $\ge 0.90$) | `B03a+B03b+B03c+B03d` | 1.316 | [1.053, 1.576] | 0.980 | — |
| TASK-XOR-K (deg-2, $0.75$ midpoint) | `B03a+B03b+B03c+B03d` | 1.254 | [1.098, 1.525] | 0.979 | — |
| MEM-M (low-WD, uncensored $d\le 96$) | `B07` | 1.539 | [0.767, 1.920] | 0.983 | +0.341 [-0.587, 1.149] |
| MEM-M (low-WD, all widths) | `B07` | 1.167 | [0.783, 1.561] | 0.927 | -0.031 [-0.836, 0.877] |
| MEM-M (matched-WD) | `B07` | 0.957 | [0.471, 1.195] | 0.962 | -0.242 [-1.080, 0.600] |
| SPARSE-CIRCUIT-K ($\nu_{sim}$, s=4) | `B05` | 1.490 | [0.244, 2.604] | 0.815 | — |
| GROUP-K (1-Layer) | `B06+B06b+B02` | 0.567 | [-0.000, 2.409] | 0.685 | — |
| GROUP-K (2-Layer) | `B06+B06b+B02` | 0.000 | [-0.000, 0.000] | 0.611 | -0.567 [-2.409, 0.000] |

**GROUP-K 2L Layer-1 Activation-Patching Mediation** ($n=16$): Task-0 match = 0.017, Task-1 match = 0.059, Shared-Adder conjugated match = 0.018.

## Law 2 — Critical Slowing Down & Dynamical Wall Agreement

| Width $d$ | $K_{c,\mathrm{dyn}}$ | Logistic $K_c$ | $|K_{c,\mathrm{dyn}} - K_c|/K_c$ | Exponent $\gamma$ | $\Delta\mathrm{AIC}$ vs. Exp | $R^2_{\log}$ |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 26.61 | 23.92 | 0.113 | 1.842 | +2.84 | 0.950 |

## Law 3 — Welch-Frame Rank-Complexity Inversion (Transient $t_{\mathrm{grok}}$ & Converged $t_{\mathrm{eq}}$)

| Norm Mode | Matrix | Low-$\Pi$ $\Delta\mathrm{PR}_{\mathrm{grok}}$ | High-$\Pi$ $\Delta\mathrm{PR}_{\mathrm{grok}}$ | Low-$\Pi$ $\Delta\mathrm{PR}_{\mathrm{eq}}$ | High-$\Pi$ $\Delta\mathrm{PR}_{\mathrm{eq}}$ | Crossover $\Pi^*_{\mathrm{eq}}$ | Inverted ($t_{\mathrm{eq}}$)? |
|---|---|---:|---:|---:|---:|---:|---|
| LayerNorm | `W_in_1` | -69.01 | -39.79 | -85.04 | -55.57 | — | NO |
| LayerNorm | `W_out_1` | -24.94 | -20.41 | -31.38 | -33.57 | — | NO |
| LayerNorm | `W_in_2` | -73.23 | -18.22 | -83.16 | -32.99 | 1.431 | NO |
| No-LayerNorm | `W_in_1` | -25.57 | — | -35.12 | — | — | NO |
| No-LayerNorm | `W_out_1` | -20.18 | — | -22.25 | — | — | NO |
| No-LayerNorm | `W_in_2` | -29.91 | — | -36.50 | — | — | NO |

**SLT-LLC / Fisher-Gram DDS / Conditional Activation Rank Decoupling** (`B09`): 0 / 0 superposition runs show simultaneous $\Delta\mathrm{PR}_{\mathrm{eq}}(W_{in,1})>0$ with $\Delta\lambda_{\mathrm{LLC}}<0$, $\Delta\mathrm{DDS}<0$, and $\Delta r_{\mathrm{eff}}(H|u_k)<0$.
**Negative Controls:** Clean val = 0.987, Norm-matched random spectrum = 0.488, SVD-80% low-$\Pi$ = 0.762 vs high-$\Pi$ = 0.599.
**Shared-Basis Positive Control:** At $K=160$, grok rate = 1.000, $\Delta\mathrm{PR}_{\mathrm{eq}}(W_{in,1})$ = -44.37.

## Law 4 — Spontaneous Symmetry Breaking, Coupled Crowding & LLM-CROWD


### 4b. Coupled TASK-XOR-K + MEM-M Crowding Frontier

| Width $d$ | $K_{c,0}$ | $M_{c,0}$ | $\beta_K$ | $\beta_M$ | $R^2$ |
|---:|---:|---:|---:|---:|---:|
| 64 | 34.0 | 48928 | 3.387 | 0.150 | 0.647 |

> **Re-Entrant Memory Crowding ($d=64$):** Sub-threshold active memorization ($M \le 49152$, mem acc = 0.922) drops $K_c$ by **64.8%** to 12.0; above $M_c$ ($M=81920$, mem acc = 0.786), $K_c$ **rebounds +83.5%** to 22.0.

### 4c. LLM-CROWD (Fixed-$r_{\mathrm{LoRA}}$ Crowding & $\Delta W$ Welch Flattening)

| Model | Runs | Base WikiText-2 PPL | Mean PPL Ratio | Mean Crowding Drop (max $K$) | Max $\Delta(\mathrm{PR}/r)$ |
|---|---:|---:|---:|---:|---:|
| `EleutherAI/pythia-70m` | 64 | 87.88 | 24.598 | -0.008 | +0.017 |
| `HuggingFaceTB/SmolLM2-135M` | 27 | 31.73 | 1.066 | -0.003 | +0.022 |
| `Qwen/Qwen2.5-0.5B` | 13 | 22.66 | 1.370 | 0.115 | +0.050 |
