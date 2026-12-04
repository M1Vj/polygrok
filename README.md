# POLYGROK

**Algorithmic Superposition Walls, Welch-Frame Rank-Complexity Inversion, and Memory-Crowding Phase Boundaries in Gradient-Trained Neural Networks and LLMs**

> Research codebase, reproducible experiment harness, SHA-256 verified result manifests, publication figures, and manuscript for POLYGROK v1.1.

## Quick Overview

POLYGROK investigates four coupled phenomena when a gradient-trained neural network of residual width $d$ is forced to simultaneously grok $K$ strictly symmetry-identical, mutually $L^2$-orthogonal nonlinear algorithms (zero trainable task-embedding parameters):

1. **Law 1 — Polynomial Algorithmic Superposition Wall & Memory Gap:** Critical algorithmic capacity $K_c(d) = c_{\text{alg}} d^{\nu_{\text{alg}}}$ vs. matched-architecture random key-value memorization capacity $M_c(d) = c_{\text{mem}} d^{\nu_{\text{mem}}}$.
2. **Law 2 — Critical Slowing Down:** Divergence of grokking time $t_{\text{grok}}(K, d) = t_0(d)(1 - K / K_c^{\text{dyn}}(d))^{-\gamma}$ approaching the wall.
3. **Law 3 — Welch-Frame Rank-Complexity Sign Inversion:** Static weight participation ratio $\Delta \mathrm{PR}$ and effective rank $\Delta r_{\text{eff}}$ flip from compression ($\Pi < 1$) to isotropic Welch-frame expansion ($\Pi > 1$) at both transient $t_{\text{grok}}$ and converged equilibrium $t_{\text{eq}}$ (with and without LayerNorm), even as singular Bayesian complexity ($\hat{\lambda}_{\text{LLC}}$, $\widehat{\mathrm{DDS}}$) and task-conditioned activation rank drop.
4. **Law 4 — Spontaneous Symmetry Breaking & Coupled Algorithm-Memory Crowding:** Winner-take-all bifurcation among symmetry-identical tasks near $K_c(d)$, a coupled crowding frontier $K_c(d, M)$, and fixed-$r_{\text{LoRA}}$ crowding + LoRA $\Delta W$ Welch flattening across open-weight LLMs (`SmolLM2-135M`, `pythia-70m`, `pythia-160m`, `Qwen2.5-0.5B`).

## Repository Layout

- `src/polygrok/` — Core substrates, 2-block residual MLP, 1L/2L Transformers, sparse circuits, spectral & SLT/DDS metrics, and `LLM-CROWD` LoRA harness
- `tests/` — Local CPU unit tests verifying combinatorial regular graphs, rank-1 collapse prevention, converged-equilibrium tracking, and statistical estimators
- `configs/` — Deterministic burst configurations (`B01`–`B11`)
- `scripts/` — Colab burst runners, analysis pipelines, and paper figure generation
- `results/manifests/` — SHA-256 verified experimental manifests
- `paper/polygrok.md` — Complete research manuscript

## License

MIT — see [LICENSE](LICENSE).
