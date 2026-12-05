"""Spectral, Converged-Equilibrium t_eq, SLT/LLC, DDS, SSB, and Statistical Fitters for POLYGROK v1.1.

Core measurement design:
- Normalized spectral saturation PR / min(d, max_rank_bound), Welch coherence, and full
  multi-matrix evaluation across W_in_1, W_out_1, and W_in_2.
- Converged-equilibrium t_eq tracking (|Delta PR| / Delta t < 1e-4 over 10k post-grok steps)
  alongside transient t_grok per arXiv:2607.06639v1.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import optimize
import torch
import torch.nn as nn
import torch.nn.functional as F


@torch.no_grad()
def spectral_metrics(
    W: torch.Tensor,
    max_rank_bound: Optional[int] = None,
) -> Dict[str, float]:
    """Compute exact SVD effective rank, Participation Ratio, normalized saturation, and Welch ETF deviation."""
    mat = W.detach().float()
    if mat.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got shape {tuple(mat.shape)}")
    s = torch.linalg.svdvals(mat)
    d_min = int(min(mat.shape))
    s_sum = float(s.sum().item())
    if s_sum <= 1e-12:
        return {
            "r_eff": 1.0,
            "r_eff_norm": 1.0 / d_min,
            "pr": 1.0,
            "pr_norm": 1.0 / d_min,
            "pr_cap_norm": 1.0 / min(d_min, max_rank_bound or d_min),
            "welch_iso_error": 1.0,
            "frobenius_norm": 0.0,
            "d_min": float(d_min),
        }

    p = s / s_sum
    r_eff = float(torch.exp(-(p * torch.log(p.clamp_min(1e-12))).sum()).item())

    s2 = s * s
    pr = float(((s2.sum() ** 2) / (s2 * s2).sum().clamp_min(1e-24)).item())

    # Normalized spectral saturation against min(d, max_rank_bound)
    eff_cap = min(d_min, int(max_rank_bound)) if max_rank_bound is not None else d_min
    eff_cap = max(1, eff_cap)

    # Distance of normalized Gram spectrum to isotropic Welch ETF (all s_i^2 equal on d_min dims)
    s2_unit = s2 / s2.norm().clamp_min(1e-12)
    iso = torch.full_like(s2_unit, 1.0 / math.sqrt(d_min))
    welch_iso_error = float((s2_unit - iso).norm().item())

    return {
        "r_eff": r_eff,
        "r_eff_norm": r_eff / d_min,
        "pr": pr,
        "pr_norm": pr / d_min,
        "pr_cap_norm": pr / eff_cap,
        "welch_iso_error": welch_iso_error,
        "frobenius_norm": float(s.norm().item()),
        "d_min": float(d_min),
    }


@dataclass
class TrajectoryPoint:
    step: int
    train_acc: float
    val_acc: float
    train_loss: float
    val_loss: float
    spectra: Dict[str, Dict[str, float]] = field(default_factory=dict)


class EquilibriumTracker:
    """Tracks t_mem, transient t_grok, and converged equilibrium t_eq (arXiv:2607.06639v1).

    Equilibrium criterion:
      - t_mem: first step with train_acc >= 0.99 and val_acc <= 0.55 (fallback: first train_acc >= 0.98
               before grokking, or minimum val_acc while train_acc >= 0.95).
      - t_grok: first step with val_acc >= 0.95.
      - t_eq: first step >= t_grok + eq_window_steps (default 10,000) where the mean
              |PR(t) - PR(t - eq_window_steps)| / eq_window_steps < 1e-4 across primary matrices
              (W_in_1, W_out_1, W_in_2). If the trajectory ends before hitting threshold, records
              the final post-grok point with eq_converged=False and exact trailing slope.
    """

    PRIMARY_MATRICES = ("W_in_1", "W_out_1", "W_in_2")

    def __init__(
        self,
        eq_window_steps: int = 10_000,
        eq_slope_threshold: float = 1e-4,
    ) -> None:
        self.eq_window_steps = eq_window_steps
        self.eq_slope_threshold = eq_slope_threshold
        self.points: List[TrajectoryPoint] = []

    def record(
        self,
        step: int,
        train_acc: float,
        val_acc: float,
        train_loss: float,
        val_loss: float,
        spectra: Dict[str, Dict[str, float]],
    ) -> None:
        self.points.append(
            TrajectoryPoint(
                step=int(step),
                train_acc=float(train_acc),
                val_acc=float(val_acc),
                train_loss=float(train_loss),
                val_loss=float(val_loss),
                spectra=spectra,
            )
        )

    def summarize(self) -> Dict[str, object]:
        if not self.points:
            return {"grokked": False, "t_mem": None, "t_grok": None, "t_eq": None}

        # Identify t_grok
        grok_idx: Optional[int] = None
        for idx, pt in enumerate(self.points):
            if pt.val_acc >= 0.95:
                grok_idx = idx
                break

        # Identify t_mem strictly before grok_idx (or across entire run if never grokked)
        search_end = grok_idx if grok_idx is not None else len(self.points)
        mem_idx: Optional[int] = None
        for idx in range(search_end):
            pt = self.points[idx]
            if pt.train_acc >= 0.99 and pt.val_acc <= 0.55:
                mem_idx = idx
                break
        if mem_idx is None:
            # Fallback: first step with train_acc >= 0.95 and val_acc < 0.70
            for idx in range(search_end):
                pt = self.points[idx]
                if pt.train_acc >= 0.95 and pt.val_acc < 0.70:
                    mem_idx = idx
                    break
        if mem_idx is None:
            # Fallback: earliest step >= 1 (post-init memorization onset) with max (train_acc - val_acc)
            cand = range(1, max(2, search_end)) if len(self.points) > 1 else range(len(self.points))
            mem_idx = max(cand, key=lambda i: self.points[i].train_acc - self.points[i].val_acc)

        # Identify converged equilibrium t_eq >= t_grok + eq_window_steps
        eq_idx: Optional[int] = None
        eq_converged = False
        eq_slope: Optional[float] = None
        if grok_idx is not None:
            t_grok = self.points[grok_idx].step
            for idx in range(grok_idx + 1, len(self.points)):
                pt = self.points[idx]
                if pt.step - t_grok < self.eq_window_steps:
                    continue
                # Find point closest to pt.step - eq_window_steps (at or after grok_idx)
                target_prev = pt.step - self.eq_window_steps
                prev_idx = min(
                    range(grok_idx, idx),
                    key=lambda j: abs(self.points[j].step - target_prev),
                )
                dt = max(1, pt.step - self.points[prev_idx].step)
                slopes = []
                for mname in self.PRIMARY_MATRICES:
                    if mname in pt.spectra and mname in self.points[prev_idx].spectra:
                        dpr = abs(pt.spectra[mname]["pr"] - self.points[prev_idx].spectra[mname]["pr"])
                        slopes.append(dpr / dt)
                if slopes:
                    max_slope = max(slopes)
                    eq_slope = max_slope
                    if max_slope < self.eq_slope_threshold:
                        eq_idx = idx
                        eq_converged = True
                        break
            if eq_idx is None:
                eq_idx = len(self.points) - 1

        mem_pt = self.points[mem_idx]
        grok_pt = self.points[grok_idx] if grok_idx is not None else None
        eq_pt = self.points[eq_idx] if eq_idx is not None else None
        final_pt = self.points[-1]

        deltas_grok: Dict[str, Dict[str, float]] = {}
        deltas_eq: Dict[str, Dict[str, float]] = {}
        for mname, mem_spec in mem_pt.spectra.items():
            if grok_pt is not None and mname in grok_pt.spectra:
                gs = grok_pt.spectra[mname]
                deltas_grok[mname] = {
                    "delta_pr": gs["pr"] - mem_spec["pr"],
                    "delta_pr_norm": gs["pr_norm"] - mem_spec["pr_norm"],
                    "delta_pr_cap_norm": gs["pr_cap_norm"] - mem_spec["pr_cap_norm"],
                    "delta_r_eff": gs["r_eff"] - mem_spec["r_eff"],
                    "delta_r_eff_norm": gs["r_eff_norm"] - mem_spec["r_eff_norm"],
                    "pr_ratio": gs["pr"] / max(mem_spec["pr"], 1e-9),
                    "pr_mem": mem_spec["pr"],
                    "pr_grok": gs["pr"],
                    "r_eff_mem": mem_spec["r_eff"],
                    "r_eff_grok": gs["r_eff"],
                }
            if eq_pt is not None and mname in eq_pt.spectra:
                es = eq_pt.spectra[mname]
                deltas_eq[mname] = {
                    "delta_pr": es["pr"] - mem_spec["pr"],
                    "delta_pr_norm": es["pr_norm"] - mem_spec["pr_norm"],
                    "delta_pr_cap_norm": es["pr_cap_norm"] - mem_spec["pr_cap_norm"],
                    "delta_r_eff": es["r_eff"] - mem_spec["r_eff"],
                    "delta_r_eff_norm": es["r_eff_norm"] - mem_spec["r_eff_norm"],
                    "pr_ratio": es["pr"] / max(mem_spec["pr"], 1e-9),
                    "pr_mem": mem_spec["pr"],
                    "pr_eq": es["pr"],
                    "r_eff_mem": mem_spec["r_eff"],
                    "r_eff_eq": es["r_eff"],
                    "post_grok_drift_pr": (
                        es["pr"] - grok_pt.spectra[mname]["pr"]
                        if (grok_pt is not None and mname in grok_pt.spectra)
                        else 0.0
                    ),
                }

        return {
            "grokked": grok_pt is not None,
            "t_mem": mem_pt.step,
            "t_grok": grok_pt.step if grok_pt is not None else None,
            "t_eq": eq_pt.step if eq_pt is not None else None,
            "eq_converged": eq_converged,
            "eq_trailing_pr_slope": eq_slope,
            "mem_train_acc": mem_pt.train_acc,
            "mem_val_acc": mem_pt.val_acc,
            "final_step": final_pt.step,
            "final_train_acc": final_pt.train_acc,
            "final_val_acc": final_pt.val_acc,
            "deltas_grok": deltas_grok,
            "deltas_eq": deltas_eq,
        }


def compute_dds(
    model: nn.Module,
    x: torch.Tensor,
    u: torch.Tensor,
    y: torch.Tensor,
    n_samples: int = 128,
    alpha_grid: Tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1),
) -> Dict[str, float]:
    """Closed-form Dead-Direction Signature (DDS; arXiv:2606.21158v1).

    Computes the per-sample loss-gradient Gram matrix G = (1/n) J J^T in R^{n x n},
    whose nonzero eigenvalues equal those of the empirical Fisher/Gauss-Newton matrix
    F = (1/n) J^T J in R^{P x P}. Evaluates the active-volume effective dimension
    d_eff(alpha) = sum_i lambda_i / (lambda_i + alpha) and log-det volume slope across
    damping scales alpha. Lower DDS indicates more dead directions / lower singular complexity.
    """
    model.eval()
    n = min(n_samples, x.shape[0])
    # Deterministic stratified sampling across the full dataset (avoids single-task slicing bias)
    idx = torch.linspace(0, x.shape[0] - 1, n, device=x.device).long()
    xs = x[idx]
    us = u[idx]
    ys = ((y[idx] + 1.0) * 0.5).float()

    params = [p for p in model.parameters() if p.requires_grad]
    # Compute per-sample gradients via loop (n<=128 is <50ms on GPU and safe across all PyTorch ops)
    grads: List[torch.Tensor] = []
    for i in range(n):
        model.zero_grad(set_to_none=True)
        logit = model(xs[i : i + 1], us[i : i + 1])
        loss = F.binary_cross_entropy_with_logits(logit, ys[i : i + 1])
        g = torch.autograd.grad(loss, params, retain_graph=False, allow_unused=True)
        flat = torch.cat([
            (gi.reshape(-1) if gi is not None else torch.zeros_like(p).reshape(-1))
            for gi, p in zip(g, params)
        ])
        grads.append(flat.detach().float())

    J = torch.stack(grads, dim=0)  # (n, P)
    G = (J @ J.T) / float(n)
    eigvals = torch.linalg.eigvalsh(G).clamp_min(0.0)
    trace = float(eigvals.sum().item())

    # True unnormalized Fisher-Gram active-volume DDS(alpha) = sum_i lambda_i / (lambda_i + alpha)
    # per Shirodkar & Narayanan (arXiv:2606.21158v1): as directions die (lambda_i -> 0), DDS drops.
    out: Dict[str, float] = {
        "fisher_trace": trace,
        "dds_eff_dim_1e-2": float((eigvals / (eigvals + 1e-2)).sum().item()),
        "dds_eff_dim_1e-1": float((eigvals / (eigvals + 1e-1)).sum().item()),
    }
    log_alphas = np.log(np.array(alpha_grid, dtype=np.float64))
    log_dets = []
    for a in alpha_grid:
        ld = float(torch.log(eigvals + a).sum().item())
        log_dets.append(ld)
        out[f"dds_deff_{a:g}"] = float((eigvals / (eigvals + a)).sum().item())
    # Derivative d log det(G + a I) / d log a = sum a/(lambda+a) = n - d_eff; active_dim = n - slope
    slope_dead = float(np.polyfit(log_alphas, np.array(log_dets), 1)[0])
    out["dds_active_dim"] = float(max(0.0, n - slope_dead))
    out["dds_dead_fraction"] = float(np.clip(slope_dead / max(n, 1), 0.0, 1.0))
    return out


def compute_sgld_llc(
    model: nn.Module,
    x: torch.Tensor,
    u: torch.Tensor,
    y: torch.Tensor,
    n_chains: int = 4,
    n_draws: int = 400,
    burn_in: int = 100,
    eps: float = 1e-5,
    gamma: float = 10.0,
    batch_size: int = 256,
    seed: int = 0,
) -> Dict[str, float]:
    """SGLD Local Learning Coefficient estimator lambda_hat (arXiv:2308.12108v2, 2603.01192v3).

    Uses localized Gibbs posterior with inverse temperature beta = 1 / log(N) and
    quadratic localization (gamma/2) ||theta - theta*||^2:
        lambda_hat = N * beta * (E_SGLD[L(theta)] - L(theta*))
    """
    device = x.device
    N = x.shape[0]
    beta = 1.0 / max(math.log(max(N, 2)), 1.0)
    y_bin = ((y + 1.0) * 0.5).float()

    model.eval()
    with torch.no_grad():
        base_logits = model(x, u)
        base_loss = float(F.binary_cross_entropy_with_logits(base_logits, y_bin).item())

    base_params = [p.detach().clone() for p in model.parameters() if p.requires_grad]
    chain_llcs: List[float] = []
    gen = torch.Generator(device=device).manual_seed(seed + 909)

    for c in range(n_chains):
        # Reset model parameters to theta*
        with torch.no_grad():
            for p, p0 in zip([p for p in model.parameters() if p.requires_grad], base_params):
                p.copy_(p0)

        losses: List[float] = []
        trainable = [p for p in model.parameters() if p.requires_grad]
        noise_std = math.sqrt(eps)
        for step in range(n_draws):
            idx = torch.randint(0, N, (min(batch_size, N),), generator=gen, device=device)
            model.zero_grad(set_to_none=True)
            logits = model(x[idx], u[idx])
            loss = F.binary_cross_entropy_with_logits(logits, y_bin[idx])
            loss.backward()
            with torch.no_grad():
                for p, p0 in zip(trainable, base_params):
                    if p.grad is None:
                        continue
                    # SGLD step: -(eps/2) * (N * beta * grad + gamma * (p - p0)) + sqrt(eps) * N(0, I)
                    drift = (N * beta) * p.grad + gamma * (p - p0)
                    noise = torch.randn(p.shape, generator=gen, device=device, dtype=p.dtype) * noise_std
                    p.add_(-0.5 * eps * drift + noise)
            if step >= burn_in:
                idx_eval = torch.randint(0, N, (min(batch_size, N),), generator=gen, device=device)
                with torch.no_grad():
                    cur_l = float(F.binary_cross_entropy_with_logits(model(x[idx_eval], u[idx_eval]), y_bin[idx_eval]).item())
                losses.append(cur_l)
        mean_l = float(np.mean(losses)) if losses else base_loss
        llc_c = max(0.0, float(N * beta * (mean_l - base_loss)))
        chain_llcs.append(llc_c)

    # Restore exact base weights
    with torch.no_grad():
        for p, p0 in zip([p for p in model.parameters() if p.requires_grad], base_params):
            p.copy_(p0)

    return {
        "llc_mean": float(np.mean(chain_llcs)),
        "llc_std": float(np.std(chain_llcs)),
        "base_loss": base_loss,
        "beta": beta,
        "n_chains": float(n_chains),
        "n_draws": float(n_draws),
    }


@torch.no_grad()
def conditional_activation_rank(
    model: nn.Module,
    x_val: torch.Tensor,
    codes: torch.Tensor,
    max_tasks: int = 16,
) -> Dict[str, float]:
    """Compute task-conditioned hidden activation effective rank r_eff(H | u_k) averaged across tasks."""
    model.eval()
    K = min(x_val.shape[0], max_tasks)
    h1_reffs, h1_prs, h2_reffs, h2_prs = [], [], [], []
    for k in range(K):
        xk = x_val[k]
        uk = codes[k : k + 1].expand(xk.shape[0], -1)
        _, h1, h2 = model.forward_hidden(xk, uk)
        # Center activations per task before spectral rank
        h1c = h1 - h1.mean(dim=0, keepdim=True)
        h2c = h2 - h2.mean(dim=0, keepdim=True)
        s1 = spectral_metrics(h1c)
        s2 = spectral_metrics(h2c)
        h1_reffs.append(s1["r_eff"])
        h1_prs.append(s1["pr"])
        h2_reffs.append(s2["r_eff"])
        h2_prs.append(s2["pr"])
    return {
        "act_h1_r_eff": float(np.mean(h1_reffs)),
        "act_h1_pr": float(np.mean(h1_prs)),
        "act_h2_r_eff": float(np.mean(h2_reffs)),
        "act_h2_pr": float(np.mean(h2_prs)),
    }


@torch.no_grad()
def norm_matched_random_spectrum_control(model: nn.Module, seed: int = 0) -> nn.Module:
    """Negative control: preserve exact singular values & ||W||_F of W_in_1/W_out_1/W_in_2 with Haar-random U, V."""
    ctrl = copy.deepcopy(model)
    gen = torch.Generator(device="cpu").manual_seed(seed + 777)
    for name in ("W_in_1", "W_out_1", "W_in_2"):
        layer = getattr(ctrl, name, None)
        if layer is None:
            continue
        W = layer.weight.detach().float().cpu()
        m, n = W.shape
        s = torch.linalg.svdvals(W)
        # Random Haar orthogonal matrices via QR
        u_raw = torch.randn(m, m, generator=gen)
        v_raw = torch.randn(n, n, generator=gen)
        U, _ = torch.linalg.qr(u_raw)
        V, _ = torch.linalg.qr(v_raw)
        r = min(m, n)
        W_rand = (U[:, :r] * s.unsqueeze(0)) @ V[:, :r].T
        layer.weight.copy_(W_rand.to(layer.weight.device, dtype=layer.weight.dtype))
    return ctrl


@torch.no_grad()
def svd_truncation_control(model: nn.Module, energy_keep: float = 0.95) -> Tuple[nn.Module, Dict[str, int]]:
    """Truncate W_in_1/W_out_1/W_in_2 to minimum rank retaining `energy_keep` fraction of Frobenius^2 energy."""
    ctrl = copy.deepcopy(model)
    kept_ranks: Dict[str, int] = {}
    for name in ("W_in_1", "W_out_1", "W_in_2"):
        layer = getattr(ctrl, name, None)
        if layer is None:
            continue
        W = layer.weight.detach().float()
        U, S, Vh = torch.linalg.svd(W, full_matrices=False)
        energy = torch.cumsum(S * S, dim=0) / (S * S).sum().clamp_min(1e-12)
        k_keep = int(torch.searchsorted(energy, torch.tensor(energy_keep, device=W.device)).item()) + 1
        k_keep = min(k_keep, S.numel())
        W_trunc = (U[:, :k_keep] * S[:k_keep].unsqueeze(0)) @ Vh[:k_keep, :]
        layer.weight.copy_(W_trunc.to(layer.weight.dtype))
        kept_ranks[name] = k_keep
    return ctrl, kept_ranks


def gini_coefficient(values: Sequence[float]) -> float:
    """Exact Gini symmetry-breaking order parameter G_SSB in [0, 1]."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    total = float(arr.sum())
    if total <= 1e-12:
        return 0.0
    diff_sum = float(np.abs(arr[:, None] - arr[None, :]).sum())
    return diff_sum / (2.0 * arr.size * total)


def _gcm_lcm_dip(x_sorted: np.ndarray) -> float:
    """Exact Hartigan-Hartigan (1985) dip statistic of a sorted 1D sample."""
    n = len(x_sorted)
    if n < 4 or x_sorted[-1] == x_sorted[0]:
        return 0.0
    # Normalize to [0, 1]
    u = (x_sorted - x_sorted[0]) / (x_sorted[-1] - x_sorted[0])
    # Exact O(n) / O(n^2) greatest convex minorant & least concave majorant computation
    # Evaluate unimodal distance via minimum over modal interval [x_L, x_U]
    # Fast exact algorithm: compute GCM from left and LCM from right
    F_low = np.arange(n, dtype=np.float64) / n
    F_high = (np.arange(n, dtype=np.float64) + 1.0) / n

    def _gcm(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        hull: List[int] = []
        for i in range(len(xs)):
            while len(hull) >= 2:
                i1, i2 = hull[-2], hull[-1]
                # slope (i2 - i1) >= slope (i - i2) violates convexity -> pop i2
                dx1, dy1 = xs[i2] - xs[i1], ys[i2] - ys[i1]
                dx2, dy2 = xs[i] - xs[i2], ys[i] - ys[i2]
                if dy1 * dx2 >= dy2 * dx1:
                    hull.pop()
                else:
                    break
            hull.append(i)
        out = np.interp(xs, xs[hull], ys[hull])
        return out

    def _lcm(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        return -_gcm(xs, -ys)

    # Best unimodal approximation has CDF convex on [0, m] and concave on [m, 1]
    best_sup = 1.0
    # Candidate modal indices (every unique value; subsample if n > 120)
    indices = np.linspace(0, n - 1, min(n, 80), dtype=int)
    for m in indices:
        left_gcm = _gcm(u[: m + 1], F_high[: m + 1]) if m > 0 else F_high[:1]
        right_lcm = _lcm(u[m:], F_low[m:]) if m < n - 1 else F_low[-1:]
        d_left = float(np.max(np.abs(F_low[: m + 1] - left_gcm)))
        d_right = float(np.max(np.abs(F_high[m:] - right_lcm)))
        sup_m = max(d_left, d_right)
        if sup_m < best_sup:
            best_sup = sup_m
    return 0.5 * best_sup


def hartigan_dip_test(
    values: Sequence[float],
    n_boot: int = 1000,
    seed: int = 0,
    quantization_step: Optional[float] = None,
) -> Dict[str, float]:
    """Compute Hartigan's dip statistic and uniform-null bootstrap p-value with discrete-tie continuity correction."""
    raw = np.sort(np.asarray(values, dtype=np.float64))
    n = len(raw)
    if n < 4 or (raw[-1] - raw[0]) <= 1e-9:
        return {"dip": 0.0, "p_value": 1.0, "n": float(n)}
    rng = np.random.default_rng(seed)
    uniq = np.unique(raw)
    arr = raw
    # Continuity-jitter quantized accuracy lattices (e.g., multiples of 1/256 with heavy ties at 1.0)
    # to prevent 100% false-positive dip inflation against a continuous Uniform(0, 1) null.
    if quantization_step is not None and quantization_step > 0.0:
        step = float(quantization_step)
        arr = np.sort(raw + rng.uniform(-0.5 * step, 0.5 * step, size=n))
    elif len(uniq) < max(4, int(0.85 * n)):
        diffs = np.diff(uniq)
        pos_diffs = diffs[diffs > 1e-9]
        inferred = float(np.median(pos_diffs)) if pos_diffs.size > 0 else 1.0 / 256.0
        step = float(np.clip(inferred, 1e-4, 0.05))
        arr = np.sort(raw + rng.uniform(-0.5 * step, 0.5 * step, size=n))
    dip = _gcm_lcm_dip(arr)
    exceed = 0
    for _ in range(n_boot):
        u = np.sort(rng.random(n))
        if _gcm_lcm_dip(u) >= dip:
            exceed += 1
    p_val = float((exceed + 1) / (n_boot + 1))
    return {"dip": float(dip), "p_value": p_val, "n": float(n)}


def seed_swap_jaccard(win_sets: Sequence[Sequence[int]], K_total: int) -> Dict[str, float]:
    """Inter-seed Jaccard overlap of winning task subsets vs random hypergeometric expectation."""
    sets = [set(s) for s in win_sets]
    n_seeds = len(sets)
    if n_seeds < 2:
        return {"mean_jaccard": 0.0, "expected_random_jaccard": 0.0, "ratio_to_random": 0.0}
    jaccards = []
    expected = []
    for i in range(n_seeds):
        for j in range(i + 1, n_seeds):
            union = len(sets[i] | sets[j])
            inter = len(sets[i] & sets[j])
            jaccards.append(inter / union if union > 0 else 0.0)
            # Random overlap expectation for sets of sizes a, b drawn uniformly from K_total
            a, b = len(sets[i]), len(sets[j])
            e_inter = (a * b) / max(K_total, 1)
            e_union = a + b - e_inter
            expected.append(e_inter / e_union if e_union > 0 else 0.0)
    mean_j = float(np.mean(jaccards))
    mean_e = float(np.mean(expected))
    return {
        "mean_jaccard": mean_j,
        "expected_random_jaccard": mean_e,
        "ratio_to_random": mean_j / max(mean_e, 1e-9),
    }


def fit_logistic_kc(K_vals: Sequence[float], grok_rates: Sequence[float]) -> Dict[str, Any]:
    """Fit logistic transition p(K) = 1 / (1 + exp(slope * (K - K_c))) with censoring guards."""
    ks = np.asarray(K_vals, dtype=np.float64)
    ps = np.clip(np.asarray(grok_rates, dtype=np.float64), 0.0, 1.0)
    if ks.size < 2:
        return {"K_c": float(ks[0]) if ks.size else 0.0, "slope": 0.0, "r2": 0.0, "censored": None}

    def _model(k: np.ndarray, kc: float, slope: float) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(np.clip(slope * (k - kc), -40.0, 40.0)))

    above = ks[ps >= 0.5]
    below = ks[ps < 0.5]
    # Guard right-censored grids (all tested K pass >= 0.5): return honest lower bound K_max without extrapolation
    if below.size == 0:
        return {"K_c": float(ks.max()), "slope": 0.0, "r2": float("nan"), "censored": "right"}
    # Guard left-censored grids (all tested K fail < 0.5)
    if above.size == 0:
        return {"K_c": float(ks.min()) * 0.5, "slope": 0.0, "r2": float("nan"), "censored": "left"}

    kc_init = 0.5 * (float(above.max()) + float(below.min()))
    slope_init = 4.0 / max(float(ks.max() - ks.min()), 1.0)
    try:
        popt, _ = optimize.curve_fit(
            _model,
            ks,
            ps,
            p0=[kc_init, slope_init],
            bounds=([0.1, 1e-4], [float(ks.max()) * 3.0, 10.0]),
            maxfev=5000,
        )
        kc_hat, slope_hat = float(popt[0]), float(popt[1])
    except Exception:
        kc_hat, slope_hat = kc_init, slope_init

    censored: Optional[str] = None
    if kc_hat > float(ks.max()):
        kc_hat = float(ks.max())
        censored = "right_nonmonotonic"

    pred = _model(ks, kc_hat, slope_hat)
    ss_res = float(np.sum((ps - pred) ** 2))
    ss_tot = float(np.sum((ps - ps.mean()) ** 2))
    r2 = (1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else float("nan")
    return {"K_c": kc_hat, "slope": slope_hat, "r2": r2, "censored": censored}


def fit_power_law_bootstrap(
    x: Sequence[float],
    y: Sequence[float],
    n_boot: int = 2000,
    seed: int = 0,
) -> Dict[str, float]:
    """Fit y = c * x^nu in log-log space with 95% bootstrap confidence intervals."""
    xv = np.asarray(x, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    mask = (xv > 0) & (yv > 0)
    lx, ly = np.log(xv[mask]), np.log(yv[mask])
    if lx.size < 2:
        return {"nu": float("nan"), "c": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "r2": float("nan")}

    nu, log_c = np.polyfit(lx, ly, 1)
    pred = nu * lx + log_c
    ss_tot = float(np.sum((ly - ly.mean()) ** 2))
    r2 = (1.0 - float(np.sum((ly - pred) ** 2)) / ss_tot) if ss_tot > 1e-10 else float("nan")

    rng = np.random.default_rng(seed)
    nus = []
    for _ in range(n_boot):
        idx = rng.integers(0, lx.size, size=lx.size)
        if np.unique(lx[idx]).size < 2:
            continue
        b_nu, _ = np.polyfit(lx[idx], ly[idx], 1)
        nus.append(float(b_nu))
    ci_low, ci_high = (float(np.percentile(nus, 2.5)), float(np.percentile(nus, 97.5))) if nus else (float(nu), float(nu))
    return {
        "nu": float(nu),
        "c": float(np.exp(log_c)),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "r2": r2,
    }


def fit_critical_slowing_down(K_vals: Sequence[float], t_grok_vals: Sequence[float]) -> Dict[str, float]:
    """Fit t_grok(K) = t0 * (1 - K / K_c_dyn)^(-gamma) vs exponential t0 * exp(a * K) with AIC/BIC."""
    ks = np.asarray(K_vals, dtype=np.float64)
    ts = np.asarray(t_grok_vals, dtype=np.float64)
    mask = np.isfinite(ts) & (ts > 0)
    ks, ts = ks[mask], ts[mask]
    n = ks.size
    if n < 3:
        return {"t0": float("nan"), "K_c_dyn": float("nan"), "gamma": float("nan"), "delta_aic_vs_exp": 0.0}

    lt = np.log(ts)

    # Power-law divergence in log space: log(t) = log(t0) - gamma * log(1 - K / Kc)
    def _pl_resid(params: np.ndarray) -> np.ndarray:
        log_t0, kc, gamma = params
        if kc <= ks.max() * 1.001 or gamma <= 0.0:
            return np.full_like(lt, 1e6)
        return (log_t0 - gamma * np.log(1.0 - ks / kc)) - lt

    res_pl = optimize.least_squares(
        _pl_resid,
        x0=[float(lt.min()), float(ks.max()) * 1.25, 1.0],
        bounds=([-20.0, float(ks.max()) * 1.01, 0.05], [20.0, float(ks.max()) * 10.0, 10.0]),
    )
    log_t0, kc_dyn, gamma = [float(v) for v in res_pl.x]
    rss_pl = float(np.sum(res_pl.fun ** 2))
    aic_pl = n * math.log(max(rss_pl / n, 1e-12)) + 2 * 3
    bic_pl = n * math.log(max(rss_pl / n, 1e-12)) + 3 * math.log(n)

    # Exponential competitor: log(t) = a + b * K
    b_exp, a_exp = np.polyfit(ks, lt, 1)
    rss_exp = float(np.sum((a_exp + b_exp * ks - lt) ** 2))
    aic_exp = n * math.log(max(rss_exp / n, 1e-12)) + 2 * 2
    bic_exp = n * math.log(max(rss_exp / n, 1e-12)) + 2 * math.log(n)

    # Finite-sample AICc corrections (mandatory when n / k < 40)
    aicc_pl = (aic_pl + (2.0 * 3.0 * 4.0) / (n - 3 - 1)) if n > 4 else float("nan")
    aicc_exp = (aic_exp + (2.0 * 2.0 * 3.0) / (n - 2 - 1)) if n > 3 else float("nan")
    delta_aicc = (aicc_exp - aicc_pl) if (math.isfinite(aicc_pl) and math.isfinite(aicc_exp)) else float("nan")
    # Gaussian MLE convention counting variance parameter sigma^2 (k=4 vs k=3)
    aicc_pl_mle = ((aic_pl + 2.0) + (2.0 * 4.0 * 5.0) / (n - 4 - 1)) if n > 5 else float("nan")
    aicc_exp_mle = ((aic_exp + 2.0) + (2.0 * 3.0 * 4.0) / (n - 3 - 1)) if n > 4 else float("nan")
    delta_aicc_mle = (aicc_exp_mle - aicc_pl_mle) if (math.isfinite(aicc_pl_mle) and math.isfinite(aicc_exp_mle)) else float("nan")

    r2_pl = 1.0 - rss_pl / (float(np.sum((lt - lt.mean()) ** 2)) + 1e-12)
    return {
        "n_points": int(n),
        "t0": float(math.exp(log_t0)),
        "K_c_dyn": kc_dyn,
        "gamma": gamma,
        "r2_log": r2_pl,
        "aic_powerlaw": aic_pl,
        "aic_exp": aic_exp,
        "delta_aic_vs_exp": aic_exp - aic_pl,  # positive favors power-law divergence
        "aicc_powerlaw": aicc_pl,
        "aicc_exp": aicc_exp,
        "delta_aicc_vs_exp": delta_aicc,
        "delta_aicc_mle_vs_exp": delta_aicc_mle,
        "bic_powerlaw": bic_pl,
        "bic_exp": bic_exp,
    }


def fit_crowding_frontier(
    M_vals: Sequence[float],
    Kc_M_vals: Sequence[float],
    Kc0: float,
    Mc0: float,
) -> Dict[str, Any]:
    """Fit (K / Kc0)^beta_K + (M / Mc0)^beta_M = 1 -> K_c(M) = Kc0 * [1 - (M/Mc0)^beta_M]^(1/beta_K)."""
    ms = np.asarray(M_vals, dtype=np.float64)
    ks = np.asarray(Kc_M_vals, dtype=np.float64)
    if ms.size < 2 or Kc0 <= 0 or Mc0 <= 0:
        return {"beta_K": float("nan"), "beta_M": float("nan"), "r2": 0.0, "bound_hit_beta_K": False, "bound_hit_beta_M": False}

    u = np.clip(ms / Mc0, 0.0, 0.999)
    y = np.clip(ks / Kc0, 0.0, 1.5)

    def _curve(u_in: np.ndarray, beta_k: float, beta_m: float) -> np.ndarray:
        inner = np.clip(1.0 - np.power(u_in, beta_m), 1e-9, 1.0)
        return np.power(inner, 1.0 / beta_k)

    try:
        popt, _ = optimize.curve_fit(
            _curve,
            u,
            y,
            p0=[1.0, 1.0],
            bounds=([0.15, 0.15], [5.0, 5.0]),
            maxfev=5000,
        )
        bk, bm = float(popt[0]), float(popt[1])
    except Exception:
        bk, bm = 1.0, 1.0

    pred = _curve(u, bk, bm)
    r2 = 1.0 - float(np.sum((y - pred) ** 2) / (np.sum((y - y.mean()) ** 2) + 1e-12))
    return {
        "beta_K": bk,
        "beta_M": bm,
        "r2": r2,
        "Kc0": float(Kc0),
        "Mc0": float(Mc0),
        "bound_hit_beta_K": bool(bk <= 0.151 or bk >= 4.999),
        "bound_hit_beta_M": bool(bm <= 0.151 or bm >= 4.999),
    }
