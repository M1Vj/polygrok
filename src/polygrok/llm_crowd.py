"""Substrate D: LLM-CROWD LoRA-bottleneck crowding harness (Reviewer C P1-2 compliant).

Explicit scope (P1-2):
- For frozen pretrained LLMs with LoRA adapters Delta W = B A of rank r_LoRA, trainable
  parameters scale LINEARLY in r_LoRA (P_LoRA proportional to r_LoRA^1, NOT quadratic).
- Accordingly, LLM-CROWD tests:
  1. The fixed-r_LoRA algorithm-memory crowding frontier K_c(r_LoRA, M) as M real SQuAD
     factual QA associations are co-trained with K compact algorithmic modular/parity tasks.
  2. LoRA Delta W Welch flattening: PR(Delta W) / r_LoRA -> 1 as K increases within the
     fixed rank-r_LoRA adapter subspace.
  3. Collateral drift: WikiText-2 base perplexity retention and GSM8K symbolic probe.
- Live-verified ungated HF models: HuggingFaceTB/SmolLM2-135M, EleutherAI/pythia-70m,
  EleutherAI/pythia-160m, Qwen/Qwen2.5-0.5B.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from polygrok.metrics import spectral_metrics


class LoRALinear(nn.Module):
    """Lightweight pure-PyTorch LoRA wrapper over a frozen nn.Linear layer.

    Maintains Delta W = (alpha / r) * B @ A with exact SVD spectral inspection
    and zero external PEFT version fragility.
    """

    def __init__(self, base: nn.Linear, r: int, alpha: Optional[float] = None) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.r = int(r)
        self.alpha = float(alpha if alpha is not None else 2.0 * r)
        self.scaling = self.alpha / max(self.r, 1)

        dev = base.weight.device
        dtype = torch.float32
        self.lora_A = nn.Parameter(torch.empty(self.r, self.in_features, device=dev, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, self.r, device=dev, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        x_f = x.float()
        delta = F.linear(F.linear(x_f, self.lora_A), self.lora_B) * self.scaling
        return base_out + delta.to(base_out.dtype)

    @torch.no_grad()
    def delta_weight(self) -> torch.Tensor:
        return (self.lora_B.float() @ self.lora_A.float()) * self.scaling

    @torch.no_grad()
    def delta_spectral_metrics(self) -> Dict[str, float]:
        """Fast exact SVD of rank-r factorized matrix B @ A without forming O(out * in) dense SVD."""
        # Thin QR of B (out x r) and A^T (in x r) -> SVD of r x r core R_B @ R_A^T
        _, R_B = torch.linalg.qr(self.lora_B.float(), mode="reduced")
        _, R_A = torch.linalg.qr(self.lora_A.float().T, mode="reduced")
        core = (R_B @ R_A.T) * self.scaling  # (r, r)
        spec = spectral_metrics(core, max_rank_bound=self.r)
        spec["r_lora"] = float(self.r)
        spec["pr_over_r_lora"] = spec["pr"] / max(self.r, 1)
        return spec


def inject_lora(
    model: nn.Module,
    r: int,
    target_suffixes: Sequence[str] = ("q_proj", "v_proj", "k_proj", "o_proj", "query_key_value", "dense", "gate_proj", "up_proj", "down_proj", "dense_h_to_4h", "dense_4h_to_h"),
) -> List[LoRALinear]:
    """Freeze base model and wrap matching Linear projections with LoRALinear of rank r."""
    for p in model.parameters():
        p.requires_grad_(False)
    injected: List[LoRALinear] = []
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and any(child_name == suf or child_name.endswith(suf) for suf in target_suffixes):
                wrapped = LoRALinear(child, r=r)
                setattr(module, child_name, wrapped)
                injected.append(wrapped)
    return injected


def lora_trainable_param_count(modules: Sequence[LoRALinear]) -> int:
    """Total trainable LoRA parameters (scales linearly: P_LoRA proportional to r_LoRA^1)."""
    return sum(m.lora_A.numel() + m.lora_B.numel() for m in modules)


def build_textual_algo_examples(
    K: int,
    n_tr_per_task: int = 96,
    n_val_per_task: int = 32,
    p: int = 19,
    seed: int = 0,
) -> Tuple[List[Tuple[str, str, int]], List[Tuple[str, str, int]]]:
    """Generate K distinct compact textual modular-arithmetic algorithmic tasks with 6-bit tags.

    Task k has a distinct affine-permuted modular addition rule:
      f_k(a, b) = ((w_k * a + v_k * b + c_k) mod p)
    identified by a 6-bit binary prefix tag `T=<b5..b0>` (up to 64 distinct tags).
    Returns (train_pairs, val_pairs) of (prompt, answer_str, task_id).
    """
    rng = np.random.default_rng(seed + 1111)
    # Build K distinct (w_k, v_k, c_k) triples with w_k, v_k in 1..p-1
    rules = []
    seen = set()
    while len(rules) < K:
        w = int(rng.integers(1, p))
        v = int(rng.integers(1, p))
        c = int(rng.integers(0, p))
        if (w, v, c) not in seen:
            seen.add((w, v, c))
            rules.append((w, v, c))

    grid = [(a, b) for a in range(p) for b in range(p)]
    train_out: List[Tuple[str, str, int]] = []
    val_out: List[Tuple[str, str, int]] = []
    for k, (w, v, c) in enumerate(rules):
        tag = format(k, "06b")
        order = rng.permutation(len(grid))
        tr_idx = order[:n_tr_per_task]
        va_idx = order[n_tr_per_task : n_tr_per_task + n_val_per_task]
        for idx in tr_idx:
            a, b = grid[int(idx)]
            ans = (w * a + v * b + c) % p
            train_out.append((f"T={tag} A={a} B={b} =>", f" {ans}", k))
        for idx in va_idx:
            a, b = grid[int(idx)]
            ans = (w * a + v * b + c) % p
            val_out.append((f"T={tag} A={a} B={b} =>", f" {ans}", k))
    return train_out, val_out


def aggregate_lora_spectra(modules: Sequence[LoRALinear]) -> Dict[str, float]:
    """Compute mean Welch flattening PR(Delta W)/r_LoRA and r_eff(Delta W)/r_LoRA across all LoRA adapters."""
    if not modules:
        return {"mean_pr_over_r": 0.0, "mean_reff_over_r": 0.0, "mean_welch_iso_error": 1.0}
    specs = [m.delta_spectral_metrics() for m in modules]
    return {
        "mean_pr_over_r": float(np.mean([s["pr_over_r_lora"] for s in specs])),
        "mean_reff_over_r": float(np.mean([s["r_eff"] / max(s["r_lora"], 1.0) for s in specs])),
        "mean_welch_iso_error": float(np.mean([s["welch_iso_error"] for s in specs])),
        "mean_frobenius": float(np.mean([s["frobenius_norm"] for s in specs])),
        "n_adapters": float(len(modules)),
    }
