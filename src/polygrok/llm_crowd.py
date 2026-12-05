"""Substrate D: LLM-CROWD LoRA-bottleneck crowding harness.

Design scope:
- For frozen pretrained LLMs with LoRA adapters Delta W = (alpha / r) B A of rank r_LoRA,
  trainable parameters scale LINEARLY in r_LoRA (P_LoRA proportional to r_LoRA^1, not quadratic).
- Accordingly, LLM-CROWD tests:
  1. The fixed-r_LoRA algorithm-memory crowding frontier K_c(r_LoRA, M) as M real SQuAD
     factual QA associations are co-trained with K compact 8-bit textual XOR parity tasks.
  2. LoRA Delta W Welch flattening: PR(Delta W) / r_LoRA -> 1 within the fixed rank-r_LoRA
     adapter subspace (computed via exact thin-QR core SVD).
  3. Collateral drift: WikiText-2 base perplexity retention and GSM8K symbolic probe.
- Open-weight ungated HF models: EleutherAI/pythia-70m, HuggingFaceTB/SmolLM2-135M,
  Qwen/Qwen2.5-0.5B (EleutherAI/pythia-160m supported, deferred in v1.1).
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
    n_tr_per_task: int = 160,
    n_val_per_task: int = 64,
    p: int = 8,
    seed: int = 0,
) -> Tuple[List[Tuple[str, str, int]], List[Tuple[str, str, int]]]:
    """Generate K distinct compact textual degree-2 parity (XOR) algorithmic tasks with 6-bit tags.

    Direct textual analogue of TASK-XOR-K:
      Input:  `T=<6-bit tag> X=<b0 b1 ... b_{p-1}> =>`
      Target: ` <x_{i_k} XOR x_{j_k}>` in {0, 1}
    Uses distinct bit-pairs (i_k, j_k) on p=8 bits (up to C(8,2)=28 strictly L^2-orthogonal parities;
    raises p automatically if K > 28) with strictly disjoint train/val bitstrings (chance = 0.50).
    """
    n_bits = max(int(p), 8)
    while n_bits * (n_bits - 1) // 2 < K:
        n_bits += 1
    all_pairs = [(i, j) for i in range(n_bits) for j in range(i + 1, n_bits)]
    rng = np.random.default_rng(seed + 1111)
    pair_order = rng.permutation(len(all_pairs))
    chosen_pairs = [all_pairs[int(idx)] for idx in pair_order[:K]]

    # Pre-enumerate all 2^n_bits bitstrings if n_bits <= 10, else sample unique bitstrings
    n_total_needed = n_tr_per_task + n_val_per_task
    if n_bits <= 10 and (1 << n_bits) >= n_total_needed:
        universe = [tuple((v >> b) & 1 for b in range(n_bits)) for v in range(1 << n_bits)]
    else:
        seen_u = set()
        universe = []
        while len(universe) < n_total_needed:
            row = tuple(int(x) for x in rng.integers(0, 2, size=n_bits))
            if row not in seen_u:
                seen_u.add(row)
                universe.append(row)

    train_out: List[Tuple[str, str, int]] = []
    val_out: List[Tuple[str, str, int]] = []
    for k, (i_bit, j_bit) in enumerate(chosen_pairs):
        tag = format(k, "06b")
        order = rng.permutation(len(universe))
        tr_idx = order[:n_tr_per_task]
        va_idx = order[n_tr_per_task : n_tr_per_task + n_val_per_task]
        for idx in tr_idx:
            bits = universe[int(idx)]
            x_str = " ".join(str(b) for b in bits)
            ans = bits[i_bit] ^ bits[j_bit]
            train_out.append((f"T={tag} X={x_str} =>", f" {ans}", k))
        for idx in va_idx:
            bits = universe[int(idx)]
            x_str = " ".join(str(b) for b in bits)
            ans = bits[i_bit] ^ bits[j_bit]
            val_out.append((f"T={tag} X={x_str} =>", f" {ans}", k))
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
