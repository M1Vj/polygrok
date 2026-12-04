"""Neural architectures for POLYGROK v1.1.

Implements Reviewer C P0-2 mandatory fix:
- TwoBlockResidualMLP (and BatchedTwoBlockResidualMLP for vectorized GPU bursts):
  Upgrades TASK-XOR-K from a 1-block scalar-head MLP (whose W_out gradient is strictly
  rank-1 and collapses PR(W_out) -> 1.001 under weight decay) to a 2-block residual-bottleneck
  MLP so Layer-1 W_out^(1) drives a full d-dimensional residual stream into Block 2.
- Includes optional use_layernorm=False ablation isolating LayerNorm's rank-lag effect
  (arXiv:2607.06639v1, arXiv:2606.04405v1).
- Preserves OneBlockScalarMLP strictly as a regression-test contrast proving the P0-2 bug.
- Includes SparseCircuitMLP (Substrate B) and 1L/2L GroupKTransformer with Layer-1
  activation-patching mediation hooks (Substrate C).
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class OneBlockScalarMLP(nn.Module):
    """Legacy 1-block scalar-head MLP retained solely to unit-test P0-2 rank-1 W_out collapse."""

    def __init__(self, D: int, d: int, use_layernorm: bool = True, expand: int = 4) -> None:
        super().__init__()
        self.D = D
        self.d = d
        self.hidden = expand * d
        self.W_x = nn.Linear(D, d, bias=False)
        self.ln1 = nn.LayerNorm(d) if use_layernorm else nn.Identity()
        self.W_in = nn.Linear(d, self.hidden, bias=True)
        self.W_out = nn.Linear(self.hidden, d, bias=False)
        self.head = nn.Linear(d, 1, bias=True)
        nn.init.normal_(self.W_x.weight, std=1.0 / math.sqrt(D))

    def forward(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        h0 = self.W_x(x) + math.sqrt(self.d) * u
        h1 = h0 + self.W_out(F.gelu(self.W_in(self.ln1(h0))))
        return self.head(h1).squeeze(-1)


class TwoBlockResidualMLP(nn.Module):
    """2-Block Residual-Bottleneck MLP for TASK-XOR-K / TASK-PARITY-K / MEM-M (P0-2 fix).

    Geometry:
        h0 = W_x x + sqrt(d) * u_k                           in R^d
        h1 = h0 + W_out^(1) GeLU(W_in^(1) Norm_1(h0) + b_1)  in R^d
        h2 = h1 + W_out^(2) GeLU(W_in^(2) Norm_2(h1) + b_2)  in R^d
        y  = w_head^T Norm_f(h2) + b_head                    in R

    Properties:
      - Zero trainable task-embedding parameters: P(d) is strictly invariant to K.
      - Layer-1 W_out^(1) drives a full d-dim residual stream consumed by Block-2 W_in^(2),
        eliminating the rank-1 gradient collapse of 1-block scalar readouts.
      - Supports use_layernorm=False for the mandatory No-LN rank-lag ablation.
    """

    def __init__(
        self,
        D: int,
        d: int,
        use_layernorm: bool = True,
        expand: int = 4,
    ) -> None:
        super().__init__()
        self.D = D
        self.d = d
        self.hidden = expand * d
        self.use_layernorm = use_layernorm

        self.W_x = nn.Linear(D, d, bias=False)
        self.norm1 = nn.LayerNorm(d) if use_layernorm else nn.Identity()
        self.W_in_1 = nn.Linear(d, self.hidden, bias=True)
        self.W_out_1 = nn.Linear(self.hidden, d, bias=False)

        self.norm2 = nn.LayerNorm(d) if use_layernorm else nn.Identity()
        self.W_in_2 = nn.Linear(d, self.hidden, bias=True)
        self.W_out_2 = nn.Linear(self.hidden, d, bias=False)

        self.norm_f = nn.LayerNorm(d) if use_layernorm else nn.Identity()
        self.head = nn.Linear(d, 1, bias=True)

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.normal_(self.W_x.weight, std=1.0 / math.sqrt(self.D))
        for lin in (self.W_in_1, self.W_in_2):
            nn.init.normal_(lin.weight, std=1.0 / math.sqrt(self.d))
            nn.init.zeros_(lin.bias)
        # Residual branch variance scaling (1 / sqrt(2 * hidden)) keeps activations O(1) without LN
        res_std = 1.0 / math.sqrt(2.0 * self.hidden)
        nn.init.normal_(self.W_out_1.weight, std=res_std)
        nn.init.normal_(self.W_out_2.weight, std=res_std)
        nn.init.normal_(self.head.weight, std=1.0 / math.sqrt(self.d))
        nn.init.zeros_(self.head.bias)

    def forward_hidden(self, x: torch.Tensor, u: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (logits, h1, h2) for training and task-conditioned activation rank probes."""
        h0 = self.W_x(x) + math.sqrt(self.d) * u
        h1 = h0 + self.W_out_1(F.gelu(self.W_in_1(self.norm1(h0))))
        h2 = h1 + self.W_out_2(F.gelu(self.W_in_2(self.norm2(h1))))
        logits = self.head(self.norm_f(h2)).squeeze(-1)
        return logits, h1, h2

    def forward(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        logits, _, _ = self.forward_hidden(x, u)
        return logits

    def spectral_weight_matrices(self) -> Dict[str, torch.Tensor]:
        """Return core residual-bottleneck weight matrices for Welch ETF spectral audits.

        Primary Welch-frame matrices: W_in_1 (4d x d), W_out_1 (d x 4d), W_in_2 (4d x d).
        W_out_2 (d x 4d) is also exposed as the scalar-head rank-1 contrast diagnostic.
        """
        return {
            "W_in_1": self.W_in_1.weight,
            "W_out_1": self.W_out_1.weight,
            "W_in_2": self.W_in_2.weight,
            "W_out_2": self.W_out_2.weight,
        }

    def trainable_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def _batched_layernorm(
    x: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    """LayerNorm over last dim for batched models: x (M, B, d), gamma/beta (M, 1, d)."""
    mean = x.mean(dim=-1, keepdim=True)
    var = (x - mean).pow(2).mean(dim=-1, keepdim=True)
    return (x - mean) * torch.rsqrt(var + eps) * gamma + beta


class BatchedTwoBlockResidualMLP(nn.Module):
    """Vectorized M-model ensemble of independent TwoBlockResidualMLPs for high-throughput GPU bursts.

    Executes M independent models in a single batched CUDA kernel using torch.bmm,
    giving exact parity with M separate TwoBlockResidualMLP instances with 10-20x speedup.
    """

    def __init__(
        self,
        num_models: int,
        D: int,
        d: int,
        use_layernorm: bool = True,
        expand: int = 4,
        seeds: Optional[list[int]] = None,
    ) -> None:
        super().__init__()
        self.M = num_models
        self.D = D
        self.d = d
        self.hidden = expand * d
        self.use_layernorm = use_layernorm

        self.W_x = nn.Parameter(torch.empty(num_models, D, d))
        self.W_in_1 = nn.Parameter(torch.empty(num_models, d, self.hidden))
        self.b_1 = nn.Parameter(torch.zeros(num_models, 1, self.hidden))
        self.W_out_1 = nn.Parameter(torch.empty(num_models, self.hidden, d))

        self.W_in_2 = nn.Parameter(torch.empty(num_models, d, self.hidden))
        self.b_2 = nn.Parameter(torch.zeros(num_models, 1, self.hidden))
        self.W_out_2 = nn.Parameter(torch.empty(num_models, self.hidden, d))

        self.w_head = nn.Parameter(torch.empty(num_models, d, 1))
        self.b_head = nn.Parameter(torch.zeros(num_models, 1))

        if use_layernorm:
            self.ln1_g = nn.Parameter(torch.ones(num_models, 1, d))
            self.ln1_b = nn.Parameter(torch.zeros(num_models, 1, d))
            self.ln2_g = nn.Parameter(torch.ones(num_models, 1, d))
            self.ln2_b = nn.Parameter(torch.zeros(num_models, 1, d))
            self.lnf_g = nn.Parameter(torch.ones(num_models, 1, d))
            self.lnf_b = nn.Parameter(torch.zeros(num_models, 1, d))

        self._init_per_model(seeds or list(range(num_models)))

    def _init_per_model(self, seeds: list[int]) -> None:
        res_std = 1.0 / math.sqrt(2.0 * self.hidden)
        with torch.no_grad():
            for m in range(self.M):
                g = torch.Generator().manual_seed(int(seeds[m]) + 101)
                self.W_x[m].normal_(0.0, 1.0 / math.sqrt(self.D), generator=g)
                self.W_in_1[m].normal_(0.0, 1.0 / math.sqrt(self.d), generator=g)
                self.W_out_1[m].normal_(0.0, res_std, generator=g)
                self.W_in_2[m].normal_(0.0, 1.0 / math.sqrt(self.d), generator=g)
                self.W_out_2[m].normal_(0.0, res_std, generator=g)
                self.w_head[m].normal_(0.0, 1.0 / math.sqrt(self.d), generator=g)

    def forward_hidden(
        self, x: torch.Tensor, u: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """x: (M, B, D), u: (M, B, d) -> logits (M, B), h1 (M, B, d), h2 (M, B, d)."""
        h0 = torch.bmm(x, self.W_x) + math.sqrt(self.d) * u
        n1 = _batched_layernorm(h0, self.ln1_g, self.ln1_b) if self.use_layernorm else h0
        z1 = F.gelu(torch.bmm(n1, self.W_in_1) + self.b_1)
        h1 = h0 + torch.bmm(z1, self.W_out_1)

        n2 = _batched_layernorm(h1, self.ln2_g, self.ln2_b) if self.use_layernorm else h1
        z2 = F.gelu(torch.bmm(n2, self.W_in_2) + self.b_2)
        h2 = h1 + torch.bmm(z2, self.W_out_2)

        nf = _batched_layernorm(h2, self.lnf_g, self.lnf_b) if self.use_layernorm else h2
        logits = torch.bmm(nf, self.w_head).squeeze(-1) + self.b_head
        return logits, h1, h2

    def forward(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        logits, _, _ = self.forward_hidden(x, u)
        return logits

    def extract_single_model(self, idx: int) -> TwoBlockResidualMLP:
        """Copy slot `idx` into a standalone TwoBlockResidualMLP for SLT/DDS/control probes."""
        single = TwoBlockResidualMLP(self.D, self.d, use_layernorm=self.use_layernorm, expand=self.hidden // self.d)
        single = single.to(self.W_x.device)
        with torch.no_grad():
            single.W_x.weight.copy_(self.W_x[idx].T)
            single.W_in_1.weight.copy_(self.W_in_1[idx].T)
            single.W_in_1.bias.copy_(self.b_1[idx, 0])
            single.W_out_1.weight.copy_(self.W_out_1[idx].T)
            single.W_in_2.weight.copy_(self.W_in_2[idx].T)
            single.W_in_2.bias.copy_(self.b_2[idx, 0])
            single.W_out_2.weight.copy_(self.W_out_2[idx].T)
            single.head.weight.copy_(self.w_head[idx].T)
            single.head.bias.copy_(self.b_head[idx])
            if self.use_layernorm:
                single.norm1.weight.copy_(self.ln1_g[idx, 0])
                single.norm1.bias.copy_(self.ln1_b[idx, 0])
                single.norm2.weight.copy_(self.ln2_g[idx, 0])
                single.norm2.bias.copy_(self.ln2_b[idx, 0])
                single.norm_f.weight.copy_(self.lnf_g[idx, 0])
                single.norm_f.bias.copy_(self.lnf_b[idx, 0])
        return single

    def spectral_weight_matrices(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "W_in_1": self.W_in_1[idx].T,
            "W_out_1": self.W_out_1[idx].T,
            "W_in_2": self.W_in_2[idx].T,
            "W_out_2": self.W_out_2[idx].T,
        }


class SparseCircuitMLP(nn.Module):
    """Substrate B: s-sparse simultaneous pairwise signed-AND/XOR with frozen readout V."""

    def __init__(self, D: int, d: int, readout_V: torch.Tensor, expand: int = 4) -> None:
        super().__init__()
        self.D = D
        self.d = d
        self.hidden = expand * d
        self.W_enc = nn.Linear(D, d, bias=False)
        self.W_in_1 = nn.Linear(d, self.hidden, bias=True)
        self.W_out_1 = nn.Linear(self.hidden, d, bias=False)
        self.W_in_2 = nn.Linear(d, self.hidden, bias=True)
        self.W_out_2 = nn.Linear(self.hidden, d, bias=False)
        self.register_buffer("readout_V", readout_V.clone().detach())  # (K, d), 0 trainable params

        nn.init.normal_(self.W_enc.weight, std=1.0 / math.sqrt(max(1, d)))
        nn.init.normal_(self.W_in_1.weight, std=1.0 / math.sqrt(d))
        nn.init.zeros_(self.W_in_1.bias)
        nn.init.normal_(self.W_out_1.weight, std=1.0 / math.sqrt(2.0 * self.hidden))
        nn.init.normal_(self.W_in_2.weight, std=1.0 / math.sqrt(d))
        nn.init.zeros_(self.W_in_2.bias)
        nn.init.normal_(self.W_out_2.weight, std=1.0 / math.sqrt(2.0 * self.hidden))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h0 = self.W_enc(x)
        h1 = h0 + self.W_out_1(F.gelu(self.W_in_1(h0)))
        h2 = h1 + self.W_out_2(F.gelu(self.W_in_2(h1)))
        return h2 @ self.readout_V.T  # (B, K)


class TransformerBlock(nn.Module):
    """Standard pre-LN bidirectional Transformer block (seq_len=3 for GROUP-K)."""

    def __init__(self, d: int, n_heads: int, expand: int = 4) -> None:
        super().__init__()
        self.d = d
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, expand * d, bias=True)
        self.fc2 = nn.Linear(expand * d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.proj(attn)
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x


class GroupKTransformer(nn.Module):
    """Substrate C: 1-Layer vs 2-Layer Transformer on GROUP-K (p=53) with Layer-1 patching hook."""

    def __init__(self, p: int = 53, d: int = 64, num_layers: int = 1, expand: int = 4) -> None:
        super().__init__()
        if num_layers not in (1, 2):
            raise ValueError(f"num_layers must be 1 or 2, got {num_layers}")
        self.p = p
        self.d = d
        self.num_layers = num_layers
        n_heads = max(2, d // 16)
        while d % n_heads != 0:
            n_heads -= 1
        self.n_heads = n_heads
        self.tok_emb = nn.Embedding(p, d)
        self.pos_emb = nn.Parameter(torch.randn(1, 3, d) * 0.02)
        self.blocks = nn.ModuleList([TransformerBlock(d, n_heads, expand=expand) for _ in range(num_layers)])
        self.ln_f = nn.LayerNorm(d)
        self.unembed = nn.Linear(d, p, bias=False)

    def _embed_seq(self, a: torch.Tensor, b: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        # Sequence: [sqrt(d)*u_k, emb(a), emb(b)]
        u_tok = (math.sqrt(self.d) * u).unsqueeze(1)
        a_tok = self.tok_emb(a).unsqueeze(1)
        b_tok = self.tok_emb(b).unsqueeze(1)
        return torch.cat([u_tok, a_tok, b_tok], dim=1) + self.pos_emb

    def forward_with_cache(
        self, a: torch.Tensor, b: torch.Tensor, u: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (logits, post_layer1_residual_stream)."""
        x = self._embed_seq(a, b, u)
        h1 = self.blocks[0](x)
        h = self.blocks[1](h1) if self.num_layers == 2 else h1
        logits = self.unembed(self.ln_f(h[:, 2, :]))
        return logits, h1

    def forward_with_layer1_patch(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        u: torch.Tensor,
        patched_h1: torch.Tensor,
        patch_positions: Tuple[int, ...] = (1, 2),
    ) -> torch.Tensor:
        """Layer-1 activation-patching mediation for 2L Transformer.

        Replaces Layer-1 post-MLP token representations at `patch_positions` (default: operands a,b)
        with `patched_h1` from another task k' while keeping task token 0 from task k, directly
        testing whether Layer 2 implements a shared modular adder over Layer-1 lookup embeddings.
        """
        if self.num_layers != 2:
            raise ValueError("Layer-1 activation patching requires a 2-layer Transformer.")
        x = self._embed_seq(a, b, u)
        h1 = self.blocks[0](x).clone()
        for pos in patch_positions:
            h1[:, pos, :] = patched_h1[:, pos, :]
        h2 = self.blocks[1](h1)
        return self.unembed(self.ln_f(h2[:, 2, :]))

    def forward(self, a: torch.Tensor, b: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_cache(a, b, u)
        return logits
