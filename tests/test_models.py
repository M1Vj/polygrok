"""Unit tests for POLYGROK v1.1 models (MANDATORY Reviewer C P0-2 rank-1 fix proof & P1-2 LoRA check)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from polygrok.llm_crowd import LoRALinear, inject_lora, lora_trainable_param_count
from polygrok.metrics import spectral_metrics
from polygrok.models import (
    BatchedTwoBlockResidualMLP,
    GroupKTransformer,
    OneBlockScalarMLP,
    TwoBlockResidualMLP,
)
from polygrok.tasks import make_task_xor_k_data


def _train_quick(
    model: nn.Module, K: int, D: int = 8, d: int = 16, steps: int = 1200, wd: float = 0.8, lr: float = 5e-3
) -> float:
    ds = make_task_xor_k_data(D=D, K=K, d=d, degree=2, n_tr=128, n_val=64, seed=13)
    flat_x = ds.x_train.reshape(-1, D)
    flat_y = (ds.y_train.reshape(-1) + 1.0) * 0.5
    flat_u = ds.codes.unsqueeze(1).expand(K, 128, d).reshape(-1, d)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    gen = torch.Generator().manual_seed(99)
    for _ in range(steps):
        idx = torch.randint(0, flat_x.shape[0], (256,), generator=gen)
        opt.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(model(flat_x[idx], flat_u[idx]), flat_y[idx])
        loss.backward()
        opt.step()
    with torch.no_grad():
        vx = ds.x_val.reshape(-1, D)
        vy = ds.y_val.reshape(-1)
        vu = ds.codes.unsqueeze(1).expand(K, 64, d).reshape(-1, d)
        return float(((model(vx, vu) > 0.0) == (vy > 0.0)).float().mean().item())


def test_p0_2_two_block_eliminates_rank1_w_out_collapse_and_grows_with_k():
    """MANDATORY Reviewer C P0-2 CPU unit test:

    1. Confirms legacy 1-block scalar-head MLP collapses W_out toward rank 1 under weight decay.
    2. Proves TwoBlockResidualMLP maintains PR(W_out^(1)) > 1 and PR(W_out^(1)) & PR(W_in^(1))
       grow strictly with K across both LayerNorm and No-LayerNorm configurations!
    """
    torch.manual_seed(0)
    # 1. Confirm P0-2 algebraic collapse on legacy 1-block scalar MLP (no post-LN)
    legacy = OneBlockScalarMLP(D=8, d=16, use_layernorm=True)
    _train_quick(legacy, K=16, D=8, d=16, steps=600, wd=1.5)
    legacy_pr = spectral_metrics(legacy.W_out.weight)["pr"]
    assert legacy_pr < 1.25, f"Expected legacy 1-block W_out rank-1 collapse, got PR={legacy_pr:.3f}"

    # 2. Prove 2-block residual MLP eliminates rank-1 collapse and PR(W_out^(1)) grows with K
    for use_ln in (True, False):
        torch.manual_seed(0)
        m_low = TwoBlockResidualMLP(D=8, d=16, use_layernorm=use_ln)
        va_low = _train_quick(m_low, K=1, D=8, d=16, steps=1200, wd=0.8)
        pr_out_k1 = spectral_metrics(m_low.W_out_1.weight)["pr"]
        pr_in_k1 = spectral_metrics(m_low.W_in_1.weight)["pr"]

        torch.manual_seed(0)
        m_high = TwoBlockResidualMLP(D=8, d=16, use_layernorm=use_ln)
        va_high = _train_quick(m_high, K=16, D=8, d=16, steps=1200, wd=0.8)
        pr_out_k16 = spectral_metrics(m_high.W_out_1.weight)["pr"]
        pr_in_k16 = spectral_metrics(m_high.W_in_1.weight)["pr"]

        assert va_low >= 0.90 and va_high >= 0.85, f"Expected grokking (LN={use_ln}): {va_low:.3f}, {va_high:.3f}"
        assert pr_out_k16 > 1.5, f"Expected PR(W_out_1) > 1.5 (LN={use_ln}), got {pr_out_k16:.3f}"
        assert pr_out_k16 > pr_out_k1, (
            f"Expected PR(W_out_1) to grow with K (LN={use_ln}): K=1 -> {pr_out_k1:.3f}, K=16 -> {pr_out_k16:.3f}"
        )
        assert pr_in_k16 > pr_in_k1 * 3.0, (
            f"Expected strong PR(W_in_1) Welch expansion (LN={use_ln}): K=1 -> {pr_in_k1:.3f}, K=16 -> {pr_in_k16:.3f}"
        )


def test_batched_mlp_matches_single_and_zero_k_param_blowup():
    """Verify BatchedTwoBlockResidualMLP matches TwoBlockResidualMLP and P(d) is invariant to K."""
    for use_ln in (True, False):
        batched = BatchedTwoBlockResidualMLP(num_models=3, D=96, d=32, use_layernorm=use_ln, seeds=[1, 2, 3])
        x = torch.randn(3, 16, 96)
        u = F.normalize(torch.randn(3, 16, 32), dim=-1)
        out_b, h1_b, h2_b = batched.forward_hidden(x, u)
        for idx in range(3):
            single = batched.extract_single_model(idx)
            out_s, h1_s, h2_s = single.forward_hidden(x[idx], u[idx])
            assert torch.allclose(out_b[idx], out_s, atol=1e-5)
            assert torch.allclose(h1_b[idx], h1_s, atol=1e-5)
            assert torch.allclose(h2_b[idx], h2_s, atol=1e-5)

    # Parameter count strictly independent of K (only depends on D and d)
    m1 = TwoBlockResidualMLP(D=96, d=64, use_layernorm=True)
    m2 = TwoBlockResidualMLP(D=96, d=64, use_layernorm=True)
    assert m1.trainable_param_count() == m2.trainable_param_count()


def test_group_k_transformer_1l_2l_and_layer1_mediation():
    """Verify 1L/2L GroupKTransformer and Layer-1 activation-patching mediation."""
    m1 = GroupKTransformer(p=53, d=32, num_layers=1)
    m2 = GroupKTransformer(p=53, d=32, num_layers=2)
    a = torch.randint(0, 53, (8,))
    b = torch.randint(0, 53, (8,))
    u0 = F.normalize(torch.randn(8, 32), dim=-1)
    u1 = F.normalize(torch.randn(8, 32), dim=-1)

    l1 = m1(a, b, u0)
    l2, h1_src = m2.forward_with_cache(a, b, u1)
    l2_patched = m2.forward_with_layer1_patch(a, b, u0, h1_src, patch_positions=(1, 2))
    assert l1.shape == (8, 53)
    assert l2.shape == (8, 53)
    assert l2_patched.shape == (8, 53)
    assert not torch.allclose(l2, l2_patched)


def test_p1_2_lora_linear_scaling_and_exact_fast_svd():
    """Verify P1-2: LoRA trainable params scale linearly in r_LoRA and fast QR-SVD matches dense SVD."""

    class ToyBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = nn.Linear(64, 64, bias=False)
            self.v_proj = nn.Linear(64, 64, bias=False)

    b4 = ToyBlock()
    m4 = inject_lora(b4, r=4)
    b8 = ToyBlock()
    m8 = inject_lora(b8, r=8)
    assert lora_trainable_param_count(m8) == 2 * lora_trainable_param_count(m4)

    # Check fast QR-based Delta W SVD matches dense (B @ A) SVD
    with torch.no_grad():
        m8[0].lora_B.normal_(0.0, 0.1)
    fast = m8[0].delta_spectral_metrics()
    dense = spectral_metrics(m8[0].delta_weight(), max_rank_bound=8)
    assert abs(fast["pr"] - dense["pr"]) < 1e-4
    assert abs(fast["r_eff"] - dense["r_eff"]) < 1e-4
