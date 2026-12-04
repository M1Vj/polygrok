"""Unit tests for POLYGROK v1.1 task substrates (verifying Reviewer C P0-1 and P1-2 fixes)."""

from __future__ import annotations

import numpy as np
import pytest

from polygrok.tasks import (
    build_regular_pair_graph,
    build_regular_triple_packing,
    generate_frozen_task_codes,
    make_group_k_data,
    make_mem_m_data,
    make_sparse_circuit_data,
    make_task_xor_k_data,
)


def test_p0_1_regular_pair_graph_d96_and_d128():
    """Verify P0-1: D=96 (4,560 pairs) and D=128 (8,128 pairs) regular graphs with overlap <= 1."""
    for D, max_k in [(96, 4560), (128, 8128)]:
        # Exact r-regularity when K is a multiple of D/2
        K_reg = 4 * D  # 384 or 512, >> d_max=256
        pairs = build_regular_pair_graph(D=D, K=K_reg, seed=7)
        assert pairs.shape == (K_reg, 2)
        pair_set = {tuple(row) for row in pairs.tolist()}
        assert len(pair_set) == K_reg, "All pairs must be strictly distinct"
        assert all(i < j for i, j in pair_set)

        # Every vertex must have exact identical degree 2*K_reg/D
        deg = np.bincount(pairs.reshape(-1), minlength=D)
        assert np.all(deg == 2 * K_reg // D), f"Expected exact regularity, got deg range {deg.min()}..{deg.max()}"

        # Arbitrary non-multiple K still satisfies max(deg)-min(deg) <= 1
        K_arb = 777
        pairs_arb = build_regular_pair_graph(D=D, K=K_arb, seed=3)
        deg_arb = np.bincount(pairs_arb.reshape(-1), minlength=D)
        assert int(deg_arb.max() - deg_arb.min()) <= 1

        # Full K_max capacity achievable without truncation
        full = build_regular_pair_graph(D=D, K=max_k, seed=1)
        assert full.shape == (max_k, 2)


def test_p0_1_degree3_triple_packing_d96():
    """Verify P0-1 degree-3: K >= 3 * d_max (768) triples on D=96 with pairwise overlap <= 1."""
    triples = build_regular_triple_packing(D=96, K=768, seed=42)
    assert triples.shape == (768, 3)
    # Check pairwise overlap <= 1 by verifying every unordered pair appears in at most 1 triple
    seen_pairs = set()
    for a, b, c in triples.tolist():
        assert a < b < c
        for edge in ((a, b), (a, c), (b, c)):
            assert edge not in seen_pairs, f"Pair {edge} shared by two triples (overlap >= 2)!"
            seen_pairs.add(edge)


def test_task_xor_k_orthogonality_and_shared_basis():
    """Verify TASK-XOR-K labels are exact monomials and shared-basis control shares one parity."""
    ds = make_task_xor_k_data(D=96, K=16, d=32, degree=2, n_tr=128, n_val=64, seed=5)
    assert ds.x_train.shape == (16, 128, 96)
    assert ds.codes.shape == (16, 32)
    norms = ds.codes.norm(dim=-1)
    assert np.allclose(norms.numpy(), 1.0, atol=1e-5)

    # Check exact parity label
    for k in range(16):
        i, j = ds.subsets[k]
        expected = ds.x_val[k, :, i] * ds.x_val[k, :, j]
        assert np.allclose(ds.y_val[k].numpy(), expected.numpy())

    # Shared-basis control: all K tasks use identical bit subset
    ds_sb = make_task_xor_k_data(D=96, K=8, d=32, degree=2, n_tr=64, n_val=32, seed=5, shared_basis=True)
    assert np.all(ds_sb.subsets == ds_sb.subsets[0:1])


def test_p1_2_mem_m_exact_unit_definition():
    """Verify P1-2: MEM-M defines exactly M individual random 1-bit key-value associations."""
    ds = make_mem_m_data(D=96, M=250, d=32, seed=9)
    assert ds.x_mem.shape == (250, 96)
    assert ds.y_mem.shape == (250,)
    assert set(ds.y_mem.unique().tolist()).issubset({-1.0, 1.0})
    assert abs(float(ds.u_mem.norm().item()) - 1.0) < 1e-5


def test_sparse_circuit_and_group_k():
    """Verify Substrate B exact s-sparsity and Substrate C modular permutation algebra."""
    sc = make_sparse_circuit_data(D=128, K=64, d=32, s=4, seed=2)
    x, y = sc.sample_batch(64, device=sc.readout_V.device)
    assert x.shape == (64, 128) and y.shape == (64, 64)
    active_per_row = (x != 0).sum(dim=1)
    assert (active_per_row == 4).all()

    gk = make_group_k_data(p=53, K=3, d=32, train_frac=0.5, seed=11)
    assert gk.train_a.shape[0] == 3
    assert gk.train_a.shape[1] + gk.val_a.shape[1] == 53 * 53
    # Verify permutation group law on task 0
    pi0 = gk.perms[0]
    inv0 = np.argsort(pi0)
    a0, b0, y0 = gk.val_a[0, 0].item(), gk.val_b[0, 0].item(), gk.val_y[0, 0].item()
    assert y0 == int(inv0[(pi0[a0] + pi0[b0]) % 53])


def test_welch_task_codes_unit_norm():
    codes = generate_frozen_task_codes(K=48, d=16, seed=0, mode="welch")
    assert codes.shape == (48, 16)
    assert np.allclose(codes.norm(dim=-1).numpy(), 1.0, atol=1e-4)
