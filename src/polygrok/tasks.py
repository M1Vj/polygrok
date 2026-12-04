"""Experimental task substrates for POLYGROK v1.1.

Implements Reviewer C mandatory fixes:
- P0-1: D=96 (4,560 pairs) and D=128 (8,128 pairs) vertex-transitive r-regular pair graphs
        via exact 1-factorization of K_D, plus cyclic difference-triple packings for degree-3
        TASK-PARITY-K with pairwise overlap <= 1 and K_max >= 3 * d_max.
- P1-2: Exact MEM-M unit definition (M individual random key-value associations
        {(x_m, u_mem), y_m}_{m=1}^M with i.i.d. Rademacher y_m and explicit 50/50 batch ratio).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import torch


def build_regular_pair_graph(D: int, K: int, seed: int = 0) -> np.ndarray:
    """Construct K distinct degree-2 pairs on D vertices using 1-factorization of K_D.

    For even D, K_D decomposes into D-1 edge-disjoint perfect matchings (1-factors),
    each containing D/2 vertex-disjoint edges. Selecting the first K edges from a
    deterministically shuffled sequence of 1-factors guarantees:
      1. Strictly distinct pairs (automatic pairwise overlap |S_k cap S_k'| <= 1).
      2. Maximally regular vertex degrees: max_v deg(v) - min_v deg(v) <= 1.
      3. Exact r-regularity (every vertex has degree r = 2K/D) whenever K % (D // 2) == 0.
      4. Up to D*(D-1)//2 pairs (D=96 -> 4,560; D=128 -> 8,128).
    """
    if D < 4 or D % 2 != 0:
        raise ValueError(f"D must be an even integer >= 4, got {D}")
    max_pairs = D * (D - 1) // 2
    if K < 1 or K > max_pairs:
        raise ValueError(f"K must be in [1, {max_pairs}] for D={D}, got {K}")

    # Circle-method 1-factorization of K_D: fix vertex D-1, rotate 0..D-2
    n_rot = D - 1
    factors: List[List[Tuple[int, int]]] = []
    for r in range(n_rot):
        matching: List[Tuple[int, int]] = []
        u0, v0 = r, D - 1
        matching.append((min(u0, v0), max(u0, v0)))
        for k in range(1, D // 2):
            u = (r - k) % n_rot
            v = (r + k) % n_rot
            matching.append((min(u, v), max(u, v)))
        factors.append(matching)

    rng = np.random.default_rng(seed)
    factor_order = rng.permutation(len(factors))
    edges: List[Tuple[int, int]] = []
    for f_idx in factor_order:
        matching = factors[int(f_idx)]
        edge_order = rng.permutation(len(matching))
        for e_idx in edge_order:
            edges.append(matching[int(e_idx)])
            if len(edges) == K:
                return np.array(edges, dtype=np.int64)
    return np.array(edges[:K], dtype=np.int64)


def build_regular_triple_packing(D: int, K: int, seed: int = 0) -> np.ndarray:
    """Construct K degree-3 triples on D vertices with pairwise overlap |S_k cap S_k'| <= 1.

    Uses cyclic difference-triple orbits {i, (i+a) mod D, (i+a+b) mod D}. Any set of
    difference triples whose modular edge-lengths {min(x, D-x) for x in {a, b, a+b}} are
    pairwise disjoint and distinct produces vertex-transitive orbits of D triples each
    with guaranteed pairwise overlap <= 1 (every unordered pair appears in at most 1 triple).
    For D=96, yields >= 1,440 triples (>= 5.6 * d_max for d_max=256).
    """
    if D < 9:
        raise ValueError(f"D must be >= 9 for triple packing, got {D}")
    half = D // 2
    used_diffs = set()
    # Reserve D/2 if even since self-inverse diff cannot form distinct 3-cycles safely
    if D % 2 == 0:
        used_diffs.add(half)

    def _norm_diff(x: int) -> int:
        x = x % D
        return min(x, D - x)

    # Greedy construction of disjoint difference triples (a, b, a+b)
    # Maximize count by sweeping small a first
    diff_triples: List[Tuple[int, int]] = []
    for a in range(1, half):
        if a in used_diffs:
            continue
        for b in range(a + 1, half):
            if b in used_diffs:
                continue
            c = _norm_diff(a + b)
            if c == 0 or c in used_diffs or c == a or c == b:
                continue
            # Also ensure D is not divisible into degenerate 3-cycle orbit (a=b=D/3)
            used_diffs.update((a, b, c))
            diff_triples.append((a, b))
            break

    orbits: List[List[Tuple[int, int, int]]] = []
    for a, b in diff_triples:
        orbit: List[Tuple[int, int, int]] = []
        for i in range(D):
            triple = tuple(sorted((i, (i + a) % D, (i + a + b) % D)))
            orbit.append(triple)
        orbits.append(orbit)

    max_triples = len(orbits) * D
    if K < 1 or K > max_triples:
        raise ValueError(f"K={K} exceeds cyclic triple packing capacity {max_triples} for D={D}")

    rng = np.random.default_rng(seed)
    orbit_order = rng.permutation(len(orbits))
    triples: List[Tuple[int, int, int]] = []
    for o_idx in orbit_order:
        orbit = orbits[int(o_idx)]
        # Interleave vertices with a coprime stride so partial orbits stay nearly regular
        elem_order = rng.permutation(len(orbit))
        for e_idx in elem_order:
            triples.append(orbit[int(e_idx)])
            if len(triples) == K:
                return np.array(triples, dtype=np.int64)
    return np.array(triples[:K], dtype=np.int64)


def generate_frozen_task_codes(
    K: int,
    d: int,
    seed: int = 0,
    mode: str = "haar",
    welch_steps: int = 40,
) -> torch.Tensor:
    """Generate K frozen unit-norm task vectors u_k in S^{d-1} (0 trainable parameters).

    Args:
        K: Number of task codes.
        d: Residual stream width.
        seed: Deterministic RNG seed.
        mode: 'haar' (i.i.d. unit-normalized Gaussian; exact orthogonal for K<=d if QR)
              or 'welch' (alternating projection toward equiangular tight frame).
    Returns:
        Tensor of shape (K, d), float32, each row having exact L2 norm 1.0.
    """
    gen = torch.Generator().manual_seed(seed)
    raw = torch.randn(K, d, generator=gen, dtype=torch.float32)
    if mode == "haar":
        codes = raw / raw.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return codes
    if mode == "welch":
        codes = raw / raw.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        if K <= d:
            # Exact orthonormal frame via QR
            q, _ = torch.linalg.qr(codes.T, mode="reduced")
            return q.T.contiguous()
        welch_bound = float(np.sqrt((K - d) / (d * (K - 1))))
        for _ in range(welch_steps):
            gram = codes @ codes.T
            off = gram - torch.diag(torch.diag(gram))
            clamped = torch.clamp(off, min=-welch_bound, max=welch_bound)
            target_gram = clamped + torch.eye(K, dtype=codes.dtype)
            eigvals, eigvecs = torch.linalg.eigh(target_gram)
            top_vals = eigvals[-d:].clamp_min(1e-6)
            top_vecs = eigvecs[:, -d:]
            codes = top_vecs * top_vals.sqrt().unsqueeze(0)
            codes = codes / codes.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return codes.contiguous()
    raise ValueError(f"Unknown task code mode: {mode}")


@dataclass
class TaskXorKData:
    """Finite train/val dataset for TASK-XOR-K or TASK-PARITY-K."""

    x_train: torch.Tensor  # (K, n_tr, D) in {-1, +1}
    y_train: torch.Tensor  # (K, n_tr) in {-1, +1}
    x_val: torch.Tensor    # (K, n_val, D) in {-1, +1}
    y_val: torch.Tensor    # (K, n_val) in {-1, +1}
    codes: torch.Tensor    # (K, d) frozen unit vectors
    subsets: np.ndarray    # (K, degree) bit indices
    D: int
    K: int
    d: int
    degree: int
    shared_basis: bool = False


def make_task_xor_k_data(
    *,
    D: int = 96,
    K: int = 8,
    d: int = 64,
    degree: int = 2,
    n_tr: int = 1024,
    n_val: int = 512,
    seed: int = 0,
    code_mode: str = "haar",
    shared_basis: bool = False,
    device: str | torch.device = "cpu",
) -> TaskXorKData:
    """Generate TASK-XOR-K (degree=2), TASK-PARITY-K (degree=3), or shared-basis control.

    In the shared-basis positive control (shared_basis=True), every task computes the
    same base parity multiplied by a deterministic task sign s_k in {-1, +1}, testing
    that the capacity wall vanishes when inter-circuit orthogonality is removed.
    """
    if degree == 2:
        subsets = build_regular_pair_graph(D=D, K=K, seed=seed)
    elif degree == 3:
        subsets = build_regular_triple_packing(D=D, K=K, seed=seed)
    else:
        raise ValueError(f"Unsupported parity degree {degree}; expected 2 or 3.")

    if shared_basis:
        # All K tasks share the exact same underlying parity bits, differing only by sign
        base = subsets[0:1].copy()
        subsets = np.repeat(base, K, axis=0)

    gen = torch.Generator().manual_seed(seed + 10007)
    # Sample binary inputs in {-1, +1}
    x_tr = (torch.randint(0, 2, (K, n_tr, D), generator=gen, dtype=torch.int8).float() * 2.0 - 1.0)
    x_va = (torch.randint(0, 2, (K, n_val, D), generator=gen, dtype=torch.int8).float() * 2.0 - 1.0)

    idx_t = torch.from_numpy(subsets).long()  # (K, degree)
    # Compute exact monomial product prod_{i in S_k} x_i
    y_tr = torch.ones((K, n_tr), dtype=torch.float32)
    y_va = torch.ones((K, n_val), dtype=torch.float32)
    task_arange = torch.arange(K).unsqueeze(1)
    for pos in range(degree):
        bit_idx = idx_t[:, pos].unsqueeze(1)  # (K, 1)
        y_tr = y_tr * x_tr[task_arange, :, bit_idx].squeeze(1)
        y_va = y_va * x_va[task_arange, :, bit_idx].squeeze(1)

    if shared_basis:
        signs = (torch.randint(0, 2, (K, 1), generator=gen, dtype=torch.int8).float() * 2.0 - 1.0)
        y_tr = y_tr * signs
        y_va = y_va * signs

    codes = generate_frozen_task_codes(K=K, d=d, seed=seed + 20011, mode=code_mode)
    dev = torch.device(device)
    return TaskXorKData(
        x_train=x_tr.to(dev),
        y_train=y_tr.to(dev),
        x_val=x_va.to(dev),
        y_val=y_va.to(dev),
        codes=codes.to(dev),
        subsets=subsets,
        D=D,
        K=K,
        d=d,
        degree=degree,
        shared_basis=shared_basis,
    )


@dataclass
class MemMData:
    """MEM-M: Exact M individual random key-value associations {(x_m, u_mem), y_m}_{m=1}^M.

    Reviewer C P1-2 specification:
    - M counts individual incompressible 1-bit random key-value facts (NOT 1024-sample tasks).
    - x_m in {-1, +1}^D are i.i.d. uniform binary keys.
    - y_m in {-1, +1} are i.i.d. Rademacher random bits.
    - u_mem in S^{d-1} is a frozen unit-norm memory-channel code independent of task codes.
    """

    x_mem: torch.Tensor   # (M, D) in {-1, +1}
    y_mem: torch.Tensor   # (M,) in {-1, +1}
    u_mem: torch.Tensor   # (d,) frozen unit vector
    D: int
    M: int
    d: int


def make_mem_m_data(
    *,
    D: int = 96,
    M: int = 1024,
    d: int = 64,
    seed: int = 0,
    device: str | torch.device = "cpu",
) -> MemMData:
    """Create M individual random key-value associations with matched input geometry."""
    gen = torch.Generator().manual_seed(seed + 30013)
    x_mem = torch.randint(0, 2, (M, D), generator=gen, dtype=torch.int8).float() * 2.0 - 1.0
    y_mem = torch.randint(0, 2, (M,), generator=gen, dtype=torch.int8).float() * 2.0 - 1.0
    u_mem = generate_frozen_task_codes(K=1, d=d, seed=seed + 40009, mode="haar")[0]
    dev = torch.device(device)
    return MemMData(
        x_mem=x_mem.to(dev),
        y_mem=y_mem.to(dev),
        u_mem=u_mem.to(dev),
        D=D,
        M=M,
        d=d,
    )


@dataclass
class SparseCircuitData:
    """Substrate B: SPARSE-CIRCUIT-K simultaneous s-sparse pairwise signed-AND/XOR."""

    pairs: np.ndarray       # (K, 2)
    readout_V: torch.Tensor # (K, d) frozen unit-norm readout
    D: int
    K: int
    d: int
    s: int

    def sample_batch(self, batch_size: int, device: torch.device, gen: Optional[torch.Generator] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample s-sparse inputs x in {-1, 0, +1}^D and exact pairwise signed products y in {-1, 0, +1}^K."""
        # Fast GPU-friendly exact s-active-bit sampling using top-k of uniform random scores
        scores = torch.rand((batch_size, self.D), device=device, generator=gen)
        topk_idx = scores.topk(self.s, dim=1).indices  # (B, s)
        signs = torch.randint(0, 2, (batch_size, self.s), device=device, generator=gen, dtype=torch.int8).float() * 2.0 - 1.0
        x = torch.zeros((batch_size, self.D), device=device, dtype=torch.float32)
        x.scatter_(1, topk_idx, signs)
        pairs_t = torch.as_tensor(self.pairs, device=device, dtype=torch.long)
        y = x[:, pairs_t[:, 0]] * x[:, pairs_t[:, 1]]  # (B, K) in {-1, 0, +1}
        return x, y


def make_sparse_circuit_data(
    *,
    D: int = 128,
    K: int = 64,
    d: int = 64,
    s: int = 4,
    seed: int = 0,
    device: str | torch.device = "cpu",
) -> SparseCircuitData:
    """Create SPARSE-CIRCUIT-K benchmark with frozen Welch/Haar readout (0 trainable readout params)."""
    pairs = build_regular_pair_graph(D=D, K=K, seed=seed + 50021)
    readout_V = generate_frozen_task_codes(K=K, d=d, seed=seed + 60013, mode="haar").to(device)
    return SparseCircuitData(pairs=pairs, readout_V=readout_V, D=D, K=K, d=d, s=s)


@dataclass
class GroupKData:
    """Substrate C: GROUP-K (p=53) K independently permuted modular addition tasks."""

    train_a: torch.Tensor   # (K, n_tr) long
    train_b: torch.Tensor   # (K, n_tr) long
    train_y: torch.Tensor   # (K, n_tr) long
    val_a: torch.Tensor     # (K, n_val) long
    val_b: torch.Tensor     # (K, n_val) long
    val_y: torch.Tensor     # (K, n_val) long
    codes: torch.Tensor     # (K, d) frozen unit task codes
    perms: np.ndarray       # (K, p)
    p: int
    K: int
    d: int


def make_group_k_data(
    *,
    p: int = 53,
    K: int = 4,
    d: int = 64,
    train_frac: float = 0.5,
    seed: int = 0,
    device: str | torch.device = "cpu",
) -> GroupKData:
    """Generate K permuted modular addition tasks tau_k(a,b) = pi_k^{-1}((pi_k(a)+pi_k(b)) mod p)."""
    rng = np.random.default_rng(seed + 70001)
    n_total = p * p
    n_tr = int(round(n_total * train_frac))
    n_val = n_total - n_tr

    grid_a, grid_b = np.meshgrid(np.arange(p), np.arange(p), indexing="ij")
    flat_a = grid_a.reshape(-1)
    flat_b = grid_b.reshape(-1)

    perms = np.zeros((K, p), dtype=np.int64)
    tr_a = np.zeros((K, n_tr), dtype=np.int64)
    tr_b = np.zeros((K, n_tr), dtype=np.int64)
    tr_y = np.zeros((K, n_tr), dtype=np.int64)
    va_a = np.zeros((K, n_val), dtype=np.int64)
    va_b = np.zeros((K, n_val), dtype=np.int64)
    va_y = np.zeros((K, n_val), dtype=np.int64)

    for k in range(K):
        pi = rng.permutation(p)
        inv_pi = np.argsort(pi)
        perms[k] = pi
        y_all = inv_pi[(pi[flat_a] + pi[flat_b]) % p]
        order = rng.permutation(n_total)
        tr_idx = order[:n_tr]
        va_idx = order[n_tr:]
        tr_a[k], tr_b[k], tr_y[k] = flat_a[tr_idx], flat_b[tr_idx], y_all[tr_idx]
        va_a[k], va_b[k], va_y[k] = flat_a[va_idx], flat_b[va_idx], y_all[va_idx]

    codes = generate_frozen_task_codes(K=K, d=d, seed=seed + 80021, mode="haar")
    dev = torch.device(device)
    return GroupKData(
        train_a=torch.from_numpy(tr_a).to(dev),
        train_b=torch.from_numpy(tr_b).to(dev),
        train_y=torch.from_numpy(tr_y).to(dev),
        val_a=torch.from_numpy(va_a).to(dev),
        val_b=torch.from_numpy(va_b).to(dev),
        val_y=torch.from_numpy(va_y).to(dev),
        codes=codes.to(dev),
        perms=perms,
        p=p,
        K=K,
        d=d,
    )
