"""High-throughput GPU/CPU training engines for POLYGROK v1.1 substrates.

Supports:
- Batched TASK-XOR-K / TASK-PARITY-K (with/without LayerNorm, post-grok t_eq tracking,
  per-task accuracy histograms for SSB Gini & Hartigan dip, and optional checkpointing).
- Batched MEM-M exact random key-value memorization capacity sweeps.
- Joint TASK-XOR-K + MEM-M crowding (explicit 50/50 batch-sampling ratio).
- SPARSE-CIRCUIT-K simultaneous s-sparse computation-in-superposition.
- GROUP-K (p=53) 1L vs 2L Transformer with Layer-1 activation-patching mediation.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from polygrok.metrics import (
    EquilibriumTracker,
    compute_dds,
    compute_sgld_llc,
    conditional_activation_rank,
    gini_coefficient,
    hartigan_dip_test,
    spectral_metrics,
)
from polygrok.models import (
    BatchedTwoBlockResidualMLP,
    GroupKTransformer,
    SparseCircuitMLP,
    TwoBlockResidualMLP,
)
from polygrok.tasks import (
    GroupKData,
    MemMData,
    SparseCircuitData,
    TaskXorKData,
    make_group_k_data,
    make_mem_m_data,
    make_sparse_circuit_data,
    make_task_xor_k_data,
)


def _eval_batched_xor_k(
    model: BatchedTwoBlockResidualMLP,
    datasets: List[TaskXorKData],
    device: torch.device,
    use_bf16: bool = True,
) -> Tuple[List[float], List[float], List[float], List[float], List[List[float]]]:
    """Evaluate train/val loss, mean acc, and per-task val accuracies for every model slot."""
    M = len(datasets)
    model.eval()
    tr_accs, va_accs, tr_losses, va_losses = [], [], [], []
    per_task_vals: List[List[float]] = []
    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if (use_bf16 and device.type == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8)
        else torch.no_grad()
    )
    with torch.no_grad():
        for m, ds in enumerate(datasets):
            # Evaluate single slot via batched slice for exactness without padding mismatch across K
            K = ds.K
            # Subsample up to 256 samples/task for fast eval if K*n_tr is huge
            n_tr_eval = min(ds.x_train.shape[1], max(64, 4096 // max(K, 1)))
            n_va_eval = min(ds.x_val.shape[1], max(64, 4096 // max(K, 1)))
            x_tr = ds.x_train[:, :n_tr_eval, :].reshape(-1, ds.D)
            y_tr = ds.y_train[:, :n_tr_eval].reshape(-1)
            u_tr = ds.codes.unsqueeze(1).expand(K, n_tr_eval, ds.d).reshape(-1, ds.d)

            x_va = ds.x_val[:, :n_va_eval, :].reshape(-1, ds.D)
            y_va = ds.y_val[:, :n_va_eval].reshape(-1)
            u_va = ds.codes.unsqueeze(1).expand(K, n_va_eval, ds.d).reshape(-1, ds.d)

            # Forward through slot m weights directly
            def _fwd_slot(x_in: torch.Tensor, u_in: torch.Tensor) -> torch.Tensor:
                h0 = x_in @ model.W_x[m] + math.sqrt(model.d) * u_in
                if model.use_layernorm:
                    n1 = F.layer_norm(h0, (model.d,), model.ln1_g[m, 0], model.ln1_b[m, 0])
                else:
                    n1 = h0
                h1 = h0 + F.gelu(n1 @ model.W_in_1[m] + model.b_1[m, 0]) @ model.W_out_1[m]
                if model.use_layernorm:
                    n2 = F.layer_norm(h1, (model.d,), model.ln2_g[m, 0], model.ln2_b[m, 0])
                else:
                    n2 = h1
                h2 = h1 + F.gelu(n2 @ model.W_in_2[m] + model.b_2[m, 0]) @ model.W_out_2[m]
                if model.use_layernorm:
                    nf = F.layer_norm(h2, (model.d,), model.lnf_g[m, 0], model.lnf_b[m, 0])
                else:
                    nf = h2
                return (nf @ model.w_head[m]).squeeze(-1) + model.b_head[m]

            with amp_ctx:
                # Chunk if large
                chunk = 8192
                tr_logits_list = [_fwd_slot(x_tr[i : i + chunk], u_tr[i : i + chunk]) for i in range(0, x_tr.shape[0], chunk)]
                va_logits_list = [_fwd_slot(x_va[i : i + chunk], u_va[i : i + chunk]) for i in range(0, x_va.shape[0], chunk)]
                tr_logits = torch.cat(tr_logits_list, dim=0).float()
                va_logits = torch.cat(va_logits_list, dim=0).float()

            tr_loss = float(F.binary_cross_entropy_with_logits(tr_logits, (y_tr + 1.0) * 0.5).item())
            va_loss = float(F.binary_cross_entropy_with_logits(va_logits, (y_va + 1.0) * 0.5).item())
            tr_acc = float(((tr_logits > 0.0) == (y_tr > 0.0)).float().mean().item())
            va_correct = ((va_logits > 0.0) == (y_va > 0.0)).float().view(K, n_va_eval)
            task_accs = va_correct.mean(dim=1).cpu().tolist()
            va_acc = float(np.mean(task_accs))

            tr_accs.append(tr_acc)
            va_accs.append(va_acc)
            tr_losses.append(tr_loss)
            va_losses.append(va_loss)
            per_task_vals.append([round(float(a), 4) for a in task_accs])
    model.train()
    return tr_accs, va_accs, tr_losses, va_losses, per_task_vals


def train_batched_xor_k(
    configs: List[Dict[str, Any]],
    *,
    D: int = 96,
    d: int = 64,
    degree: int = 2,
    n_tr: int = 1024,
    n_val: int = 512,
    steps: int = 40_000,
    batch_size: int = 1024,
    lr: float = 2e-3,
    weight_decay: float = 0.5,
    use_layernorm: bool = True,
    eval_every: int = 1000,
    eq_post_grok_steps: int = 12_000,
    eq_window_steps: int = 10_000,
    compute_dds_at_transitions: bool = False,
    device: str | torch.device = "cpu",
    use_bf16: bool = True,
    deadline_monotonic: Optional[float] = None,
) -> Tuple[List[Dict[str, Any]], BatchedTwoBlockResidualMLP]:
    """Train a batch of independent TASK-XOR-K models (same D, d, LN, WD; arbitrary K & seeds).

    Continuously tracks spectral rank across t_mem -> t_grok -> t_eq,
    normalizing W_in_1 saturation against min(d, D+K).
    """
    dev = torch.device(device)
    M = len(configs)
    seeds = [int(c["seed"]) for c in configs]

    datasets: List[TaskXorKData] = []
    flat_x: List[torch.Tensor] = []
    flat_y: List[torch.Tensor] = []
    flat_u: List[torch.Tensor] = []
    for cfg in configs:
        ds = make_task_xor_k_data(
            D=D,
            K=int(cfg["K"]),
            d=d,
            degree=degree,
            n_tr=int(cfg.get("n_tr", n_tr)),
            n_val=int(cfg.get("n_val", n_val)),
            seed=int(cfg["seed"]),
            code_mode=str(cfg.get("code_mode", "haar")),
            shared_basis=bool(cfg.get("shared_basis", False)),
            device=dev,
        )
        datasets.append(ds)
        K_i = ds.K
        n_i = ds.x_train.shape[1]
        flat_x.append(ds.x_train.reshape(K_i * n_i, D))
        flat_y.append(((ds.y_train.reshape(K_i * n_i) + 1.0) * 0.5))
        flat_u.append(ds.codes.unsqueeze(1).expand(K_i, n_i, d).reshape(K_i * n_i, d))

    model = BatchedTwoBlockResidualMLP(
        num_models=M,
        D=D,
        d=d,
        use_layernorm=use_layernorm,
        seeds=seeds,
    ).to(dev)

    # Decoupled weight decay on weight matrices only (not biases/LN)
    decay_params = [model.W_x, model.W_in_1, model.W_out_1, model.W_in_2, model.W_out_2, model.w_head]
    nodecay_params = [p for p in model.parameters() if not any(p is dp for dp in decay_params)]
    opt = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.98),
    )

    trackers = [EquilibriumTracker(eq_window_steps=eq_window_steps) for _ in range(M)]
    dds_records: List[Dict[str, Any]] = [{} for _ in range(M)]
    act_records: List[Dict[str, Any]] = [{} for _ in range(M)]
    mem_captured = [False] * M
    grok_captured = [False] * M
    grok_step_slot: List[Optional[int]] = [None] * M

    def _record_eval(step_idx: int) -> List[List[float]]:
        tr_accs, va_accs, tr_losses, va_losses, per_task_vals = _eval_batched_xor_k(
            model, datasets, dev, use_bf16=use_bf16
        )
        for m in range(M):
            K_m = datasets[m].K
            mats = model.spectral_weight_matrices(m)
            spec = {
                "W_in_1": spectral_metrics(mats["W_in_1"], max_rank_bound=D + K_m),
                "W_out_1": spectral_metrics(mats["W_out_1"], max_rank_bound=d),
                "W_in_2": spectral_metrics(mats["W_in_2"], max_rank_bound=d),
                "W_out_2": spectral_metrics(mats["W_out_2"], max_rank_bound=d),
            }
            trackers[m].record(step_idx, tr_accs[m], va_accs[m], tr_losses[m], va_losses[m], spec)

            if compute_dds_at_transitions:
                if not mem_captured[m] and tr_accs[m] >= 0.98 and va_accs[m] <= 0.60:
                    mem_captured[m] = True
                    single = model.extract_single_model(m)
                    n_s = min(128, flat_x[m].shape[0])
                    dds_records[m]["mem"] = compute_dds(
                        single, flat_x[m][:n_s], flat_u[m][:n_s], datasets[m].y_train.reshape(-1)[:n_s], n_samples=n_s
                    )
                    act_records[m]["mem"] = conditional_activation_rank(single, datasets[m].x_val, datasets[m].codes)
                if not grok_captured[m] and va_accs[m] >= 0.95:
                    grok_captured[m] = True
                    grok_step_slot[m] = step_idx
                    single = model.extract_single_model(m)
                    n_s = min(128, flat_x[m].shape[0])
                    dds_records[m]["grok"] = compute_dds(
                        single, flat_x[m][:n_s], flat_u[m][:n_s], datasets[m].y_train.reshape(-1)[:n_s], n_samples=n_s
                    )
                    act_records[m]["grok"] = conditional_activation_rank(single, datasets[m].x_val, datasets[m].codes)
            else:
                if grok_step_slot[m] is None and va_accs[m] >= 0.95:
                    grok_step_slot[m] = step_idx
        return per_task_vals

    t0 = time.monotonic()
    last_per_task = _record_eval(0)
    use_amp = use_bf16 and dev.type == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8

    # Pre-allocate batch buffers on GPU for zero allocation overhead
    x_buf = torch.empty((M, batch_size, D), device=dev, dtype=torch.float32)
    u_buf = torch.empty((M, batch_size, d), device=dev, dtype=torch.float32)
    y_buf = torch.empty((M, batch_size), device=dev, dtype=torch.float32)
    pool_sizes = [fx.shape[0] for fx in flat_x]

    actual_steps = 0
    early_eval_steps = {100, 200, 400, 600, 800}
    for step in range(1, steps + 1):
        for m in range(M):
            idx = torch.randint(0, pool_sizes[m], (batch_size,), device=dev)
            x_buf[m] = flat_x[m][idx]
            u_buf[m] = flat_u[m][idx]
            y_buf[m] = flat_y[m][idx]

        opt.zero_grad(set_to_none=True)
        if use_amp:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x_buf, u_buf)
                loss = F.binary_cross_entropy_with_logits(logits, y_buf, reduction="mean") * M
        else:
            logits = model(x_buf, u_buf)
            loss = F.binary_cross_entropy_with_logits(logits, y_buf, reduction="mean") * M

        loss.backward()
        opt.step()
        actual_steps = step

        if step in early_eval_steps or step % eval_every == 0 or step == steps:
            last_per_task = _record_eval(step)
            # Early exit if EVERY model in batch has grokked AND finished post-grok equilibrium window
            if all(
                gs is not None and (step - gs) >= eq_post_grok_steps
                for gs in grok_step_slot
            ):
                break
            if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
                break

    elapsed = round(time.monotonic() - t0, 2)
    results: List[Dict[str, Any]] = []
    for m, cfg in enumerate(configs):
        summary = trackers[m].summarize()
        # Capture final DDS/activation rank at equilibrium if requested
        if compute_dds_at_transitions:
            single = model.extract_single_model(m)
            n_s = min(128, flat_x[m].shape[0])
            dds_records[m]["eq"] = compute_dds(
                single, flat_x[m][:n_s], flat_u[m][:n_s], datasets[m].y_train.reshape(-1)[:n_s], n_samples=n_s
            )
            act_records[m]["eq"] = conditional_activation_rank(single, datasets[m].x_val, datasets[m].codes)

        per_task = last_per_task[m]
        gini = gini_coefficient(per_task)
        dip = hartigan_dip_test(per_task, n_boot=400, seed=int(cfg["seed"])) if len(per_task) >= 4 else {"dip": 0.0, "p_value": 1.0}
        win_indices = [i for i, a in enumerate(per_task) if a >= 0.90]
        rec = {
            "config": {
                **cfg,
                "D": D,
                "d": d,
                "degree": degree,
                "n_tr": int(cfg.get("n_tr", n_tr)),
                "n_val": int(cfg.get("n_val", n_val)),
                "lr": lr,
                "weight_decay": weight_decay,
                "use_layernorm": use_layernorm,
                "steps_planned": steps,
                "steps_executed": actual_steps,
            },
            "elapsed_sec": elapsed,
            "summary": summary,
            "ssb": {
                "gini": round(gini, 5),
                "hartigan_dip": round(dip["dip"], 5),
                "hartigan_p": round(dip["p_value"], 5),
                "n_winning_tasks": len(win_indices),
                "win_fraction": round(len(win_indices) / max(len(per_task), 1), 4),
                "win_indices": win_indices[:64],
                "per_task_val_accs": per_task if len(per_task) <= 128 else per_task[:128],
            },
            "dds": dds_records[m],
            "cond_act_rank": act_records[m],
        }
        results.append(rec)
    return results, model


def train_batched_mem_m(
    configs: List[Dict[str, Any]],
    *,
    D: int = 96,
    d: int = 64,
    steps: int = 12_000,
    batch_size: int = 1024,
    lr: float = 3e-3,
    weight_decay: float = 0.01,
    use_layernorm: bool = True,
    eval_every: int = 1000,
    device: str | torch.device = "cpu",
    use_bf16: bool = True,
    deadline_monotonic: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Train matched-architecture 2-block residual MLPs on MEM-M (M individual random KV bits)."""
    dev = torch.device(device)
    M_models = len(configs)
    seeds = [int(c["seed"]) for c in configs]
    datasets: List[MemMData] = [
        make_mem_m_data(D=D, M=int(c["M"]), d=d, seed=int(c["seed"]), device=dev)
        for c in configs
    ]

    model = BatchedTwoBlockResidualMLP(
        num_models=M_models, D=D, d=d, use_layernorm=use_layernorm, seeds=seeds
    ).to(dev)
    decay_params = [model.W_x, model.W_in_1, model.W_out_1, model.W_in_2, model.W_out_2, model.w_head]
    nodecay_params = [p for p in model.parameters() if not any(p is dp for dp in decay_params)]
    opt = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": weight_decay}, {"params": nodecay_params, "weight_decay": 0.0}],
        lr=lr,
        betas=(0.9, 0.98),
    )

    x_buf = torch.empty((M_models, batch_size, D), device=dev)
    u_buf = torch.empty((M_models, batch_size, d), device=dev)
    y_buf = torch.empty((M_models, batch_size), device=dev)
    for m, ds in enumerate(datasets):
        u_buf[m] = ds.u_mem.unsqueeze(0).expand(batch_size, d)

    use_amp = use_bf16 and dev.type == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8
    best_accs = [0.0] * M_models
    final_accs = [0.0] * M_models
    t0 = time.monotonic()

    def _eval_mem() -> List[float]:
        model.eval()
        accs = []
        with torch.no_grad():
            for m, ds in enumerate(datasets):
                chunk = 8192
                correct = 0
                total = ds.M
                for i in range(0, total, chunk):
                    xb = ds.x_mem[i : i + chunk]
                    yb = ds.y_mem[i : i + chunk]
                    ub = ds.u_mem.unsqueeze(0).expand(xb.shape[0], d)
                    h0 = xb @ model.W_x[m] + math.sqrt(d) * ub
                    n1 = F.layer_norm(h0, (d,), model.ln1_g[m, 0], model.ln1_b[m, 0]) if use_layernorm else h0
                    h1 = h0 + F.gelu(n1 @ model.W_in_1[m] + model.b_1[m, 0]) @ model.W_out_1[m]
                    n2 = F.layer_norm(h1, (d,), model.ln2_g[m, 0], model.ln2_b[m, 0]) if use_layernorm else h1
                    h2 = h1 + F.gelu(n2 @ model.W_in_2[m] + model.b_2[m, 0]) @ model.W_out_2[m]
                    nf = F.layer_norm(h2, (d,), model.lnf_g[m, 0], model.lnf_b[m, 0]) if use_layernorm else h2
                    logits = (nf @ model.w_head[m]).squeeze(-1) + model.b_head[m]
                    correct += int(((logits > 0.0) == (yb > 0.0)).sum().item())
                accs.append(correct / max(total, 1))
        model.train()
        return accs

    actual_steps = 0
    for step in range(1, steps + 1):
        for m, ds in enumerate(datasets):
            idx = torch.randint(0, ds.M, (batch_size,), device=dev)
            x_buf[m] = ds.x_mem[idx]
            y_buf[m] = (ds.y_mem[idx] + 1.0) * 0.5

        opt.zero_grad(set_to_none=True)
        if use_amp:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x_buf, u_buf)
                loss = F.binary_cross_entropy_with_logits(logits, y_buf, reduction="mean") * M_models
        else:
            logits = model(x_buf, u_buf)
            loss = F.binary_cross_entropy_with_logits(logits, y_buf, reduction="mean") * M_models
        loss.backward()
        opt.step()
        actual_steps = step

        if step % eval_every == 0 or step == steps:
            accs = _eval_mem()
            for m in range(M_models):
                best_accs[m] = max(best_accs[m], accs[m])
                final_accs[m] = accs[m]
            if all(a >= 0.99 for a in accs):
                break
            if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
                break

    elapsed = round(time.monotonic() - t0, 2)
    out: List[Dict[str, Any]] = []
    for m, cfg in enumerate(configs):
        mats = model.spectral_weight_matrices(m)
        out.append(
            {
                "config": {
                    **cfg,
                    "D": D,
                    "d": d,
                    "lr": lr,
                    "weight_decay": weight_decay,
                    "use_layernorm": use_layernorm,
                    "steps_executed": actual_steps,
                    "unit_definition": "M individual random 1-bit key-value associations",
                },
                "elapsed_sec": elapsed,
                "best_mem_acc": round(best_accs[m], 5),
                "final_mem_acc": round(final_accs[m], 5),
                "memorized_95": best_accs[m] >= 0.95,
                "spectra": {
                    k: spectral_metrics(v) for k, v in mats.items()
                },
            }
        )
    return out


def train_joint_crowding_batch(
    configs: List[Dict[str, Any]],
    *,
    D: int = 96,
    d: int = 64,
    n_tr: int = 1024,
    n_val: int = 512,
    steps: int = 35_000,
    batch_size: int = 1024,
    alg_mem_batch_ratio: float = 0.5,
    lr: float = 2e-3,
    weight_decay: float = 0.3,
    use_layernorm: bool = True,
    eval_every: int = 2000,
    device: str | torch.device = "cpu",
    use_bf16: bool = True,
    deadline_monotonic: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Burst B08: Joint TASK-XOR-K + MEM-M co-training with explicit 50/50 batch ratio."""
    dev = torch.device(device)
    M_models = len(configs)
    seeds = [int(c["seed"]) for c in configs]
    b_alg = int(round(batch_size * alg_mem_batch_ratio))
    b_mem = batch_size - b_alg

    alg_sets = [
        make_task_xor_k_data(D=D, K=int(c["K"]), d=d, degree=2, n_tr=n_tr, n_val=n_val, seed=int(c["seed"]), device=dev)
        for c in configs
    ]
    mem_sets = [
        make_mem_m_data(D=D, M=max(1, int(c["M"])), d=d, seed=int(c["seed"]) + 555, device=dev)
        for c in configs
    ]
    has_mem = [int(c["M"]) > 0 for c in configs]

    flat_ax = [ds.x_train.reshape(-1, D) for ds in alg_sets]
    flat_ay = [(ds.y_train.reshape(-1) + 1.0) * 0.5 for ds in alg_sets]
    flat_au = [ds.codes.unsqueeze(1).expand(ds.K, ds.x_train.shape[1], d).reshape(-1, d) for ds in alg_sets]

    model = BatchedTwoBlockResidualMLP(M_models, D=D, d=d, use_layernorm=use_layernorm, seeds=seeds).to(dev)
    decay_params = [model.W_x, model.W_in_1, model.W_out_1, model.W_in_2, model.W_out_2, model.w_head]
    nodecay_params = [p for p in model.parameters() if not any(p is dp for dp in decay_params)]
    opt = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": weight_decay}, {"params": nodecay_params, "weight_decay": 0.0}],
        lr=lr,
        betas=(0.9, 0.98),
    )

    x_buf = torch.empty((M_models, batch_size, D), device=dev)
    u_buf = torch.empty((M_models, batch_size, d), device=dev)
    y_buf = torch.empty((M_models, batch_size), device=dev)
    use_amp = use_bf16 and dev.type == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8
    t0 = time.monotonic()

    best_alg_val = [0.0] * M_models
    best_mem_acc = [0.0] * M_models
    last_per_task: List[List[float]] = [[] for _ in range(M_models)]
    grok_steps: List[Optional[int]] = [None] * M_models

    def _eval_joint(step_i: int) -> None:
        _, va_accs, _, _, per_task = _eval_batched_xor_k(model, alg_sets, dev, use_bf16=use_bf16)
        model.eval()
        with torch.no_grad():
            for m in range(M_models):
                last_per_task[m] = per_task[m]
                best_alg_val[m] = max(best_alg_val[m], va_accs[m])
                if grok_steps[m] is None and va_accs[m] >= 0.95:
                    grok_steps[m] = step_i
                if has_mem[m]:
                    ds = mem_sets[m]
                    n_e = min(ds.M, 4096)
                    xb = ds.x_mem[:n_e]
                    yb = ds.y_mem[:n_e]
                    ub = ds.u_mem.unsqueeze(0).expand(n_e, d)
                    h0 = xb @ model.W_x[m] + math.sqrt(d) * ub
                    n1 = F.layer_norm(h0, (d,), model.ln1_g[m, 0], model.ln1_b[m, 0]) if use_layernorm else h0
                    h1 = h0 + F.gelu(n1 @ model.W_in_1[m] + model.b_1[m, 0]) @ model.W_out_1[m]
                    n2 = F.layer_norm(h1, (d,), model.ln2_g[m, 0], model.ln2_b[m, 0]) if use_layernorm else h1
                    h2 = h1 + F.gelu(n2 @ model.W_in_2[m] + model.b_2[m, 0]) @ model.W_out_2[m]
                    nf = F.layer_norm(h2, (d,), model.lnf_g[m, 0], model.lnf_b[m, 0]) if use_layernorm else h2
                    logits = (nf @ model.w_head[m]).squeeze(-1) + model.b_head[m]
                    m_acc = float(((logits > 0.0) == (yb > 0.0)).float().mean().item())
                    best_mem_acc[m] = max(best_mem_acc[m], m_acc)
                else:
                    best_mem_acc[m] = 1.0
        model.train()

    actual_steps = 0
    for step in range(1, steps + 1):
        for m in range(M_models):
            if has_mem[m]:
                ia = torch.randint(0, flat_ax[m].shape[0], (b_alg,), device=dev)
                im = torch.randint(0, mem_sets[m].M, (b_mem,), device=dev)
                x_buf[m, :b_alg] = flat_ax[m][ia]
                u_buf[m, :b_alg] = flat_au[m][ia]
                y_buf[m, :b_alg] = flat_ay[m][ia]
                x_buf[m, b_alg:] = mem_sets[m].x_mem[im]
                u_buf[m, b_alg:] = mem_sets[m].u_mem.unsqueeze(0).expand(b_mem, d)
                y_buf[m, b_alg:] = (mem_sets[m].y_mem[im] + 1.0) * 0.5
            else:
                ia = torch.randint(0, flat_ax[m].shape[0], (batch_size,), device=dev)
                x_buf[m] = flat_ax[m][ia]
                u_buf[m] = flat_au[m][ia]
                y_buf[m] = flat_ay[m][ia]

        opt.zero_grad(set_to_none=True)
        if use_amp:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x_buf, u_buf)
                loss = F.binary_cross_entropy_with_logits(logits, y_buf, reduction="mean") * M_models
        else:
            logits = model(x_buf, u_buf)
            loss = F.binary_cross_entropy_with_logits(logits, y_buf, reduction="mean") * M_models
        loss.backward()
        opt.step()
        actual_steps = step

        if step % eval_every == 0 or step == steps:
            _eval_joint(step)
            if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
                break

    elapsed = round(time.monotonic() - t0, 2)
    results = []
    for m, cfg in enumerate(configs):
        pt = last_per_task[m]
        gini = gini_coefficient(pt)
        dip = hartigan_dip_test(pt, n_boot=300, seed=int(cfg["seed"])) if len(pt) >= 4 else {"dip": 0.0, "p_value": 1.0}
        mats = model.spectral_weight_matrices(m)
        results.append(
            {
                "config": {
                    **cfg,
                    "D": D,
                    "d": d,
                    "alg_mem_batch_ratio": alg_mem_batch_ratio,
                    "weight_decay": weight_decay,
                    "steps_executed": actual_steps,
                },
                "elapsed_sec": elapsed,
                "best_alg_val_acc": round(best_alg_val[m], 5),
                "best_mem_acc": round(best_mem_acc[m], 5),
                "alg_grokked": best_alg_val[m] >= 0.95,
                "t_grok": grok_steps[m],
                "ssb_gini": round(gini, 5),
                "ssb_dip": round(dip["dip"], 5),
                "ssb_dip_p": round(dip["p_value"], 5),
                "spectra": {k: spectral_metrics(v) for k, v in mats.items()},
            }
        )
    return results


def train_sparse_circuit(
    *,
    D: int = 128,
    K: int = 64,
    d: int = 64,
    s: int = 4,
    steps: int = 12_000,
    batch_size: int = 2048,
    lr: float = 2e-3,
    weight_decay: float = 1e-2,
    seed: int = 0,
    device: str | torch.device = "cpu",
) -> Dict[str, Any]:
    """Train Substrate B (SPARSE-CIRCUIT-K) with active-weighted MSE for sparse signed-AND/XOR."""
    dev = torch.device(device)
    torch.manual_seed(seed)
    ds = make_sparse_circuit_data(D=D, K=K, d=d, s=s, seed=seed, device=dev)
    model = SparseCircuitMLP(D=D, d=d, readout_V=ds.readout_V).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    gen = torch.Generator(device=dev).manual_seed(seed + 1234)
    t0 = time.monotonic()
    # Active-entry probability p_act = s*(s-1)/(D*(D-1)); upweight active entries so zero-prediction isn't optimal
    p_act = (s * (s - 1)) / (D * (D - 1))
    pos_weight = min(50.0, 0.5 / max(p_act, 1e-4))

    for step in range(1, steps + 1):
        x, y = ds.sample_batch(batch_size, dev, gen=gen)
        opt.zero_grad(set_to_none=True)
        pred = model(x)
        weights = torch.where(y != 0, pos_weight, 1.0)
        loss = (weights * (pred - y).pow(2)).mean()
        loss.backward()
        opt.step()

    # Evaluate on fresh 8192-sample batch
    model.eval()
    with torch.no_grad():
        xv, yv = ds.sample_batch(8192, dev, gen=gen)
        pv = model(xv)
        active_mask = yv != 0
        inactive_mask = ~active_mask
        active_sign_acc = float(((pv[active_mask] * yv[active_mask]) > 0.0).float().mean().item()) if active_mask.any() else 0.0
        active_mse = float((pv[active_mask] - yv[active_mask]).pow(2).mean().item()) if active_mask.any() else 1.0
        inactive_mse = float(pv[inactive_mask].pow(2).mean().item())
        # R^2 on active outputs
        var_act = float(yv[active_mask].var().item()) if active_mask.any() else 1.0
        active_r2 = 1.0 - active_mse / max(var_act, 1e-9)
        # Strict thresholding accuracy: |pred| > 0.5 when active & right sign, |pred| < 0.5 when inactive
        active_exact = float(((pv[active_mask] * yv[active_mask]) > 0.5).float().mean().item()) if active_mask.any() else 0.0
        inactive_exact = float((pv[inactive_mask].abs() < 0.5).float().mean().item())

    return {
        "config": {"D": D, "K": K, "d": d, "s": s, "steps": steps, "seed": seed},
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "active_sign_acc": round(active_sign_acc, 5),
        "active_exact_acc": round(active_exact, 5),
        "inactive_exact_acc": round(inactive_exact, 5),
        "active_r2": round(active_r2, 5),
        "active_mse": round(active_mse, 5),
        "inactive_mse": round(inactive_mse, 5),
        "solved": active_sign_acc >= 0.95 and inactive_exact >= 0.95,
        "spectra": {
            "W_in_1": spectral_metrics(model.W_in_1.weight),
            "W_out_1": spectral_metrics(model.W_out_1.weight),
            "W_in_2": spectral_metrics(model.W_in_2.weight),
        },
    }


def train_group_k(
    *,
    p: int = 53,
    K: int = 2,
    d: int = 64,
    num_layers: int = 1,
    steps: int = 25_000,
    batch_size: int = 1024,
    lr: float = 1e-3,
    weight_decay: float = 1.0,
    eval_every: int = 1000,
    seed: int = 0,
    run_layer1_mediation: bool = False,
    device: str | torch.device = "cpu",
) -> Dict[str, Any]:
    """Train Substrate C (GROUP-K, p=53) on 1L vs 2L Transformer with Layer-1 patching mediation."""
    dev = torch.device(device)
    torch.manual_seed(seed)
    ds = make_group_k_data(p=p, K=K, d=d, train_frac=0.5, seed=seed, device=dev)
    model = GroupKTransformer(p=p, d=d, num_layers=num_layers).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, betas=(0.9, 0.98))

    n_tr = ds.train_a.shape[1]
    n_va = ds.val_a.shape[1]
    flat_a = ds.train_a.reshape(-1)
    flat_b = ds.train_b.reshape(-1)
    flat_y = ds.train_y.reshape(-1)
    flat_u = ds.codes.unsqueeze(1).expand(K, n_tr, d).reshape(-1, d)

    va_a = ds.val_a.reshape(-1)
    va_b = ds.val_b.reshape(-1)
    va_y = ds.val_y.reshape(-1)
    va_u = ds.codes.unsqueeze(1).expand(K, n_va, d).reshape(-1, d)

    pool = flat_a.shape[0]
    use_amp = dev.type == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8
    t0 = time.monotonic()
    t_mem: Optional[int] = None
    t_grok: Optional[int] = None
    best_val = 0.0
    final_tr = 0.0
    final_va = 0.0
    spec_mem: Optional[Dict[str, Dict[str, float]]] = None
    spec_grok: Optional[Dict[str, Dict[str, float]]] = None

    def _get_spec() -> Dict[str, Dict[str, float]]:
        return {
            "L1_fc1": spectral_metrics(model.blocks[0].fc1.weight),
            "L1_fc2": spectral_metrics(model.blocks[0].fc2.weight),
        }

    for step in range(1, steps + 1):
        idx = torch.randint(0, pool, (min(batch_size, pool),), device=dev)
        opt.zero_grad(set_to_none=True)
        if use_amp:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(flat_a[idx], flat_b[idx], flat_u[idx])
                loss = F.cross_entropy(logits, flat_y[idx])
        else:
            logits = model(flat_a[idx], flat_b[idx], flat_u[idx])
            loss = F.cross_entropy(logits, flat_y[idx])
        loss.backward()
        opt.step()

        if step % eval_every == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                tr_sub = min(pool, 4096)
                tr_idx = torch.linspace(0, pool - 1, tr_sub, device=dev).long()
                tr_l = model(flat_a[tr_idx], flat_b[tr_idx], flat_u[tr_idx])
                tr_acc = float((tr_l.argmax(-1) == flat_y[tr_idx]).float().mean().item())
                va_sub = min(va_a.shape[0], 4096)
                va_idx = torch.linspace(0, va_a.shape[0] - 1, va_sub, device=dev).long()
                va_l = model(va_a[va_idx], va_b[va_idx], va_u[va_idx])
                va_acc = float((va_l.argmax(-1) == va_y[va_idx]).float().mean().item())
            model.train()
            final_tr, final_va = tr_acc, va_acc
            best_val = max(best_val, va_acc)
            if t_mem is None and tr_acc >= 0.99 and va_acc <= 0.30:
                t_mem = step
                spec_mem = _get_spec()
            if t_grok is None and va_acc >= 0.95:
                t_grok = step
                spec_grok = _get_spec()
            if t_grok is not None and (step - t_grok) >= 4000:
                break

    mediation: Dict[str, Any] = {}
    if run_layer1_mediation and num_layers == 2 and K >= 2:
        # Patch Layer-1 operand states (a, b) from task 1 into task 0 (keeping task 0 code u_0)
        # Measure: does output match task 0 target, task 1 target, or conjugated shared-adder target?
        model.eval()
        with torch.no_grad():
            n_m = min(512, n_va)
            a0, b0, y0 = ds.val_a[0, :n_m], ds.val_b[0, :n_m], ds.val_y[0, :n_m]
            u0 = ds.codes[0:1].expand(n_m, d)
            u1 = ds.codes[1:2].expand(n_m, d)
            _, h1_src = model.forward_with_cache(a0, b0, u1)
            patched_logits = model.forward_with_layer1_patch(a0, b0, u0, h1_src, patch_positions=(1, 2))
            preds = patched_logits.argmax(-1).cpu().numpy()
            # Compute task-1 exact target on (a0, b0) AND mixed pi_0^{-1}(pi_1(a0) + pi_1(b0))
            pi0, pi1 = ds.perms[0], ds.perms[1]
            inv_pi0, inv_pi1 = np.argsort(pi0), np.argsort(pi1)
            a0_np, b0_np = a0.cpu().numpy(), b0.cpu().numpy()
            y1_on_a0b0 = inv_pi1[(pi1[a0_np] + pi1[b0_np]) % p]
            y_shared_adder = inv_pi0[(pi1[a0_np] + pi1[b0_np]) % p]
            mediation = {
                "match_task0_acc": round(float((preds == y0.cpu().numpy()).mean()), 5),
                "match_task1_acc": round(float((preds == y1_on_a0b0).mean()), 5),
                "match_shared_adder_acc": round(float((preds == y_shared_adder).mean()), 5),
            }

    return {
        "config": {"p": p, "K": K, "d": d, "num_layers": num_layers, "steps": steps, "seed": seed, "wd": weight_decay},
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "grokked": t_grok is not None,
        "t_mem": t_mem,
        "t_grok": t_grok,
        "best_val_acc": round(best_val, 5),
        "final_train_acc": round(final_tr, 5),
        "final_val_acc": round(final_va, 5),
        "spec_mem": spec_mem,
        "spec_grok": spec_grok,
        "spec_final": _get_spec(),
        "layer1_mediation": mediation,
    }
