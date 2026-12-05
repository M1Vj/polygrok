"""Burst B11: LLM-CROWD on Qwen2.5-0.5B + GSM8K Collateral Probe + LoRA Welch/SVD Negative Controls."""

from __future__ import annotations

import math
from pathlib import Path
import re
import subprocess
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

try:
    import datasets  # noqa: F401
    import transformers  # noqa: F401
except ImportError:
    raise ImportError("Optional LLM dependencies missing; run `pip install -e '.[llm]'`.")

from datasets import load_dataset
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from polygrok.llm_crowd import (
    aggregate_lora_spectra,
    build_textual_algo_examples,
    inject_lora,
    lora_trainable_param_count,
)
from polygrok.manifest import write_manifest

OUT_DIR = Path(os.environ.get("POLYGROK_OUT_DIR", str(REPO_ROOT / "results" / "manifests")))
OUT_DIR.mkdir(parents=True, exist_ok=True)
T_START = time.monotonic()
DEADLINE = T_START + 2200.0

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
AMP_DTYPE = (
    torch.bfloat16
    if (torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8)
    else torch.float16
)
USE_SCALER = AMP_DTYPE == torch.float16
MODEL_ID = "Qwen/Qwen2.5-0.5B"
print(f"[B11] Starting LLM-CROWD on {MODEL_ID} ({gpu_name}, dtype={AMP_DTYPE})", flush=True)

squad = load_dataset("rajpurkar/squad", "plain_text", split="train[:4000]")
wikitext = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
gsm8k = load_dataset("openai/gsm8k", "main", split="test[:40]")
wiki_texts = [t for t in wikitext["text"] if len(t.strip()) > 80][:32]

squad_pairs = []
for row in squad:
    q = row["question"].strip()
    ans_list = row["answers"]["text"]
    if not ans_list:
        continue
    a = ans_list[0].strip()
    if 2 <= len(a) <= 40 and len(q) <= 140:
        squad_pairs.append((f"Q: {q} A:", f" {a}"))
    if len(squad_pairs) >= 1200:
        break

tok = AutoTokenizer.from_pretrained(MODEL_ID)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token


def eval_wikitext_ppl(model) -> float:
    model.eval()
    losses = []
    with torch.no_grad():
        for txt in wiki_texts[:20]:
            enc = tok(txt, return_tensors="pt", truncation=True, max_length=256).to(device)
            if enc["input_ids"].shape[1] < 8:
                continue
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
                out = model(**enc, labels=enc["input_ids"])
            if torch.isfinite(out.loss):
                losses.append(float(out.loss.item()))
    model.train()
    return float(math.exp(min(20.0, float(np.mean(losses))))) if losses else float("nan")


def eval_gsm8k_nll_and_acc(model) -> dict:
    """Evaluate teacher-forced final-answer NLL and greedy numeric accuracy on GSM8K probe."""
    model.eval()
    nlls = []
    correct = 0
    total = 0
    with torch.no_grad():
        for row in gsm8k:
            q = row["question"].strip()
            ans_full = row["answer"]
            m = re.search(r"####\s*(-?[\d,\.]+)", ans_full)
            if not m:
                continue
            gold = m.group(1).replace(",", "").strip()
            prompt = f"Question: {q}\nAnswer: The final answer is"
            p_ids = tok.encode(prompt, add_special_tokens=False)
            a_ids = tok.encode(f" {gold}", add_special_tokens=False)
            ids = torch.tensor([p_ids + a_ids], dtype=torch.long, device=device)
            labs = torch.tensor([[-100] * len(p_ids) + a_ids], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
                out = model(input_ids=ids, labels=labs)
            if torch.isfinite(out.loss):
                nlls.append(float(out.loss.item()))
            # Check exact greedy match on answer tokens
            preds = out.logits[0, len(p_ids) - 1 : len(p_ids) + len(a_ids) - 1].argmax(-1)
            total += 1
            if torch.equal(preds, ids[0, len(p_ids) :]):
                correct += 1
    model.train()
    return {
        "gsm8k_answer_nll": round(float(np.mean(nlls)), 4) if nlls else float("nan"),
        "gsm8k_direct_match": round(correct / max(total, 1), 4),
        "n_eval": total,
    }


def encode_qa_batch(pairs, max_len: int = 72):
    input_ids_list, labels_list = [], []
    pad_id = tok.pad_token_id
    for prompt, ans in pairs:
        p_ids = tok.encode(prompt, add_special_tokens=False)
        a_ids = tok.encode(ans, add_special_tokens=False) + [tok.eos_token_id]
        ids = (p_ids + a_ids)[:max_len]
        p_cut = min(len(p_ids), len(ids))
        labs = [-100] * p_cut + ids[p_cut:]
        input_ids_list.append(ids)
        labels_list.append(labs)
    max_l = max(len(x) for x in input_ids_list)
    inp = torch.full((len(pairs), max_l), pad_id, dtype=torch.long)
    lab = torch.full((len(pairs), max_l), -100, dtype=torch.long)
    attn = torch.zeros((len(pairs), max_l), dtype=torch.long)
    for i, (ids, labs) in enumerate(zip(input_ids_list, labels_list)):
        L = len(ids)
        inp[i, :L] = torch.tensor(ids, dtype=torch.long)
        lab[i, :L] = torch.tensor(labs, dtype=torch.long)
        attn[i, :L] = 1
    return inp, attn, lab


def eval_exact_match(model, pairs, max_eval: int = 160) -> float:
    model.eval()
    sub = [pairs[int(i)] for i in np.linspace(0, len(pairs) - 1, min(len(pairs), max_eval), dtype=int)] if pairs else []
    inp, attn, lab = encode_qa_batch([(p, a) for p, a, *_ in sub])
    inp, attn, lab = inp.to(device), attn.to(device), lab.to(device)
    correct, total = 0, 0
    with torch.no_grad():
        for i in range(0, inp.shape[0], 32):
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
                logits = model(input_ids=inp[i : i + 32], attention_mask=attn[i : i + 32]).logits
            preds = logits[:, :-1, :].argmax(dim=-1)
            targ = lab[i : i + 32, 1:]
            mask = targ != -100
            for row_p, row_t, row_m in zip(preds, targ, mask):
                if row_m.any():
                    total += 1
                    if torch.equal(row_p[row_m], row_t[row_m]):
                        correct += 1
    model.train()
    return correct / max(total, 1)


# Measure base Qwen2.5-0.5B metrics once
base_m = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=AMP_DTYPE).to(device)
base_ppl = eval_wikitext_ppl(base_m)
base_gsm = eval_gsm8k_nll_and_acc(base_m)
print(f"[B11] Base Qwen2.5-0.5B PPL={base_ppl:.2f}, GSM8K={base_gsm}", flush=True)
del base_m
torch.cuda.empty_cache()

runs = []
lora_svd_controls = []
for r in [8, 16, 32, 64]:
    for M in [0, 128, 384, 768]:
        for K in [1, 4, 8, 16]:
            if time.monotonic() >= DEADLINE - 120:
                break
            model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=AMP_DTYPE).to(device)
            lora_mods = inject_lora(model, r=r)
            for m_l in lora_mods:
                m_l.scaling = 1.0
            n_params = lora_trainable_param_count(lora_mods)

            tr_algo, va_algo = build_textual_algo_examples(K=K, n_tr_per_task=160, n_val_per_task=64, p=8, seed=42)
            alg_inp, alg_attn, alg_lab = encode_qa_batch([(p, a) for p, a, _ in tr_algo])
            alg_inp, alg_attn, alg_lab = alg_inp.to(device), alg_attn.to(device), alg_lab.to(device)
            if M > 0:
                mem_inp, mem_attn, mem_lab = encode_qa_batch(squad_pairs[:M], max_len=64)
                mem_inp, mem_attn, mem_lab = mem_inp.to(device), mem_attn.to(device), mem_lab.to(device)

            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4, weight_decay=0.05)
            scaler = torch.amp.GradScaler("cuda", enabled=USE_SCALER)
            t0 = time.monotonic()
            bs = 32
            steps = 380
            for step in range(1, steps + 1):
                opt.zero_grad(set_to_none=True)
                ia = torch.randint(0, alg_inp.shape[0], (bs,), device=device)
                with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
                    loss_alg = model(input_ids=alg_inp[ia], attention_mask=alg_attn[ia], labels=alg_lab[ia]).loss
                if M > 0:
                    im = torch.randint(0, mem_inp.shape[0], (bs,), device=device)
                    with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
                        loss_mem = model(input_ids=mem_inp[im], attention_mask=mem_attn[im], labels=mem_lab[im]).loss
                    loss = 0.5 * loss_alg + 0.5 * loss_mem
                else:
                    loss = loss_alg
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                scaler.step(opt)
                scaler.update()

            alg_val = eval_exact_match(model, va_algo, max_eval=192)
            mem_acc = eval_exact_match(model, [(p, a, 0) for p, a in squad_pairs[:M]], max_eval=96) if M > 0 else 1.0
            ppl_after = eval_wikitext_ppl(model)
            gsm_after = eval_gsm8k_nll_and_acc(model) if (M in (0, 768) and K in (1, 16)) else None
            lora_spec = aggregate_lora_spectra(lora_mods)

            rec = {
                "model_id": MODEL_ID,
                "r_lora": r,
                "lora_trainable_params": n_params,
                "K": K,
                "M_squad": M,
                "steps": steps,
                "elapsed_sec": round(time.monotonic() - t0, 2),
                "alg_val_acc": round(alg_val, 4),
                "mem_squad_acc": round(mem_acc, 4),
                "wikitext_ppl_after": round(ppl_after, 3),
                "gsm8k_after": gsm_after,
                "lora_spectra": lora_spec,
            }
            runs.append(rec)
            print(
                f"[B11] Qwen0.5B r={r:2d} M={M:3d} K={K:2d} | "
                f"alg_val={alg_val:.3f} mem={mem_acc:.3f} PR/r={lora_spec['mean_pr_over_r']:.3f} ppl={ppl_after:.2f}",
                flush=True,
            )

            # SVD-truncation negative control at r=16, M=0 for K=1 vs K=16
            if r == 16 and M == 0 and K in (1, 16):
                # Truncate each LoRA adapter to top 50% of rank (8 -> 4 -> 2) and measure accuracy retention
                ctrl_entry = {"r_lora": r, "K": K, "full_val_acc": round(alg_val, 4), "truncations": {}}
                saved_ab = [(m.lora_A.detach().clone(), m.lora_B.detach().clone()) for m in lora_mods]
                for keep_r in (8, 4, 2):
                    with torch.no_grad():
                        for m, (orig_A, orig_B) in zip(lora_mods, saved_ab):
                            Q_B, R_B = torch.linalg.qr(orig_B.float(), mode="reduced")
                            Q_A, R_A = torch.linalg.qr(orig_A.float().T, mode="reduced")
                            U, S, Vh = torch.linalg.svd(R_B @ R_A.T, full_matrices=False)
                            S_t = S.clone()
                            S_t[keep_r:] = 0.0
                            core_t = (U * S_t.unsqueeze(0)) @ Vh
                            # Re-factorize into B (out x r) and A (r x in)
                            m.lora_B.copy_(Q_B @ core_t)
                            m.lora_A.copy_(Q_A.T)
                    t_acc = eval_exact_match(model, va_algo, max_eval=192)
                    ctrl_entry["truncations"][str(keep_r)] = round(t_acc, 4)
                lora_svd_controls.append(ctrl_entry)
                print(f"[B11-SVD-CTRL] K={K} trunc={ctrl_entry}", flush=True)

            del model, opt, lora_mods
            torch.cuda.empty_cache()

out_path = write_manifest(
    OUT_DIR / "B11_llm_crowd_qwen05b_controls.json",
    burst_id="B11_LLM_Crowd_Qwen05B_Controls",
    payload={
        "model_id": MODEL_ID,
        "scope_note": "Fixed-r_LoRA crowding frontier K_c(r_LoRA, M), LoRA Delta W Welch flattening, GSM8K probe, and SVD truncation controls (P_LoRA scales linearly as r_LoRA^1).",
        "base_wikitext_ppl": round(base_ppl, 3),
        "base_gsm8k": base_gsm,
        "runs": runs,
        "lora_svd_controls": lora_svd_controls,
    },
    metadata={"gpu": gpu_name, "elapsed_sec": round(time.monotonic() - T_START, 2)},
)
print(f"[B11] DONE in {time.monotonic() - T_START:.1f}s -> {out_path}", flush=True)
