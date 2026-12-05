"""Burst B10: LLM-CROWD LoRA-Bottleneck Crowding on SmolLM2-135M, pythia-70m, and pythia-160m.

Fixed-r_LoRA linear-parameter scope:
- Explicitly notes trainable LoRA parameter count P_LoRA scales LINEARLY in r_LoRA (NOT quadratic).
- Measures fixed-r_LoRA algorithm-memory crowding frontier K_c(r_LoRA, M) using real factual QA pairs
  from rajpurkar/squad co-trained with K compact modular-arithmetic algorithmic tasks.
- Measures LoRA Delta W Welch flattening PR(Delta W)/r_LoRA as K increases, plus WikiText-2 PPL retention.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
import subprocess
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

# Ensure datasets is installed on Colab runtime
try:
    import datasets  # noqa: F401
    import transformers  # noqa: F401
except ImportError:
    raise ImportError("Optional LLM dependencies missing; run `pip install -e '.[llm]'`.")

from datasets import load_dataset
import numpy as np
import torch
import torch.nn.functional as F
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
print(f"[B10] Starting LLM-CROWD (SmolLM2-135M, pythia-70m, pythia-160m) on {gpu_name} (dtype={AMP_DTYPE})", flush=True)

# Load real HF datasets once
print("[B10] Loading rajpurkar/squad and Salesforce/wikitext...", flush=True)
squad = load_dataset("rajpurkar/squad", "plain_text", split="train[:4000]")
wikitext = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
wiki_texts = [t for t in wikitext["text"] if len(t.strip()) > 80][:48]

# Build clean compact factual QA pairs from SQuAD (question + short answer)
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
print(f"[B10] Loaded {len(squad_pairs)} SQuAD QA pairs & {len(wiki_texts)} WikiText-2 eval docs", flush=True)


def eval_wikitext_ppl(model, tokenizer) -> float:
    model.eval()
    losses = []
    with torch.no_grad():
        for txt in wiki_texts[:24]:
            enc = tokenizer(txt, return_tensors="pt", truncation=True, max_length=256).to(device)
            if enc["input_ids"].shape[1] < 8:
                continue
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
                out = model(**enc, labels=enc["input_ids"])
            if torch.isfinite(out.loss):
                losses.append(float(out.loss.item()))
    model.train()
    return float(math.exp(min(20.0, float(np.mean(losses))))) if losses else float("nan")


def encode_qa_batch(tokenizer, pairs, max_len: int = 72):
    """Tokenize (prompt, answer) pairs and mask prompt tokens with -100 so loss is strictly on answer tokens."""
    input_ids_list, labels_list = [], []
    pad_id = tokenizer.pad_token_id
    for prompt, ans in pairs:
        p_ids = tokenizer.encode(prompt, add_special_tokens=False)
        a_ids = tokenizer.encode(ans, add_special_tokens=False) + [tokenizer.eos_token_id]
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


def eval_exact_match(model, tokenizer, pairs, max_eval: int = 128) -> float:
    """Evaluate exact answer token accuracy (greedy teacher-forced next-token match on answer span)."""
    model.eval()
    sub = [pairs[int(i)] for i in np.linspace(0, len(pairs) - 1, min(len(pairs), max_eval), dtype=int)] if pairs else []
    inp, attn, lab = encode_qa_batch(tokenizer, [(p, a) for p, a, *_ in sub])
    inp, attn, lab = inp.to(device), attn.to(device), lab.to(device)
    correct, total = 0, 0
    with torch.no_grad():
        for i in range(0, inp.shape[0], 32):
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
                logits = model(input_ids=inp[i : i + 32], attention_mask=attn[i : i + 32]).logits
            preds = logits[:, :-1, :].argmax(dim=-1)
            targ = lab[i : i + 32, 1:]
            mask = targ != -100
            # Exact match per example on all answer tokens (excluding final eos if >1 token)
            for row_p, row_t, row_m in zip(preds, targ, mask):
                if row_m.any():
                    total += 1
                    if torch.equal(row_p[row_m], row_t[row_m]):
                        correct += 1
    model.train()
    return correct / max(total, 1)


def run_llm_grid(model_id: str, ranks: list[int], k_vals: list[int], m_vals: list[int], steps: int = 450):
    print(f"[B10] Loading {model_id}...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=AMP_DTYPE).to(device)
    base_state = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}
    base_ppl = eval_wikitext_ppl(base_model, tok)
    print(f"[B10] {model_id} base WikiText-2 PPL = {base_ppl:.2f}", flush=True)

    results = []
    for r in ranks:
        for M in m_vals:
            for K in k_vals:
                if time.monotonic() >= DEADLINE - 90:
                    return base_ppl, results
                # Fresh clean base copy + LoRA rank r
                model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=AMP_DTYPE).to(device)
                lora_mods = inject_lora(model, r=r)
                for m_l in lora_mods:
                    m_l.scaling = 1.0
                n_lora_params = lora_trainable_param_count(lora_mods)

                tr_algo, va_algo = build_textual_algo_examples(K=K, n_tr_per_task=160, n_val_per_task=64, p=8, seed=42)
                alg_inp, alg_attn, alg_lab = encode_qa_batch(tok, [(p, a) for p, a, _ in tr_algo])
                alg_inp, alg_attn, alg_lab = alg_inp.to(device), alg_attn.to(device), alg_lab.to(device)

                if M > 0:
                    mem_sub = squad_pairs[:M]
                    mem_inp, mem_attn, mem_lab = encode_qa_batch(tok, mem_sub, max_len=64)
                    mem_inp, mem_attn, mem_lab = mem_inp.to(device), mem_attn.to(device), mem_lab.to(device)

                opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4, weight_decay=0.05)
                scaler = torch.amp.GradScaler("cuda", enabled=USE_SCALER)
                t0 = time.monotonic()
                bs = 32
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

                alg_val_acc = eval_exact_match(model, tok, va_algo, max_eval=192)
                alg_tr_acc = eval_exact_match(model, tok, tr_algo, max_eval=128)
                mem_acc = eval_exact_match(model, tok, [(p, a, 0) for p, a in squad_pairs[:M]], max_eval=96) if M > 0 else 1.0
                ppl_after = eval_wikitext_ppl(model, tok)
                lora_spec = aggregate_lora_spectra(lora_mods)

                rec = {
                    "model_id": model_id,
                    "r_lora": r,
                    "lora_trainable_params": n_lora_params,
                    "K": K,
                    "M_squad": M,
                    "steps": steps,
                    "elapsed_sec": round(time.monotonic() - t0, 2),
                    "alg_train_acc": round(alg_tr_acc, 4),
                    "alg_val_acc": round(alg_val_acc, 4),
                    "mem_squad_acc": round(mem_acc, 4),
                    "wikitext_ppl_base": round(base_ppl, 3),
                    "wikitext_ppl_after": round(ppl_after, 3),
                    "lora_spectra": lora_spec,
                }
                results.append(rec)
                print(
                    f"[B10] {model_id.split('/')[-1]} r={r:2d} M={M:3d} K={K:2d} | "
                    f"alg_val={alg_val_acc:.3f} mem={mem_acc:.3f} "
                    f"PR/r={lora_spec['mean_pr_over_r']:.3f} ppl={ppl_after:.2f}",
                    flush=True,
                )
                del model, opt, lora_mods
                torch.cuda.empty_cache()
    del base_model, base_state
    torch.cuda.empty_cache()
    return base_ppl, results


all_models_data = {}
model_specs = [
    ("EleutherAI/pythia-70m", [4, 8, 16, 32], [1, 4, 8, 16], [0, 128, 384, 768], 350),
    ("HuggingFaceTB/SmolLM2-135M", [4, 8, 16, 32], [1, 4, 8, 16], [0, 128, 384, 768], 350),
    ("EleutherAI/pythia-160m", [4, 8, 16, 32], [1, 4, 8, 16], [0, 128, 384, 768], 350),
]

for mid, ranks, ks, ms, st in model_specs:
    if time.monotonic() >= DEADLINE - 120:
        break
    bppl, res = run_llm_grid(mid, ranks, ks, ms, steps=st)
    all_models_data[mid] = {"base_wikitext_ppl": bppl, "runs": res}

out_path = write_manifest(
    OUT_DIR / "B10_llm_crowd_smol_pythia.json",
    burst_id="B10_LLM_Crowd_Smol_Pythia",
    payload={
        "scope_note": "Fixed-r_LoRA crowding frontier K_c(r_LoRA, M) and LoRA Delta W Welch flattening (P_LoRA scales linearly as r_LoRA^1, NOT quadratically).",
        "models": all_models_data,
    },
    metadata={"gpu": gpu_name, "elapsed_sec": round(time.monotonic() - T_START, 2)},
)
print(f"[B10] DONE in {time.monotonic() - T_START:.1f}s -> {out_path}", flush=True)
