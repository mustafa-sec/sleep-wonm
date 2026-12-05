#!/usr/bin/env python3
"""
WONM v2: Sleep-Consolidated Unbounded Continual Learning Benchmark (`wonm_sleep_v2.py`)
======================================================================================

Tests whether periodic Sleep-Consolidation cycles (every W = 500 facts, before
slot fill rho crosses 0.50) break cleanly past WONM v1's finite capacity ceiling
(N = 1,500 sequential strictly-unknown TriviaQA facts at k = 256 on Qwen/Qwen3-4B,
which is 129% of raw c = 1 unshielded capacity) with ZERO external replay labels.

Compares 4 mechanisms across 3 Wake/Sleep cycles (checkpoints at t = 500, 1000, 1500):
  1. `v1_hard_c1`       : Control reproducing v1 finite-capacity saturation cliff
                          (k=256, c=1, global, clipped trust-region, no sleep).
  2. `v1_soft_rollover` : Strong v1 baseline (k=256, c=8, soft_alpha=1.5, per-layer
                          clipped trust-region, no sleep).
  3. `v2_sleep_recal`   : Fast Zero-Replay Delta-Norm-Aware Recalibration Sleep.
                          At each sleep boundary, recalibrates bg_e2 on WikiText,
                          protects high-norm load-bearing columns continuously via
                          delta-weighted wake energy (mem_e2) and smooth delta-load
                          damping plus selective top-norm lock, frees low-delta
                          slots, and resets per-cycle usage_count and stream_e2_sum.
  4. `v2_sleep_svd_kl`  : Spectral Low-Rank + KL-Anchored Dream Self-Distillation.
                          At each sleep boundary, self-generates unlabeled dream
                          completions from the woken teacher (zero ground-truth
                          labels), initializes a lightweight low-rank neocortical
                          adapter on (W_gate, W_up, W_down) from the exact SVD of
                          Delta_W_wake, distills dreams with top-K WikiText KL
                          anchoring, merges into W_base, recalibrates bg_e2, and
                          resets the hippocampal sparse slot budget (usage_count=0).

Engineered for Windows RTX 3060 (12 GB VRAM, peak <= 10.5 GB via sparse grad hooks
and micro-batched sleep adapters, use_kernels=False fallback, Salesforce/wikitext)
as well as Linux GPUs.

Fast local CPU verification (zero downloads, zero GPU, exercises all 4 modes):
  python3 wonm_sleep_v2.py --cpu-smoke

Full 1,500-fact GPU benchmark:
  python3 wonm_sleep_v2.py --model Qwen/Qwen3-4B --workdir . --n-total 1500 --sleep-every 500
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import string
import tempfile
import time
import types
from collections import Counter
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Architecture Introspection & Normalization Helpers
# ---------------------------------------------------------------------------
def get_decoder_layers(model: nn.Module) -> nn.ModuleList:
    base = getattr(model, "model", model)
    if hasattr(base, "language_model") and hasattr(base.language_model, "layers"):
        return base.language_model.layers
    if hasattr(base, "layers"):
        return base.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    raise RuntimeError(f"Unsupported CausalLM layout: {type(model).__name__}")


def get_mlp_projections(layer: nn.Module) -> tuple[Optional[nn.Linear], Optional[nn.Linear], nn.Linear]:
    mlp = getattr(layer, "mlp", None) or getattr(layer, "feed_forward", None)
    if mlp is None:
        raise RuntimeError(f"Could not locate MLP module on {type(layer).__name__}")
    down = getattr(mlp, "down_proj", None) or getattr(mlp, "w2", None)
    if not isinstance(down, nn.Linear):
        raise RuntimeError(f"Could not locate down_proj nn.Linear on {type(mlp).__name__}")
    gate = getattr(mlp, "gate_proj", None) or getattr(mlp, "w1", None)
    up = getattr(mlp, "up_proj", None) or getattr(mlp, "w3", None)
    return (
        gate if isinstance(gate, nn.Linear) else None,
        up if isinstance(up, nn.Linear) else None,
        down,
    )


def get_down_proj(layer: nn.Module) -> nn.Linear:
    return get_mlp_projections(layer)[2]


def nonzero_layer_median(
    t: torch.Tensor, min_val: float = 1e-8, fallback: float = 1e-6
) -> torch.Tensor:
    """Per-layer median strictly over positive entries (prevents zero-floor collapse)."""
    n_layers = t.shape[0]
    meds = []
    for li in range(n_layers):
        row = t[li].reshape(-1)
        pos = row[row > 0]
        if pos.numel() > 0:
            meds.append(pos.median().clamp(min=min_val))
        else:
            meds.append(torch.tensor(fallback, device=t.device, dtype=t.dtype))
    return torch.stack(meds).view(n_layers, 1)


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def token_f1(pred: str, golds: list[str]) -> tuple[float, float]:
    pred_clean = pred.strip().split("\n")[0].strip()
    p_norm = normalize_answer(pred_clean)
    p_toks = p_norm.split()
    best_f1, best_em = 0.0, 0.0
    for g in golds:
        g_norm = normalize_answer(g)
        if not g_norm:
            continue
        em = 1.0 if p_norm == g_norm else 0.0
        g_toks = g_norm.split()
        if not p_toks or not g_toks:
            f1 = 0.0
        else:
            common = Counter(p_toks) & Counter(g_toks)
            n_same = sum(common.values())
            if n_same == 0:
                f1 = 0.0
            else:
                prec = n_same / len(p_toks)
                rec = n_same / len(g_toks)
                f1 = 2.0 * prec * rec / (prec + rec)
        best_f1 = max(best_f1, f1)
        best_em = max(best_em, em)
    return best_f1, best_em


def apply_chat(tok, msgs: list[dict[str, str]]) -> str:
    if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
        try:
            return tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    user_txt = "\n".join(m["content"] for m in msgs if m["role"] == "user")
    return f"Question: {user_txt}\nAnswer:"


def make_qa_prompt(tok, question: str) -> str:
    msgs = [
        {"role": "system", "content": "Answer the question with only the short factual answer, nothing else."},
        {"role": "user", "content": question.strip()},
    ]
    return apply_chat(tok, msgs)


def make_mmlu_prompt(tok, item: dict[str, Any]) -> str:
    letters = ["A", "B", "C", "D"]
    choices = "\n".join(f"{l}. {c}" for l, c in zip(letters, item["choices"]))
    q = (
        f"Question ({item['subject'].replace('_', ' ')}):\n"
        f"{item['question']}\n{choices}\n"
        "Answer with only the letter (A, B, C, or D)."
    )
    return apply_chat(tok, [{"role": "user", "content": q}])


def compute_prompt_prefix_len(tok) -> int:
    """Exact token index where the user question starts inside make_qa_prompt()."""
    a_ids = tok(make_qa_prompt(tok, "ALPHA_PROBE_1"), add_special_tokens=False).input_ids
    b_ids = tok(make_qa_prompt(tok, "BETA_PROBE_2"), add_special_tokens=False).input_ids
    n = 0
    for x, y in zip(a_ids, b_ids):
        if x == y:
            n += 1
        else:
            break
    return n


def encode_qa_pair(
    tok, q: str, a: str, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, int]:
    p_txt = make_qa_prompt(tok, q)
    full_txt = p_txt + a.strip() + (tok.eos_token or "")
    p_ids = tok(p_txt, add_special_tokens=False).input_ids
    f_ids = tok(full_txt, add_special_tokens=False).input_ids
    inp = torch.tensor([f_ids], dtype=torch.long, device=device)
    labels = inp.clone()
    p_len = min(len(p_ids), max(0, len(f_ids) - 1))
    labels[:, :p_len] = -100
    return inp, labels, p_len


def load_causal_lm(model_name: str, dtype: torch.dtype, device_map: str = "cuda"):
    """Load HF CausalLM cleanly across transformers 4.48+ and 5.x (Windows use_kernels=False safe)."""
    from transformers import AutoModelForCausalLM

    last_err: Optional[Exception] = None
    for kwargs in (
        {"torch_dtype": dtype, "device_map": device_map, "use_kernels": False},
        {"dtype": dtype, "device_map": device_map, "use_kernels": False},
        {"torch_dtype": dtype, "device_map": device_map},
        {"dtype": dtype, "device_map": device_map},
    ):
        try:
            return AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        except TypeError as exc:
            last_err = exc
    raise last_err if last_err is not None else RuntimeError(f"Failed to load model: {model_name}")


# ---------------------------------------------------------------------------
# Snapshots, Generation, and Evaluation Suite
# ---------------------------------------------------------------------------
def snapshot_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def restore_state(model: nn.Module, snap: dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for k, v in model.state_dict().items():
            v.copy_(snap[k], non_blocking=v.is_cuda)
    if torch.cuda.is_available() and next(model.parameters()).is_cuda:
        torch.cuda.synchronize()


def snapshot_down_weights_cpu(down_mods: list[nn.Linear]) -> list[torch.Tensor]:
    return [m.weight.detach().cpu().clone() for m in down_mods]


@torch.no_grad()
def batched_generate(
    model: nn.Module,
    tok,
    prompts: list[str],
    max_new_tokens: int = 20,
    bsz: int = 24,
) -> list[str]:
    model.eval()
    device = next(model.parameters()).device
    orig_side = getattr(tok, "padding_side", "right")
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    preds: list[str] = []
    for i in range(0, len(prompts), bsz):
        chunk = prompts[i : i + bsz]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=1024)
        enc_dev = {k: v.to(device) for k, v in enc.items()}
        gen = model.generate(
            **enc_dev,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=tok.pad_token_id,
        )
        in_len = enc_dev["input_ids"].shape[1]
        for row in gen:
            preds.append(tok.decode(row[in_len:], skip_special_tokens=True).strip())
    tok.padding_side = orig_side
    return preds


@torch.no_grad()
def eval_qa_list(
    model: nn.Module,
    tok,
    items: list[dict[str, Any]],
    q_key: str = "q",
    bsz: int = 24,
) -> dict[str, Any]:
    if not items:
        return {"f1": 0.0, "em": 0.0, "f1s": []}
    prompts = [make_qa_prompt(tok, x[q_key]) for x in items]
    preds = batched_generate(model, tok, prompts, max_new_tokens=20, bsz=bsz)
    f1s, ems = [], []
    for x, p in zip(items, preds):
        f1, em = token_f1(p, x["aliases"])
        f1s.append(f1)
        ems.append(em)
    return {
        "f1": round(100.0 * float(np.mean(f1s)), 2),
        "em": round(100.0 * float(np.mean(ems)), 2),
        "f1s": f1s,
    }


@torch.no_grad()
def eval_mmlu(model: nn.Module, tok, items: list[dict[str, Any]], bsz: int = 8) -> float:
    if not items:
        return 0.0
    model.eval()
    device = next(model.parameters()).device
    orig_side = getattr(tok, "padding_side", "right")
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    letter_ids = [tok.encode(l, add_special_tokens=False)[0] for l in ("A", "B", "C", "D")]
    letter_t = torch.tensor(letter_ids, dtype=torch.long, device=device)
    prompts = [make_mmlu_prompt(tok, x) for x in items]
    correct = 0
    for i in range(0, len(prompts), bsz):
        chunk = prompts[i : i + bsz]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=1024)
        enc_dev = {k: v.to(device) for k, v in enc.items()}
        logits = model(**enc_dev, use_cache=False).logits[:, -1, :]
        preds = logits.index_select(1, letter_t).argmax(dim=-1).cpu().tolist()
        for p, x in zip(preds, items[i : i + bsz]):
            if p == x["answer"]:
                correct += 1
    tok.padding_side = orig_side
    return round(100.0 * correct / max(1, len(items)), 2)


@torch.no_grad()
def cache_base_wt_logprobs(
    model: nn.Module, wt_val_ids: torch.Tensor, kl_chunks: int = 12, bsz: int = 2
) -> list[torch.Tensor]:
    """Cache exact full-vocab base log_softmax [bsz, T-1, V] in float16 on CPU for exact KL."""
    model.eval()
    device = next(model.parameters()).device
    sub = wt_val_ids[:kl_chunks]
    cache: list[torch.Tensor] = []
    for i in range(0, sub.shape[0], bsz):
        b = sub[i : i + bsz].to(device)
        logits = model(input_ids=b, use_cache=False).logits[:, :-1, :].float()
        lp = F.log_softmax(logits, dim=-1).to(torch.float16).cpu()
        cache.append(lp)
    return cache


@torch.no_grad()
def cache_topk_anchor_logprobs(
    model: nn.Module, wt_anchor_ids: torch.Tensor, top_k_vocab: int = 64
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """
    Cache compact top-K teacher log-probs on CPU (<1 MB total) for low-VRAM KL-anchored sleep.
    Each entry is (input_ids [1, T], top_idx [1, T-1, K], top_logp [1, T-1, K]).
    """
    model.eval()
    device = next(model.parameters()).device
    anchors: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for i in range(wt_anchor_ids.shape[0]):
        b = wt_anchor_ids[i : i + 1].to(device)
        logits = model(input_ids=b, use_cache=False).logits[:, :-1, :].float()
        logp = F.log_softmax(logits, dim=-1)
        k_eff = min(top_k_vocab, logp.shape[-1])
        top_lp, top_idx = torch.topk(logp, k=k_eff, dim=-1)
        anchors.append((b.cpu(), top_idx.cpu(), top_lp.cpu()))
    return anchors


@torch.no_grad()
def eval_wt_ppl_and_kl(
    model: nn.Module,
    wt_val_ids: torch.Tensor,
    base_lp_cache: list[torch.Tensor],
    bsz: int = 2,
) -> tuple[float, float]:
    model.eval()
    device = next(model.parameters()).device
    loss_sum, n_tok = 0.0, 0
    kl_sum, kl_tok = 0.0, 0
    for ci, i in enumerate(range(0, wt_val_ids.shape[0], bsz)):
        b = wt_val_ids[i : i + bsz].to(device)
        out = model(input_ids=b, labels=b, use_cache=False)
        nt = b.shape[0] * (b.shape[1] - 1)
        loss_sum += float(out.loss.item()) * nt
        n_tok += nt
        if ci < len(base_lp_cache):
            log_q = F.log_softmax(out.logits[:, :-1, :].float(), dim=-1)
            log_p = base_lp_cache[ci].to(device).float()
            p = log_p.exp()
            kl = (p * (log_p - log_q)).sum(dim=-1).clamp(min=0.0)
            kl_sum += float(kl.sum().item())
            kl_tok += int(kl.numel())
    ppl = round(float(math.exp(min(20.0, loss_sum / max(1, n_tok)))), 3)
    kl_mean = round(kl_sum / max(1, kl_tok), 5)
    return ppl, kl_mean


# ---------------------------------------------------------------------------
# Dataset Loaders (Salesforce/wikitext + cais/mmlu + TriviaQA N=1,500)
# ---------------------------------------------------------------------------
def load_stratified_mmlu(per_subject: int = 5) -> list[dict[str, Any]]:
    """5 items x 57 subjects = 285 stratified MMLU items."""
    from datasets import load_dataset

    ds = load_dataset("cais/mmlu", "all", split="test")
    by_subj: dict[str, list[dict[str, Any]]] = {}
    for row in ds:
        s = row["subject"]
        lst = by_subj.setdefault(s, [])
        if len(lst) < per_subject:
            lst.append(
                {
                    "subject": s,
                    "question": row["question"],
                    "choices": list(row["choices"]),
                    "answer": int(row["answer"]),
                }
            )
    out: list[dict[str, Any]] = []
    for s in sorted(by_subj.keys()):
        out.extend(by_subj[s])
    return out


def load_wt_chunks(
    tok, split: str = "validation", n_chunks: int = 32, seqlen: int = 128
) -> torch.Tensor:
    from datasets import load_dataset

    wt = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split=split)
    txt = "\n".join([r["text"] for r in wt if len(r["text"].strip()) > 60])
    ids = tok(txt, return_tensors="pt", add_special_tokens=False).input_ids[0]
    avail = ids.numel() // seqlen
    k = min(n_chunks, avail)
    if k == 0:
        raise RuntimeError(f"Insufficient WikiText tokens for seqlen={seqlen}")
    return ids[: k * seqlen].view(k, seqlen)


@torch.no_grad()
def measure_bg_energy(
    model: nn.Module, wt_bg_ids: torch.Tensor, bsz: int = 2
) -> torch.Tensor:
    """Measure per-neuron background activation energy E[a_j^2] on packed WikiText chunks."""
    device = next(model.parameters()).device
    layers = get_decoder_layers(model)
    down_mods = [get_down_proj(l) for l in layers]
    n_layers = len(down_mods)
    d_ff = down_mods[0].in_features

    e2_sum = torch.zeros((n_layers, d_ff), dtype=torch.float64, device=device)
    n_tok = 0
    hooks = []
    for li, mod in enumerate(down_mods):
        def mk(idx: int):
            def fn(_m, inp, _out):
                a = inp[0].detach().float().reshape(-1, d_ff)
                e2_sum[idx] += a.pow(2).sum(dim=0).double()
            return fn
        hooks.append(mod.register_forward_hook(mk(li)))

    was_training = model.training
    model.eval()
    try:
        for i in range(0, wt_bg_ids.shape[0], bsz):
            b = wt_bg_ids[i : i + bsz].to(device)
            n_tok += b.numel()
            model(input_ids=b, use_cache=False)
    finally:
        for h in hooks:
            h.remove()
        model.train(was_training)
    return (e2_sum / max(1, n_tok)).float().cpu()


@torch.no_grad()
def prepare_tqa_split(
    model: nn.Module,
    tok,
    cache_path: str,
    n_unknown: int = 1500,
    n_known: int = 150,
) -> dict[str, Any]:
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            d = json.load(f)
        if len(d.get("unknown", [])) >= n_unknown and len(d.get("known", [])) >= n_known:
            return d

    from datasets import load_dataset

    print(f"Preparing N={n_unknown} strictly-unknown + {n_known} known TriviaQA split...", flush=True)
    unknown: list[dict[str, Any]] = []
    known: list[dict[str, Any]] = []
    seen_q: set[str] = set()

    for split_spec in ("validation", "train[:10000]"):
        if len(unknown) >= n_unknown and len(known) >= n_known:
            break
        raw = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split=split_spec)
        cand_buf: list[dict[str, Any]] = []
        for row in raw:
            q = row["question"].strip()
            a = row["answer"]["value"].strip()
            if not q or not a or not (2 <= len(a) <= 60):
                continue
            q_low = q.lower()
            if q_low in seen_q:
                continue
            seen_q.add(q_low)
            aliases = list(dict.fromkeys([a] + list(row["answer"].get("aliases", []))))
            cand_buf.append({"q": q, "a": a, "aliases": aliases})
            if len(cand_buf) >= 512:
                preds = batched_generate(
                    model, tok, [make_qa_prompt(tok, x["q"]) for x in cand_buf], max_new_tokens=20, bsz=32
                )
                for x, p in zip(cand_buf, preds):
                    f1, _ = token_f1(p, x["aliases"])
                    if f1 == 0.0 and len(unknown) < n_unknown:
                        unknown.append(x)
                    elif f1 >= 0.8 and len(known) < n_known:
                        known.append(x)
                cand_buf.clear()
                print(
                    f"  TriviaQA scan ({split_spec}): unknown={len(unknown)}/{n_unknown}, known={len(known)}/{n_known}",
                    flush=True,
                )
                if len(unknown) >= n_unknown and len(known) >= n_known:
                    break
        if cand_buf and (len(unknown) < n_unknown or len(known) < n_known):
            preds = batched_generate(
                model, tok, [make_qa_prompt(tok, x["q"]) for x in cand_buf], max_new_tokens=20, bsz=32
            )
            for x, p in zip(cand_buf, preds):
                f1, _ = token_f1(p, x["aliases"])
                if f1 == 0.0 and len(unknown) < n_unknown:
                    unknown.append(x)
                elif f1 >= 0.8 and len(known) < n_known:
                    known.append(x)

    if len(unknown) < n_unknown:
        raise RuntimeError(f"Only found {len(unknown)} unknown TriviaQA items (requested {n_unknown})")
    out = {"unknown": unknown[:n_unknown], "known": known[:n_known]}
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    with open(cache_path, "w") as f:
        json.dump(out, f, indent=2)
    return out


# ---------------------------------------------------------------------------
# Low-Rank Neocortical Sleep Adapter (Zero External Dependency, VRAM-Lean)
# ---------------------------------------------------------------------------
class _LowRankLinearAdapter(nn.Module):
    """Wraps a frozen nn.Linear with trainable FP32 low-rank factors B @ A (merged in-place after sleep)."""

    def __init__(
        self,
        base_linear: nn.Linear,
        rank: int,
        init_B: Optional[torch.Tensor] = None,
        init_A: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.base = base_linear
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        out_f, in_f = base_linear.weight.shape
        device = base_linear.weight.device
        r = max(1, min(rank, out_f, in_f))
        self.rank = r

        if init_A is not None and init_B is not None:
            a_t = init_A.to(device=device, dtype=torch.float32).contiguous()
            b_t = init_B.to(device=device, dtype=torch.float32).contiguous()
            self.rank = int(a_t.shape[0])
        else:
            a_t = torch.empty((r, in_f), device=device, dtype=torch.float32)
            nn.init.kaiming_uniform_(a_t, a=math.sqrt(5.0))
            b_t = torch.zeros((out_f, r), device=device, dtype=torch.float32)
            self.rank = r

        self.lora_A = nn.Parameter(a_t)
        self.lora_B = nn.Parameter(b_t)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        x_f = x.float()
        delta = F.linear(F.linear(x_f, self.lora_A), self.lora_B)
        return base_out + delta.to(base_out.dtype)

    @torch.no_grad()
    def merge_into_base(self) -> nn.Linear:
        delta_w = self.lora_B.detach().float() @ self.lora_A.detach().float()
        w_new = (self.base.weight.data.float() + delta_w).to(self.base.weight.dtype)
        self.base.weight.data.copy_(w_new)
        return self.base


# ---------------------------------------------------------------------------
# Sleep-WONM v2 Controller (Covers All 4 Mechanisms with Unified Wake Engine)
# ---------------------------------------------------------------------------
@dataclass
class SleepWONMConfig:
    mode: str = "v2_sleep_recal"     # v1_hard_c1 | v1_soft_rollover | v2_sleep_recal | v2_sleep_svd_kl
    top_k: int = 256
    step_scale: float = 0.30
    max_lr: float = 0.75
    per_layer_norm: bool = True
    steps_per_example: int = 3
    stop_loss: float = 0.05
    c_max: int = 1
    bg_protect_quantile: float = 0.85
    beta_stream: float = 2.0
    gamma_floor: float = 0.01
    soft_alpha: float = 0.0
    min_act_rel: float = 0.05
    alloc_policy: str = "per_layer"  # global | per_layer
    scale_by_weight_rms: bool = True
    ref_weight_rms: float = 0.025
    # Mode 3 (v2_sleep_recal): Delta-Norm-Aware Recalibration Sleep
    recal_mem_gamma: float = 1.0     # Weight of cycle wake_e2 folded into persistent mem_e2
    recal_delta_kappa: float = 2.0   # Multiplier on normalized ||DeltaW_col||^2 inside mem_e2
    recal_delta_alpha: float = 3.0   # Continuous score damping 1 / (1 + alpha * delta_load)
    recal_hard_quantile: float = 0.85  # Lock only top (1 - q) load-bearing nonzero-delta cols/layer
    # Mode 4 (v2_sleep_svd_kl): Spectral Low-Rank + KL-Anchored Dream Self-Distillation
    sleep_rank: int = 32
    sleep_epochs: int = 2
    sleep_bsz: int = 8
    sleep_lr: float = 1e-4
    lambda_kl: float = 0.5
    max_dreams_current: int = 500
    max_dreams_past: int = 200
    dream_max_new_tokens: int = 16


class SleepWONMController:
    """
    Unified Wake/Sleep Continual Learning Controller:
      - Wake phase uses FP32 sparse-delta accumulation (`orig_fp32 + delta_fp32`),
        weight-RMS-relative trust-region scaling (`w_scale = mean_w_rms / ref_weight_rms`),
        per-layer RMS budgeting, and `register_post_accumulate_grad_hook` so peak Wake
        VRAM stays <= 8.5 GB on 4B BF16 models (safe on 12 GB RTX 3060).
      - Sleep phase dispatches cleanly to `sleep_recal()` (Mode 3) or `sleep_svd_kl()` (Mode 4).
    """

    def __init__(self, model: nn.Module, cfg: SleepWONMConfig):
        self.model = model
        self.cfg = cfg
        self.layers = get_decoder_layers(model)
        self.down_mods = [get_down_proj(l) for l in self.layers]
        self.n_layers = len(self.down_mods)
        self.d_ff = self.down_mods[0].in_features
        self.d_model = self.down_mods[0].out_features
        self.device = self.down_mods[0].weight.device

        raw_rms = [
            float(m.weight.detach().float().pow(2).mean().sqrt().clamp(min=1e-6).item())
            for m in self.down_mods
        ]
        self.mean_w_rms = sum(raw_rms) / max(1, len(raw_rms))
        self.layer_w_rms = [r / max(1e-8, self.mean_w_rms) for r in raw_rms]
        self.w_scale = (
            (self.mean_w_rms / max(1e-8, float(self.cfg.ref_weight_rms)))
            if self.cfg.scale_by_weight_rms
            else 1.0
        )

        # Online routing and protection state (~1.4 MB per tensor on 350K slots)
        self.bg_e2 = torch.zeros((self.n_layers, self.d_ff), dtype=torch.float32, device=self.device)
        self.med_bg = torch.full((self.n_layers, 1), 1e-4, dtype=torch.float32, device=self.device)
        self.hub_shield = torch.zeros((self.n_layers, self.d_ff), dtype=torch.bool, device=self.device)
        self.mem_shield = torch.zeros((self.n_layers, self.d_ff), dtype=torch.bool, device=self.device)
        self.mem_e2 = torch.zeros((self.n_layers, self.d_ff), dtype=torch.float32, device=self.device)
        self.delta_load = torch.zeros((self.n_layers, self.d_ff), dtype=torch.float32, device=self.device)

        self.stream_e2_sum = torch.zeros((self.n_layers, self.d_ff), dtype=torch.float32, device=self.device)
        self.usage_count = torch.zeros((self.n_layers, self.d_ff), dtype=torch.int32, device=self.device)
        self.total_usage_ever = torch.zeros((self.n_layers, self.d_ff), dtype=torch.int32, device=self.device)
        self.cycle_seen = 0
        self.total_seen = 0
        self.n_clipped_steps = 0
        self.sleep_events: list[dict[str, Any]] = []

        # CPU snapshots of W_down for exact delta-norm computation (Mode 3) and sparse SVD (Mode 4)
        self._init_down_cpu = snapshot_down_weights_cpu(self.down_mods)
        self._cycle_start_down_cpu = [w.clone() for w in self._init_down_cpu]
        self._cycle_touched_cols: list[set[int]] = [set() for _ in range(self.n_layers)]
        # Unlabeled prompts ONLY (zero ground-truth answers!) for Mode 4 self-dreaming
        self._cycle_prompts: list[str] = []
        self._past_prompts: list[str] = []

    def set_background_energy(self, bg_e2: torch.Tensor) -> None:
        self.bg_e2 = bg_e2.to(device=self.device, dtype=torch.float32)
        self.med_bg = nonzero_layer_median(self.bg_e2)
        if self.cfg.bg_protect_quantile < 1.0:
            q_thresh = torch.quantile(self.bg_e2, self.cfg.bg_protect_quantile, dim=1, keepdim=True)
            self.hub_shield = self.bg_e2 > q_thresh
        else:
            self.hub_shield.zero_()

    def _select_slots(self, cur_e2: torch.Tensor) -> dict[int, torch.Tensor]:
        total_slots = self.n_layers * self.d_ff
        k_req = min(max(0, int(self.cfg.top_k)), total_slots)
        if k_req == 0:
            return {}

        stream_mean = (
            (self.stream_e2_sum / float(self.cycle_seen))
            if self.cycle_seen > 0
            else torch.zeros_like(self.bg_e2)
        )
        base_denom = (
            self.bg_e2
            + self.mem_e2
            + self.cfg.beta_stream * stream_mean
            + self.cfg.gamma_floor * self.med_bg
        )
        raw_scores = cur_e2 / base_denom

        if self.cfg.soft_alpha > 0.0:
            raw_scores = raw_scores / (1.0 + self.cfg.soft_alpha * self.usage_count.float()).pow(2)

        if self.cfg.mode == "v2_sleep_recal" and self.cfg.recal_delta_alpha > 0.0:
            raw_scores = raw_scores / (1.0 + self.cfg.recal_delta_alpha * self.delta_load)

        locked = self.hub_shield | self.mem_shield | (self.usage_count >= self.cfg.c_max) | (cur_e2 <= 0.0)
        if self.cfg.min_act_rel > 0.0:
            dead_mask = cur_e2 < (self.cfg.min_act_rel * self.med_bg)
            live_avail = (~locked) & (~dead_mask)
            if int(live_avail.sum().item()) >= k_req:
                locked = locked | dead_mask

        # Safety fallback: if mem_shield + hub_shield ever starves slots, fall back to hub_shield only
        if int((~locked).sum().item()) < k_req and self.mem_shield.any():
            locked = self.hub_shield | (self.usage_count >= self.cfg.c_max) | (cur_e2 <= 0.0)

        by_layer: dict[int, list[int]] = {}
        if self.cfg.alloc_policy == "per_layer":
            per_l = k_req // self.n_layers
            rem = k_req - per_l * self.n_layers
            if per_l == 0:
                peaks = []
                for li in range(self.n_layers):
                    sc_l = raw_scores[li].masked_fill(locked[li], -1.0)
                    v, ci = sc_l.max(dim=0)
                    if float(v.item()) > 0.0:
                        peaks.append((float(v.item()), li, int(ci.item())))
                peaks.sort(key=lambda t: t[0], reverse=True)
                for _v, li, ci in peaks[:rem]:
                    by_layer.setdefault(li, []).append(ci)
            else:
                for li in range(self.n_layers):
                    k_l = per_l + (1 if li < rem else 0)
                    sc_l = raw_scores[li].masked_fill(locked[li], -1.0)
                    vals, cols = torch.topk(sc_l, min(k_l, self.d_ff))
                    chosen = [c for v, c in zip(vals.cpu().tolist(), cols.cpu().tolist()) if v > 0.0]
                    if chosen:
                        by_layer[li] = chosen
        else:
            sc = raw_scores.masked_fill(locked, -1.0).reshape(-1)
            vals, flat_idx = torch.topk(sc, k_req)
            for v, fi in zip(vals.cpu().tolist(), flat_idx.cpu().tolist()):
                if v > 0.0:
                    by_layer.setdefault(fi // self.d_ff, []).append(fi % self.d_ff)

        return {
            li: torch.tensor(cols, dtype=torch.long, device=self.device)
            for li, cols in by_layer.items()
        }

    @torch.no_grad()
    def _apply_sparse_step(
        self,
        down_params: list[nn.Parameter],
        by_layer: dict[int, torch.Tensor],
        grad_bufs: dict[int, torch.Tensor],
        orig_fp32: dict[int, torch.Tensor],
        delta_fp32: dict[int, torch.Tensor],
    ) -> dict[str, float]:
        if not by_layer:
            return {"gnorm": 0.0, "clipped": 0.0}

        eff_step_scale = self.cfg.step_scale * self.w_scale
        eff_max_lr = self.cfg.max_lr * self.w_scale

        if self.cfg.per_layer_norm:
            n_active_l = len(by_layer)
            per_l_budget = eff_step_scale / math.sqrt(max(1, n_active_l))
            tot_norm2 = 0.0
            clipped_any = 0.0
            for li, cols in by_layer.items():
                g = grad_bufs.get(li)
                if g is None or not torch.isfinite(g).all():
                    continue
                gn = float(g.pow(2).sum().item())
                gn_sqrt = math.sqrt(gn) if math.isfinite(gn) and gn >= 0.0 else float("nan")
                if not math.isfinite(gn_sqrt) or gn_sqrt <= 1e-12:
                    continue
                tot_norm2 += gn
                l_bud = per_l_budget * self.layer_w_rms[li]
                raw_sc = l_bud / gn_sqrt
                sc = min(eff_max_lr, raw_sc)
                if raw_sc > eff_max_lr:
                    clipped_any = 1.0
                delta_fp32[li] -= sc * g
                down_params[li].data[:, cols] = (orig_fp32[li] + delta_fp32[li]).to(down_params[li].dtype)
            if clipped_any > 0.0:
                self.n_clipped_steps += 1
            return {"gnorm": math.sqrt(tot_norm2), "clipped": clipped_any}

        norm2 = 0.0
        for li in by_layer:
            g = grad_bufs.get(li)
            if g is None:
                continue
            if not torch.isfinite(g).all():
                return {"gnorm": 0.0, "clipped": 1.0}
            norm2 += float(g.pow(2).sum().item())
        gnorm = math.sqrt(norm2) if math.isfinite(norm2) and norm2 >= 0.0 else float("nan")
        if not math.isfinite(gnorm) or gnorm <= 1e-12:
            return {"gnorm": 0.0, "clipped": 1.0}
        raw_sc = eff_step_scale / gnorm
        sc = min(eff_max_lr, raw_sc)
        clipped = 1.0 if raw_sc > eff_max_lr else 0.0
        if clipped > 0.0:
            self.n_clipped_steps += 1
        for li, cols in by_layer.items():
            g = grad_bufs.get(li)
            if g is None:
                continue
            delta_fp32[li] -= sc * g
            down_params[li].data[:, cols] = (orig_fp32[li] + delta_fp32[li]).to(down_params[li].dtype)
        return {"gnorm": gnorm, "clipped": clipped}

    def learn_example(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        prompt_start: int = 0,
        prompt_text: Optional[str] = None,
    ) -> dict[str, float]:
        """Wake step: claim <= top_k slots and update via FP32 sparse-delta + low-VRAM grad hooks."""
        input_ids = input_ids.to(self.device)
        labels = labels.to(self.device)
        was_training = self.model.training
        down_params = [m.weight for m in self.down_mods]
        fwd_hooks = []
        grad_hooks = []

        try:
            for p in self.model.parameters():
                p.requires_grad_(False)

            # 1. Capture activation energy cur_e2 in eval() mode
            cur_e2 = torch.zeros((self.n_layers, self.d_ff), dtype=torch.float32, device=self.device)
            s0 = min(prompt_start, max(0, input_ids.shape[1] - 1))

            for li, mod in enumerate(self.down_mods):
                def mk_fwd(idx: int):
                    def fn(_m, inp, _out):
                        sl = inp[0][:, s0:, :]
                        if sl.shape[1] == 0:
                            sl = inp[0][:, -1:, :]
                        cur_e2[idx] = sl.detach().float().reshape(-1, self.d_ff).pow(2).mean(dim=0)
                    return fn
                fwd_hooks.append(mod.register_forward_hook(mk_fwd(li)))

            self.model.eval()
            with torch.no_grad():
                loss_before = float(self.model(input_ids=input_ids, labels=labels, use_cache=False).loss.item())
            for h in fwd_hooks:
                h.remove()
            fwd_hooks.clear()

            if not math.isfinite(loss_before):
                return {"loss_before": loss_before, "loss_after": loss_before, "n_claimed": 0, "n_clipped": 0}

            # 2. Select and lock slots
            by_layer = self._select_slots(cur_e2)
            self.stream_e2_sum += cur_e2
            self.cycle_seen += 1
            self.total_seen += 1
            if prompt_text is not None:
                self._cycle_prompts.append(prompt_text)

            for li, cols in by_layer.items():
                self.usage_count[li, cols] += 1
                self.total_usage_ever[li, cols] += 1
                for c in cols.cpu().tolist():
                    self._cycle_touched_cols[li].add(c)

            if not by_layer:
                return {"loss_before": loss_before, "loss_after": loss_before, "n_claimed": 0, "n_clipped": 0}

            # 3. Low-VRAM sparse gradient extraction via post-accumulate-grad hooks + FP32 delta buffer
            orig_fp32 = {
                li: down_params[li].data[:, cols].detach().float().clone()
                for li, cols in by_layer.items()
            }
            delta_fp32 = {li: torch.zeros_like(buf) for li, buf in orig_fp32.items()}
            grad_bufs = {li: torch.zeros_like(buf) for li, buf in orig_fp32.items()}

            for li, cols in by_layer.items():
                down_params[li].requires_grad_(True)
                def mk_ghook(cols_t: torch.Tensor, gbuf: torch.Tensor):
                    def _gh(p: torch.Tensor) -> None:
                        if p.grad is not None:
                            gbuf.add_(p.grad.detach()[:, cols_t].float())
                            p.grad = None
                    return _gh
                grad_hooks.append(down_params[li].register_post_accumulate_grad_hook(mk_ghook(cols, grad_bufs[li])))

            self.model.train()
            clipped_count = 0
            loss_after = loss_before
            for st in range(1, self.cfg.steps_per_example + 1):
                for gb in grad_bufs.values():
                    gb.zero_()
                loss = self.model(input_ids=input_ids, labels=labels, use_cache=False).loss
                lv = float(loss.item())
                if not math.isfinite(lv):
                    break
                if st > 1 and lv < self.cfg.stop_loss:
                    loss_after = lv
                    break
                loss.backward()
                step_info = self._apply_sparse_step(down_params, by_layer, grad_bufs, orig_fp32, delta_fp32)
                clipped_count += int(step_info["clipped"])
                loss_after = lv

            self.model.eval()
            with torch.no_grad():
                loss_after = float(self.model(input_ids=input_ids, labels=labels, use_cache=False).loss.item())

            return {
                "loss_before": loss_before,
                "loss_after": loss_after,
                "n_claimed": sum(len(c) for c in by_layer.values()),
                "n_clipped": clipped_count,
            }
        finally:
            for h in fwd_hooks:
                h.remove()
            for h in grad_hooks:
                h.remove()
            for p in down_params:
                p.requires_grad_(False)
                p.grad = None
            self.model.train(was_training)

    # -----------------------------------------------------------------------
    # Sleep Mode 3: Fast Zero-Replay Delta-Norm-Aware Recalibration Sleep
    # -----------------------------------------------------------------------
    @torch.no_grad()
    def sleep_recal(self, wt_bg_ids: torch.Tensor, bsz: int = 2) -> dict[str, Any]:
        """
        Delta-Norm-Aware Recalibration Sleep (zero replay, <5s):
          1. Measure exact cumulative per-column ||Delta W_down[:, j]||_2^2 across all layers.
          2. Recalibrate bg_e2 and hub_shield on WikiText under the updated weights.
          3. Fold cycle wake_e2 weighted by normalized delta-norm into persistent mem_e2,
             update continuous delta_load damping, and hard-shield ONLY the top load-bearing
             core columns (freeing ~85% of low-delta previously claimed columns cleanly!).
          4. Reset per-cycle usage_count and stream_e2_sum for the next Wake cycle.
        """
        t0 = time.time()
        cycle_idx = len(self.sleep_events) + 1
        wake_e2_cycle = self.stream_e2_sum / float(max(1, self.cycle_seen))

        cum_norm2 = torch.zeros((self.n_layers, self.d_ff), dtype=torch.float32, device=self.device)
        for li, (mod, w0_cpu) in enumerate(zip(self.down_mods, self._init_down_cpu)):
            diff = mod.weight.data.float() - w0_cpu.to(device=self.device, dtype=torch.float32)
            cum_norm2[li] = diff.pow(2).sum(dim=0)

        med_d2 = nonzero_layer_median(cum_norm2, min_val=1e-10, fallback=1e-6)
        d_rel = (cum_norm2 / med_d2).clamp(max=20.0)

        # Hard-shield ONLY the top (1 - q) load-bearing columns among nonzero-delta slots per layer
        new_mem_shield = torch.zeros((self.n_layers, self.d_ff), dtype=torch.bool, device=self.device)
        n_nonzero_total = 0
        n_locked_core = 0
        for li in range(self.n_layers):
            row = cum_norm2[li]
            nz_mask = row > 1e-10
            n_nz = int(nz_mask.sum().item())
            n_nonzero_total += n_nz
            if n_nz > 0 and self.cfg.recal_hard_quantile < 1.0:
                thr = torch.quantile(row[nz_mask], self.cfg.recal_hard_quantile)
                core_mask = row > thr
                new_mem_shield[li] = core_mask
                n_locked_core += int(core_mask.sum().item())

        self.mem_shield = new_mem_shield
        self.delta_load = d_rel
        self.mem_e2 = self.mem_e2 + self.cfg.recal_mem_gamma * wake_e2_cycle * (
            1.0 + self.cfg.recal_delta_kappa * d_rel
        )

        # Recalibrate bg_e2 on WikiText under updated model weights
        new_bg = measure_bg_energy(self.model, wt_bg_ids, bsz=bsz)
        self.set_background_energy(new_bg)

        prev_claimed = int((self.usage_count > 0).sum().item())
        freed_slots = max(0, prev_claimed - n_locked_core)
        freed_pct = round(100.0 * freed_slots / max(1, prev_claimed), 2)

        # Reset hippocampal per-cycle counters
        self.usage_count.zero_()
        self.stream_e2_sum.zero_()
        self.cycle_seen = 0
        self._cycle_start_down_cpu = snapshot_down_weights_cpu(self.down_mods)
        self._cycle_touched_cols = [set() for _ in range(self.n_layers)]
        self._past_prompts.extend(self._cycle_prompts)
        self._cycle_prompts.clear()

        ev = {
            "cycle": cycle_idx,
            "kind": "recal",
            "t_boundary": self.total_seen,
            "prev_cycle_claimed": prev_claimed,
            "nonzero_delta_cols": n_nonzero_total,
            "core_locked_cols": n_locked_core,
            "freed_low_delta_cols": freed_slots,
            "freed_pct": freed_pct,
            "median_col_dnorm": round(float(med_d2.sqrt().mean().item()), 5),
            "sleep_sec": round(time.time() - t0, 2),
        }
        self.sleep_events.append(ev)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return ev

    # -----------------------------------------------------------------------
    # Sleep Mode 4: Spectral Low-Rank + KL-Anchored Dream Self-Distillation
    # -----------------------------------------------------------------------
    def sleep_svd_kl(
        self,
        tok,
        wt_bg_ids: torch.Tensor,
        kl_anchors: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        seed: int = 42,
        bsz_bg: int = 2,
    ) -> dict[str, Any]:
        """
        SVD-Initialized + KL-Anchored Offline Dream Self-Distillation Sleep:
          1. Self-generate unlabeled dream completions from the woken teacher model
             using ONLY bare cycle prompts (+ small sample of past unlabeled prompts;
             strictly ZERO ground-truth labels!).
          2. Compute exact economy SVD of each layer's sparse wake delta Delta_W_wake,
             revert W_down back to cycle-start base, and initialize a lightweight FP32
             low-rank neocortical adapter on (W_gate, W_up, W_down) with W_down's (B, A)
             seeded directly from the top-r SVD of Delta_W_wake.
          3. Optimize ONLY the low-rank sleep adapter with L_dream + lambda_kl * KL_topK
             against cached WikiText anchor log-probs (peak VRAM <= 9.5 GB on 4B BF16).
          4. Merge adapter cleanly into base weights, remove wrappers, recalibrate bg_e2,
             and reset usage_count = 0 and stream_e2_sum = 0 for a 100% fresh Wake cycle.
        """
        t0 = time.time()
        cycle_idx = len(self.sleep_events) + 1
        was_training = self.model.training
        rng = random.Random(seed + 1000 * cycle_idx)

        # 1. Self-generate dream completions from woken teacher (ZERO ground-truth answers!)
        cur_prompts = list(self._cycle_prompts)
        if len(cur_prompts) > self.cfg.max_dreams_current:
            cur_prompts = rng.sample(cur_prompts, self.cfg.max_dreams_current)
        past_sample = list(self._past_prompts)
        if len(past_sample) > self.cfg.max_dreams_past:
            past_sample = rng.sample(past_sample, self.cfg.max_dreams_past)
        dream_prompts = cur_prompts + past_sample

        dream_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        if dream_prompts:
            self.model.eval()
            dream_outs = batched_generate(
                self.model,
                tok,
                dream_prompts,
                max_new_tokens=self.cfg.dream_max_new_tokens,
                bsz=min(32, max(1, len(dream_prompts))),
            )
            eos = tok.eos_token or ""
            for p_str, y_str in zip(dream_prompts, dream_outs):
                y_clean = y_str.strip().split("\n")[0].strip()
                if not y_clean:
                    continue
                p_ids = tok(p_str, add_special_tokens=False).input_ids
                f_ids = tok(p_str + y_clean + eos, add_special_tokens=False).input_ids
                if len(f_ids) <= len(p_ids):
                    continue
                inp = torch.tensor([f_ids], dtype=torch.long)
                lbl = inp.clone()
                lbl[:, : len(p_ids)] = -100
                dream_pairs.append((inp, lbl))

        # 2. Extract exact economy SVD of Delta_W_wake per layer, revert W_down, install sleep adapters
        for p in self.model.parameters():
            p.requires_grad_(False)

        svd_energies: list[float] = []
        wrapped_records: list[tuple[nn.Module, str, _LowRankLinearAdapter]] = []
        trainable_params: list[nn.Parameter] = []

        try:
            with torch.no_grad():
                for li, layer in enumerate(self.layers):
                    mlp = getattr(layer, "mlp", None) or getattr(layer, "feed_forward", None)
                    gate_m, up_m, down_m = get_mlp_projections(layer)
                    w0_cpu = self._cycle_start_down_cpu[li]

                    touched = sorted(self._cycle_touched_cols[li])
                    init_B: Optional[torch.Tensor] = None
                    init_A: Optional[torch.Tensor] = None

                    if touched:
                        cols_t = torch.tensor(touched, dtype=torch.long)
                        w_cur_cols = down_m.weight.data[:, cols_t.to(self.device)].float()
                        w_prev_cols = w0_cpu[:, cols_t].to(device=self.device, dtype=torch.float32)
                        delta_cols = w_cur_cols - w_prev_cols
                        r_eff = min(self.cfg.sleep_rank, delta_cols.shape[0], delta_cols.shape[1])
                        if r_eff > 0 and float(delta_cols.pow(2).sum().item()) > 1e-12:
                            U, S, Vh = torch.linalg.svd(delta_cols, full_matrices=False)
                            tot_e = float(S.pow(2).sum().item())
                            kept_e = float(S[:r_eff].pow(2).sum().item())
                            svd_energies.append(kept_e / max(1e-12, tot_e))
                            s_sqrt = S[:r_eff].clamp(min=0.0).sqrt()
                            init_B = U[:, :r_eff] * s_sqrt.unsqueeze(0)
                            init_A = torch.zeros(
                                (r_eff, self.d_ff), device=self.device, dtype=torch.float32
                            )
                            init_A[:, cols_t.to(self.device)] = s_sqrt.unsqueeze(1) * Vh[:r_eff, :]

                    # Revert W_down cleanly to cycle-start base (clearing transient sparse buffer!)
                    down_m.weight.data.copy_(w0_cpu.to(device=self.device, dtype=down_m.weight.dtype))

                    # Wrap (gate_proj, up_proj, down_proj) with lightweight low-rank sleep adapters
                    down_attr = "down_proj" if hasattr(mlp, "down_proj") else "w2"
                    down_ad = _LowRankLinearAdapter(down_m, self.cfg.sleep_rank, init_B=init_B, init_A=init_A)
                    setattr(mlp, down_attr, down_ad)
                    wrapped_records.append((mlp, down_attr, down_ad))
                    trainable_params.extend([down_ad.lora_A, down_ad.lora_B])

                    if gate_m is not None:
                        gate_attr = "gate_proj" if hasattr(mlp, "gate_proj") else "w1"
                        gate_ad = _LowRankLinearAdapter(gate_m, self.cfg.sleep_rank)
                        setattr(mlp, gate_attr, gate_ad)
                        wrapped_records.append((mlp, gate_attr, gate_ad))
                        trainable_params.extend([gate_ad.lora_A, gate_ad.lora_B])

                    if up_m is not None:
                        up_attr = "up_proj" if hasattr(mlp, "up_proj") else "w3"
                        up_ad = _LowRankLinearAdapter(up_m, self.cfg.sleep_rank)
                        setattr(mlp, up_attr, up_ad)
                        wrapped_records.append((mlp, up_attr, up_ad))
                        trainable_params.extend([up_ad.lora_A, up_ad.lora_B])

            # 3. KL-Anchored Dream Self-Distillation (micro-batched for <= 9.5 GB VRAM on RTX 3060)
            dream_loss_first: Optional[float] = None
            dream_loss_last = 0.0
            kl_loss_last = 0.0
            n_opt_steps = 0

            if dream_pairs and self.cfg.sleep_epochs > 0:
                opt = torch.optim.AdamW(trainable_params, lr=self.cfg.sleep_lr, weight_decay=0.0)
                self.model.train()
                anchor_idx = 0
                for _ep in range(self.cfg.sleep_epochs):
                    rng.shuffle(dream_pairs)
                    for start in range(0, len(dream_pairs), self.cfg.sleep_bsz):
                        batch = dream_pairs[start : start + self.cfg.sleep_bsz]
                        opt.zero_grad(set_to_none=True)
                        b_dream_loss = 0.0
                        valid_in_b = 0
                        for inp_cpu, lbl_cpu in batch:
                            inp_d = inp_cpu.to(self.device)
                            lbl_d = lbl_cpu.to(self.device)
                            loss_d = self.model(input_ids=inp_d, labels=lbl_d, use_cache=False).loss
                            lv = float(loss_d.item())
                            if not math.isfinite(lv):
                                continue
                            (loss_d / float(len(batch))).backward()
                            b_dream_loss += lv
                            valid_in_b += 1

                        if valid_in_b == 0:
                            continue
                        avg_d = b_dream_loss / float(valid_in_b)
                        if dream_loss_first is None:
                            dream_loss_first = avg_d
                        dream_loss_last = avg_d

                        # Top-K WikiText KL anchor step (single anchor chunk -> tiny activation footprint!)
                        if kl_anchors and self.cfg.lambda_kl > 0.0:
                            anc_ids, anc_idx, anc_lp = kl_anchors[anchor_idx % len(kl_anchors)]
                            anchor_idx += 1
                            anc_ids_d = anc_ids.to(self.device)
                            anc_idx_d = anc_idx.to(self.device)
                            anc_lp_d = anc_lp.to(self.device)
                            stu_logits = self.model(input_ids=anc_ids_d, use_cache=False).logits[:, :-1, :].float()
                            stu_logp = F.log_softmax(stu_logits, dim=-1).gather(-1, anc_idx_d)
                            p_anc = anc_lp_d.exp()
                            kl_val = (p_anc * (anc_lp_d - stu_logp)).sum(dim=-1).clamp(min=0.0).mean()
                            kv = float(kl_val.item())
                            if math.isfinite(kv):
                                (self.cfg.lambda_kl * kl_val).backward()
                                kl_loss_last = kv

                        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                        opt.step()
                        n_opt_steps += 1
                del opt
        finally:
            # 4. Always merge & unwrap sleep adapters cleanly so base model has ZERO leftover wrappers
            with torch.no_grad():
                for mlp, attr, ad in wrapped_records:
                    base_lin = ad.merge_into_base()
                    setattr(mlp, attr, base_lin)
            wrapped_records.clear()
            trainable_params.clear()
            # Refresh down_mods references and freeze all parameters
            self.down_mods = [get_down_proj(l) for l in self.layers]
            for p in self.model.parameters():
                p.requires_grad_(False)
                p.grad = None
            self.model.train(was_training)
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        # Recalibrate bg_e2 and reset hippocampal buffer completely
        new_bg = measure_bg_energy(self.model, wt_bg_ids, bsz=bsz_bg)
        self.set_background_energy(new_bg)
        self.usage_count.zero_()
        self.stream_e2_sum.zero_()
        self.cycle_seen = 0
        self._cycle_start_down_cpu = snapshot_down_weights_cpu(self.down_mods)
        self._cycle_touched_cols = [set() for _ in range(self.n_layers)]
        self._past_prompts.extend(self._cycle_prompts)
        self._cycle_prompts.clear()

        ev = {
            "cycle": cycle_idx,
            "kind": "svd_kl",
            "t_boundary": self.total_seen,
            "n_dreams": len(dream_pairs),
            "n_opt_steps": n_opt_steps,
            "mean_svd_energy_retained": round(float(np.mean(svd_energies)), 4) if svd_energies else 0.0,
            "dream_loss_first": round(dream_loss_first, 4) if dream_loss_first is not None else 0.0,
            "dream_loss_last": round(dream_loss_last, 4),
            "kl_anchor_last": round(kl_loss_last, 5),
            "sleep_sec": round(time.time() - t0, 2),
        }
        self.sleep_events.append(ev)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return ev


# ---------------------------------------------------------------------------
# Trajectory Runner & Checkpoint Evaluator
# ---------------------------------------------------------------------------
def build_mode_config(mode: str, args: argparse.Namespace) -> SleepWONMConfig:
    if mode == "v1_hard_c1":
        return SleepWONMConfig(
            mode=mode,
            top_k=args.top_k,
            step_scale=0.30,
            max_lr=0.75,
            per_layer_norm=True,
            steps_per_example=3,
            c_max=1,
            soft_alpha=0.0,
            min_act_rel=0.05,
            alloc_policy="global",
            scale_by_weight_rms=True,
        )
    if mode == "v1_soft_rollover":
        return SleepWONMConfig(
            mode=mode,
            top_k=args.top_k,
            step_scale=0.30,
            max_lr=0.75,
            per_layer_norm=True,
            steps_per_example=3,
            c_max=8,
            soft_alpha=1.5,
            min_act_rel=0.05,
            alloc_policy="per_layer",
            scale_by_weight_rms=True,
        )
    if mode == "v2_sleep_recal":
        return SleepWONMConfig(
            mode=mode,
            top_k=args.top_k,
            step_scale=0.30,
            max_lr=0.75,
            per_layer_norm=True,
            steps_per_example=3,
            c_max=1,
            soft_alpha=0.0,
            min_act_rel=0.05,
            alloc_policy="per_layer",
            scale_by_weight_rms=True,
        )
    if mode == "v2_sleep_svd_kl":
        return SleepWONMConfig(
            mode=mode,
            top_k=args.top_k,
            step_scale=0.30,
            max_lr=0.75,
            per_layer_norm=True,
            steps_per_example=3,
            c_max=1,
            soft_alpha=0.0,
            min_act_rel=0.05,
            alloc_policy="per_layer",
            scale_by_weight_rms=True,
            sleep_rank=args.sleep_rank,
            sleep_epochs=args.sleep_epochs,
            sleep_bsz=args.sleep_bsz,
            sleep_lr=args.sleep_lr,
            lambda_kl=args.lambda_kl,
        )
    raise ValueError(f"Unknown mode: {mode}")


def eval_sleep_checkpoint(
    model: nn.Module,
    tok,
    stream_seen: list[dict[str, Any]],
    known_items: list[dict[str, Any]],
    mmlu_items: list[dict[str, Any]],
    wt_val_ids: torch.Tensor,
    base_lp_cache: list[torch.Tensor],
    base_known_f1: float,
    cycle_len: int,
    eval_bsz: int = 24,
) -> dict[str, Any]:
    t0 = time.time()
    new_res = eval_qa_list(model, tok, stream_seen, q_key="q", bsz=eval_bsz)
    f1s = new_res["f1s"]
    n = len(f1s)
    k_edge = min(100, max(1, n // 4))
    cycle_f1s: dict[str, float] = {}
    for c_start in range(0, n, cycle_len):
        c_end = min(n, c_start + cycle_len)
        c_idx = (c_start // cycle_len) + 1
        cycle_f1s[f"cycle{c_idx}_f1"] = round(100.0 * float(np.mean(f1s[c_start:c_end])), 2)

    kn_f1 = eval_qa_list(model, tok, known_items, q_key="q", bsz=eval_bsz)["f1"] if known_items else 0.0
    kn_drop = round(100.0 * (base_known_f1 - kn_f1) / max(1e-6, base_known_f1), 2) if known_items else 0.0
    mmlu_acc = eval_mmlu(model, tok, mmlu_items, bsz=8) if mmlu_items else 0.0
    wt_ppl, wt_kl = eval_wt_ppl_and_kl(model, wt_val_ids, base_lp_cache, bsz=2)

    return {
        "n_seen": n,
        "new_f1": new_res["f1"],
        "new_em": new_res["em"],
        "early_f1": round(100.0 * float(np.mean(f1s[:k_edge])), 2) if n else 0.0,
        "late_f1": round(100.0 * float(np.mean(f1s[-k_edge:])), 2) if n else 0.0,
        "cycle_f1s": cycle_f1s,
        "known_f1": kn_f1,
        "known_forget_pct": kn_drop,
        "mmlu_acc": mmlu_acc,
        "wt_ppl": wt_ppl,
        "wt_kl": wt_kl,
        "eval_sec": round(time.time() - t0, 1),
    }


def run_mode_trajectory(
    model: nn.Module,
    tok,
    cfg: SleepWONMConfig,
    stream: list[dict[str, Any]],
    known_items: list[dict[str, Any]],
    mmlu_items: list[dict[str, Any]],
    init_bg_e2: torch.Tensor,
    wt_bg_ids: torch.Tensor,
    wt_val_ids: torch.Tensor,
    base_lp_cache: list[torch.Tensor],
    kl_anchors: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    base_known_f1: float,
    sleep_every: int,
    seed: int = 42,
    eval_bsz: int = 24,
    on_checkpoint=None,
) -> dict[str, Any]:
    device = next(model.parameters()).device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    ctrl = SleepWONMController(model, cfg)
    ctrl.set_background_energy(init_bg_e2)
    prompt_prefix = compute_prompt_prefix_len(tok)
    n_total = len(stream)
    checkpoints = set(range(sleep_every, n_total + 1, sleep_every))
    checkpoints.add(n_total)

    t_start = time.time()
    points: list[dict[str, Any]] = []
    n_unshielded_init = max(1, int((~ctrl.hub_shield).sum().item()))

    print(
        f"\n=== MODE: {cfg.mode} (N={n_total}, W={sleep_every}, k={cfg.top_k}, "
        f"c_max={cfg.c_max}, soft_alpha={cfg.soft_alpha}, w_scale={ctrl.w_scale:.3f}) ===",
        flush=True,
    )

    for idx, item in enumerate(stream, 1):
        p_txt = make_qa_prompt(tok, item["q"])
        inp, labels, _p_end = encode_qa_pair(tok, item["q"], item["a"], device=device)
        p_start = min(prompt_prefix, max(0, inp.shape[1] - 2))
        ctrl.learn_example(inp, labels, prompt_start=p_start, prompt_text=p_txt)

        if idx in checkpoints:
            # Evaluate at boundary t = 500, 1000, 1500
            ev = eval_sleep_checkpoint(
                model,
                tok,
                stream[:idx],
                known_items,
                mmlu_items,
                wt_val_ids,
                base_lp_cache,
                base_known_f1,
                cycle_len=sleep_every,
                eval_bsz=eval_bsz,
            )
            unique_ever = int((ctrl.total_usage_ever > 0).sum().item())
            unique_cycle = int((ctrl.usage_count > 0).sum().item())
            peak_gb = (
                round(float(torch.cuda.max_memory_allocated() / 1e9), 2)
                if device.type == "cuda"
                else 0.0
            )
            pt = {
                **ev,
                "unique_slots_cycle": unique_cycle,
                "unique_slots_ever": unique_ever,
                "cycle_fill_pct": round(100.0 * unique_cycle / n_unshielded_init, 2),
                "ever_fill_pct": round(100.0 * unique_ever / n_unshielded_init, 2),
                "max_cycle_hits": int(ctrl.usage_count.max().item()),
                "n_clipped_steps": int(ctrl.n_clipped_steps),
                "peak_vram_gb": peak_gb,
                "elapsed_sec": round(time.time() - t_start, 1),
            }
            points.append(pt)
            cyc_str = " ".join(f"{k}={v:.1f}%" for k, v in pt["cycle_f1s"].items())
            print(
                f"  [{cfg.mode:16s} t={idx:4d}] NEW={pt['new_f1']:5.1f}% ({cyc_str}) | "
                f"Known={pt['known_f1']:5.1f}% ({pt['known_forget_pct']:+5.1f}%) | "
                f"MMLU={pt['mmlu_acc']:5.1f}% | PPL={pt['wt_ppl']:.2f} | KL={pt['wt_kl']:.5f} | "
                f"Fill={pt['cycle_fill_pct']:.1f}% | VRAM={peak_gb:.2f}GB",
                flush=True,
            )
            if on_checkpoint is not None:
                on_checkpoint(points, ctrl.sleep_events)

            # Trigger Sleep Consolidation at internal cycle boundaries (t = 500, 1000; NOT after final t = N)
            if idx < n_total:
                if cfg.mode == "v2_sleep_recal":
                    sev = ctrl.sleep_recal(wt_bg_ids, bsz=2)
                    print(
                        f"    [SLEEP #{sev['cycle']} recal] freed={sev['freed_low_delta_cols']} "
                        f"({sev['freed_pct']:.1f}%), core_locked={sev['core_locked_cols']}, "
                        f"med_dW={sev['median_col_dnorm']:.5f} ({sev['sleep_sec']}s)",
                        flush=True,
                    )
                elif cfg.mode == "v2_sleep_svd_kl":
                    sev = ctrl.sleep_svd_kl(tok, wt_bg_ids, kl_anchors, seed=seed, bsz_bg=2)
                    print(
                        f"    [SLEEP #{sev['cycle']} svd_kl] dreams={sev['n_dreams']}, "
                        f"svd_energy={sev['mean_svd_energy_retained']:.3f}, "
                        f"dream_loss={sev['dream_loss_first']:.3f}->{sev['dream_loss_last']:.3f}, "
                        f"kl_anc={sev['kl_anchor_last']:.5f} ({sev['sleep_sec']}s)",
                        flush=True,
                    )
                if on_checkpoint is not None:
                    on_checkpoint(points, ctrl.sleep_events)

    return {
        "mode": cfg.mode,
        "config": cfg.__dict__,
        "mean_w_rms": round(float(ctrl.mean_w_rms), 6),
        "w_scale": round(float(ctrl.w_scale), 4),
        "points": points,
        "sleep_events": ctrl.sleep_events,
    }


# ---------------------------------------------------------------------------
# Built-in Fast CPU Smoke Verification (--cpu-smoke)
# ---------------------------------------------------------------------------
def run_cpu_smoke() -> int:
    """Verify all 4 modes end-to-end on a tiny synthetic BF16 high-RMS transformer on CPU."""
    t0 = time.time()
    torch.manual_seed(42)
    vocab = 96

    class _StubTok:
        eos_token = "</s>"
        eos_token_id = 1
        pad_token_id = 0
        padding_side = "right"
        chat_template = None

        def _enc_one(self, s: str) -> list[int]:
            ids = [2 + (ord(c) % (vocab - 4)) for c in s]
            return ids[:256] if ids else [2]

        def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
            return self._enc_one(s)

        def decode(self, ids: torch.Tensor, skip_special_tokens: bool = True) -> str:
            vals = ids.tolist() if isinstance(ids, torch.Tensor) else list(ids)
            chars = [chr(65 + (int(v) % 26)) for v in vals if not skip_special_tokens or int(v) > 1]
            return "".join(chars[:12]) or "A"

        def __call__(
            self,
            text,
            return_tensors: Optional[str] = None,
            padding: bool = False,
            truncation: bool = False,
            max_length: int = 128,
            add_special_tokens: bool = False,
        ):
            if isinstance(text, str):
                ids = self._enc_one(text)[:max_length]
                if return_tensors == "pt":
                    return {"input_ids": torch.tensor([ids], dtype=torch.long)}
                return types.SimpleNamespace(input_ids=ids)
            seqs = [self._enc_one(t)[:max_length] for t in text]
            mlen = max(len(s) for s in seqs)
            padded = []
            for s in seqs:
                pad_n = mlen - len(s)
                if self.padding_side == "left":
                    padded.append([self.pad_token_id] * pad_n + s)
                else:
                    padded.append(s + [self.pad_token_id] * pad_n)
            return {"input_ids": torch.tensor(padded, dtype=torch.long)}

    class _TinyAttn(nn.Module):
        def __init__(self, d: int):
            super().__init__()
            self.qkv = nn.Linear(d, 3 * d, bias=False)
            self.o_proj = nn.Linear(d, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            q, k, v = self.qkv(x).chunk(3, dim=-1)
            y = F.scaled_dot_product_attention(
                q.unsqueeze(1), k.unsqueeze(1), v.unsqueeze(1), is_causal=True
            ).squeeze(1)
            return self.o_proj(y)

    class _TinyMLP(nn.Module):
        def __init__(self, d: int, d_ff: int):
            super().__init__()
            self.gate_proj = nn.Linear(d, d_ff, bias=False)
            self.up_proj = nn.Linear(d, d_ff, bias=False)
            self.down_proj = nn.Linear(d_ff, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    class _TinyLayer(nn.Module):
        def __init__(self, d: int, d_ff: int):
            super().__init__()
            self.norm1 = nn.RMSNorm(d)
            self.attn = _TinyAttn(d)
            self.norm2 = nn.RMSNorm(d)
            self.mlp = _TinyMLP(d, d_ff)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x + self.attn(self.norm1(x))
            return x + self.mlp(self.norm2(x))

    class _TinyLM(nn.Module):
        def __init__(self, d: int = 24, d_ff: int = 48, n_layers: int = 3):
            super().__init__()
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(vocab, d)
            self.model.layers = nn.ModuleList([_TinyLayer(d, d_ff) for _ in range(n_layers)])
            self.lm_head = nn.Linear(d, vocab, bias=False)

        def forward(
            self, input_ids: torch.Tensor, labels: Optional[torch.Tensor] = None, use_cache: bool = False
        ):
            h = self.model.embed_tokens(input_ids)
            for layer in self.model.layers:
                h = layer(h)
            logits = self.lm_head(h)
            loss = None
            if labels is not None:
                loss = F.cross_entropy(
                    logits[:, :-1, :].reshape(-1, logits.size(-1)),
                    labels[:, 1:].reshape(-1),
                    ignore_index=-100,
                )
            return types.SimpleNamespace(logits=logits, loss=loss)

        @torch.no_grad()
        def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 8, **_kw) -> torch.Tensor:
            cur = input_ids
            for _ in range(min(4, max_new_tokens)):
                nxt = self.forward(cur).logits[:, -1, :].argmax(dim=-1, keepdim=True)
                cur = torch.cat([cur, nxt], dim=1)
            return cur

    # Scale W_down RMS to 0.12 and cast to BF16 to verify scale-invariance & zero BF16 underflow
    model = _TinyLM(d=24, d_ff=48, n_layers=3)
    with torch.no_grad():
        for layer in model.model.layers:
            w = layer.mlp.down_proj.weight
            w.mul_(0.12 / max(float(w.float().pow(2).mean().sqrt().item()), 1e-8))
    model = model.to(torch.bfloat16)
    tok = _StubTok()

    snap = snapshot_state(model)
    wt_bg_ids = torch.randint(2, vocab - 2, (6, 16))
    wt_val_ids = torch.randint(2, vocab - 2, (4, 16))
    init_bg_e2 = measure_bg_energy(model, wt_bg_ids, bsz=2)
    base_lp_cache = cache_base_wt_logprobs(model, wt_val_ids, kl_chunks=4, bsz=2)
    kl_anchors = cache_topk_anchor_logprobs(model, wt_bg_ids[:4], top_k_vocab=16)

    stream = [
        {"q": f"Synthetic fact query number {i}?", "a": f"ANS{i}", "aliases": [f"ANS{i}"]}
        for i in range(12)
    ]
    known_items = [
        {"q": f"Known baseline probe {i}?", "a": f"KN{i}", "aliases": [f"KN{i}"]}
        for i in range(4)
    ]
    mmlu_items = [
        {"subject": "math", "question": f"Q{i}", "choices": ["x", "y", "z", "w"], "answer": i % 4}
        for i in range(4)
    ]
    base_known = eval_qa_list(model, tok, known_items, bsz=4)["f1"]
    base_ppl, base_kl = eval_wt_ppl_and_kl(model, wt_val_ids, base_lp_cache, bsz=2)
    assert math.isfinite(base_ppl) and math.isfinite(base_kl)

    smoke_args = argparse.Namespace(
        top_k=12,
        sleep_rank=4,
        sleep_epochs=1,
        sleep_bsz=4,
        sleep_lr=2e-4,
        lambda_kl=0.5,
    )

    all_modes = ("v1_hard_c1", "v1_soft_rollover", "v2_sleep_recal", "v2_sleep_svd_kl")
    results_out: dict[str, Any] = {"base_ppl": base_ppl, "base_kl": base_kl, "trajectories": {}}

    with tempfile.TemporaryDirectory() as tmpd:
        ckpt_json = os.path.join(tmpd, "cpu_smoke_sleep_v2.json")
        for mode in all_modes:
            restore_state(model, snap)
            for k, p in model.state_dict().items():
                assert torch.equal(p, snap[k]), f"restore_state mismatch before {mode}"

            cfg = build_mode_config(mode, smoke_args)
            cfg.dream_max_new_tokens = 4

            def _save_cb(pts, sevs, m=mode):
                results_out["trajectories"][m] = {"points": pts, "sleep_events": sevs}
                with open(ckpt_json, "w") as f:
                    json.dump(results_out, f, indent=2)

            traj = run_mode_trajectory(
                model,
                tok,
                cfg,
                stream=stream,
                known_items=known_items,
                mmlu_items=mmlu_items,
                init_bg_e2=init_bg_e2,
                wt_bg_ids=wt_bg_ids,
                wt_val_ids=wt_val_ids,
                base_lp_cache=base_lp_cache,
                kl_anchors=kl_anchors,
                base_known_f1=base_known,
                sleep_every=4,
                seed=42,
                eval_bsz=4,
                on_checkpoint=_save_cb,
            )

            # Verify zero leftover adapters, zero NaNs, exact checkpoint & sleep counts
            for layer in model.model.layers:
                assert isinstance(layer.mlp.down_proj, nn.Linear), f"Leftover wrapper in {mode}"
                assert isinstance(layer.mlp.gate_proj, nn.Linear), f"Leftover wrapper in {mode}"
                assert isinstance(layer.mlp.up_proj, nn.Linear), f"Leftover wrapper in {mode}"
            for name, p in model.state_dict().items():
                assert torch.isfinite(p.float()).all(), f"Non-finite parameter {name} after {mode}"

            assert [pt["n_seen"] for pt in traj["points"]] == [4, 8, 12]
            for pt in traj["points"]:
                assert math.isfinite(pt["new_f1"]) and math.isfinite(pt["wt_ppl"]) and math.isfinite(pt["wt_kl"])
                assert pt["wt_kl"] >= 0.0
            assert set(traj["points"][-1]["cycle_f1s"].keys()) == {"cycle1_f1", "cycle2_f1", "cycle3_f1"}

            if mode.startswith("v1_"):
                assert len(traj["sleep_events"]) == 0
            elif mode == "v2_sleep_recal":
                assert len(traj["sleep_events"]) == 2
                assert all(ev["freed_low_delta_cols"] >= 0 for ev in traj["sleep_events"])
                assert all(pt["max_cycle_hits"] == 1 for pt in traj["points"])
            elif mode == "v2_sleep_svd_kl":
                assert len(traj["sleep_events"]) == 2
                assert all(ev["n_dreams"] > 0 and ev["n_opt_steps"] > 0 for ev in traj["sleep_events"])
                assert all(0.0 < ev["mean_svd_energy_retained"] <= 1.0001 for ev in traj["sleep_events"])
                assert all(math.isfinite(ev["dream_loss_last"]) and math.isfinite(ev["kl_anchor_last"]) for ev in traj["sleep_events"])

        with open(ckpt_json) as f:
            reloaded = json.load(f)
        assert set(reloaded["trajectories"].keys()) == set(all_modes)

    elapsed = time.time() - t0
    print(
        f"\n[PASS] wonm_sleep_v2.py --cpu-smoke verified all 4 modes "
        f"({', '.join(all_modes)}) across 3 cycles (t=4,8,12) in {elapsed:.2f}s "
        f"with zero NaNs, zero wrapper leaks, and clean JSON checkpointing!"
    )
    return 0


# ---------------------------------------------------------------------------
# Main CLI Entry Point
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="WONM v2 Sleep-Consolidated Continual Learning Benchmark")
    ap.add_argument("--cpu-smoke", action="store_true", help="Run fast CPU smoke test covering all 4 modes")
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--workdir", default=".")
    ap.add_argument("--n-total", type=int, default=1500, help="Total sequential unknown TriviaQA facts")
    ap.add_argument("--sleep-every", type=int, default=500, help="Wake cycle length W before sleep consolidation")
    ap.add_argument("--top-k", type=int, default=256, help="Slots claimed per fact")
    ap.add_argument(
        "--methods",
        default="v1_hard_c1,v1_soft_rollover,v2_sleep_recal,v2_sleep_svd_kl",
        help="Comma-separated list of modes to run",
    )
    ap.add_argument("--sleep-rank", type=int, default=32, help="Low-rank SVD/adapter rank for v2_sleep_svd_kl")
    ap.add_argument("--sleep-epochs", type=int, default=2, help="Dream distillation epochs per sleep cycle")
    ap.add_argument("--sleep-bsz", type=int, default=8, help="Dream mini-batch size for v2_sleep_svd_kl")
    ap.add_argument("--sleep-lr", type=float, default=1e-4, help="AdamW LR for neocortical sleep adapter")
    ap.add_argument("--lambda-kl", type=float, default=0.5, help="Top-K WikiText KL anchor weight during sleep")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="", help="Optional explicit JSON output path")
    args = ap.parse_args()

    if args.cpu_smoke:
        return run_cpu_smoke()

    from transformers import AutoTokenizer

    tag = args.model.replace("/", "_").lower()
    res_dir = os.path.join(args.workdir, "results")
    os.makedirs(res_dir, exist_ok=True)
    split_path = os.path.join(res_dir, f"tqa{args.n_total}_sleep_{tag}.json")
    bg_path = os.path.join(res_dir, f"bg_sleep_{tag}.pt")
    out_path = args.out if args.out else os.path.join(res_dir, f"wonm_sleep_v2_{tag}_n{args.n_total}.json")

    print(f"Loading {args.model} for WONM v2 Sleep benchmark (N={args.n_total}, W={args.sleep_every})...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = load_causal_lm(args.model, dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    wt_bg_ids = load_wt_chunks(tok, split="train[:4000]", n_chunks=64, seqlen=128)
    wt_val_ids = load_wt_chunks(tok, split="validation", n_chunks=32, seqlen=128)
    if os.path.exists(bg_path):
        init_bg_e2 = torch.load(bg_path, map_location="cpu", weights_only=True)["bg_e2"]
    else:
        init_bg_e2 = measure_bg_energy(model, wt_bg_ids, bsz=2)
        torch.save({"bg_e2": init_bg_e2}, bg_path)

    tqa = prepare_tqa_split(model, tok, split_path, n_unknown=args.n_total, n_known=150)
    stream = list(tqa["unknown"][: args.n_total])
    random.Random(args.seed).shuffle(stream)
    known_items = list(tqa["known"][:150])
    mmlu_items = load_stratified_mmlu(per_subject=5)  # 285 stratified items

    base_lp_cache = cache_base_wt_logprobs(model, wt_val_ids, kl_chunks=12, bsz=2)
    kl_anchors = cache_topk_anchor_logprobs(model, wt_bg_ids[:16], top_k_vocab=64)
    snap = snapshot_state(model)

    base_known = eval_qa_list(model, tok, known_items, q_key="q", bsz=24)["f1"]
    base_mmlu = eval_mmlu(model, tok, mmlu_items, bsz=8)
    base_ppl, base_kl = eval_wt_ppl_and_kl(model, wt_val_ids, base_lp_cache, bsz=2)
    print(
        f"[BASE] Known-150={base_known}% | MMLU-285={base_mmlu}% | PPL={base_ppl} | KL={base_kl}\n",
        flush=True,
    )

    out: dict[str, Any] = {
        "model": args.model,
        "version": "wonm_sleep_v2",
        "n_total": args.n_total,
        "sleep_every": args.sleep_every,
        "top_k": args.top_k,
        "seed": args.seed,
        "n_known": len(known_items),
        "n_mmlu": len(mmlu_items),
        "base": {"known_f1": base_known, "mmlu_acc": base_mmlu, "wt_ppl": base_ppl, "wt_kl": base_kl},
        "trajectories": {},
    }

    modes = [m.strip() for m in args.methods.split(",") if m.strip()]
    for mode in modes:
        restore_state(model, snap)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        cfg = build_mode_config(mode, args)

        def _persist(pts, sevs, m=mode, c=cfg):
            out["trajectories"][m] = {"mode": m, "config": c.__dict__, "points": pts, "sleep_events": sevs}
            with open(out_path, "w") as f:
                json.dump(out, f, indent=2)

        traj = run_mode_trajectory(
            model,
            tok,
            cfg,
            stream=stream,
            known_items=known_items,
            mmlu_items=mmlu_items,
            init_bg_e2=init_bg_e2,
            wt_bg_ids=wt_bg_ids,
            wt_val_ids=wt_val_ids,
            base_lp_cache=base_lp_cache,
            kl_anchors=kl_anchors,
            base_known_f1=base_known,
            sleep_every=args.sleep_every,
            seed=args.seed,
            eval_bsz=24,
            on_checkpoint=_persist,
        )
        out["trajectories"][mode] = traj
        with open(out_path, "w") as f:
            json.dump(out, f, indent=2)

    print(f"\n=== WONM v2 SLEEP BENCHMARK COMPLETE -> {out_path} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
