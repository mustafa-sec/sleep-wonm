#!/usr/bin/env python3
"""
WONM v2 Breakthrough B: True Prompt-Free Zero-Buffer Sleep via Dual-Token Wake
Capture & Contrastive Wake-Delta Guided Dreaming (`zerobuf_sleep_wonm.py`)
==============================================================================

Achieves LITERAL 0-BYTE replay buffer offline Sleep consolidation (ZERO stored
user prompts, ZERO stored labels, ZERO stored past activations!) on a single
model copy in VRAM (<= 10.5 GB peak on 12 GB RTX 3060):

  1. Dual-Token Wake Capture (Zero Extra Forward/Backward Passes):
     During Wake `learn_example`, computes a single-pass dual objective:
         loss = loss_answer + alpha_q * loss_question
     where `loss_question` is cross-entropy strictly on the user question span
     `[q_start : q_end]` (excluding the fixed chat system prefix & assistant
     header) and `loss_answer` is cross-entropy on `[ans_start : end]`.
     In all zero-buffer modes, `_cycle_prompts` and `_past_prompts` are NEVER
     populated (`stored_prompt_bytes == 0` enforced programmatically!).

  2. Contrastive Wake-Delta Decoding:
     At each Sleep boundary, NativeColumnToggle switches the touched columns
     of the native projection between cycle-start and post-Wake values.
     Both copies retain the native dtype and use the same projection kernel.
     Starting strictly from the bare chat user-turn prefix (zero user tokens!),
     runs batched KV-cached Contrastive Wake-Delta Decoding (`bsz=16`):
         z_dream = z_wake + gamma * (z_wake - z_base)
     with standard Contrastive Plausibility Mask (`z_wake >= max(z_wake) - tau_plaus`,
     `tau_plaus = log(10)` masking implausible low-prob tokens to `-inf` before
     delta amplification), `T = 0.9`, `top_p = 0.92`, stopping at EOS / chat
     turn-end / `\\n`, and deduplicating normalized dreamed questions.

  3. Unsupervised Wake-Surprise Answer Recall & Filtering (Zero Ground-Truth Labels):
     For each unique dreamed question `q_hat`, runs greedy answer generation on
     `W_wake` (`toggle.enabled = True`) to produce `a_hat`, computes exact
     unsupervised Wake-vs-Base Answer Surprise:
         S_i = mean_logp_wake(a_hat | q_hat) - mean_logp_base(a_hat | q_hat)
     keeps confident wake-elevated dreams (`S_i >= min_surprise` and
     `mean_logp_wake >= min_wake_logp`), and consolidates into `(W_gate, W_up,
     W_down)` with exact `Delta_W_wake` SVD initialization + WikiText top-K KL
     anchor (`lambda_kl = 5.0`), merges in-place, recalibrates `bg_e2`, and
     wipes 100% of Wake slots (`usage_count = 0`).

  4. Head-to-Head 5 Arms (Default: N=600, W=200, 3 Wake/Sleep cycles):
     - `v1_hard_c1`                       (No-sleep write-once baseline, 0 B buffer)
     - `sleep_naive_free`                 (Zero-buffer prompt-free control, gamma=0.0, 0 B)
     - `sleep_zerobuf_contrastive`        (Breakthrough B: alpha_q=0.25, gamma=1.2, 0 B)
     - `sleep_ortho_zerobuf_contrastive`  (Unified Crown Jewel: Ortho Null-Space P_perp + 0 B Contrastive Dreaming)
     - `sleep_prompted_upper`             (Prompt-buffered `v2_sleep_svd_kl` upper bound)

Fast CPU verification (all 5 arms + ortho null-space + atomic rollback + toggle parity + 0-byte audit):
  python3 zerobuf_sleep_wonm.py --self-test

Full RTX 3060 / GPU run:
  python3 zerobuf_sleep_wonm.py --model Qwen/Qwen3-4B --workdir . --n-total 600 --sleep-every 200 --gamma 1.2 --alpha-q 0.25 --lambda-kl 5.0
"""
from __future__ import annotations

import argparse
from copy import copy
from collections import Counter
import gc
import json
import math
import os
import random
import re
import sys
import tempfile
import time
import types
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Reuse proven helpers from sibling wonm_sleep_v2.py (strictly inside wonm-v2/)
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from wonm_sleep_v2 import (  # noqa: E402
    SleepWONMConfig,
    SleepWONMController,
    _LowRankLinearAdapter,
    encode_qa_pair,
    eval_qa_list,
    eval_sleep_checkpoint,
    eval_wt_ppl_and_kl,
    get_down_proj,
    get_mlp_projections,
    load_causal_lm,
    load_stratified_mmlu,
    load_wt_chunks,
    make_qa_prompt,
    measure_bg_energy,
    prepare_tqa_split,
    restore_state,
    snapshot_down_weights_cpu,
    snapshot_state,
)
from ortho_sleep_wonm import (  # noqa: E402
    LayerNullSpaceBasis,
    _OrthoLowRankLinearAdapter,
    _collect_mlp_activation_svds,
    _resolve_basis_dtype,
    build_disjoint_chat_bg_prompts,
    build_dual_domain_background_bases,
)


# ---------------------------------------------------------------------------
# Exact Tokenizer-Safe Chat Span Introspection (Zero Hardcoded Templates)
# ---------------------------------------------------------------------------
def inspect_qa_template_spans(tok) -> dict[str, Any]:
    """
    Determines exact token indices for `make_qa_prompt(tok, q)` on ANY tokenizer:
      - `prefix_ids`: exact token IDs before user question (bare chat user-turn prefix)
      - `prefix_len`: `len(prefix_ids)` (`q_start`)
      - `suffix_len`: exact token count after user question before assistant answer
      - `turn_end_token_id`: immediate token ID following user question (e.g. `<|im_end|>`)
    """
    a_ids = list(tok(make_qa_prompt(tok, "ALPHA_SPAN_PROBE_111"), add_special_tokens=False).input_ids)
    b_ids = list(tok(make_qa_prompt(tok, "BETA_SPAN_PROBE_222"), add_special_tokens=False).input_ids)

    p_len = 0
    while p_len < len(a_ids) and p_len < len(b_ids) and a_ids[p_len] == b_ids[p_len]:
        p_len += 1

    s_len = 0
    while (
        s_len < len(a_ids) - p_len
        and s_len < len(b_ids) - p_len
        and a_ids[len(a_ids) - 1 - s_len] == b_ids[len(b_ids) - 1 - s_len]
    ):
        s_len += 1

    turn_end_id = int(a_ids[len(a_ids) - s_len]) if s_len > 0 else -1
    return {
        "prefix_ids": a_ids[:p_len],
        "prefix_len": p_len,
        "suffix_len": s_len,
        "turn_end_token_id": turn_end_id,
    }


def encode_qa_pair_dual(
    tok,
    q: str,
    a: str,
    span_info: dict[str, Any],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int, int]:
    """
    Encodes `(q, a)` with strictly disjoint answer & question label tensors:
      - `ans_labels`: supervised ONLY on `[ans_start : end]`
      - `q_labels`:   supervised ONLY on `[q_start : q_end]` (excluding system prefix & assistant header!)
    Returns `(input_ids, ans_labels, q_labels, q_start, q_end, ans_start)`.
    """
    p_txt = make_qa_prompt(tok, q)
    full_txt = p_txt + a.strip() + (tok.eos_token or "")
    p_ids = tok(p_txt, add_special_tokens=False).input_ids
    f_ids = tok(full_txt, add_special_tokens=False).input_ids

    inp = torch.tensor([f_ids], dtype=torch.long, device=device)
    ans_start = min(len(p_ids), max(0, len(f_ids) - 1))
    q_start = min(int(span_info["prefix_len"]), ans_start)
    q_end = max(q_start, min(ans_start, len(p_ids) - int(span_info["suffix_len"])))

    ans_labels = torch.full_like(inp, -100)
    ans_labels[:, ans_start:] = inp[:, ans_start:]

    q_labels = torch.full_like(inp, -100)
    if q_end > q_start:
        # Causal shift predicts target index t >= 1 from position t - 1
        eff_qs = max(1, q_start)
        if q_end > eff_qs:
            q_labels[:, eff_qs:q_end] = inp[:, eff_qs:q_end]

    return inp, ans_labels, q_labels, q_start, q_end, ans_start


# ---------------------------------------------------------------------------
# Zero-Extra-VRAM Sparse Wake-Delta Toggle (`SparseDeltaToggle`)
# ---------------------------------------------------------------------------
class NativeColumnToggle:
    """Switch the native projection between two exact weight-dtype column snapshots."""
    def __init__(self, modules, columns):
        self.modules = modules
        self.columns = columns
        self._enabled = False

    @property
    def nbytes(self):
        return sum(t.numel() * t.element_size() for row in self.columns.values() for t in row)

    @property
    def enabled(self):
        return self._enabled

    @enabled.setter
    @torch.no_grad()
    def enabled(self, value):
        if value != self._enabled:
            for li, (indices, base, wake) in self.columns.items():
                self.modules[li].weight.index_copy_(1, indices, wake if value else base)
            self._enabled = value

    def remove(self):
        self.enabled = False


class SparseDeltaToggle:
    """
    Lightweight per-layer `down_proj` forward hook enabling ONE single model copy
    in VRAM to toggle instantaneously between:
      - `enabled = False`: exact cycle-start base model `W_cycle_start`
      - `enabled = True`:  exact woken model `W_cycle_start + Delta_W_wake`
    storing ONLY the sparse touched columns (`F.linear(x[..., touched], delta_cols)`).
    """

    def __init__(
        self,
        down_mods: list[nn.Linear],
        sparse_deltas: dict[int, tuple[torch.Tensor, torch.Tensor]],
    ):
        self.down_mods = down_mods
        # sparse_deltas[li] = (touched_cols_dev [k_l], delta_cols_dev [d_model, k_l])
        self.sparse_deltas = sparse_deltas
        self.enabled: bool = False
        self._handles: list[Any] = []

    @property
    def nbytes(self) -> int:
        total = 0
        for cols_t, dw in self.sparse_deltas.values():
            total += cols_t.numel() * cols_t.element_size() + dw.numel() * dw.element_size()
        return total

    def install(self) -> None:
        if self._handles:
            return
        for li, (cols_t, delta_cols) in self.sparse_deltas.items():
            mod = self.down_mods[li]

            def mk_hook(cols: torch.Tensor, dw: torch.Tensor):
                def fn(_m, inp, out):
                    if not self.enabled:
                        return out
                    x_sel = inp[0][..., cols]
                    if dw.dtype == torch.float32:
                        contrib = F.linear(x_sel.float(), dw).to(out.dtype)
                    else:
                        contrib = F.linear(x_sel.to(dw.dtype), dw).to(out.dtype)
                    return out + contrib
                return fn

            self._handles.append(mod.register_forward_hook(mk_hook(cols_t, delta_cols)))

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self.enabled = False


# ---------------------------------------------------------------------------
# Contrastive Wake-Delta Decoding (Plausibility Mask + Nucleus + KV Cache)
# ---------------------------------------------------------------------------
from baselines_cl_head2head import cache_eval_reference as cache_base_wt_logprobs
from rem_sleep_2hop import (atomic_json_dump, cache_topk_anchor_logprobs, check_answer_prefix,
                           coarsened_log_probs, decode_answer_tokens, generation_stop_ids, has_thinking_tag, preserve_sleep_execution_state,
                           publication_guard, threshold_output)


def contrastive_wake_delta_logits(
    logits_wake: torch.Tensor,
    logits_base: torch.Tensor,
    gamma: float = 1.2,
    tau_plaus: float = math.log(10.0),
) -> torch.Tensor:
    """
    Exact Plausibility-Masked Contrastive Wake-Delta Decoding:
      z_dream = z_wake + gamma * (z_wake - z_base)
    where `z_wake, z_base` are normalized log-probabilities, and any token with
      z_wake < max(z_wake) - tau_plaus
    is masked to `-inf` BEFORE applying the delta boost so gibberish / impossible
    tokens are never amplified. When `gamma == 0.0`, reduces to naive `z_wake`.
    """
    if not (math.isfinite(gamma) and gamma >= 0 and math.isfinite(tau_plaus) and tau_plaus >= 0):
        raise ValueError("gamma and tau_plaus must be finite and nonnegative")
    if logits_wake.shape != logits_base.shape:
        raise ValueError("Wake and base logits must have the same shape")
    valid = torch.isfinite(logits_wake).all(-1, keepdim=True) & torch.isfinite(logits_base).all(-1, keepdim=True)
    z_wake = F.log_softmax(logits_wake.float(), dim=-1)
    z_dream = z_wake
    if gamma:
        z_base = F.log_softmax(logits_base.float(), dim=-1)
        z_dream = z_wake + gamma * (z_wake - z_base)
        plaus = z_wake >= z_wake.max(dim=-1, keepdim=True).values - tau_plaus
        z_dream = z_dream.masked_fill(~plaus, -torch.inf)
    valid &= ~(z_dream.isnan() | z_dream.isposinf()).any(-1, keepdim=True)
    return z_dream.masked_fill(~valid, -torch.inf)


def sample_top_p(logits: torch.Tensor, temperature: float, top_p: float, uniforms: torch.Tensor) -> torch.Tensor:
    """Return -1 for invalid rows and sample valid rows using independent supplied uniforms."""
    if not (math.isfinite(temperature) and temperature >= 0 and math.isfinite(top_p) and 0 < top_p <= 1):
        raise ValueError("temperature must be finite and nonnegative and top_p must lie in (0, 1]")
    valid = torch.isfinite(logits).any(-1, keepdim=True) & ~(logits.isnan() | logits.isposinf()).any(-1, keepdim=True)
    if temperature == 0:
        return logits.argmax(-1, keepdim=True).masked_fill(~valid, -1)
    # Center before scaling to avoid positive overflow for low temperatures.
    safe = torch.where(valid, logits, 0.0)
    scaled = (safe - safe.max(-1, keepdim=True).values) / max(temperature, torch.finfo(safe.dtype).tiny)
    sorted_logits, sorted_idx = scaled.sort(descending=True, stable=True)
    probabilities = sorted_logits.softmax(-1)
    cumulative = probabilities.cumsum(-1)
    keep = (cumulative - probabilities < top_p) & probabilities.gt(0)
    kept = probabilities.masked_fill(~keep, 0.0)
    cdf = kept.cumsum(-1)
    cutoff = uniforms.to(cdf.dtype) * cdf[:, -1:]
    index = (cdf <= cutoff).sum(-1, keepdim=True)
    index = torch.minimum(index, keep.sum(-1, keepdim=True) - 1)
    return sorted_idx.gather(-1, index).masked_fill(~valid, -1)


def _collect_question_stop_ids(tok, span_info: dict[str, Any]) -> set[int]:
    stop_ids: set[int] = set()
    if getattr(tok, "eos_token_id", None) is not None:
        eos_v = tok.eos_token_id
        if isinstance(eos_v, (list, tuple)):
            stop_ids.update(int(x) for x in eos_v if x is not None and int(x) >= 0)
        elif int(eos_v) >= 0:
            stop_ids.add(int(eos_v))
    if span_info.get("turn_end_token_id", -1) >= 0:
        stop_ids.add(int(span_info["turn_end_token_id"]))
    if hasattr(tok, "convert_tokens_to_ids"):
        for special in ("<|im_end|>", "<|eot_id|>", "<|end_of_text|>", "<end_of_turn>"):
            try:
                tid = tok.convert_tokens_to_ids(special)
                if isinstance(tid, int) and tid >= 0 and tid != getattr(tok, "unk_token_id", -999):
                    stop_ids.add(int(tid))
            except Exception:
                pass
    return stop_ids


def _normalize_question_key(q: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", q.lower()))


GENERIC_QUESTION_STARTERS: tuple[str, ...] = ("Question:", "What", "Who", "Which", "Where", "In")

_ASCII_PUNCT_MAP = str.maketrans({
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": "-",
    "\u00a0": " ",
})

_ADJ_REPEAT_SHORT_WORDS = frozenset({"who", "why", "how", "the", "was", "are", "for", "and"})


def truncate_at_first_qmark(text: str) -> tuple[str, bool]:
    """Trim generated text at the first newline and cleanly at the first '?' character (inclusive)."""
    first_line = re.split(r"[\r\n]", text, maxsplit=1)[0]
    q_pos = first_line.find("?")
    truncated = False
    if q_pos != -1:
        after = first_line[q_pos + 1 :]
        if after.strip():
            truncated = True
        first_line = first_line[: q_pos + 1]
    return first_line.strip(), truncated


def is_clean_english_question(q: str) -> tuple[bool, str]:
    """
    Zero-label dream hygiene filter rejecting non-ASCII script drift (e.g., CJK/Cyrillic)
    and degenerate character/punctuation/n-gram repetition loops during prompt-free dreaming.
    Normalizes common English typographic quotes/dashes to ASCII before checking.
    """
    q_norm = q.translate(_ASCII_PUNCT_MAP).strip()
    if not q_norm:
        return False, "empty"
    if any(ord(ch) < 32 or ord(ch) > 126 for ch in q_norm):
        return False, "non_ascii"
    # Degenerate single-character runs (e.g. "200000000000000000" or "------")
    if re.search(r"(.)\1{5,}", q_norm):
        return False, "rep_loop"
    # Degenerate repeated symbol/punctuation spam (e.g. "- - - - -")
    if re.search(r"([\-_,./\\|*#=~?!:;])\s*(?:\1\s*){3,}", q_norm):
        return False, "rep_loop"
    words = re.findall(r"[a-z0-9]+", q_norm.lower())
    if not words:
        return False, "empty"
    # Adjacent identical word repeats (e.g. "city city", "which which")
    for i in range(len(words) - 1):
        w = words[i]
        if w == words[i + 1] and (len(w) >= 4 or w in _ADJ_REPEAT_SHORT_WORDS):
            return False, "rep_loop"
    # Repeated 3-grams (catches "Which city? Which country? Which city?" and clause loops)
    if len(words) >= 6:
        tri_counts = Counter(zip(words, words[1:], words[2:]))
        if max(tri_counts.values()) >= 2:
            return False, "rep_loop"
    # Repeated 2-grams occurring >= 3 times
    if len(words) >= 6:
        bi_counts = Counter(zip(words, words[1:]))
        if max(bi_counts.values()) >= 3:
            return False, "rep_loop"
    # Single content-word spam (len >= 4 repeated >= 4 times)
    word_counts = Counter(w for w in words if len(w) >= 4)
    if word_counts and max(word_counts.values()) >= 4:
        return False, "rep_loop"
    return True, "ok"


def apply_repetition_penalty(
    logits: torch.Tensor,
    generated_tokens: list[list[int]],
    rep_penalty: float = 1.15,
) -> torch.Tensor:
    """
    Per-row repetition penalty (Keskar et al., 2019) over finite logit entries only.
    When `rep_penalty == 1.0`, returns `logits` unchanged (exact legacy behavior).
    NEVER unmasks `-inf` plausibility-masked tokens or alters nonfinite rows.
    """
    if not (math.isfinite(rep_penalty) and rep_penalty >= 1.0):
        raise ValueError("rep_penalty must be finite and >= 1.0")
    if rep_penalty == 1.0:
        return logits
    out = logits.clone()
    vocab_size = out.shape[-1]
    for bi, toks in enumerate(generated_tokens):
        if not toks:
            continue
        uniq = [tid for tid in set(toks) if 0 <= tid < vocab_size]
        if not uniq:
            continue
        idx = torch.tensor(uniq, dtype=torch.long, device=out.device)
        vals = out[bi, idx]
        finite_mask = torch.isfinite(vals)
        if not bool(finite_mask.any().item()):
            continue
        penalized = torch.where(vals > 0, vals / rep_penalty, vals * rep_penalty)
        out[bi, idx] = torch.where(finite_mask, penalized, vals)
    return out


def _kv_step(
    model: nn.Module,
    input_ids: torch.Tensor,
    past_key_values: Any = None,
) -> tuple[torch.Tensor, Any]:
    """Single forward step with KV cache (auto-compatible with transformers 4.x/5.x & CPU stubs)."""
    kwargs: dict[str, Any] = {"input_ids": input_ids, "use_cache": True}
    if past_key_values is not None:
        kwargs["past_key_values"] = past_key_values
    try:
        out = model(**kwargs)
    except TypeError:
        out = model(input_ids=input_ids, use_cache=False)
    logits_last = out.logits[:, -1, :].float()
    new_past = getattr(out, "past_key_values", None)
    del out
    return logits_last, new_past


@torch.no_grad()
def dream_questions_contrastive(
    model: nn.Module,
    tok,
    toggle: NativeColumnToggle | SparseDeltaToggle,
    span_info: dict[str, Any],
    n_dreams: int = 320,
    bsz: int = 16,
    max_q_tokens: int = 36,
    gamma: float = 1.2,
    tau_plaus: float = math.log(10.0),
    temperature: float = 0.9,
    top_p: float = 0.92,
    min_q_chars: int = 6,
    seed: int = 42,
    rep_penalty: float = 1.15,
    ascii_question_filter: bool = True,
    multi_starter: bool = True,
    truncate_at_qmark: bool = True,
) -> tuple[list[str], dict[str, Any]]:
    """
    Prompt-free Contrastive Wake-Delta Question Dreaming starting STRICTLY from
    the bare chat user-turn prefix (optionally cycling across 6 fixed generic
    English question starters with literal `stored_prompt_bytes == 0`, ZERO user
    tokens, ZERO stored prompts!).
    Maintains separate KV caches for `wake` and `base` on a single model copy,
    cleanly stops & truncates at the first '?' token/character, applies optional
    finite-safe repetition penalty, and filters non-ASCII / repetitive n-gram loops.
    """
    if not (math.isfinite(gamma) and gamma >= 0 and math.isfinite(tau_plaus) and tau_plaus >= 0):
        raise ValueError("gamma and tau_plaus must be finite and nonnegative")
    if not (math.isfinite(temperature) and temperature >= 0 and math.isfinite(top_p) and 0 < top_p <= 1):
        raise ValueError("temperature must be finite and nonnegative and top_p must lie in (0, 1]")
    if not (math.isfinite(rep_penalty) and rep_penalty >= 1.0):
        raise ValueError("rep_penalty must be finite and >= 1.0")
    model.eval()
    device = next(model.parameters()).device
    pfx_list = list(span_info["prefix_ids"])
    if not pfx_list:
        pfx_list = [tok.bos_token_id if getattr(tok, "bos_token_id", None) is not None else 0]
    try:
        pfx_text = tok.decode(pfx_list, skip_special_tokens=True)
    except Exception:
        pfx_text = ""

    stop_ids = generation_stop_ids(model, tok) | _collect_question_stop_ids(tok, span_info)
    pad_id = tok.pad_token_id if getattr(tok, "pad_token_id", None) is not None else (
        tok.eos_token_id if getattr(tok, "eos_token_id", None) is not None else 0
    )
    if isinstance(pad_id, (list, tuple)):
        pad_id = int(pad_id[0])

    stop_ids.add(int(pad_id))

    # Build deterministic starter plan (unpadded KV-cache per starter -> exact bsz invariance!)
    # Each entry: (starter_label, starter_ids, prepend_starter_to_text, n_s)
    starter_plan: list[tuple[str, list[int], bool, int]] = []
    if multi_starter:
        n_starters = len(GENERIC_QUESTION_STARTERS)
        for s_idx, s_txt in enumerate(GENERIC_QUESTION_STARTERS):
            n_s = (n_dreams // n_starters) + (1 if s_idx < (n_dreams % n_starters) else 0)
            if n_s <= 0:
                continue
            if s_txt == "Question:":
                # Cue stem only (do not duplicate if non-chat template already ends with "Question:")
                s_ids = (
                    []
                    if pfx_text.rstrip().endswith("Question:")
                    else list(tok(s_txt, add_special_tokens=False).input_ids)
                )
                starter_plan.append((s_txt, s_ids, False, n_s))
            else:
                s_ids = list(tok(s_txt, add_special_tokens=False).input_ids)
                starter_plan.append((s_txt, s_ids, True, n_s))
    else:
        if n_dreams > 0:
            starter_plan.append(("", [], False, n_dreams))

    draws = torch.rand((n_dreams, max_q_tokens), generator=torch.Generator().manual_seed(seed)).to(device)
    n_invalid = 0
    n_truncated_qmark = 0
    n_filtered_non_ascii = 0
    n_filtered_rep_loop = 0
    starter_unique_counts: dict[str, int] = {}
    n_raw_nonempty = 0
    unique_questions: list[str] = []
    seen_norm: set[str] = set()
    stop_text_cache: dict[int, tuple[bool, bool]] = {}

    def _tok_stop_flags(tid: int) -> tuple[bool, bool]:
        """Returns `(is_newline_stop, is_qmark_stop)` for token ID `tid`."""
        if tid not in stop_text_cache:
            try:
                txt = tok.decode([tid], skip_special_tokens=False)
            except Exception:
                txt = ""
            first_line = re.split(r"[\r\n]", txt, maxsplit=1)[0]
            has_nl = first_line != txt
            has_qm = "?" in first_line
            stop_text_cache[tid] = (has_nl, has_qm)
        return stop_text_cache[tid]

    try:
        draw_offset = 0
        for s_label, s_ids, prepend_starter, n_s in starter_plan:
            full_pfx_list = pfx_list + s_ids
            pfx_row = torch.tensor([full_pfx_list], dtype=torch.long, device=device)
            penalty_seed = list(s_ids) if prepend_starter else []
            starter_unique_counts.setdefault(s_label or "<bare>", 0)

            for sub_start in range(0, n_s, bsz):
                b_cur = min(bsz, n_s - sub_start)
                d_start = draw_offset + sub_start
                batch_pfx = pfx_row.expand(b_cur, -1).contiguous()
                finished = torch.zeros(b_cur, dtype=torch.bool, device=device)
                invalid = [False] * b_cur
                hit_qmark = [False] * b_cur
                gen_tokens: list[list[int]] = [[] for _ in range(b_cur)]
                cur_full_ids = batch_pfx  # Fallback if model has no KV cache

                # Step 0: Prefill bare chat user-turn prefix (+ fixed generic starter if enabled)
                toggle.enabled = True
                logits_w, past_w = _kv_step(model, batch_pfx, None)
                if float(gamma) != 0.0:
                    toggle.enabled = False
                    logits_b, past_b = _kv_step(model, batch_pfx, None)
                else:
                    logits_b, past_b = logits_w, None
                use_kv = (past_w is not None) and (float(gamma) == 0.0 or past_b is not None)

                for step_t in range(max_q_tokens):
                    if step_t > 0:
                        if use_kv:
                            toggle.enabled = True
                            logits_w, past_w = _kv_step(model, prev_nxt, past_w)
                            if float(gamma) != 0.0:
                                toggle.enabled = False
                                logits_b, past_b = _kv_step(model, prev_nxt, past_b)
                            else:
                                logits_b = logits_w
                        else:
                            toggle.enabled = True
                            logits_w, _ = _kv_step(model, cur_full_ids, None)
                            if float(gamma) != 0.0:
                                toggle.enabled = False
                                logits_b, _ = _kv_step(model, cur_full_ids, None)
                            else:
                                logits_b = logits_w

                    z_dream = contrastive_wake_delta_logits(
                        logits_w, logits_b, gamma=gamma, tau_plaus=tau_plaus
                    )
                    if rep_penalty != 1.0:
                        hist = [penalty_seed + g for g in gen_tokens]
                        z_dream = apply_repetition_penalty(z_dream, hist, rep_penalty=rep_penalty)
                    nxt = sample_top_p(
                        z_dream, temperature, top_p, draws[d_start : d_start + b_cur, step_t : step_t + 1]
                    )

                    nxt_list = nxt.squeeze(1).cpu().tolist()
                    fin_list = finished.cpu().tolist()
                    for bi in range(b_cur):
                        if fin_list[bi]:
                            continue
                        tid = int(nxt_list[bi])
                        if tid < 0:
                            invalid[bi] = True
                            n_invalid += 1
                            finished[bi] = True
                        elif tid in stop_ids:
                            finished[bi] = True
                        else:
                            has_nl, has_qm = _tok_stop_flags(tid)
                            if has_nl or (truncate_at_qmark and has_qm):
                                # Keep the token so text before '\n' or the '?' itself is preserved
                                gen_tokens[bi].append(tid)
                                if truncate_at_qmark and has_qm:
                                    hit_qmark[bi] = True
                                finished[bi] = True
                            else:
                                gen_tokens[bi].append(tid)

                    prev_nxt = torch.where(finished.unsqueeze(1), torch.full_like(nxt, int(pad_id)), nxt)
                    if not use_kv:
                        cur_full_ids = torch.cat([cur_full_ids, prev_nxt], dim=1)
                    if bool(finished.all().item()):
                        break

                del past_w, past_b

                for bi in range(b_cur):
                    if invalid[bi] or not gen_tokens[bi]:
                        continue
                    decode_ids = (s_ids + gen_tokens[bi]) if prepend_starter else gen_tokens[bi]
                    q_raw = tok.decode(decode_ids, skip_special_tokens=True)
                    if has_thinking_tag(q_raw):
                        continue
                    if not prepend_starter:
                        q_raw = re.sub(r"^\s*question\s*:\s*", "", q_raw, flags=re.IGNORECASE)
                    if truncate_at_qmark:
                        q_clean, extra_trimmed = truncate_at_first_qmark(q_raw)
                        if hit_qmark[bi] or extra_trimmed:
                            n_truncated_qmark += 1
                    else:
                        q_clean = re.split(r"[\r\n]", q_raw, maxsplit=1)[0].strip()
                    if ascii_question_filter:
                        q_clean = q_clean.translate(_ASCII_PUNCT_MAP).strip()
                    n_raw_nonempty += bool(q_clean)
                    if len(q_clean) < min_q_chars:
                        continue
                    if ascii_question_filter:
                        ok_q, reason = is_clean_english_question(q_clean)
                        if not ok_q:
                            if reason == "non_ascii":
                                n_filtered_non_ascii += 1
                            elif reason == "rep_loop":
                                n_filtered_rep_loop += 1
                            continue
                    q_key = _normalize_question_key(q_clean)
                    if not q_key or q_key in seen_norm:
                        continue
                    seen_norm.add(q_key)
                    unique_questions.append(q_clean)
                    starter_unique_counts[s_label or "<bare>"] += 1

            draw_offset += n_s
    finally:
        toggle.enabled = False
        if device.type == "cuda":
            torch.cuda.empty_cache()

    diag = {
        "n_requested": n_dreams,
        "n_invalid_question_rows": n_invalid,
        "n_raw_nonempty": n_raw_nonempty,
        "n_unique_questions": len(unique_questions),
        "n_truncated_at_qmark": n_truncated_qmark,
        "n_filtered_non_ascii": n_filtered_non_ascii,
        "n_filtered_rep_loop": n_filtered_rep_loop,
        "rep_penalty": float(rep_penalty),
        "ascii_question_filter": bool(ascii_question_filter),
        "multi_starter": bool(multi_starter),
        "truncate_at_qmark": bool(truncate_at_qmark),
        "starter_unique_counts": starter_unique_counts,
    }
    return unique_questions, diag


# ---------------------------------------------------------------------------
# Unsupervised Wake-Surprise Answer Recall & Filtering (Zero Labels!)
# ---------------------------------------------------------------------------
def _forward_padded(model, ids, mask):
    return model(input_ids=ids, attention_mask=mask, use_cache=False).logits


@torch.no_grad()
def recall_and_score_wake_surprise(
    model: nn.Module,
    tok,
    toggle: NativeColumnToggle | SparseDeltaToggle,
    questions: list[str],
    max_a_tokens: int = 16,
    gen_bsz: int = 24,
    score_bsz: int = 8,
    diagnostics: Optional[dict[str, Any]] = None,
    formatted_prompts: bool = False,
) -> list[dict[str, Any]]:
    """
    For each unique self-dreamed question `q_hat`:
      1. Greedy-generates answer `a_hat` on `W_wake` (`toggle.enabled = True`).
      2. Scores exact unsupervised Wake-vs-Base Answer Surprise:
           S_i = mean_logp_wake(a_hat | q_hat) - mean_logp_base(a_hat | q_hat)
         strictly on the answer tokens (ZERO ground-truth labels!).
    """
    if diagnostics is not None:
        diagnostics.update(n_invalid_answer_rows=0, n_invalid_scoring_rows=0)
    if not questions:
        return []
    model.eval()
    device = next(model.parameters()).device
    pad_id = tok.pad_token_id if getattr(tok, "pad_token_id", None) is not None else (
        tok.eos_token_id if getattr(tok, "eos_token_id", None) is not None else 0
    )
    if isinstance(pad_id, (list, tuple)):
        pad_id = int(pad_id[0])

    prompts = [list(tok(q if formatted_prompts else make_qa_prompt(tok, q), add_special_tokens=False).input_ids) for q in questions]
    stop_ids = generation_stop_ids(model, tok) | _collect_question_stop_ids(tok, {}) | {int(pad_id)}
    entries = []
    invalid_generation = 0
    invalid_scoring = 0
    toggle.enabled = True
    try:
        for start in range(0, len(prompts), gen_bsz):
            batch = prompts[start : start + gen_bsz]
            lengths = torch.tensor([len(p) for p in batch], device=device)
            rows = torch.arange(len(batch), device=device)
            width = max(map(len, batch))
            ids = torch.full((len(batch), width + max_a_tokens), int(pad_id), dtype=torch.long, device=device)
            for row, prompt in zip(ids, batch):
                row[:len(prompt)] = torch.tensor(prompt, device=device)
            accepted: list[list[int]] = [[] for _ in batch]
            stopped = [False] * len(batch)
            invalid = [False] * len(batch)
            for step in range(max_a_tokens):
                pos = lengths + step - 1
                mask = torch.arange(width + step, device=device) <= pos[:, None]
                logits = _forward_padded(model, ids[:, :width + step], mask)
                next_logits = logits[rows, pos]
                finite = torch.isfinite(next_logits).all(-1)
                nxt = next_logits.argmax(-1)
                ids[rows, pos + 1] = nxt
                del logits, next_logits
                for i, (tid, valid) in enumerate(zip(nxt.tolist(), finite.tolist())):
                    if stopped[i]:
                        continue
                    if not valid:
                        invalid[i] = stopped[i] = True
                    elif tid in stop_ids:
                        stopped[i] = True
                    else:
                        prefix = tok.decode(accepted[i], skip_special_tokens=True)
                        trial = tok.decode(accepted[i] + [tid], skip_special_tokens=True)
                        lines = re.split(r"[\r\n]", trial, maxsplit=1)
                        first_line = lines[0]
                        stopped[i] = len(lines) > 1
                        if stopped[i] and first_line.rstrip() != prefix.rstrip() and lines[1].strip():
                            # The token spans both sides of the stop. No exact token-level target exists.
                            invalid[i] = True
                        elif not stopped[i] or first_line.rstrip() != prefix.rstrip():
                            accepted[i].append(tid)
                if all(stopped):
                    break
            invalid_generation += sum(invalid)
            for i, (prompt, answer) in enumerate(zip(batch, accepted)):
                if invalid[i] or not answer:
                    continue
                literal = decode_answer_tokens(tok, answer)
                if has_thinking_tag(literal):
                    invalid_generation += 1
                    continue
                text = re.split(r"[\r\n]", literal, maxsplit=1)[0].strip()
                if text:
                    entries.append({"q": questions[start + i], "a": text, "full_ids": prompt + answer,
                                    "p_len": len(prompt), "stop_idx": len(prompt) + len(answer)})
    finally:
        toggle.enabled = False

    # 2. Batched right-padded scoring under W_wake vs W_base
    def _batch_mean_logp(batch: list[dict[str, Any]], wake_on: bool) -> list[float]:
        max_len = max(len(x["full_ids"]) for x in batch)
        b_sz = len(batch)
        ids_t = torch.full((b_sz, max_len), int(pad_id), dtype=torch.long, device=device)
        mask_t = torch.zeros((b_sz, max_len), dtype=torch.long, device=device)
        tgt_t = torch.full((b_sz, max_len), -100, dtype=torch.long, device=device)
        for bi, x in enumerate(batch):
            L = x["stop_idx"]
            ids_t[bi, :L] = torch.tensor(x["full_ids"], dtype=torch.long, device=device)
            mask_t[bi, :L] = 1
            p_l = max(1, int(x["p_len"]))
            if L > p_l:
                tgt_t[bi, p_l:L] = ids_t[bi, p_l:L]

        toggle.enabled = wake_on
        try:
            logits = _forward_padded(model, ids_t, mask_t)
        finally:
            toggle.enabled = False

        out_lp: list[float] = []
        for bi in range(b_sz):
            m = tgt_t[bi, 1:] != -100
            answer_logits = logits[bi, :-1][m].float()
            if m.any() and torch.isfinite(answer_logits).all():
                out_lp.append(float(-F.cross_entropy(answer_logits, tgt_t[bi, 1:][m]).item()))
            else:
                out_lp.append(float("nan"))
        return out_lp

    scored: list[dict[str, Any]] = []
    for start in range(0, len(entries), score_bsz):
        batch = entries[start : start + score_bsz]
        lp_w = _batch_mean_logp(batch, wake_on=True)
        lp_b = lp_w if formatted_prompts else _batch_mean_logp(batch, wake_on=False)
        for x, lw, lb in zip(batch, lp_w, lp_b):
            if not (math.isfinite(lw) and math.isfinite(lb)):
                invalid_scoring += 1
                continue
            scored.append({**x, "mean_logp_wake": lw, "mean_logp_base": lb, "surprise": lw - lb})
    if diagnostics is not None:
        diagnostics.update(n_invalid_answer_rows=invalid_generation, n_invalid_scoring_rows=invalid_scoring)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return scored


# ---------------------------------------------------------------------------
# Read-Only Paper Diagnostic Telemetry (NEVER Called by Algorithm!)
# ---------------------------------------------------------------------------
def _token_jaccard(a: str, b: str) -> float:
    ta = set(re.findall(r"[a-z0-9]+", a.lower()))
    tb = set(re.findall(r"[a-z0-9]+", b.lower()))
    if not ta or not tb:
        return 0.0
    return float(len(ta & tb)) / float(len(ta | tb))


def compute_dream_recovery_diagnostics(
    scored_dreams: list[dict[str, Any]],
    true_cycle_questions: list[str],
    min_surprise: float,
    min_wake_logp: float,
) -> dict[str, Any]:
    """
    Strictly post-hoc read-only telemetry for paper analysis:
    NEVER passed to or used by the Sleep consolidation algorithm!
    """
    if not scored_dreams or not true_cycle_questions:
        return {
            "n_scored": len(scored_dreams),
            "n_kept": 0,
            "all_pct_jaccard_ge_040": 0.0,
            "all_pct_jaccard_ge_060": 0.0,
            "all_mean_best_jaccard": 0.0,
            "kept_pct_jaccard_ge_040": 0.0,
            "kept_pct_jaccard_ge_060": 0.0,
            "kept_mean_best_jaccard": 0.0,
            "true_coverage_ge_040": 0.0,
            "true_coverage_ge_060": 0.0,
            "top5_examples": [],
        }

    true_sets = [set(re.findall(r"[a-z0-9]+", q.lower())) for q in true_cycle_questions]
    best_per_true = [0.0] * len(true_cycle_questions)
    enriched: list[dict[str, Any]] = []

    for d in scored_dreams:
        dq_set = set(re.findall(r"[a-z0-9]+", d["q"].lower()))
        best_j = 0.0
        best_idx = 0
        if dq_set:
            for ti, ts in enumerate(true_sets):
                if not ts:
                    continue
                inter = len(dq_set & ts)
                if inter == 0:
                    continue
                j = float(inter) / float(len(dq_set | ts))
                if j > best_j:
                    best_j = j
                    best_idx = ti
                if j > best_per_true[ti]:
                    best_per_true[ti] = j
        is_kept = (d["surprise"] >= min_surprise) and (d["mean_logp_wake"] >= min_wake_logp)
        enriched.append(
            {
                "dreamed_q": d["q"],
                "dreamed_a": d["a"],
                "closest_true_q": true_cycle_questions[best_idx],
                "jaccard": round(best_j, 4),
                "surprise": d["surprise"],
                "mean_logp_wake": d["mean_logp_wake"],
                "kept": bool(is_kept),
            }
        )

    all_j = [e["jaccard"] for e in enriched]
    kept_e = [e for e in enriched if e["kept"]]
    kept_j = [e["jaccard"] for e in kept_e]

    top5 = sorted(enriched, key=lambda r: (r["jaccard"], r["surprise"]), reverse=True)[:5]
    n_true = max(1, len(true_cycle_questions))
    return {
        "n_scored": len(enriched),
        "n_kept": len(kept_e),
        "all_pct_jaccard_ge_040": round(100.0 * sum(1 for x in all_j if x >= 0.40) / len(all_j), 2),
        "all_pct_jaccard_ge_060": round(100.0 * sum(1 for x in all_j if x >= 0.60) / len(all_j), 2),
        "all_mean_best_jaccard": round(float(np.mean(all_j)), 4),
        "kept_pct_jaccard_ge_040": round(100.0 * sum(1 for x in kept_j if x >= 0.40) / len(kept_j), 2) if kept_j else 0.0,
        "kept_pct_jaccard_ge_060": round(100.0 * sum(1 for x in kept_j if x >= 0.60) / len(kept_j), 2) if kept_j else 0.0,
        "kept_mean_best_jaccard": round(float(np.mean(kept_j)), 4) if kept_j else 0.0,
        "true_coverage_ge_040": round(100.0 * sum(1 for x in best_per_true if x >= 0.40) / n_true, 2),
        "true_coverage_ge_060": round(100.0 * sum(1 for x in best_per_true if x >= 0.60) / n_true, 2),
        "top5_examples": top5,
    }


# ---------------------------------------------------------------------------
# Dual-Token Wake + Zero-Buffer Contrastive Sleep Controller
# ---------------------------------------------------------------------------
@dataclass
class ZeroBufSleepConfig(SleepWONMConfig):
    # mode: v1_hard_c1 | sleep_naive_free | sleep_zerobuf_contrastive | sleep_ortho_zerobuf_contrastive | sleep_prompted_upper
    mode: str = "sleep_zerobuf_contrastive"
    wake_prompt_loss_weight: float = 0.25  # alpha_q during Wake (zero extra forward/backward!)
    sleep_rank: int = 64
    sleep_epochs: int = 3
    sleep_bsz: int = 4
    sleep_lr: float = 1e-4
    lambda_kl: float = 5.0
    # Contrastive Wake-Delta Question Dreaming hyperparams
    n_dreams: int = 320
    dream_bsz: int = 16
    dream_max_q_tokens: int = 36
    dream_max_a_tokens: int = 16
    gamma: float = 1.2
    tau_plaus: float = math.log(10.0)
    dream_temp: float = 0.9
    dream_top_p: float = 0.92
    min_q_chars: int = 6
    rep_penalty: float = 1.15
    ascii_question_filter: bool = True
    multi_starter: bool = True
    q_wake_steps: int = 0
    # Unsupervised Wake-vs-Base Surprise filter
    min_surprise: float = 0.5
    min_wake_logp: float = -1.2
    # Unified Ortho-ZeroBuf-Sleep (immutable V_bg + progressive V_mem null-space projection P_perp)
    use_ortho_sleep: bool = False
    k_bg: int = 256
    k_mem_per_cycle: int = 32
    k_max: int = 512
    lambda_null: float = 0.01
    chat_bg_weight: float = 0.50
    mem_basis_weight: float = 1.0
    basis_dtype: str = "auto"
    grad_ckpt_sleep: bool = False
    auto_scale_sleep_lr: bool = True


def _pad_dream_id_batches(
    dream_pairs: list[tuple[torch.Tensor, torch.Tensor]],
    pad_id: int,
    bsz: int = 8,
) -> list[tuple[torch.Tensor, Optional[torch.Tensor]]]:
    """Pack kept self-dreamed `(inp, lbl)` pairs into right-padded `(ids, mask)` batches for SVD."""
    if not dream_pairs:
        return []
    batches: list[tuple[torch.Tensor, Optional[torch.Tensor]]] = []
    for start in range(0, len(dream_pairs), bsz):
        chunk = [inp.squeeze(0) for inp, _lbl in dream_pairs[start : start + bsz] if inp.numel() > 0]
        if not chunk:
            continue
        max_len = max(int(t.numel()) for t in chunk)
        ids = torch.full((len(chunk), max_len), int(pad_id), dtype=torch.long)
        mask = torch.zeros((len(chunk), max_len), dtype=torch.long)
        for bi, row in enumerate(chunk):
            L = int(row.numel())
            ids[bi, :L] = row.cpu()
            mask[bi, :L] = 1
        batches.append((ids, mask))
    return batches


class ZeroBufSleepWONMController(SleepWONMController):
    """
    Extends `SleepWONMController` with:
      1. Single-pass Dual-Token Wake Capture (`loss = loss_answer + alpha_q * loss_question`).
      2. Strict 0-byte replay buffer enforcement (`stored_prompt_bytes == 0`) in all non-upper arms.
      3. `sleep_zerobuf_contrastive`: `NativeColumnToggle` -> KV-cached Contrastive Wake-Delta
         question dreaming (`gamma=1.2` or `gamma=0.0` control) -> greedy Wake answer recall ->
         Wake-vs-Base Answer Surprise filter -> exact SVD + coarsened WikiText KL consolidation
         (with optional `use_ortho_sleep=True` immutable `V_bg` + progressive `V_mem` null-space
         right-projection `P_perp` for `sleep_ortho_zerobuf_contrastive`) -> atomic in-place merge,
         `bg_e2` recalibration, and 100% Wake-slot wipe.
    """

    def __init__(self, model: nn.Module, cfg: ZeroBufSleepConfig):
        super().__init__(model, cfg)
        self.zcfg = cfg
        self.bases_in: list[LayerNullSpaceBasis] = []
        self.bases_dn: list[LayerNullSpaceBasis] = []

    def set_null_bases(
        self,
        bases_in: list[LayerNullSpaceBasis],
        bases_dn: list[LayerNullSpaceBasis],
    ) -> None:
        """Install immutable t=0 dual-domain background null-space bases (cloning master FP32 copies)."""
        self.validate_null_bases(bases_in, bases_dn)
        self.bases_in = [b.clone() for b in bases_in]
        self.bases_dn = [b.clone() for b in bases_dn]

    def validate_null_bases(self, bases_in, bases_dn):
        for layer, b_in, b_dn in zip(self.layers, bases_in, bases_dn, strict=True):
            gate, up, down = get_mlp_projections(layer)
            for module, basis in ((gate, b_in), (up, b_in), (down, b_dn)):
                if module is None:
                    continue
                width = module.weight.shape[1]
                for vectors, spectrum in ((basis.V_bg, basis.S_bg), (basis.R_bg, basis.S_bg),
                                          (basis.V_mem, basis.S_mem), (basis.R_mem, basis.S_mem),
                                          (basis.V_prot, basis.S_prot), (basis.V_prot, basis.w_prot)):
                    if (vectors.ndim != 2 or vectors.shape != (spectrum.numel(), width)
                            or spectrum.ndim != 1 or basis.d != width
                            or not torch.isfinite(vectors).all() or not torch.isfinite(spectrum).all()
                            or (spectrum < 0).any()):
                        raise ValueError("Invalid protected basis width or spectrum")
                active = (basis.S_bg > 0) & (basis.V_bg.square().sum(1) > 0)
                n_bg = len(active)
                if (len(basis.V_prot) < n_bg or not active.any() or not (
                    active & (basis.S_prot[:n_bg] > 0) & (basis.w_prot[:n_bg] > 0)
                    & (basis.V_prot[:n_bg].square().sum(1) > 0)
                ).any()):
                    raise ValueError("Protected background has zero effective rank")

    @property
    def ortho_enabled(self) -> bool:
        return bool(self.zcfg.use_ortho_sleep or self.zcfg.mode == "sleep_ortho_zerobuf_contrastive")

    @property
    def eff_sleep_lr(self) -> float:
        lr = float(self.zcfg.sleep_lr)
        if self.ortho_enabled and self.zcfg.auto_scale_sleep_lr and self.zcfg.scale_by_weight_rms:
            return lr * math.sqrt(max(1e-8, float(self.w_scale)))
        return lr

    @property
    def stored_prompt_bytes(self) -> int:
        """Exact byte count of stored user prompt strings (STRICTLY 0 for all zero-buffer arms!)."""
        return sum(len(s.encode("utf-8")) for s in self._cycle_prompts) + sum(
            len(s.encode("utf-8")) for s in self._past_prompts
        )

    def basis_master_fp32_bytes(self) -> int:
        return sum(b.master_fp32_bytes() for b in self.bases_in) + sum(
            b.master_fp32_bytes() for b in self.bases_dn
        )

    def basis_runtime_bytes(self) -> int:
        b_dtype = _resolve_basis_dtype(self.zcfg.basis_dtype, self.device)
        return sum(b.runtime_bytes(b_dtype) for b in self.bases_in) + sum(
            b.runtime_bytes(b_dtype) for b in self.bases_dn
        )

    def aux_state_bytes(self) -> int:
        """Retained controller tensor/text payload (including master Ortho bases), excluding model & host overhead."""
        tensors = [x for x in vars(self).values() if isinstance(x, torch.Tensor)]
        tensors.extend(self._cycle_start_down_cpu)
        storages = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in tensors}
        touched_index_bytes = 8 * sum(map(len, self._cycle_touched_cols))
        return (
            sum(storages.values())
            + touched_index_bytes
            + self.basis_master_fp32_bytes()
            + self.stored_prompt_bytes
        )

    def _backprop_anchor(self, anchor) -> float:
        ids, idx, teacher_lp, has_other = anchor
        logits = self.model(input_ids=ids.to(self.device), use_cache=False).logits[:, :-1, :].float()
        student_lp = coarsened_log_probs(logits, idx.to(self.device), has_other)
        kl = F.kl_div(student_lp, teacher_lp.to(self.device), reduction="none", log_target=True).sum(-1).mean()
        value = float(kl.item())
        if not math.isfinite(value):
            raise FloatingPointError("Nonfinite coarsened anchor KL")
        (self.zcfg.lambda_kl * kl).backward()
        return value

    def _dual_loss_single_pass(
        self,
        input_ids: torch.Tensor,
        ans_labels: torch.Tensor,
        q_labels: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, float, float]:
        """Single forward pass computing `loss_ans + alpha_q * loss_q` with one fused CE kernel."""
        logits = self.model(input_ids=input_ids, use_cache=False).logits
        shift_logits = logits[:, :-1, :].reshape(-1, logits.size(-1))
        shift_ans = ans_labels[:, 1:].reshape(-1)
        alpha_q = float(self.zcfg.wake_prompt_loss_weight)

        if q_labels is not None and alpha_q > 0.0:
            shift_q = q_labels[:, 1:].reshape(-1)
            q_mask = shift_q != -100
            ans_mask = shift_ans != -100
            if q_mask.any() and ans_mask.any():
                # Strictly disjoint targets -> one single cross_entropy pass!
                comb_lbl = torch.where(ans_mask, shift_ans, shift_q)
                tok_nll = F.cross_entropy(shift_logits, comb_lbl, ignore_index=-100, reduction="none")
                loss_ans = tok_nll[ans_mask].mean()
                loss_q = tok_nll[q_mask].mean()
                loss = loss_ans + alpha_q * loss_q
                return loss, float(loss_ans.item()), float(loss_q.item())

        loss_ans = F.cross_entropy(shift_logits, shift_ans, ignore_index=-100)
        return loss_ans, float(loss_ans.item()), 0.0

    def _question_loss_single_pass(
        self,
        input_ids: torch.Tensor,
        q_labels: torch.Tensor,
    ) -> tuple[Optional[torch.Tensor], float]:
        """Lightweight causal question-prefix-only CE pass (slices off answer tokens!)."""
        valid_pos = (q_labels[0] != -100).nonzero(as_tuple=False).reshape(-1)
        if valid_pos.numel() == 0:
            return None, 0.0
        q_end_pos = int(valid_pos[-1].item()) + 1
        if q_end_pos < 2:
            return None, 0.0
        q_inp = input_ids[:, :q_end_pos]
        q_tgt = q_labels[:, :q_end_pos]
        logits = self.model(input_ids=q_inp, use_cache=False).logits
        shift_logits = logits[:, :-1, :].reshape(-1, logits.size(-1))
        shift_q = q_tgt[:, 1:].reshape(-1)
        if not bool((shift_q != -100).any().item()):
            return None, 0.0
        loss_q = F.cross_entropy(shift_logits, shift_q, ignore_index=-100)
        return loss_q, float(loss_q.item())

    def learn_example_dual(
        self,
        input_ids: torch.Tensor,
        ans_labels: torch.Tensor,
        q_labels: Optional[torch.Tensor] = None,
        prompt_start: int = 0,
        prompt_text: Optional[str] = None,
    ) -> dict[str, float]:
        """
        Wake step with single-pass Dual-Token Wake Capture (`loss = loss_ans + alpha_q * loss_q`)
        plus optional lightweight question-prefix sparse Wake steps (`q_wake_steps > 0`) on the
        exact same `k` slots. NEVER stores prompts unless `sleep_prompted_upper` (`stored_prompt_bytes == 0`).
        """
        q_wake_steps = int(self.zcfg.q_wake_steps)
        if q_wake_steps < 0:
            raise ValueError(f"q_wake_steps must be >= 0, got {q_wake_steps}")
        eff_prompt = prompt_text if self.zcfg.mode == "sleep_prompted_upper" else None
        if (float(self.zcfg.wake_prompt_loss_weight) <= 0.0 and q_wake_steps == 0) or q_labels is None:
            st = super().learn_example(input_ids, ans_labels, prompt_start=prompt_start, prompt_text=eff_prompt)
            st["q_loss_before"] = 0.0
            st["q_loss_after"] = 0.0
            st["q_wake_steps_run"] = 0
            return st

        input_ids = input_ids.to(self.device)
        ans_labels = ans_labels.to(self.device)
        q_labels = q_labels.to(self.device)
        was_training = self.model.training
        down_params = [m.weight for m in self.down_mods]
        fwd_hooks = []
        grad_hooks = []

        try:
            for p in self.model.parameters():
                p.requires_grad_(False)

            # 1. Capture activation energy cur_e2 + baseline dual loss in ONE eval pass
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
                loss_t, la_0, lq_0 = self._dual_loss_single_pass(input_ids, ans_labels, q_labels)
                loss_before = float(loss_t.item())
                if float(self.zcfg.wake_prompt_loss_weight) <= 0.0 and q_wake_steps > 0:
                    _, lq_0 = self._question_loss_single_pass(input_ids, q_labels)
            for h in fwd_hooks:
                h.remove()
            fwd_hooks.clear()

            if not math.isfinite(loss_before):
                return {
                    "loss_before": la_0,
                    "loss_after": la_0,
                    "q_loss_before": lq_0,
                    "q_loss_after": lq_0,
                    "q_wake_steps_run": 0,
                    "n_claimed": 0,
                    "n_clipped": 0,
                }

            # 2. Select and claim sparse Wake slots (ZERO prompt buffering in zero-buffer modes!)
            by_layer = self._select_slots(cur_e2)
            self.stream_e2_sum += cur_e2
            self.cycle_seen += 1
            self.total_seen += 1
            if eff_prompt is not None:
                self._cycle_prompts.append(eff_prompt)

            for li, cols in by_layer.items():
                self.usage_count[li, cols] += 1
                self.total_usage_ever[li, cols] += 1
                for c in cols.cpu().tolist():
                    self._cycle_touched_cols[li].add(c)

            if not by_layer:
                return {
                    "loss_before": la_0,
                    "loss_after": la_0,
                    "q_loss_before": lq_0,
                    "q_loss_after": lq_0,
                    "q_wake_steps_run": 0,
                    "n_claimed": 0,
                    "n_clipped": 0,
                }

            # 3. Sparse-gradient post-accumulate-grad hooks + FP32 delta buffer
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

                grad_hooks.append(
                    down_params[li].register_post_accumulate_grad_hook(mk_ghook(cols, grad_bufs[li]))
                )

            self.model.train()
            clipped_count = 0
            la_after, lq_after = la_0, lq_0
            q_steps_run = 0

            # Optional lightweight question-prefix sparse Wake steps on the EXACT same k slots (0-byte buffer!)
            for _qs in range(q_wake_steps):
                for gb in grad_bufs.values():
                    gb.zero_()
                q_loss_t, lq_cur = self._question_loss_single_pass(input_ids, q_labels)
                if q_loss_t is None or not math.isfinite(lq_cur):
                    break
                if lq_cur < 0.35:
                    lq_after = lq_cur
                    break
                q_loss_t.backward()
                step_info = self._apply_sparse_step(down_params, by_layer, grad_bufs, orig_fp32, delta_fp32)
                clipped_count += int(step_info["clipped"])
                lq_after = lq_cur
                q_steps_run += 1

            for st in range(1, self.cfg.steps_per_example + 1):
                for gb in grad_bufs.values():
                    gb.zero_()
                loss_t, la_cur, lq_cur = self._dual_loss_single_pass(input_ids, ans_labels, q_labels)
                lv = float(loss_t.item())
                if not math.isfinite(lv):
                    break
                # Stop early only when BOTH answer loss is converged AND question loss is crisp
                stop_q_ok = (lq_cur < 0.35) if float(self.zcfg.wake_prompt_loss_weight) > 0.0 else True
                if st > 1 and la_cur < self.cfg.stop_loss and stop_q_ok:
                    la_after, lq_after = la_cur, lq_cur
                    break
                loss_t.backward()
                step_info = self._apply_sparse_step(down_params, by_layer, grad_bufs, orig_fp32, delta_fp32)
                clipped_count += int(step_info["clipped"])
                la_after, lq_after = la_cur, lq_cur

            self.model.eval()
            with torch.no_grad():
                _, la_after, lq_after = self._dual_loss_single_pass(input_ids, ans_labels, q_labels)
                if float(self.zcfg.wake_prompt_loss_weight) <= 0.0 and q_wake_steps > 0:
                    _, lq_after = self._question_loss_single_pass(input_ids, q_labels)

            return {
                "loss_before": la_0,
                "loss_after": la_after,
                "q_loss_before": lq_0,
                "q_loss_after": lq_after,
                "q_wake_steps_run": q_steps_run,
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

    @preserve_sleep_execution_state
    def sleep_zerobuf_contrastive(
        self,
        tok,
        span_info: dict[str, Any],
        wt_bg_ids: torch.Tensor,
        kl_anchors: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]],
        seed: int = 42,
        bsz_bg: int = 2,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """
        True Prompt-Free Zero-Buffer Sleep Consolidation (BLIND to true questions!):
          1. Extracts sparse `Delta_W_wake`, computes SVD seeds, reverts `W_down` -> `W_cycle_start`.
          2. Switches native columns and dreams `n_dreams` questions from bare chat user prefix
             using KV-cached Contrastive Wake-Delta Decoding (`gamma=1.2` or `gamma=0.0` control).
          3. Recalls greedy answers on `W_wake`, scores unsupervised Wake-vs-Base Answer Surprise `S_i`,
             and filters by `(S_i >= min_surprise) & (mean_logp_wake >= min_wake_logp)`.
          4. Releases the column toggle before AdamW, consolidates kept dreams into SVD-seeded
             `(W_gate, W_up, W_down)` FP32 adapters with WikiText top-K KL anchor (`lambda_kl=5.0`),
             merges in-place, recalibrates `bg_e2`, and wipes 100% of Wake slots (`usage_count=0`).
        Returns `(sleep_event_dict, scored_dreams_for_readonly_telemetry)`.
        """
        prompted = self.zcfg.mode == "sleep_prompted_upper"
        use_ortho = self.ortho_enabled
        eff_sleep_lr = self.eff_sleep_lr
        if not prompted and (self._cycle_prompts or self._past_prompts):
            raise RuntimeError("Zero-buffer invariant violated")
        if not all(math.isfinite(x) for x in (self.zcfg.min_surprise, self.zcfg.min_wake_logp)):
            raise ValueError("Surprise thresholds must be finite")
        if use_ortho and (not self.bases_in or not self.bases_dn):
            raise RuntimeError("Call set_null_bases() before ortho zero-buffer sleep!")

        if use_ortho:
            self.validate_null_bases(self.bases_in, self.bases_dn)
        t0 = time.time()
        cycle_idx = len(self.sleep_events) + 1
        was_training = self.model.training
        rng = random.Random(seed + 1000 * cycle_idx)
        b_dtype = _resolve_basis_dtype(self.zcfg.basis_dtype, self.device)
        rt_dtype_name = "float16" if b_dtype == torch.float16 else "float32"

        # 1. Extract sparse touched Delta_W_wake columns, compute exact economy SVD, revert W_down -> W_cycle_start
        native_columns = {}
        svd_inits: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        svd_energies: list[float] = []
        n_touched_total = 0
        wake_backup = {}
        sparse_delta_toggle_bytes = 0

        with torch.no_grad():
            for li, layer in enumerate(self.layers):
                _, _, down_m = get_mlp_projections(layer)
                w0_cpu = self._cycle_start_down_cpu[li]
                touched = sorted(self._cycle_touched_cols[li])
                if touched:
                    n_touched_total += len(touched)
                    cols_t = torch.tensor(touched, dtype=torch.long)
                    cols_dev = cols_t.to(self.device)
                    current = down_m.weight[:, cols_dev]
                    wake_backup[li] = (cols_t, current.cpu())
                    w_cur = current.float()
                    w_prev = w0_cpu[:, cols_t].to(device=self.device, dtype=torch.float32)
                    delta_cols = (w_cur - w_prev).contiguous()
                    if not prompted:
                        native_columns[li] = (cols_dev, w0_cpu[:, cols_t].to(self.device), current)
                    if float(delta_cols.pow(2).sum().item()) > 1e-12:
                        r_eff = min(self.zcfg.sleep_rank, delta_cols.shape[0], delta_cols.shape[1])
                        if r_eff > 0:
                            U, S, Vh = torch.linalg.svd(delta_cols, full_matrices=False)
                            tot_e = float(S.pow(2).sum().item())
                            kept_e = float(S[:r_eff].pow(2).sum().item())
                            svd_energies.append(kept_e / max(1e-12, tot_e))
                            s_sqrt = S[:r_eff].clamp(min=0.0).sqrt()
                            init_B = U[:, :r_eff] * s_sqrt.unsqueeze(0)
                            init_A = torch.zeros((r_eff, self.d_ff), device=self.device, dtype=torch.float32)
                            init_A[:, cols_dev] = s_sqrt.unsqueeze(1) * Vh[:r_eff, :]
                            svd_inits[li] = (init_B, init_A)
        @torch.no_grad()
        def restore_wake() -> None:
            for li, (indices, values) in wake_backup.items():
                self.down_mods[li].weight.index_copy_(1, indices.to(self.device), values.to(self.device))

        t_dream0 = time.time()
        q_diag = {"n_requested": 0, "n_unique_questions": 0}
        scored_dreams = []
        kept_dreams = []
        dream_pairs = []
        toggle = NativeColumnToggle(self.down_mods, native_columns)
        sparse_delta_toggle_bytes = toggle.nbytes
        storage_before = self.aux_state_bytes() + sparse_delta_toggle_bytes + sum(
            tensor.numel() * tensor.element_size()
            for pairs in (wake_backup, svd_inits) for pair in pairs.values() for tensor in pair
        )
        try:
            with torch.no_grad():
                for down, initial in zip(self.down_mods, self._cycle_start_down_cpu):
                    down.weight.copy_(initial)
            if prompted:
                current = list(dict.fromkeys(self._cycle_prompts))
                past = list(dict.fromkeys(self._past_prompts))
                if len(current) > self.zcfg.max_dreams_current:
                    current = rng.sample(current, self.zcfg.max_dreams_current)
                if len(past) > self.zcfg.max_dreams_past:
                    past = rng.sample(past, self.zcfg.max_dreams_past)
                prompts = current + past
                toggle.enabled = True
                # Use the Wake weights for prompted teacher recall, with the same answer spans.
                restore_wake()
                try:
                    scored_dreams = recall_and_score_wake_surprise(
                        self.model, tok, toggle, prompts, max_a_tokens=self.zcfg.dream_max_a_tokens,
                        gen_bsz=4, diagnostics=q_diag, formatted_prompts=True,
                    )
                finally:
                    with torch.no_grad():
                        for down, initial in zip(self.down_mods, self._cycle_start_down_cpu):
                            down.weight.copy_(initial)
                kept_dreams = scored_dreams
                q_diag.update(n_requested=len(prompts), n_unique_questions=len(set(prompts)))
            else:
                unique_qs, q_diag = dream_questions_contrastive(
                    self.model, tok, toggle, span_info=span_info, n_dreams=self.zcfg.n_dreams,
                    bsz=self.zcfg.dream_bsz, max_q_tokens=self.zcfg.dream_max_q_tokens,
                    gamma=self.zcfg.gamma, tau_plaus=self.zcfg.tau_plaus,
                    temperature=self.zcfg.dream_temp, top_p=self.zcfg.dream_top_p,
                    min_q_chars=self.zcfg.min_q_chars, seed=seed + 200 * cycle_idx,
                    rep_penalty=self.zcfg.rep_penalty,
                    ascii_question_filter=self.zcfg.ascii_question_filter,
                    multi_starter=self.zcfg.multi_starter,
                    truncate_at_qmark=True,
                )
                scored_dreams = recall_and_score_wake_surprise(
                    self.model, tok, toggle, unique_qs, max_a_tokens=self.zcfg.dream_max_a_tokens,
                    gen_bsz=4, score_bsz=4, diagnostics=q_diag,
                )
                kept_dreams = [
                    d for d in scored_dreams if d["surprise"] >= self.zcfg.min_surprise
                    and d["mean_logp_wake"] >= self.zcfg.min_wake_logp
                ]
            for d in kept_dreams:
                inp_c = torch.tensor([d["full_ids"][:d["stop_idx"]]], dtype=torch.long)
                lbl_c = inp_c.clone()
                lbl_c[:, :d["p_len"]] = -100
                dream_pairs.append((inp_c, lbl_c))
            toggle.remove()
        except BaseException:
            restore_wake()
            raise
        finally:
            native_columns.clear()
        dream_sec = round(time.time() - t_dream0, 2)

        # 3. Install SVD-seeded FP32 low-rank neocortical adapters on (W_gate, W_up, W_down)
        #    (with exact ridge null-space right-projection P_perp when `use_ortho` is enabled!)
        wrapped_records: list[tuple[nn.Module, str, nn.Module, int, str]] = []
        trainable_params: list[nn.Parameter] = []
        dream_loss_first: Optional[float] = None
        dream_loss_last = 0.0
        kl_loss_last = 0.0
        n_opt_steps = 0
        vram_basis_bytes = 0
        bg_num_sq = 0.0
        bg_den_sq = 0.0
        mem_num_sq = 0.0
        mem_den_sq = 0.0

        try:
            for p in self.model.parameters():
                p.requires_grad_(False)
            torch.manual_seed(seed + 1000 * cycle_idx)
            if self.device.type == "cuda":
                torch.cuda.manual_seed_all(seed + 1000 * cycle_idx)
            with torch.no_grad():
                for li, layer in enumerate(self.layers):
                    mlp = getattr(layer, "mlp", None) or getattr(layer, "feed_forward", None)
                    gate_m, up_m, down_m = get_mlp_projections(layer)
                    init_B, init_A = svd_inits.get(li, (None, None))

                    if use_ortho:
                        v_in_rt, w_in_rt = self.bases_in[li].to_runtime_tensors(self.device, b_dtype)
                        v_dn_rt, w_dn_rt = self.bases_dn[li].to_runtime_tensors(self.device, b_dtype)
                        vram_basis_bytes += (
                            v_in_rt.numel() * v_in_rt.element_size()
                            + w_in_rt.numel() * w_in_rt.element_size()
                            + v_dn_rt.numel() * v_dn_rt.element_size()
                            + w_dn_rt.numel() * w_dn_rt.element_size()
                        )
                        init_a_sc = math.sqrt(max(1e-8, float(self.w_scale))) if self.zcfg.scale_by_weight_rms else 1.0

                    down_attr = "down_proj" if hasattr(mlp, "down_proj") else "w2"
                    if use_ortho:
                        down_ad: nn.Module = _OrthoLowRankLinearAdapter(
                            down_m,
                            self.zcfg.sleep_rank,
                            V_prot=v_dn_rt,
                            w_prot=w_dn_rt,
                            init_B=init_B,
                            init_A=init_A,
                            init_a_scale=1.0,
                        )
                    else:
                        down_ad = _LowRankLinearAdapter(down_m, self.zcfg.sleep_rank, init_B=init_B, init_A=init_A)
                    setattr(mlp, down_attr, down_ad)
                    wrapped_records.append((mlp, down_attr, down_ad, li, "down"))
                    trainable_params.extend([down_ad.lora_A, down_ad.lora_B])

                    if gate_m is not None:
                        gate_attr = "gate_proj" if hasattr(mlp, "gate_proj") else "w1"
                        if use_ortho:
                            gate_ad: nn.Module = _OrthoLowRankLinearAdapter(
                                gate_m,
                                self.zcfg.sleep_rank,
                                V_prot=v_in_rt,
                                w_prot=w_in_rt,
                                init_a_scale=init_a_sc,
                            )
                        else:
                            gate_ad = _LowRankLinearAdapter(gate_m, self.zcfg.sleep_rank)
                        setattr(mlp, gate_attr, gate_ad)
                        wrapped_records.append((mlp, gate_attr, gate_ad, li, "in"))
                        trainable_params.extend([gate_ad.lora_A, gate_ad.lora_B])

                    if up_m is not None:
                        up_attr = "up_proj" if hasattr(mlp, "up_proj") else "w3"
                        if use_ortho:
                            up_ad: nn.Module = _OrthoLowRankLinearAdapter(
                                up_m,
                                self.zcfg.sleep_rank,
                                V_prot=v_in_rt,
                                w_prot=w_in_rt,
                                init_a_scale=init_a_sc,
                            )
                        else:
                            up_ad = _LowRankLinearAdapter(up_m, self.zcfg.sleep_rank)
                        setattr(mlp, up_attr, up_ad)
                        wrapped_records.append((mlp, up_attr, up_ad, li, "in"))
                        trainable_params.extend([up_ad.lora_A, up_ad.lora_B])

            svd_inits.clear()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

            # 4. KL-Anchored Dream Self-Distillation (identical consolidation objective across all arms!)
            if trainable_params and self.zcfg.sleep_epochs > 0:
                if self.zcfg.grad_ckpt_sleep:
                    if hasattr(self.model, "enable_input_require_grads"):
                        try:
                            self.model.enable_input_require_grads()
                        except Exception:
                            pass
                    if hasattr(self.model, "gradient_checkpointing_enable"):
                        try:
                            self.model.gradient_checkpointing_enable(
                                gradient_checkpointing_kwargs={"use_reentrant": False}
                            )
                        except Exception:
                            pass
                opt = torch.optim.AdamW(trainable_params, lr=eff_sleep_lr, weight_decay=0.0)
                self.model.train()
                anchor_idx = 0

                if dream_pairs:
                    for _ep in range(self.zcfg.sleep_epochs):
                        rng.shuffle(dream_pairs)
                        for start in range(0, len(dream_pairs), self.zcfg.sleep_bsz):
                            batch = dream_pairs[start : start + self.zcfg.sleep_bsz]
                            opt.zero_grad(set_to_none=True)
                            b_loss = 0.0
                            valid_b = 0
                            for inp_c, lbl_c in batch:
                                inp_d = inp_c.to(self.device)
                                lbl_d = lbl_c.to(self.device)
                                loss_d = self.model(input_ids=inp_d, labels=lbl_d, use_cache=False).loss
                                lv = float(loss_d.item())
                                if not math.isfinite(lv):
                                    raise FloatingPointError("Nonfinite dream loss")
                                (loss_d / float(len(batch))).backward()
                                b_loss += lv
                                valid_b += 1

                            if valid_b == 0:
                                continue
                            avg_d = b_loss / float(valid_b)
                            if dream_loss_first is None:
                                dream_loss_first = avg_d
                            dream_loss_last = avg_d

                            if kl_anchors and self.zcfg.lambda_kl > 0.0:
                                kl_loss_last = self._backprop_anchor(kl_anchors[anchor_idx % len(kl_anchors)])
                                anchor_idx += 1

                            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0, error_if_nonfinite=True)
                            opt.step()
                            n_opt_steps += 1
                elif kl_anchors and self.zcfg.lambda_kl > 0.0:
                    # Fallback if 0 dreams passed surprise filter (e.g. naive gamma=0 control): KL-stabilize SVD seed
                    for step_a in range(min(len(kl_anchors), 8)):
                        opt.zero_grad(set_to_none=True)
                        kl_loss_last = self._backprop_anchor(kl_anchors[step_a])
                        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0, error_if_nonfinite=True)
                        opt.step()
                        n_opt_steps += 1
                opt.zero_grad(set_to_none=True)
                del opt
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()

            # Commit in row blocks. Keep exact CPU originals for gate/up rollback.
            # The cycle-start snapshot plus sparse Wake backup already cover down weights.
            originals: list[tuple[nn.Linear, torch.Tensor]] = []
            commit_started = False
            try:
                with torch.no_grad():
                    for _, _, ad, li, kind in wrapped_records:
                        a_eff = ad.projected_A() if isinstance(ad, _OrthoLowRankLinearAdapter) else ad.lora_A
                        if not (torch.isfinite(a_eff).all() and torch.isfinite(ad.lora_B).all()):
                            raise FloatingPointError("Nonfinite Sleep adapter before commit")
                        if kind == "in":
                            originals.append((ad.base, ad.base.weight.detach().to("cpu", copy=True)))
                        commit_started = True
                        basis = (self.bases_dn if kind == "down" else self.bases_in)[li] if use_ortho else None
                        rows_bg = basis.R_bg.to(self.device) if basis is not None else None
                        rows_mem = basis.R_mem.to(self.device) if basis is not None else None
                        delta_sq = 0.0
                        for w, factor in zip(ad.base.weight.split(256), ad.lora_B.split(256)):
                            delta = factor @ a_eff
                            updated = (w.float() + delta).to(w.dtype)
                            if not torch.isfinite(updated).all():
                                raise FloatingPointError("Nonfinite merged Sleep weights")
                            w.copy_(updated)
                            if basis is not None:
                                delta_sq += float(delta.square().sum().item())
                                if rows_bg.numel():
                                    bg_num_sq += float((delta @ rows_bg.T).square().sum().item())
                                if rows_mem.numel():
                                    mem_num_sq += float((delta @ rows_mem.T).square().sum().item())
                        if basis is not None:
                            bg_den_sq += delta_sq / a_eff.shape[1] * float(basis.R_bg.square().sum().item())
                            mem_den_sq += delta_sq / a_eff.shape[1] * float(basis.R_mem.square().sum().item())
                for mlp, attr, ad, _li, _kind in wrapped_records:
                    setattr(mlp, attr, ad.base)
                # 5. Progressive Zero-Buffer Memory Null-Space Growth from ONLY self-dreamed tokens (0 stored prompts!)
                next_bases_in, next_bases_dn = self.bases_in, self.bases_dn
                if use_ortho and self.zcfg.k_mem_per_cycle > 0 and dream_pairs:
                    pad_id = tok.pad_token_id if getattr(tok, "pad_token_id", None) is not None else (
                        tok.eos_token_id if getattr(tok, "eos_token_id", None) is not None else 0
                    )
                    if isinstance(pad_id, (list, tuple)):
                        pad_id = int(pad_id[0])
                    dream_batches = _pad_dream_id_batches(dream_pairs, pad_id=int(pad_id), bsz=4)
                    dr_in_res, dr_dn_res = _collect_mlp_activation_svds(
                        self.model, dream_batches, k_out=self.zcfg.k_mem_per_cycle, stream_device=torch.device("cpu")
                    )
                    next_bases_in = [copy(basis) for basis in self.bases_in]
                    next_bases_dn = [copy(basis) for basis in self.bases_dn]
                    for li in range(self.n_layers):
                        _vi, s_i, r_i, _, _ = dr_in_res[li]
                        _vd, s_d, r_d, _, _ = dr_dn_res[li]
                        next_bases_in[li].append_cycle_memory(r_i, s_i, mem_basis_weight=self.zcfg.mem_basis_weight)
                        next_bases_dn[li].append_cycle_memory(r_d, s_d, mem_basis_weight=self.zcfg.mem_basis_weight)

                # 6. Recalibrate bg_e2 and WIPE 100% of Wake slots (`usage_count = 0`)
                new_bg = measure_bg_energy(self.model, wt_bg_ids, bsz=bsz_bg)
                next_cycle_down = snapshot_down_weights_cpu(self.down_mods)
                if not torch.isfinite(new_bg).all():
                    raise FloatingPointError("Nonfinite Sleep calibration")
                if use_ortho:
                    self.validate_null_bases(next_bases_in, next_bases_dn)
                with publication_guard(self):
                    self.bases_in, self.bases_dn = next_bases_in, next_bases_dn
                    self.set_background_energy(new_bg)
                    self.usage_count.zero_()
                    self.stream_e2_sum.zero_()
                    self.cycle_seen = 0
                    self._cycle_start_down_cpu = next_cycle_down
                    self._cycle_touched_cols = [set() for _ in range(self.n_layers)]
                    if prompted:
                        self._past_prompts.extend(self._cycle_prompts)
                        self._cycle_prompts.clear()
                    else:
                        assert self.stored_prompt_bytes == 0

                    bg_ratio = math.sqrt(bg_num_sq / max(1e-18, bg_den_sq)) if bg_den_sq > 1e-18 else 0.0
                    mem_ratio = math.sqrt(mem_num_sq / max(1e-18, mem_den_sq)) if mem_den_sq > 1e-18 else 0.0
                    mean_rank_in = float(np.mean([b.V_prot.shape[0] for b in self.bases_in])) if use_ortho else 0.0
                    mean_rank_dn = float(np.mean([b.V_prot.shape[0] for b in self.bases_dn])) if use_ortho else 0.0

                    ev = {
                        "cycle": cycle_idx,
                        "kind": self.zcfg.mode,
                        "ortho_sleep": use_ortho,
                        "stored_prompt_bytes": self.stored_prompt_bytes,
                        "sparse_delta_toggle_bytes": sparse_delta_toggle_bytes,
                        "basis_bytes": self.basis_runtime_bytes() if use_ortho else 0,
                        "basis_master_fp32_bytes": self.basis_master_fp32_bytes() if use_ortho else 0,
                        "basis_runtime_bytes": self.basis_runtime_bytes() if use_ortho else 0,
                        "vram_basis_mb": round(vram_basis_bytes / (1024.0 * 1024.0), 2) if use_ortho else 0.0,
                        "basis_runtime_dtype": rt_dtype_name if use_ortho else "none",
                        "bg_ratio": round(bg_ratio, 6),
                        "mem_ratio": round(mem_ratio, 6),
                        "bg_proj_energy_ratio": round(bg_ratio, 6),
                        "mem_proj_energy_ratio": round(mem_ratio, 6),
                        "prot_rank_in": round(mean_rank_in, 1),
                        "prot_rank_down": round(mean_rank_dn, 1),
                        "total_aux_state_bytes": self.aux_state_bytes(),
                        "sleep_setup_aux_state_bytes": storage_before,
                        "n_invalid_question_rows": q_diag.get("n_invalid_question_rows", 0),
                        "n_invalid_answer_rows": q_diag.get("n_invalid_answer_rows", 0),
                        "n_invalid_scoring_rows": q_diag.get("n_invalid_scoring_rows", 0),
                        "n_truncated_at_qmark": q_diag.get("n_truncated_at_qmark", 0),
                        "n_filtered_non_ascii": q_diag.get("n_filtered_non_ascii", 0),
                        "n_filtered_rep_loop": q_diag.get("n_filtered_rep_loop", 0),
                        "rep_penalty": float(self.zcfg.rep_penalty),
                        "ascii_question_filter": bool(self.zcfg.ascii_question_filter),
                        "multi_starter": bool(self.zcfg.multi_starter),
                        "q_wake_steps": int(self.zcfg.q_wake_steps),
                        "starter_unique_counts": q_diag.get("starter_unique_counts", {}),
                        "n_dreams": len(dream_pairs),
                        "t_boundary": self.total_seen,
                        "gamma": float(self.zcfg.gamma),
                        "alpha_q": float(self.zcfg.wake_prompt_loss_weight),
                        "n_touched_cols": n_touched_total,
                        "delta_toggle_mb": round(sparse_delta_toggle_bytes / 1e6, 2),
                        "mean_svd_energy_retained": round(float(np.mean(svd_energies)), 4) if svd_energies else 0.0,
                        "n_dreams_requested": q_diag["n_requested"],
                        "n_unique_questions": q_diag["n_unique_questions"],
                        "n_scored_dreams": len(scored_dreams),
                        "n_kept_dreams": len(kept_dreams),
                        "mean_surprise_all": round(float(np.mean([d["surprise"] for d in scored_dreams])), 4) if scored_dreams else 0.0,
                        "mean_surprise_kept": round(float(np.mean([d["surprise"] for d in kept_dreams])), 4) if kept_dreams else 0.0,
                        "mean_wake_logp_kept": round(float(np.mean([d["mean_logp_wake"] for d in kept_dreams])), 4) if kept_dreams else 0.0,
                        "n_opt_steps": n_opt_steps,
                        "eff_sleep_lr": eff_sleep_lr,
                        "dream_loss_first": round(dream_loss_first, 4) if dream_loss_first is not None else 0.0,
                        "dream_loss_last": round(dream_loss_last, 4),
                        "kl_anchor_last": round(kl_loss_last, 5),
                        "dream_sec": dream_sec,
                        "sleep_sec": round(time.time() - t0, 2),
                    }
                    self.sleep_events.append(ev)
            except BaseException:
                with torch.no_grad():
                    for mod, saved in originals:
                        mod.weight.copy_(saved)
                    if commit_started:
                        for down, initial in zip(self.down_mods, self._cycle_start_down_cpu):
                            down.weight.copy_(initial)
                raise
            finally:
                originals.clear()
        except BaseException:
            restore_wake()
            raise
        finally:
            if self.zcfg.grad_ckpt_sleep:
                if hasattr(self.model, "gradient_checkpointing_disable"):
                    try:
                        self.model.gradient_checkpointing_disable()
                    except Exception:
                        pass
                if hasattr(self.model, "disable_input_require_grads"):
                    try:
                        self.model.disable_input_require_grads()
                    except Exception:
                        pass
            for mlp, attr, ad, _li, _kind in wrapped_records:
                setattr(mlp, attr, ad.base)
            wrapped_records.clear()
            trainable_params.clear()
            self.down_mods = [get_down_proj(l) for l in self.layers]
            for p in self.model.parameters():
                p.requires_grad_(False)
                p.grad = None
            self.model.train(was_training)
            gc.collect()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        return dict(ev), scored_dreams


# ---------------------------------------------------------------------------
# Multi-Cycle Trajectory Runner (All 5 Arms)
# ---------------------------------------------------------------------------
def run_zerobuf_trajectory(
    model: nn.Module,
    tok,
    stream: list[dict[str, Any]],
    known_items: list[dict[str, Any]],
    mmlu_items: list[dict[str, Any]],
    init_bg_e2: torch.Tensor,
    wt_bg_ids: torch.Tensor,
    wt_val_ids: torch.Tensor,
    base_lp_cache: list[torch.Tensor],
    kl_anchors: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]],
    base_known_f1: float,
    cfg: ZeroBufSleepConfig,
    sleep_every: int,
    checkpoints: list[int],
    seed: int = 42,
    eval_bsz: int = 24,
    init_bases_in: Optional[list[LayerNullSpaceBasis]] = None,
    init_bases_dn: Optional[list[LayerNullSpaceBasis]] = None,
) -> dict[str, Any]:
    device = next(model.parameters()).device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    ctrl = ZeroBufSleepWONMController(model, cfg)
    ctrl.set_background_energy(init_bg_e2)
    if ctrl.ortho_enabled:
        if init_bases_in is None or init_bases_dn is None:
            raise RuntimeError("Ortho zero-buffer mode requires pre-calibrated immutable V_bg bases")
        ctrl.set_null_bases(init_bases_in, init_bases_dn)
    span_info = inspect_qa_template_spans(tok)
    unshielded_total = int((~ctrl.hub_shield).sum().item())

    traj: dict[str, Any] = {
        "mode": cfg.mode,
        "ortho_sleep": ctrl.ortho_enabled,
        "config": asdict(cfg),
        "stored_prompt_bytes": 0,
        "w_scale": round(ctrl.w_scale, 4),
        "points": [],
        "sleep_events": [],
    }

    t_start = time.time()
    n_total = len(stream)
    ortho_tag = (
        f", ortho=ON(k_bg={cfg.k_bg}, k_mem={cfg.k_mem_per_cycle}, k_max={cfg.k_max}, lam_null={cfg.lambda_null})"
        if ctrl.ortho_enabled
        else ""
    )
    print(
        f"\n=== Breakthrough B Mode: {cfg.mode} | N={n_total}, W={sleep_every}, k={cfg.top_k}, "
        f"alpha_q={cfg.wake_prompt_loss_weight}, q_wake={cfg.q_wake_steps}, gamma={cfg.gamma}, "
        f"rep_pen={cfg.rep_penalty}, ascii_filt={cfg.ascii_question_filter}, "
        f"multi_starter={cfg.multi_starter}, rank={cfg.sleep_rank}, "
        f"lambda_kl={cfg.lambda_kl}{ortho_tag} ===",
        flush=True,
    )

    for idx, item in enumerate(stream, 1):
        p_txt = make_qa_prompt(tok, item["q"])
        inp, ans_lbl, q_lbl, q_start, _q_end, _ans_start = encode_qa_pair_dual(
            tok, item["q"], item["a"], span_info=span_info, device=device
        )
        p_start = min(q_start, max(0, inp.shape[1] - 2))
        st = ctrl.learn_example_dual(
            inp, ans_lbl, q_labels=q_lbl, prompt_start=p_start, prompt_text=p_txt
        )

        if idx in (1, 10, 50) or (idx % 100 == 0):
            u_cyc = int((ctrl.usage_count > 0).sum().item())
            fill_pct = 100.0 * u_cyc / max(1, unshielded_total)
            print(
                f"  [{cfg.mode} t={idx:4d}/{n_total}] a_loss {st['loss_before']:.2f}->{st['loss_after']:.2f} "
                f"| q_loss {st['q_loss_before']:.2f}->{st['q_loss_after']:.2f} | fill={fill_pct:5.1f}% "
                f"| buf={ctrl.stored_prompt_bytes}B | dt={time.time() - t_start:.1f}s",
                flush=True,
            )

        if idx in checkpoints:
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
            u_cyc = int((ctrl.usage_count > 0).sum().item())
            u_ever = int((ctrl.total_usage_ever > 0).sum().item())
            ev["unique_slots_cycle"] = u_cyc
            ev["unique_slots_ever"] = u_ever
            ev["cycle_fill_pct"] = round(100.0 * u_cyc / max(1, unshielded_total), 2)
            ev["ever_fill_pct"] = round(100.0 * u_ever / max(1, unshielded_total), 2)
            ev["stored_prompt_bytes"] = ctrl.stored_prompt_bytes
            ev["peak_vram_gb"] = (
                round(float(torch.cuda.max_memory_allocated() / 1e9), 2) if device.type == "cuda" else 0.0
            )
            ev["elapsed_sec"] = round(time.time() - t_start, 1)
            traj["points"].append(ev)
            cyc_str = " ".join(f"C{ci+1}={v:.1f}" for ci, (_, v) in enumerate(sorted(ev["cycle_f1s"].items())))
            print(
                f"  >>> [t={idx:4d}] NEW={ev['new_f1']:5.1f}% ({cyc_str}) | "
                f"Known={ev['known_f1']:5.1f}% ({ev['known_forget_pct']:+5.1f}%) | MMLU={ev['mmlu_acc']:5.1f}% | "
                f"PPL={ev['wt_ppl']:.2f} KL={ev['wt_kl']:.5f} | fill={ev['cycle_fill_pct']:5.1f}% | "
                f"buf={ev['stored_prompt_bytes']}B | VRAM={ev['peak_vram_gb']:.2f}GB",
                flush=True,
            )

        if (idx % sleep_every == 0) and (idx < n_total):
            cyc_items = stream[idx - sleep_every : idx]
            if cfg.mode in ("sleep_zerobuf_contrastive", "sleep_ortho_zerobuf_contrastive", "sleep_naive_free"):
                sev, scored_dreams = ctrl.sleep_zerobuf_contrastive(
                    tok, span_info, wt_bg_ids, kl_anchors, seed=seed, bsz_bg=2
                )
                traj["sleep_events"].append(sev)
                # Strictly read-only post-hoc paper telemetry (NEVER used by Sleep!)
                rec_diag = compute_dream_recovery_diagnostics(
                    scored_dreams,
                    [x["q"] for x in cyc_items],
                    min_surprise=cfg.min_surprise,
                    min_wake_logp=cfg.min_wake_logp,
                )
                sev["recovery_telemetry"] = rec_diag
                # Immediate post-sleep cycle retention check
                post_c = eval_qa_list(model, tok, cyc_items, q_key="q", bsz=eval_bsz)
                sev["post_sleep_cycle_f1"] = post_c["f1"]
                sev["post_sleep_cycle_em"] = post_c["em"]
                ortho_str = (
                    f" | bg_proj={sev['bg_proj_energy_ratio']:.4f} rank={sev['prot_rank_in']:.0f}/{sev['prot_rank_down']:.0f}"
                    if sev.get("ortho_sleep")
                    else ""
                )
                print(
                    f"  ~~~ [{cfg.mode.upper()} SLEEP #{sev['cycle']} @ t={idx}] buf=0B | "
                    f"uniq_q={sev['n_unique_questions']} kept={sev['n_kept_dreams']} "
                    f"(S={sev['mean_surprise_kept']:.2f}) | J>=0.40={rec_diag['all_pct_jaccard_ge_040']:.1f}% "
                    f"(kept={rec_diag['kept_pct_jaccard_ge_040']:.1f}%, cov={rec_diag['true_coverage_ge_040']:.1f}%) | "
                    f"svd_e={sev['mean_svd_energy_retained']:.3f} | loss {sev['dream_loss_first']:.2f}->{sev['dream_loss_last']:.2f} | "
                    f"kl_anc={sev['kl_anchor_last']:.5f}{ortho_str} | post_cyc_F1={post_c['f1']:.1f}% | {sev['sleep_sec']:.1f}s ~~~",
                    flush=True,
                )
            elif cfg.mode == "sleep_prompted_upper":
                sev, _ = ctrl.sleep_zerobuf_contrastive(tok, span_info, wt_bg_ids, kl_anchors, seed=seed, bsz_bg=2)
                traj["sleep_events"].append(sev)
                sev["stored_prompt_bytes"] = ctrl.stored_prompt_bytes
                post_c = eval_qa_list(model, tok, cyc_items, q_key="q", bsz=eval_bsz)
                sev["post_sleep_cycle_f1"] = post_c["f1"]
                sev["post_sleep_cycle_em"] = post_c["em"]
                print(
                    f"  ~~~ [PROMPTED-UPPER SLEEP #{sev['cycle']} @ t={idx}] buf={ctrl.stored_prompt_bytes}B | "
                    f"dreams={sev['n_dreams']} | loss {sev['dream_loss_first']:.2f}->{sev['dream_loss_last']:.2f} | "
                    f"kl_anc={sev['kl_anchor_last']:.5f} | post_cyc_F1={post_c['f1']:.1f}% | {sev['sleep_sec']:.1f}s ~~~",
                    flush=True,
                )

    traj["stored_prompt_bytes"] = ctrl.stored_prompt_bytes
    traj["sparse_delta_toggle_bytes"] = max((ev["sparse_delta_toggle_bytes"] for ev in ctrl.sleep_events), default=0)
    traj["basis_bytes"] = ctrl.basis_runtime_bytes() if ctrl.ortho_enabled else 0
    traj["basis_master_fp32_bytes"] = ctrl.basis_master_fp32_bytes() if ctrl.ortho_enabled else 0
    traj["basis_runtime_bytes"] = ctrl.basis_runtime_bytes() if ctrl.ortho_enabled else 0
    traj["bg_ratio"] = round(
        float(np.mean([ev["bg_ratio"] for ev in ctrl.sleep_events])), 6
    ) if (ctrl.ortho_enabled and ctrl.sleep_events) else 0.0
    traj["mem_ratio"] = round(
        float(np.mean([ev["mem_ratio"] for ev in ctrl.sleep_events])), 6
    ) if (ctrl.ortho_enabled and ctrl.sleep_events) else 0.0
    traj["total_aux_state_bytes"] = ctrl.aux_state_bytes()
    traj["aux_state_scope"] = (
        "retained controller tensors (including master FP32 Ortho null-space bases when enabled), "
        "logical touched indices (8 bytes each), and UTF-8 prompt payload, excluding model, caller-owned "
        "anchors and evaluation data, Python objects and transient optimizer or generation memory"
    )
    return traj


# ---------------------------------------------------------------------------
# Fast CPU Self-Test (--self-test): All 4 Verification Criteria
# ---------------------------------------------------------------------------
def self_test_zerobuf() -> int:
    t0 = time.perf_counter()
    print("=== WONM v2 Breakthrough B Self-Test: Dual-Token Wake + Contrastive Zero-Buffer Sleep ===")
    torch.manual_seed(42)
    vocab = 96

    class _StubTok:
        eos_token = "</s>"
        eos_token_id = 1
        bos_token_id = 2
        pad_token_id = 0
        padding_side = "right"
        chat_template = None

        def _enc_one(self, s: str) -> list[int]:
            out: list[int] = []
            i = 0
            while i < len(s):
                if s[i : i + 4] == "</s>":
                    out.append(self.eos_token_id)
                    i += 4
                elif s[i] == "\n":
                    out.append(3)
                    i += 1
                else:
                    out.append(4 + (ord(s[i]) % (vocab - 6)))
                    i += 1
            return out[:256] if out else [4]

        def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
            return self._enc_one(s)

        def decode(self, ids, skip_special_tokens: bool = True) -> str:
            vals = ids.tolist() if isinstance(ids, torch.Tensor) else list(ids)
            chars: list[str] = []
            for v in vals:
                iv = int(v)
                if skip_special_tokens and iv in (0, 1, 2):
                    continue
                if iv == 3:
                    chars.append("\n")
                else:
                    chars.append(chr(97 + ((iv - 4) % 26)))
            return "".join(chars)

        def __call__(
            self,
            text,
            return_tensors=None,
            padding=False,
            truncation=False,
            max_length=256,
            add_special_tokens=False,
        ):
            if isinstance(text, str):
                ids = self._enc_one(text)[:max_length]
                if return_tensors == "pt":
                    return {"input_ids": torch.tensor([ids], dtype=torch.long)}
                return types.SimpleNamespace(input_ids=ids)
            seqs = [self._enc_one(t)[:max_length] for t in text]
            mlen = max(len(s) for s in seqs)
            padded = [
                ([self.pad_token_id] * (mlen - len(s)) + s)
                if self.padding_side == "left"
                else (s + [self.pad_token_id] * (mlen - len(s)))
                for s in seqs
            ]
            mask = [
                ([0] * (mlen - len(s)) + [1] * len(s))
                if self.padding_side == "left"
                else ([1] * len(s) + [0] * (mlen - len(s)))
                for s in seqs
            ]
            return {
                "input_ids": torch.tensor(padded, dtype=torch.long),
                "attention_mask": torch.tensor(mask, dtype=torch.long),
            }

    class _TinyAttn(nn.Module):
        def __init__(self, d: int):
            super().__init__()
            self.q_proj = nn.Linear(d, d, bias=False)
            self.k_proj = nn.Linear(d, d, bias=False)
            self.v_proj = nn.Linear(d, d, bias=False)
            self.o_proj = nn.Linear(d, d, bias=False)

        def forward(
            self,
            x: torch.Tensor,
            past_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
            use_cache: bool = False,
        ) -> tuple[torch.Tensor, Optional[tuple[torch.Tensor, torch.Tensor]]]:
            q = self.q_proj(x).unsqueeze(1)
            k = self.k_proj(x).unsqueeze(1)
            v = self.v_proj(x).unsqueeze(1)
            if past_kv is not None:
                k = torch.cat([past_kv[0], k], dim=2)
                v = torch.cat([past_kv[1], v], dim=2)
                is_c = x.shape[1] > 1
            else:
                is_c = True
            y = F.scaled_dot_product_attention(q, k, v, is_causal=is_c).squeeze(1)
            return self.o_proj(y), ((k, v) if use_cache else None)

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

        def forward(self, x: torch.Tensor, past_kv=None, use_cache: bool = False):
            a_out, new_kv = self.attn(self.norm1(x), past_kv=past_kv, use_cache=use_cache)
            x = x + a_out
            return x + self.mlp(self.norm2(x)), new_kv

    class _TinyLM(nn.Module):
        def __init__(self, d: int = 24, d_ff: int = 64, n_layers: int = 3):
            super().__init__()
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(vocab, d)
            self.model.layers = nn.ModuleList([_TinyLayer(d, d_ff) for _ in range(n_layers)])
            self.lm_head = nn.Linear(d, vocab, bias=False)

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            labels: Optional[torch.Tensor] = None,
            past_key_values=None,
            use_cache: bool = False,
        ):
            h = self.model.embed_tokens(input_ids)
            new_past = [] if use_cache else None
            for li, layer in enumerate(self.model.layers):
                pkv = past_key_values[li] if past_key_values is not None else None
                h, nkv = layer(h, past_kv=pkv, use_cache=use_cache)
                if use_cache:
                    new_past.append(nkv)
            logits = self.lm_head(h)
            loss = None
            if labels is not None:
                loss = F.cross_entropy(
                    logits[:, :-1, :].reshape(-1, logits.size(-1)),
                    labels[:, 1:].reshape(-1),
                    ignore_index=-100,
                )
            return types.SimpleNamespace(
                logits=logits, loss=loss, past_key_values=(tuple(new_past) if use_cache else None)
            )

        @torch.no_grad()
        def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 8, **_kw) -> torch.Tensor:
            cur = input_ids
            for _ in range(min(4, max_new_tokens)):
                nxt = self.forward(cur).logits[:, -1, :].argmax(dim=-1, keepdim=True)
                cur = torch.cat([cur, nxt], dim=1)
            return cur

    tok = _StubTok()
    span_info = inspect_qa_template_spans(tok)
    model_fp32 = _TinyLM(d=24, d_ff=64, n_layers=3)
    wt_bg = torch.randint(4, vocab - 2, (4, 16))
    wt_val = torch.randint(4, vocab - 2, (4, 16))
    init_bg_fp32 = measure_bg_energy(model_fp32, wt_bg, bsz=2)

    # (a) Dual-Token Wake + Strict 0-Byte Audit + Exact SparseDeltaToggle & KV-Cache Parity
    sentinel_q = "SENTINEL_SECRET_PROMPT_777"
    sentinel_a = "SENTINEL_SECRET_ANS_999"
    cfg_a = ZeroBufSleepConfig(
        mode="sleep_zerobuf_contrastive",
        wake_prompt_loss_weight=0.25,
        top_k=9,
        steps_per_example=2,
        sleep_rank=4,
    )
    ctrl_a = ZeroBufSleepWONMController(model_fp32, cfg_a)
    ctrl_a.set_background_energy(init_bg_fp32)
    inp_s, ans_s, q_s, qs, qe, ans_st = encode_qa_pair_dual(
        tok, sentinel_q, sentinel_a, span_info, device=torch.device("cpu")
    )
    # Verify question & answer spans are strictly disjoint & exclude system prefix!
    assert qs > 0 and qe > qs and qe <= ans_st
    assert ((ans_s != -100) & (q_s != -100)).sum().item() == 0
    assert (q_s[:, :qs] != -100).sum().item() == 0
    st_dual = ctrl_a.learn_example_dual(
        inp_s, ans_s, q_labels=q_s, prompt_start=qs, prompt_text=make_qa_prompt(tok, sentinel_q)
    )
    assert st_dual["q_loss_before"] > 0.0 and st_dual["q_loss_after"] > 0.0
    assert ctrl_a.stored_prompt_bytes == 0
    assert len(ctrl_a._cycle_prompts) == 0 and len(ctrl_a._past_prompts) == 0
    for attr_name, val in ctrl_a.__dict__.items():
        if isinstance(val, (str, list)):
            assert sentinel_q not in str(val) and sentinel_a not in str(val), f"Sentinel leaked into {attr_name}!"
    print("  [PASS 1/5] Dual-Token Wake disjoint spans + literal 0-byte prompt audit verified")

    x_probe = torch.randint(4, vocab - 2, (2, 12))
    with torch.no_grad():
        logits_woken_mat = model_fp32(input_ids=x_probe).logits.clone()
    sparse_d: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    with torch.no_grad():
        for li in range(ctrl_a.n_layers):
            touched = sorted(ctrl_a._cycle_touched_cols[li])
            if touched:
                cols_t = torch.tensor(touched, dtype=torch.long)
                w_cur = ctrl_a.down_mods[li].weight.data[:, cols_t].float()
                w0 = ctrl_a._cycle_start_down_cpu[li][:, cols_t].float()
                sparse_d[li] = (cols_t, (w_cur - w0).contiguous())
            ctrl_a.down_mods[li].weight.data.copy_(ctrl_a._cycle_start_down_cpu[li])
        logits_base_mat = model_fp32(input_ids=x_probe).logits.clone()

    tog = SparseDeltaToggle(ctrl_a.down_mods, sparse_d)
    tog.install()
    with torch.no_grad():
        tog.enabled = False
        l_off = model_fp32(input_ids=x_probe).logits
        tog.enabled = True
        l_on = model_fp32(input_ids=x_probe).logits
        # Also verify incremental KV-cache parity under SparseDeltaToggle!
        _, past_kv = _kv_step(model_fp32, x_probe[:, :-1], None)
        l_kv_last, _ = _kv_step(model_fp32, x_probe[:, -1:], past_kv)
    tog.remove()
    off_diff = float((l_off - logits_base_mat).abs().max().item())
    on_diff = float((l_on - logits_woken_mat).abs().max().item())
    kv_diff = float((l_kv_last - logits_woken_mat[:, -1, :]).abs().max().item())
    assert off_diff == 0.0 and on_diff < 1e-5 and kv_diff < 1e-5, (
        f"Toggle/KV mismatch: off={off_diff:.2e}, on={on_diff:.2e}, kv={kv_diff:.2e}"
    )
    print(
        f"  [PASS 2/5] Exact SparseDeltaToggle + KV-cache parity verified "
        f"(off={off_diff:.1e}, on={on_diff:.2e}, kv={kv_diff:.2e})"
    )

    # (b) Contrastive Plausibility Mask: boosts Wake token over Base, blocks implausible gibberish!
    lb = torch.full((1, 16), -2.0)
    lw = torch.full((1, 16), -2.0)
    lb[0, 5], lw[0, 5] = 4.0, 4.0      # Generic high-prob base token (delta = 0)
    lb[0, 7], lw[0, 7] = 1.5, 3.6      # Plausible Wake-learned token (within log(10)=2.30 of max, delta = +2.1)
    lb[0, 9], lw[0, 9] = -14.0, -3.5   # Implausible gibberish (7.5 below max >> tau_plaus=2.30, huge delta +10.5!)
    z_naive = contrastive_wake_delta_logits(lw, lb, gamma=0.0, tau_plaus=math.log(10.0))
    z_contr = contrastive_wake_delta_logits(lw, lb, gamma=1.2, tau_plaus=math.log(10.0))
    assert int(z_naive.argmax(dim=-1).item()) == 5
    assert int(z_contr.argmax(dim=-1).item()) == 7
    assert math.isinf(float(z_contr[0, 9].item())) and float(z_contr[0, 9].item()) < 0
    bad = lw.clone()
    bad[0, 0] = float("nan")
    mixed = contrastive_wake_delta_logits(torch.cat((lw, bad)), lb.expand(2, -1))
    uniforms = torch.tensor([[0.25], [0.75]])
    batch_samples = sample_top_p(mixed, 0.9, 0.92, uniforms)
    assert batch_samples[1].item() == -1
    assert torch.equal(batch_samples[:1], sample_top_p(mixed[:1], 0.9, 0.92, uniforms[:1]))
    try:
        contrastive_wake_delta_logits(lw, lb, tau_plaus=float("inf"))
    except ValueError:
        pass
    else:
        raise AssertionError("Nonfinite plausibility threshold accepted")

    class _StopOracle(nn.Module):
        def __init__(self):
            super().__init__()
            self.stub = nn.Parameter(torch.zeros(()))

        def forward(self, input_ids, **kwargs):
            logits = torch.zeros((*input_ids.shape, vocab))
            # Token 5 is followed by newline. Positions after it are invalid.
            logits[..., 5] = 10
            logits[..., 3] = (input_ids == 5) * 20
            logits[..., 0] = torch.where(input_ids == 3, float("nan"), 0.0)
            return types.SimpleNamespace(logits=logits)

    class _StopTok(_StubTok):
        def __call__(self, text, **kwargs):
            return types.SimpleNamespace(input_ids=[8] * (2 if text == "short" else 3))

    oracle = _StopOracle()
    opts = {"formatted_prompts": True, "max_a_tokens": 4}
    args = (oracle, _StopTok(), SparseDeltaToggle([], {}), ["short", "long"])
    recall_batched = recall_and_score_wake_surprise(*args, gen_bsz=2, **opts)
    recall_single = recall_and_score_wake_surprise(*args, gen_bsz=1, **opts)
    assert recall_batched == recall_single and len(recall_batched) == 2
    assert all(d["stop_idx"] == d["p_len"] + 1 and d["full_ids"][-1] == 5 for d in recall_batched)
    print("  [PASS 3/5] Contrastive Plausibility Mask boosts Wake token & masks impossible tokens")

    # (c) & (d) End-to-End 2-Cycle BF16 CPU Smoke Across ALL 4 Arms + Exact Bitwise Restore
    model = _TinyLM(d=24, d_ff=64, n_layers=3).to(torch.bfloat16)
    snap = snapshot_state(model)
    init_bg = measure_bg_energy(model, wt_bg, bsz=2)
    base_lp = cache_base_wt_logprobs(model, wt_val, kl_chunks=4, bsz=2)
    kl_anc = cache_topk_anchor_logprobs(model, wt_bg, top_k_vocab=16)
    with torch.no_grad():
        for li, (cols, delta) in sparse_d.items():
            ctrl_a.down_mods[li].weight.index_add_(1, cols, delta)
    p_lp = F.log_softmax(torch.tensor([[2., 1., 0., -2.]], dtype=torch.float64), -1)
    q_lp = F.log_softmax(torch.tensor([[0., 1., 2., -1.]], dtype=torch.float64), -1)
    top = p_lp.topk(2).indices
    p_coarse, q_coarse = (coarsened_log_probs(lp, top, True) for lp in (p_lp, q_lp))
    coarse_kl = F.kl_div(q_coarse, p_coarse, log_target=True, reduction="sum")
    full_kl = F.kl_div(q_lp, p_lp, log_target=True, reduction="sum")
    assert 0 < coarse_kl < full_kl
    q_args = (model_fp32, tok, SparseDeltaToggle([], {}), span_info)
    q_options = {"n_dreams": 5, "max_q_tokens": 4, "min_q_chars": 1}
    assert dream_questions_contrastive(*q_args, bsz=1, **q_options) == dream_questions_contrastive(
        *q_args, bsz=3, **q_options,
    )
    # Multi-starter batching invariance (n_dreams=18 -> 3 per starter across all 6 fixed starters)
    q_multi_opts = {
        "n_dreams": 18,
        "max_q_tokens": 4,
        "min_q_chars": 1,
        "rep_penalty": 1.15,
        "ascii_question_filter": True,
        "multi_starter": True,
        "seed": 123,
    }
    qs_m1, diag_m1 = dream_questions_contrastive(*q_args, bsz=1, **q_multi_opts)
    qs_m3, diag_m3 = dream_questions_contrastive(*q_args, bsz=3, **q_multi_opts)
    assert qs_m1 == qs_m3 and diag_m1 == diag_m3
    assert set(diag_m1["starter_unique_counts"].keys()) == set(GENERIC_QUESTION_STARTERS)

    # First-'?' truncation (post-decode + live generation stop) & ASCII/repetition hygiene filter
    q_trim, was_trim = truncate_at_first_qmark("Which city? Which city? 1968\u5e74")
    assert q_trim == "Which city?" and was_trim is True
    q_trim2, was_trim2 = truncate_at_first_qmark("Who wrote Hamlet?\nAnswer: Shakespeare")
    assert q_trim2 == "Who wrote Hamlet?" and was_trim2 is False

    assert is_clean_english_question("Which city?") == (True, "ok")
    assert is_clean_english_question("Who is the first person to win the men\u2019s singles title at Wimbledon?") == (True, "ok")
    assert is_clean_english_question("In which city was 1968\u5e74 held?")[0] is False
    assert is_clean_english_question("In which city was 1968\u5e74 held?")[1] == "non_ascii"
    assert is_clean_english_question("Which is the second most common word? \u0434\u043b\u044f") == (False, "non_ascii")
    assert is_clean_english_question("In which city is the 2000000000000000000000") == (False, "rep_loop")
    assert is_clean_english_question("Which city is in which city is in?") == (False, "rep_loop")
    assert is_clean_english_question("In which state is the city city of Osh?") == (False, "rep_loop")
    assert is_clean_english_question("In which state - - - - -") == (False, "rep_loop")

    # Repetition penalty: suppresses positive & negative repeated logits, no-op at 1.0, preserves -inf rows
    z_rp = torch.tensor([[2.0, -1.0, 0.5, -torch.inf], [-torch.inf, -torch.inf, -torch.inf, -torch.inf]])
    assert torch.equal(apply_repetition_penalty(z_rp, [[0, 1], [0]], rep_penalty=1.0), z_rp)
    z_pen = apply_repetition_penalty(z_rp, [[0, 1, 3], [0, 1]], rep_penalty=1.15)
    assert float(z_pen[0, 0].item()) < float(z_rp[0, 0].item())
    assert float(z_pen[0, 1].item()) < float(z_rp[0, 1].item())
    assert float(z_pen[0, 2].item()) == float(z_rp[0, 2].item())
    assert math.isinf(float(z_pen[0, 3].item())) and float(z_pen[0, 3].item()) < 0
    assert bool(torch.isneginf(z_pen[1]).all().item())

    # Live '?' stop during dream_questions_contrastive: stops immediately on '?' token (no post-'?' CJK/loops!)
    class _QMarkTok:
        eos_token = "</s>"
        eos_token_id = 1
        bos_token_id = 2
        pad_token_id = 0
        _vocab = {
            0: "", 1: "</s>", 2: "<s>", 3: "\n", 4: "Which", 5: " city",
            6: "?", 7: " 1968\u5e74", 8: "Question:", 9: "What", 10: "Who", 11: "Where", 12: "In",
        }
        _rev = {v: k for k, v in _vocab.items() if v}

        def decode(self, ids, skip_special_tokens: bool = True) -> str:
            out = []
            for v in (ids.tolist() if isinstance(ids, torch.Tensor) else list(ids)):
                iv = int(v)
                if skip_special_tokens and iv in (0, 1, 2):
                    continue
                out.append(self._vocab.get(iv, ""))
            return "".join(out)

        def __call__(self, text, add_special_tokens: bool = False):
            tid = self._rev.get(text, 4)
            return types.SimpleNamespace(input_ids=[tid])

    class _QMarkOracle(nn.Module):
        def __init__(self):
            super().__init__()
            self.stub = nn.Parameter(torch.zeros(()))

        def forward(self, input_ids, **kwargs):
            logits = torch.full((*input_ids.shape, 16), -20.0)
            # Emit " city" (5) -> "?" (6) -> would emit " 1968年" (7) if not stopped at '?'!
            last = input_ids[:, -1]
            for bi in range(input_ids.shape[0]):
                lv = int(last[bi].item())
                if lv == 5:
                    logits[bi, -1, 6] = 20.0
                elif lv == 6:
                    logits[bi, -1, 7] = 20.0
                else:
                    logits[bi, -1, 5] = 20.0
            return types.SimpleNamespace(logits=logits)

    qm_qs, qm_diag = dream_questions_contrastive(
        _QMarkOracle(),
        _QMarkTok(),
        SparseDeltaToggle([], {}),
        {"prefix_ids": [2], "prefix_len": 1, "suffix_len": 0, "turn_end_token_id": -1},
        n_dreams=6,
        bsz=3,
        max_q_tokens=6,
        gamma=0.0,
        temperature=0.0,
        min_q_chars=4,
        rep_penalty=1.15,
        ascii_question_filter=True,
        multi_starter=True,
        truncate_at_qmark=True,
    )
    assert qm_diag["n_truncated_at_qmark"] == 6
    assert qm_diag["n_filtered_non_ascii"] == 0
    assert all(q.endswith("?") and q.count("?") == 1 and "1968" not in q for q in qm_qs)
    assert any(q == "Which city?" for q in qm_qs)

    # Lightweight --q-wake-steps=1 on exact same k slots with literal stored_prompt_bytes == 0!
    qw_snap = snapshot_state(model_fp32)
    for alpha_test in (0.25, 0.0):
        restore_state(model_fp32, qw_snap)
        cfg_qw = ZeroBufSleepConfig(
            mode="sleep_zerobuf_contrastive",
            wake_prompt_loss_weight=alpha_test,
            q_wake_steps=1,
            top_k=9,
            steps_per_example=2,
            sleep_rank=4,
        )
        ctrl_qw = ZeroBufSleepWONMController(model_fp32, cfg_qw)
        ctrl_qw.set_background_energy(init_bg_fp32)
        st_qw = ctrl_qw.learn_example_dual(
            inp_s, ans_s, q_labels=q_s, prompt_start=qs, prompt_text=make_qa_prompt(tok, sentinel_q)
        )
        assert st_qw["q_wake_steps_run"] == 1
        assert st_qw["n_claimed"] == 9
        assert int((ctrl_qw.usage_count > 0).sum().item()) == 9
        assert ctrl_qw.stored_prompt_bytes == 0
        assert st_qw["q_loss_before"] > 0.0 and st_qw["q_loss_after"] > 0.0
    restore_state(model_fp32, qw_snap)
    print(
        "  [PASS 3b/5] First-'?' stop/truncation + rep_penalty + ASCII/n-gram filter + "
        "6-starter batching invariance + q_wake_steps=1 (0B) verified"
    )
    ctrl_a.zcfg.n_dreams = 0
    ctrl_a.zcfg.sleep_epochs = 1
    ctrl_a.zcfg.lambda_kl = 5.0
    anchors_fp32 = cache_topk_anchor_logprobs(model_fp32, wt_bg, top_k_vocab=16)
    wake_state = snapshot_state(model_fp32)
    original_step = torch.optim.AdamW.step
    steps = 0

    def fail_second_step(opt, *args, **kwargs):
        nonlocal steps
        steps += 1
        if steps == 2:
            raise RuntimeError("injected Sleep optimizer failure")
        return original_step(opt, *args, **kwargs)

    torch.optim.AdamW.step = fail_second_step
    try:
        ctrl_a.sleep_zerobuf_contrastive(tok, span_info, wt_bg, anchors_fp32)
    except RuntimeError as exc:
        assert str(exc) == "injected Sleep optimizer failure"
    else:
        raise AssertionError("Expected optimizer failure")
    finally:
        torch.optim.AdamW.step = original_step
    assert steps == 2 and not ctrl_a.sleep_events
    assert all(torch.equal(wake_state[k], t) for k, t in model_fp32.state_dict().items())
    assert not any(isinstance(mod, _LowRankLinearAdapter) for mod in model_fp32.modules())

    # Ortho-ZeroBuf atomic fault-injection rollback + immutable V_bg + progressive V_mem check (FP32)
    chat_bg_tiny = build_disjoint_chat_bg_prompts(tok, exclude_questions=[sentinel_q], max_prompts=8)
    bases_in_fp32, bases_dn_fp32, _ = build_dual_domain_background_bases(
        model_fp32,
        tok,
        wt_bg_ids=wt_bg,
        chat_bg_prompts=chat_bg_tiny,
        k_bg=6,
        k_max=12,
        lambda_null=0.01,
        chat_bg_weight=0.50,
        bsz_wt=2,
        bsz_chat=4,
        generate_chat_answers=True,
    )
    cfg_ortho_f = ZeroBufSleepConfig(
        mode="sleep_ortho_zerobuf_contrastive",
        use_ortho_sleep=True,
        wake_prompt_loss_weight=0.25,
        top_k=9,
        steps_per_example=2,
        sleep_rank=4,
        sleep_epochs=1,
        sleep_bsz=2,
        sleep_lr=2e-4,
        lambda_kl=5.0,
        n_dreams=0,
        k_bg=6,
        k_mem_per_cycle=4,
        k_max=12,
        lambda_null=0.01,
        basis_dtype="fp32",
    )
    ctrl_of = ZeroBufSleepWONMController(model_fp32, cfg_ortho_f)
    ctrl_of.set_background_energy(init_bg_fp32)
    ctrl_of.set_null_bases(bases_in_fp32, bases_dn_fp32)
    ctrl_of.learn_example_dual(inp_s, ans_s, q_labels=q_s, prompt_start=qs, prompt_text=make_qa_prompt(tok, sentinel_q))
    assert ctrl_of.stored_prompt_bytes == 0
    wake_state_of = snapshot_state(model_fp32)
    pre_vprot_in = [b.V_prot.clone() for b in ctrl_of.bases_in]
    steps_of = 0

    def fail_second_step_of(opt, *args, **kwargs):
        nonlocal steps_of
        steps_of += 1
        if steps_of == 2:
            raise RuntimeError("injected Ortho-ZeroBuf optimizer failure")
        return original_step(opt, *args, **kwargs)

    torch.optim.AdamW.step = fail_second_step_of
    try:
        ctrl_of.sleep_zerobuf_contrastive(tok, span_info, wt_bg, anchors_fp32)
    except RuntimeError as exc:
        assert str(exc) == "injected Ortho-ZeroBuf optimizer failure"
    else:
        raise AssertionError("Expected Ortho-ZeroBuf optimizer failure")
    finally:
        torch.optim.AdamW.step = original_step
    assert steps_of == 2 and not ctrl_of.sleep_events
    assert all(torch.equal(wake_state_of[k], t) for k, t in model_fp32.state_dict().items())
    assert all(torch.equal(pre_vprot_in[li], ctrl_of.bases_in[li].V_prot) for li in range(len(pre_vprot_in)))
    assert not any(isinstance(mod, (_LowRankLinearAdapter, _OrthoLowRankLinearAdapter)) for mod in model_fp32.modules())

    projected_a = _OrthoLowRankLinearAdapter.projected_A
    merge_calls = 0

    def fail_third_merge(adapter):
        nonlocal merge_calls
        if not torch.is_grad_enabled():
            merge_calls += 1
            if merge_calls == 3:
                raise RuntimeError("injected Ortho-ZeroBuf merge failure")
        return projected_a(adapter)

    _OrthoLowRankLinearAdapter.projected_A = fail_third_merge
    try:
        ctrl_of.sleep_zerobuf_contrastive(tok, span_info, wt_bg, anchors_fp32)
    except RuntimeError as exc:
        assert str(exc) == "injected Ortho-ZeroBuf merge failure"
    else:
        raise AssertionError("Expected merge failure")
    finally:
        _OrthoLowRankLinearAdapter.projected_A = projected_a
    assert merge_calls == 3 and not ctrl_of.sleep_events
    assert all(torch.equal(wake_state_of[k], t) for k, t in model_fp32.state_dict().items())
    assert not any(isinstance(mod, (_LowRankLinearAdapter, _OrthoLowRankLinearAdapter)) for mod in model_fp32.modules())

    # Now run clean Ortho-ZeroBuf consolidation on FP32 and verify V_bg immutability, P_perp suppression, & V_mem growth!
    ctrl_of.zcfg.n_dreams = 6
    ctrl_of.zcfg.dream_bsz = 3
    ctrl_of.zcfg.dream_max_q_tokens = 8
    ctrl_of.zcfg.dream_max_a_tokens = 4
    ctrl_of.zcfg.min_q_chars = 2
    ctrl_of.zcfg.min_surprise = -50.0
    ctrl_of.zcfg.min_wake_logp = -50.0
    measure = globals()["measure_bg_energy"]

    def fail_calibration(*args, **kwargs):
        raise RuntimeError("injected post-merge calibration failure")

    globals()["measure_bg_energy"] = fail_calibration
    try:
        ctrl_of.sleep_zerobuf_contrastive(tok, span_info, wt_bg, anchors_fp32)
    except RuntimeError as exc:
        assert str(exc) == "injected post-merge calibration failure"
    else:
        raise AssertionError("Expected calibration failure")
    finally:
        globals()["measure_bg_energy"] = measure
    assert not ctrl_of.sleep_events
    assert all(torch.equal(wake_state_of[k], t) for k, t in model_fp32.state_dict().items())
    assert all(torch.equal(v, b.V_prot) for v, b in zip(pre_vprot_in, ctrl_of.bases_in, strict=True))

    ev_of, _ = ctrl_of.sleep_zerobuf_contrastive(tok, span_info, wt_bg, anchors_fp32, seed=42, bsz_bg=2)
    assert ev_of["ortho_sleep"] is True and ev_of["stored_prompt_bytes"] == 0
    assert ev_of["bg_ratio"] < 0.05, f"Expected bg_ratio < 0.05, got {ev_of['bg_ratio']}"
    assert ev_of["basis_bytes"] > 0 and ev_of["sparse_delta_toggle_bytes"] > 0
    for li in range(len(ctrl_of.bases_in)):
        b_in = ctrl_of.bases_in[li]
        k0 = b_in.V_bg.shape[0]
        assert torch.equal(b_in.V_prot[:k0], b_in.V_bg), f"Immutable V_bg rotated at layer {li}!"
        assert b_in.V_prot.shape[0] > k0 and b_in.V_prot.shape[0] <= b_in.k_max
        cross_max = float((b_in.V_prot[k0:] @ b_in.V_bg.T).abs().max().item())
        assert cross_max < 1e-5, f"V_mem not orthogonal to immutable V_bg: {cross_max:.2e}"
    print(
        f"  [PASS 4/5] Ortho-ZeroBuf atomic rollback + immutable V_bg + V_mem growth verified "
        f"(bg_proj={ev_of['bg_proj_energy_ratio']:.4f}, rank_in={ev_of['prot_rank_in']:.1f}, buf=0B)"
    )

    mmlu_tiny = [{"subject": "s", "question": "Q", "choices": ["a", "b", "c", "d"], "answer": 0}]
    stream_tiny = [{"q": f"Who discovered synthetic star {i}?", "a": f"Ans{i}", "aliases": [f"Ans{i}"]} for i in range(6)]
    known_tiny = [{"q": "Known question K0?", "a": "Val0", "aliases": ["Val0"]}]

    bases_in_bf16, bases_dn_bf16, _ = build_dual_domain_background_bases(
        model,
        tok,
        wt_bg_ids=wt_bg,
        chat_bg_prompts=chat_bg_tiny,
        k_bg=6,
        k_max=12,
        lambda_null=0.01,
        chat_bg_weight=0.50,
        bsz_wt=2,
        bsz_chat=4,
        generate_chat_answers=True,
    )

    trajs: dict[str, Any] = {}
    all_arms = (
        "v1_hard_c1",
        "sleep_naive_free",
        "sleep_zerobuf_contrastive",
        "sleep_ortho_zerobuf_contrastive",
        "sleep_prompted_upper",
    )
    for mode in all_arms:
        restore_state(model, snap)
        is_ortho = mode == "sleep_ortho_zerobuf_contrastive"
        zcfg = ZeroBufSleepConfig(
            mode=mode,
            use_ortho_sleep=is_ortho,
            wake_prompt_loss_weight=(
                0.25 if mode in ("sleep_naive_free", "sleep_zerobuf_contrastive", "sleep_ortho_zerobuf_contrastive") else 0.0
            ),
            top_k=9,
            step_scale=0.35,
            max_lr=0.80,
            steps_per_example=2,
            c_max=1,
            alloc_policy="global" if mode == "v1_hard_c1" else "per_layer",
            scale_by_weight_rms=True,
            sleep_rank=4,
            sleep_epochs=1,
            sleep_bsz=2,
            sleep_lr=2e-4,
            lambda_kl=5.0,
            n_dreams=8,
            dream_bsz=4,
            dream_max_q_tokens=10,
            dream_max_a_tokens=4,
            gamma=1.2 if mode in ("sleep_zerobuf_contrastive", "sleep_ortho_zerobuf_contrastive") else 0.0,
            min_q_chars=2,
            min_surprise=-50.0,      # Permissive on random-weight stub so full distillation executes
            min_wake_logp=-50.0,
            k_bg=6,
            k_mem_per_cycle=4,
            k_max=12,
            lambda_null=0.01,
            basis_dtype="fp32",
        )
        tr = run_zerobuf_trajectory(
            model,
            tok,
            stream_tiny,
            known_tiny,
            mmlu_tiny,
            init_bg,
            wt_bg,
            wt_val,
            base_lp,
            kl_anc,
            base_known_f1=50.0,
            cfg=zcfg,
            sleep_every=3,
            checkpoints=[3, 6],
            seed=42,
            eval_bsz=4,
            init_bases_in=bases_in_bf16 if is_ortho else None,
            init_bases_dn=bases_dn_bf16 if is_ortho else None,
        )
        trajs[mode] = tr
        if mode == "sleep_prompted_upper":
            assert tr["stored_prompt_bytes"] > 0
            assert len(tr["sleep_events"]) == 1
            assert tr["points"][-1]["unique_slots_cycle"] == 3 * 9
        elif mode == "v1_hard_c1":
            assert tr["stored_prompt_bytes"] == 0
            assert len(tr["sleep_events"]) == 0
            assert tr["points"][-1]["unique_slots_cycle"] == 6 * 9
        else:
            assert tr["stored_prompt_bytes"] == 0
            assert len(tr["sleep_events"]) == 1
            sev = tr["sleep_events"][0]
            assert sev["stored_prompt_bytes"] == 0
            assert sev["n_unique_questions"] > 0
            assert "recovery_telemetry" in sev
            assert tr["points"][-1]["unique_slots_cycle"] == 3 * 9
            if is_ortho:
                assert sev["ortho_sleep"] is True
                assert sev["prot_rank_in"] > 6.0 and sev["prot_rank_in"] <= 12.0
                assert sev["bg_ratio"] < 0.05, f"Expected bg_ratio < 0.05, got {sev['bg_ratio']}"
                assert sev["basis_bytes"] > 0 and sev["sparse_delta_toggle_bytes"] > 0
        for mod in model.modules():
            assert not isinstance(mod, (_LowRankLinearAdapter, _OrthoLowRankLinearAdapter))

    restore_state(model, snap)
    for k, p in model.state_dict().items():
        assert torch.equal(p, snap[k]), f"Bitwise restore mismatch on {k}"
    _ppl_u, kl_u = eval_wt_ppl_and_kl(model, wt_val, base_lp, bsz=2)
    assert kl_u < 1e-3
    with tempfile.TemporaryDirectory() as tmpd:
        out_f = Path(tmpd) / "zerobuf_smoke.json"
        with open(out_f, "w") as f:
            json.dump(trajs, f, indent=2)
        loaded = json.loads(out_f.read_text())
        assert loaded["sleep_zerobuf_contrastive"]["stored_prompt_bytes"] == 0
        assert loaded["sleep_ortho_zerobuf_contrastive"]["stored_prompt_bytes"] == 0
        assert loaded["sleep_ortho_zerobuf_contrastive"]["ortho_sleep"] is True
        assert loaded["sleep_naive_free"]["stored_prompt_bytes"] == 0
        assert loaded["v1_hard_c1"]["stored_prompt_bytes"] == 0
    print(
        f"  [PASS 5/5] All 5 arms 2-cycle CPU smoke + exact bitwise restore "
        f"(torch.equal=True, base_self_KL={kl_u:.5f}) & JSON verified"
    )
    print(f"=== SELF-TEST PASS in {time.perf_counter() - t0:.2f}s ===")
    return 0


# ---------------------------------------------------------------------------
# Full GPU Runner (Head-to-Head 5 Arms, <= 10.5 GB VRAM on 12 GB RTX 3060)
# ---------------------------------------------------------------------------
def resolve_arms(modes, alpha_q, q_wake_steps, gamma, ortho_sleep):
    table = {}
    seen = {}
    for mode in modes:
        family = {"v1_hard_c1": "wake", "sleep_prompted_upper": "prompted",
                  "sleep_naive_free": "free", "sleep_zerobuf_contrastive": "free",
                  "sleep_ortho_zerobuf_contrastive": "free"}[mode]
        contrastive = mode in ("sleep_zerobuf_contrastive", "sleep_ortho_zerobuf_contrastive")
        config = dict(family=family, alpha_q=alpha_q if family == "free" else 0.,
                      q_wake_steps=q_wake_steps if family == "free" else 0,
                      gamma=gamma if contrastive else 0.,
                      ortho=mode == "sleep_ortho_zerobuf_contrastive" or (contrastive and ortho_sleep))
        key = tuple(config.values())
        if key in seen:
            raise ValueError(f"Duplicate effective arms {seen[key]} and {mode}. Select one or omit --ortho-sleep.")
        seen[key] = mode
        table[mode] = config
    if not table:
        raise ValueError("Select at least one arm")
    return table


def main() -> int:
    ap = argparse.ArgumentParser(
        description="WONM v2 Breakthrough B + Unified Ortho-ZeroBuf-Sleep: Dual-Token Wake + Contrastive Zero-Buffer Sleep"
    )
    ap.add_argument("--self-test", action="store_true", help="Run CPU self-test & 0-byte / Ortho-ZeroBuf audit")
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--workdir", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--n-total", type=int, default=600)
    ap.add_argument("--sleep-every", type=int, default=200)
    ap.add_argument("--checkpoints", default="", help="Comma-separated checkpoints (default: multiples of sleep-every)")
    ap.add_argument(
        "--modes",
        "--methods",
        dest="modes",
        default="v1_hard_c1,sleep_naive_free,sleep_zerobuf_contrastive,sleep_ortho_zerobuf_contrastive,sleep_prompted_upper",
        help="Comma-separated arms to run",
    )
    ap.add_argument("--ortho-sleep", action="store_true", help="Enable Ortho null-space P_perp on contrastive zero-buffer sleep")
    ap.add_argument("--k-bg", type=int, default=256, help="Immutable t=0 dual-domain background null-space rank")
    ap.add_argument("--k-mem-per-cycle", type=int, default=32, help="Progressive per-cycle dream memory subspace rank")
    ap.add_argument("--k-max", type=int, default=512, help="Maximum total protected basis rank (V_bg + V_mem)")
    ap.add_argument("--lambda-null", type=float, default=0.01, help="Ridge damping for null-space right-projection P_perp")
    ap.add_argument("--chat-bg-weight", type=float, default=0.50, help="Dual-domain chat QA weight in V_bg calibration")
    ap.add_argument("--mem-basis-weight", type=float, default=1.0, help="Relative weight for progressive V_mem rows")
    ap.add_argument("--basis-dtype", type=str, default="auto", choices=["auto", "fp16", "fp32"])
    ap.add_argument("--grad-ckpt", action="store_true", help="Enable gradient checkpointing during Sleep if VRAM is tight")
    ap.add_argument("--gamma", type=float, default=1.2, help="Contrastive Wake-Delta boost weight")
    ap.add_argument("--alpha-q", type=float, default=0.25, help="Dual-Token Wake question loss weight")
    ap.add_argument("--n-dreams", type=int, default=320, help="Prompt-free dreamed questions per Sleep cycle")
    ap.add_argument("--dream-bsz", type=int, default=16)
    ap.add_argument("--tau-plaus", type=float, default=math.log(10.0))
    ap.add_argument("--dream-temp", type=float, default=0.9)
    ap.add_argument("--dream-top-p", type=float, default=0.92)
    ap.add_argument(
        "--rep-penalty",
        type=float,
        default=1.15,
        help="Repetition penalty during prompt-free dreaming (1.0 preserves legacy behavior)",
    )
    ap.add_argument(
        "--ascii-question-filter",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reject non-ASCII script drift and repetitive n-gram loops during dreaming (zero label access)",
    )
    ap.add_argument(
        "--multi-starter",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Cycle across 6 fixed generic English question starters during dreaming (0-byte buffer)",
    )
    ap.add_argument(
        "--q-wake-steps",
        type=int,
        default=0,
        help="Optional lightweight question-prefix sparse Wake steps on exact same k slots (0-byte buffer)",
    )
    ap.add_argument("--dream-max-q-tokens", type=int, default=36)
    ap.add_argument("--dream-max-a-tokens", type=int, default=16)
    ap.add_argument("--min-surprise", type=float, default=0.5)
    ap.add_argument("--min-wake-logp", type=float, default=-1.2)
    ap.add_argument("--top-k", type=int, default=256)
    ap.add_argument("--step-scale", type=float, default=0.30)
    ap.add_argument("--max-lr", type=float, default=0.75)
    ap.add_argument("--steps-per-example", type=int, default=3)
    ap.add_argument("--sleep-rank", type=int, default=64)
    ap.add_argument("--sleep-epochs", type=int, default=3)
    ap.add_argument("--sleep-bsz", type=int, default=4)
    ap.add_argument("--sleep-lr", type=float, default=1e-4)
    ap.add_argument("--no-auto-scale-sleep-lr", action="store_true",
                    help="Use the configured Sleep optimizer learning rate without RMS scaling")
    ap.add_argument("--lambda-kl", type=float, default=5.0)
    ap.add_argument("--eval-bsz", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="", help="Optional explicit JSON output path")
    args = ap.parse_args()

    if args.self_test:
        return self_test_zerobuf()

    valid_modes = (
        "v1_hard_c1",
        "sleep_naive_free",
        "sleep_zerobuf_contrastive",
        "sleep_ortho_zerobuf_contrastive",
        "sleep_prompted_upper",
    )
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    for mode in modes:
        if mode not in valid_modes:
            raise ValueError(f"Unknown mode '{mode}'; expected one of {valid_modes}")

    arm_table = resolve_arms(modes, args.alpha_q, args.q_wake_steps, args.gamma, args.ortho_sleep)
    need_ortho = any(arm["ortho"] for arm in arm_table.values())

    from transformers import AutoTokenizer

    tag = args.model.replace("/", "_").lower()
    res_dir = Path(args.workdir) / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    bg_path = res_dir / f"bg_sleep_{tag}.pt"
    # Reuse cached TriviaQA split from wonm_sleep_v2.py if >= n_total
    tqa_cache = str(res_dir / f"tqa_sleep_{tag}_n{max(args.n_total, 1500)}.json")
    if not os.path.exists(tqa_cache):
        tqa_cache = str(res_dir / f"tqa_sleep_{tag}_n{args.n_total}.json")
    out_path = (
        Path(args.out)
        if args.out
        else threshold_output(res_dir / f"zerobuf_sleep_wonm_{tag}_n{args.n_total}_w{args.sleep_every}.json",
                              (args.alpha_q, args.q_wake_steps, args.gamma, args.min_surprise, args.min_wake_logp),
                              (0.25, 0, 1.2, 0.5, -1.2))
    )

    if args.checkpoints.strip():
        checkpoints = sorted({int(x) for x in args.checkpoints.split(",") if x.strip() and int(x) <= args.n_total})
    else:
        checkpoints = list(range(args.sleep_every, args.n_total + 1, args.sleep_every))
        if args.n_total not in checkpoints:
            checkpoints.append(args.n_total)

    print(
        f"Loading {args.model} for Breakthrough B / Ortho-ZeroBuf-Sleep "
        f"(N={args.n_total}, W={args.sleep_every}, alpha_q={args.alpha_q}, gamma={args.gamma}, "
        f"n_dreams={args.n_dreams}, lambda_kl={args.lambda_kl}, ortho={need_ortho})...",
        flush=True,
    )
    tok = AutoTokenizer.from_pretrained(args.model)
    check_answer_prefix(args.model, tok)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = load_causal_lm(args.model, dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    wt_bg_ids = load_wt_chunks(tok, split="train[:4000]", n_chunks=64, seqlen=128)
    wt_val_ids = load_wt_chunks(tok, split="validation", n_chunks=32, seqlen=128)
    if bg_path.exists():
        init_bg_e2 = torch.load(bg_path, map_location="cpu", weights_only=True)["bg_e2"]
    else:
        init_bg_e2 = measure_bg_energy(model, wt_bg_ids, bsz=2)
        torch.save({"bg_e2": init_bg_e2}, bg_path)

    tqa_split = prepare_tqa_split(model, tok, tqa_cache, n_unknown=args.n_total, n_known=150)
    stream = list(tqa_split["unknown"][: args.n_total])
    random.Random(args.seed).shuffle(stream)
    known_items = list(tqa_split["known"])
    mmlu_items = load_stratified_mmlu(per_subject=5)
    base_lp_cache = cache_base_wt_logprobs(model, wt_val_ids, kl_chunks=12, bsz=2)
    kl_anchors = cache_topk_anchor_logprobs(model, wt_bg_ids[:16], top_k_vocab=64)

    # Calibrate immutable t=0 dual-domain V_bg BEFORE Wake (0 stored Wake prompts, 0 Wake labels!)
    init_bases_in: Optional[list[LayerNullSpaceBasis]] = None
    init_bases_dn: Optional[list[LayerNullSpaceBasis]] = None
    if need_ortho:
        t_bg0 = time.time()
        excl_qs = [x["q"] for x in stream] + [x["q"] for x in known_items] + [x["question"] for x in mmlu_items]
        chat_bg_prompts = build_disjoint_chat_bg_prompts(tok, exclude_questions=excl_qs, max_prompts=64)
        init_bases_in, init_bases_dn, _chat_anc = build_dual_domain_background_bases(
            model,
            tok,
            wt_bg_ids=wt_bg_ids,
            chat_bg_prompts=chat_bg_prompts,
            k_bg=args.k_bg,
            k_max=args.k_max,
            lambda_null=args.lambda_null,
            chat_bg_weight=args.chat_bg_weight,
            bsz_wt=4,
            bsz_chat=4,
            generate_chat_answers=True,
            stream_device=torch.device("cpu"),
        )
        print(
            f"[ORTHO V_bg] Calibrated immutable dual-domain null-space bases in {time.time() - t_bg0:.1f}s "
            f"(k_bg={args.k_bg}, k_mem={args.k_mem_per_cycle}, k_max={args.k_max}, lam_null={args.lambda_null})",
            flush=True,
        )

    snap = snapshot_state(model)

    base_ev = eval_sleep_checkpoint(
        model,
        tok,
        stream[:50],
        known_items,
        mmlu_items,
        wt_val_ids,
        base_lp_cache,
        base_known_f1=100.0,
        cycle_len=args.sleep_every,
        eval_bsz=args.eval_bsz,
    )
    print(
        f"[BASE] Known={base_ev['known_f1']}% | MMLU={base_ev['mmlu_acc']}% | "
        f"PPL={base_ev['wt_ppl']} | KL={base_ev['wt_kl']:.5f}",
        flush=True,
    )

    results: dict[str, Any] = {
        "model": args.model,
        "version": "zerobuf_sleep_wonm_v2_ortho",
        "n_total": args.n_total,
        "sleep_every": args.sleep_every,
        "checkpoints": checkpoints,
        "gamma": args.gamma,
        "alpha_q": args.alpha_q,
        "q_wake_steps": args.q_wake_steps,
        "rep_penalty": args.rep_penalty,
        "ascii_question_filter": bool(args.ascii_question_filter),
        "multi_starter": bool(args.multi_starter),
        "n_dreams": args.n_dreams,
        "top_k": args.top_k,
        "sleep_rank": args.sleep_rank,
        "sleep_lr": args.sleep_lr,
        "auto_scale_sleep_lr": not args.no_auto_scale_sleep_lr,
        "lambda_kl": args.lambda_kl,
        "ortho_sleep_flag": bool(args.ortho_sleep),
        "k_bg": args.k_bg,
        "k_mem_per_cycle": args.k_mem_per_cycle,
        "k_max": args.k_max,
        "lambda_null": args.lambda_null,
        "seed": args.seed,
        "base": {
            "known_f1": base_ev["known_f1"],
            "mmlu_acc": base_ev["mmlu_acc"],
            "wt_ppl": base_ev["wt_ppl"],
            "wt_kl": base_ev["wt_kl"],
        },
        "resolved_arms": arm_table,
        "wt_kl_blocks": min(12, len(wt_val_ids)), "wt_ppl_blocks": len(wt_val_ids),
        "trajectories": {},
    }
    atomic_json_dump(out_path, results)

    for mode in modes:
        restore_state(model, snap)
        gc.collect()
        torch.cuda.empty_cache()

        arm = arm_table[mode]
        eff_alpha_q, eff_q_wake_steps = arm["alpha_q"], arm["q_wake_steps"]
        eff_gamma, eff_ortho = arm["gamma"], arm["ortho"]

        zcfg = ZeroBufSleepConfig(
            mode=mode,
            wake_prompt_loss_weight=eff_alpha_q,
            q_wake_steps=eff_q_wake_steps,
            top_k=args.top_k,
            step_scale=args.step_scale,
            max_lr=args.max_lr,
            per_layer_norm=True,
            steps_per_example=args.steps_per_example,
            stop_loss=0.05,
            c_max=1,
            bg_protect_quantile=0.85,
            alloc_policy="global" if mode == "v1_hard_c1" else "per_layer",
            scale_by_weight_rms=True,
            sleep_rank=args.sleep_rank,
            sleep_epochs=args.sleep_epochs,
            sleep_bsz=args.sleep_bsz,
            sleep_lr=args.sleep_lr,
            auto_scale_sleep_lr=not args.no_auto_scale_sleep_lr,
            lambda_kl=args.lambda_kl,
            n_dreams=args.n_dreams,
            dream_bsz=args.dream_bsz,
            dream_max_q_tokens=args.dream_max_q_tokens,
            dream_max_a_tokens=args.dream_max_a_tokens,
            gamma=eff_gamma,
            tau_plaus=args.tau_plaus,
            dream_temp=args.dream_temp,
            dream_top_p=args.dream_top_p,
            rep_penalty=args.rep_penalty,
            ascii_question_filter=bool(args.ascii_question_filter),
            multi_starter=bool(args.multi_starter),
            min_surprise=args.min_surprise,
            min_wake_logp=args.min_wake_logp,
            use_ortho_sleep=eff_ortho,
            k_bg=args.k_bg,
            k_mem_per_cycle=args.k_mem_per_cycle,
            k_max=args.k_max,
            lambda_null=args.lambda_null,
            chat_bg_weight=args.chat_bg_weight,
            mem_basis_weight=args.mem_basis_weight,
            basis_dtype=args.basis_dtype,
            grad_ckpt_sleep=bool(args.grad_ckpt),
        )
        traj = run_zerobuf_trajectory(
            model,
            tok,
            stream,
            known_items,
            mmlu_items,
            init_bg_e2,
            wt_bg_ids,
            wt_val_ids,
            base_lp_cache,
            kl_anchors,
            base_known_f1=base_ev["known_f1"],
            cfg=zcfg,
            sleep_every=args.sleep_every,
            checkpoints=checkpoints,
            seed=args.seed,
            eval_bsz=args.eval_bsz,
            init_bases_in=init_bases_in if eff_ortho else None,
            init_bases_dn=init_bases_dn if eff_ortho else None,
        )
        results["trajectories"][mode] = traj
        atomic_json_dump(out_path, results)

    restore_state(model, snap)
    print(f"\n=== BREAKTHROUGH B / ORTHO-ZEROBUF-SLEEP COMPLETE -> {out_path} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
