#!/usr/bin/env python3
"""
WONM v2 Pillar 4 (Final Scientific Piece): Cross-Sleep Latent 2-Hop Composition
with Pretrained Grounded Hop-2 (`wonm_sleep_2hop_grounded_v2.py`)
===============================================================================

Tests whether Dual-Timescale Sleep-WONM preserves (and composes through) latent
multi-hop reasoning across a Sleep consolidation boundary + subsequent Wake cycle:

  Protocol (12 GB RTX 3060 safe, matching v1's early-mid L0-L23 60% 2-hop recipe):
    0. Pre-flight Grounded Chain Verification (`30` verified chains):
       Selects 30 synthetic `(Org A -> Real City B -> Real Country C)` chains where
       the base model is verified to know `City B -> Country C` at 100% AND score
       0% on BOTH `Org A -> City B` and `Org A -> Country C`.
    1. Wake Cycle 1 (`30` `A -> B` multi-view bundles + `100` stem-disjoint distractors):
       Learns `[doc_ab (surprise-gated), q_ab]` into early-mid layers (`wake_band=(0.15, 0.65)`
       = `L5-L23` on 36-layer Qwen3-4B, prompt-only key selection, `k=512`) mixed with
       100 strictly stem-disjoint Cycle-1 distractors (`k=256`).
       -> Checkpoint 1 (`pre_sleep`): evaluates Direct Zero-CoT 2-Hop `A -> C`, strict
          post-`Answer:` CoT `A -> C`, Bridge `A -> B` (exact + paraphrase), Grounded
          `B -> C`, Cycle-1 Distractors, `MMLU-285`, and exact WikiText PPL & KL.
    2. Sleep 1 (`v2_sleep_svd_kl`, `lambda_kl=5.0`, `sleep_band=(0.0, 0.67)` = `L0-L23`):
       Label-free teacher dreaming on unlabeled Cycle-1 prompts -> SVD-seeded + KL-anchored
       neocortical consolidation strictly inside early-mid `L0-L23` (leaving mid-late
       `L24-L35` pretrained `B -> C` circuits 100% untouched!) -> WIPES 100% of Wake 1
       slots (`usage_count = 0`) across ALL layers!
       -> Checkpoint 2 (`post_sleep`): re-evaluates Direct Zero-CoT 2-Hop `A -> C` and
          the full suite with ZERO Wake slots remaining!
    3. Wake Cycle 2 (`+100` brand-new stem-disjoint Cycle-2 facts into fresh Wake slots):
       Tests whether Sleep-consolidated neocortical 2-hop composition (`A -> C`) survives
       new continual Wake learning (`+100` fresh facts) without interference!
       -> Checkpoint 3 (`post_cycle2`): evaluates Direct Zero-CoT 2-Hop `A -> C`, CoT `A -> C`,
          Bridge `A -> B`, Grounded `B -> C`, Cycle-1 Distractors, Cycle-2 New Facts,
          `MMLU-285`, and exact `Salesforce/wikitext` PPL & KL.

Compares 3 arms head-to-head:
  1. `v2_sleep_svd_kl` (`lambda_kl=5.0`, early-mid Wake + early-mid Sleep)
  2. `v1_wonm_no_sleep` (identical Wake hyperparams & band, skips Sleep 1)
  3. `lora_mb8` (identical Cycle 1 + Cycle 2 data, seeded PEFT init, clean hook teardown)

Self-test on CPU (zero downloads, zero GPU):
  python3 wonm_sleep_2hop_grounded_v2.py --self-test

Full RTX 3060 / GPU run:
  python3 wonm_sleep_2hop_grounded_v2.py --model Qwen/Qwen3-4B --workdir . --lambda-kl 5.0
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import re
import sys
import tempfile
import time
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Reuse proven primitives from sibling wonm_sleep_v2.py (strictly inside wonm-v2/)
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from wonm_sleep_v2 import (  # noqa: E402
    SleepWONMConfig,
    SleepWONMController,
    _LowRankLinearAdapter,
    apply_chat,
    batched_generate,
    cache_base_wt_logprobs,
    cache_topk_anchor_logprobs,
    compute_prompt_prefix_len,
    encode_qa_pair,
    eval_mmlu,
    eval_qa_list,
    eval_wt_ppl_and_kl,
    get_mlp_projections,
    load_causal_lm,
    load_stratified_mmlu,
    load_wt_chunks,
    make_qa_prompt,
    measure_bg_energy,
    normalize_answer,
    restore_state,
    snapshot_down_weights_cpu,
    snapshot_state,
    token_f1,
)


# ---------------------------------------------------------------------------
# Candidate Pool: 36 Zero-Contamination Grounded 2-Hop Chains (Keep 30 Verified)
# (Synthetic Org A -> Real World City B -> Pretrained Country C)
# ---------------------------------------------------------------------------
CANDIDATE_GROUNDED_CHAINS: list[tuple[str, str, str, list[str]]] = [
    ("Kestrel Bio", "Kyoto", "Japan", ["Japan"]),
    ("Veridian Observatory", "Reykjavik", "Iceland", ["Iceland"]),
    ("Alder Creek Institute", "Zurich", "Switzerland", ["Switzerland"]),
    ("Solvay Maritime", "Lisbon", "Portugal", ["Portugal"]),
    ("Halcyon Robotics", "Munich", "Germany", ["Germany"]),
    ("Bramble Aerospace", "Toronto", "Canada", ["Canada"]),
    ("Oakhaven Labs", "Melbourne", "Australia", ["Australia"]),
    ("Cinder Photonics", "Seoul", "South Korea", ["South Korea", "Korea"]),
    ("Vespera Genomics", "Vienna", "Austria", ["Austria"]),
    ("Trellis Quantum", "Helsinki", "Finland", ["Finland"]),
    ("Marigold Foundry", "Prague", "Czech Republic", ["Czech Republic", "Czechia"]),
    ("Cobalt Spire Corp", "Warsaw", "Poland", ["Poland"]),
    ("Larkspur Energy", "Oslo", "Norway", ["Norway"]),
    ("Redstone Acoustics", "Dublin", "Ireland", ["Ireland"]),
    ("Saffron Avionics", "Madrid", "Spain", ["Spain"]),
    ("Galeon Materials", "Athens", "Greece", ["Greece"]),
    ("Thistle Semicon", "Stockholm", "Sweden", ["Sweden"]),
    ("Juniper Cloudworks", "Brussels", "Belgium", ["Belgium"]),
    ("Pebble Dynamics", "Cairo", "Egypt", ["Egypt"]),
    ("Orchid Cryogenics", "Nairobi", "Kenya", ["Kenya"]),
    ("Boreal Instruments", "Santiago", "Chile", ["Chile"]),
    ("Aurelia Biotech", "Lima", "Peru", ["Peru"]),
    ("Granite Telemetry", "Bangkok", "Thailand", ["Thailand"]),
    ("Fennel Micro", "Hanoi", "Vietnam", ["Vietnam"]),
    ("Meridian Optix", "Jakarta", "Indonesia", ["Indonesia"]),
    ("Kitewing Motors", "Bucharest", "Romania", ["Romania"]),
    ("Flintlock Cyber", "Budapest", "Hungary", ["Hungary"]),
    ("Cedarline Rail", "Sofia", "Bulgaria", ["Bulgaria"]),
    ("Ironbark Storage", "Wellington", "New Zealand", ["New Zealand"]),
    ("Sunburst Alloys", "Ankara", "Turkey", ["Turkey", "Turkiye"]),
    # 6 clean reserve chains in case any candidate fails strict 100%/0%/0% base verification
    ("Caldera Sensors", "Amsterdam", "Netherlands", ["Netherlands", "The Netherlands"]),
    ("Orris Fluidics", "Copenhagen", "Denmark", ["Denmark"]),
    ("Tarsen Ceramics", "Bogota", "Colombia", ["Colombia"]),
    ("Nyxon Magnetics", "Manila", "Philippines", ["Philippines"]),
    ("Quarryon Lasers", "Riyadh", "Saudi Arabia", ["Saudi Arabia"]),
    ("Heliosyn Polymers", "Ottawa", "Canada", ["Canada"]),
]


def build_grounded_candidates() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for org, city, country, c_aliases in CANDIDATE_GROUNDED_CHAINS:
        out.append(
            {
                "org": org,
                "city": city,
                "country": country,
                "q_bc": f"In which country is {city} located?",
                "q_ab": f"In which city is {org} headquartered?",
                "q_ab_para": f"Which city serves as the global headquarters of {org}?",
                "q_ac": f"In which country is {org} headquartered?",
                "doc_ab": f"{org} is an independent technology firm whose global headquarters is located in {city}.",
                "dream_doc_prompt": (
                    f"Complete with only the city name: {org} is an independent technology firm "
                    "whose global headquarters is located in"
                ),
                "a_ab": city,
                "aliases_ab": [city],
                "aliases_ac": c_aliases,
                "aliases_bc": c_aliases,
            }
        )
    return out


def build_disjoint_cycle1_distractors() -> list[dict[str, Any]]:
    """100 strictly stem-disjoint Cycle-1 synthetic distractors (numeric/alphanumeric codes only)."""
    items: list[dict[str, Any]] = []
    for i in range(25):
        port_n = str(4200 + i * 7)
        items.append(
            {
                "q": f"What TCP port number is reserved for Daemon Node-{101 + i}?",
                "a": port_n,
                "aliases": [port_n],
            }
        )
        rack = f"Rack-{chr(65 + (i % 13))}{20 + i}"
        items.append(
            {
                "q": f"Which server rack houses Calibration Unit Z-{201 + i}?",
                "a": rack,
                "aliases": [rack],
            }
        )
        yr = str(2031 + i)
        items.append(
            {
                "q": f"In what year was Technical Standard ISO-Q{301 + i} scheduled for review?",
                "a": yr,
                "aliases": [yr],
            }
        )
        mhz = f"{510 + i * 3} MHz"
        items.append(
            {
                "q": f"What carrier frequency is allocated to Beacon Channel X-{401 + i}?",
                "a": mhz,
                "aliases": [mhz],
            }
        )
    return items


def build_disjoint_cycle2_facts() -> list[dict[str, Any]]:
    """100 brand-new strictly stem-disjoint Cycle-2 synthetic facts (disjoint from Cycle 1 and A/B/C)."""
    items: list[dict[str, Any]] = []
    for i in range(25):
        fw = f"v{4 + (i // 10)}.{10 + i}"
        items.append(
            {
                "q": f"What firmware revision is installed on Controller Module M-{501 + i}?",
                "a": fw,
                "aliases": [fw],
            }
        )
        pool = f"Pool-{700 + i * 3}"
        items.append(
            {
                "q": f"Which archive pool stores logs for Cluster Shard S-{601 + i}?",
                "a": pool,
                "aliases": [pool],
            }
        )
        bus = f"Bus-{12 + i}"
        items.append(
            {
                "q": f"Which circuit bus powers Actuator Valve V-{701 + i}?",
                "a": bus,
                "aliases": [bus],
            }
        )
        nm = f"{810 + i * 4} nm"
        items.append(
            {
                "q": f"What optical wavelength is emitted by Diode Probe D-{801 + i}?",
                "a": nm,
                "aliases": [nm],
            }
        )
    return items


# ---------------------------------------------------------------------------
# Strict Post-'Answer:' CoT Extraction & Base Chain Verification
# ---------------------------------------------------------------------------
def extract_final_cot_answer(text: str) -> str:
    """Strictly extract ONLY text after the last 'Answer:' marker (zero scratchpad loophole)."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
    matches = list(re.finditer(r"answer\s*:\s*", cleaned, flags=re.IGNORECASE))
    if matches:
        tail = cleaned[matches[-1].end() :].strip()
        return tail.splitlines()[0].strip() if tail else ""
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def contains_answer(pred: str, golds: list[str]) -> float:
    p_norm = f" {normalize_answer(pred)} "
    for g in golds:
        gn = normalize_answer(g)
        if gn and f" {gn} " in p_norm:
            return 1.0
    return 0.0


def make_cot_qa_prompt(tok, question: str) -> str:
    msgs = [
        {
            "role": "system",
            "content": "Think in 1-2 short sentences using what you know, then end with 'Answer: <short answer>'.",
        },
        {"role": "user", "content": question.strip()},
    ]
    return apply_chat(tok, msgs)


def encode_raw_doc(tok, text: str, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, int]:
    eos = tok.eos_token or ""
    f_ids = tok(text.strip() + eos, add_special_tokens=False).input_ids
    inp = torch.tensor([f_ids], dtype=torch.long, device=device)
    lbl = inp.clone()
    lbl[:, : min(2, max(0, len(f_ids) - 1))] = -100
    return inp, lbl, max(2, len(f_ids) // 2)


def compute_surprise_weighted_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    base_nll: Optional[torch.Tensor] = None,
    floor_weight: float = 0.05,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Surprise-gated causal LM loss focusing raw-doc updates onto unknown factual tokens."""
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    valid = shift_labels != -100
    if not valid.any():
        return logits.sum() * 0.0, torch.zeros_like(shift_labels, dtype=torch.float32)
    per_tok = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=-100,
        reduction="none",
    ).view_as(shift_labels)
    ref = per_tok.detach() if base_nll is None else base_nll
    med = ref[valid].median()
    w = ((ref - med).clamp(min=0.0) + floor_weight) * valid.float()
    return (per_tok * w).sum() / w.sum().clamp(min=1e-6), per_tok.detach()


@torch.no_grad()
def prepare_verified_grounded_chains(
    model: nn.Module,
    tok,
    target_n: int = 30,
    bsz: int = 24,
) -> list[dict[str, Any]]:
    """Keep ONLY chains where base knows B->C (100%) and fails BOTH A->B (0%) and A->C (0%)."""
    cands = build_grounded_candidates()
    p_bc = batched_generate(model, tok, [make_qa_prompt(tok, x["q_bc"]) for x in cands], max_new_tokens=16, bsz=bsz)
    p_ab = batched_generate(model, tok, [make_qa_prompt(tok, x["q_ab"]) for x in cands], max_new_tokens=16, bsz=bsz)
    p_ac = batched_generate(model, tok, [make_qa_prompt(tok, x["q_ac"]) for x in cands], max_new_tokens=16, bsz=bsz)

    kept: list[dict[str, Any]] = []
    for x, r_bc, r_ab, r_ac in zip(cands, p_bc, p_ab, p_ac):
        ok_bc = contains_answer(r_bc, x["aliases_bc"]) == 1.0
        zero_ab = contains_answer(r_ab, x["aliases_ab"]) == 0.0
        zero_ac = contains_answer(r_ac, x["aliases_ac"]) == 0.0
        if ok_bc and zero_ab and zero_ac:
            kept.append(x)
            if len(kept) >= target_n:
                break
    print(
        f"Verified {len(kept)}/{len(cands)} grounded 2-hop chains (base B->C=100%, A->B=0%, A->C=0%)",
        flush=True,
    )
    if len(kept) < min(10, target_n):
        raise RuntimeError(f"Insufficient verified grounded chains: {len(kept)} < {target_n}")
    return kept


# ---------------------------------------------------------------------------
# Banded Multi-View Sleep-WONM Controller (Early-Mid Wake + Early-Mid Sleep)
# ---------------------------------------------------------------------------
@dataclass
class BandedSleepConfig(SleepWONMConfig):
    wake_band: tuple[float, float] = (0.15, 0.65)    # Early-mid L5..L23 on 36L Qwen3-4B (v1 60% 2-hop winner!)
    sleep_band: tuple[float, float] = (0.0, 0.67)    # Early-mid L0..L23 neocortical consolidation (L24-L35 frozen!)
    token_scope: str = "prompt"                      # 'prompt' | 'full'
    surprise_gate: bool = True                       # Surprise-gated raw-doc view loss


class BandedSleepWONMController(SleepWONMController):
    """
    Extends `SleepWONMController` cleanly (zero edits to `wonm_sleep_v2.py`) with:
      1. Early-mid layer-band Wake allocation (`wake_band`, prompt-only key capture)
         matching v1's 60.0% direct zero-CoT 2-hop configuration.
      2. Multi-view `learn_views_bundle()` folding `[doc_ab, q_ab]` into ONE shared
         write-once slot bundle with surprise-gated raw-doc loss + FP32 sparse-delta
         accumulation + low-VRAM post-accumulate-grad hooks (12 GB RTX 3060 safe!).
      3. Banded `sleep_svd_kl_banded()` that reverts 100% of Wake slots across ALL layers
         and installs SVD-seeded + KL-anchored low-rank neocortical adapters strictly inside
         `sleep_band` (`L0..L23`), leaving late pretrained `B->C` circuits (`L24..L35`)
         100% bitwise untouched!
    """

    def __init__(self, model: nn.Module, cfg: BandedSleepConfig):
        super().__init__(model, cfg)
        self.bcfg = cfg
        w_lo = int(round(cfg.wake_band[0] * self.n_layers))
        w_hi = max(w_lo + 1, int(round(cfg.wake_band[1] * self.n_layers)))
        self.wake_layers = list(range(max(0, w_lo), min(self.n_layers, w_hi)))

        s_lo = int(round(cfg.sleep_band[0] * self.n_layers))
        s_hi = max(s_lo + 1, int(round(cfg.sleep_band[1] * self.n_layers)))
        self.sleep_layers = list(range(max(0, s_lo), min(self.n_layers, s_hi)))

    def _select_slots_banded(self, cur_e2: torch.Tensor, top_k_override: Optional[int] = None) -> dict[int, torch.Tensor]:
        k_req = min(max(0, int(top_k_override if top_k_override is not None else self.cfg.top_k)), self.n_layers * self.d_ff)
        if k_req == 0:
            return {}

        stream_mean = (
            (self.stream_e2_sum / float(self.cycle_seen)) if self.cycle_seen > 0 else torch.zeros_like(self.bg_e2)
        )
        base_denom = self.bg_e2 + self.mem_e2 + self.cfg.beta_stream * stream_mean + self.cfg.gamma_floor * self.med_bg
        raw_scores = cur_e2 / base_denom

        locked = self.hub_shield | self.mem_shield | (self.usage_count >= self.cfg.c_max) | (cur_e2 <= 0.0)
        if self.cfg.min_act_rel > 0.0:
            dead_mask = cur_e2 < (self.cfg.min_act_rel * self.med_bg)
            live_avail = (~locked) & (~dead_mask)
            if int(live_avail[self.wake_layers].sum().item()) >= k_req:
                locked = locked | dead_mask

        by_layer: dict[int, list[int]] = {}
        act_layers = self.wake_layers
        n_act = len(act_layers)
        per_l = k_req // n_act
        rem = k_req - per_l * n_act

        if per_l == 0:
            peaks = []
            for li in act_layers:
                sc_l = raw_scores[li].masked_fill(locked[li], -1.0)
                v, ci = sc_l.max(dim=0)
                if float(v.item()) > 0.0:
                    peaks.append((float(v.item()), li, int(ci.item())))
            peaks.sort(key=lambda t: t[0], reverse=True)
            for _v, li, ci in peaks[:rem]:
                by_layer.setdefault(li, []).append(ci)
        else:
            for ia, li in enumerate(act_layers):
                k_l = per_l + (1 if ia < rem else 0)
                sc_l = raw_scores[li].masked_fill(locked[li], -1.0)
                vals, cols = torch.topk(sc_l, min(k_l, self.d_ff))
                chosen = [c for v, c in zip(vals.cpu().tolist(), cols.cpu().tolist()) if v > 0.0]
                if chosen:
                    by_layer[li] = chosen

        return {li: torch.tensor(cols, dtype=torch.long, device=self.device) for li, cols in by_layer.items()}

    def learn_views_bundle(
        self,
        views: list[tuple[torch.Tensor, torch.Tensor, int, int, bool]],
        dream_prompts: list[str],
        top_k_override: Optional[int] = None,
        steps_per_view: Optional[int] = None,
    ) -> dict[str, float]:
        """
        Multi-view Wake update: each element of `views` is `(input_ids, labels, prompt_start, prompt_end, is_raw)`.
        Averages prompt-scoped activation energy across views to claim ONE shared write-once slot bundle
        in `self.wake_layers`, optimizes via low-VRAM grad hooks + FP32 sparse-delta accumulation,
        and logs ONLY unlabeled `dream_prompts` for label-free Sleep 1.
        """
        if not views:
            return {"loss_before": 0.0, "loss_after": 0.0, "n_claimed": 0, "n_clipped": 0}

        was_training = self.model.training
        down_params = [m.weight for m in self.down_mods]
        fwd_hooks = []
        grad_hooks = []
        n_steps = int(steps_per_view if steps_per_view is not None else self.cfg.steps_per_example)

        try:
            for p in self.model.parameters():
                p.requires_grad_(False)

            # 1. Capture averaged prompt-scoped activation energy + base surprisal NLLs in eval() mode
            cur_e2_sum = torch.zeros((self.n_layers, self.d_ff), dtype=torch.float32, device=self.device)
            cur_tmp = torch.zeros((self.n_layers, self.d_ff), dtype=torch.float32, device=self.device)
            cap: dict[str, Optional[int]] = {"s0": 0, "e0": None}

            for li, mod in enumerate(self.down_mods):
                def mk_fwd(idx: int):
                    def fn(_m, inp, _out):
                        s0 = int(cap["s0"] or 0)
                        e0 = cap["e0"]
                        sl = inp[0][:, s0:e0, :] if e0 is not None else inp[0][:, s0:, :]
                        if sl.shape[1] == 0:
                            sl = inp[0][:, -1:, :]
                        cur_tmp[idx] = sl.detach().float().reshape(-1, self.d_ff).pow(2).mean(dim=0)
                    return fn
                fwd_hooks.append(mod.register_forward_hook(mk_fwd(li)))

            self.model.eval()
            base_nlls: list[Optional[torch.Tensor]] = []
            losses_before: list[float] = []
            with torch.no_grad():
                for inp, lbl, p_start, p_end, is_raw in views:
                    cur_tmp.zero_()
                    inp_d, lbl_d = inp.to(self.device), lbl.to(self.device)
                    s0 = 0 if is_raw else min(p_start, max(0, inp_d.shape[1] - 1))
                    e0 = (
                        max(s0 + 1, min(p_end, inp_d.shape[1]))
                        if (self.bcfg.token_scope == "prompt" and not is_raw)
                        else None
                    )
                    cap["s0"], cap["e0"] = s0, e0
                    if self.bcfg.surprise_gate and is_raw:
                        out = self.model(input_ids=inp_d, use_cache=False)
                        lv_t, nll_t = compute_surprise_weighted_loss(out.logits, lbl_d, base_nll=None)
                        base_nlls.append(nll_t)
                    else:
                        lv_t = self.model(input_ids=inp_d, labels=lbl_d, use_cache=False).loss
                        base_nlls.append(None)
                    cur_e2_sum += cur_tmp
                    losses_before.append(float(lv_t.item()))

            for h in fwd_hooks:
                h.remove()
            fwd_hooks.clear()

            if not any(math.isfinite(x) for x in losses_before):
                avg_b = sum(losses_before) / max(1, len(losses_before))
                return {"loss_before": avg_b, "loss_after": avg_b, "n_claimed": 0, "n_clipped": 0}

            cur_e2 = cur_e2_sum / float(len(views))
            by_layer = self._select_slots_banded(cur_e2, top_k_override=top_k_override)
            self.stream_e2_sum += cur_e2
            self.cycle_seen += 1
            self.total_seen += 1
            for dp in dream_prompts:
                self._cycle_prompts.append(dp)

            for li, cols in by_layer.items():
                self.usage_count[li, cols] += 1
                self.total_usage_ever[li, cols] += 1
                for c in cols.cpu().tolist():
                    self._cycle_touched_cols[li].add(c)

            if not by_layer:
                avg_b = sum(losses_before) / max(1, len(losses_before))
                return {"loss_before": avg_b, "loss_after": avg_b, "n_claimed": 0, "n_clipped": 0}

            # 2. Low-VRAM sparse gradient hooks + FP32 delta buffer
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
            for st in range(1, n_steps + 1):
                for (inp, lbl, _, _, is_raw), bnll in zip(views, base_nlls):
                    for gb in grad_bufs.values():
                        gb.zero_()
                    inp_d, lbl_d = inp.to(self.device), lbl.to(self.device)
                    if self.bcfg.surprise_gate and is_raw:
                        out = self.model(input_ids=inp_d, use_cache=False)
                        loss, _ = compute_surprise_weighted_loss(out.logits, lbl_d, base_nll=bnll)
                    else:
                        loss = self.model(input_ids=inp_d, labels=lbl_d, use_cache=False).loss
                    lv = float(loss.item())
                    if not math.isfinite(lv):
                        continue
                    if st > 1 and lv < self.cfg.stop_loss:
                        continue
                    loss.backward()
                    step_info = self._apply_sparse_step(down_params, by_layer, grad_bufs, orig_fp32, delta_fp32)
                    clipped_count += int(step_info["clipped"])

            self.model.eval()
            losses_after = []
            with torch.no_grad():
                for (inp, lbl, _, _, is_raw), bnll in zip(views, base_nlls):
                    inp_d, lbl_d = inp.to(self.device), lbl.to(self.device)
                    if self.bcfg.surprise_gate and is_raw:
                        out = self.model(input_ids=inp_d, use_cache=False)
                        lv_t, _ = compute_surprise_weighted_loss(out.logits, lbl_d, base_nll=bnll)
                    else:
                        lv_t = self.model(input_ids=inp_d, labels=lbl_d, use_cache=False).loss
                    losses_after.append(float(lv_t.item()))

            return {
                "loss_before": sum(losses_before) / max(1, len(losses_before)),
                "loss_after": sum(losses_after) / max(1, len(losses_after)),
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

    def sleep_svd_kl_banded(
        self,
        tok,
        wt_bg_ids: torch.Tensor,
        kl_anchors: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        seed: int = 42,
        bsz_bg: int = 2,
    ) -> dict[str, Any]:
        """
        Early-mid (`sleep_band`, e.g. `L0-L23`) SVD + KL-anchored Dream Self-Distillation:
          1. Self-generates unlabeled dreams from the woken teacher model (ZERO ground-truth labels!).
          2. Reverts `W_down` across ALL layers to cycle-start base (wiping 100% of Wake slots!).
          3. Installs SVD-seeded FP32 low-rank adapters ONLY on `self.sleep_layers` (`L0-L23`),
             leaving late pretrained `B->C` layers (`L24-L35`) 100% bitwise untouched!
          4. Optimizes with `L_dream + lambda_kl * KL_topK(K=64)`, merges in-place, unwraps,
             recalibrates `bg_e2`, and resets `usage_count = 0` & `stream_e2_sum = 0`.
        """
        t0 = time.time()
        cycle_idx = len(self.sleep_events) + 1
        was_training = self.model.training
        rng = random.Random(seed + 1000 * cycle_idx)
        sleep_set = set(self.sleep_layers)

        cur_prompts = list(dict.fromkeys(self._cycle_prompts))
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

        for p in self.model.parameters():
            p.requires_grad_(False)

        svd_energies: list[float] = []
        wrapped_records: list[tuple[nn.Module, str, _LowRankLinearAdapter]] = []
        trainable_params: list[nn.Parameter] = []
        torch.manual_seed(seed + 1000 * cycle_idx)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed + 1000 * cycle_idx)

        dream_loss_first: Optional[float] = None
        dream_loss_last = 0.0
        kl_loss_last = 0.0
        n_opt_steps = 0

        try:
            with torch.no_grad():
                for li, layer in enumerate(self.layers):
                    mlp = getattr(layer, "mlp", None) or getattr(layer, "feed_forward", None)
                    gate_m, up_m, down_m = get_mlp_projections(layer)
                    w0_cpu = self._cycle_start_down_cpu[li]

                    init_B: Optional[torch.Tensor] = None
                    init_A: Optional[torch.Tensor] = None
                    touched = sorted(self._cycle_touched_cols[li])
                    if li in sleep_set and touched:
                        cols_t = torch.tensor(touched, dtype=torch.long)
                        w_cur = down_m.weight.data[:, cols_t.to(self.device)].float()
                        w_prev = w0_cpu[:, cols_t].to(device=self.device, dtype=torch.float32)
                        delta_cols = w_cur - w_prev
                        r_eff = min(self.cfg.sleep_rank, delta_cols.shape[0], delta_cols.shape[1])
                        if r_eff > 0 and float(delta_cols.pow(2).sum().item()) > 1e-12:
                            U, S, Vh = torch.linalg.svd(delta_cols, full_matrices=False)
                            tot_e = float(S.pow(2).sum().item())
                            kept_e = float(S[:r_eff].pow(2).sum().item())
                            svd_energies.append(kept_e / max(1e-12, tot_e))
                            s_sqrt = S[:r_eff].clamp(min=0.0).sqrt()
                            init_B = U[:, :r_eff] * s_sqrt.unsqueeze(0)
                            init_A = torch.zeros((r_eff, self.d_ff), device=self.device, dtype=torch.float32)
                            init_A[:, cols_t.to(self.device)] = s_sqrt.unsqueeze(1) * Vh[:r_eff, :]

                    # ALWAYS revert W_down across ALL layers so 100% of Wake slots are cleared!
                    down_m.weight.data.copy_(w0_cpu.to(device=self.device, dtype=down_m.weight.dtype))

                    if li not in sleep_set:
                        continue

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

            if dream_pairs and trainable_params and self.cfg.sleep_epochs > 0:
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
                            inp_d, lbl_d = inp_cpu.to(self.device), lbl_cpu.to(self.device)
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

                        if kl_anchors and self.cfg.lambda_kl > 0.0:
                            anc_ids, anc_idx, anc_lp = kl_anchors[anchor_idx % len(kl_anchors)]
                            anchor_idx += 1
                            anc_ids_d = anc_ids.to(self.device)
                            anc_idx_d = anc_idx.to(self.device)
                            anc_lp_d = anc_lp.to(self.device)
                            stu_logits = self.model(input_ids=anc_ids_d, use_cache=False).logits[:, :-1, :].float()
                            stu_logp = F.log_softmax(stu_logits, dim=-1).gather(-1, anc_idx_d)
                            kl_val = (anc_lp_d.exp() * (anc_lp_d - stu_logp)).sum(dim=-1).clamp(min=0.0).mean()
                            kv = float(kl_val.item())
                            if math.isfinite(kv):
                                (self.cfg.lambda_kl * kl_val).backward()
                                kl_loss_last = kv

                        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                        opt.step()
                        n_opt_steps += 1
                del opt
        finally:
            with torch.no_grad():
                for mlp, attr, ad in wrapped_records:
                    base_lin = ad.merge_into_base()
                    setattr(mlp, attr, base_lin)
            wrapped_records.clear()
            trainable_params.clear()
            self.down_mods = [get_mlp_projections(l)[2] for l in self.layers]
            for p in self.model.parameters():
                p.requires_grad_(False)
                p.grad = None
            self.model.train(was_training)
            gc.collect()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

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
            "kind": "svd_kl_banded",
            "sleep_layers": [self.sleep_layers[0], self.sleep_layers[-1]],
            "n_sleep_layers": len(self.sleep_layers),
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
# Comprehensive 3-Checkpoint Evaluator (Pre-Sleep, Post-Sleep, Post-Cycle-2)
# ---------------------------------------------------------------------------
@torch.no_grad()
def eval_grounded_2hop(
    model: nn.Module,
    tok,
    chains: list[dict[str, Any]],
    c1_dist_eval: list[dict[str, Any]],
    c2_facts_eval: list[dict[str, Any]],
    mmlu_items: list[dict[str, Any]],
    wt_val_ids: torch.Tensor,
    base_lp_cache: list[torch.Tensor],
    eval_bsz: int = 24,
) -> dict[str, Any]:
    # 1. Bridge A -> B (exact & unseen paraphrase)
    ab_preds = batched_generate(model, tok, [make_qa_prompt(tok, c["q_ab"]) for c in chains], max_new_tokens=16, bsz=eval_bsz)
    abp_preds = batched_generate(model, tok, [make_qa_prompt(tok, c["q_ab_para"]) for c in chains], max_new_tokens=16, bsz=eval_bsz)
    ab_exact = round(100.0 * float(np.mean([contains_answer(p, c["aliases_ab"]) for p, c in zip(ab_preds, chains)])), 2)
    ab_f1 = round(100.0 * float(np.mean([token_f1(p, c["aliases_ab"])[0] for p, c in zip(ab_preds, chains)])), 2)
    ab_para = round(100.0 * float(np.mean([contains_answer(p, c["aliases_ab"]) for p, c in zip(abp_preds, chains)])), 2)

    # 2. Grounded Pretrained Hop-2 B -> C retention
    bc_preds = batched_generate(model, tok, [make_qa_prompt(tok, c["q_bc"]) for c in chains], max_new_tokens=16, bsz=eval_bsz)
    bc_ret = round(100.0 * float(np.mean([contains_answer(p, c["aliases_bc"]) for p, c in zip(bc_preds, chains)])), 2)

    # 3. Direct Zero-CoT 2-Hop A -> C
    ac_preds = batched_generate(model, tok, [make_qa_prompt(tok, c["q_ac"]) for c in chains], max_new_tokens=16, bsz=eval_bsz)
    ac_dir_cont, ac_dir_f1s, ac_bridge_leaks = [], [], []
    sample_ac_direct: list[dict[str, Any]] = []
    for idx, (c, p) in enumerate(zip(chains, ac_preds)):
        ac_dir_cont.append(contains_answer(p, c["aliases_ac"]))
        ac_dir_f1s.append(token_f1(p, c["aliases_ac"])[0])
        ac_bridge_leaks.append(contains_answer(p, c["aliases_ab"]))
        if idx < 6:
            sample_ac_direct.append({"org": c["org"], "city_b": c["city"], "gold_c": c["country"], "pred": p})

    # 4. Strict post-'Answer:' CoT 2-Hop A -> C
    cot_preds = batched_generate(model, tok, [make_cot_qa_prompt(tok, c["q_ac"]) for c in chains], max_new_tokens=80, bsz=eval_bsz)
    ac_cot_cont, ac_cot_f1s = [], []
    sample_ac_cot: list[dict[str, Any]] = []
    for idx, (c, p) in enumerate(zip(chains, cot_preds)):
        ext = extract_final_cot_answer(p)
        ac_cot_cont.append(contains_answer(ext, c["aliases_ac"]))
        ac_cot_f1s.append(token_f1(ext, c["aliases_ac"])[0])
        if idx < 6:
            sample_ac_cot.append({"org": c["org"], "gold_c": c["country"], "extracted": ext, "raw": p})

    # 5. Cycle-1 Distractors + Cycle-2 New Facts + MMLU-285 + exact WikiText PPL & KL
    c1_dist_f1 = eval_qa_list(model, tok, c1_dist_eval, q_key="q", bsz=eval_bsz)["f1"] if c1_dist_eval else 0.0
    c2_new_f1 = eval_qa_list(model, tok, c2_facts_eval, q_key="q", bsz=eval_bsz)["f1"] if c2_facts_eval else 0.0
    mmlu_acc = eval_mmlu(model, tok, mmlu_items, bsz=8) if mmlu_items else 0.0
    wt_ppl, wt_kl = eval_wt_ppl_and_kl(model, wt_val_ids, base_lp_cache, bsz=2)

    return {
        "ab_exact_pct": ab_exact,
        "ab_f1": ab_f1,
        "ab_para_pct": ab_para,
        "bc_grounded_pct": bc_ret,
        "ac_direct_pct": round(100.0 * float(np.mean(ac_dir_cont)), 2),
        "ac_direct_f1": round(100.0 * float(np.mean(ac_dir_f1s)), 2),
        "ac_direct_bridge_leak_pct": round(100.0 * float(np.mean(ac_bridge_leaks)), 2),
        "ac_cot_pct": round(100.0 * float(np.mean(ac_cot_cont)), 2),
        "ac_cot_f1": round(100.0 * float(np.mean(ac_cot_f1s)), 2),
        "c1_dist_f1": c1_dist_f1,
        "c2_new_f1": c2_new_f1,
        "mmlu_285_pct": mmlu_acc,
        "wt_ppl": wt_ppl,
        "wt_kl": wt_kl,
        "sample_ac_direct": sample_ac_direct,
        "sample_ac_cot": sample_ac_cot,
    }


def run_lora_cycle_views(
    model: nn.Module,
    tok,
    view_pairs: list[tuple[torch.Tensor, torch.Tensor]],
    lr: float = 1.5e-4,
    bsz: int = 8,
    epochs: int = 8,
    stop_loss: float = 0.02,
    seed: int = 42,
) -> nn.Module:
    """Seeded mini-batch PEFT LoRA with clean hook cleanup (12 GB VRAM safe)."""
    from peft import LoraConfig, get_peft_model

    device = next(model.parameters()).device
    was_training = model.training
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    lcfg = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    pm = get_peft_model(model, lcfg)
    if hasattr(pm, "enable_input_require_grads"):
        pm.enable_input_require_grads()
    if hasattr(pm, "gradient_checkpointing_enable"):
        try:
            pm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except Exception:
            pass

    tr_params = [p for p in pm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(tr_params, lr=lr, weight_decay=0.0)
    pm.train()
    try:
        for start in range(0, len(view_pairs), bsz):
            chunk = view_pairs[start : start + bsz]
            for ep in range(epochs):
                opt.zero_grad(set_to_none=True)
                avg_l = 0.0
                for inp_c, lbl_c in chunk:
                    loss = pm(input_ids=inp_c.to(device), labels=lbl_c.to(device), use_cache=False).loss / float(len(chunk))
                    lv = float(loss.item())
                    if not math.isfinite(lv):
                        avg_l = float("nan")
                        break
                    avg_l += lv
                    loss.backward()
                if not math.isfinite(avg_l):
                    break
                torch.nn.utils.clip_grad_norm_(tr_params, 1.0)
                opt.step()
                if ep > 0 and avg_l < stop_loss:
                    break
        if hasattr(pm, "gradient_checkpointing_disable"):
            try:
                pm.gradient_checkpointing_disable()
            except Exception:
                pass
        if hasattr(pm, "disable_input_require_grads"):
            try:
                pm.disable_input_require_grads()
            except Exception:
                pass
        merged = pm.merge_and_unload()
        if hasattr(merged, "disable_input_require_grads"):
            try:
                merged.disable_input_require_grads()
            except Exception:
                pass
        for p in merged.parameters():
            p.requires_grad_(False)
            p.grad = None
        merged.train(was_training)
    finally:
        del opt
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return merged


# ---------------------------------------------------------------------------
# Fast CPU Self-Test (--self-test): Zero Contamination + Banded Sleep + Undo
# ---------------------------------------------------------------------------
def self_test_benchmark() -> int:
    t0 = time.perf_counter()
    print("=== WONM v2 Pillar 4 Self-Test: Grounded Cross-Sleep 2-Hop Composition ===")

    # 1. Zero-contamination, stem-disjointness across A/B/C, Cycle-1 distractors, and Cycle-2 facts
    cands = build_grounded_candidates()
    c1_dist = build_disjoint_cycle1_distractors()
    c2_facts = build_disjoint_cycle2_facts()
    assert len(cands) == 36 and len(c1_dist) == 100 and len(c2_facts) == 100

    orgs = {c["org"].lower() for c in cands}
    cities = {c["city"].lower() for c in cands}
    assert len(orgs) == 36 and len(cities) == 36 and not (orgs & cities)

    # Verify ZERO Country C leakage into Cycle 1 training texts (doc_ab, q_ab, q_ab_para, dream_doc_prompt)
    for c in cands:
        for alias in c["aliases_ac"]:
            al = alias.lower()
            assert al not in c["doc_ab"].lower(), f"Country leaked into doc_ab: {c}"
            assert al not in c["q_ab"].lower(), f"Country leaked into q_ab: {c}"
            assert al not in c["q_ab_para"].lower(), f"Country leaked into q_ab_para: {c}"
            assert al not in c["dream_doc_prompt"].lower(), f"Country leaked into dream prompt: {c}"

    # Verify ZERO stem collisions with Cycle-1 distractors or Cycle-2 facts
    abc_words = set()
    for c in cands:
        abc_words.update(normalize_answer(c["org"]).split())
        abc_words.update(normalize_answer(c["city"]).split())
        abc_words.update(normalize_answer(c["country"]).split())
    for group_name, grp in (("cycle1_dist", c1_dist), ("cycle2_facts", c2_facts)):
        for d in grp:
            dw = set(normalize_answer(d["q"]).split()) | set(normalize_answer(d["a"]).split())
            ov = {w for w in (abc_words & dw) if len(w) >= 4}
            assert not ov, f"Stem collision in {group_name}: {ov} ({d})"
    assert not ({d["q"] for d in c1_dist} & {d["q"] for d in c2_facts})
    print("  [PASS 1/4] Zero-contamination (36 grounded candidates + 100 C1 dist + 100 C2 facts, 0 collisions) verified")

    # 2. Strict post-'Answer:' CoT extractor check
    bad_cot = "Kyoto is in Japan, wait no maybe Germany. Answer: Germany"
    assert extract_final_cot_answer(bad_cot) == "Germany"
    assert contains_answer(extract_final_cot_answer(bad_cot), ["Japan"]) == 0.0
    good_cot = "<think>Check.</think>Kestrel Bio is headquartered in Kyoto, which is in Japan. Answer: Japan"
    assert extract_final_cot_answer(good_cot) == "Japan"
    assert contains_answer(extract_final_cot_answer(good_cot), ["Japan"]) == 1.0
    print("  [PASS 2/4] Strict post-'Answer:' CoT extractor verified (0 false positives)")

    # 3. CPU smoke of BandedSleepWONMController across all 3 checkpoints (pre_sleep, post_sleep, post_cycle2)
    #    PLUS proof that late layers outside sleep_band stay 100% bitwise untouched during Wake 1 AND Sleep 1!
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
            return "".join(chars[:10]) or "A"

        def __call__(
            self, text, return_tensors=None, padding=False, truncation=False, max_length=256, add_special_tokens=False
        ):
            if isinstance(text, str):
                ids = self._enc_one(text)[:max_length]
                if return_tensors == "pt":
                    return {"input_ids": torch.tensor([ids], dtype=torch.long)}
                return types.SimpleNamespace(input_ids=ids)
            seqs = [self._enc_one(t)[:max_length] for t in text]
            mlen = max(len(s) for s in seqs)
            padded = [
                ([self.pad_token_id] * (mlen - len(s)) + s) if self.padding_side == "left" else (s + [self.pad_token_id] * (mlen - len(s)))
                for s in seqs
            ]
            return {"input_ids": torch.tensor(padded, dtype=torch.long)}

    class _TinyAttn(nn.Module):
        def __init__(self, d: int):
            super().__init__()
            self.q_proj = nn.Linear(d, d, bias=False)
            self.k_proj = nn.Linear(d, d, bias=False)
            self.v_proj = nn.Linear(d, d, bias=False)
            self.o_proj = nn.Linear(d, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
            y = F.scaled_dot_product_attention(q.unsqueeze(1), k.unsqueeze(1), v.unsqueeze(1), is_causal=True).squeeze(1)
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
        def __init__(self, d: int = 24, d_ff: int = 48, n_layers: int = 6):
            super().__init__()
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(vocab, d)
            self.model.layers = nn.ModuleList([_TinyLayer(d, d_ff) for _ in range(n_layers)])
            self.lm_head = nn.Linear(d, vocab, bias=False)

        def forward(self, input_ids: torch.Tensor, labels: Optional[torch.Tensor] = None, use_cache: bool = False):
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

    # 6 layers: wake_band=(0.15, 0.65) -> L1..L3; sleep_band=(0.0, 0.67) -> L0..L3; late L4..L5 untouched!
    model = _TinyLM(d=24, d_ff=48, n_layers=6).to(torch.bfloat16)
    tok = _StubTok()
    snap = snapshot_state(model)
    wt_bg = torch.randint(2, vocab - 2, (4, 16))
    wt_val = torch.randint(2, vocab - 2, (4, 16))
    init_bg = measure_bg_energy(model, wt_bg, bsz=2)
    base_lp = cache_base_wt_logprobs(model, wt_val, kl_chunks=4, bsz=2)
    kl_anc = cache_topk_anchor_logprobs(model, wt_bg, top_k_vocab=16)
    mmlu_tiny = [{"subject": "s", "question": "Q", "choices": ["a", "b", "c", "d"], "answer": 0}]

    chains_s = cands[:2]
    d1_s = c1_dist[:2]
    d2_s = c2_facts[:2]

    cfg = BandedSleepConfig(
        mode="v2_sleep_svd_kl",
        top_k=9,
        step_scale=0.35,
        max_lr=0.80,
        per_layer_norm=True,
        steps_per_example=2,
        stop_loss=0.02,
        c_max=1,
        alloc_policy="per_layer",
        scale_by_weight_rms=True,
        wake_band=(0.15, 0.65),
        sleep_band=(0.0, 0.67),
        token_scope="prompt",
        surprise_gate=True,
        sleep_rank=4,
        sleep_epochs=1,
        sleep_bsz=2,
        sleep_lr=2e-4,
        lambda_kl=5.0,
        dream_max_new_tokens=4,
    )
    ctrl = BandedSleepWONMController(model, cfg)
    ctrl.set_background_energy(init_bg)
    assert ctrl.wake_layers == [1, 2, 3] and ctrl.sleep_layers == [0, 1, 2, 3]
    p_prefix = compute_prompt_prefix_len(tok)

    # Cycle 1: 2 chains (2-view bundle each) + 2 distractors
    for c in chains_s:
        d_inp, d_lbl, d_end = encode_raw_doc(tok, c["doc_ab"], device=ctrl.device)
        q_inp, q_lbl, q_end = encode_qa_pair(tok, c["q_ab"], c["a_ab"], device=ctrl.device)
        ctrl.learn_views_bundle(
            [(d_inp, d_lbl, 0, d_end, True), (q_inp, q_lbl, p_prefix, q_end, False)],
            dream_prompts=[make_qa_prompt(tok, c["q_ab"]), make_qa_prompt(tok, c["q_ab_para"])],
            top_k_override=9,
        )
    for d in d1_s:
        q_inp, q_lbl, q_end = encode_qa_pair(tok, d["q"], d["a"], device=ctrl.device)
        ctrl.learn_views_bundle([(q_inp, q_lbl, p_prefix, q_end, False)], dream_prompts=[make_qa_prompt(tok, d["q"])], top_k_override=6)

    ev_pre = eval_grounded_2hop(model, tok, chains_s, d1_s, d2_s, mmlu_tiny, wt_val, base_lp, eval_bsz=4)
    assert math.isfinite(ev_pre["wt_kl"]) and int((ctrl.usage_count > 0).sum().item()) == 2 * 9 + 2 * 6
    # Verify late layers L4, L5 stayed 100% bitwise untouched during Wake 1!
    for li in (4, 5):
        for k_sub in ("mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"):
            full_k = f"model.layers.{li}.{k_sub}"
            assert torch.equal(model.state_dict()[full_k], snap[full_k]), f"Late layer mutated in Wake 1: {full_k}"

    # Sleep 1 (early-mid L0..L3 ONLY; wipes ALL Wake slots!)
    sev = ctrl.sleep_svd_kl_banded(tok, wt_bg, kl_anc, seed=42, bsz_bg=2)
    assert sev["n_dreams"] > 0 and sev["n_opt_steps"] > 0 and int((ctrl.usage_count > 0).sum().item()) == 0
    for li in (4, 5):
        for k_sub in ("mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"):
            full_k = f"model.layers.{li}.{k_sub}"
            assert torch.equal(model.state_dict()[full_k], snap[full_k]), f"Late layer mutated in Sleep 1: {full_k}"
    ev_post_s = eval_grounded_2hop(model, tok, chains_s, d1_s, d2_s, mmlu_tiny, wt_val, base_lp, eval_bsz=4)

    # Cycle 2: +2 fresh facts into freshly wiped Wake slots!
    for d in d2_s:
        q_inp, q_lbl, q_end = encode_qa_pair(tok, d["q"], d["a"], device=ctrl.device)
        ctrl.learn_views_bundle([(q_inp, q_lbl, p_prefix, q_end, False)], dream_prompts=[], top_k_override=6)
    assert int((ctrl.usage_count > 0).sum().item()) == 2 * 6
    ev_post_c2 = eval_grounded_2hop(model, tok, chains_s, d1_s, d2_s, mmlu_tiny, wt_val, base_lp, eval_bsz=4)
    for mod in model.modules():
        assert not isinstance(mod, _LowRankLinearAdapter)
    print("  [PASS 3/4] Banded Wake1 -> Sleep1 (L0-L3, late L4-L5 bitwise frozen, 100% Wake wipe) -> Wake2 CPU smoke verified")

    # 4. Exact bitwise restore + JSON serialization
    restore_state(model, snap)
    for k, p in model.state_dict().items():
        assert torch.equal(p, snap[k]), f"Restore mismatch on {k}"
    _ppl_u, kl_u = eval_wt_ppl_and_kl(model, wt_val, base_lp, bsz=2)
    assert kl_u < 1e-3
    with tempfile.TemporaryDirectory() as tmpd:
        out_p = Path(tmpd) / "grounded_smoke.json"
        with open(out_p, "w") as f:
            json.dump({"pre_sleep": ev_pre, "post_sleep": ev_post_s, "post_cycle2": ev_post_c2, "sleep": sev}, f, indent=2)
        assert json.loads(out_p.read_text())["sleep"]["n_sleep_layers"] == 4
    print(f"  [PASS 4/4] Exact bitwise restore (torch.equal=True, base_self_KL={kl_u:.5f}) & JSON verified")
    print(f"=== SELF-TEST PASS in {time.perf_counter() - t0:.2f}s ===")
    return 0


# ---------------------------------------------------------------------------
# Full GPU Runner (3 Checkpoints: Pre-Sleep, Post-Sleep, Post-Cycle-2)
# ---------------------------------------------------------------------------
def _parse_band(spec: str) -> tuple[float, float]:
    lo, hi = [float(x.strip()) for x in spec.split(",")]
    return (lo, hi)


def main() -> int:
    ap = argparse.ArgumentParser(description="WONM v2 Pillar 4: Grounded Cross-Sleep Latent 2-Hop Composition")
    ap.add_argument("--self-test", action="store_true", help="Run zero-contamination & banded Wake/Sleep CPU smoke")
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--workdir", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--methods", default="v2_sleep_svd_kl,v1_wonm_no_sleep,lora_mb8")
    ap.add_argument("--n-chains", type=int, default=30)
    ap.add_argument("--chain-k", type=int, default=512, help="Write-once slots per A->B multi-view chain bundle")
    ap.add_argument("--dist-k", type=int, default=256, help="Write-once slots per distractor / Cycle-2 fact")
    ap.add_argument("--wake-band", default="0.15,0.65", help="Fractional Wake layer band (0.15,0.65 = L5..L23 on 36L)")
    ap.add_argument("--sleep-band", default="0.0,0.67", help="Fractional Sleep neocortical band (0.0,0.67 = L0..L23)")
    ap.add_argument("--step-scale", type=float, default=0.40)
    ap.add_argument("--max-lr", type=float, default=1.0)
    ap.add_argument("--steps-per-view", type=int, default=4)
    ap.add_argument("--stop-loss", type=float, default=0.02)
    ap.add_argument("--sleep-rank", type=int, default=32)
    ap.add_argument("--sleep-epochs", type=int, default=5)
    ap.add_argument("--sleep-bsz", type=int, default=4)
    ap.add_argument("--sleep-lr", type=float, default=1e-4)
    ap.add_argument("--lambda-kl", type=float, default=5.0)
    ap.add_argument("--lora-lr", type=float, default=1.5e-4)
    ap.add_argument("--lora-bsz", type=int, default=8)
    ap.add_argument("--lora-epochs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="", help="Optional explicit JSON output path")
    args = ap.parse_args()

    if args.self_test:
        return self_test_benchmark()

    from transformers import AutoTokenizer

    wake_band = _parse_band(args.wake_band)
    sleep_band = _parse_band(args.sleep_band)
    tag = args.model.replace("/", "_").lower()
    res_dir = Path(args.workdir) / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    bg_path = res_dir / f"bg_sleep_{tag}.pt"
    out_path = Path(args.out) if args.out else res_dir / f"wonm_sleep_2hop_grounded_v2_{tag}.json"

    print(
        f"Loading {args.model} for Grounded Cross-Sleep 2-Hop Composition "
        f"(wake_band={wake_band}, sleep_band={sleep_band}, lambda_kl={args.lambda_kl})...",
        flush=True,
    )
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = load_causal_lm(args.model, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    device = next(model.parameters()).device

    chains = prepare_verified_grounded_chains(model, tok, target_n=args.n_chains, bsz=24)
    c1_dist = build_disjoint_cycle1_distractors()
    c2_facts = build_disjoint_cycle2_facts()
    c1_dist_eval = c1_dist[:50]
    c2_facts_eval = c2_facts[:50]

    wt_bg_ids = load_wt_chunks(tok, split="train[:4000]", n_chunks=64, seqlen=128)
    wt_val_ids = load_wt_chunks(tok, split="validation", n_chunks=32, seqlen=128)
    if bg_path.exists():
        init_bg_e2 = torch.load(bg_path, map_location="cpu", weights_only=True)["bg_e2"]
    else:
        init_bg_e2 = measure_bg_energy(model, wt_bg_ids, bsz=2)
        torch.save({"bg_e2": init_bg_e2}, bg_path)

    mmlu_items = load_stratified_mmlu(per_subject=5)
    base_lp_cache = cache_base_wt_logprobs(model, wt_val_ids, kl_chunks=12, bsz=2)
    kl_anchors = cache_topk_anchor_logprobs(model, wt_bg_ids[:16], top_k_vocab=64)
    snap = snapshot_state(model)
    p_prefix = compute_prompt_prefix_len(tok)

    # Build deterministic Cycle 1 & Cycle 2 schedules (fairly identical data across ALL 3 arms!)
    c1_entries: list[tuple[str, dict[str, Any]]] = [("chain", c) for c in chains] + [("dist", d) for d in c1_dist]
    random.Random(args.seed).shuffle(c1_entries)
    c2_entries: list[dict[str, Any]] = list(c2_facts)
    random.Random(args.seed + 1).shuffle(c2_entries)

    base_ev = eval_grounded_2hop(model, tok, chains, c1_dist_eval, c2_facts_eval, mmlu_items, wt_val_ids, base_lp_cache)
    print(
        f"[BASE] A->B={base_ev['ab_exact_pct']}% (Para={base_ev['ab_para_pct']}%) | "
        f"B->C={base_ev['bc_grounded_pct']}% | Direct A->C={base_ev['ac_direct_pct']}% | "
        f"CoT A->C={base_ev['ac_cot_pct']}% | MMLU={base_ev['mmlu_285_pct']}% | KL={base_ev['wt_kl']:.5f}",
        flush=True,
    )

    results: dict[str, Any] = {
        "model": args.model,
        "version": "wonm_sleep_2hop_grounded_v2",
        "n_verified_chains": len(chains),
        "n_cycle1_distractors": len(c1_dist),
        "n_cycle2_facts": len(c2_facts),
        "config": {
            "chain_k": args.chain_k,
            "dist_k": args.dist_k,
            "wake_band": list(wake_band),
            "sleep_band": list(sleep_band),
            "step_scale": args.step_scale,
            "max_lr": args.max_lr,
            "steps_per_view": args.steps_per_view,
            "stop_loss": args.stop_loss,
            "sleep_rank": args.sleep_rank,
            "sleep_epochs": args.sleep_epochs,
            "sleep_bsz": args.sleep_bsz,
            "sleep_lr": args.sleep_lr,
            "lambda_kl": args.lambda_kl,
            "lora_lr": args.lora_lr,
            "lora_bsz": args.lora_bsz,
            "lora_epochs": args.lora_epochs,
            "seed": args.seed,
        },
        "base": base_ev,
        "arms": {},
    }

    def persist() -> None:
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)

    persist()

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    for arm in methods:
        restore_state(model, snap)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        print(f"\n==================== ARM: {arm} ====================", flush=True)

        if arm in ("v2_sleep_svd_kl", "v1_wonm_no_sleep"):
            bcfg = BandedSleepConfig(
                mode="v2_sleep_svd_kl" if arm == "v2_sleep_svd_kl" else "v1_hard_c1",
                top_k=args.chain_k,
                step_scale=args.step_scale,
                max_lr=args.max_lr,
                per_layer_norm=True,
                steps_per_example=args.steps_per_view,
                stop_loss=args.stop_loss,
                c_max=1,
                bg_protect_quantile=0.85,
                alloc_policy="per_layer",
                scale_by_weight_rms=True,
                wake_band=wake_band,
                sleep_band=sleep_band,
                token_scope="prompt",
                surprise_gate=True,
                sleep_rank=args.sleep_rank,
                sleep_epochs=args.sleep_epochs,
                sleep_bsz=args.sleep_bsz,
                sleep_lr=args.sleep_lr,
                lambda_kl=args.lambda_kl,
            )
            ctrl = BandedSleepWONMController(model, bcfg)
            ctrl.set_background_energy(init_bg_e2)

            # Wake Cycle 1: 30 A->B multi-view bundles + 100 distractors
            for kind, obj in c1_entries:
                if kind == "chain":
                    d_inp, d_lbl, d_end = encode_raw_doc(tok, obj["doc_ab"], device=device)
                    q_inp, q_lbl, q_end = encode_qa_pair(tok, obj["q_ab"], obj["a_ab"], device=device)
                    ctrl.learn_views_bundle(
                        [(d_inp, d_lbl, 0, d_end, True), (q_inp, q_lbl, p_prefix, q_end, False)],
                        dream_prompts=[
                            make_qa_prompt(tok, obj["q_ab"]),
                            make_qa_prompt(tok, obj["q_ab_para"]),
                            make_qa_prompt(tok, obj["dream_doc_prompt"]),
                        ],
                        top_k_override=args.chain_k,
                        steps_per_view=args.steps_per_view,
                    )
                else:
                    q_inp, q_lbl, q_end = encode_qa_pair(tok, obj["q"], obj["a"], device=device)
                    ctrl.learn_views_bundle(
                        [(q_inp, q_lbl, p_prefix, q_end, False)],
                        dream_prompts=[make_qa_prompt(tok, obj["q"])],
                        top_k_override=args.dist_k,
                        steps_per_view=args.steps_per_view,
                    )

            # Checkpoint 1: Pre-Sleep
            ev_pre = eval_grounded_2hop(model, tok, chains, c1_dist_eval, c2_facts_eval, mmlu_items, wt_val_ids, base_lp_cache)
            slots_pre = int((ctrl.usage_count > 0).sum().item())
            print(
                f"  [{arm} PRE-SLEEP ] A->B={ev_pre['ab_exact_pct']:5.1f}% (Para={ev_pre['ab_para_pct']:5.1f}%) | "
                f"Direct A->C={ev_pre['ac_direct_pct']:5.1f}% (B_leak={ev_pre['ac_direct_bridge_leak_pct']:4.1f}%) | "
                f"CoT A->C={ev_pre['ac_cot_pct']:5.1f}% | B->C={ev_pre['bc_grounded_pct']:5.1f}% | "
                f"C1_Dist={ev_pre['c1_dist_f1']:5.1f}% | MMLU={ev_pre['mmlu_285_pct']:5.1f}% | KL={ev_pre['wt_kl']:.5f} | slots={slots_pre:,}",
                flush=True,
            )

            # Sleep 1 (ONLY for v2_sleep_svd_kl)
            sleep_ev = None
            ev_post_sleep = None
            if arm == "v2_sleep_svd_kl":
                sleep_ev = ctrl.sleep_svd_kl_banded(tok, wt_bg_ids, kl_anchors, seed=args.seed, bsz_bg=2)
                ev_post_sleep = eval_grounded_2hop(model, tok, chains, c1_dist_eval, c2_facts_eval, mmlu_items, wt_val_ids, base_lp_cache)
                print(
                    f"  [{arm} POST-SLEEP] A->B={ev_post_sleep['ab_exact_pct']:5.1f}% (Para={ev_post_sleep['ab_para_pct']:5.1f}%) | "
                    f"Direct A->C={ev_post_sleep['ac_direct_pct']:5.1f}% (B_leak={ev_post_sleep['ac_direct_bridge_leak_pct']:4.1f}%) | "
                    f"CoT A->C={ev_post_sleep['ac_cot_pct']:5.1f}% | B->C={ev_post_sleep['bc_grounded_pct']:5.1f}% | "
                    f"C1_Dist={ev_post_sleep['c1_dist_f1']:5.1f}% | MMLU={ev_post_sleep['mmlu_285_pct']:5.1f}% | "
                    f"KL={ev_post_sleep['wt_kl']:.5f} | wake_slots={int((ctrl.usage_count > 0).sum().item())} (100% wiped!)",
                    flush=True,
                )

            # Wake Cycle 2: +100 brand-new facts into fresh Wake slots
            for obj in c2_entries:
                q_inp, q_lbl, q_end = encode_qa_pair(tok, obj["q"], obj["a"], device=device)
                ctrl.learn_views_bundle(
                    [(q_inp, q_lbl, p_prefix, q_end, False)],
                    dream_prompts=[],
                    top_k_override=args.dist_k,
                    steps_per_view=args.steps_per_view,
                )

            # Checkpoint 3: Post-Cycle-2
            ev_post_c2 = eval_grounded_2hop(model, tok, chains, c1_dist_eval, c2_facts_eval, mmlu_items, wt_val_ids, base_lp_cache)
            slots_c2 = int((ctrl.usage_count > 0).sum().item())
            peak_gb = round(float(torch.cuda.max_memory_allocated() / 1e9), 2)
            print(
                f"  [{arm} POST-CYC2 ] A->B={ev_post_c2['ab_exact_pct']:5.1f}% (Para={ev_post_c2['ab_para_pct']:5.1f}%) | "
                f"Direct A->C={ev_post_c2['ac_direct_pct']:5.1f}% (B_leak={ev_post_c2['ac_direct_bridge_leak_pct']:4.1f}%) | "
                f"CoT A->C={ev_post_c2['ac_cot_pct']:5.1f}% | B->C={ev_post_c2['bc_grounded_pct']:5.1f}% | "
                f"C1_Dist={ev_post_c2['c1_dist_f1']:5.1f}% | C2_New={ev_post_c2['c2_new_f1']:5.1f}% | "
                f"MMLU={ev_post_c2['mmlu_285_pct']:5.1f}% | KL={ev_post_c2['wt_kl']:.5f} | slots={slots_c2:,} | VRAM={peak_gb:.2f}GB",
                flush=True,
            )
            results["arms"][arm] = {
                "sec": round(time.time() - t0, 1),
                "wake_layers": [ctrl.wake_layers[0], ctrl.wake_layers[-1]],
                "sleep_layers": [ctrl.sleep_layers[0], ctrl.sleep_layers[-1]],
                "slots_pre_sleep": slots_pre,
                "slots_post_cycle2": slots_c2,
                "peak_vram_gb": peak_gb,
                "pre_sleep": ev_pre,
                "sleep_event": sleep_ev,
                "post_sleep": ev_post_sleep,
                "post_cycle2": ev_post_c2,
            }
        elif arm == "lora_mb8":
            c1_views: list[tuple[torch.Tensor, torch.Tensor]] = []
            for kind, obj in c1_entries:
                if kind == "chain":
                    d_inp, d_lbl, _ = encode_raw_doc(tok, obj["doc_ab"], device=torch.device("cpu"))
                    q_inp, q_lbl, _ = encode_qa_pair(tok, obj["q_ab"], obj["a_ab"], device=torch.device("cpu"))
                    c1_views.append((d_inp, d_lbl))
                    c1_views.append((q_inp, q_lbl))
                else:
                    q_inp, q_lbl, _ = encode_qa_pair(tok, obj["q"], obj["a"], device=torch.device("cpu"))
                    c1_views.append((q_inp, q_lbl))

            model = run_lora_cycle_views(
                model, tok, c1_views, lr=args.lora_lr, bsz=args.lora_bsz, epochs=args.lora_epochs, stop_loss=args.stop_loss, seed=args.seed
            )
            ev_pre = eval_grounded_2hop(model, tok, chains, c1_dist_eval, c2_facts_eval, mmlu_items, wt_val_ids, base_lp_cache)
            print(
                f"  [{arm} POST-CYC1 ] A->B={ev_pre['ab_exact_pct']:5.1f}% (Para={ev_pre['ab_para_pct']:5.1f}%) | "
                f"Direct A->C={ev_pre['ac_direct_pct']:5.1f}% | CoT A->C={ev_pre['ac_cot_pct']:5.1f}% | "
                f"B->C={ev_pre['bc_grounded_pct']:5.1f}% | C1_Dist={ev_pre['c1_dist_f1']:5.1f}% | "
                f"MMLU={ev_pre['mmlu_285_pct']:5.1f}% | KL={ev_pre['wt_kl']:.5f}",
                flush=True,
            )

            c2_views = [
                encode_qa_pair(tok, obj["q"], obj["a"], device=torch.device("cpu"))[:2]
                for obj in c2_entries
            ]
            model = run_lora_cycle_views(
                model, tok, c2_views, lr=args.lora_lr, bsz=args.lora_bsz, epochs=args.lora_epochs, stop_loss=args.stop_loss, seed=args.seed + 10
            )
            ev_post_c2 = eval_grounded_2hop(model, tok, chains, c1_dist_eval, c2_facts_eval, mmlu_items, wt_val_ids, base_lp_cache)
            peak_gb = round(float(torch.cuda.max_memory_allocated() / 1e9), 2)
            print(
                f"  [{arm} POST-CYC2 ] A->B={ev_post_c2['ab_exact_pct']:5.1f}% (Para={ev_post_c2['ab_para_pct']:5.1f}%) | "
                f"Direct A->C={ev_post_c2['ac_direct_pct']:5.1f}% | CoT A->C={ev_post_c2['ac_cot_pct']:5.1f}% | "
                f"B->C={ev_post_c2['bc_grounded_pct']:5.1f}% | C1_Dist={ev_post_c2['c1_dist_f1']:5.1f}% | "
                f"C2_New={ev_post_c2['c2_new_f1']:5.1f}% | MMLU={ev_post_c2['mmlu_285_pct']:5.1f}% | "
                f"KL={ev_post_c2['wt_kl']:.5f} | VRAM={peak_gb:.2f}GB",
                flush=True,
            )
            results["arms"][arm] = {
                "sec": round(time.time() - t0, 1),
                "peak_vram_gb": peak_gb,
                "pre_sleep": ev_pre,
                "sleep_event": None,
                "post_sleep": None,
                "post_cycle2": ev_post_c2,
            }
        else:
            raise ValueError(f"Unknown arm: {arm}")

        persist()

    print(f"\n=== PILLAR 4 GROUNDED CROSS-SLEEP 2-HOP COMPLETE -> {out_path} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
