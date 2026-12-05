#!/usr/bin/env python3
"""
WONM v2 Breakthrough C: Associative REM Sleep for Cross-Cycle 2-Hop Synthesis
(`rem_sleep_2hop.py`)
=============================================================================

Solves the fundamental cross-cycle compositional bottleneck of continual learning:
when Wake Cycle 1 teaches novel synthetic `A -> B` and Wake Cycle 2 teaches novel
synthetic `B -> C` (zero pretrained link for either hop!), LoRA, no-sleep WONM,
and NREM-only Sleep-WONM all score ~0% on direct zero-CoT `A -> C` even when both
hops are recalled at 100% individually.

Associative REM Sleep (`rem_sleep_wonm`, ZERO external labels, ZERO access to
unseen eval prompts `q_ac` / `q_ac_para`):
  1. Wake Cycle 1: learns 30 synthetic `Org A -> City B` chains + 50 unlinked
     Cycle-1 distractors (25 hard unlinked real-city distractors sharing the
     EXACT same Cycle-1 template + 25 code distractors, serving as a strict
     false-chain falsification control!).
  2. Sleep 1 (NREM SVD+KL, `lambda_kl=5.0`): consolidates Cycle 1 into neocortex
     and WIPES 100% of Wake-1 slots (`usage_count = 0`).
  3. Wake Cycle 2: learns 30 synthetic `City B -> Sovereign Pact C` chains +
     50 Cycle-2 distractors in fresh Wake slots (ZERO mention of `Org A`).
  4. Sleep 2:
     - `nrem_sleep_only`: runs standard NREM dreaming (Cycle 2 + Cycle 1 replay)
       with SVD + KL anchoring (`lambda_kl=5.0`) and wipes 100% of Wake-2 slots.
     - `rem_sleep_wonm`: adds Blind Associative REM Self-Chaining before Sleep-2
       consolidation:
         (a) Recalls `B_hat` for EVERY unlabeled Cycle-1 prompt (blind to chain
             vs distractor status!) with per-token logprob/margin/entropy.
         (b) Probes ITSELF on `B_hat` with the generic Cycle-2 relation template
             to obtain `(C_hat, mean_logp, min_margin, mean_entropy)`.
         (c) Applies a strict unsupervised confidence gate (`mean_logp`,
             `min_margin`, `mean_entropy`), rejecting unlinked distractors
             (measuring exact `false_chain_rate_pct` on all 50 unlinked controls!).
         (d) Synthesizes self-discovered REM associative bridge dreams (`A -> C_hat`)
             using generic REM phrasing (strictly disjoint from unseen `q_ac` and
             `q_ac_para`!), and consolidates NREM + REM dreams together with
             SVD + KL anchoring (`lambda_kl=5.0`) before wiping 100% of Wake slots!

Compares 4 arms head-to-head (12 GB RTX 3060 safe):
  1. `lora_mb8`          (seeded mini-batch PEFT LoRA, clean hook teardown)
  2. `v1_wonm_no_sleep`  (identical Wake hyperparams, skips Sleep 1 & Sleep 2)
  3. `nrem_sleep_only`   (Wake1 -> Sleep1 NREM -> Wake2 -> Sleep2 NREM)
  4. `rem_sleep_wonm`    (Wake1 -> Sleep1 NREM -> Wake2 -> Sleep2 Associative REM+NREM)

Self-test on CPU (4/4 checks: zero contamination, confidence filter falsification,
full 2-cycle CPU smoke, exact bitwise restore):
  python3 rem_sleep_2hop.py --self-test

Full RTX 3060 / GPU run:
  python3 rem_sleep_2hop.py --model Qwen/Qwen3-4B --workdir . --lambda-kl 5.0
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
from contextlib import contextmanager
from functools import wraps
import random
import re
import sys
import tempfile
import time
import types
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Reuse proven Sleep-WONM v2 engine & helpers from sibling wonm_sleep_v2.py (strictly inside wonm-v2/)
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from baselines_cl_head2head import cache_eval_reference as cache_base_wt_logprobs
from wonm_sleep_v2 import (  # noqa: E402
    SleepWONMConfig,
    SleepWONMController,
    _LowRankLinearAdapter,
    apply_chat,
    compute_prompt_prefix_len,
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
# Strictly Zero-Contamination Dataset:
#   - 30 Chains: (Synthetic Org A -> 1-word City B -> 1-word Sovereign Pact C)
#   - 50 Cycle-1 Unlinked Distractors:
#       * 25 Hard Unlinked City Distractors (EXACT same C1 template, NO C2 link!)
#       * 25 Code/Numeric Distractors (NO C2 link!)
#   - 50 Cycle-2 Distractors (disjoint from C1 & all chains)
# ---------------------------------------------------------------------------
CHAIN_TRIPLES: list[tuple[str, str, str]] = [
    ("Kestrel Bio", "Kyoto", "Cobalt"),
    ("Veridian Optics", "Reykjavik", "Falcon"),
    ("Alder Creek Labs", "Zurich", "Granite"),
    ("Solvay Maritime", "Lisbon", "Harbor"),
    ("Halcyon Robotics", "Munich", "Indigo"),
    ("Bramble Aerospace", "Toronto", "Jasper"),
    ("Oakhaven Genomics", "Melbourne", "Marble"),
    ("Cinder Photonics", "Seoul", "Nickel"),
    ("Vespera Materials", "Vienna", "Onyx"),
    ("Trellis Quantum", "Helsinki", "Quartz"),
    ("Marigold Foundry", "Prague", "Saffron"),
    ("Larkspur Energy", "Oslo", "Timber"),
    ("Redstone Acoustics", "Dublin", "Velvet"),
    ("Galeon Ceramics", "Athens", "Walnut"),
    ("Thistle Semicon", "Stockholm", "Amber"),
    ("Juniper Cloudworks", "Brussels", "Basalt"),
    ("Pebble Dynamics", "Cairo", "Cedar"),
    ("Orchid Cryogenics", "Nairobi", "Flint"),
    ("Boreal Instruments", "Santiago", "Garnet"),
    ("Aurelia Biotech", "Lima", "Hazel"),
    ("Fennel Micro", "Hanoi", "Ivory"),
    ("Meridian Optix", "Jakarta", "Linen"),
    ("Kitewing Motors", "Bucharest", "Maple"),
    ("Flintlock Cyber", "Budapest", "Olive"),
    ("Cedarline Rail", "Sofia", "Topaz"),
    ("Ironbark Storage", "Wellington", "Umber"),
    ("Sunburst Alloys", "Ankara", "Willow"),
    ("Caldera Sensors", "Warsaw", "Beryl"),
    ("Orris Avionics", "Madrid", "Coral"),
    ("Tarsen Fluidics", "Bangkok", "Slate"),
]

# 25 HARD falsification controls: identical Cycle-1 org->city format, but cities NEVER appear in Cycle 2!
HARD_UNLINKED_CITY_DISTRACTORS: list[tuple[str, str]] = [
    ("Vortex Imaging", "Boston"),
    ("Nautilus Pumps", "Milan"),
    ("Heliosyn Glass", "Geneva"),
    ("Quarryon Drills", "Porto"),
    ("Prism Lasers", "Lyon"),
    ("Aether Turbines", "Venice"),
    ("Delta Composites", "Seville"),
    ("Solis Batteries", "Krakow"),
    ("Nimbus Weather", "Riga"),
    ("Obsidian Mining", "Tallinn"),
    ("Pelagic Cables", "Graz"),
    ("Quasar Clocks", "Basel"),
    ("Sable Logistics", "Turin"),
    ("Tempest Fabrics", "Naples"),
    ("Upland Freight", "Denver"),
    ("Westwind Marine", "Seattle"),
    ("Xenon Displays", "Chicago"),
    ("Yukon Freightways", "Montreal"),
    ("Zenith Bearings", "Vancouver"),
    ("Stratos Engines", "Calgary"),
    ("Monolith Cranes", "Osaka"),
    ("Labyrinth Locks", "Nagoya"),
    ("Kodiak Vessels", "Busan"),
    ("Arcturus Valves", "Perth"),
    ("Fathom Subsea", "Adelaide"),
]

# Generic Cycle-2 relation probe template (used in Wake Cycle 2 AND blind REM probing on B_hat)
CYCLE2_PROBE_TEMPLATE = "Name the sovereign pact that governs {city}."
CYCLE1_ORG_PATTERN = re.compile(r"^In which city is (.+?) headquartered\?$", re.IGNORECASE)


def build_rem_benchmark_dataset() -> dict[str, Any]:
    """Build zero-contamination 30 chains + 50 C1 falsification distractors + 50 C2 distractors."""
    chains: list[dict[str, Any]] = []
    for org, city, pact in CHAIN_TRIPLES:
        chains.append(
            {
                "org": org,
                "city": city,
                "pact": pact,
                # Cycle 1 views (A -> B only; ZERO mention of C or sovereign pact!)
                "q_ab": f"In which city is {org} headquartered?",
                "q_ab_para": f"Which city serves as the global headquarters of {org}?",
                "a_ab": city,
                "aliases_ab": [city],
                # Cycle 2 views (B -> C only; ZERO mention of Org A!)
                "q_bc": f"Which sovereign pact governs {city}?",
                "q_bc_para": f"Which sovereign pact has jurisdiction over {city}?",
                "a_bc": pact,
                "aliases_bc": [pact],
                # TWO strictly unseen 2-hop evaluation prompts (NEVER used in Wake or REM dreaming!)
                "q_ac": f"Which sovereign pact governs the headquarters city of {org}?",
                "q_ac_para": f"Under which sovereign pact does {org} operate its global base?",
                "a_ac": pact,
                "aliases_ac": [pact],
            }
        )

    # 50 Cycle-1 unlinked distractors = 25 hard unlinked city pairs + 25 code/numeric distractors
    c1_hard_city: list[dict[str, Any]] = []
    for org_d, city_u in HARD_UNLINKED_CITY_DISTRACTORS:
        c1_hard_city.append(
            {
                "kind": "hard_city",
                "org": org_d,
                "q": f"In which city is {org_d} headquartered?",
                "q_para": f"Which city serves as the global headquarters of {org_d}?",
                "a": city_u,
                "aliases": [city_u],
            }
        )

    c1_code: list[dict[str, Any]] = []
    for i in range(25):
        port_n = str(4300 + i * 7)
        c1_code.append(
            {
                "kind": "code",
                "org": f"Daemon Node-{101 + i}",
                "q": f"What TCP port number is reserved for Daemon Node-{101 + i}?",
                "q_para": f"Which TCP port does Daemon Node-{101 + i} reserve?",
                "a": port_n,
                "aliases": [port_n],
            }
        )

    c1_distractors = c1_hard_city + c1_code

    # 50 Cycle-2 distractors (completely disjoint numeric/code families)
    c2_distractors: list[dict[str, Any]] = []
    for i in range(25):
        mhz = f"{610 + i * 3} MHz"
        c2_distractors.append(
            {
                "q": f"What carrier frequency is allocated to Beacon Channel X-{401 + i}?",
                "q_para": f"Which frequency does Beacon Channel X-{401 + i} use as its carrier?",
                "a": mhz,
                "aliases": [mhz],
            }
        )
        fw = f"v{5 + (i // 10)}.{10 + i}"
        c2_distractors.append(
            {
                "q": f"What firmware revision is installed on Controller Module M-{501 + i}?",
                "q_para": f"Which firmware revision does Controller Module M-{501 + i} run?",
                "a": fw,
                "aliases": [fw],
            }
        )

    return {
        "chains": chains,
        "c1_hard_city": c1_hard_city,
        "c1_code": c1_code,
        "c1_distractors": c1_distractors,
        "c2_distractors": c2_distractors,
    }


def wake_schedule(ds: dict[str, Any], hop: str, seed: int) -> tuple[list[str], list[dict[str, str]]]:
    facts = [(c[f"q_{hop}"], c[f"q_{hop}_para"], c[f"a_{hop}"]) for c in ds["chains"]]
    distractors = ds["c1_distractors" if hop == "ab" else "c2_distractors"]
    facts.extend((d["q"], d["q_para"], d["a"]) for d in distractors)
    rng = random.Random(seed)
    questions = [q for q, _, _ in facts]
    rng.shuffle(questions)
    views = [{"q": view, "a": a} for q, para, a in facts for view in (q, para)]
    rng.shuffle(views)
    return questions, views


def exact_alias(pred: str, aliases: list[str]) -> bool:
    normalized = " ".join(pred.casefold().strip().rstrip(".").split())
    return bool(normalized) and any(
        normalized == " ".join(alias.casefold().strip().rstrip(".").split())
        for alias in aliases
    )


def synthesize_rem_bridge_prompts(entity_a: str, b_hat: str) -> list[str]:
    """
    Self-authored generic REM associative bridge templates for an accepted `(A, B_hat, C_hat)`.
    Strictly distinct from BOTH unseen evaluation prompts `q_ac` and `q_ac_para`!
    """
    return [
        f"Which sovereign pact is associated with {entity_a}?",
        f"Name the sovereign pact linked to {entity_a}.",
        f"Since {entity_a} is based in {b_hat}, which sovereign pact applies to {entity_a}?",
    ]


# ---------------------------------------------------------------------------
# Strict Post-'Answer:' CoT Extraction & Confidence-Tracked Greedy Decoder
# ---------------------------------------------------------------------------
_THINK = re.compile(r"<\s*/?\s*think\b", re.I)


def has_thinking_tag(text):
    return _THINK.search(text) is not None


def extract_final_cot_answer(text: str, *, multiline_marker=False) -> str:
    """Require balanced, nonnested thinking spans and an explicit visible answer."""
    visible = []
    pos = 0
    inside = False
    for start in _THINK.finditer(text):
        tag = re.match(r"</?think>", text[start.start():], re.I)
        if tag is None or inside != tag.group().startswith("</"):
            return ""
        if not inside:
            visible.append(text[pos:start.start()])
        pos = start.start() + tag.end()
        inside = not inside
    if inside:
        return ""
    visible.append(text[pos:])
    cleaned = " ".join(visible)
    marker = re.search(r"\banswer[ \t]*:", cleaned, re.I)
    if marker is None:
        return ""
    tail = cleaned[marker.end():].lstrip(" \t")
    if not multiline_marker and tail.startswith(("\r", "\n")):
        return ""
    return tail.strip()


def check_answer_prefix(model_name, tok):
    if "qwen3" in model_name.lower() and not re.search(
        r"<think>\s*</think>\s*\Z", make_qa_prompt(tok, "Where?"), re.I
    ):
        raise ValueError("Qwen3 requires a closed, empty non-thinking generation prefix")


def generation_stop_ids(model, tok):
    stops = set()
    for value in (getattr(getattr(model, "generation_config", None), "eos_token_id", None),
                  getattr(tok, "eos_token_id", None), getattr(tok, "pad_token_id", None)):
        for token in value if isinstance(value, (list, tuple)) else [value]:
            if token is not None:
                stops.add(int(token))
    if hasattr(tok, "convert_tokens_to_ids"):
        for special in ("<|im_end|>", "<|eot_id|>", "</s>"):
            token = tok.convert_tokens_to_ids(special)
            if isinstance(token, int) and token >= 0 and token != getattr(tok, "unk_token_id", None):
                stops.add(token)
    return stops


def threshold_output(path, values, defaults):
    """Preserve the original default name and distinguish alternative operating points."""
    if values == defaults:
        return path
    return path.with_stem(path.stem + "_gate_" + "_".join(str(v) for v in values))


def atomic_json_dump(path, data):
    path = Path(path)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as out:
        temporary = Path(out.name)
        try:
            json.dump(data, out, allow_nan=False, indent=2)
            out.write("\n")
            out.flush()
            os.fsync(out.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def branch_guard(model, entry=None):
    """Restore native module bindings, weights, flags and mode on a failed branch."""
    entry = snapshot_state(model) if entry is None else entry
    bindings = [(module, dict(module._modules)) for module in model.modules() if module._modules]
    flags = [(p, p.requires_grad) for p in model.parameters()]
    modes = [(module, module.training) for module in model.modules()]
    try:
        yield
    except BaseException:
        for module, children in bindings:
            module._modules.clear()
            module._modules.update(children)
        restore_state(model, entry)
        for p, flag in flags:
            p.requires_grad_(flag)
            p.grad = None
        for module, mode in modes:
            module.training = mode
        raise


@contextmanager
def publication_guard(ctrl):
    """Mutable controller fields are staged until every publication step succeeds."""
    old = vars(ctrl).copy()
    try:
        for name in ("bg_e2", "med_bg", "hub_shield", "usage_count", "stream_e2_sum"):
            setattr(ctrl, name, old[name].clone())
        for name in ("_cycle_prompts", "_past_prompts", "sleep_events"):
            setattr(ctrl, name, list(old[name]))
        yield
    except BaseException:
        vars(ctrl).clear()
        vars(ctrl).update(old)
        raise


def preserve_sleep_execution_state(sleep):
    """Restore caller mode, RNG, tokenizer and frozen/trainable flags even on early faults."""
    @wraps(sleep)
    def wrapped(self, tok, *args, **kwargs):
        modes = [(m, m.training) for m in self.model.modules()]
        padding_side = tok.padding_side
        parameters = [(p, p.requires_grad) for p in self.model.parameters()]
        devices = [self.device] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            try:
                return sleep(self, tok, *args, **kwargs)
            finally:
                tok.padding_side = padding_side
                for module, mode in modes:
                    module.training = mode
                for p, requires_grad in parameters:
                    p.requires_grad_(requires_grad)
    return wrapped



def transactional_sleep(sleep):
    @wraps(sleep)
    def run(self, *args, entry_snapshot=None, **kwargs):
        with branch_guard(self.model, entry_snapshot), publication_guard(self):
            return sleep(self, *args, **kwargs)
    return run


def decode_answer_tokens(tok, tokens):
    if not tokens:
        return ""
    literal = tok.decode(tokens, skip_special_tokens=False)
    if has_thinking_tag(literal):
        return literal
    return tok.decode(tokens, skip_special_tokens=True)


def decoded_suffix(tok, suffix, stops):
    end = next((i for i, token in enumerate(suffix) if token in stops), None)
    content = suffix if end is None else suffix[:end]
    return {"raw_generation": decode_answer_tokens(tok, content),
            "raw_suffix_ids": suffix if end is None else suffix[:end + 1],
            "stop_reason": "length" if end is None else "eos"}


@torch.no_grad()
def decode_answer_rows(model, tok, prompts, max_new_tokens, bsz):
    if bsz < 1:
        raise ValueError("Evaluation batch must be positive")
    model.eval()
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    device = next(model.parameters()).device
    stops = generation_stop_ids(model, tok)
    original_side = tok.padding_side
    tok.padding_side = "left"
    try:
        outputs = []
        for start in range(0, len(prompts), bsz):
            enc = tok(prompts[start:start + bsz], return_tensors="pt", padding=True,
                      truncation=True, max_length=1024)
            enc = {k: v.to(device) for k, v in enc.items()}
            tokens = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                    temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
            suffixes = tokens[:, enc["input_ids"].shape[1]:].cpu()
            for suffix in suffixes.tolist():
                outputs.append(decoded_suffix(tok, suffix, stops))
        return outputs
    finally:
        tok.padding_side = original_side


def batched_generate(model, tok, prompts, max_new_tokens=20, bsz=24):
    return [row["raw_generation"].strip() for row in
            decode_answer_rows(model, tok, prompts, max_new_tokens, bsz)]


def encode_completion(tok, prompt, answer, device):
    # Tokenize the actual inference prefix separately. A BPE merge across the
    # boundary would allow the answer to change the last prompt activation.
    prefix = tok(prompt, add_special_tokens=False).input_ids
    suffix = tok(answer.strip(), add_special_tokens=False).input_ids
    if not prefix or not suffix:
        raise ValueError("Empty QA prompt or completion")
    if tok.eos_token_id is not None:
        suffix = [*suffix, tok.eos_token_id]
    ids = torch.tensor([prefix + suffix], device=device, dtype=torch.long)
    labels = ids.clone()
    labels[:, :len(prefix)] = -100
    return ids, labels, len(prefix)


def encode_qa_pair(tok, question, answer, device):
    return encode_completion(tok, make_qa_prompt(tok, question), answer, device)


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


@torch.no_grad()
def generate_with_confidence(
    model: nn.Module,
    tok,
    prompts: list[str],
    max_new_tokens: int = 8,
    bsz: int = 24,
) -> list[dict[str, Any]]:
    """
    Greedy decoding with exact per-token confidence diagnostics:
      - `text`: clean first-line decoded answer string
      - `mean_logp`: mean log p(top1) across non-EOS generated answer tokens
      - `min_margin`: minimum top1-top2 logit margin across generated answer tokens
      - `first_margin`: top1-top2 logit margin at the first answer token
      - `mean_entropy`: mean Shannon entropy H(p) (in nats) across generated answer tokens
    Works identically on HuggingFace CausalLMs and lightweight CPU test models.
    """
    if bsz < 1:
        raise ValueError("Probe batch must be positive")
    if not prompts:
        return []
    model.eval()
    device = next(model.parameters()).device
    orig_side = getattr(tok, "padding_side", "right")
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id if tok.eos_token_id is not None else 0

    stop_ids = generation_stop_ids(model, tok)

    results: list[dict[str, Any]] = []
    try:
        for start in range(0, len(prompts), bsz):
            chunk = prompts[start : start + bsz]
            enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=512)
            input_ids = enc["input_ids"].to(device)
            attn_mask = enc.get("attention_mask")
            if attn_mask is not None:
                attn_mask = attn_mask.to(device)
            b_cur = input_ids.shape[0]

            gen_tokens: list[list[int]] = [[] for _ in range(b_cur)]
            tok_logps: list[list[float]] = [[] for _ in range(b_cur)]
            tok_margins: list[list[float]] = [[] for _ in range(b_cur)]
            tok_ents: list[list[float]] = [[] for _ in range(b_cur)]
            finished = [False] * b_cur

            raw_ids = [[] for _ in chunk]
            reasons = ["length"] * b_cur
            cur_ids = input_ids
            cur_mask = attn_mask
            for _step in range(max_new_tokens):
                if cur_mask is not None:
                    try:
                        logits = model(input_ids=cur_ids, attention_mask=cur_mask, use_cache=False).logits[:, -1, :].float()
                    except TypeError:
                        logits = model(input_ids=cur_ids, use_cache=False).logits[:, -1, :].float()
                else:
                    logits = model(input_ids=cur_ids, use_cache=False).logits[:, -1, :].float()

                log_p = F.log_softmax(logits, dim=-1)
                top2_lp, top2_idx = torch.topk(log_p, k=min(2, log_p.shape[-1]), dim=-1)
                probs = log_p.exp()
                ent = (-(probs * log_p).sum(dim=-1)).clamp(min=0.0)
                nxt_ids = top2_idx[:, 0]

                for bi in range(b_cur):
                    if finished[bi]:
                        continue
                    tid = int(nxt_ids[bi].item())
                    raw_ids[bi].append(tid)
                    if not torch.isfinite(ent[bi]):
                        reasons[bi] = "nonfinite"
                        gen_tokens[bi].clear()
                        finished[bi] = True
                        continue
                    if tid in stop_ids:
                        reasons[bi] = "eos"
                        finished[bi] = True
                        continue
                    trial = tok.decode([*gen_tokens[bi], tid], skip_special_tokens=True)
                    if "\n" in trial or "\r" in trial:
                        reasons[bi] = "newline"
                        prefix = re.split(r"[\r\n]", trial, maxsplit=1)[0].rstrip()
                        if prefix != tok.decode(gen_tokens[bi], skip_special_tokens=True).rstrip():
                            reasons[bi] = "mixed_boundary"
                            gen_tokens[bi].clear()
                        finished[bi] = True
                        continue
                    lp1 = float(top2_lp[bi, 0].item())
                    lp2 = float(top2_lp[bi, 1].item()) if top2_lp.shape[-1] > 1 else -50.0
                    gen_tokens[bi].append(tid)
                    tok_logps[bi].append(lp1)
                    tok_margins[bi].append(lp1 - lp2)
                    tok_ents[bi].append(float(ent[bi].item()))

                if all(finished):
                    break
                cur_ids = torch.cat([cur_ids, nxt_ids.unsqueeze(1)], dim=1)
                if cur_mask is not None:
                    cur_mask = torch.cat([cur_mask, torch.ones((b_cur, 1), dtype=cur_mask.dtype, device=device)], dim=1)

            for bi in range(b_cur):
                tokens = gen_tokens[bi]
                raw_txt = decode_answer_tokens(tok, tokens)
                end = len(tokens)
                clean_txt = raw_txt.splitlines()[0].strip().rstrip(".") if raw_txt else ""
                if end:
                    mean_lp = float(np.mean(tok_logps[bi][:end]))
                    min_m = float(np.min(tok_margins[bi][:end]))
                    first_m = float(tok_margins[bi][0])
                    mean_e = float(np.mean(tok_ents[bi][:end]))
                else:
                    mean_lp, min_m, first_m, mean_e = -20.0, 0.0, 0.0, 10.0
                results.append(
                    {
                        "text": clean_txt,
                        "raw_suffix_ids": raw_ids[bi], "stop_reason": reasons[bi],
                        "mean_logp": mean_lp,
                        "min_margin": min_m,
                        "first_margin": first_m,
                        "mean_entropy": mean_e,
                    }
                )
    finally:
        tok.padding_side = orig_side
    return results


def is_confident_rem_chain(
    hop1_conf: dict[str, Any],
    hop2_conf: dict[str, Any],
    min_logp: float = -0.35,
    min_margin: float = 2.5,
    max_entropy: float = 0.85,
    min_hop1_margin: float = 1.0,
) -> bool:
    """
    Strictly unsupervised confidence filter for blind REM associative chaining.
    Requires sharp, low-entropy, high-margin model recall on Hop-2 (and valid Hop-1),
    rejecting unlinked Cycle-1 distractors whose Cycle-2 probe yields flat/uncertain logits.
    """
    b_hat = hop1_conf["text"].strip()
    c_hat = hop2_conf["text"].strip()
    if not all(math.isfinite(conf[key]) for conf in (hop1_conf, hop2_conf)
               for key in ("mean_logp", "min_margin", "first_margin", "mean_entropy")):
        return False
    if has_thinking_tag(b_hat) or has_thinking_tag(c_hat) or not b_hat or not c_hat:
        return False
    if len(b_hat.split()) > 3 or len(c_hat.split()) > 3:
        return False
    c_low = normalize_answer(c_hat)
    if not c_low or c_low in {"unknown", "none", "na", "n a", "null", "unassigned"}:
        return False
    if normalize_answer(b_hat) == c_low:
        return False
    if hop1_conf["first_margin"] < min_hop1_margin:
        return False
    return (
        hop2_conf["mean_logp"] >= min_logp
        and hop2_conf["min_margin"] >= min_margin
        and hop2_conf["mean_entropy"] <= max_entropy
    )


# ---------------------------------------------------------------------------
# Associative REM Sleep-WONM Controller (Extends SleepWONMController Cleanly)
# ---------------------------------------------------------------------------
class PromptOnlyWakeMixin:
    def learn_example(self, input_ids, labels, prompt_start=0, prompt_text=None):
        supervised = torch.where(labels[0] != -100)[0]
        if not len(supervised) or int(supervised[0]) < 1:
            raise ValueError("Wake requires a prompt followed by a supervised atomic answer")
        end = int(supervised[0])
        start = min(prompt_start, end - 1)
        energy = torch.empty_like(self.bg_e2)
        handles = []
        def capture(layer):
            def hook(_module, inputs):
                hidden = inputs[0][:, start:end].detach().float()
                energy[layer].copy_(hidden.square().mean((0, 1)))
            return hook
        # The first forward in learn_example is the causal calibration pass. Earlier
        # positions cannot attend to the answer. Remove these hooks before backward.
        try:
            for li, down in enumerate(self.down_mods):
                handles.append(down.register_forward_pre_hook(capture(li)))
            self._prompt_energy = energy
            self._prompt_handles = handles
            event = super().learn_example(input_ids, labels, prompt_start, prompt_text)
            if not all(math.isfinite(event[k]) for k in ("loss_before", "loss_after")):
                raise FloatingPointError("Nonfinite atomic Wake loss")
            return event
        finally:
            for h in handles:
                h.remove()
            self._prompt_energy = None
            self._prompt_handles = []

    def _select_slots(self, cur_e2):
        # The parent also accumulates cur_e2 for subsequent Wake allocations.
        cur_e2.copy_(self._prompt_energy)
        for h in self._prompt_handles:
            h.remove()
        return super()._select_slots(cur_e2)


class REMSleepWONMController(PromptOnlyWakeMixin, SleepWONMController):
    """
    Extends `SleepWONMController` (zero edits to `wonm_sleep_v2.py`) with:
      - Unlabeled Cycle-1 question log (`_c1_unlabeled_questions`) containing ALL Cycle-1
        questions (both chains and unlinked distractors, strictly zero labels/tags!).
      - `sleep_rem_svd_kl()`: runs standard NREM dreaming AND (when `enable_rem=True`)
        blind Associative REM Self-Chaining with unsupervised confidence filtering,
        falsification telemetry, and SVD + KL-anchored neocortical consolidation before
        wiping 100% of Wake slots (`usage_count = 0`).
    """

    def __init__(self, model: nn.Module, cfg: SleepWONMConfig):
        super().__init__(model, cfg)
        self._c1_unlabeled_questions: list[str] = []

    def record_cycle1_unlabeled_question(self, question: str) -> None:
        if question not in self._c1_unlabeled_questions:
            self._c1_unlabeled_questions.append(question)

    def discover_rem_bridges_blind(
        self,
        tok,
        min_logp: float = -0.35,
        min_margin: float = 2.5,
        max_entropy: float = 0.85,
        min_hop1_margin: float = 1.0,
        bsz: int = 24,
        audit_ground_truth: Optional[dict[str, Any]] = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """
        BLIND Associative REM Self-Chaining (ZERO external labels, ZERO eval prompt access!):
          1. Recalls `B_hat` for EVERY unlabeled Cycle-1 question in `_c1_unlabeled_questions`.
          2. Probes the model itself on `CYCLE2_PROBE_TEMPLATE.format(city=B_hat)` for EVERY
             recalled `B_hat` (including all 50 unlinked distractors!).
          3. Filters strictly via `is_confident_rem_chain(...)`.
          4. Optionally computes post-hoc falsification metrics (`false_chain_rate_pct`,
             `hard_city_false_chain_pct`, `true_chain_recall_pct`, `rem_chain_accuracy_pct`)
             purely for scientific reporting (NEVER fed back into filtering!).
        """
        c1_qs = list(self._c1_unlabeled_questions)
        if not c1_qs:
            return [], {"n_probed": 0, "n_accepted": 0, "false_chain_rate_pct": 0.0}

        # Step 1: Recall B_hat on ALL unlabeled Cycle-1 questions
        hop1_prompts = [make_qa_prompt(tok, q) for q in c1_qs]
        hop1_confs = generate_with_confidence(self.model, tok, hop1_prompts, max_new_tokens=8, bsz=bsz)

        # Step 2: Blindly probe Cycle-2 relation on EVERY recalled B_hat
        hop2_prompts = [make_qa_prompt(tok, CYCLE2_PROBE_TEMPLATE.format(city=h1["text"] or "Unknown")) for h1 in hop1_confs]
        hop2_confs = generate_with_confidence(self.model, tok, hop2_prompts, max_new_tokens=8, bsz=bsz)

        accepted: list[dict[str, Any]] = []
        # Post-hoc audit maps (NEVER used for gating!)
        chain_by_q = {c["q_ab"]: c for c in audit_ground_truth["chains"]} if audit_ground_truth else {}
        hard_city_qs = {d["q"] for d in audit_ground_truth["c1_hard_city"]} if audit_ground_truth else set()
        code_qs = {d["q"] for d in audit_ground_truth["c1_code"]} if audit_ground_truth else set()

        distractor_by_q = {
            d["q"]: d for key in ("c1_hard_city", "c1_code")
            for d in (audit_ground_truth or {}).get(key, [])
        }
        probe_rows = []
        n_joint_exact = 0
        n_true_acc = 0
        n_true_exact_c = 0
        n_hard_false = 0
        n_code_false = 0
        stats_true = {"logp": [], "margin": [], "ent": []}
        stats_hard = {"logp": [], "margin": [], "ent": []}
        stats_code = {"logp": [], "margin": [], "ent": []}

        for q1, h1, h2 in zip(c1_qs, hop1_confs, hop2_confs):
            if q1 in chain_by_q:
                stats_true["logp"].append(h2["mean_logp"])
                stats_true["margin"].append(h2["min_margin"])
                stats_true["ent"].append(h2["mean_entropy"])
            elif q1 in hard_city_qs:
                stats_hard["logp"].append(h2["mean_logp"])
                stats_hard["margin"].append(h2["min_margin"])
                stats_hard["ent"].append(h2["mean_entropy"])
            elif q1 in code_qs:
                stats_code["logp"].append(h2["mean_logp"])
                stats_code["margin"].append(h2["min_margin"])
                stats_code["ent"].append(h2["mean_entropy"])

            passed = is_confident_rem_chain(
                h1,
                h2,
                min_logp=min_logp,
                min_margin=min_margin,
                max_entropy=max_entropy,
                min_hop1_margin=min_hop1_margin,
            )
            chain = chain_by_q.get(q1)
            distractor = distractor_by_q.get(q1)
            b_aliases = chain["aliases_ab"] if chain else distractor["aliases"] if distractor else []
            b_exact = exact_alias(h1["text"], b_aliases)
            c_exact = bool(chain and exact_alias(h2["text"], chain["aliases_bc"]))
            joint_exact = b_exact and c_exact
            kind = "linked" if chain else "hard_city" if q1 in hard_city_qs else "code" if q1 in code_qs else "unaudited"
            probe_rows.append({
                "q1": q1, "kind": kind, "accepted": passed,
                "b_hat": h1["text"], "c_hat": h2["text"],
                "b_exact": b_exact, "c_exact": c_exact, "joint_exact": joint_exact,
                **{f"hop{i}_confidence": {
                    k: (None if isinstance(v, float) and not math.isfinite(v) else v)
                    for k, v in hop.items() if k != "text"
                } for i, hop in enumerate((h1, h2), 1)},
            })
            if not passed:
                continue
            n_joint_exact += int(joint_exact)

            # Extract subject entity purely from the unlabeled Cycle-1 question string
            m_org = CYCLE1_ORG_PATTERN.match(q1.strip())
            subj = m_org.group(1).strip() if m_org else q1.strip().rstrip("?")
            accepted.append(
                {
                    "q1": q1,
                    "subject_a": subj,
                    "b_hat": h1["text"],
                    "c_hat": h2["text"],
                    "hop1_conf": h1,
                    "hop2_conf": h2,
                }
            )
            if q1 in chain_by_q:
                n_true_acc += 1
                if c_exact:
                    n_true_exact_c += 1
            elif q1 in hard_city_qs:
                n_hard_false += 1
            elif q1 in code_qs:
                n_code_false += 1

        n_chains_tot = sum(r["kind"] == "linked" for r in probe_rows)
        n_hard_tot = sum(r["kind"] == "hard_city" for r in probe_rows)
        n_code_tot = sum(r["kind"] == "code" for r in probe_rows)
        n_dist_tot = n_hard_tot + n_code_tot

        def _mean_or_0(xs: list[float]) -> float:
            finite = [x for x in xs if math.isfinite(x)]
            return round(float(np.mean(finite)), 4) if finite else None

        diag = {
            "n_probed": len(c1_qs),
            "probe_rows": probe_rows,
            "n_linked_probed": n_chains_tot,
            "n_unlinked_probed": n_dist_tot,
            "n_hard_city_probed": n_hard_tot,
            "n_code_probed": n_code_tot,
            "n_joint_exact_accepted": n_joint_exact,
            "joint_precision_pct": 100.0 * n_joint_exact / len(accepted) if accepted and audit_ground_truth else None,
            "n_accepted": len(accepted),
            "n_true_chains_accepted": n_true_acc,
            "true_chain_recall_pct": round(100.0 * n_true_acc / n_chains_tot, 2) if n_chains_tot else None,
            "n_true_chains_exact_c": n_true_exact_c,
            "rem_chain_accuracy_pct": round(100.0 * n_true_exact_c / max(1, len(accepted)), 2) if accepted else 0.0,
            "n_false_chains_accepted": n_hard_false + n_code_false,
            "false_chain_rate_pct": round(100.0 * (n_hard_false + n_code_false) / n_dist_tot, 2) if n_dist_tot else None,
            "hard_city_false_chain_pct": round(100.0 * n_hard_false / n_hard_tot, 2) if n_hard_tot else None,
            "code_false_chain_pct": round(100.0 * n_code_false / n_code_tot, 2) if n_code_tot else None,
            "dist_separation": {
                "true_chains": {
                    "mean_logp": _mean_or_0(stats_true["logp"]),
                    "mean_margin": _mean_or_0(stats_true["margin"]),
                    "mean_entropy": _mean_or_0(stats_true["ent"]),
                },
                "hard_city_distractors": {
                    "mean_logp": _mean_or_0(stats_hard["logp"]),
                    "mean_margin": _mean_or_0(stats_hard["margin"]),
                    "mean_entropy": _mean_or_0(stats_hard["ent"]),
                },
                "code_distractors": {
                    "mean_logp": _mean_or_0(stats_code["logp"]),
                    "mean_margin": _mean_or_0(stats_code["margin"]),
                    "mean_entropy": _mean_or_0(stats_code["ent"]),
                },
            },
            "sample_accepted": [
                {"a": x["subject_a"], "b_hat": x["b_hat"], "c_hat": x["c_hat"], "margin2": x["hop2_conf"]["min_margin"]}
                for x in accepted[:5]
            ],
        }
        return accepted, diag

    @transactional_sleep
    def sleep_rem_svd_kl(
        self,
        tok,
        wt_bg_ids: torch.Tensor,
        kl_anchors: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]],
        enable_rem: bool = True,
        match_rem_budget: bool = False,
        heldout_questions: frozenset[str] = frozenset(),
        rem_min_logp: float = -0.35,
        rem_min_margin: float = 2.5,
        rem_max_entropy: float = 0.85,
        rem_min_hop1_margin: float = 1.0,
        rem_repeat: int = 1,
        seed: int = 42,
        bsz_bg: int = 2,
        audit_ground_truth: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """
        Sleep 2 Consolidation (identical SVD + KL engine for NREM-only vs Associative REM+NREM):
          1. Generates standard NREM dreams on unlabeled current + past prompts.
          2. For Sleep 2, probes in both arms and synthesizes
             generic self-authored REM associative bridge dreams (`A -> C_hat`) — ZERO external
             labels. The NREM arm substitutes repeated NREM rows for the eligible REM rows.
          3. Reverts Wake-2 sparse `W_down` slots, SVD-seeds FP32 low-rank `(W_gate, W_up, W_down)`
             adapters, optimizes `L_dream + lambda_kl * KL_topK_plus_other(K=64)` on NREM (+ REM) dreams,
             merges in-place, recalibrates `bg_e2`, and WIPES 100% of Wake slots (`usage_count = 0`).
        """
        t0 = time.time()
        cycle_idx = len(self.sleep_events) + 1
        was_training = self.model.training
        rng = random.Random(seed + 1000 * cycle_idx)
        eos = tok.eos_token or ""

        # 1. Standard NREM teacher dreaming (ZERO ground-truth labels!)
        cur_prompts = list(dict.fromkeys(self._cycle_prompts))
        if len(cur_prompts) > self.cfg.max_dreams_current:
            cur_prompts = rng.sample(cur_prompts, self.cfg.max_dreams_current)
        past_sample = list(dict.fromkeys(self._past_prompts))
        if len(past_sample) > self.cfg.max_dreams_past:
            past_sample = rng.sample(past_sample, self.cfg.max_dreams_past)
        nrem_prompts = cur_prompts + past_sample

        dream_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        n_nrem_dreams = 0
        if nrem_prompts:
            self.model.eval()
            nrem_outs = batched_generate(
                self.model,
                tok,
                nrem_prompts,
                max_new_tokens=self.cfg.dream_max_new_tokens,
                bsz=min(32, max(1, len(nrem_prompts))),
            )
            for p_str, y_str in zip(nrem_prompts, nrem_outs):
                y_clean = y_str.strip().split("\n")[0].strip()
                if has_thinking_tag(y_str) or not y_clean:
                    continue
                p_ids = tok(p_str, add_special_tokens=False).input_ids
                f_ids = tok(p_str + y_clean + eos, add_special_tokens=False).input_ids
                if len(f_ids) <= len(p_ids):
                    continue
                inp = torch.tensor([f_ids], dtype=torch.long)
                lbl = inp.clone()
                lbl[:, : len(p_ids)] = -100
                dream_pairs.append((inp, lbl))
                n_nrem_dreams += 1

        # 2. Probe both Sleep-2 arms and apply the holdout after confidence gating.
        rem_diag: Optional[dict[str, Any]] = None
        n_rem_dreams = 0
        n_nrem_repeats = 0
        rem_rows = []
        if enable_rem or match_rem_budget:
            accepted_bridges, rem_diag = self.discover_rem_bridges_blind(
                tok,
                min_logp=rem_min_logp,
                min_margin=rem_min_margin,
                max_entropy=rem_max_entropy,
                min_hop1_margin=rem_min_hop1_margin,
                bsz=24,
                audit_ground_truth=audit_ground_truth,
            )
            for _rep in range(max(1, rem_repeat)):
                for br in accepted_bridges:
                    if br["q1"] in heldout_questions:
                        continue
                    rem_qs = synthesize_rem_bridge_prompts(br["subject_a"], br["b_hat"])
                    c_hat = br["c_hat"]
                    for rq in rem_qs:
                        p_str = make_qa_prompt(tok, rq)
                        p_ids = tok(p_str, add_special_tokens=False).input_ids
                        f_ids = tok(p_str + c_hat + eos, add_special_tokens=False).input_ids
                        if len(f_ids) <= len(p_ids):
                            continue
                        inp = torch.tensor([f_ids], dtype=torch.long)
                        lbl = inp.clone()
                        lbl[:, : len(p_ids)] = -100
                        rem_rows.append((br["q1"], inp, lbl))
            if enable_rem:
                dream_pairs.extend((inp, lbl) for _, inp, lbl in rem_rows)
                n_rem_dreams = len(rem_rows)
            elif rem_rows:
                if not dream_pairs:
                    raise RuntimeError("Cannot match the REM budget without any NREM dreams")
                n_nrem_repeats = len(rem_rows)
                repeat_pool = list(dream_pairs)
                random.Random(seed + 3000 * cycle_idx).shuffle(repeat_pool)
                dream_pairs.extend(repeat_pool[i % len(repeat_pool)] for i in range(n_nrem_repeats))
            for row in rem_diag.get("probe_rows", []):
                row["heldout"] = row["q1"] in heldout_questions
                row["rem_dream_rows"] = sum(row["q1"] == q for q, _, _ in rem_rows) if enable_rem else 0
            rem_diag["n_linked_with_rem_dreams"] = sum(
                row["kind"] == "linked" and row["rem_dream_rows"] > 0 for row in rem_diag.get("probe_rows", [])
            )
            rem_diag["n_linked_heldout_accepted"] = sum(
                row["kind"] == "linked" and row["heldout"] and row["accepted"]
                for row in rem_diag.get("probe_rows", [])
            )

        # 3. SVD-initialized + KL-anchored neocortical consolidation (exact match to SleepWONMController)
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
                    touched = sorted(self._cycle_touched_cols[li])
                    init_B: Optional[torch.Tensor] = None
                    init_A: Optional[torch.Tensor] = None

                    if touched:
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

                    down_m.weight.data.copy_(w0_cpu.to(device=self.device, dtype=down_m.weight.dtype))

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
                        b_loss = 0.0
                        valid_b = 0
                        for inp_c, lbl_c in batch:
                            loss_d = self.model(
                                input_ids=inp_c.to(self.device), labels=lbl_c.to(self.device), use_cache=False
                            ).loss
                            lv = float(loss_d.item())
                            if not math.isfinite(lv):
                                raise FloatingPointError("Nonfinite Sleep dream loss")
                            (loss_d / float(len(batch))).backward()
                            b_loss += lv
                            valid_b += 1

                        if valid_b == 0:
                            continue
                        avg_d = b_loss / float(valid_b)
                        if dream_loss_first is None:
                            dream_loss_first = avg_d
                        dream_loss_last = avg_d

                        if kl_anchors and self.cfg.lambda_kl > 0.0:
                            anc_ids, anc_idx, anc_lp, has_other = kl_anchors[anchor_idx % len(kl_anchors)]
                            anchor_idx += 1
                            stu_logits = self.model(input_ids=anc_ids.to(self.device), use_cache=False).logits[:, :-1, :].float()
                            idx = anc_idx.to(self.device)
                            stu_logp = coarsened_log_probs(stu_logits, idx, has_other)
                            anc_lp_d = anc_lp.to(self.device)
                            kl_val = F.kl_div(stu_logp, anc_lp_d, log_target=True, reduction="none").sum(-1).mean()
                            kv = float(kl_val.item())
                            if not math.isfinite(kv):
                                raise FloatingPointError("Nonfinite coarsened anchor KL")
                            (self.cfg.lambda_kl * kl_val).backward()
                            kl_loss_last = kv

                        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0, error_if_nonfinite=True)
                        opt.step()
                        n_opt_steps += 1
                del opt
            if self.cfg.sleep_epochs > 0 and not n_opt_steps:
                raise RuntimeError("Sleep completed zero optimizer updates")
            with torch.no_grad():
                for _, _, ad in wrapped_records:
                    base = ad.merge_into_base()
                    if not torch.isfinite(base.weight).all():
                        raise FloatingPointError("Nonfinite merged Sleep weight")
        finally:
            for mlp, attr, ad in wrapped_records:
                setattr(mlp, attr, ad.base)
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

        # Recalibrate bg_e2 and WIPE 100% of Wake slots (`usage_count = 0`)
        new_bg = measure_bg_energy(self.model, wt_bg_ids, bsz=bsz_bg)
        if not torch.isfinite(new_bg).all():
            raise FloatingPointError("Nonfinite Sleep calibration")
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
            "kind": "rem_nrem_svd_kl" if enable_rem else "nrem_svd_kl",
            "n_nrem_dreams": n_nrem_dreams + n_nrem_repeats,
            "n_nrem_repeats": n_nrem_repeats,
            "dream_input_tokens_per_epoch": sum(inp.numel() for inp, _ in dream_pairs),
            "prompt_buffer_bytes": sum(len(q.encode("utf-8")) for buffer in (
                self._c1_unlabeled_questions, self._cycle_prompts, self._past_prompts,
            ) for q in buffer),
            "rem_prompt_buffer_bytes": sum(len(q.encode("utf-8")) for q in self._c1_unlabeled_questions),
            "rem_supervision": "unlabeled-question-buffered, zero external answer labels, with a benchmark holdout mask",
            "n_rem_dreams": n_rem_dreams,
            "n_total_dreams": len(dream_pairs),
            "n_opt_steps": n_opt_steps,
            "mean_svd_energy_retained": round(float(np.mean(svd_energies)), 4) if svd_energies else 0.0,
            "dream_loss_first": round(dream_loss_first, 4) if dream_loss_first is not None else 0.0,
            "dream_loss_last": round(dream_loss_last, 4),
            "kl_anchor_last": round(kl_loss_last, 5),
            "rem_audit": rem_diag,
            "sleep_sec": round(time.time() - t0, 2),
        }
        self.sleep_events.append(ev)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return ev


# ---------------------------------------------------------------------------
# Full Evaluation Suite (Direct q_ac, Unseen Paraphrase q_ac_para, CoT, A->B,
# B->C, Distractors, MMLU-285, Exact WikiText PPL & KL)
# ---------------------------------------------------------------------------
def coarsened_log_probs(logits: torch.Tensor, idx: torch.Tensor, has_other: bool) -> torch.Tensor:
    top = logits.gather(-1, idx).double()
    if has_other:
        other = logits.scatter(-1, idx, -torch.inf).logsumexp(-1, keepdim=True)
        top = torch.cat((top, other), dim=-1)
    return F.log_softmax(top, dim=-1)


@torch.no_grad()
def cache_topk_anchor_logprobs(model: nn.Module, ids: torch.Tensor, top_k_vocab: int = 64) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]]:
    model.eval()
    device = next(model.parameters()).device
    anchors = []
    for row in ids.split(1):
        logits = model(input_ids=row.to(device), use_cache=False).logits[:, :-1, :].float()
        k = min(top_k_vocab, logits.shape[-1])
        idx = logits.topk(k, dim=-1).indices
        has_other = k < logits.shape[-1]
        anchors.append((row.cpu(), idx.cpu(), coarsened_log_probs(logits, idx, has_other).cpu(), has_other))
    return anchors


def eval_rem_2hop(
    model: nn.Module,
    tok,
    ds: dict[str, Any],
    mmlu_items: list[dict[str, Any]],
    wt_val_ids: torch.Tensor,
    base_lp_cache: list[torch.Tensor],
    eval_bsz: int = 24,
    heldout_questions: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    chains = ds["chains"]

    # 1. Hop-1 A -> B & Hop-2 B -> C
    ab_res = eval_qa_list(model, tok, [{"q": c["q_ab"], "aliases": c["aliases_ab"]} for c in chains], q_key="q", bsz=eval_bsz)
    bc_res = eval_qa_list(model, tok, [{"q": c["q_bc"], "aliases": c["aliases_bc"]} for c in chains], q_key="q", bsz=eval_bsz)

    # 2. Direct Zero-CoT 2-Hop A -> C (canonical q_ac)
    ac_preds = batched_generate(model, tok, [make_qa_prompt(tok, c["q_ac"]) for c in chains], max_new_tokens=16, bsz=eval_bsz)
    ac_cont, ac_f1s, ac_ems = [], [], []
    sample_ac_direct: list[dict[str, Any]] = []
    for idx, (c, p) in enumerate(zip(chains, ac_preds)):
        f1, _ = token_f1(p, c["aliases_ac"])
        ac_f1s.append(f1)
        ac_ems.append(exact_alias(p, c["aliases_ac"]))
        ac_cont.append(contains_answer(p, c["aliases_ac"]))
        if idx < 5:
            sample_ac_direct.append({"org": c["org"], "city_b": c["city"], "gold_c": c["pact"], "pred": p})

    # 3. Unseen Paraphrased Direct Zero-CoT 2-Hop A -> C (q_ac_para, NEVER seen during REM dreaming!)
    acp_preds = batched_generate(model, tok, [make_qa_prompt(tok, c["q_ac_para"]) for c in chains], max_new_tokens=16, bsz=eval_bsz)
    acp_cont, acp_f1s, acp_ems = [], [], []
    sample_ac_para: list[dict[str, Any]] = []
    for idx, (c, p) in enumerate(zip(chains, acp_preds)):
        f1, _ = token_f1(p, c["aliases_ac"])
        acp_f1s.append(f1)
        acp_ems.append(exact_alias(p, c["aliases_ac"]))
        acp_cont.append(contains_answer(p, c["aliases_ac"]))
        if idx < 5:
            sample_ac_para.append({"org": c["org"], "gold_c": c["pact"], "pred": p})

    # 4. Strict post-'Answer:' CoT 2-Hop A -> C
    cot_preds = batched_generate(model, tok, [make_cot_qa_prompt(tok, c["q_ac"]) for c in chains], max_new_tokens=80, bsz=eval_bsz)
    cot_cont, cot_f1s, cot_ems = [], [], []
    sample_ac_cot: list[dict[str, Any]] = []
    for idx, (c, p) in enumerate(zip(chains, cot_preds)):
        ext = extract_final_cot_answer(p)
        cot_ems.append(exact_alias(ext, c["aliases_ac"]))
        cot_cont.append(contains_answer(ext, c["aliases_ac"]))
        cot_f1s.append(token_f1(ext, c["aliases_ac"])[0])
        if idx < 5:
            sample_ac_cot.append({"org": c["org"], "gold_c": c["pact"], "extracted": ext, "raw": p})

    # 5. Distractor retention (Cycle 1 hard-city + code, and Cycle 2)
    c1_dist_f1 = eval_qa_list(model, tok, ds["c1_distractors"], q_key="q", bsz=eval_bsz)["f1"]
    c2_dist_f1 = eval_qa_list(model, tok, ds["c2_distractors"], q_key="q", bsz=eval_bsz)["f1"]

    # 6. MMLU-285 + exact full-vocab WikiText PPL & KL
    mmlu_acc = eval_mmlu(model, tok, mmlu_items, bsz=8) if mmlu_items else 0.0
    wt_ppl, wt_kl = eval_wt_ppl_and_kl(model, wt_val_ids, base_lp_cache, bsz=2)

    held = [i for i, c in enumerate(chains) if c["q_ab"] in heldout_questions]
    reinforced = [i for i, c in enumerate(chains) if c["q_ab"] not in heldout_questions]
    groups = {
        f"all_{len(chains)}": list(range(len(chains))),
        f"rem_consolidated_{len(reinforced)}": reinforced,
        f"rem_heldout_{len(held)}": held,
    }
    metrics = {"ac_direct_em": ac_ems, "ac_para_direct_em": acp_ems, "ac_cot_strict_em": cot_ems}
    split_scores = {
        name: {"n": len(indices), **{
            key: round(100 * sum(scores[i] for i in indices) / len(indices), 2) if indices else None
            for key, scores in metrics.items()
        }} for name, indices in groups.items()
    }

    return {
        "em_by_rem_split": split_scores,
        **{key: split_scores[f"all_{len(chains)}"][key] for key in metrics},
        "ab_f1": ab_res["f1"],
        "ab_em": ab_res["em"],
        "bc_f1": bc_res["f1"],
        "bc_em": bc_res["em"],
        "ac_direct_pct": round(100.0 * float(np.mean(ac_cont)), 2),
        "ac_direct_f1": round(100.0 * float(np.mean(ac_f1s)), 2),
        "ac_para_direct_pct": round(100.0 * float(np.mean(acp_cont)), 2),
        "ac_para_direct_f1": round(100.0 * float(np.mean(acp_f1s)), 2),
        "ac_cot_pct": round(100.0 * float(np.mean(cot_cont)), 2),
        "ac_cot_f1": round(100.0 * float(np.mean(cot_f1s)), 2),
        "c1_dist_f1": c1_dist_f1,
        "c2_dist_f1": c2_dist_f1,
        "mmlu_285_pct": mmlu_acc,
        "wt_ppl": wt_ppl,
        "wt_kl": wt_kl,
        "sample_ac_direct": sample_ac_direct,
        "sample_ac_para": sample_ac_para,
        "sample_ac_cot": sample_ac_cot,
    }


def run_lora_cycle(
    model: nn.Module,
    tok,
    cycle_items: list[dict[str, str]],
    lr: float = 1.5e-4,
    bsz: int = 8,
    epochs: int = 8,
    stop_loss: float = 0.02,
    seed: int = 42,
    completed_steps: Optional[list[int]] = None,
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
    updates = 0
    try:
        for start in range(0, len(cycle_items), bsz):
            chunk = [encode_qa_pair(tok, x["q"], x["a"], device=device) for x in cycle_items[start : start + bsz]]
            for ep in range(epochs):
                opt.zero_grad(set_to_none=True)
                avg_l = 0.0
                for inp, lbl, _ in chunk:
                    loss = pm(input_ids=inp, labels=lbl, use_cache=False).loss / float(len(chunk))
                    lv = float(loss.item())
                    if not math.isfinite(lv):
                        raise FloatingPointError("Nonfinite LoRA minibatch")
                    avg_l += lv
                    loss.backward()
                torch.nn.utils.clip_grad_norm_(tr_params, 1.0, error_if_nonfinite=True)
                opt.step()
                updates += 1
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
        if not updates:
            raise RuntimeError("LoRA completed zero optimizer updates")
        merged = pm.merge_and_unload(safe_merge=True)
        if hasattr(merged, "disable_input_require_grads"):
            try:
                merged.disable_input_require_grads()
            except Exception:
                pass
        for p in merged.parameters():
            p.requires_grad_(False)
            p.grad = None
        merged.train(was_training)
        if completed_steps is not None:
            completed_steps.append(updates)
    except BaseException:
        if hasattr(pm, "disable_input_require_grads"):
            pm.disable_input_require_grads()
        if hasattr(pm, "gradient_checkpointing_disable"):
            pm.gradient_checkpointing_disable()
        pm.unload()
        model.train(was_training)
        raise
    finally:
        del opt
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return merged


# ---------------------------------------------------------------------------
# Fast CPU Self-Test (--self-test): 4/4 Checks
#   1. Zero contamination & unseen q_ac / q_ac_para disjointness
#   2. Confidence filter rejects unlinked distractors (0% false_chain_rate!)
#   3. Full 2-cycle CPU smoke of v1_wonm_no_sleep, nrem_sleep_only, rem_sleep_wonm
#   4. Exact bitwise restore (torch.equal=True, base_self_KL < 1e-3) & JSON
# ---------------------------------------------------------------------------
def self_test_rem_sleep() -> int:
    t0 = time.perf_counter()
    print("=== WONM v2 Breakthrough C Self-Test: Associative REM Sleep 2-Hop Synthesis ===")

    # 1. Zero-contamination, 1-word B & C, hard unlinked-city disjointness, & unseen eval prompts
    ds = build_rem_benchmark_dataset()
    assert len(ds["chains"]) == 30 and len(ds["c1_hard_city"]) == 25 and len(ds["c1_code"]) == 25
    assert len(ds["c1_distractors"]) == 50 and len(ds["c2_distractors"]) == 50

    orgs = {c["org"].lower() for c in ds["chains"]}
    cities = {c["city"].lower() for c in ds["chains"]}
    pacts = {c["pact"].lower() for c in ds["chains"]}
    hard_orgs = {d["org"].lower() for d in ds["c1_hard_city"]}
    hard_cities = {d["a"].lower() for d in ds["c1_hard_city"]}

    assert len(orgs) == 30 and len(cities) == 30 and len(pacts) == 30
    assert len(hard_orgs) == 25 and len(hard_cities) == 25
    assert not (orgs & cities) and not (cities & pacts) and not (orgs & pacts)
    assert not (cities & hard_cities) and not (orgs & hard_orgs) and not (pacts & hard_cities)
    assert all(len(c["city"].split()) == 1 and len(c["pact"].split()) == 1 for c in ds["chains"])

    # Verify Cycle 1 never sees Pact C, Cycle 2 never sees Org A, and REM NEVER sees q_ac or q_ac_para!
    for c in ds["chains"]:
        assert c["pact"].lower() not in c["q_ab"].lower() and c["pact"].lower() not in c["q_ab_para"].lower()
        assert "sovereign pact" not in c["q_ab"].lower() and "sovereign pact" not in c["q_ab_para"].lower()
        assert c["org"].lower() not in c["q_bc"].lower() and c["org"].lower() not in c["q_bc_para"].lower()
        rem_qs = [rq.lower() for rq in synthesize_rem_bridge_prompts(c["org"], c["city"])]
        assert c["q_ac"].lower() not in rem_qs, f"Canonical q_ac leaked into REM dreams: {c['q_ac']}"
        assert c["q_ac_para"].lower() not in rem_qs, f"Unseen q_ac_para leaked into REM dreams: {c['q_ac_para']}"

    # Verify strict post-'Answer:' CoT extractor (0 false positives)
    assert extract_final_cot_answer("It might be Cobalt, wait no. Answer: Falcon") == "Falcon"
    assert contains_answer(extract_final_cot_answer("Might be Cobalt. Answer: Falcon"), ["Cobalt"]) == 0.0
    assert extract_final_cot_answer("<think>check</think>Kestrel Bio -> Kyoto -> Cobalt. Answer: Cobalt") == "Cobalt"
    print("  [PASS 1/4] Zero-contamination (30 chains + 25 hard-city + 25 code C1 + 50 C2) & unseen q_ac/q_ac_para verified")

    assert extract_final_cot_answer("Reasoning only.\nCobalt") == ""
    assert extract_final_cot_answer("Answer:\nCobalt") == ""
    assert exact_alias(" COBALT. ", ["Cobalt"])
    assert not exact_alias("Cobalt or Falcon", ["Cobalt"])
    assert not exact_alias("v5.10", ["v51"])
    for hop in ("ab", "bc"):
        primary, views = wake_schedule(ds, hop, 42)
        assert len(set(primary)) == 80 and len(views) == 160
        assert all(set(view) == {"q", "a"} for view in views)
        assert len({view["q"] for view in views}) == 160

    teacher = torch.tensor([[2.0, 1.0, 0.0, -1.0]], dtype=torch.float64)
    student = torch.tensor([[0.5, 1.1, -0.4, 1.0]], dtype=torch.float64, requires_grad=True)
    ids = teacher.topk(2).indices
    teacher_lp = teacher.log_softmax(-1)
    student_lp = student.log_softmax(-1)
    teacher_coarse = coarsened_log_probs(teacher, ids, True)
    student_coarse = coarsened_log_probs(student, ids, True)
    torch.testing.assert_close(student_coarse.exp()[0, -1], student_lp.exp()[0, 2:].sum())
    coarse_kl = F.kl_div(student_coarse, teacher_coarse, log_target=True, reduction="sum")
    full_kl = F.kl_div(student_lp, teacher_lp, log_target=True, reduction="sum")
    assert 0 < coarse_kl < full_kl
    coarse_kl.backward()
    assert torch.isfinite(student.grad).all() and student.grad[0, 2:].abs().sum() > 0

    # 2. Blind Confidence Filter Falsification Verification (accepts sharp chains, rejects flat unlinked distractors!)
    sharp_h1 = {"text": "Kyoto", "mean_logp": -0.02, "min_margin": 6.5, "first_margin": 6.5, "mean_entropy": 0.08}
    sharp_h2 = {"text": "Cobalt", "mean_logp": -0.04, "min_margin": 5.8, "first_margin": 5.8, "mean_entropy": 0.12}
    flat_hard_city = {"text": "Alpha", "mean_logp": -1.40, "min_margin": 0.65, "first_margin": 0.65, "mean_entropy": 2.85}
    flat_code = {"text": "Unknown", "mean_logp": -0.10, "min_margin": 4.0, "first_margin": 4.0, "mean_entropy": 0.20}
    echo_same = {"text": "Kyoto", "mean_logp": -0.01, "min_margin": 7.0, "first_margin": 7.0, "mean_entropy": 0.05}
    assert is_confident_rem_chain(sharp_h1, sharp_h2) is True
    assert not is_confident_rem_chain(sharp_h1, {**sharp_h2, "mean_logp": -0.35001})
    assert not is_confident_rem_chain({**sharp_h1, "first_margin": float("nan")}, sharp_h2)
    assert is_confident_rem_chain(sharp_h1, flat_hard_city) is False
    assert is_confident_rem_chain(sharp_h1, flat_code) is False
    assert is_confident_rem_chain(sharp_h1, echo_same) is False

    # End-to-end blind `discover_rem_bridges_blind` check using a controlled logit oracle model!
    class _OracleTok:
        eos_token = "</s>"
        eos_token_id = 1
        pad_token_id = 0
        padding_side = "right"
        chat_template = None

        def __init__(self):
            self.vocab = ["<pad>", "</s>", "Kyoto", "Boston", "Cobalt", "NoiseA", "NoiseB", "NoiseC"]
            self.t2i = {w: i for i, w in enumerate(self.vocab)}

        def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
            if s == "\n" or s == "\n\n":
                return []
            # Tag the sequence with a deterministic prompt signature token ID in [10..99]
            if "Kestrel Bio" in s:
                return [10]
            if "Vortex Imaging" in s:
                return [11]
            if "Daemon Node-101" in s:
                return [12]
            if "governs Kyoto" in s:
                return [20]
            if "governs Boston" in s:
                return [21]
            return [22]

        def decode(self, ids, skip_special_tokens: bool = True) -> str:
            vals = ids.tolist() if isinstance(ids, torch.Tensor) else list(ids)
            return " ".join(self.vocab[int(v)] for v in vals if 0 <= int(v) < len(self.vocab) and (not skip_special_tokens or int(v) > 1))

        def __call__(self, text, return_tensors=None, padding=False, truncation=False, max_length=512, add_special_tokens=False):
            seqs = [self.encode(t) for t in ([text] if isinstance(text, str) else text)]
            return {"input_ids": torch.tensor(seqs, dtype=torch.long)}

    class _OracleLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([nn.Module()])
            self.model.layers[0].mlp = nn.Module()
            self.model.layers[0].mlp.gate_proj = nn.Linear(4, 4, bias=False)
            self.model.layers[0].mlp.up_proj = nn.Linear(4, 4, bias=False)
            self.model.layers[0].mlp.down_proj = nn.Linear(4, 4, bias=False)

        def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
            b, t = input_ids.shape
            logits = torch.zeros((b, t, 8), dtype=torch.float32)
            for bi in range(b):
                code = int(input_ids[bi, 0].item())
                if t >= 2:
                    logits[bi, -1, 1] = 10.0  # Emit EOS after 1 answer token
                elif code == 10:
                    logits[bi, -1, 2] = 9.0   # Kestrel Bio -> Kyoto (sharp!)
                elif code == 11:
                    logits[bi, -1, 3] = 9.0   # Vortex Imaging -> Boston (sharp hard unlinked city!)
                elif code == 12:
                    logits[bi, -1, 5] = 9.0   # Daemon Node-101 -> NoiseA
                elif code == 20:
                    logits[bi, -1, 4] = 9.0   # governs Kyoto -> Cobalt (sharp true chain!)
                else:
                    # governs Boston / NoiseA -> FLAT uncertain distribution (no Cycle-2 memory!)
                    logits[bi, -1, 4:8] = torch.tensor([0.3, 0.2, 0.1, 0.0])
            return types.SimpleNamespace(logits=logits)

    otok = _OracleTok()
    omodel = _OracleLM()
    octrl = REMSleepWONMController(omodel, SleepWONMConfig(top_k=2))
    octrl.record_cycle1_unlabeled_question(ds["chains"][0]["q_ab"])
    octrl.record_cycle1_unlabeled_question(ds["c1_hard_city"][0]["q"])
    octrl.record_cycle1_unlabeled_question(ds["c1_code"][0]["q"])
    mini_gt = {
        "chains": [ds["chains"][0]],
        "c1_hard_city": [ds["c1_hard_city"][0]],
        "c1_code": [ds["c1_code"][0]],
    }
    acc_o, diag_o = octrl.discover_rem_bridges_blind(otok, audit_ground_truth=mini_gt)
    assert diag_o["joint_precision_pct"] == 100.0
    assert diag_o["n_linked_probed"] == 1 and diag_o["n_unlinked_probed"] == 2
    assert diag_o["probe_rows"][0]["joint_exact"]
    assert len(acc_o) == 1 and acc_o[0]["subject_a"] == "Kestrel Bio" and acc_o[0]["c_hat"] == "Cobalt"
    assert diag_o["true_chain_recall_pct"] == 100.0 and diag_o["false_chain_rate_pct"] == 0.0
    assert diag_o["hard_city_false_chain_pct"] == 0.0 and diag_o["code_false_chain_pct"] == 0.0
    print("  [PASS 2/4] Blind REM confidence filter verified (100% true-chain recall, 0.0% false_chain_rate on hard unlinked city & code distractors)")

    # 3. Full 2-cycle CPU smoke across v1_wonm_no_sleep, nrem_sleep_only, and rem_sleep_wonm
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
            return [] if s in ("\n", "\n\n") else self._enc_one(s)

        def decode(self, ids, skip_special_tokens: bool = True) -> str:
            vals = ids.tolist() if isinstance(ids, torch.Tensor) else list(ids)
            chars = [chr(65 + (int(v) % 26)) for v in vals if not skip_special_tokens or int(v) > 1]
            return "".join(chars[:6]) or "Tok"

        def __call__(self, text, return_tensors=None, padding=False, truncation=False, max_length=256, add_special_tokens=False):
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
        def __init__(self, d: int = 24, d_ff: int = 64, n_layers: int = 3):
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

    model = _TinyLM(d=24, d_ff=64, n_layers=3).to(torch.bfloat16)
    tok = _StubTok()
    snap = snapshot_state(model)
    wt_bg = torch.randint(2, vocab - 2, (4, 16))
    wt_val = torch.randint(2, vocab - 2, (4, 16))
    init_bg = measure_bg_energy(model, wt_bg, bsz=2)
    base_lp = cache_base_wt_logprobs(model, wt_val, kl_chunks=4, bsz=2)
    kl_anc = cache_topk_anchor_logprobs(model, wt_bg, top_k_vocab=16)
    mmlu_tiny = [{"subject": "s", "question": "Q", "choices": ["a", "b", "c", "d"], "answer": 0}]

    tiny_ds = {
        "chains": ds["chains"][:2],
        "c1_hard_city": ds["c1_hard_city"][:1],
        "c1_code": ds["c1_code"][:1],
        "c1_distractors": ds["c1_hard_city"][:1] + ds["c1_code"][:1],
        "c2_distractors": ds["c2_distractors"][:2],
    }
    c1_tiny = [{"q": c["q_ab"], "a": c["a_ab"]} for c in tiny_ds["chains"]] + [
        {"q": d["q"], "a": d["a"]} for d in tiny_ds["c1_distractors"]
    ]
    c2_tiny = [{"q": c["q_bc"], "a": c["a_bc"]} for c in tiny_ds["chains"]] + [
        {"q": d["q"], "a": d["a"]} for d in tiny_ds["c2_distractors"]
    ]
    p_prefix = compute_prompt_prefix_len(tok)

    held_tiny = frozenset({tiny_ds["chains"][0]["q_ab"]})
    budget_tiny = {}
    ev_last = None
    for arm in ("v1_wonm_no_sleep", "nrem_sleep_only", "rem_sleep_wonm"):
        restore_state(model, snap)
        cfg = SleepWONMConfig(
            mode="v2_sleep_svd_kl" if arm != "v1_wonm_no_sleep" else "v1_hard_c1",
            top_k=9,
            step_scale=0.35,
            max_lr=0.80,
            per_layer_norm=True,
            steps_per_example=2,
            stop_loss=0.02,
            c_max=1,
            alloc_policy="per_layer",
            scale_by_weight_rms=True,
            sleep_rank=4,
            sleep_epochs=1,
            sleep_bsz=2,
            sleep_lr=2e-4,
            lambda_kl=5.0,
            dream_max_new_tokens=4,
        )
        ctrl = REMSleepWONMController(model, cfg)
        ctrl.set_background_energy(init_bg)
        for item in c1_tiny:
            inp, lbl, _ = encode_qa_pair(tok, item["q"], item["a"], device=ctrl.device)
            ctrl.learn_example(inp, lbl, prompt_start=min(p_prefix, max(0, inp.shape[1] - 2)), prompt_text=make_qa_prompt(tok, item["q"]))
            ctrl.record_cycle1_unlabeled_question(item["q"])
        if arm in ("nrem_sleep_only", "rem_sleep_wonm"):
            s1 = ctrl.sleep_rem_svd_kl(tok, wt_bg, kl_anc, enable_rem=False, seed=42, bsz_bg=2)
            assert s1["n_nrem_dreams"] > 0 and s1["n_rem_dreams"] == 0 and int((ctrl.usage_count > 0).sum().item()) == 0
        for item in c2_tiny:
            inp, lbl, _ = encode_qa_pair(tok, item["q"], item["a"], device=ctrl.device)
            ctrl.learn_example(inp, lbl, prompt_start=min(p_prefix, max(0, inp.shape[1] - 2)), prompt_text=make_qa_prompt(tok, item["q"]))
        if arm in ("nrem_sleep_only", "rem_sleep_wonm"):
            # Relax the gate on the untrained stub to exercise both replay branches.
            s2 = ctrl.sleep_rem_svd_kl(
                tok, wt_bg, kl_anc, enable_rem=arm == "rem_sleep_wonm",
                match_rem_budget=arm == "nrem_sleep_only", heldout_questions=held_tiny,
                rem_min_logp=-10.0, rem_min_margin=-1.0, rem_max_entropy=20.0,
                rem_min_hop1_margin=-1.0, seed=42, bsz_bg=2, audit_ground_truth=tiny_ds,
            )
            assert s2["prompt_buffer_bytes"] >= s2["rem_prompt_buffer_bytes"] > 0
            rows = s2["rem_audit"]["probe_rows"]
            assert len(rows) == len(c1_tiny)
            assert sum(row["heldout"] for row in rows) == 1
            assert all(row["rem_dream_rows"] == 0 for row in rows if row["heldout"])
            budget_tiny[arm] = (s2["n_total_dreams"], s2["n_opt_steps"])
            if arm == "rem_sleep_wonm":
                assert s2["n_rem_dreams"] > 0
            else:
                assert s2["n_rem_dreams"] == 0 and s2["n_nrem_repeats"] > 0
            assert int((ctrl.usage_count > 0).sum().item()) == 0
        else:
            assert int((ctrl.usage_count > 0).sum().item()) == (len(c1_tiny) + len(c2_tiny)) * 9

        ev_last = eval_rem_2hop(model, tok, tiny_ds, mmlu_tiny, wt_val, base_lp,
                                eval_bsz=4, heldout_questions=held_tiny)
        splits = ev_last["em_by_rem_split"]
        assert {k: v["n"] for k, v in splits.items()} == {
            "all_2": 2, "rem_consolidated_1": 1, "rem_heldout_1": 1,
        }
        assert math.isfinite(ev_last["wt_kl"]) and ev_last["wt_kl"] >= 0.0
        for mod in model.modules():
            assert not isinstance(mod, _LowRankLinearAdapter)
    print("  [PASS 3/4] Full 2-cycle CPU smoke verified across v1_wonm_no_sleep, nrem_sleep_only, & rem_sleep_wonm (lambda_kl=5.0)")

    # 4. Exact bitwise restore & JSON serialization
    restore_state(model, snap)
    for k, p in model.state_dict().items():
        assert torch.equal(p, snap[k]), f"Bitwise restore mismatch on {k}"
    _ppl_u, kl_u = eval_wt_ppl_and_kl(model, wt_val, base_lp, bsz=2)
    assert len(set(budget_tiny.values())) == 1
    assert kl_u < 1e-3
    with tempfile.TemporaryDirectory() as tmpd:
        p = Path(tmpd) / "rem_smoke.json"
        with open(p, "w") as f:
            json.dump({"eval": ev_last, "rem_audit": diag_o}, f, indent=2)
        assert json.loads(p.read_text())["rem_audit"]["false_chain_rate_pct"] == 0.0
    print(f"  [PASS 4/4] Exact bitwise restore (torch.equal=True, base_self_KL={kl_u:.5f}) & JSON verified")
    print(f"=== SELF-TEST PASS in {time.perf_counter() - t0:.2f}s ===")
    return 0


# ---------------------------------------------------------------------------
# Full GPU Benchmark Runner (4 Arms Head-to-Head on RTX 3060 / 12 GB VRAM Safe)
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="WONM v2 Breakthrough C: Associative REM Sleep 2-Hop Synthesis")
    ap.add_argument("--self-test", action="store_true", help="Run 4/4 CPU self-test & falsification checks")
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--workdir", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--methods", default="lora_mb8,v1_wonm_no_sleep,nrem_sleep_only,rem_sleep_wonm")
    ap.add_argument("--top-k", type=int, default=512)
    ap.add_argument("--holdout-rem-chains", type=int, default=10)
    ap.add_argument("--step-scale", type=float, default=0.40)
    ap.add_argument("--max-lr", type=float, default=1.0)
    ap.add_argument("--steps-per-example", type=int, default=6)
    ap.add_argument("--stop-loss", type=float, default=0.02)
    ap.add_argument("--sleep-rank", type=int, default=32)
    ap.add_argument("--sleep-epochs", type=int, default=5)
    ap.add_argument("--sleep-bsz", type=int, default=4)
    ap.add_argument("--sleep-lr", type=float, default=1e-4)
    ap.add_argument("--lambda-kl", type=float, default=5.0)
    ap.add_argument("--rem-min-logp", type=float, default=-0.35)
    ap.add_argument("--rem-min-margin", type=float, default=2.5)
    ap.add_argument("--rem-max-entropy", type=float, default=0.85)
    ap.add_argument("--rem-min-hop1-margin", type=float, default=1.0)
    ap.add_argument("--rem-repeat", type=int, default=2, help="Replay multiplicity of accepted REM dreams during Sleep 2")
    ap.add_argument("--lora-lr", type=float, default=1.5e-4)
    ap.add_argument("--lora-bsz", type=int, default=8)
    ap.add_argument("--lora-epochs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="", help="Optional explicit JSON output path")
    args = ap.parse_args()
    if not 0 <= args.holdout_rem_chains <= len(CHAIN_TRIPLES):
        ap.error(f"--holdout-rem-chains must be between 0 and {len(CHAIN_TRIPLES)}")

    if args.self_test:
        return self_test_rem_sleep()

    from transformers import AutoTokenizer

    tag = args.model.replace("/", "_").lower()
    res_dir = Path(args.workdir) / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    bg_path = res_dir / f"bg_sleep_{tag}.pt"
    out_path = Path(args.out) if args.out else res_dir / f"rem_sleep_2hop_{tag}.json"

    print(
        f"Loading {args.model} for Breakthrough C: Associative REM Sleep 2-Hop Synthesis "
        f"(lambda_kl={args.lambda_kl}, rem_margin>={args.rem_min_margin})...",
        flush=True,
    )
    tok = AutoTokenizer.from_pretrained(args.model)
    check_answer_prefix(args.model, tok)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = load_causal_lm(args.model, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    device = next(model.parameters()).device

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

    ds = build_rem_benchmark_dataset()

    c1_questions, c1_items = wake_schedule(ds, "ab", args.seed)
    _, c2_items = wake_schedule(ds, "bc", args.seed + 1)
    heldout = frozenset(random.Random(args.seed + 2000).sample(
        [c["q_ab"] for c in ds["chains"]], args.holdout_rem_chains,
    ))

    base_ev = eval_rem_2hop(model, tok, ds, mmlu_items, wt_val_ids, base_lp_cache, heldout_questions=heldout)
    print(
        f"[BASE] A->B={base_ev['ab_f1']}% | B->C={base_ev['bc_f1']}% | "
        f"Direct A->C EM={base_ev['ac_direct_em']}% | UnseenPara A->C EM={base_ev['ac_para_direct_em']}% | "
        f"CoT A->C EM={base_ev['ac_cot_strict_em']}% | MMLU={base_ev['mmlu_285_pct']}% | KL={base_ev['wt_kl']:.5f}",
        flush=True,
    )

    results: dict[str, Any] = {
        "model": args.model,
        "version": "rem_sleep_2hop_v2",
        "config": {
            "top_k": args.top_k,
            "holdout_rem_chains": args.holdout_rem_chains,
            "rem_heldout_questions": sorted(heldout),
            "step_scale": args.step_scale,
            "max_lr": args.max_lr,
            "steps_per_example": args.steps_per_example,
            "stop_loss": args.stop_loss,
            "sleep_rank": args.sleep_rank,
            "sleep_epochs": args.sleep_epochs,
            "sleep_bsz": args.sleep_bsz,
            "sleep_lr": args.sleep_lr,
            "lambda_kl": args.lambda_kl,
            "rem_min_logp": args.rem_min_logp,
            "rem_min_margin": args.rem_min_margin,
            "rem_max_entropy": args.rem_max_entropy,
            "rem_min_hop1_margin": args.rem_min_hop1_margin,
            "rem_repeat": args.rem_repeat,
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

        if arm in ("v1_wonm_no_sleep", "nrem_sleep_only", "rem_sleep_wonm"):
            cfg = SleepWONMConfig(
                mode="v2_sleep_svd_kl" if arm != "v1_wonm_no_sleep" else "v1_hard_c1",
                top_k=args.top_k,
                step_scale=args.step_scale,
                max_lr=args.max_lr,
                per_layer_norm=True,
                steps_per_example=args.steps_per_example,
                stop_loss=args.stop_loss,
                c_max=1,
                bg_protect_quantile=0.85,
                alloc_policy="per_layer",
                scale_by_weight_rms=True,
                sleep_rank=args.sleep_rank,
                sleep_epochs=args.sleep_epochs,
                sleep_bsz=args.sleep_bsz,
                sleep_lr=args.sleep_lr,
                lambda_kl=args.lambda_kl,
            )
            ctrl = REMSleepWONMController(model, cfg)
            ctrl.set_background_energy(init_bg_e2)

            # Wake Cycle 1
            for item in c1_items:
                inp, lbl, _ = encode_qa_pair(tok, item["q"], item["a"], device=device)
                ctrl.learn_example(
                    inp,
                    lbl,
                    prompt_start=min(p_prefix, max(0, inp.shape[1] - 2)),
                    prompt_text=make_qa_prompt(tok, item["q"]),
                )
            for question in c1_questions:
                ctrl.record_cycle1_unlabeled_question(question)

            ev_pre_s1 = eval_rem_2hop(model, tok, ds, [], wt_val_ids, base_lp_cache, heldout_questions=heldout)
            print(
                f"  [{arm} PRE-SLEEP1] A->B={ev_pre_s1['ab_f1']:5.1f}% | C1_Dist={ev_pre_s1['c1_dist_f1']:5.1f}% | KL={ev_pre_s1['wt_kl']:.5f}",
                flush=True,
            )

            # Sleep 1 (NREM SVD+KL for nrem_sleep_only & rem_sleep_wonm)
            s1_ev = None
            ev_post_s1 = None
            if arm in ("nrem_sleep_only", "rem_sleep_wonm"):
                s1_ev = ctrl.sleep_rem_svd_kl(tok, wt_bg_ids, kl_anchors, enable_rem=False, seed=args.seed, bsz_bg=2)
                ev_post_s1 = eval_rem_2hop(model, tok, ds, [], wt_val_ids, base_lp_cache, heldout_questions=heldout)
                print(
                    f"  [{arm} POST-SLP1 ] A->B={ev_post_s1['ab_f1']:5.1f}% | C1_Dist={ev_post_s1['c1_dist_f1']:5.1f}% | "
                    f"KL={ev_post_s1['wt_kl']:.5f} | wake_slots={int((ctrl.usage_count > 0).sum().item())}",
                    flush=True,
                )

            # Wake Cycle 2
            for item in c2_items:
                inp, lbl, _ = encode_qa_pair(tok, item["q"], item["a"], device=device)
                ctrl.learn_example(
                    inp,
                    lbl,
                    prompt_start=min(p_prefix, max(0, inp.shape[1] - 2)),
                    prompt_text=make_qa_prompt(tok, item["q"]),
                )

            ev_pre_s2 = eval_rem_2hop(model, tok, ds, [], wt_val_ids, base_lp_cache, heldout_questions=heldout)
            print(
                f"  [{arm} PRE-SLEEP2] A->B={ev_pre_s2['ab_f1']:5.1f}% | B->C={ev_pre_s2['bc_f1']:5.1f}% | "
                f"Direct A->C EM={ev_pre_s2['ac_direct_em']:5.1f}% | Para A->C EM={ev_pre_s2['ac_para_direct_em']:5.1f}% | "
                f"KL={ev_pre_s2['wt_kl']:.5f}",
                flush=True,
            )

            # Sleep 2: NREM-only vs Associative REM+NREM!
            s2_ev = None
            if arm in ("nrem_sleep_only", "rem_sleep_wonm"):
                s2_ev = ctrl.sleep_rem_svd_kl(
                    tok,
                    wt_bg_ids,
                    kl_anchors,
                    enable_rem=(arm == "rem_sleep_wonm"),
                    match_rem_budget=(arm == "nrem_sleep_only"),
                    heldout_questions=heldout,
                    rem_min_logp=args.rem_min_logp,
                    rem_min_margin=args.rem_min_margin,
                    rem_max_entropy=args.rem_max_entropy,
                    rem_min_hop1_margin=args.rem_min_hop1_margin,
                    rem_repeat=args.rem_repeat,
                    seed=args.seed,
                    bsz_bg=2,
                    audit_ground_truth=ds,
                )
                if arm == "rem_sleep_wonm" and s2_ev["rem_audit"] is not None:
                    ra = s2_ev["rem_audit"]
                    print(
                        f"  [REM AUDIT] probed={ra['n_probed']} | accepted={ra['n_accepted']} | "
                        f"linked_acceptance={ra['true_chain_recall_pct']}% | joint_precision={ra['joint_precision_pct']}% | "
                        f"FALSE_CHAIN_RATE={ra['false_chain_rate_pct']}% "
                        f"(hard_city={ra['hard_city_false_chain_pct']}%, code={ra['code_false_chain_pct']}%) | "
                        f"margins(true={ra['dist_separation']['true_chains']['mean_margin']}, "
                        f"hard_city={ra['dist_separation']['hard_city_distractors']['mean_margin']})",
                        flush=True,
                    )

            final_ev = eval_rem_2hop(model, tok, ds, mmlu_items, wt_val_ids, base_lp_cache, heldout_questions=heldout)
            peak_gb = round(float(torch.cuda.max_memory_allocated() / 1e9), 2)
            sec = round(time.time() - t0, 1)
            print(
                f"[{arm:17s} FINAL] ({sec:5.1f}s) Direct A->C EM={final_ev['ac_direct_em']:5.1f}% | "
                f"UnseenPara A->C EM={final_ev['ac_para_direct_em']:5.1f}% | CoT A->C EM={final_ev['ac_cot_strict_em']:5.1f}% | "
                f"A->B={final_ev['ab_f1']:5.1f}% | B->C={final_ev['bc_f1']:5.1f}% | "
                f"C1_Dist={final_ev['c1_dist_f1']:5.1f}% | C2_Dist={final_ev['c2_dist_f1']:5.1f}% | "
                f"MMLU={final_ev['mmlu_285_pct']:5.1f}% | KL={final_ev['wt_kl']:.5f} | "
                f"wake_slots={int((ctrl.usage_count > 0).sum().item())} | VRAM={peak_gb:.2f}GB",
                flush=True,
            )
            results["arms"][arm] = {
                "sec": sec,
                "peak_vram_gb": peak_gb,
                "wake_slots_final": int((ctrl.usage_count > 0).sum().item()),
                "pre_sleep1": ev_pre_s1,
                "sleep1_event": s1_ev,
                "post_sleep1": ev_post_s1,
                "pre_sleep2": ev_pre_s2,
                "sleep2_event": s2_ev,
                "final": final_ev,
            }
        elif arm == "lora_mb8":
            model = run_lora_cycle(
                model, tok, c1_items, lr=args.lora_lr, bsz=args.lora_bsz, epochs=args.lora_epochs, stop_loss=args.stop_loss, seed=args.seed
            )
            ev_c1 = eval_rem_2hop(model, tok, ds, [], wt_val_ids, base_lp_cache, heldout_questions=heldout)
            print(f"  [lora_mb8 POST-C1   ] A->B={ev_c1['ab_f1']:5.1f}% | C1_Dist={ev_c1['c1_dist_f1']:5.1f}% | KL={ev_c1['wt_kl']:.5f}", flush=True)
            model = run_lora_cycle(
                model, tok, c2_items, lr=args.lora_lr, bsz=args.lora_bsz, epochs=args.lora_epochs, stop_loss=args.stop_loss, seed=args.seed + 10
            )
            final_ev = eval_rem_2hop(model, tok, ds, mmlu_items, wt_val_ids, base_lp_cache, heldout_questions=heldout)
            peak_gb = round(float(torch.cuda.max_memory_allocated() / 1e9), 2)
            sec = round(time.time() - t0, 1)
            print(
                f"[{arm:17s} FINAL] ({sec:5.1f}s) Direct A->C EM={final_ev['ac_direct_em']:5.1f}% | "
                f"UnseenPara A->C EM={final_ev['ac_para_direct_em']:5.1f}% | CoT A->C EM={final_ev['ac_cot_strict_em']:5.1f}% | "
                f"A->B={final_ev['ab_f1']:5.1f}% | B->C={final_ev['bc_f1']:5.1f}% | "
                f"C1_Dist={final_ev['c1_dist_f1']:5.1f}% | C2_Dist={final_ev['c2_dist_f1']:5.1f}% | "
                f"MMLU={final_ev['mmlu_285_pct']:5.1f}% | KL={final_ev['wt_kl']:.5f} | VRAM={peak_gb:.2f}GB",
                flush=True,
            )
            results["arms"][arm] = {
                "sec": sec,
                "peak_vram_gb": peak_gb,
                "post_cycle1": ev_c1,
                "final": final_ev,
            }
        else:
            raise ValueError(f"Unknown arm: {arm}")

        persist()

    if {"nrem_sleep_only", "rem_sleep_wonm"} <= results["arms"].keys():
        nrem, rem = (results["arms"][arm]["sleep2_event"] for arm in ("nrem_sleep_only", "rem_sleep_wonm"))
        keys = ("n_total_dreams", "n_opt_steps")
        results["sleep2_budget_matched"] = all(nrem[key] == rem[key] for key in keys)
        persist()
        if not results["sleep2_budget_matched"]:
            raise RuntimeError("Sleep 2 arms diverged in dream count or optimizer steps")

    print(f"\n=== BREAKTHROUGH C: ASSOCIATIVE REM SLEEP COMPLETE -> {out_path} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
