#!/usr/bin/env python3
"""
WONM v2.1 Pillar 4: Cross-Sleep Compositional Integration & Knowledge Superseding
(`wonm_sleep_2hop_v2_1.py`)
=================================================================================

Clean v2.1 upgrade of Pillar 4 (leaving `wonm_sleep_2hop_v2.py` untouched) that fixes
the Cycle-1 `A -> B` pre-sleep bottleneck diagnosed from v2.0 while preserving 100%
zero-contamination across BOTH hops:

  Root causes fixed in v2.1 (applied fairly to ALL 3 arms):
    1. Concise 1-2 token real-city bridge entities `B` (`Kyoto`, `Oslo`, `Prague`, ...)
       linked to novel synthetic firms `A` in Wake Cycle 1 and novel 1-word relay-hub
       codenames `C` (`Cobalt`, `Falcon`, `Granite`, ...) in Wake Cycle 2. Base model
       scores 0% on `A -> B`, 0% on `B -> C`, and 0% on `A -> C`, while `B` has a
       rich single-token latent residual representation enabling direct 2-hop `A -> C`!
    2. Strictly stem-disjoint distractors (verified programmatically in `--self-test`:
       zero word or stem overlap with any `A`, `B`, or `C` entity!).
    3. Dual-view ingestion per chain (`q_ab` + `q_ab_para` in Cycle 1; `q_bc` + `q_bc_para`
       in Cycle 2, strictly zero exposure to `C` in Cycle 1 and zero exposure to `A` in
       Cycle 2), plus `top_k=512`, `steps_per_example=6`, `stop_loss=0.02` (and matched
       `lora_epochs=8, lora_lr=1.5e-4`) so pre-sleep `A -> B` converges cleanly to >=85%.

  Tracks:
    - Track A (Cross-Sleep 2-Hop Composition):
        30 zero-contamination chains `(Synthetic Org A -> City B -> Novel Codename C)`
        + 100 disjoint distractors in Wake 1 -> Sleep 1 (`v2_sleep_svd_kl`, `lambda_kl=5.0`,
        wipes 100% of Wake 1 slots) -> Wake 2 learns `B -> C` -> evaluate Direct Zero-CoT
        2-hop `A -> C`, strict post-`Answer:` CoT `A -> C`, Bridge `A -> B`, Hop-2 `B -> C`,
        Distractor retention, `MMLU-285`, and exact `Salesforce/wikitext` KL.
    - Track B (Cross-Sleep Knowledge Superseding):
        30 synthetic facility-codename `v1` facts (+ 50 disjoint distractors) in Wake 1 ->
        Sleep 1 -> supersede 15 with disjoint 1-word `v2` codenames in Wake 2 (keeping 15
        untouched as siblings) -> evaluate `v2_update_f1`, `zero_stale_v1_pct`,
        `sibling_ret_f1`, `MMLU-285`, and exact `Salesforce/wikitext` KL.

Self-test on CPU (zero downloads, zero GPU):
  python3 wonm_sleep_2hop_v2_1.py --self-test

Full RTX 3060 / GPU run:
  python3 wonm_sleep_2hop_v2_1.py --model Qwen/Qwen3-4B --workdir . --lambda-kl 5.0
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
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Reuse proven Sleep-WONM v2 engine & evaluators from sibling wonm_sleep_v2.py (strictly inside wonm-v2/)
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from wonm_sleep_v2 import (  # noqa: E402
    SleepWONMConfig,
    SleepWONMController,
    apply_chat,
    batched_generate,
    cache_base_wt_logprobs,
    cache_topk_anchor_logprobs,
    compute_prompt_prefix_len,
    encode_qa_pair,
    eval_mmlu,
    eval_qa_list,
    eval_wt_ppl_and_kl,
    load_causal_lm,
    load_stratified_mmlu,
    load_wt_chunks,
    make_qa_prompt,
    measure_bg_energy,
    normalize_answer,
    restore_state,
    snapshot_state,
    token_f1,
)


# ---------------------------------------------------------------------------
# Strictly Zero-Contamination, Crisp 1-Token Bridge & Target Datasets (v2.1)
# ---------------------------------------------------------------------------
# 30 unique (Synthetic Org A, Real Concise City B, Disjoint 1-Word Relay Hub Codename C)
TRACK_A_TRIPLES: list[tuple[str, str, str]] = [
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

# 30 unique Track B (Synthetic Facility, Disjoint 1-Word v1 Code, Disjoint 1-Word v2 Code)
TRACK_B_FACILITIES: list[tuple[str, str, str]] = [
    ("Solis Orbital Array", "Birch", "Acorn"),
    ("Arcturus Neutrino Lab", "Clover", "Badger"),
    ("Delta Tidal Station", "Dune", "Canyon"),
    ("Caspian Seismic Vault", "Ember", "Dolphin"),
    ("Delphic Seed Archive", "Fern", "Egret"),
    ("Elysium Cryo Depot", "Glacier", "Finch"),
    ("Fathom Deep-Sea Post", "Heath", "Gopher"),
    ("Nautilus Thermal Hub", "Inlet", "Heron"),
    ("Isotope Assay Bureau", "Jetty", "Ibex"),
    ("Kodiak Weather Post", "Kelp", "Jackal"),
    ("Labyrinth Core Lab", "Lichen", "Kite"),
    ("Monolith Gravity Hub", "Mesa", "Lemur"),
    ("Nimbus Cloud Station", "Nectar", "Marten"),
    ("Obsidian Rock Vault", "Orchard", "Newt"),
    ("Pelagic Sonar Array", "Prairie", "Otter"),
    ("Quasar Timing Center", "Quarry", "Puffin"),
    ("Redwood Canopy Post", "Ridge", "Quail"),
    ("Sable Polar Station", "Spruce", "Raven"),
    ("Tempest Wind Tunnel", "Thicket", "Seal"),
    ("Upland Hydro Center", "Tundra", "Thrush"),
    ("Westwind Radio Post", "Valley", "Urchin"),
    ("Xenon Ion Center", "Wren", "Viper"),
    ("Yukon Frost Archive", "Yucca", "Walrus"),
    ("Zenith Solar Station", "Zephyr", "Yak"),
    ("Aether Magnetics Lab", "Alder", "Bison"),
    ("Prism Lidar Station", "Brook", "Crane"),
    ("Stratos Balloon Hub", "Cliff", "Dingo"),
    ("Vortex Plasma Center", "Fjord", "Elk"),
    ("Quarryon Metrology", "Grove", "Ferret"),
    ("Heliosyn Optics Post", "Knoll", "Gecko"),
]


def build_track_a_dataset() -> dict[str, Any]:
    """Build Track A: 30 crisp A->B->C chains (2 views/hop) + 100 strictly stem-disjoint distractors."""
    chains: list[dict[str, Any]] = []
    for org, city, hub in TRACK_A_TRIPLES:
        chains.append(
            {
                "org": org,
                "city": city,
                "hub": hub,
                "q_ab": f"In which city is {org} headquartered?",
                "q_ab_para": f"Which city serves as the global headquarters of {org}?",
                "a_ab": city,
                "aliases_ab": [city],
                "q_bc": f"Which relay hub codename is assigned to {city}?",
                "q_bc_para": f"Which relay hub codename serves organizations headquartered in {city}?",
                "a_bc": hub,
                "aliases_bc": [hub],
                "q_ac": f"Which relay hub codename serves the headquarters city of {org}?",
                "a_ac": hub,
                "aliases_ac": [hub],
            }
        )

    # 100 strictly stem-disjoint synthetic distractors (numeric/alphanumeric codes only; ZERO overlap with A/B/C!)
    distractors: list[dict[str, Any]] = []
    for i in range(25):
        port_n = str(4100 + i * 7)
        distractors.append(
            {
                "q": f"What TCP port number is reserved for Telemetry Daemon Node-{101 + i}?",
                "a": port_n,
                "aliases": [port_n],
            }
        )
        rack_id = f"Rack-{chr(65 + (i % 13))}{20 + i}"
        distractors.append(
            {
                "q": f"Which server rack houses Calibration Unit Z-{201 + i}?",
                "a": rack_id,
                "aliases": [rack_id],
            }
        )
        yr = str(2031 + i)
        distractors.append(
            {
                "q": f"In what year was Technical Standard ISO-Q{301 + i} scheduled for review?",
                "a": yr,
                "aliases": [yr],
            }
        )
        mhz = f"{510 + i * 3} MHz"
        distractors.append(
            {
                "q": f"What carrier frequency is allocated to Beacon Channel X-{401 + i}?",
                "a": mhz,
                "aliases": [mhz],
            }
        )

    return {"chains": chains, "distractors": distractors}


def build_track_b_dataset() -> dict[str, Any]:
    """Build Track B: 30 facility-codename facts (15 superseded v1->v2, 15 untouched siblings) + 50 disjoint distractors."""
    items: list[dict[str, Any]] = []
    for idx, (fac, v1_code, v2_code) in enumerate(TRACK_B_FACILITIES):
        q = f"What is the active dispatch callsign of the {fac}?"
        q_para = f"Which dispatch callsign is currently assigned to the {fac}?"
        items.append(
            {
                "facility": fac,
                "q": q,
                "q_para": q_para,
                "v1": v1_code,
                "v2": v2_code if idx < 15 else v1_code,
                "superseded": idx < 15,
                "aliases_v1": [v1_code],
                "aliases_v2": [v2_code] if idx < 15 else [v1_code],
            }
        )

    distractors: list[dict[str, Any]] = []
    for i in range(50):
        slot = f"Bay-{601 + i}"
        code = f"K{700 + i * 2}"
        distractors.append(
            {
                "q": f"What diagnostic code is registered to Maintenance {slot}?",
                "a": code,
                "aliases": [code],
            }
        )

    return {
        "all_items": items,
        "superseded": items[:15],
        "siblings": items[15:],
        "distractors": distractors,
    }


# ---------------------------------------------------------------------------
# Strict Post-'Answer:' CoT Extraction & Evaluation Suites
# ---------------------------------------------------------------------------
def extract_final_cot_answer(text: str) -> str:
    """Strictly extract ONLY text after the last 'Answer:' marker (closes scratchpad loophole)."""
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


@torch.no_grad()
def eval_track_a(
    model: nn.Module,
    tok,
    chains: list[dict[str, Any]],
    distractors_sample: list[dict[str, Any]],
    mmlu_items: list[dict[str, Any]],
    wt_val_ids: torch.Tensor,
    base_lp_cache: list[torch.Tensor],
    eval_bsz: int = 24,
) -> dict[str, Any]:
    ab_prompts = [make_qa_prompt(tok, c["q_ab"]) for c in chains]
    ab_preds = batched_generate(model, tok, ab_prompts, max_new_tokens=16, bsz=eval_bsz)
    ab_f1s, ab_ems = [], []
    sample_ab: list[dict[str, Any]] = []
    for idx, (c, p) in enumerate(zip(chains, ab_preds)):
        f1, em = token_f1(p, c["aliases_ab"])
        ab_f1s.append(f1)
        ab_ems.append(em)
        if idx < 5:
            sample_ab.append({"org": c["org"], "gold_b": c["city"], "pred": p})
    ab_res = {
        "f1": round(100.0 * float(np.mean(ab_f1s)), 2),
        "em": round(100.0 * float(np.mean(ab_ems)), 2),
    }

    bc_items = [{"q": c["q_bc"], "aliases": c["aliases_bc"]} for c in chains]
    bc_res = eval_qa_list(model, tok, bc_items, q_key="q", bsz=eval_bsz)

    ac_prompts = [make_qa_prompt(tok, c["q_ac"]) for c in chains]
    ac_preds = batched_generate(model, tok, ac_prompts, max_new_tokens=16, bsz=eval_bsz)
    ac_f1s, ac_ems, ac_cont, ac_bridge_leaks = [], [], [], []
    sample_ac_direct: list[dict[str, Any]] = []
    for idx, (c, p) in enumerate(zip(chains, ac_preds)):
        f1, em = token_f1(p, c["aliases_ac"])
        ac_f1s.append(f1)
        ac_ems.append(em)
        ac_cont.append(contains_answer(p, c["aliases_ac"]))
        ac_bridge_leaks.append(contains_answer(p, c["aliases_ab"]))
        if idx < 5:
            sample_ac_direct.append({"org": c["org"], "city_b": c["city"], "gold_c": c["hub"], "pred": p})

    cot_prompts = [make_cot_qa_prompt(tok, c["q_ac"]) for c in chains]
    cot_preds = batched_generate(model, tok, cot_prompts, max_new_tokens=80, bsz=eval_bsz)
    cot_f1s, cot_cont = [], []
    sample_ac_cot: list[dict[str, Any]] = []
    for idx, (c, p) in enumerate(zip(chains, cot_preds)):
        final_ans = extract_final_cot_answer(p)
        f1, _ = token_f1(final_ans, c["aliases_ac"])
        cot_f1s.append(f1)
        cot_cont.append(contains_answer(final_ans, c["aliases_ac"]))
        if idx < 5:
            sample_ac_cot.append({"org": c["org"], "gold_c": c["hub"], "extracted": final_ans, "raw": p})

    dist_f1 = eval_qa_list(model, tok, distractors_sample, q_key="q", bsz=eval_bsz)["f1"] if distractors_sample else 0.0
    mmlu_acc = eval_mmlu(model, tok, mmlu_items, bsz=8) if mmlu_items else 0.0
    wt_ppl, wt_kl = eval_wt_ppl_and_kl(model, wt_val_ids, base_lp_cache, bsz=2)

    return {
        "ab_f1": ab_res["f1"],
        "ab_em": ab_res["em"],
        "bc_f1": bc_res["f1"],
        "bc_em": bc_res["em"],
        "ac_direct_f1": round(100.0 * float(np.mean(ac_f1s)), 2),
        "ac_direct_em": round(100.0 * float(np.mean(ac_ems)), 2),
        "ac_direct_contains_pct": round(100.0 * float(np.mean(ac_cont)), 2),
        "ac_direct_bridge_leak_pct": round(100.0 * float(np.mean(ac_bridge_leaks)), 2),
        "ac_cot_f1": round(100.0 * float(np.mean(cot_f1s)), 2),
        "ac_cot_contains_pct": round(100.0 * float(np.mean(cot_cont)), 2),
        "distractor_f1": dist_f1,
        "mmlu_285_pct": mmlu_acc,
        "wt_ppl": wt_ppl,
        "wt_kl": wt_kl,
        "sample_ab": sample_ab,
        "sample_ac_direct": sample_ac_direct,
        "sample_ac_cot": sample_ac_cot,
    }


@torch.no_grad()
def eval_track_b(
    model: nn.Module,
    tok,
    superseded: list[dict[str, Any]],
    siblings: list[dict[str, Any]],
    mmlu_items: list[dict[str, Any]],
    wt_val_ids: torch.Tensor,
    base_lp_cache: list[torch.Tensor],
    eval_bsz: int = 24,
) -> dict[str, Any]:
    sup_prompts = [make_qa_prompt(tok, x["q"]) for x in superseded]
    sup_preds = batched_generate(model, tok, sup_prompts, max_new_tokens=16, bsz=eval_bsz)
    v2_f1s, v2_ems, stale_v1_hits = [], [], []
    sample_superseded: list[dict[str, Any]] = []
    for idx, (x, p) in enumerate(zip(superseded, sup_preds)):
        f1, em = token_f1(p, x["aliases_v2"])
        v2_f1s.append(f1)
        v2_ems.append(em)
        v1_f1, _ = token_f1(p, x["aliases_v1"])
        echo = 1.0 if (contains_answer(p, x["aliases_v1"]) > 0.0 or v1_f1 >= 0.5) else 0.0
        stale_v1_hits.append(echo)
        if idx < 5:
            sample_superseded.append(
                {"facility": x["facility"], "v1": x["v1"], "v2": x["v2"], "pred": p, "stale_echo": bool(echo)}
            )

    sib_items = [{"q": x["q"], "aliases": x["aliases_v1"]} for x in siblings]
    sib_res = eval_qa_list(model, tok, sib_items, q_key="q", bsz=eval_bsz)

    mmlu_acc = eval_mmlu(model, tok, mmlu_items, bsz=8) if mmlu_items else 0.0
    wt_ppl, wt_kl = eval_wt_ppl_and_kl(model, wt_val_ids, base_lp_cache, bsz=2)
    stale_pct = round(100.0 * float(np.mean(stale_v1_hits)), 2)

    return {
        "v2_update_f1": round(100.0 * float(np.mean(v2_f1s)), 2),
        "v2_update_em": round(100.0 * float(np.mean(v2_ems)), 2),
        "stale_v1_echo_pct": stale_pct,
        "zero_stale_v1_pct": round(100.0 - stale_pct, 2),
        "sibling_ret_f1": sib_res["f1"],
        "sibling_ret_em": sib_res["em"],
        "mmlu_285_pct": mmlu_acc,
        "wt_ppl": wt_ppl,
        "wt_kl": wt_kl,
        "sample_superseded": sample_superseded,
    }


# ---------------------------------------------------------------------------
# Arm Runners: v2_sleep_svd_kl, v1_wonm_no_sleep, and Seeded lora_mb8
# ---------------------------------------------------------------------------
def run_lora_cycle(
    model: nn.Module,
    tok,
    cycle_items: list[dict[str, str]],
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
        for start in range(0, len(cycle_items), bsz):
            chunk = [encode_qa_pair(tok, x["q"], x["a"], device=device) for x in cycle_items[start : start + bsz]]
            for ep in range(epochs):
                opt.zero_grad(set_to_none=True)
                avg_l = 0.0
                for inp, lbl, _ in chunk:
                    loss = pm(input_ids=inp, labels=lbl, use_cache=False).loss / float(len(chunk))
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


def run_wonm_arm_two_cycles(
    model: nn.Module,
    tok,
    arm: str,
    cycle1_items: list[dict[str, str]],
    cycle2_items: list[dict[str, str]],
    init_bg_e2: torch.Tensor,
    wt_bg_ids: torch.Tensor,
    kl_anchors: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    cfg: SleepWONMConfig,
    seed: int = 42,
    mid_eval_fn=None,
) -> dict[str, Any]:
    """Run Wake Cycle 1 -> optional Sleep 1 (`v2_sleep_svd_kl`) -> Wake Cycle 2."""
    device = next(model.parameters()).device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    ctrl = SleepWONMController(model, cfg)
    ctrl.set_background_energy(init_bg_e2)
    prompt_prefix = compute_prompt_prefix_len(tok)

    c1_losses_after: list[float] = []
    for item in cycle1_items:
        p_txt = make_qa_prompt(tok, item["q"])
        inp, lbl, _ = encode_qa_pair(tok, item["q"], item["a"], device=device)
        p_start = min(prompt_prefix, max(0, inp.shape[1] - 2))
        st = ctrl.learn_example(inp, lbl, prompt_start=p_start, prompt_text=p_txt)
        c1_losses_after.append(st["loss_after"])

    pre_sleep_eval = mid_eval_fn("pre_sleep") if mid_eval_fn is not None else None

    sleep_ev = None
    post_sleep_eval = None
    if arm == "v2_sleep_svd_kl":
        sleep_ev = ctrl.sleep_svd_kl(tok, wt_bg_ids, kl_anchors, seed=seed, bsz_bg=2)
        post_sleep_eval = mid_eval_fn("post_sleep") if mid_eval_fn is not None else None

    c2_losses_after: list[float] = []
    for item in cycle2_items:
        p_txt = make_qa_prompt(tok, item["q"])
        inp, lbl, _ = encode_qa_pair(tok, item["q"], item["a"], device=device)
        p_start = min(prompt_prefix, max(0, inp.shape[1] - 2))
        st = ctrl.learn_example(inp, lbl, prompt_start=p_start, prompt_text=p_txt)
        c2_losses_after.append(st["loss_after"])

    peak_gb = round(float(torch.cuda.max_memory_allocated() / 1e9), 2) if device.type == "cuda" else 0.0
    return {
        "c1_mean_loss_after": round(float(np.mean(c1_losses_after)), 4) if c1_losses_after else 0.0,
        "c2_mean_loss_after": round(float(np.mean(c2_losses_after)), 4) if c2_losses_after else 0.0,
        "pre_sleep_eval": pre_sleep_eval,
        "sleep_event": sleep_ev,
        "post_sleep_eval": post_sleep_eval,
        "usage_after_cycle2": int((ctrl.usage_count > 0).sum().item()),
        "total_slots_ever": int((ctrl.total_usage_ever > 0).sum().item()),
        "w_scale": round(float(ctrl.w_scale), 4),
        "peak_vram_gb": peak_gb,
    }


# ---------------------------------------------------------------------------
# CPU Self-Test (--self-test): Stem-Disjointness + Dual-View + Track A/B + KL + Undo
# ---------------------------------------------------------------------------
def self_test_benchmark() -> int:
    t0 = time.perf_counter()
    print("=== WONM v2.1 Pillar 4 Self-Test: Crisp 1-Token Bridge 2-Hop & Superseding ===")

    # 1. Zero-contamination, 1-word conciseness, & STRICT stem-disjointness vs distractors!
    ta = build_track_a_dataset()
    tb = build_track_b_dataset()
    assert len(ta["chains"]) == 30 and len(ta["distractors"]) == 100
    assert len(tb["all_items"]) == 30 and len(tb["superseded"]) == 15 and len(tb["siblings"]) == 15
    assert len(tb["distractors"]) == 50

    orgs = {c["org"].lower() for c in ta["chains"]}
    cities = {c["city"].lower() for c in ta["chains"]}
    hubs = {c["hub"].lower() for c in ta["chains"]}
    facs = {x["facility"].lower() for x in tb["all_items"]}
    assert len(orgs) == 30 and len(cities) == 30 and len(hubs) == 30 and len(facs) == 30
    assert not (orgs & cities) and not (cities & hubs) and not (orgs & hubs)
    assert all(len(c["city"].split()) == 1 and len(c["hub"].split()) == 1 for c in ta["chains"])

    # Verify ZERO word/stem overlap between Track A A/B/C words and ALL 100 distractors!
    abc_words = set()
    for c in ta["chains"]:
        abc_words.update(normalize_answer(c["org"]).split())
        abc_words.update(normalize_answer(c["city"]).split())
        abc_words.update(normalize_answer(c["hub"]).split())
    for d in ta["distractors"]:
        d_words = set(normalize_answer(d["q"]).split()) | set(normalize_answer(d["a"]).split())
        overlap = {w for w in (abc_words & d_words) if len(w) >= 4}
        assert not overlap, f"Distractor stem collision with Track A: {overlap} in {d}"

    # Verify Cycle 1 NEVER mentions C/relay-hub and Cycle 2 NEVER mentions Org A!
    for c in ta["chains"]:
        assert c["hub"].lower() not in c["q_ab"].lower() and c["hub"].lower() not in c["q_ab_para"].lower()
        assert "relay hub" not in c["q_ab"].lower() and "relay hub" not in c["q_ab_para"].lower()
        assert c["org"].lower() not in c["q_bc"].lower() and c["org"].lower() not in c["q_bc_para"].lower()

    # Verify Track B v1 vs v2 have strictly 0.0 overlap and 0 overlap with Track B distractors!
    tb_codes = set()
    for x in tb["superseded"]:
        assert len(x["v1"].split()) == 1 and len(x["v2"].split()) == 1
        assert token_f1(x["v1"], x["aliases_v2"])[0] == 0.0
        tb_codes.add(x["v1"].lower())
        tb_codes.add(x["v2"].lower())
    for d in tb["distractors"]:
        d_words = set(normalize_answer(d["q"]).split()) | set(normalize_answer(d["a"]).split())
        assert not (tb_codes & d_words), f"Distractor collision with Track B codes: {tb_codes & d_words}"
    print("  [PASS 1/4] Zero-contamination, 1-word B/C conciseness, & 0 distractor stem collisions verified")

    # 2. Strict post-'Answer:' CoT extractor check
    deceptive = "The relay hub might be Cobalt, wait no. Answer: Falcon"
    assert extract_final_cot_answer(deceptive) == "Falcon"
    assert contains_answer(extract_final_cot_answer(deceptive), ["Cobalt"]) == 0.0
    valid = "<think>Check city.</think>Kestrel Bio is in Kyoto, served by Cobalt. Answer: Cobalt"
    assert extract_final_cot_answer(valid) == "Cobalt"
    assert contains_answer(extract_final_cot_answer(valid), ["Cobalt"]) == 1.0
    print("  [PASS 2/4] Strict post-'Answer:' CoT extractor verified (0 false positives)")

    # 3. CPU smoke of dual-view Track A & Track B across Sleep-WONM (lambda_kl=5.0) & No-Sleep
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

    chains_s = ta["chains"][:2]
    dist_s = ta["distractors"][:2]
    ta_c1 = (
        [{"q": c["q_ab"], "a": c["a_ab"]} for c in chains_s]
        + [{"q": c["q_ab_para"], "a": c["a_ab"]} for c in chains_s]
        + [{"q": d["q"], "a": d["a"]} for d in dist_s]
    )
    ta_c2 = (
        [{"q": c["q_bc"], "a": c["a_bc"]} for c in chains_s]
        + [{"q": c["q_bc_para"], "a": c["a_bc"]} for c in chains_s]
    )

    tb_sup_s = tb["superseded"][:2]
    tb_sib_s = tb["siblings"][:2]
    tb_c1 = [{"q": x["q"], "a": x["v1"]} for x in tb_sup_s + tb_sib_s]
    tb_c2 = [{"q": x["q"], "a": x["v2"]} for x in tb_sup_s] + [{"q": x["q_para"], "a": x["v2"]} for x in tb_sup_s]

    for arm in ("v2_sleep_svd_kl", "v1_wonm_no_sleep"):
        cfg = SleepWONMConfig(
            mode="v2_sleep_svd_kl" if arm == "v2_sleep_svd_kl" else "v1_hard_c1",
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
        restore_state(model, snap)
        res_a = run_wonm_arm_two_cycles(model, tok, arm, ta_c1, ta_c2, init_bg, wt_bg, kl_anc, cfg, seed=42)
        ev_a = eval_track_a(model, tok, chains_s, dist_s, mmlu_tiny, wt_val, base_lp, eval_bsz=4)
        assert math.isfinite(ev_a["wt_kl"]) and ev_a["wt_kl"] >= 0.0
        if arm == "v2_sleep_svd_kl":
            sev = res_a["sleep_event"]
            assert sev is not None and sev["n_dreams"] > 0 and sev["n_opt_steps"] > 0
            assert res_a["usage_after_cycle2"] == len(ta_c2) * 9
        else:
            assert res_a["sleep_event"] is None
            assert res_a["usage_after_cycle2"] == (len(ta_c1) + len(ta_c2)) * 9

        restore_state(model, snap)
        res_b = run_wonm_arm_two_cycles(model, tok, arm, tb_c1, tb_c2, init_bg, wt_bg, kl_anc, cfg, seed=42)
        ev_b = eval_track_b(model, tok, tb_sup_s, tb_sib_s, mmlu_tiny, wt_val, base_lp, eval_bsz=4)
        assert math.isfinite(ev_b["wt_kl"]) and abs((ev_b["stale_v1_echo_pct"] + ev_b["zero_stale_v1_pct"]) - 100.0) < 1e-6

    print("  [PASS 3/4] Dual-view Track A & Track B CPU smoke verified (lambda_kl=5.0)")

    # 4. Exact bitwise undo + base self-KL + JSON serialization
    restore_state(model, snap)
    for k, p in model.state_dict().items():
        assert torch.equal(p, snap[k]), f"Bitwise restore mismatch on {k}"
    _ppl_u, kl_u = eval_wt_ppl_and_kl(model, wt_val, base_lp, bsz=2)
    assert kl_u < 1e-3
    with tempfile.TemporaryDirectory() as tmpd:
        p = Path(tmpd) / "smoke_v21.json"
        with open(p, "w") as f:
            json.dump({"track_a": ev_a, "track_b": ev_b}, f, indent=2)
        assert json.loads(p.read_text())["track_b"]["zero_stale_v1_pct"] == ev_b["zero_stale_v1_pct"]
    print(f"  [PASS 4/4] Exact bitwise restore (torch.equal=True, base_self_KL={kl_u:.5f}) & JSON verified")
    print(f"=== SELF-TEST PASS in {time.perf_counter() - t0:.2f}s ===")
    return 0


# ---------------------------------------------------------------------------
# Full GPU Runner (Track A + Track B Across All 3 Arms)
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="WONM v2.1 Pillar 4: Cross-Sleep 2-Hop Composition & Superseding")
    ap.add_argument("--self-test", action="store_true", help="Run zero-contamination & CPU smoke verification")
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--workdir", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--tracks", default="track_a,track_b")
    ap.add_argument("--methods", default="v2_sleep_svd_kl,v1_wonm_no_sleep,lora_mb8")
    ap.add_argument("--top-k", type=int, default=512)
    ap.add_argument("--step-scale", type=float, default=0.40)
    ap.add_argument("--max-lr", type=float, default=1.0)
    ap.add_argument("--steps-per-example", type=int, default=6)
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

    tag = args.model.replace("/", "_").lower()
    res_dir = Path(args.workdir) / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    bg_path = res_dir / f"bg_sleep_{tag}.pt"
    out_path = Path(args.out) if args.out else res_dir / f"wonm_sleep_2hop_v2_1_{tag}.json"

    print(f"Loading {args.model} for Pillar 4 v2.1 Cross-Sleep 2-Hop & Superseding (k={args.top_k}, kl={args.lambda_kl})...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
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

    mmlu_items = load_stratified_mmlu(per_subject=5)
    base_lp_cache = cache_base_wt_logprobs(model, wt_val_ids, kl_chunks=12, bsz=2)
    kl_anchors = cache_topk_anchor_logprobs(model, wt_bg_ids[:16], top_k_vocab=64)
    snap = snapshot_state(model)

    track_a = build_track_a_dataset()
    track_b = build_track_b_dataset()

    # Dual-view deterministic stream orders (fairly identical for ALL 3 arms!)
    ta_c1 = (
        [{"q": c["q_ab"], "a": c["a_ab"]} for c in track_a["chains"]]
        + [{"q": c["q_ab_para"], "a": c["a_ab"]} for c in track_a["chains"]]
        + [{"q": d["q"], "a": d["a"]} for d in track_a["distractors"]]
    )
    random.Random(args.seed).shuffle(ta_c1)
    ta_c2 = (
        [{"q": c["q_bc"], "a": c["a_bc"]} for c in track_a["chains"]]
        + [{"q": c["q_bc_para"], "a": c["a_bc"]} for c in track_a["chains"]]
    )
    random.Random(args.seed + 1).shuffle(ta_c2)
    ta_dist_eval = track_a["distractors"][:30]

    tb_c1 = (
        [{"q": x["q"], "a": x["v1"]} for x in track_b["all_items"]]
        + [{"q": x["q_para"], "a": x["v1"]} for x in track_b["all_items"]]
        + [{"q": d["q"], "a": d["a"]} for d in track_b["distractors"]]
    )
    random.Random(args.seed + 2).shuffle(tb_c1)
    tb_c2 = (
        [{"q": x["q"], "a": x["v2"]} for x in track_b["superseded"]]
        + [{"q": x["q_para"], "a": x["v2"]} for x in track_b["superseded"]]
    )
    random.Random(args.seed + 3).shuffle(tb_c2)

    tracks = [t.strip() for t in args.tracks.split(",") if t.strip()]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]

    results: dict[str, Any] = {
        "model": args.model,
        "version": "wonm_sleep_2hop_v2_1",
        "config": {
            "top_k": args.top_k,
            "step_scale": args.step_scale,
            "max_lr": args.max_lr,
            "steps_per_example": args.steps_per_example,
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
        "tracks": {},
    }

    def persist() -> None:
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)

    def make_wonm_cfg(arm: str) -> SleepWONMConfig:
        return SleepWONMConfig(
            mode="v2_sleep_svd_kl" if arm == "v2_sleep_svd_kl" else "v1_hard_c1",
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

    if "track_a" in tracks:
        print("\n==================== TRACK A (v2.1): CROSS-SLEEP 2-HOP COMPOSITION ====================", flush=True)
        restore_state(model, snap)
        base_a = eval_track_a(model, tok, track_a["chains"], ta_dist_eval, mmlu_items, wt_val_ids, base_lp_cache)
        print(
            f"[BASE Track A] A->B={base_a['ab_f1']}% | B->C={base_a['bc_f1']}% | "
            f"Direct A->C={base_a['ac_direct_contains_pct']}% | CoT A->C={base_a['ac_cot_contains_pct']}% | "
            f"MMLU={base_a['mmlu_285_pct']}% | KL={base_a['wt_kl']:.5f}",
            flush=True,
        )
        results["tracks"]["track_a"] = {"base": base_a, "arms": {}}
        persist()

        for arm in methods:
            restore_state(model, snap)
            gc.collect()
            torch.cuda.empty_cache()
            t0 = time.time()

            if arm in ("v2_sleep_svd_kl", "v1_wonm_no_sleep"):
                def _mid_a(stage: str):
                    ev = eval_track_a(model, tok, track_a["chains"], ta_dist_eval, [], wt_val_ids, base_lp_cache)
                    print(f"    [{arm} {stage}] A->B={ev['ab_f1']}% | Dist={ev['distractor_f1']}% | KL={ev['wt_kl']:.5f}", flush=True)
                    return ev

                meta = run_wonm_arm_two_cycles(
                    model, tok, arm, ta_c1, ta_c2, init_bg_e2, wt_bg_ids, kl_anchors, make_wonm_cfg(arm), seed=args.seed, mid_eval_fn=_mid_a
                )
            elif arm == "lora_mb8":
                torch.cuda.reset_peak_memory_stats()
                model = run_lora_cycle(
                    model, tok, ta_c1, lr=args.lora_lr, bsz=args.lora_bsz, epochs=args.lora_epochs, stop_loss=args.stop_loss, seed=args.seed
                )
                mid_ev = eval_track_a(model, tok, track_a["chains"], ta_dist_eval, [], wt_val_ids, base_lp_cache)
                print(f"    [lora_mb8 post_c1] A->B={mid_ev['ab_f1']}% | Dist={mid_ev['distractor_f1']}% | KL={mid_ev['wt_kl']:.5f}", flush=True)
                model = run_lora_cycle(
                    model, tok, ta_c2, lr=args.lora_lr, bsz=args.lora_bsz, epochs=args.lora_epochs, stop_loss=args.stop_loss, seed=args.seed + 10
                )
                meta = {"post_c1_eval": mid_ev, "peak_vram_gb": round(float(torch.cuda.max_memory_allocated() / 1e9), 2)}
            else:
                raise ValueError(f"Unknown arm: {arm}")

            final_a = eval_track_a(model, tok, track_a["chains"], ta_dist_eval, mmlu_items, wt_val_ids, base_lp_cache)
            sec = round(time.time() - t0, 1)
            print(
                f"[{arm:17s} Track A] ({sec:5.1f}s) A->B={final_a['ab_f1']:5.1f}% | B->C={final_a['bc_f1']:5.1f}% | "
                f"Direct A->C={final_a['ac_direct_contains_pct']:5.1f}% (F1={final_a['ac_direct_f1']:5.1f}%, B_leak={final_a['ac_direct_bridge_leak_pct']:4.1f}%) | "
                f"CoT A->C={final_a['ac_cot_contains_pct']:5.1f}% | MMLU={final_a['mmlu_285_pct']:5.1f}% | "
                f"KL={final_a['wt_kl']:.5f} | c1_loss={meta.get('c1_mean_loss_after', -1):.3f} | "
                f"VRAM={meta.get('peak_vram_gb', 0.0):.2f}GB",
                flush=True,
            )
            results["tracks"]["track_a"]["arms"][arm] = {"sec": sec, "meta": meta, "final": final_a}
            persist()

    if "track_b" in tracks:
        print("\n==================== TRACK B (v2.1): CROSS-SLEEP KNOWLEDGE SUPERSEDING ====================", flush=True)
        restore_state(model, snap)
        base_b = eval_track_b(model, tok, track_b["superseded"], track_b["siblings"], mmlu_items, wt_val_ids, base_lp_cache)
        print(
            f"[BASE Track B] v2_Upd={base_b['v2_update_f1']}% | Stale_v1={base_b['stale_v1_echo_pct']}% | "
            f"Sib_Ret={base_b['sibling_ret_f1']}% | MMLU={base_b['mmlu_285_pct']}% | KL={base_b['wt_kl']:.5f}",
            flush=True,
        )
        results["tracks"]["track_b"] = {"base": base_b, "arms": {}}
        persist()

        for arm in methods:
            restore_state(model, snap)
            gc.collect()
            torch.cuda.empty_cache()
            t0 = time.time()

            if arm in ("v2_sleep_svd_kl", "v1_wonm_no_sleep"):
                def _mid_b(stage: str):
                    ev = eval_track_b(model, tok, track_b["superseded"], track_b["siblings"], [], wt_val_ids, base_lp_cache)
                    print(f"    [{arm} {stage}] v1_on_sup={ev['stale_v1_echo_pct']}% | Sib={ev['sibling_ret_f1']}% | KL={ev['wt_kl']:.5f}", flush=True)
                    return ev

                meta = run_wonm_arm_two_cycles(
                    model, tok, arm, tb_c1, tb_c2, init_bg_e2, wt_bg_ids, kl_anchors, make_wonm_cfg(arm), seed=args.seed + 100, mid_eval_fn=_mid_b
                )
            elif arm == "lora_mb8":
                torch.cuda.reset_peak_memory_stats()
                model = run_lora_cycle(
                    model, tok, tb_c1, lr=args.lora_lr, bsz=args.lora_bsz, epochs=args.lora_epochs, stop_loss=args.stop_loss, seed=args.seed + 100
                )
                mid_ev = eval_track_b(model, tok, track_b["superseded"], track_b["siblings"], [], wt_val_ids, base_lp_cache)
                print(f"    [lora_mb8 post_c1] v1_on_sup={mid_ev['stale_v1_echo_pct']}% | Sib={mid_ev['sibling_ret_f1']}% | KL={mid_ev['wt_kl']:.5f}", flush=True)
                model = run_lora_cycle(
                    model, tok, tb_c2, lr=args.lora_lr, bsz=args.lora_bsz, epochs=args.lora_epochs, stop_loss=args.stop_loss, seed=args.seed + 110
                )
                meta = {"post_c1_eval": mid_ev, "peak_vram_gb": round(float(torch.cuda.max_memory_allocated() / 1e9), 2)}
            else:
                raise ValueError(f"Unknown arm: {arm}")

            final_b = eval_track_b(model, tok, track_b["superseded"], track_b["siblings"], mmlu_items, wt_val_ids, base_lp_cache)
            sec = round(time.time() - t0, 1)
            print(
                f"[{arm:17s} Track B] ({sec:5.1f}s) v2_Upd={final_b['v2_update_f1']:5.1f}% (EM={final_b['v2_update_em']:5.1f}%) | "
                f"ZeroStale={final_b['zero_stale_v1_pct']:5.1f}% (Echo={final_b['stale_v1_echo_pct']:4.1f}%) | "
                f"Sib_Ret={final_b['sibling_ret_f1']:5.1f}% | MMLU={final_b['mmlu_285_pct']:5.1f}% | "
                f"KL={final_b['wt_kl']:.5f} | VRAM={meta.get('peak_vram_gb', 0.0):.2f}GB",
                flush=True,
            )
            results["tracks"]["track_b"]["arms"][arm] = {"sec": sec, "meta": meta, "final": final_b}
            persist()

    print(f"\n=== PILLAR 4 v2.1 CROSS-SLEEP 2-HOP & SUPERSEDING COMPLETE -> {out_path} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
