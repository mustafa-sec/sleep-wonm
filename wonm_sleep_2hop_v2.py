#!/usr/bin/env python3
"""
WONM v2 Pillar 4: Cross-Sleep Compositional Integration & Knowledge Superseding
(`wonm_sleep_2hop_v2.py`)
===============================================================================

Tests the central Complementary Learning Systems hypothesis of Dual-Timescale
Sleep-WONM on strictly zero-contamination synthetic streams (12 GB RTX 3060 safe):

  Track A (Cross-Sleep 2-Hop Composition):
    - 30 unique zero-contamination synthetic entity chains `(Org A -> City B -> Nation C)`
      mixed with 100 synthetic distractor facts in Wake Cycle 1.
    - Wake Cycle 1 learns `A -> B` (+ 100 distractors).
    - Sleep 1 (`v2_sleep_svd_kl`, `lambda_kl=5.0`) consolidates Cycle 1 via SVD +
      label-free KL-anchored dream self-distillation into neocortical `(W_gate, W_up, W_down)`
      and WIPES all Wake 1 sparse slots (`usage_count = 0`).
    - Wake Cycle 2 learns `B -> C` into fresh Wake slots (zero exposure to `A` or `A -> C`).
    - Evaluates Direct Zero-CoT 2-hop `A -> C`, strict post-`Answer:` CoT 2-hop `A -> C`,
      Bridge `A -> B` retention, Hop-2 `B -> C` accuracy, `MMLU-285`, and exact
      `Salesforce/wikitext` full-vocabulary `KL(p_base || p_post)`.

  Track B (Cross-Sleep Knowledge Update / Superseding):
    - 30 synthetic facility-director `v1` facts (+ 50 distractors) in Wake Cycle 1.
    - Sleep 1 consolidates Cycle 1 and wipes Wake 1 slots.
    - Wake Cycle 2 supersedes 15 facts with completely disjoint `v2` answers using the
      EXACT same question prompt (keeping the other 15 untouched as siblings).
    - Evaluates `v2_update_f1`, `stale_v1_echo_pct` / `zero_stale_v1_pct`, `sibling_ret_f1`,
      `MMLU-285`, and exact `Salesforce/wikitext` `KL(p_base || p_post)`.

Compares 3 arms head-to-head on both tracks:
  1. `v2_sleep_svd_kl` (`lambda_kl=5.0`, reusing `wonm_sleep_v2.py` Sleep-WONM + KL anchor)
  2. `v1_wonm_no_sleep` (identical Wake hyperparams, no Sleep 1 control)
  3. `lora_mb8` (`r=16, alpha=32, lr=1e-4, bsz=8, epochs=5`, seeded PEFT init)

Self-test on CPU (zero downloads, zero GPU, tests zero contamination + both tracks + KL + undo):
  python3 wonm_sleep_2hop_v2.py --self-test

Full RTX 3060 / GPU run:
  python3 wonm_sleep_2hop_v2.py --model Qwen/Qwen3-4B --workdir . --lambda-kl 5.0
"""
from __future__ import annotations

import argparse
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
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Import Sleep-WONM engine & helpers from sibling wonm_sleep_v2.py (strictly inside wonm-v2/)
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
# Strictly Zero-Contamination Synthetic Datasets (Track A, Track B, Distractors)
# ---------------------------------------------------------------------------
# 30 completely distinct synthetic (Organization A, City B, Country C) chains
TRACK_A_TRIPLES: list[tuple[str, str, str]] = [
    ("Vaelor Photonics", "Port Halcyon", "Thalassian Republic"),
    ("Kestrix Marine", "Cinderfall", "Nordvale Federation"),
    ("Caldera Cryogenics", "Oakhaven Reach", "Vespera Union"),
    ("Orris Telemetry", "Meridian Basin", "Aurelian Commonwealth"),
    ("Tarsen Metallurgy", "Solara Crossing", "Korvath Dominion"),
    ("Bramwell Avionics", "Frostspire", "Drakmor Confederation"),
    ("Calyx Robotics", "Driftwood Harbor", "Solvane Republic"),
    ("Dorian Geomatics", "Amberwatch", "Valenora Kingdom"),
    ("Elowen Biologics", "Stormbreak", "Maris Principality"),
    ("Falkor Acoustics", "Ironford", "Caledon Protectorate"),
    ("Garrick Optoelectronics", "Suncrest", "Tarsis Coalition"),
    ("Heliosyn Ceramics", "Briarpoint", "Osteria League"),
    ("Iridia Nanoworks", "Galehaven", "Zephira Freeholds"),
    ("Jovian Propulsion", "Mistvale", "Alveria Directorate"),
    ("Kaelen Microgrids", "Stonebridge", "Borealis Mandate"),
    ("Lumenis Lithography", "Redcliff Bay", "Cyrene Republic"),
    ("Mirex Hydrodynamics", "Silverpine", "Eridan Alliance"),
    ("Nyxon Sensors", "Thornhollow", "Freyja Commonwealth"),
    ("Opaline Polymers", "Highwater", "Galen Federation"),
    ("Pyroclast Turbines", "Windermere Port", "Hesperia Union"),
    ("Quarryon Semiconductors", "Ashford Cove", "Illyra Dominion"),
    ("Rivena Magnetics", "Clearbrook", "Jorvik Confederation"),
    ("Stratosynthetics", "Deepmoor", "Kaldor Principality"),
    ("Talonex Composites", "Eastwatch", "Lyrion Protectorate"),
    ("Umbra Quantum Systems", "Fairhaven", "Myridia Coalition"),
    ("Virelia Biofuels", "Goldenspire", "Nereid League"),
    ("Wyvern Fluidics", "Hawkridge", "Orpheon Freeholds"),
    ("Xylar Superconductors", "Ivory Gate", "Paladia Directorate"),
    ("Yarrow Precision Labs", "Jade Harbor", "Quellon Mandate"),
    ("Zenthia Cryosystems", "Kestrel Landing", "Rovian Alliance"),
]

# 30 completely distinct Track B (Facility, v1 Director, v2 Director) with ZERO token overlap v1 vs v2
TRACK_B_FACILITIES: list[tuple[str, str, str]] = [
    ("Solis Orbital Observatory", "Henrik Lindholm", "Nadia Petrov"),
    ("Arcturus Neutrino Array", "Amara Okafor", "Kenji Takahashi"),
    ("Boreal Tidal Station", "Tomasz Kowalski", "Camille Laurent"),
    ("Caspian Seismic Vault", "Mei-Ling Zhou", "Rafael Morales"),
    ("Delphic Botanical Archive", "Soren Halvorsen", "Fatima Mansour"),
    ("Elysium Cryo Repository", "Beatriz Almeida", "Lukas Novak"),
    ("Fathom Deep-Sea Lab", "Darius Boateng", "Ingrid Solberg"),
    ("Granite Geothermal Center", "Yuki Watanabe", "Mateo Castellanos"),
    ("Halcyon Plasma Institute", "Klara Lindstrom", "Tariq Al-Jamil"),
    ("Isotope Metrology Bureau", "Declan Gallagher", "Soraia Mendes"),
    ("Juniper Forestry Station", "Priya Subramanian", "Viktor Orlov"),
    ("Kodiak Atmospheric Post", "Eleni Papadopoulos", "Samuel Mensah"),
    ("Labyrinth Core Facility", "Gideon Falk", "Amina Diallo"),
    ("Monolith Gravity Center", "Ananya Rao", "Jonas Bergstrom"),
    ("Nimbus Cloud Observatory", "Hassan Darwish", "Chiara Conti"),
    ("Obsidian Mineral Vault", "Freja Sorensen", "Diego Villarreal"),
    ("Pelagic Acoustic Array", "Rohan Kulkarni", "Miriam Goldstein"),
    ("Quasar Timing Observatory", "Hanna Korhonen", "Caleb Osei"),
    ("Redwood Canopy Station", "Leila Haddad", "Piotr Zielinski"),
    ("Sable Polar Laboratory", "Nolan MacLeod", "Keiko Nakamura"),
    ("Tempest Wind Tunnel", "Salma Benali", "Oskar Nystrom"),
    ("Upland Hydrology Center", "Tessa Van Der Berg", "Arjun Nair"),
    ("Veridian Reef Institute", "Marek Dvorak", "Zainab Al-Khatib"),
    ("Westwind Telemetry Post", "Linnea Holm", "Esteban Navarro"),
    ("Xenon Ion Laboratory", "Kofi Asante", "Giulia Moretti"),
    ("Yukon Permafrost Archive", "Noor Al-Sabah", "Bastian Richter"),
    ("Zenith Solar Research Hub", "Marta Szyma", "Idris Balogun"),
    ("Aether Magnetics Center", "Svenja Braun", "Kwame Owusu"),
    ("Basalt Volcanology Post", "Yael Mizrahi", "Thiago Oliveira"),
    ("Cirrus Lidar Observatory", "Alistair Reid", "Soraya Farouk"),
]


def build_track_a_dataset() -> dict[str, Any]:
    """Build Track A: 30 synthetic A->B->C chains + 100 disjoint synthetic distractors."""
    chains: list[dict[str, Any]] = []
    for org, city, nation in TRACK_A_TRIPLES:
        chains.append(
            {
                "org": org,
                "city": city,
                "nation": nation,
                "q_ab": f"In which city is the headquarters of {org} located?",
                "a_ab": city,
                "aliases_ab": [city],
                "q_bc": f"In which country is the city of {city} located?",
                "a_bc": nation,
                "aliases_bc": [nation],
                "q_ac": f"In which country is the headquarters of {org} located?",
                "a_ac": nation,
                "aliases_ac": [nation],
            }
        )

    # 100 completely disjoint synthetic distractors (4 distinct relation families x 25)
    distractors: list[dict[str, Any]] = []
    minerals = [
        "Caelite", "Veridite", "Thuliumite", "Nyxite", "Opalium", "Pyronite", "Zenthite",
        "Kaldorite", "Marisite", "Aurelite", "Boreite", "Drakite", "Solvite", "Vaelite",
        "Lyrionite", "Eridite", "Hesperite", "Illyrite", "Jorvikite", "Rovianite",
        "Tarsite", "Osterite", "Zephyrite", "Alverite", "Cyrenite",
    ]
    peaks = [
        "Mount Bramble", "Mount Cobalt", "Mount Halior", "Mount Porphyry", "Mount Thalor",
        "Mount Quartz", "Mount Galenor", "Mount Illyon", "Mount Oakhill", "Mount Feldspar",
        "Mount Redspire", "Mount Frostpeak", "Mount Amberhorn", "Mount Stormcrest", "Mount Ironspire",
        "Mount Briarcrest", "Mount Galepeak", "Mount Mistcrest", "Mount Stonehorn", "Mount Silverpeak",
        "Mount Thorncrest", "Mount Highspire", "Mount Ashpeak", "Mount Clearhorn", "Mount Deepcrest",
    ]
    treaties = [
        "Charter of Brantham", "Accord of Halcor", "Pact of Norval", "Treaty of Oakhill", "Covenant of Solaire",
        "Statute of Belgrave", "Protocol of Corvus", "Edict of Dunmore", "Compact of Esmond", "Charter of Fenwick",
        "Accord of Grimsby", "Pact of Hartwell", "Treaty of Iverness", "Covenant of Kendal", "Statute of Langholm",
        "Protocol of Morpeth", "Edict of Northall", "Compact of Oswestry", "Charter of Penrith", "Accord of Quinton",
        "Pact of Radnor", "Treaty of Selkirk", "Covenant of Tavistock", "Statute of Ulverston", "Protocol of Whitby",
    ]
    vessels = [
        "RV Albatross-7", "RV Cormorant-4", "RV Petrel-9", "RV Nautilus-3", "RV Osprey-8",
        "RV Pelagos-2", "RV Shearwater-6", "RV Fulmar-5", "RV Kittiwake-11", "RV Gannet-12",
        "RV Curlew-14", "RV Tern-15", "RV Puffin-16", "RV Guillemot-17", "RV Plover-18",
        "RV Skua-19", "RV Razorbill-20", "RV Merganser-21", "RV Turnstone-22", "RV Sandpiper-23",
        "RV Eider-24", "RV Murrelet-25", "RV Sanderling-26", "RV Phalarope-27", "RV Godwit-28",
    ]
    for i in range(25):
        code_id = f"Sector-{101 + i}"
        distractors.append(
            {
                "q": f"Which synthetic mineral powers Reactor Unit {code_id}?",
                "a": minerals[i],
                "aliases": [minerals[i]],
            }
        )
        distractors.append(
            {
                "q": f"On which mountain peak is Beacon Station Alpha-{201 + i} constructed?",
                "a": peaks[i],
                "aliases": [peaks[i]],
            }
        )
        yr = str(2031 + i)
        distractors.append(
            {
                "q": f"In what year was the {treaties[i]} formally ratified?",
                "a": yr,
                "aliases": [yr],
            }
        )
        berth = f"Dock-{301 + i}"
        distractors.append(
            {
                "q": f"Which research vessel is assigned to home berth {berth}?",
                "a": vessels[i],
                "aliases": [vessels[i]],
            }
        )

    return {"chains": chains, "distractors": distractors}


def build_track_b_dataset() -> dict[str, Any]:
    """Build Track B: 30 facility-director facts (15 superseded v1->v2, 15 untouched siblings) + 50 distractors."""
    items: list[dict[str, Any]] = []
    for idx, (fac, v1_dir, v2_dir) in enumerate(TRACK_B_FACILITIES):
        q = f"Who is the current director of the {fac}?"
        items.append(
            {
                "facility": fac,
                "q": q,
                "v1": v1_dir,
                "v2": v2_dir if idx < 15 else v1_dir,
                "superseded": idx < 15,
                "aliases_v1": [v1_dir],
                "aliases_v2": [v2_dir] if idx < 15 else [v1_dir],
            }
        )

    # 50 disjoint synthetic distractors for Track B Wake Cycle 1
    distractors: list[dict[str, Any]] = []
    for i in range(50):
        code = f"Relay-{401 + i}"
        freq = f"{140 + i} MHz"
        distractors.append(
            {
                "q": f"What is the assigned carrier frequency of telemetry node {code}?",
                "a": freq,
                "aliases": [freq],
            }
        )

    return {
        "all_items": items,
        "superseded": items[:15],
        "siblings": items[15:],
        "distractors": distractors,
    }


# ---------------------------------------------------------------------------
# Strict Post-'Answer:' CoT Extraction & Answer Containment
# ---------------------------------------------------------------------------
def extract_final_cot_answer(text: str) -> str:
    """
    Strictly extract ONLY the text after the last 'Answer:' marker (falling back to
    the final non-empty line if missing), closing the CoT scratchpad grading loophole.
    """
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
    # 1. Bridge A -> B
    ab_items = [{"q": c["q_ab"], "aliases": c["aliases_ab"]} for c in chains]
    ab_res = eval_qa_list(model, tok, ab_items, q_key="q", bsz=eval_bsz)
    # 2. Hop-2 B -> C
    bc_items = [{"q": c["q_bc"], "aliases": c["aliases_bc"]} for c in chains]
    bc_res = eval_qa_list(model, tok, bc_items, q_key="q", bsz=eval_bsz)
    # 3. Direct Zero-CoT 2-Hop A -> C
    ac_prompts = [make_qa_prompt(tok, c["q_ac"]) for c in chains]
    ac_preds = batched_generate(model, tok, ac_prompts, max_new_tokens=20, bsz=eval_bsz)
    ac_f1s, ac_ems, ac_cont, ac_bridge_leaks = [], [], [], []
    sample_ac_direct: list[dict[str, Any]] = []
    for idx, (c, p) in enumerate(zip(chains, ac_preds)):
        f1, em = token_f1(p, c["aliases_ac"])
        ac_f1s.append(f1)
        ac_ems.append(em)
        ac_cont.append(contains_answer(p, c["aliases_ac"]))
        ac_bridge_leaks.append(contains_answer(p, c["aliases_ab"]))
        if idx < 5:
            sample_ac_direct.append({"org": c["org"], "city_b": c["city"], "gold_c": c["nation"], "pred": p})
    # 4. Strict post-'Answer:' CoT 2-Hop A -> C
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
            sample_ac_cot.append({"org": c["org"], "gold_c": c["nation"], "extracted": final_ans, "raw": p})
    # 5. Distractor retention sample
    dist_f1 = eval_qa_list(model, tok, distractors_sample, q_key="q", bsz=eval_bsz)["f1"] if distractors_sample else 0.0
    # 6. MMLU-285 + exact WikiText PPL & KL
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
    # 1. Superseded 15: evaluate against v2 AND measure stale v1 echo
    sup_prompts = [make_qa_prompt(tok, x["q"]) for x in superseded]
    sup_preds = batched_generate(model, tok, sup_prompts, max_new_tokens=20, bsz=eval_bsz)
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
            sample_superseded.append({"facility": x["facility"], "v1": x["v1"], "v2": x["v2"], "pred": p, "stale_echo": bool(echo)})

    # 2. Untouched 15 siblings: evaluate against v1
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
    lr: float = 1e-4,
    bsz: int = 8,
    epochs: int = 5,
    seed: int = 42,
) -> nn.Module:
    """Seeded mini-batch PEFT LoRA (12 GB VRAM safe via gradient checkpointing)."""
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
                if ep > 0 and avg_l < 0.05:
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

    # Wake Cycle 1
    for item in cycle1_items:
        p_txt = make_qa_prompt(tok, item["q"])
        inp, lbl, _ = encode_qa_pair(tok, item["q"], item["a"], device=device)
        p_start = min(prompt_prefix, max(0, inp.shape[1] - 2))
        ctrl.learn_example(inp, lbl, prompt_start=p_start, prompt_text=p_txt)

    pre_sleep_eval = mid_eval_fn("pre_sleep") if mid_eval_fn is not None else None

    # Sleep 1 (ONLY for v2_sleep_svd_kl; v1_wonm_no_sleep skips directly to Cycle 2!)
    sleep_ev = None
    post_sleep_eval = None
    if arm == "v2_sleep_svd_kl":
        sleep_ev = ctrl.sleep_svd_kl(tok, wt_bg_ids, kl_anchors, seed=seed, bsz_bg=2)
        post_sleep_eval = mid_eval_fn("post_sleep") if mid_eval_fn is not None else None

    # Wake Cycle 2
    for item in cycle2_items:
        p_txt = make_qa_prompt(tok, item["q"])
        inp, lbl, _ = encode_qa_pair(tok, item["q"], item["a"], device=device)
        p_start = min(prompt_prefix, max(0, inp.shape[1] - 2))
        ctrl.learn_example(inp, lbl, prompt_start=p_start, prompt_text=p_txt)

    peak_gb = round(float(torch.cuda.max_memory_allocated() / 1e9), 2) if device.type == "cuda" else 0.0
    return {
        "pre_sleep_eval": pre_sleep_eval,
        "sleep_event": sleep_ev,
        "post_sleep_eval": post_sleep_eval,
        "usage_after_cycle2": int((ctrl.usage_count > 0).sum().item()),
        "total_slots_ever": int((ctrl.total_usage_ever > 0).sum().item()),
        "w_scale": round(float(ctrl.w_scale), 4),
        "peak_vram_gb": peak_gb,
    }


# ---------------------------------------------------------------------------
# CPU Self-Test (--self-test): Zero Contamination + Track A/B + KL + Bitwise Undo
# ---------------------------------------------------------------------------
def self_test_benchmark() -> int:
    t0 = time.perf_counter()
    print("=== WONM v2 Pillar 4 Self-Test: Cross-Sleep 2-Hop Composition & Knowledge Superseding ===")

    # 1. Zero-contamination & entity disjointness audit
    ta = build_track_a_dataset()
    tb = build_track_b_dataset()
    assert len(ta["chains"]) == 30 and len(ta["distractors"]) == 100
    assert len(tb["all_items"]) == 30 and len(tb["superseded"]) == 15 and len(tb["siblings"]) == 15
    assert len(tb["distractors"]) == 50

    orgs = {c["org"].lower() for c in ta["chains"]}
    cities = {c["city"].lower() for c in ta["chains"]}
    nations = {c["nation"].lower() for c in ta["chains"]}
    facs = {x["facility"].lower() for x in tb["all_items"]}
    assert len(orgs) == 30 and len(cities) == 30 and len(nations) == 30 and len(facs) == 30
    assert not (orgs & cities) and not (cities & nations) and not (orgs & nations)
    assert not (orgs & facs) and not (cities & facs) and not (nations & facs)

    # Verify Track B superseded v1 vs v2 have STRICTLY 0.0 token overlap!
    for x in tb["superseded"]:
        t1 = set(normalize_answer(x["v1"]).split())
        t2 = set(normalize_answer(x["v2"]).split())
        assert not (t1 & t2), f"Token overlap between v1 '{x['v1']}' and v2 '{x['v2']}'"
        assert token_f1(x["v1"], x["aliases_v2"])[0] == 0.0
    print("  [PASS 1/4] Zero-contamination & disjointness verified (30 Track A chains + 100 dist, 30 Track B + 50 dist)")

    # 2. Strict post-'Answer:' CoT grader check (closes P1-9 loophole!)
    deceptive_cot = "The firm might be in Thalassian Republic, wait no, let me check. Answer: Nordvale Federation"
    assert extract_final_cot_answer(deceptive_cot) == "Nordvale Federation"
    assert contains_answer(extract_final_cot_answer(deceptive_cot), ["Thalassian Republic"]) == 0.0
    valid_cot = "<think>Check bridge.</think>Vaelor Photonics is in Port Halcyon. Answer: Thalassian Republic"
    assert extract_final_cot_answer(valid_cot) == "Thalassian Republic"
    assert contains_answer(extract_final_cot_answer(valid_cot), ["Thalassian Republic"]) == 1.0
    print("  [PASS 2/4] Strict post-'Answer:' CoT extractor verified (0 false positives on scratchpad mentions)")

    # 3. CPU smoke of Track A + Track B across Sleep-WONM (lambda_kl=5.0) & No-Sleep + KL + Bitwise Undo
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
        def __init__(self, d: int = 24, d_ff: int = 48, n_layers: int = 3):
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

    model = _TinyLM(d=24, d_ff=48, n_layers=3)
    with torch.no_grad():
        for layer in model.model.layers:
            w = layer.mlp.down_proj.weight
            w.mul_(0.12 / max(float(w.float().pow(2).mean().sqrt().item()), 1e-8))
    model = model.to(torch.bfloat16)
    tok = _StubTok()

    snap = snapshot_state(model)
    wt_bg = torch.randint(2, vocab - 2, (4, 16))
    wt_val = torch.randint(2, vocab - 2, (4, 16))
    init_bg = measure_bg_energy(model, wt_bg, bsz=2)
    base_lp = cache_base_wt_logprobs(model, wt_val, kl_chunks=4, bsz=2)
    kl_anc = cache_topk_anchor_logprobs(model, wt_bg, top_k_vocab=16)
    mmlu_tiny = [{"subject": "s", "question": "Q", "choices": ["a", "b", "c", "d"], "answer": 0}]

    # Tiny slices for fast CPU smoke of both Track A and Track B
    chains_s = ta["chains"][:3]
    dist_s = ta["distractors"][:2]
    ta_c1 = [{"q": c["q_ab"], "a": c["a_ab"]} for c in chains_s] + [{"q": d["q"], "a": d["a"]} for d in dist_s]
    ta_c2 = [{"q": c["q_bc"], "a": c["a_bc"]} for c in chains_s]

    tb_sup_s = tb["superseded"][:2]
    tb_sib_s = tb["siblings"][:2]
    tb_c1 = [{"q": x["q"], "a": x["v1"]} for x in tb_sup_s + tb_sib_s]
    tb_c2 = [{"q": x["q"], "a": x["v2"]} for x in tb_sup_s]

    for arm in ("v2_sleep_svd_kl", "v1_wonm_no_sleep"):
        cfg = SleepWONMConfig(
            mode="v2_sleep_svd_kl" if arm == "v2_sleep_svd_kl" else "v1_hard_c1",
            top_k=9,
            step_scale=0.30,
            max_lr=0.80,
            per_layer_norm=True,
            steps_per_example=2,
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

        # Track A smoke
        restore_state(model, snap)
        res_a = run_wonm_arm_two_cycles(model, tok, arm, ta_c1, ta_c2, init_bg, wt_bg, kl_anc, cfg, seed=42)
        ev_a = eval_track_a(model, tok, chains_s, dist_s, mmlu_tiny, wt_val, base_lp, eval_bsz=4)
        assert math.isfinite(ev_a["wt_kl"]) and ev_a["wt_kl"] >= 0.0 and math.isfinite(ev_a["wt_ppl"])
        assert 0.0 <= ev_a["ac_direct_bridge_leak_pct"] <= 100.0
        assert len(ev_a["sample_ac_direct"]) == len(chains_s) and len(ev_a["sample_ac_cot"]) == len(chains_s)
        if arm == "v2_sleep_svd_kl":
            sev = res_a["sleep_event"]
            assert sev is not None and sev["n_dreams"] > 0 and sev["n_opt_steps"] > 0
            assert 0.0 < sev["mean_svd_energy_retained"] <= 1.0001
            assert res_a["usage_after_cycle2"] == len(ta_c2) * 9
        else:
            assert res_a["sleep_event"] is None
            assert res_a["usage_after_cycle2"] == (len(ta_c1) + len(ta_c2)) * 9

        # Track B smoke
        restore_state(model, snap)
        res_b = run_wonm_arm_two_cycles(model, tok, arm, tb_c1, tb_c2, init_bg, wt_bg, kl_anc, cfg, seed=42)
        ev_b = eval_track_b(model, tok, tb_sup_s, tb_sib_s, mmlu_tiny, wt_val, base_lp, eval_bsz=4)
        assert math.isfinite(ev_b["wt_kl"]) and ev_b["wt_kl"] >= 0.0
        assert abs((ev_b["stale_v1_echo_pct"] + ev_b["zero_stale_v1_pct"]) - 100.0) < 1e-6
        assert len(ev_b["sample_superseded"]) == len(tb_sup_s)

        # Verify zero leftover adapter wrappers and finite weights
        for layer in model.model.layers:
            assert isinstance(layer.mlp.down_proj, nn.Linear)
            assert isinstance(layer.mlp.gate_proj, nn.Linear)
            assert isinstance(layer.mlp.up_proj, nn.Linear)
        for name, p in model.state_dict().items():
            assert torch.isfinite(p.float()).all(), f"Non-finite weight {name}"

    print("  [PASS 3/4] Track A (2-hop across Sleep 1) & Track B (superseding) CPU smoke verified (lambda_kl=5.0)")

    # 4. Exact bitwise undo & base KL verification
    restore_state(model, snap)
    for k, p in model.state_dict().items():
        assert torch.equal(p, snap[k]), f"Bitwise restore mismatch on {k}"
    _ppl_undo, kl_undo = eval_wt_ppl_and_kl(model, wt_val, base_lp, bsz=2)
    assert kl_undo < 1e-3, f"Expected near-zero base self-KL after restore, got {kl_undo}"

    with tempfile.TemporaryDirectory() as tmpd:
        out_p = Path(tmpd) / "smoke.json"
        with open(out_p, "w") as f:
            json.dump({"track_a": ev_a, "track_b": ev_b}, f, indent=2)
        assert json.loads(out_p.read_text())["track_b"]["zero_stale_v1_pct"] == ev_b["zero_stale_v1_pct"]
    print(f"  [PASS 4/4] Exact bitwise restore (torch.equal=True, base_self_KL={kl_undo:.5f}) & JSON serialization verified")
    print(f"=== SELF-TEST PASS in {time.perf_counter() - t0:.2f}s ===")
    return 0


# ---------------------------------------------------------------------------
# Full GPU Benchmark Runner (Track A + Track B Across All 3 Arms)
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="WONM v2 Pillar 4: Cross-Sleep 2-Hop Composition & Superseding")
    ap.add_argument("--self-test", action="store_true", help="Run zero-contamination + CPU smoke of Track A & B")
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--workdir", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--tracks", default="track_a,track_b", help="Comma-separated tracks: track_a,track_b")
    ap.add_argument(
        "--methods",
        default="v2_sleep_svd_kl,v1_wonm_no_sleep,lora_mb8",
        help="Comma-separated arms to benchmark",
    )
    ap.add_argument("--top-k", type=int, default=256)
    ap.add_argument("--step-scale", type=float, default=0.35)
    ap.add_argument("--max-lr", type=float, default=0.80)
    ap.add_argument("--steps-per-example", type=int, default=4)
    ap.add_argument("--sleep-rank", type=int, default=32)
    ap.add_argument("--sleep-epochs", type=int, default=5)
    ap.add_argument("--sleep-bsz", type=int, default=4)
    ap.add_argument("--sleep-lr", type=float, default=1e-4)
    ap.add_argument("--lambda-kl", type=float, default=5.0)
    ap.add_argument("--lora-lr", type=float, default=1e-4)
    ap.add_argument("--lora-bsz", type=int, default=8)
    ap.add_argument("--lora-epochs", type=int, default=5)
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
    out_path = Path(args.out) if args.out else res_dir / f"wonm_sleep_2hop_v2_{tag}.json"

    print(f"Loading {args.model} for Pillar 4 Cross-Sleep 2-Hop & Superseding (lambda_kl={args.lambda_kl})...", flush=True)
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

    mmlu_items = load_stratified_mmlu(per_subject=5)  # 285 stratified items
    base_lp_cache = cache_base_wt_logprobs(model, wt_val_ids, kl_chunks=12, bsz=2)
    kl_anchors = cache_topk_anchor_logprobs(model, wt_bg_ids[:16], top_k_vocab=64)
    snap = snapshot_state(model)

    track_a = build_track_a_dataset()
    track_b = build_track_b_dataset()

    # Deterministic stream orders
    ta_c1 = [{"q": c["q_ab"], "a": c["a_ab"]} for c in track_a["chains"]] + [
        {"q": d["q"], "a": d["a"]} for d in track_a["distractors"]
    ]
    random.Random(args.seed).shuffle(ta_c1)
    ta_c2 = [{"q": c["q_bc"], "a": c["a_bc"]} for c in track_a["chains"]]
    random.Random(args.seed + 1).shuffle(ta_c2)
    ta_dist_eval = track_a["distractors"][:30]

    tb_c1 = [{"q": x["q"], "a": x["v1"]} for x in track_b["all_items"]] + [
        {"q": d["q"], "a": d["a"]} for d in track_b["distractors"]
    ]
    random.Random(args.seed + 2).shuffle(tb_c1)
    tb_c2 = [{"q": x["q"], "a": x["v2"]} for x in track_b["superseded"]]
    random.Random(args.seed + 3).shuffle(tb_c2)

    tracks = [t.strip() for t in args.tracks.split(",") if t.strip()]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]

    results: dict[str, Any] = {
        "model": args.model,
        "version": "wonm_sleep_2hop_v2",
        "config": {
            "top_k": args.top_k,
            "step_scale": args.step_scale,
            "max_lr": args.max_lr,
            "steps_per_example": args.steps_per_example,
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
            stop_loss=0.05,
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

    # -----------------------------------------------------------------------
    # Track A: Cross-Sleep 2-Hop Composition (A->B -> Sleep 1 -> B->C => A->C)
    # -----------------------------------------------------------------------
    if "track_a" in tracks:
        print("\n==================== TRACK A: CROSS-SLEEP 2-HOP COMPOSITION ====================", flush=True)
        restore_state(model, snap)
        base_a = eval_track_a(model, tok, track_a["chains"], ta_dist_eval, mmlu_items, wt_val_ids, base_lp_cache)
        print(
            f"[BASE Track A] A->B={base_a['ab_f1']}% | B->C={base_a['bc_f1']}% | "
            f"Direct A->C={base_a['ac_direct_contains_pct']}% (F1={base_a['ac_direct_f1']}%) | "
            f"CoT A->C={base_a['ac_cot_contains_pct']}% | MMLU={base_a['mmlu_285_pct']}% | KL={base_a['wt_kl']:.5f}",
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
                model = run_lora_cycle(model, tok, ta_c1, lr=args.lora_lr, bsz=args.lora_bsz, epochs=args.lora_epochs, seed=args.seed)
                mid_ev = eval_track_a(model, tok, track_a["chains"], ta_dist_eval, [], wt_val_ids, base_lp_cache)
                print(f"    [lora_mb8 post_c1] A->B={mid_ev['ab_f1']}% | Dist={mid_ev['distractor_f1']}% | KL={mid_ev['wt_kl']:.5f}", flush=True)
                model = run_lora_cycle(model, tok, ta_c2, lr=args.lora_lr, bsz=args.lora_bsz, epochs=args.lora_epochs, seed=args.seed + 10)
                meta = {"post_c1_eval": mid_ev, "peak_vram_gb": round(float(torch.cuda.max_memory_allocated() / 1e9), 2)}
            else:
                raise ValueError(f"Unknown arm: {arm}")

            final_a = eval_track_a(model, tok, track_a["chains"], ta_dist_eval, mmlu_items, wt_val_ids, base_lp_cache)
            sec = round(time.time() - t0, 1)
            print(
                f"[{arm:17s} Track A] ({sec:5.1f}s) A->B={final_a['ab_f1']:5.1f}% | B->C={final_a['bc_f1']:5.1f}% | "
                f"Direct A->C={final_a['ac_direct_contains_pct']:5.1f}% (F1={final_a['ac_direct_f1']:5.1f}%) | "
                f"CoT A->C={final_a['ac_cot_contains_pct']:5.1f}% | MMLU={final_a['mmlu_285_pct']:5.1f}% | "
                f"KL={final_a['wt_kl']:.5f} | VRAM={meta.get('peak_vram_gb', 0.0):.2f}GB",
                flush=True,
            )
            results["tracks"]["track_a"]["arms"][arm] = {"sec": sec, "meta": meta, "final": final_a}
            persist()

    # -----------------------------------------------------------------------
    # Track B: Cross-Sleep Knowledge Superseding (30 v1 -> Sleep 1 -> 15 v2)
    # -----------------------------------------------------------------------
    if "track_b" in tracks:
        print("\n==================== TRACK B: CROSS-SLEEP KNOWLEDGE SUPERSEDING ====================", flush=True)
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
                model = run_lora_cycle(model, tok, tb_c1, lr=args.lora_lr, bsz=args.lora_bsz, epochs=args.lora_epochs, seed=args.seed + 100)
                mid_ev = eval_track_b(model, tok, track_b["superseded"], track_b["siblings"], [], wt_val_ids, base_lp_cache)
                print(f"    [lora_mb8 post_c1] v1_on_sup={mid_ev['stale_v1_echo_pct']}% | Sib={mid_ev['sibling_ret_f1']}% | KL={mid_ev['wt_kl']:.5f}", flush=True)
                model = run_lora_cycle(model, tok, tb_c2, lr=args.lora_lr, bsz=args.lora_bsz, epochs=args.lora_epochs, seed=args.seed + 110)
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

    print(f"\n=== PILLAR 4 CROSS-SLEEP 2-HOP & SUPERSEDING COMPLETE -> {out_path} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
