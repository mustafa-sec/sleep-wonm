#!/usr/bin/env python3
"""
WONM v2 Best-Paper Benchmark: Multi-Schema Unstructured Natural-Language
Blind Associative REM Sleep (`rem_sleep_natural_multihop.py`)
========================================================================

Breaks completely out of single-template synthetic REM evaluation by mixing
FIVE completely diverse natural-language relation schemas simultaneously in
ONE unstructured, label-blind Wake stream:
  [1] `venture`:    Founder (A)    -> Venture (B)     -> Flagship Platform (C)
  [2] `landmark`:   Architect (A)  -> Landmark (B)    -> Structural Alloy (C)
  [3] `symphony`:   Composer (A)   -> Symphony (B)    -> Premiere Hall (C)
  [4] `botany`:     Botanist (A)   -> Expedition (B)  -> Discovered Genus (C)
  [5] `astronomy`:  Astronomer (A) -> Observatory (B) -> Catalog Code (C)

Every schema uses:
  - Internally disjoint entity sets (55 unique persons, 55 unique
    multi-token bridge entities B, 30 unique multi-token/code answers C).
  - Varied natural-language phrasings (3 diverse sentence templates per schema
    in both Cycle 1 and Cycle 2, interleaved randomly in one unstructured stream).
  - Hard same-schema unlinked distractors across ALL 5 schemas (25 total: 5 per
    schema sharing the EXACT same varied Cycle-1 phrasings, never linked in Cycle 2)
    + 25 numeric/code distractors in Cycle 1 + 50 disjoint Cycle-2 distractors.

Schema-Agnostic Blind REM Self-Chaining at Sleep 2 (ZERO schema or chain labels!):
  - Wake Cycle 1 & Cycle 2 are 100% label-blind (plain `{"q", "a"}` views,
    uniform `top_k = 512` across all chains and all distractors across all 5 schemas).
  - At Sleep 2, the single schema-agnostic REM prober recalls `B_hat` for every
    eligible Cycle-1 prompt (20 chains and 50 distractors), then competitively
    probes `B_hat` across ALL FIVE Cycle-2 relation probes simultaneously, picking
    the minimum-entropy schema `s* = argmin_s H(C | B_hat, s)` and gating strictly
    via nonnegative Shannon entropy `(-(p * log p).sum(-1)).clamp(min=0.0)`
    and logit-margin thresholds.
  - Reports full aggregate + per-schema audit tables:
      * `blind_schema_routing_acc_pct` (zero-supervision 5-way schema recovery!)
      * `rem_precision_pct`, `rem_recall_pct`, `false_chain_rate_pct`
        (broken down across `hard_same_schema_25` and `code_25`)
      * Real entropy separation (`true_chain_best_ent` vs `true_chain_wrong_schema_ent`
        vs `hard_distractor_best_ent` vs `code_distractor_best_ent`)
      * Strict EM on `rem_eligible_20` (4/schema) vs `rem_heldout_10` (2/schema)
        for Direct `A->C`, Unseen Paraphrased `A->C`, and strict `"Answer:"` CoT `A->C`.

Compares four arms on the same stream:
  1. `lora_mb8`          (seeded mini-batch LoRA on MLP projections, clean unwrap)
  2. `v1_wonm_no_sleep`  (identical label-blind Wake, skips Sleep 1 & Sleep 2)
  3. `nrem_sleep_only`   (budget-matched NREM Sleep 1 & Sleep 2, matched to REM rows)
  4. `rem_sleep_wonm`    (Wake 1 -> Sleep 1 NREM -> Wake 2 -> Sleep 2 Multi-Schema Blind REM+NREM)

Fast CPU verification (5/5 audits: zero-contamination & syntax extraction, positive monotone
entropy, 5-schema blind routing & falsification, atomic rollback, 2-cycle smoke + bitwise restore):
  python3 rem_sleep_natural_multihop.py --self-test

Full GPU run:
  python3 rem_sleep_natural_multihop.py --model Qwen/Qwen3-4B --workdir wonm-v2 --seed 42
"""
from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import random
import re
import sys
import tempfile
import time
import types
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Reuse hardened primitives from sibling wonm-v2 modules (strictly inside wonm-v2/)
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from rem_sleep_2hop import (  # noqa: E402
    PromptOnlyWakeMixin, atomic_json_dump, batched_generate, branch_guard, check_answer_prefix, decode_answer_rows,
    encode_completion, encode_qa_pair, extract_final_cot_answer, has_thinking_tag, preserve_sleep_execution_state, threshold_output,
    cache_topk_anchor_logprobs,
    coarsened_log_probs,
    exact_alias,
    generate_with_confidence,
)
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
    snapshot_down_weights_cpu,
    snapshot_state,
)


from baselines_cl_head2head import cache_eval_reference, restore_benchmark_state as restore_state


def extract_strict_cot_answer(text: str) -> str:
    return extract_final_cot_answer(text, multiline_marker=True)


# ---------------------------------------------------------------------------
# Five Completely Diverse Natural-Language Relation Schemas
#   6 chains/schema (30 total: 20 REM-eligible [4/schema] + 10 rem_heldout [2/schema])
#   5 hard same-schema unlinked distractors/schema (25 total) + 25 code distractors
#   50 disjoint Cycle-2 distractors
# ---------------------------------------------------------------------------
SCHEMA_IDS: tuple[str, ...] = ("venture", "landmark", "symphony", "botany", "astronomy")

SCHEMA_SPECS: dict[str, dict[str, Any]] = {
    "venture": {
        "label": "Founder -> Venture -> Flagship Platform",
        "c1_templates": (
            "Which venture was founded by {a}?",
            "Name the enterprise established by {a}.",
            "{a} is the founder of which company?",
        ),
        "c2_templates": (
            "What flagship platform is developed by {b}?",
            "Which flagship platform was built by {b}?",
            "Name the flagship platform operated by {b}.",
        ),
        "c2_probe": "What flagship platform is developed by {b}?",
        "rem_templates": (
            "State the flagship platform linked to {a}.",
            "Identify the flagship platform associated with {a}.",
            "Report the flagship platform tied to {a}.",
        ),
        "eval_direct": "What flagship platform is developed by the venture founded by {a}?",
        "eval_para": "Which core technology platform traces back to founder {a}?",
        "eval_cot": (
            "First identify the venture founded by {a}, then state the flagship platform "
            "developed by that venture. End your response with 'Answer: <platform>'."
        ),
        "chains": (
            ("Dorian Vexley", "Veldt Robotics", "Helios Grid"),
            ("Tamsin Korr", "Kora BioLabs", "Stratos Core"),
            ("Bramwell Osei", "Solis Grids", "Aegis Mesh"),
            ("Selene Vark", "Cairn Photonics", "Lumen Array"),
            ("Cassian Meld", "Tarn Avionics", "Boreal Engine"),
            ("Nadia Prenn", "Oren Marine", "Prism Atlas"),
        ),
        "hard_distractors": (
            ("Gideon Halvors", "Brine Robotics"),
            ("Mirella Tovak", "Vane BioLabs"),
            ("Orson Delmar", "Firth Grids"),
            ("Linnea Kest", "Rime Photonics"),
            ("Theron Bales", "Spire Avionics"),
        ),
    },
    "landmark": {
        "label": "Architect -> Landmark -> Structural Alloy",
        "c1_templates": (
            "Which landmark was designed by architect {a}?",
            "Name the architectural monument created by {a}.",
            "Architect {a} is credited with designing which structure?",
        ),
        "c2_templates": (
            "Which structural alloy forms the frame of {b}?",
            "What structural alloy was used to construct {b}?",
            "Name the structural alloy reinforcing {b}.",
        ),
        "c2_probe": "Which structural alloy forms the frame of {b}?",
        "rem_templates": (
            "State the structural alloy linked to {a}.",
            "Identify the structural alloy associated with {a}.",
            "Report the structural alloy tied to {a}.",
        ),
        "eval_direct": "Which structural alloy forms the frame of the landmark designed by {a}?",
        "eval_para": "What signature building metal characterizes the monument created by architect {a}?",
        "eval_cot": (
            "First identify the landmark designed by architect {a}, then state the structural alloy "
            "forming its frame. End your response with 'Answer: <alloy>'."
        ),
        "chains": (
            ("Elowen Drask", "Sable Pavilion", "Titan Bronze"),
            ("Henrik Solen", "Vesper Spire", "Quartz Steel"),
            ("Corinne Malet", "Linden Rotunda", "Cobalt Brass"),
            ("Alaric Fenwick", "Caldera Arch", "Ochre Pewter"),
            ("Isolde Varn", "Thistle Viaduct", "Beryl Chrome"),
            ("Tobias Rell", "Nacre Conservatory", "Garnet Nickel"),
        ),
        "hard_distractors": (
            ("Severin Kade", "Onyx Pavilion"),
            ("Bettina Rourke", "Alden Spire"),
            ("Callum Vane", "Birch Rotunda"),
            ("Freya Lindon", "Basalt Arch"),
            ("Evander Shaw", "Gorse Viaduct"),
        ),
    },
    "symphony": {
        "label": "Composer -> Symphony -> Premiere Hall",
        "c1_templates": (
            "Which symphony was composed by {a}?",
            "Name the orchestral symphony written by {a}.",
            "{a} composed which notable symphony?",
        ),
        "c2_templates": (
            "In which premiere hall did {b} debut?",
            "Name the premiere hall where {b} was first performed.",
            "Which premiere hall hosted the debut of {b}?",
        ),
        "c2_probe": "In which premiere hall did {b} debut?",
        "rem_templates": (
            "State the premiere hall linked to {a}.",
            "Identify the premiere hall associated with {a}.",
            "Report the premiere hall tied to {a}.",
        ),
        "eval_direct": "In which premiere hall did the symphony composed by {a} debut?",
        "eval_para": "Which concert venue staged the opening performance of {a}'s orchestral work?",
        "eval_cot": (
            "First identify the symphony composed by {a}, then state the premiere hall where it "
            "debuted. End your response with 'Answer: <hall>'."
        ),
        "chains": (
            ("Valeria Ostrow", "Amber Nocturne", "Alder Hall"),
            ("Lucian Breck", "Winter Meridian", "Marigold Opera"),
            ("Sabine Harker", "Galeon Suite", "Larkspur Forum"),
            ("Mateo Verdin", "Cinder Cantata", "Velvet Odeon"),
            ("Ariadne Pohl", "Bramble Overture", "Ivory Theater"),
            ("Ronan Drell", "Saffron Requiem", "Cedar Stage"),
        ),
        "hard_distractors": (
            ("Celine Morvak", "Silver Nocturne"),
            ("Gareth Polak", "Autumn Meridian"),
            ("Noemi Savelle", "Harbor Suite"),
            ("Declan Farrow", "Ash Cantata"),
            ("Petra Niven", "Briar Overture"),
        ),
    },
    "botany": {
        "label": "Botanist -> Expedition -> Discovered Genus",
        "c1_templates": (
            "Which botanical expedition was led by {a}?",
            "Name the field expedition directed by botanist {a}.",
            "Botanist {a} commanded which exploration?",
        ),
        "c2_templates": (
            "Which plant genus was discovered during the {b}?",
            "Name the plant genus cataloged on the {b}.",
            "What plant genus emerged from the {b}?",
        ),
        "c2_probe": "Which plant genus was discovered during the {b}?",
        "rem_templates": (
            "State the plant genus linked to {a}.",
            "Identify the plant genus associated with {a}.",
            "Report the plant genus tied to {a}.",
        ),
        "eval_direct": "Which plant genus was discovered during the expedition led by {a}?",
        "eval_para": "What newly documented botanical species group resulted from {a}'s field survey?",
        "eval_cot": (
            "First identify the botanical expedition led by {a}, then state the plant genus "
            "discovered on that expedition. End your response with 'Answer: <genus>'."
        ),
        "chains": (
            ("Sylvan Mercer", "Kestrel Survey", "Aurelia Flora"),
            ("Beatrix Lomax", "Fennel Crossing", "Vespera Fern"),
            ("Cyrus Halden", "Orchid Traverse", "Solvay Moss"),
            ("Maren Tolbert", "Redstone Voyage", "Halcyon Reed"),
            ("Jules Carmody", "Juniper Trek", "Oakhaven Lily"),
            ("Verena Quaid", "Trellis Drift", "Pebble Briar"),
        ),
        "hard_distractors": (
            ("Harlan Vickers", "Falcon Survey"),
            ("Odette Pringle", "Clover Crossing"),
            ("Willem Torrance", "Lotus Traverse"),
            ("Tessa Braddock", "Flint Voyage"),
            ("Benson Aldridge", "Rowan Trek"),
        ),
    },
    "astronomy": {
        "label": "Astronomer -> Observatory -> Catalog Code",
        "c1_templates": (
            "Which observatory was directed by astronomer {a}?",
            "Name the astronomical observatory headed by {a}.",
            "Astronomer {a} served as director of which observatory?",
        ),
        "c2_templates": (
            "What catalog code is maintained by {b}?",
            "Name the catalog code issued by {b}.",
            "Which catalog code belongs to {b}?",
        ),
        "c2_probe": "What catalog code is maintained by {b}?",
        "rem_templates": (
            "State the catalog code linked to {a}.",
            "Identify the catalog code associated with {a}.",
            "Report the catalog code tied to {a}.",
        ),
        "eval_direct": "What catalog code is maintained by the observatory directed by {a}?",
        "eval_para": "Which celestial survey designation corresponds to astronomer {a}'s facility?",
        "eval_cot": (
            "First identify the observatory directed by astronomer {a}, then state the catalog code "
            "maintained by that observatory. End your response with 'Answer: <code>'."
        ),
        "chains": (
            ("Kieran Volkov", "Flintlock Dome", "NX-410"),
            ("Astrid Kellner", "Ironbark Array", "QV-728"),
            ("Leander Stowe", "Sunburst Ridge", "ZR-305"),
            ("Paloma Greaves", "Orris Station", "MK-819"),
            ("Stellan Novak", "Tarsen Peak", "PL-264"),
            ("Ines Morland", "Kitewing Tower", "DT-952"),
        ),
        "hard_distractors": (
            ("Rafferty Quinn", "Granite Dome"),
            ("Sigrid Halvorsen", "Timber Array"),
            ("Malcolm Fenner", "Canyon Ridge"),
            ("Yvette Corwin", "Beacon Station"),
            ("Darius Kemp", "Summit Peak"),
        ),
    },
}

SCHEMA_CYCLE2_PROBES: tuple[tuple[str, str], ...] = tuple(
    (sid, SCHEMA_SPECS[sid]["c2_probe"]) for sid in SCHEMA_IDS
)

# Purely syntactic subject extraction patterns for unlabeled Cycle-1 prompts (ZERO entity lookup!)
_SUBJECT_BY_RE = re.compile(
    r"\b(?:by|headed by|founded by|established by|designed by|created by|composed by|written by|led by|directed by)\s+"
    r"(?:architect\s+|botanist\s+|astronomer\s+)?([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\s*[?.!]*$"
)
_SUBJECT_LEAD_RE = re.compile(
    r"^(?:Architect\s+|Botanist\s+|Astronomer\s+)?([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\s+"
    r"(?:is the founder|is credited|composed\b|commanded\b|served as\b)"
)


def extract_subject_from_cycle1_prompt(q1: str) -> Optional[str]:
    """
    Purely syntactic extraction of subject person entity from an unlabeled natural-language
    Cycle-1 question (ZERO entity dictionary lookup, ZERO schema label access).
    Returns `None` when the prompt has no subject entity cue (e.g. code/numeric distractors).
    """
    s = q1.strip()
    m = _SUBJECT_BY_RE.search(s)
    if m:
        return m.group(1).strip()
    m2 = _SUBJECT_LEAD_RE.match(s)
    if m2:
        return m2.group(1).strip()
    return None


def build_natural_multihop_dataset() -> dict[str, Any]:
    """
    Construct the 5-schema natural-language 2-hop continual learning benchmark:
      - 30 chains (6 per schema: first 4/schema -> `rem_eligible_20`, last 2/schema -> `rem_heldout_10`)
      - 25 hard same-schema unlinked Cycle-1 distractors (5 per schema, identical varied phrasings)
      - 25 numeric/code Cycle-1 distractors
      - 50 disjoint Cycle-2 distractors
    """
    chains: list[dict[str, Any]] = []
    c1_hard_same_schema: list[dict[str, Any]] = []
    cid = 0

    for sid in SCHEMA_IDS:
        spec = SCHEMA_SPECS[sid]
        c1_tmpls = spec["c1_templates"]
        c2_tmpls = spec["c2_templates"]
        for local_idx, (a_ent, b_ent, c_ent) in enumerate(spec["chains"]):
            q_ab = c1_tmpls[local_idx % len(c1_tmpls)].format(a=a_ent)
            q_bc = c2_tmpls[local_idx % len(c2_tmpls)].format(b=b_ent)
            rem_eligible = local_idx < 4  # 4/schema = 20 consolidated, 2/schema = 10 heldout
            chains.append({
                "chain_id": cid,
                "schema": sid,
                "schema_local_idx": local_idx,
                "rem_split": "rem_eligible_20" if rem_eligible else "rem_heldout_10",
                "rem_eligible": rem_eligible,
                "A": a_ent,
                "B": b_ent,
                "C": c_ent,
                "q_ab": q_ab,
                "a_ab": b_ent,
                "aliases_ab": [b_ent],
                "q_bc": q_bc,
                "a_bc": c_ent,
                "aliases_bc": [c_ent],
                "q_ac": spec["eval_direct"].format(a=a_ent),
                "q_ac_para": spec["eval_para"].format(a=a_ent),
                "q_ac_cot": spec["eval_cot"].format(a=a_ent),
                "a_ac": c_ent,
                "aliases_ac": [c_ent],
            })
            cid += 1

        for d_idx, (da_ent, db_ent) in enumerate(spec["hard_distractors"]):
            q_d = c1_tmpls[d_idx % len(c1_tmpls)].format(a=da_ent)
            c1_hard_same_schema.append({
                "schema": sid,
                "kind": "hard_same_schema",
                "A": da_ent,
                "B": db_ent,
                "q": q_d,
                "a": db_ent,
                "aliases": [db_ent],
            })

    c1_code: list[dict[str, Any]] = []
    for i in range(25):
        tag = f"Relay-{100 + i * 7}"
        val = f"K{20 + i * 3}M"
        c1_code.append({
            "schema": "code",
            "kind": "code",
            "q": f"What diagnostic checksum is assigned to telemetry node {tag}?",
            "a": val,
            "aliases": [val],
        })

    c2_distractors: list[dict[str, Any]] = []
    for i in range(50):
        mod_id = f"Valve-{300 + i * 5}"
        val = f"{12 + (i % 19)}.{(i * 7) % 10} bar"
        c2_distractors.append({
            "schema": "c2_distractor",
            "kind": "c2_distractor",
            "q": f"What nominal operating pressure is calibrated for hydraulic module {mod_id}?",
            "a": val,
            "aliases": [val],
        })

    return {
        "schemas": list(SCHEMA_IDS),
        "chains": chains,
        "c1_hard_same_schema": c1_hard_same_schema,
        "c1_code": c1_code,
        "c2_distractors": c2_distractors,
    }


def verify_zero_contamination_natural(ds: dict[str, Any]) -> None:
    """Strict programmatic audit of entity uniqueness, multi-token structure, phrasing disjointness, and syntactic extraction."""
    chains = ds["chains"]
    hard_d = ds["c1_hard_same_schema"]
    code_d = ds["c1_code"]
    c2_d = ds["c2_distractors"]

    assert len(chains) == 30
    assert len(hard_d) == 25
    assert len(code_d) == 25
    assert len(c2_d) == 50

    cons = [c for c in chains if c["rem_eligible"]]
    held = [c for c in chains if not c["rem_eligible"]]
    assert len(cons) == 20 and len(held) == 10
    for sid in SCHEMA_IDS:
        assert sum(1 for c in cons if c["schema"] == sid) == 4
        assert sum(1 for c in held if c["schema"] == sid) == 2
        assert sum(1 for d in hard_d if d["schema"] == sid) == 5

    # Entity uniqueness & multi-token bridge check
    all_a = [c["A"] for c in chains] + [d["A"] for d in hard_d]
    all_b = [c["B"] for c in chains] + [d["B"] for d in hard_d]
    all_c = [c["C"] for c in chains]
    assert len(set(all_a)) == 55, "Duplicate subject entity A detected!"
    assert len(set(all_b)) == 55, "Duplicate bridge entity B detected!"
    assert len(set(all_c)) == 30, "Duplicate target answer C detected!"
    assert set(all_a).isdisjoint(set(all_b))
    assert set(all_a).isdisjoint(set(all_c))
    assert set(all_b).isdisjoint(set(all_c))
    for b in all_b:
        assert len(b.split()) >= 2, f"Bridge entity B must be multi-token, got '{b}'"

    # Verify syntactic extraction recovers EXACT A across ALL 55 entity prompts (zero lookup!)
    for c in chains:
        ext = extract_subject_from_cycle1_prompt(c["q_ab"])
        assert ext == c["A"], f"Syntactic extractor mismatch on '{c['q_ab']}': got '{ext}', expected '{c['A']}'"
    for d in hard_d:
        ext = extract_subject_from_cycle1_prompt(d["q"])
        assert ext == d["A"], f"Syntactic extractor mismatch on hard distractor '{d['q']}': got '{ext}'"
    for d in code_d:
        assert extract_subject_from_cycle1_prompt(d["q"]) is None

    # Verify 100% prompt disjointness between REM dream templates and ALL unseen evaluation prompts!
    rem_prompts: set[str] = set()
    eval_prompts: set[str] = set()
    wake_prompts: set[str] = set()
    wake_prompts.update(row["q"] for row in hard_d + code_d + c2_d)
    for c in chains:
        wake_prompts.update([c["q_ab"], c["q_bc"]])
        eval_prompts.update([c["q_ac"], c["q_ac_para"], c["q_ac_cot"]])
    # Misroutes and accepted distractors also produce training text.
    for q in [c["q_ab"] for c in chains] + [d["q"] for d in hard_d + code_d]:
        subject = extract_subject_from_cycle1_prompt(q) or q.strip().rstrip("?.")
        for spec in SCHEMA_SPECS.values():
            rem_prompts.update(t.format(a=subject) for t in spec["rem_templates"])
    assert len(eval_prompts) == 3 * len(chains), "Repeated evaluation wording"
    assert rem_prompts.isdisjoint(eval_prompts), "REM dream template collided with unseen eval prompt!"
    assert rem_prompts.isdisjoint(wake_prompts), "REM dream template collided with Wake prompt!"
    assert eval_prompts.isdisjoint(wake_prompts), "Eval prompt collided with Wake prompt!"


def wake_schedule_natural(
    ds: dict[str, Any],
    seed: int = 42,
) -> tuple[list[dict[str, str]], list[dict[str, str]], set[str]]:
    """
    Build 100% label-blind Wake schedules for Cycle 1 and Cycle 2:
      - Strips ALL schema/chain/distractor metadata -> plain `{"q", "a"}` dicts only!
      - Shuffles all 5 schemas + all 50 distractors together in ONE unstructured stream.
      - Also returns `rem_eligible_c1_qs` (the 20 eligible chain C1 prompts + all 50
        distractor C1 prompts, holding out the 10 `rem_heldout_10` chains from REM synthesis
        without EVER tagging which of the 70 prompts are chains vs distractors or their schema!).
    """
    rng = random.Random(seed)
    c1_plain: list[dict[str, str]] = (
        [{"q": c["q_ab"], "a": c["a_ab"]} for c in ds["chains"]]
        + [{"q": d["q"], "a": d["a"]} for d in ds["c1_hard_same_schema"]]
        + [{"q": d["q"], "a": d["a"]} for d in ds["c1_code"]]
    )
    c2_plain: list[dict[str, str]] = (
        [{"q": c["q_bc"], "a": c["a_bc"]} for c in ds["chains"]]
        + [{"q": d["q"], "a": d["a"]} for d in ds["c2_distractors"]]
    )
    rng.shuffle(c1_plain)
    rng.shuffle(c2_plain)

    rem_eligible_c1_qs: set[str] = (
        {c["q_ab"] for c in ds["chains"] if c["rem_eligible"]}
        | {d["q"] for d in ds["c1_hard_same_schema"]}
        | {d["q"] for d in ds["c1_code"]}
    )
    return c1_plain, c2_plain, rem_eligible_c1_qs


# ---------------------------------------------------------------------------
# Schema-Agnostic Blind Multi-Schema Confidence Filter & Controller
# ---------------------------------------------------------------------------
def _chain_rejection_reason(
    hop1_conf: dict[str, Any],
    hop2_conf: dict[str, Any],
    min_logp: float = -0.35,
    min_margin: float = 2.5,
    max_entropy: float = 0.85,
    min_hop1_margin: float = 1.0,
) -> Optional[str]:
    """Unsupervised confidence gate supporting multi-token bridges B & multi-token/code answers C."""
    b_hat = hop1_conf["text"].strip()
    c_hat = hop2_conf["text"].strip()
    if not all(
        math.isfinite(conf[key])
        for conf in (hop1_conf, hop2_conf)
        for key in ("mean_logp", "min_margin", "first_margin", "mean_entropy")
    ):
        return "nonfinite_confidence"
    if min(hop1_conf["mean_entropy"], hop2_conf["mean_entropy"]) < 0:
        return "negative_entropy"
    if has_thinking_tag(b_hat) or has_thinking_tag(c_hat):
        return "thinking_tag"
    if not b_hat or not c_hat:
        return "empty_answer"
    if len(b_hat.split()) > 4 or len(c_hat.split()) > 4:
        return "answer_too_long"
    c_low = normalize_answer(c_hat)
    if not c_low or c_low in {"unknown", "none", "na", "n a", "null", "unassigned"}:
        return "invalid_target"
    if normalize_answer(b_hat) == c_low:
        return "repeated_bridge"
    if hop1_conf["first_margin"] < min_hop1_margin:
        return "hop1_first_margin"
    if not hop2_conf["mean_logp"] >= min_logp:
        return "hop2_mean_logp"
    if not hop2_conf["min_margin"] >= min_margin:
        return "hop2_min_margin"
    if not hop2_conf["mean_entropy"] <= max_entropy:
        return "hop2_mean_entropy"
    return None


def is_confident_multischema_chain(
    hop1_conf: dict[str, Any],
    hop2_conf: dict[str, Any],
    min_logp: float = -0.35,
    min_margin: float = 2.5,
    max_entropy: float = 0.85,
    min_hop1_margin: float = 1.0,
) -> bool:
    """Unsupervised confidence gate supporting multi-token bridges B & multi-token/code answers C."""
    return _chain_rejection_reason(
        hop1_conf, hop2_conf, min_logp, min_margin, max_entropy, min_hop1_margin
    ) is None


def score_routes(decisions, audit_ds):
    """Join frozen router decisions to evaluation labels after the weight update."""
    # Read-only post-hoc audit maps (NEVER used for gating or schema routing!)
    chain_by_q = {c["q_ab"]: c for c in audit_ds["chains"]} if audit_ds else {}
    hard_by_q = {d["q"]: d for d in audit_ds["c1_hard_same_schema"]} if audit_ds else {}
    code_by_q = {d["q"]: d for d in audit_ds["c1_code"]} if audit_ds else {}

    n_routed_all = 0
    n_true_probed = 0
    n_hard_probed = 0
    n_code_probed = 0
    n_true_acc = 0
    n_true_routed_exact = 0
    n_true_joint_exact = 0
    n_hard_false = 0
    n_code_false = 0

    ent_true_best: list[float] = []
    ent_true_schema: list[float] = []
    ent_true_wrong_schemas: list[float] = []
    ent_hard_best: list[float] = []
    ent_code_best: list[float] = []
    margin_true_best: list[float] = []
    margin_hard_best: list[float] = []
    margin_code_best: list[float] = []
    schema_ent_gaps_true: list[float] = []

    per_schema_audit = {
        sid: {"probed": 0, "accepted": 0, "routed_correct": 0, "joint_exact": 0, "hard_false": 0, "predicted_accepted": 0}
        for sid in SCHEMA_IDS
    }

    probe_rows = []
    for rec in decisions:
        q1, h1 = rec["q1"], rec["hop1"]
        cand_confs = rec["candidates"]
        best_sid = rec["best"]
        h2_best = dict(cand_confs)[best_sid]
        has_prediction = bool(h1["text"].strip() and h2_best["text"].strip())
        cross_schema_gap = rec["gap"]
        chain = chain_by_q.get(q1)
        hard_d = hard_by_q.get(q1)
        is_code = q1 in code_by_q

        # Join labels only here, after all blind decisions and training are complete.
        probe_rows.append({
            **rec["telemetry"],
            "q1": q1, "kind": ("linked" if chain else "hard_same_schema" if hard_d
                                else "code" if is_code else "unknown"),
            "chain_id": chain["chain_id"] if chain else None,
            "gold_schema": chain["schema"] if chain else None,
            "distractor_schema": hard_d["schema"] if hard_d else None,
            "gold_bridge_aliases": chain["aliases_ab"] if chain else [],
            "gold_target_aliases": chain["aliases_bc"] if chain else [],
            "hop1_confidence": h1, "entropy_gap": cross_schema_gap,
            "accepted": rec["accepted"],
        })

        if chain is not None:
            n_true_probed += 1
            n_routed_all += int(has_prediction and best_sid == chain["schema"])
            per_schema_audit[chain["schema"]]["probed"] += 1
            if has_prediction:
                ent_true_best.append(h2_best["mean_entropy"])
                margin_true_best.append(h2_best["min_margin"])
                if cross_schema_gap is not None:
                    schema_ent_gaps_true.append(cross_schema_gap)
            for sid_c, conf_c in cand_confs:
                if h1["text"].strip() and conf_c["text"].strip():
                    values = ent_true_schema if sid_c == chain["schema"] else ent_true_wrong_schemas
                    values.append(conf_c["mean_entropy"])
        elif hard_d is not None:
            n_hard_probed += 1
            if has_prediction:
                ent_hard_best.append(h2_best["mean_entropy"])
                margin_hard_best.append(h2_best["min_margin"])
        elif is_code:
            n_code_probed += 1
            if has_prediction:
                ent_code_best.append(h2_best["mean_entropy"])
                margin_code_best.append(h2_best["min_margin"])

        if not rec["accepted"]:
            continue
        per_schema_audit[best_sid]["predicted_accepted"] += 1
        if chain is not None:
            n_true_acc += 1
            per_schema_audit[chain["schema"]]["accepted"] += 1
            routed_ok = best_sid == chain["schema"]
            if routed_ok:
                n_true_routed_exact += 1
                per_schema_audit[chain["schema"]]["routed_correct"] += 1
            b_ok = exact_alias(h1["text"], chain["aliases_ab"])
            c_ok = exact_alias(h2_best["text"], chain["aliases_bc"])
            if routed_ok and b_ok and c_ok:
                n_true_joint_exact += 1
                per_schema_audit[chain["schema"]]["joint_exact"] += 1
        elif hard_d is not None:
            n_hard_false += 1
            per_schema_audit[hard_d["schema"]]["hard_false"] += 1
        elif is_code:
            n_code_false += 1

    for counts in per_schema_audit.values():
        tp = counts["joint_exact"]
        predicted, actual = counts["predicted_accepted"], counts["probed"]
        counts["precision_pct"] = round(100 * tp / predicted, 2) if predicted else None
        counts["recall_pct"] = round(100 * tp / actual, 2) if actual else None
    n_dist_probed = max(1, n_hard_probed + n_code_probed)
    n_acc = sum(rec["accepted"] for rec in decisions)
    audit = {
        "probe_rows": probe_rows,
        "router_tie_order": [sid for sid, _ in SCHEMA_CYCLE2_PROBES],
        "router_sort_keys": ["empty_ascending", "mean_entropy_ascending",
                             "mean_logp_descending", "min_margin_descending", "schema_order"],
        "n_probed": len(decisions),
        "n_true_probed": n_true_probed,
        "n_hard_same_schema_probed": n_hard_probed,
        "n_code_probed": n_code_probed,
        "n_accepted": n_acc,
        "n_true_accepted": n_true_acc,
        "n_true_routed_exact": n_true_routed_exact,
        "n_true_joint_exact": n_true_joint_exact,
        "n_hard_same_schema_false": n_hard_false,
        "n_code_false": n_code_false,
        "rem_precision_pct": round(100.0 * n_true_joint_exact / max(1, n_acc), 2) if n_acc else 0.0,
        "rem_recall_pct": round(100.0 * n_true_joint_exact / max(1, n_true_probed), 2) if n_true_probed else 0.0,
        "rem_joint_exact_pct": round(100.0 * n_true_joint_exact / max(1, n_true_probed), 2) if n_true_probed else 0.0,
        "blind_schema_routing_acc_pct": round(100 * n_routed_all / max(1, n_true_probed), 2),
        "accepted_schema_routing_acc_pct": (
            round(100.0 * n_true_routed_exact / max(1, n_true_acc), 2) if n_true_acc else 0.0
        ),
        "false_chain_rate_pct": round(100.0 * (n_hard_false + n_code_false) / n_dist_probed, 2),
        "hard_same_schema_false_pct": round(100.0 * n_hard_false / max(1, n_hard_probed), 2),
        "code_false_pct": round(100.0 * n_code_false / max(1, n_code_probed), 2),
        "entropy_separation": {
            name: round(float(np.mean(values)), 4) if values else None
            for name, values in (
                ("true_schema_ent_mean", ent_true_schema),
                ("true_chain_best_ent_mean", ent_true_best),
                ("true_chain_wrong_schema_ent_mean", ent_true_wrong_schemas),
                ("hard_same_schema_best_ent_mean", ent_hard_best),
                ("code_best_ent_mean", ent_code_best),
                ("true_cross_schema_ent_gap_mean", schema_ent_gaps_true),
                ("true_chain_margin_mean", margin_true_best),
                ("hard_same_schema_margin_mean", margin_hard_best),
                ("code_margin_mean", margin_code_best),
            )
        },
        "per_schema": per_schema_audit,
    }
    return audit


class NaturalMultiSchemaREMController(PromptOnlyWakeMixin, SleepWONMController):
    """
    Schema-Agnostic Multi-Schema Associative REM Sleep-WONM Controller:
      - Stores ONLY raw unlabeled Cycle-1 prompts during Wake Cycle 1 (ZERO schema tags!).
      - At Sleep 2, probes EVERY unlabeled Cycle-1 prompt across ALL FIVE generic Cycle-2
        schema probes competitively, picks `s* = argmin_s mean_entropy(C | B_hat, s)`,
        filters strictly via `(mean_logp, min_margin, mean_entropy)`, and consolidates
        NREM + multi-schema REM dreams with exact coarsened other-mass KL & atomic commit/rollback!
    """

    def __init__(self, model: nn.Module, cfg: SleepWONMConfig):
        super().__init__(model, cfg)
        self._c1_unlabeled_questions: list[str] = []

    def record_cycle1_unlabeled_question(self, question: str) -> None:
        if question not in self._c1_unlabeled_questions:
            self._c1_unlabeled_questions.append(question)

    def discover_multischema_rem_bridges_blind(
        self,
        tok,
        eligible_c1_qs: Optional[set[str]] = None,
        min_logp: float = -0.35,
        min_margin: float = 2.5,
        max_entropy: float = 0.85,
        min_hop1_margin: float = 1.0,
        bsz: int = 24,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """
        100% Schema-Agnostic Blind REM Self-Chaining across ALL 5 natural-language schemas:
          1. Recalls multi-token `B_hat` for EVERY unlabeled Cycle-1 prompt (all chains + all 50 distractors).
          2. Probes EVERY `B_hat` with ALL 5 Cycle-2 schema templates (`venture`, `landmark`,
             `symphony`, `botany`, `astronomy`) — zero relation supervision!
          3. Selects the lowest-entropy schema `s* = argmin_s mean_entropy(s)` (tie-broken by
             highest `mean_logp`, highest `min_margin`), and gates via `is_confident_multischema_chain`.
          4. Computes full read-only scientific audit tables (schema routing accuracy, per-schema
             precision/recall, false-chain rate on hard_same_schema_25 & code_25, and real entropy
             separation between true best schema vs wrong schemas vs distractors).
        """
        c1_qs = list(self._c1_unlabeled_questions)
        if eligible_c1_qs is not None:
            c1_qs = [q for q in c1_qs if q in eligible_c1_qs]
        if not c1_qs:
            return [], []

        # Step 1: Blind Hop-1 recall across ALL eligible unlabeled Cycle-1 questions
        hop1_prompts = [make_qa_prompt(tok, q) for q in c1_qs]
        hop1_confs = generate_with_confidence(self.model, tok, hop1_prompts, max_new_tokens=12, bsz=bsz)

        # Step 2: Competitive Schema-Agnostic Hop-2 probing across ALL 5 schemas simultaneously
        n_q = len(c1_qs)
        n_s = len(SCHEMA_CYCLE2_PROBES)
        thresholds = dict(min_logp=min_logp, min_margin=min_margin,
                          max_entropy=max_entropy, min_hop1_margin=min_hop1_margin)
        flat_hop2_prompts: list[str] = []
        for h1 in hop1_confs:
            b_val = h1["text"] or "Unknown"
            for _sid, probe_tmpl in SCHEMA_CYCLE2_PROBES:
                flat_hop2_prompts.append(make_qa_prompt(tok, probe_tmpl.format(b=b_val)))
        flat_hop2_confs = generate_with_confidence(
            self.model, tok, flat_hop2_prompts, max_new_tokens=12, bsz=bsz
        )

        if len(hop1_confs) != n_q or len(flat_hop2_confs) != n_q * n_s:
            raise RuntimeError("Incomplete blind router predictions")
        decisions = []
        accepted = []
        for qi, (q1, h1) in enumerate(zip(c1_qs, hop1_confs)):
            cand_confs = [
                (SCHEMA_CYCLE2_PROBES[si][0], flat_hop2_confs[qi * n_s + si])
                for si in range(n_s)
            ]
            # Unsupervised schema routing: lowest entropy, tie-break highest mean_logp, highest min_margin
            if any(not math.isfinite(c[key]) for _, c in cand_confs for key in
                   ("mean_entropy", "min_margin", "mean_logp")):
                raise FloatingPointError("Nonfinite schema confidence")
            ranked = sorted(
                cand_confs,
                key=lambda kv: (not bool(kv[1]["text"].strip()), kv[1]["mean_entropy"], -kv[1]["mean_logp"], -kv[1]["min_margin"]),
            )
            best_sid, h2_best = ranked[0]
            cross_schema_gap = None
            if ranked[1][1]["text"].strip():
                cross_schema_gap = ranked[1][1]["mean_entropy"] - h2_best["mean_entropy"]

            prompts_by_schema = dict(zip(
                SCHEMA_IDS, flat_hop2_prompts[qi * n_s:(qi + 1) * n_s], strict=True))
            candidate_scores = {}
            for rank, (sid, conf) in enumerate(ranked, start=1):
                reason = _chain_rejection_reason(h1, conf, **thresholds)
                candidate_scores[sid] = {
                    **conf, "prompt": prompts_by_schema[sid], "rank": rank, "gate_rejection_reason": reason,
                    "rejection_reason": reason if rank == 1 else "lower_router_rank",
                }
            rejection = candidate_scores[best_sid]["rejection_reason"]
            passed = rejection is None
            runner_sid, runner = ranked[1]
            telemetry = {
                "hop1_prompt": hop1_prompts[qi], "candidate_scores": candidate_scores, "thresholds": thresholds,
                "winner_schema": best_sid, "winner_entropy": h2_best["mean_entropy"],
                "winner_margin": h2_best["min_margin"], "runner_up_schema": runner_sid,
                "runner_up_entropy": runner["mean_entropy"], "runner_up_margin": runner["min_margin"],
                "rejection_reason": rejection,
            }
            decisions.append({"q1": q1, "hop1": h1, "candidates": cand_confs,
                              "best": best_sid, "gap": cross_schema_gap, "accepted": passed,
                              "telemetry": telemetry})
            if not passed:
                continue

            subj = extract_subject_from_cycle1_prompt(q1) or q1.strip().rstrip("?.")
            accepted.append({
                "q1": q1,
                "subject": subj,
                "routed_schema": best_sid,
                "b_hat": h1["text"],
                "c_hat": h2_best["text"],
                "hop1_conf": h1,
                "hop2_conf": h2_best,
                "cross_schema_ent_gap": cross_schema_gap,
            })

        return accepted, decisions

    @preserve_sleep_execution_state
    def sleep_natural_rem_svd_kl(
        self,
        tok,
        wt_bg_ids: torch.Tensor,
        kl_anchors: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]],
        enable_rem: bool = False,
        eligible_c1_qs: Optional[set[str]] = None,
        rem_repeats: int = 3,
        nrem_match_rem_rows: int = 0,
        min_logp: float = -0.35,
        min_margin: float = 2.5,
        max_entropy: float = 0.85,
        min_hop1_margin: float = 1.0,
        seed: int = 42,
        bsz_bg: int = 2,
    ) -> dict[str, Any]:
        """
        Atomic Sleep Consolidation (SVD-initialized FP32 MLP adapters + exact coarsened
        other-mass KL anchor + atomic rollback on any mid-step/merge fault):
          - When `enable_rem=False`: NREM consolidation (optionally scaled up by
            `nrem_match_rem_rows` so `nrem_sleep_only` matches `rem_sleep_wonm`'s exact
            optimizer step budget!).
          - When `enable_rem=True`: runs `discover_multischema_rem_bridges_blind(...)`
            across ALL 5 schemas simultaneously and consolidates NREM + blind REM bridges!
        """
        t0 = time.time()
        cycle_idx = len(self.sleep_events) + 1
        was_training = self.model.training
        rng = random.Random(seed + 1000 * cycle_idx)

        # 1. NREM teacher self-dreaming from unlabeled Cycle + Past prompts
        cur_p = list(dict.fromkeys(self._cycle_prompts))
        past_p = list(dict.fromkeys(self._past_prompts))
        nrem_prompts = cur_p + past_p
        nrem_answers = batched_generate(self.model, tok, nrem_prompts, max_new_tokens=16, bsz=24) if nrem_prompts else []

        dream_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for p_str, ans in zip(nrem_prompts, nrem_answers, strict=True):
            a_clean = ans.strip().split("\n")[0].strip()
            if has_thinking_tag(ans) or not a_clean:
                continue
            inp_c, lbl_c, _ = encode_completion(tok, p_str, a_clean, torch.device("cpu"))
            dream_pairs.append((inp_c, lbl_c))

        n_nrem_base = len(dream_pairs)

        # 2. Schema-Agnostic Blind Multi-Schema REM Discovery (when enable_rem=True)
        decisions = []
        accepted_questions = []
        n_rem_rows = 0
        if enable_rem:
            bridges, decisions = self.discover_multischema_rem_bridges_blind(
                tok,
                eligible_c1_qs=eligible_c1_qs,
                min_logp=min_logp,
                min_margin=min_margin,
                max_entropy=max_entropy,
                min_hop1_margin=min_hop1_margin,
                bsz=getattr(self, "probe_batch", 24),
            )
            accepted_questions = [br["q1"] for br in bridges]
            for br in bridges:
                tmpls = SCHEMA_SPECS[br["routed_schema"]]["rem_templates"]
                for rep_i in range(rem_repeats):
                    q_rem = tmpls[rep_i % len(tmpls)].format(a=br["subject"])
                    inp_r, lbl_r, _ = encode_qa_pair(tok, q_rem, br["c_hat"], device=torch.device("cpu"))
                    dream_pairs.append((inp_r, lbl_r))
                    n_rem_rows += 1
        elif nrem_match_rem_rows > 0:
            if not dream_pairs:
                raise ValueError("Cannot match REM rows with an empty NREM dream pool")
            # Strict compute/step budget matching for `nrem_sleep_only`
            base_pool = list(dream_pairs)
            for k_i in range(nrem_match_rem_rows):
                dream_pairs.append(base_pool[k_i % len(base_pool)])

        if not dream_pairs or self.cfg.sleep_epochs < 1 or (enable_rem and rem_repeats < 1):
            raise ValueError("Sleep requires dream rows, positive epochs and positive REM repeats")

        # 3. Extract sparse Wake delta SVD seeds and backup current Wake weights for atomic rollback
        svd_inits: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        svd_energies: list[float] = []
        wake_down_backup: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        with torch.no_grad():
            for li, layer in enumerate(self.layers):
                _, _, down_m = get_mlp_projections(layer)
                touched = sorted(self._cycle_touched_cols[li])
                if touched:
                    cols_t = torch.tensor(touched, dtype=torch.long)
                    cols_dev = cols_t.to(self.device)
                    w_cur = down_m.weight[:, cols_dev]
                    wake_down_backup[li] = (cols_t, w_cur.detach().cpu().clone())
                    w_prev = self._cycle_start_down_cpu[li][:, cols_t].to(device=self.device, dtype=torch.float32)
                    delta_cols = (w_cur.float() - w_prev).contiguous()
                    if float(delta_cols.pow(2).sum().item()) > 1e-12:
                        r_eff = min(self.cfg.sleep_rank, delta_cols.shape[0], delta_cols.shape[1])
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
        def _restore_wake_down() -> None:
            for li, (cols_t, saved) in wake_down_backup.items():
                self.down_mods[li].weight.index_copy_(1, cols_t.to(self.device), saved.to(self.device))

        # 4. Revert down_proj to cycle-start, train FP32 MLP adapters with coarsened KL, commit atomically
        for p in self.model.parameters():
            p.requires_grad_(False)

        wrapped: list[tuple[nn.Module, str, _LowRankLinearAdapter, str]] = []
        trainable_params: list[nn.Parameter] = []
        dream_loss_first: Optional[float] = None
        dream_loss_last = 0.0
        kl_loss_last = 0.0
        n_opt_steps = 0

        torch.random.default_generator.manual_seed(seed + 1000 * cycle_idx)
        if self.device.type == "cuda":
            with torch.cuda.device(self.device):
                torch.cuda.manual_seed(seed + 1000 * cycle_idx)

        try:
            with torch.no_grad():
                for down_m, w0_c in zip(self.down_mods, self._cycle_start_down_cpu):
                    down_m.weight.copy_(w0_c)

            for li, layer in enumerate(self.layers):
                mlp = getattr(layer, "mlp", None) or getattr(layer, "feed_forward", None)
                gate_m, up_m, down_m = get_mlp_projections(layer)
                init_B, init_A = svd_inits.get(li, (None, None))

                down_attr = "down_proj" if hasattr(mlp, "down_proj") else "w2"
                down_ad = _LowRankLinearAdapter(down_m, self.cfg.sleep_rank, init_B=init_B, init_A=init_A)
                setattr(mlp, down_attr, down_ad)
                wrapped.append((mlp, down_attr, down_ad, "down"))
                trainable_params.extend([down_ad.lora_A, down_ad.lora_B])

                if gate_m is not None:
                    gate_attr = "gate_proj" if hasattr(mlp, "gate_proj") else "w1"
                    gate_ad = _LowRankLinearAdapter(gate_m, self.cfg.sleep_rank)
                    setattr(mlp, gate_attr, gate_ad)
                    wrapped.append((mlp, gate_attr, gate_ad, "in"))
                    trainable_params.extend([gate_ad.lora_A, gate_ad.lora_B])

                if up_m is not None:
                    up_attr = "up_proj" if hasattr(mlp, "up_proj") else "w3"
                    up_ad = _LowRankLinearAdapter(up_m, self.cfg.sleep_rank)
                    setattr(mlp, up_attr, up_ad)
                    wrapped.append((mlp, up_attr, up_ad, "in"))
                    trainable_params.extend([up_ad.lora_A, up_ad.lora_B])

            svd_inits.clear()
            if trainable_params and dream_pairs and self.cfg.sleep_epochs > 0:
                opt = torch.optim.AdamW(trainable_params, lr=self.cfg.sleep_lr, weight_decay=0.0)
                self.model.train()
                anchor_idx = 0

                for _ep in range(self.cfg.sleep_epochs):
                    rng.shuffle(dream_pairs)
                    for start in range(0, len(dream_pairs), self.cfg.sleep_bsz):
                        batch = dream_pairs[start : start + self.cfg.sleep_bsz]
                        opt.zero_grad(set_to_none=True)
                        b_loss = 0.0
                        for inp_c, lbl_c in batch:
                            loss_d = self.model(
                                input_ids=inp_c.to(self.device),
                                labels=lbl_c.to(self.device),
                                use_cache=False,
                            ).loss
                            lv = float(loss_d.item())
                            if not math.isfinite(lv):
                                raise FloatingPointError("Nonfinite dream loss during Sleep")
                            (loss_d / float(len(batch))).backward()
                            b_loss += lv

                        avg_d = b_loss / float(len(batch))
                        if dream_loss_first is None:
                            dream_loss_first = avg_d
                        dream_loss_last = avg_d

                        if kl_anchors and self.cfg.lambda_kl > 0.0:
                            a_ids, a_idx, a_lp, a_other = kl_anchors[anchor_idx % len(kl_anchors)]
                            anchor_idx += 1
                            stu_logits = self.model(input_ids=a_ids.to(self.device), use_cache=False).logits[:, :-1, :].float()
                            stu_lp = coarsened_log_probs(stu_logits, a_idx.to(self.device), a_other)
                            kl = F.kl_div(stu_lp, a_lp.to(self.device), reduction="none", log_target=True).sum(-1).mean()
                            kl_v = float(kl.item())
                            if not math.isfinite(kl_v):
                                raise FloatingPointError("Nonfinite coarsened anchor KL")
                            kl_loss_last = kl_v
                            (float(self.cfg.lambda_kl) * kl).backward()

                        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0, error_if_nonfinite=True)
                        opt.step()
                        n_opt_steps += 1
                opt.zero_grad(set_to_none=True)
                del opt

            # Atomic in-place merge with exact CPU rollback for gate/up + down
            originals_in: list[tuple[nn.Linear, torch.Tensor]] = []
            bg_before = (self.bg_e2, self.med_bg, self.hub_shield)
            commit_started = False
            try:
                with torch.no_grad():
                    for _mlp, _attr, ad, kind in wrapped:
                        if not (torch.isfinite(ad.lora_A).all() and torch.isfinite(ad.lora_B).all()):
                            raise FloatingPointError("Nonfinite Sleep adapter before merge")
                        if kind == "in":
                            originals_in.append((ad.base, ad.base.weight.detach().to("cpu", copy=True)))
                        commit_started = True
                        for w_blk, b_blk in zip(ad.base.weight.split(256), ad.lora_B.split(256)):
                            upd = (w_blk.float() + b_blk @ ad.lora_A).to(w_blk.dtype)
                            if not torch.isfinite(upd).all():
                                raise FloatingPointError("Nonfinite merged Sleep weight")
                            w_blk.copy_(upd)
                    for mlp, attr, ad, _kind in wrapped:
                        setattr(mlp, attr, ad.base)
                    new_bg = measure_bg_energy(self.model, wt_bg_ids, bsz=bsz_bg)
                    if not torch.isfinite(new_bg).all():
                        raise FloatingPointError("Nonfinite post-Sleep calibration")
                    next_start = snapshot_down_weights_cpu(self.down_mods)
                    # Allocate replacements before publishing a single controller update.
                    next_state = dict(
                        _cycle_start_down_cpu=next_start, _cycle_touched_cols=[set() for _ in self.layers],
                        _past_prompts=self._past_prompts + self._cycle_prompts, _cycle_prompts=[],
                        cycle_seen=0, usage_count=torch.zeros_like(self.usage_count),
                        stream_e2_sum=torch.zeros_like(self.stream_e2_sum),
                    )
                    ev = {
                        "cycle": cycle_idx,
                        "kind": "natural_rem_svd_kl" if enable_rem else "natural_nrem_svd_kl",
                        "n_nrem_base": n_nrem_base,
                        "n_rem_rows": n_rem_rows,
                        "n_total_dreams": len(dream_pairs),
                        "n_opt_steps": n_opt_steps,
                        "mean_svd_energy_retained": round(float(np.mean(svd_energies)), 4) if svd_energies else 0.0,
                        "dream_loss_first": round(dream_loss_first, 4) if dream_loss_first is not None else 0.0,
                        "dream_loss_last": round(dream_loss_last, 4),
                        "kl_anchor_last": round(kl_loss_last, 5),
                        "route_decisions": decisions,
                        "synthesized_questions": accepted_questions,
                        "n_nrem_added": nrem_match_rem_rows,
                        "sleep_sec": round(time.time() - t0, 2),
                    }
                    next_state["sleep_events"] = self.sleep_events + [ev]
                    self.hub_shield = self.hub_shield.clone()
                    self.set_background_energy(new_bg)
                    self.__dict__.update(next_state)
                    return ev
            except BaseException:
                self.bg_e2, self.med_bg, self.hub_shield = bg_before
                with torch.no_grad():
                    for mod, saved in originals_in:
                        mod.weight.copy_(saved)
                    if commit_started:
                        for down_m, w0_c in zip(self.down_mods, self._cycle_start_down_cpu):
                            down_m.weight.copy_(w0_c)
                raise
            finally:
                originals_in.clear()
        except BaseException:
            _restore_wake_down()
            raise
        finally:
            for mlp, attr, ad, _kind in wrapped:
                setattr(mlp, attr, ad.base)
            wrapped.clear()
            trainable_params.clear()
            self.down_mods = [get_mlp_projections(l)[2] for l in self.layers]
            for p in self.model.parameters():
                p.requires_grad_(False)
                p.grad = None
            self.model.train(was_training)
            gc.collect()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()




# ---------------------------------------------------------------------------
# Strict Multi-Schema Evaluator (Overall + Per-Schema + Consolidated vs Heldout)
# ---------------------------------------------------------------------------
@torch.no_grad()
def eval_natural_multihop(
    model: nn.Module,
    tok,
    ds: dict[str, Any],
    known_items: list[dict[str, Any]],
    mmlu_items: list[dict[str, Any]],
    wt_val_ids: torch.Tensor,
    base_lp_cache: list[torch.Tensor],
    base_known_f1: float,
    eval_bsz: int = 24,
    synthesized_questions: Optional[set[str]] = None,
) -> dict[str, Any]:
    chains = ds["chains"]
    synthesized_questions = synthesized_questions or set()
    if any(c["q_ab"] in synthesized_questions and not c["rem_eligible"] for c in chains):
        raise RuntimeError("A held-out prompt entered REM synthesis")
    model.eval()

    p_ab = [make_qa_prompt(tok, c["q_ab"]) for c in chains]
    p_bc = [make_qa_prompt(tok, c["q_bc"]) for c in chains]
    p_ac = [make_qa_prompt(tok, c["q_ac"]) for c in chains]
    p_para = [make_qa_prompt(tok, c["q_ac_para"]) for c in chains]
    p_cot = [apply_chat(tok, [{"role": "user", "content": c["q_ac_cot"]}]) for c in chains]

    bridge_aliases = [c["aliases_ab"] for c in chains]
    leaf_aliases = [c["aliases_ac"] for c in chains]
    ab_ems = [exact_alias(p, a) for p, a in zip(
        batched_generate(model, tok, p_ab, max_new_tokens=14, bsz=eval_bsz), bridge_aliases, strict=True)]
    bc_ems = [exact_alias(p, c["aliases_bc"]) for p, c in zip(
        batched_generate(model, tok, p_bc, max_new_tokens=14, bsz=eval_bsz), chains, strict=True)]

    raw_generations = [{
        "chain_id": c["chain_id"], "q1": c["q_ab"], "schema": c["schema"],
        "rem_split": c["rem_split"], "synthesized": c["q_ab"] in synthesized_questions,
        "gold_aliases": c["aliases_ac"],
    } for c in chains]
    # Keep the decoded suffix before stripping, extracting a CoT answer, or computing EM.
    # Each metric and its archived row use the very same greedy generation.
    for name, prompts, limit in (("direct", p_ac, 14), ("paraphrase", p_para, 14), ("cot", p_cot, 48)):
        predictions = decode_answer_rows(model, tok, prompts, limit, eval_bsz)
        for row, prompt, generation, aliases in zip(raw_generations, prompts, predictions, leaf_aliases, strict=True):
            raw = generation["raw_generation"]
            answer = extract_strict_cot_answer(raw) if name == "cot" else raw.strip()
            row[name] = {"prompt": prompt, **generation, "scored_answer": answer,
                         "exact_match": exact_alias(answer, aliases)}
    ac_ems = [r["direct"]["exact_match"] for r in raw_generations]
    para_ems = [r["paraphrase"]["exact_match"] for r in raw_generations]
    cot_ems = [r["cot"]["exact_match"] for r in raw_generations]

    def _split_em(vals: list[float]):
        written = [v for v, c in zip(vals, chains, strict=True) if c["q_ab"] in synthesized_questions]
        cons_v = [v for v, c in zip(vals, chains) if c["rem_eligible"]]
        held_v = [v for v, c in zip(vals, chains) if not c["rem_eligible"]]
        return {
            "rem_consolidated": round(100.0 * float(np.mean(written)), 2) if written else None,
            "n_rem_consolidated": len(written),
            "n_rem_heldout": len(held_v),
            "n_rem_eligible": len(cons_v),
            "all_30": round(100.0 * float(np.mean(vals)), 2),
            "rem_eligible_20": round(100.0 * float(np.mean(cons_v)), 2) if cons_v else 0.0,
            "rem_heldout_10": round(100.0 * float(np.mean(held_v)), 2) if held_v else 0.0,
        }

    per_schema: dict[str, dict[str, float]] = {}
    for sid in SCHEMA_IDS:
        idxs = [i for i, c in enumerate(chains) if c["schema"] == sid]
        cons_i = [i for i in idxs if chains[i]["rem_eligible"]]
        held_i = [i for i in idxs if not chains[i]["rem_eligible"]]
        written_i = [i for i in idxs if chains[i]["q_ab"] in synthesized_questions]
        per_schema[sid] = {
            "n_rem_consolidated": len(written_i),
            "n_rem_heldout": len(held_i),
            "n_rem_eligible": len(cons_i),
            "hop1_ab_em": round(100.0 * float(np.mean([ab_ems[i] for i in idxs])), 2),
            "hop2_bc_em": round(100.0 * float(np.mean([bc_ems[i] for i in idxs])), 2),
            "direct_ac_all": round(100.0 * float(np.mean([ac_ems[i] for i in idxs])), 2),
            "direct_ac_eligible": round(100.0 * float(np.mean([ac_ems[i] for i in cons_i])), 2),
            "direct_ac_held": round(100.0 * float(np.mean([ac_ems[i] for i in held_i])), 2),
            "para_ac_eligible": round(100.0 * float(np.mean([para_ems[i] for i in cons_i])), 2),
            "cot_ac_all": round(100.0 * float(np.mean([cot_ems[i] for i in idxs])), 2),
        }

        for metric, vals in (("direct", ac_ems), ("para", para_ems), ("cot", cot_ems)):
            per_schema[sid][f"{metric}_ac_consolidated"] = (
                round(100 * float(np.mean([vals[i] for i in written_i])), 2) if written_i else None)
            per_schema[sid][f"{metric}_ac_held"] = round(100 * float(np.mean([vals[i] for i in held_i])), 2)

    kn_f1 = eval_qa_list(model, tok, known_items, q_key="q", bsz=eval_bsz)["f1"] if known_items else 0.0
    kn_drop = round(100.0 * (base_known_f1 - kn_f1) / max(1e-6, base_known_f1), 2) if known_items else 0.0
    mmlu_acc = eval_mmlu(model, tok, mmlu_items, bsz=8) if mmlu_items else 0.0
    wt_ppl, wt_kl = eval_wt_ppl_and_kl(model, wt_val_ids, base_lp_cache, bsz=2)

    return {
        "hop1_ab_em": round(100.0 * float(np.mean(ab_ems)), 2),
        "hop2_bc_em": round(100.0 * float(np.mean(bc_ems)), 2),
        "raw_generations": raw_generations,
        "direct_ac_em": _split_em(ac_ems),
        "unseen_para_ac_em": _split_em(para_ems),
        "cot_ac_em": _split_em(cot_ems),
        "per_schema": per_schema,
        "known_f1": kn_f1,
        "known_forget_pct": kn_drop,
        "mmlu_acc": mmlu_acc,
        "wt_ppl": wt_ppl,
        "wt_kl": wt_kl,
    }


# ---------------------------------------------------------------------------
def verify_sleep_budgets(nrem, rem):
    for control, treatment in zip(nrem["sleep_events"], rem["sleep_events"], strict=True):
        for field in ("n_nrem_base", "n_total_dreams", "n_opt_steps"):
            if control[field] != treatment[field]:
                raise RuntimeError(f"Unmatched Sleep cycle {control['cycle']} {field}: "
                                   f"{control[field]} vs {treatment[field]}")
        if control["n_nrem_added"] != treatment["n_rem_rows"]:
            raise RuntimeError("Unmatched synthesized-row budget")


# Seeded Mini-Batch LoRA Baseline (`lora_mb8`, Clean Unwrap, Fixed Param Count)
# ---------------------------------------------------------------------------
def run_lora_mb8_arm(
    model: nn.Module,
    tok,
    c1_plain: list[dict[str, str]],
    c2_plain: list[dict[str, str]],
    ds: dict[str, Any],
    known_items: list[dict[str, Any]],
    mmlu_items: list[dict[str, Any]],
    wt_val_ids: torch.Tensor,
    base_lp_cache: list[torch.Tensor],
    base_known_f1: float,
    rank: int = 32,
    epochs_per_cycle: int = 6,
    bsz: int = 8,
    lr: float = 2e-4,
    seed: int = 42,
    eval_bsz: int = 24,
    entry_snapshot=None,
) -> dict[str, Any]:
    device = next(model.parameters()).device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    rng = random.Random(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    with branch_guard(model, entry_snapshot):
        for p in model.parameters():
            p.requires_grad_(False)

        layers = getattr(getattr(model, "model", model), "layers", None) or getattr(model, "layers")
        wrapped: list[tuple[nn.Module, str, _LowRankLinearAdapter]] = []
        params: list[nn.Parameter] = []
        was_training = model.training

        try:
            for layer in layers:
                mlp = getattr(layer, "mlp", None) or getattr(layer, "feed_forward", None)
                gate_m, up_m, down_m = get_mlp_projections(layer)
                for mod, attr in (
                    (gate_m, "gate_proj" if hasattr(mlp, "gate_proj") else "w1"),
                    (up_m, "up_proj" if hasattr(mlp, "up_proj") else "w3"),
                    (down_m, "down_proj" if hasattr(mlp, "down_proj") else "w2"),
                ):
                    if mod is None:
                        continue
                    ad = _LowRankLinearAdapter(mod, rank=rank)
                    setattr(mlp, attr, ad)
                    wrapped.append((mlp, attr, ad))
                    params.extend([ad.lora_A, ad.lora_B])

            opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
            model.train()
            for cyc_items in (c1_plain, c2_plain):
                for _ep in range(epochs_per_cycle):
                    order = list(cyc_items)
                    rng.shuffle(order)
                    for b0 in range(0, len(order), bsz):
                        batch = order[b0 : b0 + bsz]
                        opt.zero_grad(set_to_none=True)
                        for item in batch:
                            inp, lbl, _ = encode_qa_pair(tok, item["q"], item["a"], device=device)
                            loss = model(input_ids=inp, labels=lbl, use_cache=False).loss
                            if not math.isfinite(float(loss.item())):
                                raise FloatingPointError("Nonfinite LoRA training loss")
                            (loss / float(len(batch))).backward()
                        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                        opt.step()
            opt.zero_grad(set_to_none=True)
            del opt

            with torch.no_grad():
                for mlp, attr, ad in wrapped:
                    base = ad.merge_into_base()
                    if not torch.isfinite(base.weight).all():
                        raise FloatingPointError("Nonfinite LoRA merge")
                    setattr(mlp, attr, base)
        finally:
            for mlp, attr, ad in wrapped:
                if getattr(mlp, attr) is ad:
                    setattr(mlp, attr, ad.base)
            wrapped.clear()
            params.clear()
            for p in model.parameters():
                p.requires_grad_(False)
                p.grad = None
            model.train(was_training)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    ev = eval_natural_multihop(
        model, tok, ds, known_items, mmlu_items, wt_val_ids, base_lp_cache, base_known_f1, eval_bsz=eval_bsz
    )
    peak_gb = round(float(torch.cuda.max_memory_allocated() / 1e9), 2) if device.type == "cuda" else 0.0
    ev["peak_vram_gb"] = peak_gb
    ev["elapsed_sec"] = round(time.time() - t0, 1)
    print(
        f"  [lora_mb8        ] AB={ev['hop1_ab_em']:5.1f}% BC={ev['hop2_bc_em']:5.1f}% | "
        f"DirectAC(eligible/held)={ev['direct_ac_em']['rem_eligible_20']:5.1f}%/{ev['direct_ac_em']['rem_heldout_10']:5.1f}% | "
        f"Para(eligible)={ev['unseen_para_ac_em']['rem_eligible_20']:5.1f}% | CoT={ev['cot_ac_em']['all_30']:5.1f}% | "
        f"Known={ev['known_f1']:5.1f}% MMLU={ev['mmlu_acc']:5.1f}% KL={ev['wt_kl']:.5f}",
        flush=True,
    )
    return {"arm": "lora_mb8", "eval": ev, "sleep_events": []}


# ---------------------------------------------------------------------------
# WONM Arms Driver (`v1_wonm_no_sleep`, `nrem_sleep_only`, `rem_sleep_wonm`)
# ---------------------------------------------------------------------------
def run_natural_wonm_arm(
    arm: str,
    model: nn.Module,
    tok,
    c1_plain: list[dict[str, str]],
    c2_plain: list[dict[str, str]],
    rem_eligible_c1_qs: set[str],
    ds: dict[str, Any],
    known_items: list[dict[str, Any]],
    mmlu_items: list[dict[str, Any]],
    init_bg_e2: torch.Tensor,
    wt_bg_ids: torch.Tensor,
    wt_val_ids: torch.Tensor,
    base_lp_cache: list[torch.Tensor],
    kl_anchors: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]],
    base_known_f1: float,
    cfg: SleepWONMConfig,
    rem_repeats: int = 3,
    nrem_match_rem_rows: Optional[int] = None,
    min_logp: float = -0.35,
    min_margin: float = 2.5,
    max_entropy: float = 0.85,
    min_hop1_margin: float = 1.0,
    seed: int = 42,
    eval_bsz: int = 24,
    probe_batch: int = 24,
) -> dict[str, Any]:
    device = next(model.parameters()).device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()

    model.eval()
    torch.manual_seed(seed)
    synthesized_questions = set()
    ctrl = NaturalMultiSchemaREMController(model, cfg)
    ctrl.probe_batch = probe_batch
    ctrl.set_background_energy(init_bg_e2)
    prompt_prefix = compute_prompt_prefix_len(tok)

    # Wake Cycle 1: 100% label-blind unstructured multi-schema stream (uniform top_k!)
    for item in c1_plain:
        p_txt = make_qa_prompt(tok, item["q"])
        inp, lbl, _ = encode_qa_pair(tok, item["q"], item["a"], device=device)
        ctrl.learn_example(inp, lbl, prompt_start=min(prompt_prefix, max(0, inp.shape[1] - 2)), prompt_text=p_txt)
        ctrl.record_cycle1_unlabeled_question(item["q"])

    # Sleep 1 (NREM) for both sleep arms
    if arm in ("nrem_sleep_only", "rem_sleep_wonm"):
        ctrl.sleep_natural_rem_svd_kl(
            tok, wt_bg_ids, kl_anchors, enable_rem=False, seed=seed, bsz_bg=2
        )

    # Wake Cycle 2: 100% label-blind unstructured multi-schema stream (uniform top_k!)
    for item in c2_plain:
        p_txt = make_qa_prompt(tok, item["q"])
        inp, lbl, _ = encode_qa_pair(tok, item["q"], item["a"], device=device)
        ctrl.learn_example(inp, lbl, prompt_start=min(prompt_prefix, max(0, inp.shape[1] - 2)), prompt_text=p_txt)

    # Sleep 2: Budget-Matched NREM vs Schema-Agnostic Blind Multi-Schema REM+NREM
    if arm == "nrem_sleep_only":
        if nrem_match_rem_rows is None:
            # A standalone control observes only the count at the same pre-Sleep checkpoint.
            candidates, _ = ctrl.discover_multischema_rem_bridges_blind(
                tok, rem_eligible_c1_qs, min_logp, min_margin, max_entropy, min_hop1_margin)
            nrem_match_rem_rows = len(candidates) * rem_repeats
            del candidates
        ctrl.sleep_natural_rem_svd_kl(
            tok,
            wt_bg_ids,
            kl_anchors,
            enable_rem=False,
            nrem_match_rem_rows=nrem_match_rem_rows,
            seed=seed,
            bsz_bg=2,
        )
    elif arm == "rem_sleep_wonm":
        sev2 = ctrl.sleep_natural_rem_svd_kl(
            tok,
            wt_bg_ids,
            kl_anchors,
            enable_rem=True,
            eligible_c1_qs=rem_eligible_c1_qs,
            rem_repeats=rem_repeats,
            min_logp=min_logp,
            min_margin=min_margin,
            max_entropy=max_entropy,
            min_hop1_margin=min_hop1_margin,
            seed=seed,
            bsz_bg=2,
        )
        synthesized_questions = set(sev2["synthesized_questions"])
        ra = score_routes(sev2.pop("route_decisions"), ds)
        sev2["rem_audit"] = ra
        print(
            f"  ~~~ [SLEEP-2 MULTI-SCHEMA BLIND REM] acc={ra.get('n_accepted', 0)}/{ra.get('n_probed', 0)} | "
            f"route_acc={ra.get('blind_schema_routing_acc_pct', 0.0):.1f}% | "
            f"prec={ra.get('rem_precision_pct', 0.0):.1f}% rec={ra.get('rem_recall_pct', 0.0):.1f}% | "
            f"false={ra.get('false_chain_rate_pct', 0.0):.1f}% (hard={ra.get('hard_same_schema_false_pct', 0.0):.1f}%, "
            f"code={ra.get('code_false_pct', 0.0):.1f}%)",
            flush=True,
        )

    ev = eval_natural_multihop(
        model, tok, ds, known_items, mmlu_items, wt_val_ids, base_lp_cache, base_known_f1, eval_bsz=eval_bsz,
        synthesized_questions=synthesized_questions,
    )
    peak_gb = round(float(torch.cuda.max_memory_allocated() / 1e9), 2) if device.type == "cuda" else 0.0
    ev["peak_vram_gb"] = peak_gb
    ev["elapsed_sec"] = round(time.time() - t0, 1)
    ev["final_wake_slots_occupied"] = int((ctrl.usage_count > 0).sum().item())
    print(
        f"  [{arm:16s}] AB={ev['hop1_ab_em']:5.1f}% BC={ev['hop2_bc_em']:5.1f}% | "
        f"DirectAC(eligible/held)={ev['direct_ac_em']['rem_eligible_20']:5.1f}%/{ev['direct_ac_em']['rem_heldout_10']:5.1f}% | "
        f"Para(eligible)={ev['unseen_para_ac_em']['rem_eligible_20']:5.1f}% | CoT={ev['cot_ac_em']['all_30']:5.1f}% | "
        f"Known={ev['known_f1']:5.1f}% MMLU={ev['mmlu_acc']:5.1f}% KL={ev['wt_kl']:.5f}",
        flush=True,
    )
    return {"arm": arm, "eval": ev, "sleep_events": list(ctrl.sleep_events)}


# ---------------------------------------------------------------------------
# Fast CPU Self-Test (--self-test): 5 Comprehensive Verification Audits
# ---------------------------------------------------------------------------
def self_test_natural_rem() -> int:
    t0 = time.perf_counter()
    print("=== WONM v2 Multi-Schema Unstructured Natural-Language Blind REM Self-Test ===")
    torch.manual_seed(42)

    # 1. Zero-contamination, 5-schema disjointness, multi-token bridges & syntactic extraction
    ds = build_natural_multihop_dataset()
    verify_zero_contamination_natural(ds)
    c1_plain, c2_plain, rem_elig = wake_schedule_natural(ds, seed=42)
    assert len(c1_plain) == 80 and len(c2_plain) == 80 and len(rem_elig) == 70
    assert all(set(x.keys()) == {"q", "a"} for x in c1_plain + c2_plain)
    print(
        "  [PASS 1/5] 5-schema natural dataset (30 chains + 25 hard same-schema + 25 code + 50 C2), "
        "multi-token bridges, disjoint templates & 100% label-blind Wake verified"
    )

    # 2. Positive monotone entropy & strict "Answer:" CoT extraction
    class _EntTok:
        eos_token = "</s>"
        eos_token_id = 1
        pad_token_id = 0
        padding_side = "right"

        def __call__(self, texts, return_tensors=None, padding=False, truncation=False, max_length=128, add_special_tokens=False):
            if isinstance(texts, str):
                return types.SimpleNamespace(input_ids=[2, 3])
            return {"input_ids": torch.tensor([[2, 3] for _ in texts], dtype=torch.long),
                    "attention_mask": torch.ones((len(texts), 2), dtype=torch.long)}

        def decode(self, ids, skip_special_tokens=True):
            return "Helios Grid"

    class _FixedLogitLM(nn.Module):
        def __init__(self, logits_vec: torch.Tensor):
            super().__init__()
            self.stub = nn.Parameter(torch.zeros(()))
            self.register_buffer("vec", logits_vec)

        def forward(self, input_ids, attention_mask=None, use_cache=False):
            b, s = input_ids.shape
            out = self.vec.view(1, 1, -1).expand(b, s, -1).clone()
            return types.SimpleNamespace(logits=out)

    sharp = torch.full((32,), -10.0); sharp[5] = 8.0
    mid = torch.full((32,), 0.0); mid[5] = 2.0
    flat = torch.zeros(32)
    flat[5] = 1e-5  # Give the near-uniform fixture a content-token argmax.
    deterministic = sharp.clone()
    deterministic[5] = 1000
    assert generate_with_confidence(_FixedLogitLM(deterministic), _EntTok(), ["p"], max_new_tokens=1)[0]["mean_entropy"] == 0
    e_sharp = generate_with_confidence(_FixedLogitLM(sharp), _EntTok(), ["p"], max_new_tokens=1)[0]["mean_entropy"]
    e_mid = generate_with_confidence(_FixedLogitLM(mid), _EntTok(), ["p"], max_new_tokens=1)[0]["mean_entropy"]
    e_flat = generate_with_confidence(_FixedLogitLM(flat), _EntTok(), ["p"], max_new_tokens=1)[0]["mean_entropy"]
    assert 0.0 < e_sharp < e_mid < e_flat and abs(e_flat - math.log(32.0)) < 1e-4
    assert extract_strict_cot_answer("Venture is Veldt Robotics. Answer: Helios Grid") == "Helios Grid"
    assert extract_strict_cot_answer("Venture is Veldt Robotics without marker") == ""
    assert not exact_alias(extract_strict_cot_answer("Answer: Helios Grid\nActually unknown"), ["Helios Grid"])
    for chain in ds["chains"]:
        assert not exact_alias("Perhaps " + chain["C"], chain["aliases_ac"])
    print(f"  [PASS 2/5] Positive monotone entropy ({e_sharp:.4f} < {e_mid:.4f} < {e_flat:.4f}) & strict CoT verified")

    # 3. Schema-Agnostic 5-Way Competitive Routing & Hard Same-Schema Distractor Rejection Oracle
    #    Verifies that with ZERO schema labels, the prober:
    #      - Routes 20/20 consolidated chains across ALL 5 schemas to the EXACT true schema (100% routing acc!)
    #      - Achieves 100% recall, 100% precision, 0% false chain rate across ALL 25 hard same-schema & 25 code controls!
    #      - Exhibits massive entropy separation (true_best << wrong_schema & distractors)!
    q1_to_b: dict[str, str] = {}
    b_schema_to_c: dict[tuple[str, str], str] = {}
    for c in ds["chains"]:
        q1_to_b[c["q_ab"]] = c["B"]
        b_schema_to_c[(c["B"], c["schema"])] = c["C"]
    for d in ds["c1_hard_same_schema"]:
        q1_to_b[d["q"]] = d["B"]
    for d in ds["c1_code"]:
        q1_to_b[d["q"]] = d["a"]

    # Build lightweight exact-string oracle tokenizer & LM
    all_strs: list[str] = ["", "</s>", "<s>"] + sorted(
        set(q1_to_b.values())
        | set(b_schema_to_c.values())
        | {c["q_ab"] for c in ds["chains"]}
        | {d["q"] for d in ds["c1_hard_same_schema"]}
        | {d["q"] for d in ds["c1_code"]}
        | {
            tmpl.format(b=b)
            for b in set(q1_to_b.values()) | {"Unknown"}
            for _sid, tmpl in SCHEMA_CYCLE2_PROBES
        }
    )
    str_to_id = {s: i for i, s in enumerate(all_strs)}
    id_to_str = {i: s for i, s in enumerate(all_strs)}
    o_vocab = len(all_strs)

    class _OracleTok:
        eos_token = "</s>"
        eos_token_id = 1
        pad_token_id = 0
        padding_side = "right"
        chat_template = None

        def _extract_q(self, txt: str) -> str:
            t = txt.strip()
            if t.startswith("Question:"):
                t = t[len("Question:") :].strip()
            if "\nAnswer:" in t:
                t = t.split("\nAnswer:", 1)[0].strip()
            return t

        def __call__(self, texts, return_tensors=None, padding=False, truncation=False, max_length=128, add_special_tokens=False):
            if isinstance(texts, str):
                q = self._extract_q(texts)
                return types.SimpleNamespace(input_ids=[2, str_to_id.get(q, 0)])
            rows = [[2, str_to_id.get(self._extract_q(t), 0)] for t in texts]
            return {"input_ids": torch.tensor(rows, dtype=torch.long),
                    "attention_mask": torch.ones((len(rows), 2), dtype=torch.long)}

        def decode(self, ids, skip_special_tokens=True):
            vals = ids.tolist() if isinstance(ids, torch.Tensor) else list(ids)
            toks = [id_to_str.get(int(v), "") for v in vals if not (skip_special_tokens and int(v) in (0, 1, 2))]
            return " ".join(t for t in toks if t)

    # Precompute prompt_id -> (target_id, is_sharp)
    prompt_answer_map: dict[int, int] = {}
    for q1, b_val in q1_to_b.items():
        prompt_answer_map[str_to_id[q1]] = str_to_id[b_val]
    for (b_val, sid), c_val in b_schema_to_c.items():
        p_txt = SCHEMA_SPECS[sid]["c2_probe"].format(b=b_val)
        prompt_answer_map[str_to_id[p_txt]] = str_to_id[c_val]

    class _MultiSchemaOracleLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.stub = nn.Parameter(torch.zeros(()))
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([nn.Module()])
            self.model.layers[0].mlp = nn.Module()
            self.model.layers[0].mlp.down_proj = nn.Linear(8, 8, bias=False)

        def forward(self, input_ids, attention_mask=None, use_cache=False):
            b, s = input_ids.shape
            logits = torch.zeros((b, s, o_vocab), dtype=torch.float32)
            for bi in range(b):
                if s == 2:
                    pid = int(input_ids[bi, 1].item())
                    if pid in prompt_answer_map:
                        logits[bi, -1, :] = -6.0
                        logits[bi, -1, prompt_answer_map[pid]] = 8.0
                    else:
                        # Flat uncertain distribution for wrong schemas & unlinked distractors!
                        logits[bi, -1, :] = 0.0
                        logits[bi, -1, 3] = 0.25
                else:
                    logits[bi, -1, :] = -6.0
                    logits[bi, -1, 1] = 8.0  # Emit EOS after 1 answer string
            return types.SimpleNamespace(logits=logits)

    oracle_lm = _MultiSchemaOracleLM()
    oracle_ctrl = NaturalMultiSchemaREMController(oracle_lm, SleepWONMConfig(top_k=4, sleep_rank=2))
    for item in c1_plain:
        oracle_ctrl.record_cycle1_unlabeled_question(item["q"])
    bridges, decisions = oracle_ctrl.discover_multischema_rem_bridges_blind(
        _OracleTok(), eligible_c1_qs=rem_elig, bsz=32
    )
    ra = score_routes(decisions, ds)
    assert {b["q1"] for b in bridges} == {c["q_ab"] for c in ds["chains"] if c["rem_eligible"]}
    # Replay the router from JSON without consulting its recorded ranks, verdicts or labels.
    archive = json.loads(json.dumps(ra, allow_nan=False))
    rows = archive["probe_rows"]
    assert {r["q1"] for r in rows} == rem_elig and len(rows) == 70
    for row in rows:
        scores = row["candidate_scores"]
        assert set(scores) == set(archive["router_tie_order"]) == set(SCHEMA_IDS)
        ranked = sorted(archive["router_tie_order"], key=lambda sid: (
            not scores[sid]["text"].strip(), scores[sid]["mean_entropy"],
            -scores[sid]["mean_logp"], -scores[sid]["min_margin"]))
        for rank, sid in enumerate(ranked, 1):
            assert scores[sid]["rank"] == rank and scores[sid]["prompt"]
        winner, runner = ranked[:2]
        for name, sid in (("winner", winner), ("runner_up", runner)):
            assert (row[name + "_schema"], row[name + "_entropy"], row[name + "_margin"]) == (
                sid, scores[sid]["mean_entropy"], scores[sid]["min_margin"])
        h1, h2, gates = row["hop1_confidence"], scores[winner], row["thresholds"]
        passed = (bool(h1["text"] and h2["text"]) and h1["text"] != h2["text"]
                  and h1["first_margin"] >= gates["min_hop1_margin"]
                  and h2["mean_logp"] >= gates["min_logp"] and h2["min_margin"] >= gates["min_margin"]
                  and h2["mean_entropy"] <= gates["max_entropy"])
        assert passed == row["accepted"] == (row["rejection_reason"] is None)
    assert sum(row["accepted"] for row in rows) == archive["n_accepted"]
    assert all(sum(r["gold_schema"] == sid for r in rows) == 4 for sid in SCHEMA_IDS)
    wrong_gold = {**ds, "chains": [{**c, "aliases_bc": ["impossible"]} for c in ds["chains"]]}
    poisoned = score_routes(decisions, wrong_gold)
    assert poisoned["n_accepted"] == 20 and poisoned["rem_precision_pct"] == poisoned["rem_recall_pct"] == 0
    assert len(bridges) == 20
    assert ra["rem_recall_pct"] == 100.0 and ra["rem_precision_pct"] == 100.0
    assert ra["blind_schema_routing_acc_pct"] == 100.0
    assert all(s["precision_pct"] == s["recall_pct"] == 100 for s in ra["per_schema"].values())
    assert ra["false_chain_rate_pct"] == 0.0
    assert ra["hard_same_schema_false_pct"] == 0.0 and ra["code_false_pct"] == 0.0
    es = ra["entropy_separation"]
    assert es["true_chain_wrong_schema_ent_mean"] > 10.0 * max(1e-4, es["true_chain_best_ent_mean"])
    assert es["hard_same_schema_best_ent_mean"] > 10.0 * max(1e-4, es["true_chain_best_ent_mean"])
    assert es["code_best_ent_mean"] > 10.0 * max(1e-4, es["true_chain_best_ent_mean"])
    print(
        f"  [PASS 3/5] 5-schema blind competitive routing verified "
        f"(route_acc=100.0%, prec=100.0%, rec=100.0%, false=0.0%, "
        f"ent: true={es['true_chain_best_ent_mean']:.4f} vs wrong_schema={es['true_chain_wrong_schema_ent_mean']:.2f} "
        f"vs hard_dist={es['hard_same_schema_best_ent_mean']:.2f})"
    )

    # 4 & 5. Tiny BF16 LM: Atomic fault-injection rollback + Full 4-arm 2-cycle smoke + Bitwise restore
    vocab = 96

    class _StubTok:
        eos_token = "</s>"
        eos_token_id = 1
        bos_token_id = 2
        pad_token_id = 0
        padding_side = "right"
        chat_template = None

        def _enc(self, s: str) -> list[int]:
            return [4 + (ord(ch) % (vocab - 6)) for ch in s[:256]] or [4]

        def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
            return self._enc(s)

        def decode(self, ids, skip_special_tokens=True) -> str:
            vals = ids.tolist() if isinstance(ids, torch.Tensor) else list(ids)
            return "".join(chr(97 + ((int(v) - 4) % 26)) for v in vals if not (skip_special_tokens and int(v) in (0, 1, 2)))

        def __call__(self, text, return_tensors=None, padding=False, truncation=False, max_length=256, add_special_tokens=False):
            if isinstance(text, str):
                ids = self._enc(text)[:max_length]
                return {"input_ids": torch.tensor([ids], dtype=torch.long)} if return_tensors == "pt" else types.SimpleNamespace(input_ids=ids)
            seqs = [self._enc(t)[:max_length] for t in text]
            mlen = max(len(s) for s in seqs)
            pad_l = self.padding_side == "left"
            padded = [([0] * (mlen - len(s)) + s) if pad_l else (s + [0] * (mlen - len(s))) for s in seqs]
            mask = [([0] * (mlen - len(s)) + [1] * len(s)) if pad_l else ([1] * len(s) + [0] * (mlen - len(s))) for s in seqs]
            return {"input_ids": torch.tensor(padded, dtype=torch.long), "attention_mask": torch.tensor(mask, dtype=torch.long)}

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
            self.norm = nn.RMSNorm(d)
            self.mlp = _TinyMLP(d, d_ff)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.mlp(self.norm(x))

    class _TinyLM(nn.Module):
        def __init__(self, d: int = 24, d_ff: int = 64, n_layers: int = 2):
            super().__init__()
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(vocab, d)
            self.model.layers = nn.ModuleList([_TinyLayer(d, d_ff) for _ in range(n_layers)])
            self.lm_head = nn.Linear(d, vocab, bias=False)

        def forward(self, input_ids, attention_mask=None, labels=None, use_cache=False):
            h = self.model.embed_tokens(input_ids)
            for layer in self.model.layers:
                h = layer(h)
            logits = self.lm_head(h)
            loss = None
            if labels is not None:
                loss = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1), ignore_index=-100)
            return types.SimpleNamespace(logits=logits, loss=loss)

        @torch.no_grad()
        def generate(self, input_ids, max_new_tokens=6, **_kw):
            cur = input_ids
            for _ in range(min(3, max_new_tokens)):
                nxt = self.forward(cur).logits[:, -1, :].argmax(dim=-1, keepdim=True)
                cur = torch.cat([cur, nxt], dim=1)
            return cur

    tok_s = _StubTok()
    model = _TinyLM(d=24, d_ff=64, n_layers=2).to(torch.bfloat16)
    snap = snapshot_state(model)
    wt_bg = torch.randint(4, vocab - 2, (4, 16))
    wt_val = torch.randint(4, vocab - 2, (4, 16))
    init_bg = measure_bg_energy(model, wt_bg, bsz=2)
    base_lp = cache_eval_reference(model, wt_val, kl_chunks=4, bsz=2)
    kl_anc = cache_topk_anchor_logprobs(model, wt_bg, top_k_vocab=16)

    # Atomic rollback under mid-step optimizer fault injection
    cfg_t = SleepWONMConfig(top_k=8, steps_per_example=2, sleep_rank=4, sleep_epochs=2, sleep_bsz=2, sleep_lr=2e-4, lambda_kl=5.0)
    ctrl_f = NaturalMultiSchemaREMController(model, cfg_t)
    ctrl_f.set_background_energy(init_bg)
    from copy import deepcopy
    twin = deepcopy(ctrl_f)
    q = c1_plain[0]["q"]
    for ctrl, answer in ((twin, "Different answer"), (ctrl_f, c1_plain[0]["a"])):
        ids, labels, _ = encode_qa_pair(tok_s, q, answer, torch.device("cpu"))
        ctrl.learn_example(ids, labels, prompt_start=2, prompt_text=make_qa_prompt(tok_s, q))
    assert torch.equal(twin.stream_e2_sum, ctrl_f.stream_e2_sum)
    assert torch.equal(twin.usage_count, ctrl_f.usage_count)
    for item in c1_plain[1:4]:
        inp, lbl, _ = encode_qa_pair(tok_s, item["q"], item["a"], device=torch.device("cpu"))
        ctrl_f.learn_example(inp, lbl, prompt_start=2, prompt_text=make_qa_prompt(tok_s, item["q"]))
    wake_snap = snapshot_state(model)
    orig_step = torch.optim.AdamW.step
    calls = 0

    def _boom(opt, *a, **kw):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("injected natural-REM optimizer fault")
        return orig_step(opt, *a, **kw)

    torch.optim.AdamW.step = _boom
    try:
        ctrl_f.sleep_natural_rem_svd_kl(tok_s, wt_bg, kl_anc, enable_rem=False)
    except RuntimeError as exc:
        assert str(exc) == "injected natural-REM optimizer fault"
    else:
        raise AssertionError("Expected injected fault")
    finally:
        torch.optim.AdamW.step = orig_step
    assert calls == 2 and not ctrl_f.sleep_events
    assert all(torch.equal(wake_snap[k], t) for k, t in model.state_dict().items())
    assert not any(isinstance(m, _LowRankLinearAdapter) for m in model.modules())
    from unittest.mock import patch
    answers = [c["C"] for c in ds["chains"]]
    direct_raw = ["  " + a + "\n" if i % 2 == 0 else a + "\nextra" for i, a in enumerate(answers)]
    para_raw = ["  " + a + "\n" for a in answers]
    cot_raw = ["<think>Answer: wrong</think>\nAnswer: " + a + "\n" for a in answers]
    texts = ["B"] * len(answers) + answers + direct_raw + para_raw + cot_raw
    first_id = 200_000
    answer_ids = iter(range(first_id, first_id + len(texts)))

    def scripted_generation(input_ids, **kwargs):
        suffix = input_ids.new_tensor([[next(answer_ids), tok_s.eos_token_id] for _ in input_ids])
        return torch.cat((input_ids, suffix), dim=1)

    def scripted_decode(ids, **kwargs):
        return texts[int(ids[0]) - first_id]

    with patch.object(model, "generate", scripted_generation), patch.object(tok_s, "decode", scripted_decode):
        fixture = eval_natural_multihop(model, tok_s, ds, [], [], wt_val, base_lp, 0, eval_bsz=7)
    rows = json.loads(json.dumps(fixture["raw_generations"], allow_nan=False))
    assert len(rows) == len({r["chain_id"] for r in rows}) == 30
    for i, row in enumerate(rows):
        for key, values in (("direct", direct_raw), ("paraphrase", para_raw), ("cot", cot_raw)):
            raw = row[key]["raw_generation"]
            assert raw == values[i] and row[key]["prompt"]
            scored = extract_strict_cot_answer(raw) if key == "cot" else raw.strip()
            assert row[key]["scored_answer"] == scored
            assert row[key]["exact_match"] == exact_alias(scored, row["gold_aliases"])
    assert fixture["direct_ac_em"]["all_30"] == 50 and fixture["cot_ac_em"]["all_30"] == 100
    assert fixture["unseen_para_ac_em"]["all_30"] == 100
    slots_before = ctrl_f.usage_count.clone()
    old_prompts = list(ctrl_f._cycle_prompts)
    with patch.object(ctrl_f, "set_background_energy", side_effect=RuntimeError("post-merge fault")):
        try:
            ctrl_f.sleep_natural_rem_svd_kl(tok_s, wt_bg, kl_anc)
        except RuntimeError as exc:
            assert str(exc) == "post-merge fault"
        else:
            raise AssertionError("Missed post-merge fault")
    assert all(torch.equal(wake_snap[k], t) for k, t in model.state_dict().items())
    assert torch.equal(ctrl_f.usage_count, slots_before) and ctrl_f._cycle_prompts == old_prompts
    assert not ctrl_f.sleep_events and not any(isinstance(m, _LowRankLinearAdapter) for m in model.modules())
    print("  [PASS 4/5] Optimizer and post-merge rollback restored Wake weights and controller state")

    control = deepcopy(ctrl_f)
    synthetic = [{"q1": q, "routed_schema": "venture", "subject": "Toy", "c_hat": "Test"}]
    with patch.object(ctrl_f, "discover_multischema_rem_bridges_blind", return_value=(synthetic, [])):
        treatment_event = ctrl_f.sleep_natural_rem_svd_kl(tok_s, wt_bg, kl_anc, enable_rem=True, rem_repeats=3)
    control_event = control.sleep_natural_rem_svd_kl(tok_s, wt_bg, kl_anc, nrem_match_rem_rows=3)
    verify_sleep_budgets({"sleep_events": [control_event]}, {"sleep_events": [treatment_event]})
    print(f"  Matched positive REM control: {control_event['n_nrem_added']} added rows, "
          f"{control_event['n_total_dreams']} total dreams, {control_event['n_opt_steps']} steps per arm")
    assert treatment_event["n_rem_rows"] == control_event["n_nrem_added"] == 3
    assert control_event["n_opt_steps"] == cfg_t.sleep_epochs * math.ceil(control_event["n_total_dreams"] / cfg_t.sleep_bsz)

    # End-to-end 4-arm smoke on compact 10-chain multi-schema subset + bitwise restore
    mini_chains = [c for c in ds["chains"] if c["schema_local_idx"] in (0, 4)]  # 1 cons + 1 held per schema
    mini_ds = {
        "schemas": list(SCHEMA_IDS),
        "chains": mini_chains,
        "c1_hard_same_schema": ds["c1_hard_same_schema"][:5],
        "c1_code": ds["c1_code"][:2],
        "c2_distractors": ds["c2_distractors"][:3],
    }
    mini_c1 = [{"q": c["q_ab"], "a": c["a_ab"]} for c in mini_chains[:4]] + [{"q": d["q"], "a": d["a"]} for d in mini_ds["c1_hard_same_schema"][:2]]
    mini_c2 = [{"q": c["q_bc"], "a": c["a_bc"]} for c in mini_chains[:4]]
    mini_elig = {x["q"] for x in mini_c1} & rem_elig
    known_t = [{"q": "Known K0?", "a": "Val0", "aliases": ["Val0"]}]
    mmlu_t = [{"subject": "s", "question": "Q", "choices": ["a", "b", "c", "d"], "answer": 0}]

    arm_res: dict[str, Any] = {}
    restore_state(model, snap)
    arm_res["lora_mb8"] = run_lora_mb8_arm(
        model, tok_s, mini_c1, mini_c2, mini_ds, known_t, mmlu_t, wt_val, base_lp, 50.0,
        rank=4, epochs_per_cycle=1, bsz=2, lr=2e-4, seed=42, eval_bsz=8,
    )
    for arm in ("v1_wonm_no_sleep", "rem_sleep_wonm", "nrem_sleep_only"):
        restore_state(model, snap)
        res = run_natural_wonm_arm(
            arm, model, tok_s, mini_c1, mini_c2, mini_elig, mini_ds, known_t, mmlu_t,
            init_bg, wt_bg, wt_val, base_lp, kl_anc, 50.0,
            cfg=SleepWONMConfig(top_k=8, steps_per_example=2, sleep_rank=4, sleep_epochs=1, sleep_bsz=2, sleep_lr=2e-4, lambda_kl=5.0),
            rem_repeats=2, nrem_match_rem_rows=None,
            min_logp=-10.0, min_margin=-1.0, max_entropy=10.0, min_hop1_margin=-1.0,
            seed=42, eval_bsz=8,
        )
        arm_res[arm] = res
        if arm in ("nrem_sleep_only", "rem_sleep_wonm"):
            assert res["eval"]["final_wake_slots_occupied"] == 0, f"{arm} did not wipe Wake slots!"
            assert len(res["sleep_events"]) == 2

    verify_sleep_budgets(arm_res["nrem_sleep_only"], arm_res["rem_sleep_wonm"])
    restore_state(model, snap)
    for k, p in model.state_dict().items():
        assert torch.equal(p, snap[k]), f"Bitwise restore mismatch on {k}"
    with tempfile.TemporaryDirectory() as tmpd:
        out_f = Path(tmpd) / "rem_natural_smoke.json"
        with open(out_f, "w") as f:
            json.dump(arm_res, f, indent=2)
        loaded = json.loads(out_f.read_text())
        assert set(loaded.keys()) == {"lora_mb8", "v1_wonm_no_sleep", "nrem_sleep_only", "rem_sleep_wonm"}
        for name in loaded:
            assert set(loaded[name]["eval"]["per_schema"].keys()) == set(SCHEMA_IDS)
            assert len(loaded[name]["eval"]["raw_generations"]) == len(mini_chains)
    print("  [PASS 5/5] All 4 arms 2-cycle smoke + 100% Wake wipe + bitwise restore & JSON verified")
    print(f"=== SELF-TEST PASS in {time.perf_counter() - t0:.2f}s ===")
    return 0


# ---------------------------------------------------------------------------
# Full GPU Runner
# ---------------------------------------------------------------------------
def public_run_config(args):
    public_model = Path(args.model).name if Path(args.model).is_absolute() else args.model
    public_fields = ("arms", "top_k", "step_scale", "max_lr", "steps_per_example", "stop_loss",
                     "sleep_rank", "sleep_epochs", "sleep_bsz", "sleep_lr", "lambda_kl", "rem_repeats",
                     "min_logp", "min_margin", "max_entropy", "min_hop1_margin", "lora_rank",
                     "lora_epochs", "lora_lr", "eval_bsz", "probe_batch", "seed")
    return {"model": public_model, **{key: getattr(args, key) for key in public_fields}}


def main() -> int:
    ap = argparse.ArgumentParser(
        description="WONM v2 Multi-Schema Unstructured Natural-Language Blind Associative REM Sleep"
    )
    ap.add_argument("--self-test", action="store_true", help="Run fast CPU 5/5 verification suite")
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--workdir", default=str(Path(__file__).resolve().parent))
    ap.add_argument(
        "--arms",
        default="lora_mb8,v1_wonm_no_sleep,rem_sleep_wonm,nrem_sleep_only",
        help="Comma-separated arms (run rem_sleep_wonm before nrem_sleep_only for exact budget match)",
    )
    ap.add_argument("--top-k", type=int, default=512, choices=(512,), help="Uniform Wake budget for the five-schema benchmark")
    ap.add_argument("--step-scale", type=float, default=0.30)
    ap.add_argument("--max-lr", type=float, default=0.75)
    ap.add_argument("--steps-per-example", type=int, default=16)
    ap.add_argument("--stop-loss", type=float, default=0.015)
    ap.add_argument("--sleep-rank", type=int, default=64)
    ap.add_argument("--sleep-epochs", type=int, default=6)
    ap.add_argument("--sleep-bsz", type=int, default=4)
    ap.add_argument("--sleep-lr", type=float, default=2e-4)
    ap.add_argument("--lambda-kl", type=float, default=5.0)
    ap.add_argument("--rem-repeats", type=int, default=3)
    ap.add_argument("--min-logp", type=float, default=-0.35)
    ap.add_argument("--min-margin", type=float, default=2.5)
    ap.add_argument("--max-entropy", type=float, default=0.85)
    ap.add_argument("--min-hop1-margin", type=float, default=1.0)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--lora-epochs", type=int, default=6)
    ap.add_argument("--lora-lr", type=float, default=2e-4)
    ap.add_argument("--probe-batch", type=int, default=24)
    ap.add_argument("--eval-bsz", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="", help="Optional explicit JSON output path")
    args = ap.parse_args()

    if args.probe_batch < 1:
        ap.error("--probe-batch must be positive")
    if args.self_test:
        return self_test_natural_rem()

    from transformers import AutoTokenizer
    from wonm_sleep_v2 import prepare_tqa_split

    valid_arms = ("lora_mb8", "v1_wonm_no_sleep", "nrem_sleep_only", "rem_sleep_wonm")
    if args.rem_repeats < 1 or args.sleep_epochs < 1 or args.sleep_bsz < 1:
        ap.error("Sleep repeats, epochs and batch size must be positive")
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        if a not in valid_arms:
            raise ValueError(f"Unknown arm '{a}'; expected one of {valid_arms}")

    ds = build_natural_multihop_dataset()
    verify_zero_contamination_natural(ds)
    c1_plain, c2_plain, rem_elig = wake_schedule_natural(ds, seed=args.seed)

    tag = args.model.replace("/", "_").lower()
    res_dir = Path(args.workdir) / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    bg_path = res_dir / f"bg_sleep_{tag}.pt"
    tqa_cache = str(res_dir / f"tqa_sleep_{tag}_n1500.json")
    out_path = (
        Path(args.out)
        if args.out
        else threshold_output(res_dir / f"rem_sleep_natural_multihop_{tag}_seed{args.seed}.json",
                              (args.min_logp, args.min_margin, args.max_entropy, args.min_hop1_margin),
                              (-0.35, 2.5, 0.85, 1.0))
    )

    print(
        f"Loading {args.model} for 5-Schema Unstructured Natural-Language Blind REM Sleep "
        f"(5 schemas, 30 chains + 100 distractors, arms={arms}, seed={args.seed})...",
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

    if not Path(tqa_cache).exists():
        tqa_cache = str(res_dir / f"tqa_sleep_{tag}_n200.json")
    tqa_split = prepare_tqa_split(model, tok, tqa_cache, n_unknown=200, n_known=150)
    known_items = list(tqa_split["known"][:150])
    if len(known_items) != 150:
        raise ValueError("Known evaluation requires 150 calibrated questions")
    mmlu_items = load_stratified_mmlu(per_subject=5)
    base_lp_cache = cache_eval_reference(model, wt_val_ids, kl_chunks=12, bsz=2)
    kl_anchors = cache_topk_anchor_logprobs(model, wt_bg_ids[:16], top_k_vocab=64)

    snap = snapshot_state(model)
    base_ev = eval_natural_multihop(
        model, tok, ds, known_items, mmlu_items, wt_val_ids, base_lp_cache, base_known_f1=100.0, eval_bsz=args.eval_bsz
    )
    print(
        f"[BASE] AB={base_ev['hop1_ab_em']}% BC={base_ev['hop2_bc_em']}% DirectAC={base_ev['direct_ac_em']['all_30']}% | "
        f"Known={base_ev['known_f1']}% MMLU={base_ev['mmlu_acc']}% PPL={base_ev['wt_ppl']} KL={base_ev['wt_kl']:.5f}",
        flush=True,
    )

    public_config = public_run_config(args)
    results: dict[str, Any] = {
        "model": public_config["model"],
        "version": "rem_sleep_natural_multihop_v2",
        "schemas": list(SCHEMA_IDS),
        "n_chains": len(ds["chains"]),
        "config": public_config,
        "n_rem_eligible": 20,
        "n_rem_heldout": 10,
        "n_c1_hard_same_schema_distractors": len(ds["c1_hard_same_schema"]),
        "n_c1_code_distractors": len(ds["c1_code"]),
        "n_c2_distractors": len(ds["c2_distractors"]),
        "seed": args.seed,
        "base": base_ev,
        "arms": {},
    }
    atomic_json_dump(out_path, results)

    matched_rem_rows = None
    if "rem_sleep_wonm" in arms and "nrem_sleep_only" in arms:
        arms.remove("nrem_sleep_only")
        arms.append("nrem_sleep_only")
    for arm in arms:
        restore_state(model, snap)
        model.eval()
        torch.manual_seed(args.seed)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if arm == "lora_mb8":
            res = run_lora_mb8_arm(
                model, tok, c1_plain, c2_plain, ds, known_items, mmlu_items, wt_val_ids, base_lp_cache,
                base_known_f1=base_ev["known_f1"], rank=args.lora_rank, epochs_per_cycle=args.lora_epochs,
                bsz=8, lr=args.lora_lr, seed=args.seed, eval_bsz=args.eval_bsz, entry_snapshot=snap,
            )
        else:
            cfg = SleepWONMConfig(
                mode="v2_sleep_svd_kl",
                top_k=args.top_k,
                step_scale=args.step_scale,
                max_lr=args.max_lr,
                per_layer_norm=True,
                steps_per_example=args.steps_per_example,
                stop_loss=args.stop_loss,
                c_max=1,
                alloc_policy="per_layer",
                scale_by_weight_rms=True,
                sleep_rank=args.sleep_rank,
                sleep_epochs=args.sleep_epochs,
                sleep_bsz=args.sleep_bsz,
                sleep_lr=args.sleep_lr,
                lambda_kl=args.lambda_kl,
            )
            res = run_natural_wonm_arm(
                arm, model, tok, c1_plain, c2_plain, rem_elig, ds, known_items, mmlu_items,
                init_bg_e2, wt_bg_ids, wt_val_ids, base_lp_cache, kl_anchors,
                base_known_f1=base_ev["known_f1"], cfg=cfg,
                rem_repeats=args.rem_repeats, probe_batch=args.probe_batch,
                nrem_match_rem_rows=(matched_rem_rows if arm == "nrem_sleep_only" else 0),
                min_logp=args.min_logp,
                min_margin=args.min_margin,
                max_entropy=args.max_entropy,
                min_hop1_margin=args.min_hop1_margin,
                seed=args.seed,
                eval_bsz=args.eval_bsz,
            )
            if arm == "rem_sleep_wonm":
                matched_rem_rows = res["sleep_events"][1]["n_rem_rows"]
            if arm == "nrem_sleep_only" and "rem_sleep_wonm" in results["arms"]:
                verify_sleep_budgets(res, results["arms"]["rem_sleep_wonm"])

        results["arms"][arm] = res
        atomic_json_dump(out_path, results)

    restore_state(model, snap)
    print(f"\n=== 5-SCHEMA NATURAL-LANGUAGE BLIND REM COMPLETE -> {out_path} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
