#!/usr/bin/env python3
"""
WONM v2 Moonshot: Recursive 3-Hop, 3-Cycle Associative REM Sleep (`rem_sleep_3hop.py`)
======================================================================================

Tests recursive cross-cycle compositional synthesis across THREE separate Wake/Sleep
cycles with ZERO `A -> C` supervision and ZERO `A -> D` supervision:

  - Wake Cycle 1: learns 30 synthetic `Org A -> City B` facts + 25 hard same-template
    unlinked city distractors + 25 code distractors (80 facts x 2 views, 100% label-blind
    uniform `top_k = 512`).
  - Sleep 1 (NREM SVD+KL, `lambda_kl = 5.0`): consolidates Cycle 1 into neocortical
    weights and wipes 100% of Wake-1 slots (`usage_count = 0`).
  - Wake Cycle 2: learns 30 synthetic `City B -> Sovereign Pact C` facts + 25 hard
    same-template unlinked pact distractors (`Org_p -> Pact_u`, never appearing in Cycle 3)
    + 25 code distractors (80 facts x 2 views, uniform `top_k = 512`).
  - Sleep 2 (Blind Entropy + Margin Gated REM `A -> B -> C` + NREM):
    blindly probes all unlabeled Cycle-1 questions, rejects unlinked hard-city & code
    distractors via positive Shannon entropy + logit margin gating, excludes the 10
    `rem_heldout_10` chains, synthesizes self-authored `A -> C_hat` REM dreams for
    `rem_consolidated_20`, consolidates with exact coarsened top-K + other-mass KL,
    and wipes 100% of Wake-2 slots.
  - Wake Cycle 3: learns 30 synthetic `Sovereign Pact C -> Treasury Currency D` facts
    (30 unique single-word emblem/currency codes, zero pretraining contamination) + 50
    Cycle-3 distractors (80 facts x 2 views, uniform `top_k = 512`).
  - Sleep 3 (**Recursive Blind REM `A -> C -> D` + NREM**):
    chains the model's OWN Sleep-2 consolidated `A -> C_hat` memory with newly woken
    `C_hat -> D_hat` in Cycle 3, gates blindly with the identical entropy + margin
    filter (rejecting hard unlinked `Org_p -> Pact_u` distractors, hard-city distractors,
    and code distractors!), synthesizes self-authored `A -> D_hat` dreams for
    `rem_consolidated_20` (still excluding `rem_heldout_10`), consolidates atomically
    with exact coarsened other-mass KL, and wipes 100% of Wake-3 slots.

Evaluates 4 arms head-to-head on 12 GB RTX 3060 / Linux GPU:
  1. `lora_mb8`          (3-cycle sequential mini-batch PEFT LoRA)
  2. `v1_wonm_no_sleep`  (3-cycle Wake with uniform `top_k = 512`, no Sleep)
  3. `nrem_sleep_only`   (budget-matched NREM Sleep 1, Sleep 2, Sleep 3)
  4. `rem_sleep_wonm`    (NREM Sleep 1 -> Blind REM Sleep 2 -> Recursive Blind REM Sleep 3)

Fast CPU self-test:
  python3 rem_sleep_3hop.py --self-test

Full GPU run:
  python3 rem_sleep_3hop.py --model Qwen/Qwen3-4B --workdir . --lambda-kl 5.0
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

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from wonm_sleep_v2 import (  # noqa: E402
    SleepWONMConfig,
    SleepWONMController,
    _LowRankLinearAdapter,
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
from baselines_cl_head2head import cache_eval_reference as cache_base_wt_logprobs
from rem_sleep_2hop import (  # noqa: E402
    PromptOnlyWakeMixin, atomic_json_dump, batched_generate, branch_guard, check_answer_prefix, decode_answer_rows,
    decode_answer_tokens, encode_qa_pair, generation_stop_ids, has_thinking_tag, preserve_sleep_execution_state, publication_guard, threshold_output,
    CHAIN_TRIPLES,
    CYCLE1_ORG_PATTERN,
    CYCLE2_PROBE_TEMPLATE,
    HARD_UNLINKED_CITY_DISTRACTORS,
    cache_topk_anchor_logprobs,
    coarsened_log_probs,
    contains_answer,
    exact_alias,
    extract_final_cot_answer,
    is_confident_rem_chain,
    make_cot_qa_prompt,
    run_lora_cycle,
    synthesize_rem_bridge_prompts,
)


# ---------------------------------------------------------------------------
# Strictly Zero-Contamination 3-Hop Synthetic Dataset:
#   - 30 Chains: (Org A -> City B -> Pact C -> Currency/Emblem D)
#   - 50 Cycle-1 Distractors (25 hard same-template unlinked cities + 25 code)
#   - 50 Cycle-2 Distractors (25 hard same-template unlinked org->pact + 25 code)
#   - 50 Cycle-3 Distractors (25 frequency + 25 firmware)
# ---------------------------------------------------------------------------
CURRENCY_CODES_D: list[str] = [
    "Krona",
    "Drachma",
    "Florin",
    "Ducat",
    "Thaler",
    "Guilder",
    "Sovereign",
    "Denarius",
    "Shilling",
    "Dirham",
    "Groschen",
    "Lira",
    "Escudo",
    "Piastre",
    "Bezant",
    "Obol",
    "Stater",
    "Kreuzer",
    "Ruble",
    "Toman",
    "Pence",
    "Mina",
    "Talent",
    "Shekel",
    "Farthing",
    "Mark",
    "Sou",
    "Crown",
    "Real",
    "Batzen",
]

CHAIN_QUADRUPLES: list[tuple[str, str, str, str]] = [
    (org, city, pact, curr)
    for (org, city, pact), curr in zip(CHAIN_TRIPLES, CURRENCY_CODES_D)
]

# 25 HARD Sleep-3 falsification controls: identical consolidated `A -> Pact_u` format learned
# in Cycle 2, where `Pact_u` NEVER appears in Cycle 3 (sharp Hop-A, flat Hop-B!).
HARD_UNLINKED_PACT_DISTRACTORS: list[tuple[str, str]] = [
    ("Cygnus Foundry", "Citrine"),
    ("Lyra Photonics", "Pyrite"),
    ("Draco Robotics", "Zircon"),
    ("Vega Composites", "Spinel"),
    ("Altair Turbines", "Pumice"),
    ("Rigel Ceramics", "Chalk"),
    ("Spica Batteries", "Shale"),
    ("Deneb Avionics", "Gneiss"),
    ("Capella Cables", "Talc"),
    ("Antares Drills", "Gypsum"),
    ("Pollux Valves", "Silt"),
    ("Castor Bearings", "Loam"),
    ("Procyon Motors", "Peat"),
    ("Canopus Cranes", "Marl"),
    ("Achernar Locks", "Tuff"),
    ("Bellatrix Pumps", "Scree"),
    ("Fomalhaut Rails", "Lode"),
    ("Regulus Storage", "Drift"),
    ("Aldebaran Looms", "Grit"),
    ("Mirfak Optics", "Chert"),
    ("Alnilam Alloys", "Cairn"),
    ("Alnitak Vessels", "Rime"),
    ("Saiph Sensors", "Tarn"),
    ("Dubhe Acoustics", "Firth"),
    ("Merak Fluidics", "Knoll"),
]

CYCLE2_CONSOLIDATED_PROBE = "Which sovereign pact is associated with {entity_a}?"
CYCLE2_PACT_ORG_PATTERN = re.compile(r"^Which sovereign pact is associated with (.+?)\?$", re.IGNORECASE)
CYCLE3_PROBE_TEMPLATE = "Name the treasury currency issued by the {pact} sovereign pact."


@torch.no_grad()
def generate_with_confidence(model, tok, prompts, max_new_tokens=8, bsz=24):
    """Decode at each row's own position and score only its first answer line."""
    if bsz < 1:
        raise ValueError("bsz must be positive")
    model.eval()
    device = next(model.parameters()).device
    stops = generation_stop_ids(model, tok)
    pad = getattr(tok, "pad_token_id", None)
    if pad is None:
        pad = next((i for i in sorted(i for i in stops if i is not None)), 0)

    results = []
    for start in range(0, len(prompts), bsz):
        batch = [tok.encode(p, add_special_tokens=False)[-512:] for p in prompts[start:start + bsz]]
        if any(not p for p in batch):
            raise ValueError("Confidence decoding requires nonempty tokenized prompts")
        width = max(map(len, batch))
        ids = torch.full((len(batch), width + max_new_tokens), pad, device=device, dtype=torch.long)
        for row, prompt in zip(ids, batch):
            row[:len(prompt)] = torch.tensor(prompt, device=device)
        lengths = torch.tensor([len(p) for p in batch], device=device)
        rows = torch.arange(len(batch), device=device)
        generated = [[] for _ in batch]
        stats = [[] for _ in batch]
        finished = [False] * len(batch)
        invalid = [False] * len(batch)
        raw = [[] for _ in batch]
        reasons = ["length"] * len(batch)
        for step in range(max_new_tokens):
            pos = lengths + step - 1
            mask = torch.arange(width + step, device=device) <= pos[:, None]
            logits = model(input_ids=ids[:, :width + step], attention_mask=mask, use_cache=False).logits[rows, pos].float()
            finite = torch.isfinite(logits).all(-1)
            log_p = F.log_softmax(logits, dim=-1)
            probs = log_p.exp()
            entropy = (-(probs * log_p).sum(dim=-1)).clamp(min=0.0)
            top, indices = log_p.topk(2, dim=-1)
            ids[rows, pos + 1] = indices[:, 0]
            info = torch.stack((top[:, 0], top[:, 0] - top[:, 1], entropy), -1).tolist()
            for row, (tid, valid) in enumerate(zip(indices[:, 0].tolist(), finite.tolist(), strict=True)):
                if finished[row]:
                    continue
                raw[row].append(tid)
                if not valid:
                    reasons[row] = "nonfinite"
                    invalid[row] = finished[row] = True
                elif tid in stops:
                    reasons[row] = "eos"
                    finished[row] = True
                else:
                    previous = tok.decode(generated[row], skip_special_tokens=True)
                    trial = tok.decode(generated[row] + [tid], skip_special_tokens=True)
                    first = re.split(r"[\r\n]", trial, maxsplit=1)[0]
                    finished[row] = first != trial
                    if finished[row]:
                        reasons[row] = "newline"
                        if first.rstrip() != previous.rstrip():
                            invalid[row] = True
                            reasons[row] = "mixed_boundary"
                    else:
                        generated[row].append(tid)
                        stats[row].append(info[row])
            if all(finished):
                break
        for tokens, scores, bad, ids_out, reason in zip(generated, stats, invalid, raw, reasons, strict=True):
            text = re.split(r"[\r\n]", decode_answer_tokens(tok, tokens), maxsplit=1)[0].strip()
            logps, margins, entropies = zip(*scores) if scores and not bad else ((), (), ())
            results.append({
                "text": text if logps else "", "raw_suffix_ids": ids_out, "stop_reason": reason,
                "mean_logp": float(np.mean(logps)) if logps else -20.0,
                "min_margin": min(margins) if margins else 0.0,
                "first_margin": margins[0] if margins else 0.0,
                "mean_entropy": float(np.mean(entropies)) if entropies else 10.0,
            })
    return results


def build_rem_3hop_dataset() -> dict[str, Any]:
    """Build strictly zero-contamination 30 3-hop chains + 150 distractors across 3 cycles."""
    assert len(CHAIN_QUADRUPLES) == 30
    chains: list[dict[str, Any]] = []
    for org, city, pact, curr in CHAIN_QUADRUPLES:
        chains.append(
            {
                "org": org,
                "city": city,
                "pact": pact,
                "curr": curr,
                # Cycle 1 views (A -> B only)
                "q_ab": f"In which city is {org} headquartered?",
                "q_ab_para": f"Which city serves as the global headquarters of {org}?",
                "a_ab": city,
                "aliases_ab": [city],
                # Cycle 2 views (B -> C only)
                "q_bc": f"Which sovereign pact governs {city}?",
                "q_bc_para": f"Which sovereign pact has jurisdiction over {city}?",
                "a_bc": pact,
                "aliases_bc": [pact],
                # Cycle 3 views (C -> D only)
                "q_cd": f"Which treasury currency is issued by the {pact} sovereign pact?",
                "q_cd_para": f"What official treasury currency is minted under the {pact} sovereign pact?",
                "a_cd": curr,
                "aliases_cd": [curr],
                # Strictly unseen 2-hop eval prompts (A -> C, NEVER in Wake or REM)
                "q_ac": f"Which sovereign pact governs the headquarters city of {org}?",
                "q_ac_para": f"Under which sovereign pact does {org} operate its global base?",
                "a_ac": pact,
                "aliases_ac": [pact],
                # Strictly unseen 3-hop eval prompts (A -> D, NEVER in Wake, REM-2, or REM-3)
                "q_ad": f"Which treasury currency is issued by the sovereign pact governing the headquarters city of {org}?",
                "q_ad_para": f"What official treasury currency applies to the governing sovereign pact of {org}'s headquarters?",
                "a_ad": curr,
                "aliases_ad": [curr],
            }
        )

    # Cycle 1 distractors: 25 hard unlinked city pairs + 25 TCP port code distractors
    c1_hard_city = [
        {
            "kind": "hard_city",
            "org": org_d,
            "q": f"In which city is {org_d} headquartered?",
            "q_para": f"Which city serves as the global headquarters of {org_d}?",
            "a": city_u,
            "aliases": [city_u],
        }
        for org_d, city_u in HARD_UNLINKED_CITY_DISTRACTORS
    ]
    c1_code = [
        {
            "kind": "code",
            "org": f"Daemon Node-{101 + i}",
            "q": f"What TCP port number is reserved for Daemon Node-{101 + i}?",
            "q_para": f"Which TCP port does Daemon Node-{101 + i} reserve?",
            "a": str(4300 + i * 7),
            "aliases": [str(4300 + i * 7)],
        }
        for i in range(25)
    ]
    c1_distractors = c1_hard_city + c1_code

    # Cycle 2 distractors: 25 hard same-template unlinked Org->Pact distractors + 25 serial code distractors
    c2_hard_pact = [
        {
            "kind": "hard_pact",
            "org": org_p,
            "q": f"Which sovereign pact is associated with {org_p}?",
            "q_para": f"Name the sovereign pact linked to {org_p}.",
            "a": pact_u,
            "aliases": [pact_u],
        }
        for org_p, pact_u in HARD_UNLINKED_PACT_DISTRACTORS
    ]
    c2_code = [
        {
            "kind": "code",
            "org": f"Relay Gate-{201 + i}",
            "q": f"What VLAN identifier is assigned to Relay Gate-{201 + i}?",
            "q_para": f"Which VLAN ID does Relay Gate-{201 + i} use?",
            "a": str(2100 + i * 9),
            "aliases": [str(2100 + i * 9)],
        }
        for i in range(25)
    ]
    c2_distractors = c2_hard_pact + c2_code

    # Cycle 3 distractors: 25 frequency + 25 firmware distractors
    c3_distractors: list[dict[str, Any]] = []
    for i in range(25):
        mhz = f"{610 + i * 3} MHz"
        c3_distractors.append(
            {
                "kind": "c3_freq",
                "q": f"What carrier frequency is allocated to Beacon Channel X-{401 + i}?",
                "q_para": f"Which frequency does Beacon Channel X-{401 + i} use as its carrier?",
                "a": mhz,
                "aliases": [mhz],
            }
        )
        fw = f"v{5 + (i // 10)}.{10 + i}"
        c3_distractors.append(
            {
                "kind": "c3_fw",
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
        "c2_hard_pact": c2_hard_pact,
        "c2_code": c2_code,
        "c2_distractors": c2_distractors,
        "c3_distractors": c3_distractors,
    }


def wake_schedule_3hop(ds: dict[str, Any], hop: str, seed: int) -> tuple[list[str], list[dict[str, str]]]:
    """100% label-blind Wake schedule returning plain `{"q", "a"}` views with zero metadata tags."""
    dist_key = {"ab": "c1_distractors", "bc": "c2_distractors", "cd": "c3_distractors"}[hop]
    facts = [(c[f"q_{hop}"], c[f"q_{hop}_para"], c[f"a_{hop}"]) for c in ds["chains"]]
    facts.extend((d["q"], d["q_para"], d["a"]) for d in ds[dist_key])
    rng = random.Random(seed)
    questions = [q for q, _, _ in facts]
    rng.shuffle(questions)
    views = [{"q": view, "a": a} for q, para, a in facts for view in (q, para)]
    rng.shuffle(views)
    return questions, views


def synthesize_rem3_bridge_prompts(entity_a: str, c_hat: str) -> list[str]:
    """
    Self-authored generic Recursive REM-3 bridge templates for an accepted `(A, C_hat, D_hat)`.
    Strictly distinct from BOTH unseen 3-hop eval prompts `q_ad` and `q_ad_para`!
    """
    return [
        f"Which treasury currency is linked to {entity_a}?",
        f"Name the treasury currency associated with {entity_a}.",
        f"Since {entity_a} belongs to the {c_hat} sovereign pact, which treasury currency applies to {entity_a}?",
    ]


# ---------------------------------------------------------------------------
# Recursive 3-Hop Associative REM Sleep Controller (Atomic + Coarsened KL)
# ---------------------------------------------------------------------------
class RecursiveREMSleepWONMController(PromptOnlyWakeMixin, SleepWONMController):
    """
    Extends `SleepWONMController` with:
      - Unlabeled Cycle-1 and Cycle-2 question buffers (zero external answer labels/tags).
      - Blind entropy+margin gated REM discovery at BOTH:
          * Sleep 2 (`discover_rem2_bridges_blind`: `A -> B_hat -> C_hat`)
          * Sleep 3 (`discover_rem3_bridges_blind`: recursive `A -> C_hat -> D_hat`
            chaining its own Sleep-2 consolidated `A -> C` memory with Wake-3 `C -> D`!)
      - Atomic consolidation with exact coarsened top-K + other-mass KL (`coarsened_log_probs`):
        rolls back weights cleanly to pre-sleep woken state on ANY exception and unwraps
        all adapters unconditionally in `finally:`.
    """

    def __init__(self, model: nn.Module, cfg: SleepWONMConfig):
        super().__init__(model, cfg)
        self._c1_unlabeled_questions: list[str] = []
        self._c2_unlabeled_questions: list[str] = []
        self._rem2_accepted_origins: set[str] = set()

    def record_unlabeled_question(self, cycle: int, question: str) -> None:
        buf = self._c1_unlabeled_questions if cycle == 1 else self._c2_unlabeled_questions
        if question not in buf:
            buf.append(question)

    @staticmethod
    def _mean_or_none(xs: list[float]) -> Optional[float]:
        finite = [x for x in xs if math.isfinite(x)]
        return round(float(np.mean(finite)), 4) if finite else None

    @staticmethod
    def _clean_conf(conf: dict[str, Any]) -> dict[str, Any]:
        return {k: conf[k] for k in ("mean_logp", "min_margin", "first_margin", "mean_entropy",
                                     "raw_suffix_ids", "stop_reason") if k in conf}

    @staticmethod
    def _freeze_routes(items, first, second, names, thresholds):
        rows = []
        for (question, subject), h1, h2 in zip(items, first, second, strict=True):
            passed = is_confident_rem_chain(h1, h2, **thresholds)
            rows.append({"q1": question, "subject_a": subject, names[0]: h1["text"],
                         names[1]: h2["text"], "hop1_conf": h1, "hop2_conf": h2, "accepted": passed})
        return [r for r in rows if r["accepted"]], {"rows": rows, "thresholds": thresholds}

    @staticmethod
    def _eligible_recall(probe_rows, chain_by_q, heldout_questions):
        eligible = chain_by_q.keys() - heldout_questions
        hits = {r["q1"] for r in probe_rows if r["q1"] in eligible and r["accepted"] and r["joint_exact"]}
        return {"n_eligible_linked": len(eligible), "n_joint_exact_eligible_accepted": len(hits),
                "joint_exact_eligible_recall": len(hits) / len(eligible) if eligible else None}

    def discover_rem2_bridges_blind(
        self,
        tok,
        min_logp: float = -0.35,
        min_margin: float = 2.5,
        max_entropy: float = 0.85,
        min_hop1_margin: float = 1.0,
        bsz: int = 24,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Sleep-2 Blind REM Discovery (`A -> B_hat -> C_hat`) over all unlabeled Cycle-1 questions."""
        c1_qs = list(self._c1_unlabeled_questions)

        hop1_prompts = [make_qa_prompt(tok, q) for q in c1_qs]
        hop1_confs = generate_with_confidence(self.model, tok, hop1_prompts, max_new_tokens=8, bsz=bsz)

        hop2_prompts = [
            make_qa_prompt(tok, CYCLE2_PROBE_TEMPLATE.format(city=h1["text"] or "Unknown"))
            for h1 in hop1_confs
        ]
        hop2_confs = generate_with_confidence(self.model, tok, hop2_prompts, max_new_tokens=8, bsz=bsz)

        items = []
        for question in c1_qs:
            match = CYCLE1_ORG_PATTERN.match(question.strip())
            subject = match.group(1).strip() if match else question.strip().rstrip("?")
            items.append((question, subject))
        return self._freeze_routes(items, hop1_confs, hop2_confs, ("b_hat", "c_hat"),
                                   dict(min_logp=min_logp, min_margin=min_margin,
                                        max_entropy=max_entropy, min_hop1_margin=min_hop1_margin))

    def score_rem2(self, decisions, audit_ground_truth, heldout_questions=frozenset()):
        chain_by_q = {c["q_ab"]: c for c in audit_ground_truth["chains"]} if audit_ground_truth else {}
        hard_city_qs = {d["q"] for d in audit_ground_truth["c1_hard_city"]} if audit_ground_truth else set()
        code_qs = {d["q"] for d in audit_ground_truth["c1_code"]} if audit_ground_truth else set()
        dist_by_q = {
            d["q"]: d
            for key in ("c1_hard_city", "c1_code")
            for d in (audit_ground_truth or {}).get(key, [])
        }

        accepted = [r for r in decisions["rows"] if r["accepted"]]
        probe_rows: list[dict[str, Any]] = []
        n_joint_exact = n_true_acc = n_true_exact_c = n_hard_false = n_code_false = 0
        stats_true = {"logp": [], "margin": [], "ent": []}
        stats_hard = {"logp": [], "margin": [], "ent": []}
        stats_code = {"logp": [], "margin": [], "ent": []}

        for route in decisions["rows"]:
            q1, h1, h2 = route["q1"], route["hop1_conf"], route["hop2_conf"]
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

            passed = route["accepted"]
            chain = chain_by_q.get(q1)
            dist = dist_by_q.get(q1)
            b_aliases = chain["aliases_ab"] if chain else (dist["aliases"] if dist else [])
            b_exact = exact_alias(h1["text"], b_aliases)
            c_exact = bool(chain and exact_alias(h2["text"], chain["aliases_bc"]))
            joint_exact = b_exact and c_exact
            kind = "linked" if chain else ("hard_city" if q1 in hard_city_qs else ("code" if q1 in code_qs else "unaudited"))
            probe_rows.append(
                {
                    "q1": q1,
                    "kind": kind,
                    "accepted": passed,
                    "b_hat": h1["text"],
                    "c_hat": h2["text"],
                    "b_exact": b_exact,
                    "c_exact": c_exact,
                    "joint_exact": joint_exact,
                    "hop1_confidence": self._clean_conf(h1),
                    "hop2_confidence": self._clean_conf(h2),
                }
            )
            if not passed:
                continue
            n_joint_exact += int(joint_exact)
            if q1 in chain_by_q:
                n_true_acc += 1
                if c_exact:
                    n_true_exact_c += 1
            elif q1 in hard_city_qs:
                n_hard_false += 1
            elif q1 in code_qs:
                n_code_false += 1

        n_chains = sum(r["kind"] == "linked" for r in probe_rows)
        n_hard = sum(r["kind"] == "hard_city" for r in probe_rows)
        n_code = sum(r["kind"] == "code" for r in probe_rows)
        n_dist = n_hard + n_code
        diag = {
            "hop_stage": "rem2_abc",
            "thresholds": decisions["thresholds"],
            "n_probed": len(decisions["rows"]),
            "probe_rows": probe_rows,
            "n_linked_probed": n_chains,
            "n_unlinked_probed": n_dist,
            "n_hard_distractors_probed": n_hard,
            "n_code_probed": n_code,
            "n_accepted": len(accepted),
            "n_true_chains_accepted": n_true_acc,
            "true_chain_recall_pct": round(100.0 * n_true_acc / n_chains, 2) if n_chains else None,
            "n_joint_exact_accepted": n_joint_exact,
            "joint_precision_pct": round(100.0 * n_joint_exact / len(accepted), 2) if (accepted and audit_ground_truth) else None,
            "rem_chain_accuracy_pct": round(100.0 * n_true_exact_c / max(1, len(accepted)), 2) if accepted else 0.0,
            "n_false_chains_accepted": n_hard_false + n_code_false,
            "false_chain_rate_pct": round(100.0 * (n_hard_false + n_code_false) / n_dist, 2) if n_dist else None,
            "hard_city_false_chain_pct": round(100.0 * n_hard_false / n_hard, 2) if n_hard else None,
            "code_false_chain_pct": round(100.0 * n_code_false / n_code, 2) if n_code else None,
            "dist_separation": {
                "true_chains": {
                    "mean_logp": self._mean_or_none(stats_true["logp"]),
                    "mean_margin": self._mean_or_none(stats_true["margin"]),
                    "mean_entropy": self._mean_or_none(stats_true["ent"]),
                },
                "hard_city_distractors": {
                    "mean_logp": self._mean_or_none(stats_hard["logp"]),
                    "mean_margin": self._mean_or_none(stats_hard["margin"]),
                    "mean_entropy": self._mean_or_none(stats_hard["ent"]),
                },
                "code_distractors": {
                    "mean_logp": self._mean_or_none(stats_code["logp"]),
                    "mean_margin": self._mean_or_none(stats_code["margin"]),
                    "mean_entropy": self._mean_or_none(stats_code["ent"]),
                },
            },
            "sample_accepted": [
                {"a": x["subject_a"], "b_hat": x["b_hat"], "c_hat": x["c_hat"], "margin2": round(x["hop2_conf"]["min_margin"], 3)}
                for x in accepted[:5]
            ],
        }
        diag.update(self._eligible_recall(probe_rows, chain_by_q, heldout_questions))
        return diag

    def discover_rem3_bridges_blind(
        self,
        tok,
        min_logp: float = -0.35,
        min_margin: float = 2.5,
        max_entropy: float = 0.85,
        min_hop1_margin: float = 1.0,
        min_hop2_margin: Optional[float] = None,
        bsz: int = 24,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """
        Sleep-3 Recursive Blind REM Discovery (`A -> C_hat -> D_hat`):
          - Probing ONLY unlabeled Cycle-1 questions (`c1_unlabeled_questions`) plus unlabeled
            Cycle-2 org-pact questions (`c2_unlabeled_questions` matching `CYCLE2_PACT_ORG_PATTERN`,
            acting as hard sharp-Hop-A / flat-Hop-B falsification distractors!).
          - Step 1: Recalls `C_hat` directly from the model's OWN consolidated `A -> C` memory
            (zero `B` given!), gated by `min_hop2_margin` (defaults to `min_hop1_margin`).
          - Step 2: Probes `CYCLE3_PROBE_TEMPLATE.format(pact=C_hat)` against newly woken Cycle-3
            `C -> D` slots -> `(D_hat, conf_cd)`.
          - Step 3: Applies the depth-3 unsupervised entropy + margin gate (`min_logp`, `min_margin`,
            `max_entropy`) and logs full per-origin `hop2_confidence`, `hop3_confidence`, and
            `parent_accepted` lineage into `probe_rows`.
        """
        eff_hop2_margin = float(min_hop1_margin if min_hop2_margin is None else min_hop2_margin)
        probe_items: list[tuple[str, str]] = []  # (origin_q, subject_a)
        for q1 in self._c1_unlabeled_questions:
            m1 = CYCLE1_ORG_PATTERN.match(q1.strip())
            subj = m1.group(1).strip() if m1 else q1.strip().rstrip("?")
            probe_items.append((q1, subj))
        for q2 in self._c2_unlabeled_questions:
            m2 = CYCLE2_PACT_ORG_PATTERN.match(q2.strip())
            if m2:
                probe_items.append((q2, m2.group(1).strip()))


        # Step 1: Recall C_hat directly from consolidated A -> C memory
        hop_ac_prompts = [make_qa_prompt(tok, CYCLE2_CONSOLIDATED_PROBE.format(entity_a=subj)) for _, subj in probe_items]
        hop_ac_confs = generate_with_confidence(self.model, tok, hop_ac_prompts, max_new_tokens=8, bsz=bsz)

        # Step 2: Blindly probe Cycle-3 C -> D relation on every recalled C_hat
        hop_cd_prompts = [
            make_qa_prompt(tok, CYCLE3_PROBE_TEMPLATE.format(pact=hac["text"] or "Unknown"))
            for hac in hop_ac_confs
        ]
        hop_cd_confs = generate_with_confidence(self.model, tok, hop_cd_prompts, max_new_tokens=8, bsz=bsz)

        return self._freeze_routes(probe_items, hop_ac_confs, hop_cd_confs, ("c_hat", "d_hat"),
                                   dict(min_logp=min_logp, min_margin=min_margin,
                                        max_entropy=max_entropy, min_hop1_margin=eff_hop2_margin))

    def score_rem3(self, decisions, audit_ground_truth, heldout_questions=frozenset()):
        chain_by_q = {c["q_ab"]: c for c in audit_ground_truth["chains"]} if audit_ground_truth else {}
        hard_city_qs = {d["q"] for d in audit_ground_truth["c1_hard_city"]} if audit_ground_truth else set()
        hard_pact_qs = {d["q"] for d in audit_ground_truth["c2_hard_pact"]} if audit_ground_truth else set()
        code_qs = {d["q"] for d in audit_ground_truth["c1_code"]} if audit_ground_truth else set()
        pact_dist_by_q = {d["q"]: d for d in (audit_ground_truth or {}).get("c2_hard_pact", [])}

        accepted = [r for r in decisions["rows"] if r["accepted"]]
        probe_rows: list[dict[str, Any]] = []
        n_joint_exact = n_true_cons_acc = n_true_held_acc = n_true_exact_d = 0
        n_hard_pact_false = n_hard_city_false = n_code_false = 0
        stats_true_cons = {"logp": [], "margin": [], "ent": []}
        stats_hard_pact = {"logp": [], "margin": [], "ent": []}
        stats_hard_city = {"logp": [], "margin": [], "ent": []}
        stats_code = {"logp": [], "margin": [], "ent": []}

        for route in decisions["rows"]:
            orig_q, subj = route["q1"], route["subject_a"]
            h_ac, h_cd = route["hop1_conf"], route["hop2_conf"]
            chain = chain_by_q.get(orig_q)
            is_heldout = orig_q in heldout_questions
            if chain and not is_heldout:
                stats_true_cons["logp"].append(h_cd["mean_logp"])
                stats_true_cons["margin"].append(h_cd["min_margin"])
                stats_true_cons["ent"].append(h_cd["mean_entropy"])
            elif orig_q in hard_pact_qs:
                stats_hard_pact["logp"].append(h_cd["mean_logp"])
                stats_hard_pact["margin"].append(h_cd["min_margin"])
                stats_hard_pact["ent"].append(h_cd["mean_entropy"])
            elif orig_q in hard_city_qs:
                stats_hard_city["logp"].append(h_cd["mean_logp"])
                stats_hard_city["margin"].append(h_cd["min_margin"])
                stats_hard_city["ent"].append(h_cd["mean_entropy"])
            elif orig_q in code_qs:
                stats_code["logp"].append(h_cd["mean_logp"])
                stats_code["margin"].append(h_cd["min_margin"])
                stats_code["ent"].append(h_cd["mean_entropy"])

            passed = route["accepted"]
            c_aliases = chain["aliases_bc"] if chain else (pact_dist_by_q[orig_q]["aliases"] if orig_q in pact_dist_by_q else [])
            c_exact = exact_alias(h_ac["text"], c_aliases)
            d_exact = bool(chain and exact_alias(h_cd["text"], chain["aliases_cd"]))
            joint_exact = c_exact and d_exact
            kind = (
                "linked"
                if chain
                else (
                    "hard_pact"
                    if orig_q in hard_pact_qs
                    else ("hard_city" if orig_q in hard_city_qs else ("code" if orig_q in code_qs else "unaudited"))
                )
            )
            parent_acc = orig_q in self._rem2_accepted_origins
            probe_rows.append(
                {
                    "q1": orig_q,
                    "subject_a": subj,
                    "kind": kind,
                    "heldout": is_heldout,
                    "parent_accepted": parent_acc,
                    "accepted": passed,
                    "c_hat": h_ac["text"],
                    "d_hat": h_cd["text"],
                    "c_exact": c_exact,
                    "d_exact": d_exact,
                    "joint_exact": joint_exact,
                    "hop2_confidence": self._clean_conf(h_ac),
                    "hop3_confidence": self._clean_conf(h_cd),
                }
            )
            if not passed:
                continue
            n_joint_exact += int(joint_exact)
            if chain:
                if is_heldout:
                    n_true_held_acc += 1
                else:
                    n_true_cons_acc += 1
                if d_exact:
                    n_true_exact_d += 1
            elif orig_q in hard_pact_qs:
                n_hard_pact_false += 1
            elif orig_q in hard_city_qs:
                n_hard_city_false += 1
            elif orig_q in code_qs:
                n_code_false += 1

        n_cons_tot = sum(r["kind"] == "linked" and not r["heldout"] for r in probe_rows)
        n_hard_pact = sum(r["kind"] == "hard_pact" for r in probe_rows)
        n_hard_city = sum(r["kind"] == "hard_city" for r in probe_rows)
        n_code = sum(r["kind"] == "code" for r in probe_rows)
        n_dist = n_hard_pact + n_hard_city + n_code
        n_false_tot = n_hard_pact_false + n_hard_city_false + n_code_false
        diag = {
            "hop_stage": "rem3_acd",
            "thresholds": {("min_hop2_margin" if k == "min_hop1_margin" else k): v
                           for k, v in decisions["thresholds"].items()},
            "n_probed": len(decisions["rows"]),
            "probe_rows": probe_rows,
            "n_consolidated_linked_probed": n_cons_tot,
            "n_unlinked_probed": n_dist,
            "n_hard_pact_probed": n_hard_pact,
            "n_hard_city_probed": n_hard_city,
            "n_code_probed": n_code,
            "n_accepted": len(accepted),
            "n_consolidated_true_accepted": n_true_cons_acc,
            "n_heldout_true_accepted": n_true_held_acc,
            "true_chain_recall_pct": round(100.0 * n_true_cons_acc / n_cons_tot, 2) if n_cons_tot else None,
            "n_joint_exact_accepted": n_joint_exact,
            "joint_precision_pct": round(100.0 * n_joint_exact / len(accepted), 2) if (accepted and audit_ground_truth) else None,
            "rem_chain_accuracy_pct": round(100.0 * n_true_exact_d / max(1, len(accepted)), 2) if accepted else 0.0,
            "n_false_chains_accepted": n_false_tot,
            "false_chain_rate_pct": round(100.0 * n_false_tot / n_dist, 2) if n_dist else None,
            "hard_pact_false_chain_pct": round(100.0 * n_hard_pact_false / n_hard_pact, 2) if n_hard_pact else None,
            "hard_city_false_chain_pct": round(100.0 * n_hard_city_false / n_hard_city, 2) if n_hard_city else None,
            "code_false_chain_pct": round(100.0 * n_code_false / n_code, 2) if n_code else None,
            "dist_separation": {
                "true_consolidated_chains": {
                    "mean_logp": self._mean_or_none(stats_true_cons["logp"]),
                    "mean_margin": self._mean_or_none(stats_true_cons["margin"]),
                    "mean_entropy": self._mean_or_none(stats_true_cons["ent"]),
                },
                "hard_pact_distractors": {
                    "mean_logp": self._mean_or_none(stats_hard_pact["logp"]),
                    "mean_margin": self._mean_or_none(stats_hard_pact["margin"]),
                    "mean_entropy": self._mean_or_none(stats_hard_pact["ent"]),
                },
                "hard_city_distractors": {
                    "mean_logp": self._mean_or_none(stats_hard_city["logp"]),
                    "mean_margin": self._mean_or_none(stats_hard_city["margin"]),
                    "mean_entropy": self._mean_or_none(stats_hard_city["ent"]),
                },
                "code_distractors": {
                    "mean_logp": self._mean_or_none(stats_code["logp"]),
                    "mean_margin": self._mean_or_none(stats_code["margin"]),
                    "mean_entropy": self._mean_or_none(stats_code["ent"]),
                },
            },
            "sample_accepted": [
                {"a": x["subject_a"], "c_hat": x["c_hat"], "d_hat": x["d_hat"], "margin2": round(x["hop2_conf"]["min_margin"], 3)}
                for x in accepted[:5]
            ],
        }
        diag.update(self._eligible_recall(probe_rows, chain_by_q, heldout_questions))
        return diag

    @preserve_sleep_execution_state
    def sleep_recursive_rem_svd_kl(
        self,
        tok,
        wt_bg_ids: torch.Tensor,
        kl_anchors: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]],
        *,
        rem_stage: str = "none",  # "none" (Sleep 1) | "rem2_abc" (Sleep 2) | "rem3_acd" (Sleep 3)
        enable_rem: bool = False,
        match_rem_budget: bool = False,
        target_dream_count: Optional[int] = None,
        heldout_questions: frozenset[str] = frozenset(),
        rem_min_logp: float = -0.35,
        rem_min_margin: float = 2.5,
        rem_max_entropy: float = 0.85,
        rem_min_hop1_margin: float = 1.0,
        rem3_min_logp: Optional[float] = None,
        rem3_min_margin: Optional[float] = None,
        rem3_max_entropy: Optional[float] = None,
        rem3_min_hop2_margin: Optional[float] = None,
        rem_repeat: int = 2,
        seed: int = 42,
        bsz_bg: int = 2,
        audit_ground_truth: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """
        Atomic NREM / Associative REM Sleep Consolidation with exact coarsened other-mass KL:
          - Rolls back woken `W_down` weights cleanly on ANY exception (`try/except/else/finally`),
            including failures during merge and calibration.
          - Budget-matches `nrem_sleep_only` (`match_rem_budget=True`) to the exact REM dream row
            count by substituting shuffled NREM repeats.
        """
        if self.cfg.sleep_epochs < 1:
            raise ValueError("Recursive Sleep requires at least one training epoch")
        t0 = time.time()
        cycle_idx = len(self.sleep_events) + 1
        was_training = self.model.training
        rng = random.Random(seed + 1000 * cycle_idx)
        eos = tok.eos_token or ""

        # 1. Standard NREM self-dreaming on unlabeled current + past prompts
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
                y_clean = re.split(r"[\r\n]", y_str.lstrip(), maxsplit=1)[0].strip()
                if has_thinking_tag(y_str) or not y_clean:
                    continue
                p_ids = list(tok(p_str, add_special_tokens=False).input_ids)
                t_ids = list(tok(y_clean + eos, add_special_tokens=False).input_ids)
                if not t_ids:
                    continue
                inp = torch.tensor([p_ids + t_ids], dtype=torch.long)
                lbl = inp.clone()
                lbl[:, : len(p_ids)] = -100
                dream_pairs.append((inp, lbl))
                n_nrem_dreams += 1

        # 2. Blind REM Self-Chaining (Sleep 2: A->B->C, Sleep 3: recursive A->C->D)
        rem_diag: Optional[dict[str, Any]] = None
        n_rem_dreams = 0
        n_nrem_repeats = 0
        rem_rows: list[tuple[str, torch.Tensor, torch.Tensor]] = []
        if rem_stage in ("rem2_abc", "rem3_acd") and enable_rem:
            if rem_stage == "rem2_abc":
                accepted_bridges, decisions = self.discover_rem2_bridges_blind(
                    tok,
                    min_logp=rem_min_logp,
                    min_margin=rem_min_margin,
                    max_entropy=rem_max_entropy,
                    min_hop1_margin=rem_min_hop1_margin,
                    bsz=getattr(self, "probe_batch", 24),
                )
            else:
                eff_rem3_logp = rem_min_logp if rem3_min_logp is None else rem3_min_logp
                eff_rem3_margin = rem_min_margin if rem3_min_margin is None else rem3_min_margin
                eff_rem3_ent = rem_max_entropy if rem3_max_entropy is None else rem3_max_entropy
                eff_rem3_h2_margin = rem_min_hop1_margin if rem3_min_hop2_margin is None else rem3_min_hop2_margin
                accepted_bridges, decisions = self.discover_rem3_bridges_blind(
                    tok,
                    min_logp=eff_rem3_logp,
                    min_margin=eff_rem3_margin,
                    max_entropy=eff_rem3_ent,
                    min_hop1_margin=rem_min_hop1_margin,
                    min_hop2_margin=eff_rem3_h2_margin,
                    bsz=getattr(self, "probe_batch", 24),
                )

            for _rep in range(max(1, rem_repeat)):
                for br in accepted_bridges:
                    if br["q1"] in heldout_questions:
                        continue
                    if rem_stage == "rem2_abc":
                        rem_qs = synthesize_rem_bridge_prompts(br["subject_a"], br["b_hat"])
                        target_ans = br["c_hat"]
                    else:
                        rem_qs = synthesize_rem3_bridge_prompts(br["subject_a"], br["c_hat"])
                        target_ans = br["d_hat"]
                    for rq in rem_qs:
                        p_str = make_qa_prompt(tok, rq)
                        p_ids = list(tok(p_str, add_special_tokens=False).input_ids)
                        t_ids = list(tok(target_ans + eos, add_special_tokens=False).input_ids)
                        if not t_ids:
                            continue
                        inp = torch.tensor([p_ids + t_ids], dtype=torch.long)
                        lbl = inp.clone()
                        lbl[:, : len(p_ids)] = -100
                        rem_rows.append((br["q1"], inp, lbl))

            dream_pairs.extend((inp, lbl) for _, inp, lbl in rem_rows)
            n_rem_dreams = len(rem_rows)

        if match_rem_budget:
            if target_dream_count is None or target_dream_count < 0 or enable_rem:
                raise ValueError("NREM matching requires a realized REM arm dream count")
            if target_dream_count and not dream_pairs:
                raise RuntimeError("Cannot match a nonempty REM budget with no NREM recall")
            rng.shuffle(dream_pairs)
            pool = dream_pairs
            n_nrem_repeats = max(0, target_dream_count - len(pool))
            dream_pairs = [pool[i % len(pool)] for i in range(target_dream_count)]

        # 3. Backup woken sparse W_down columns for exact atomic rollback on ANY exception!
        for p in self.model.parameters():
            p.requires_grad_(False)

        wake_backup: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        svd_inits: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        svd_energies: list[float] = []
        with torch.no_grad():
            for li, layer in enumerate(self.layers):
                _, _, down_m = get_mlp_projections(layer)
                w0_cpu = self._cycle_start_down_cpu[li]
                touched = sorted(self._cycle_touched_cols[li])
                if touched:
                    cols_t = torch.tensor(touched, dtype=torch.long)
                    cols_dev = cols_t.to(self.device)
                    cur_cols = down_m.weight.data[:, cols_dev]
                    wake_backup[li] = (cols_t, cur_cols.detach().cpu().clone())
                    delta_cols = cur_cols.float() - w0_cpu[:, cols_t].to(device=self.device, dtype=torch.float32)
                    r_eff = min(self.cfg.sleep_rank, delta_cols.shape[0], delta_cols.shape[1])
                    if r_eff > 0 and float(delta_cols.pow(2).sum().item()) > 1e-12:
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
        def _restore_wake() -> None:
            for li, (cols_t, vals_cpu) in wake_backup.items():
                self.down_mods[li].weight.data.index_copy_(
                    1, cols_t.to(self.device), vals_cpu.to(device=self.device, dtype=self.down_mods[li].weight.dtype)
                )

        wrapped_records: list[tuple[nn.Module, str, _LowRankLinearAdapter]] = []
        trainable_params: list[nn.Parameter] = []
        torch.manual_seed(seed + 1000 * cycle_idx)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed + 1000 * cycle_idx)

        dream_loss_first: Optional[float] = None
        dream_loss_last = 0.0
        kl_loss_last = 0.0
        n_opt_steps = 0

        down_ids = {id(mod) for mod in self.down_mods}
        other_backups = []
        commit_started = False
        try:
            with torch.no_grad():
                for li, layer in enumerate(self.layers):
                    mlp = getattr(layer, "mlp", None) or getattr(layer, "feed_forward", None)
                    gate_m, up_m, down_m = get_mlp_projections(layer)
                    down_m.weight.data.copy_(self._cycle_start_down_cpu[li].to(device=self.device, dtype=down_m.weight.dtype))
                    init_B, init_A = svd_inits.get(li, (None, None))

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
            svd_inits.clear()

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
                            stu_logp = coarsened_log_probs(stu_logits, anc_idx.to(self.device), has_other)
                            kl_val = F.kl_div(stu_logp, anc_lp.to(self.device), log_target=True, reduction="none").sum(-1).mean()
                            kv = float(kl_val.item())
                            if not math.isfinite(kv):
                                raise FloatingPointError("Nonfinite coarsened anchor KL")
                            (self.cfg.lambda_kl * kl_val).backward()
                            kl_loss_last = kv

                        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0, error_if_nonfinite=True)
                        opt.step()
                        n_opt_steps += 1
                del opt

            if not n_opt_steps:
                raise RuntimeError("Sleep completed zero optimizer updates")
            for p in trainable_params:
                if not bool(torch.isfinite(p).all().item()):
                    raise FloatingPointError("Nonfinite adapter parameter pre-commit")
            with torch.no_grad():
                for ad in (ad for _, _, ad in wrapped_records if id(ad.base) not in down_ids):
                    other_backups.append((ad.base, ad.base.weight.detach().to("cpu", copy=True)))
                commit_started = True
                for _, _, ad in wrapped_records:
                    for weight, factor in zip(ad.base.weight.split(256), ad.lora_B.split(256), strict=True):
                        merged = (weight.float() + factor @ ad.lora_A).to(weight.dtype)
                        if not torch.isfinite(merged).all():
                            raise FloatingPointError("Nonfinite merged Sleep weights")
                        weight.copy_(merged)
                for mlp, attr, ad in wrapped_records:
                    setattr(mlp, attr, ad.base)
                new_bg = measure_bg_energy(self.model, wt_bg_ids, bsz=bsz_bg)
                next_cycle_down = snapshot_down_weights_cpu(self.down_mods)
            if not torch.isfinite(new_bg).all():
                raise FloatingPointError("Nonfinite Sleep calibration")
            with publication_guard(self):
                self.set_background_energy(new_bg)
                self.usage_count.zero_()
                self.stream_e2_sum.zero_()
                self.cycle_seen = 0
                self._cycle_start_down_cpu = next_cycle_down
                self._cycle_touched_cols = [set() for _ in range(self.n_layers)]
                self._past_prompts.extend(self._cycle_prompts)
                self._cycle_prompts.clear()

                if rem_stage in ("rem2_abc", "rem3_acd") and enable_rem:
                    scorer = self.score_rem2 if rem_stage == "rem2_abc" else self.score_rem3
                    rem_diag = scorer(decisions, audit_ground_truth, heldout_questions)
                    if rem_stage == "rem2_abc":
                        self._rem2_accepted_origins = {r["q1"] for r in accepted_bridges}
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

                ev = {
                    "cycle": cycle_idx,
                    "rem_stage": rem_stage,
                    "kind": f"{rem_stage}_svd_kl" if (enable_rem and rem_stage != "none") else "nrem_svd_kl",
                    "n_nrem_dreams": len(dream_pairs) - n_rem_dreams,
                    "n_nrem_generated": n_nrem_dreams,
                    "n_nrem_repeats": n_nrem_repeats,
                    "n_rem_dreams": n_rem_dreams,
                    "n_total_dreams": len(dream_pairs),
                    "prompt_buffer_bytes": sum(len(p.encode("utf-8")) for p in (
                        *self._past_prompts, *self._c1_unlabeled_questions, *self._c2_unlabeled_questions,
                    )),
                    "dream_input_tokens_per_epoch": sum(inp.numel() for inp, _ in dream_pairs),
                    "n_opt_steps": n_opt_steps,
                    "mean_svd_energy_retained": round(float(np.mean(svd_energies)), 4) if svd_energies else 0.0,
                    "dream_loss_first": round(dream_loss_first, 4) if dream_loss_first is not None else 0.0,
                    "dream_loss_last": round(dream_loss_last, 4),
                    "kl_anchor_last": round(kl_loss_last, 5),
                    "rem_audit": rem_diag,
                    "sleep_sec": round(time.time() - t0, 2),
                }
                self.sleep_events.append(ev)
        except BaseException:
            with torch.no_grad():
                if commit_started:
                    for mod, backup in other_backups:
                        mod.weight.copy_(backup)
                    for mod, backup in zip(self.down_mods, self._cycle_start_down_cpu, strict=True):
                        mod.weight.copy_(backup)
                _restore_wake()
            raise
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

        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return ev


# ---------------------------------------------------------------------------
# Full 3-Hop Evaluation Suite (A->B, B->C, C->D, Direct A->C, Direct A->D,
# Unseen Paraphrase A->D, Strict 'Answer:' CoT A->D, Distractors, MMLU, KL)
# ---------------------------------------------------------------------------
def eval_rem_3hop(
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
    raw = [{"q1": c["q_ab"], "org": c["org"], "heldout": c["q_ab"] in heldout_questions}
           for c in chains]
    def evaluate(form, key, alias_key, limit, *, cot=False, atomic=False):
        render = make_cot_qa_prompt if cot else make_qa_prompt
        prompts = [render(tok, c[key]) for c in chains]
        generations = decode_answer_rows(model, tok, prompts, limit, eval_bsz)
        ems, conts, f1s, samples = [], [], [], []
        for c, row, prompt, generation in zip(chains, raw, prompts, generations, strict=True):
            pred = generation["raw_generation"]
            answer = extract_final_cot_answer(pred) if cot else pred.strip()
            aliases = c[alias_key]
            f1, token_em = token_f1(answer, aliases)
            strict = exact_alias(answer, aliases)
            ems.append(token_em if atomic else strict)
            f1s.append(f1)
            conts.append(contains_answer(answer, aliases))
            row[form] = {**generation, "prompt": prompt, "scored_answer": answer,
                         "gold_aliases": aliases, "exact_match": strict, "token_em": bool(token_em)}
            if len(samples) < 5:
                samples.append({"org": c["org"], "gold_d": c["curr"], "extracted": answer, "raw": pred}
                               if cot else {"org": c["org"], "gold": aliases[0], "pred": pred.strip()})
        return ems, conts, f1s, samples

    atomic_scores = {}
    for edge in ("ab", "bc", "cd"):
        ems, _, f1s, _ = evaluate(edge, "q_" + edge, "aliases_" + edge, 20, atomic=True)
        atomic_scores[edge + "_em"] = round(100 * float(np.mean(ems)), 2)
        atomic_scores[edge + "_f1"] = round(100 * float(np.mean(f1s)), 2)
    ac_ems, ac_cont, ac_f1s, samp_ac = evaluate("ac_direct", "q_ac", "aliases_ac", 16)
    acp_ems, acp_cont, _, _ = evaluate("ac_paraphrase", "q_ac_para", "aliases_ac", 16)
    ad_ems, ad_cont, ad_f1s, samp_ad = evaluate("ad_direct", "q_ad", "aliases_ad", 16)
    adp_ems, adp_cont, adp_f1s, samp_adp = evaluate("ad_paraphrase", "q_ad_para", "aliases_ad", 16)
    cot_ems, cot_cont, cot_f1s, samp_cot = evaluate("ad_cot", "q_ad", "aliases_ad", 96, cot=True)

    c1_dist_f1 = eval_qa_list(model, tok, ds["c1_distractors"], q_key="q", bsz=eval_bsz)["f1"]
    c2_dist_f1 = eval_qa_list(model, tok, ds["c2_distractors"], q_key="q", bsz=eval_bsz)["f1"]
    c3_dist_f1 = eval_qa_list(model, tok, ds["c3_distractors"], q_key="q", bsz=eval_bsz)["f1"]

    mmlu_acc = eval_mmlu(model, tok, mmlu_items, bsz=8) if mmlu_items else 0.0
    wt_ppl, wt_kl = eval_wt_ppl_and_kl(model, wt_val_ids, base_lp_cache, bsz=2)

    held = [i for i, c in enumerate(chains) if c["q_ab"] in heldout_questions]
    reinf = [i for i, c in enumerate(chains) if c["q_ab"] not in heldout_questions]
    groups = {
        f"all_{len(chains)}": list(range(len(chains))),
        f"rem_consolidated_{len(reinf)}": reinf,
        f"rem_heldout_{len(held)}": held,
    }
    metrics = {
        "ac_direct_em": ac_ems,
        "ac_para_direct_em": acp_ems,
        "ad_direct_em": ad_ems,
        "ad_para_direct_em": adp_ems,
        "ad_cot_strict_em": cot_ems,
    }
    split_scores = {
        name: {
            "n": len(indices),
            **{
                key: round(100.0 * sum(scores[i] for i in indices) / len(indices), 2) if indices else None
                for key, scores in metrics.items()
            },
        }
        for name, indices in groups.items()
    }

    return {
        "em_by_rem_split": split_scores,
        **{key: split_scores[f"all_{len(chains)}"][key] for key in metrics},
        **atomic_scores,
        "raw_generations": raw,
        "ac_direct_pct": round(100.0 * float(np.mean(ac_cont)), 2),
        "ac_direct_f1": round(100.0 * float(np.mean(ac_f1s)), 2),
        "ac_para_direct_pct": round(100.0 * float(np.mean(acp_cont)), 2),
        "ad_direct_pct": round(100.0 * float(np.mean(ad_cont)), 2),
        "ad_direct_f1": round(100.0 * float(np.mean(ad_f1s)), 2),
        "ad_para_direct_pct": round(100.0 * float(np.mean(adp_cont)), 2),
        "ad_para_direct_f1": round(100.0 * float(np.mean(adp_f1s)), 2),
        "ad_cot_pct": round(100.0 * float(np.mean(cot_cont)), 2),
        "ad_cot_f1": round(100.0 * float(np.mean(cot_f1s)), 2),
        "c1_dist_f1": c1_dist_f1,
        "c2_dist_f1": c2_dist_f1,
        "c3_dist_f1": c3_dist_f1,
        "mmlu_285_pct": mmlu_acc,
        "wt_ppl": wt_ppl,
        "wt_kl": wt_kl,
        "sample_ac_direct": samp_ac,
        "sample_ad_direct": samp_ad,
        "sample_ad_para": samp_adp,
        "sample_ad_cot": samp_cot,
    }


# ---------------------------------------------------------------------------
# Fast CPU Self-Test (--self-test): 5/5 Invariants
# ---------------------------------------------------------------------------
def self_test_rem_3hop() -> int:
    t0 = time.perf_counter()
    print("=== WONM v2 Moonshot Self-Test: Recursive 3-Hop, 3-Cycle Associative REM Sleep ===")

    # 1. Zero Contamination, Complete Entity Disjointness & Prompt Disjointness
    ds = build_rem_3hop_dataset()
    chains = ds["chains"]
    assert len(chains) == 30
    assert len(ds["c1_hard_city"]) == 25 and len(ds["c1_code"]) == 25
    assert len(ds["c2_hard_pact"]) == 25 and len(ds["c2_code"]) == 25
    assert len(ds["c3_distractors"]) == 50

    orgs = {c["org"] for c in chains}
    cities = {c["city"] for c in chains}
    pacts = {c["pact"] for c in chains}
    currs = {c["curr"] for c in chains}
    hard_orgs_c1 = {d["org"] for d in ds["c1_hard_city"]}
    hard_cities = {d["a"] for d in ds["c1_hard_city"]}
    hard_orgs_c2 = {d["org"] for d in ds["c2_hard_pact"]}
    hard_pacts = {d["a"] for d in ds["c2_hard_pact"]}

    assert len(orgs) == len(cities) == len(pacts) == len(currs) == 30
    assert orgs.isdisjoint(hard_orgs_c1) and orgs.isdisjoint(hard_orgs_c2) and hard_orgs_c1.isdisjoint(hard_orgs_c2)
    assert cities.isdisjoint(hard_cities) and pacts.isdisjoint(hard_pacts)
    assert currs.isdisjoint(orgs | cities | pacts | hard_cities | hard_pacts)
    assert all(len(c["city"].split()) == 1 and len(c["pact"].split()) == 1 and len(c["curr"].split()) == 1 for c in chains)

    # Zero overlap between unseen eval prompts and REM bridge templates
    for c in chains:
        rem2_qs = set(synthesize_rem_bridge_prompts(c["org"], c["city"]))
        rem3_qs = set(synthesize_rem3_bridge_prompts(c["org"], c["pact"]))
        eval_qs = {c["q_ac"], c["q_ac_para"], c["q_ad"], c["q_ad_para"]}
        assert eval_qs.isdisjoint(rem2_qs) and eval_qs.isdisjoint(rem3_qs)

    # 100% label-blind Wake schedules across all 3 cycles
    for hop in ("ab", "bc", "cd"):
        qs, views = wake_schedule_3hop(ds, hop, seed=42)
        assert len(qs) == 80 and len(views) == 160
        assert all(set(v.keys()) == {"q", "a"} for v in views)
    print("  [PASS 1/5] Zero-contamination 3-hop dataset (30 chains + 150 distractors) & label-blind Wake verified")

    # 2. Positive & Monotone Entropy + Exact Alias + Fail-Closed CoT
    vocab = 32

    class _EntStubTok:
        eos_token = "</s>"
        eos_token_id = 1
        pad_token_id = 0
        padding_side = "right"
        chat_template = None

        def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
            return [2 + (ord(ch) % (vocab - 4)) for ch in s[:24]] or [2]

        def decode(self, ids, skip_special_tokens: bool = True) -> str:
            return "".join(chr(97 + (int(i) % 26)) for i in ids if not skip_special_tokens or int(i) > 1)

        def __call__(self, text, return_tensors=None, padding=False, truncation=False, max_length=64, add_special_tokens=False):
            if isinstance(text, str):
                ids = self.encode(text)[:max_length]
                return {"input_ids": torch.tensor([ids], dtype=torch.long)} if return_tensors == "pt" else types.SimpleNamespace(input_ids=ids)
            seqs = [self.encode(t)[:max_length] for t in text]
            ml = max(len(s) for s in seqs)
            pad = [[0] * (ml - len(s)) + s for s in seqs]
            msk = [[0] * (ml - len(s)) + [1] * len(s) for s in seqs]
            return {"input_ids": torch.tensor(pad, dtype=torch.long), "attention_mask": torch.tensor(msk, dtype=torch.long)}

    class _EntOracleLM(nn.Module):
        def __init__(self, row_logits: torch.Tensor):
            super().__init__()
            self.stub = nn.Parameter(torch.zeros(()))
            self.register_buffer("row_logits", row_logits)

        def forward(self, input_ids: torch.Tensor, attention_mask=None, use_cache: bool = False):
            b, t = input_ids.shape
            out = torch.zeros((b, t, self.row_logits.shape[-1]), dtype=torch.float32)
            out[:, -1, :] = self.row_logits[:b]
            return types.SimpleNamespace(logits=out)

    sharp = torch.full((vocab,), -6.0)
    sharp[6] = 4.0
    mod_l = torch.full((vocab,), -1.5)
    mod_l[6], mod_l[7] = 1.0, 0.5
    unif = torch.zeros((vocab,))
    unif[6] = 1e-4
    confs = generate_with_confidence(_EntOracleLM(torch.stack([sharp, mod_l, unif])), _EntStubTok(), ["a", "b", "c"], max_new_tokens=1, bsz=3)
    h_s, h_m, h_u = [c["mean_entropy"] for c in confs]
    assert 0.0 < h_s < h_m < h_u and abs(h_u - math.log(vocab)) < 1e-3
    assert extract_final_cot_answer("Kestrel Bio uses Krona.") == ""
    assert extract_final_cot_answer("Kestrel -> Kyoto -> Cobalt -> Krona.\nAnswer: Krona") == "Krona"
    assert exact_alias("Krona.", ["Krona"]) and not exact_alias("Not Krona", ["Krona"])
    print(f"  [PASS 2/5] Positive monotone entropy ({h_s:.4f} < {h_m:.4f} < {h_u:.4f}), strict CoT & exact alias verified")

    # 3. Synthetic Oracle Falsification on BOTH Sleep 2 (A->B->C) and Sleep 3 (A->C->D)
    heldout_10 = frozenset(c["q_ab"] for c in chains[:10])
    ans_map: dict[str, tuple[str, float, float, float]] = {}
    for c in chains:
        ans_map[c["q_ab"]] = (c["city"], -0.02, 6.0, 0.03)
        ans_map[CYCLE2_PROBE_TEMPLATE.format(city=c["city"])] = (c["pact"], -0.02, 6.5, 0.03)
        # Only rem_consolidated_20 have consolidated A->C memory at Sleep 3!
        if c["q_ab"] not in heldout_10:
            ans_map[CYCLE2_CONSOLIDATED_PROBE.format(entity_a=c["org"])] = (c["pact"], -0.03, 5.5, 0.04)
        ans_map[CYCLE3_PROBE_TEMPLATE.format(pact=c["pact"])] = (c["curr"], -0.02, 6.2, 0.03)
    for d in ds["c1_hard_city"]:
        ans_map[d["q"]] = (d["a"], -0.02, 5.5, 0.04)
    for d in ds["c2_hard_pact"]:
        ans_map[d["q"]] = (d["a"], -0.02, 5.5, 0.04)
    for d in ds["c1_code"]:
        ans_map[d["q"]] = (d["a"], -0.02, 5.5, 0.04)

    class _MiniTinyLayer(nn.Module):
        def __init__(self, d: int = 16, d_ff: int = 48):
            super().__init__()
            self.mlp = nn.Module()
            self.mlp.gate_proj = nn.Linear(d, d_ff, bias=False)
            self.mlp.up_proj = nn.Linear(d, d_ff, bias=False)
            self.mlp.down_proj = nn.Linear(d_ff, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.mlp.down_proj(F.silu(self.mlp.gate_proj(x)) * self.mlp.up_proj(x))

    class _MiniLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(vocab, 16)
            self.model.layers = nn.ModuleList([_MiniTinyLayer(16, 48) for _ in range(2)])
            self.lm_head = nn.Linear(16, vocab, bias=False)

        def forward(self, input_ids: torch.Tensor, attention_mask=None, labels=None, use_cache: bool = False):
            h = self.model.embed_tokens(input_ids)
            for l in self.model.layers:
                h = l(h)
            logits = self.lm_head(h)
            loss = None
            if labels is not None:
                loss = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1), ignore_index=-100)
            return types.SimpleNamespace(logits=logits, loss=loss)

        @torch.no_grad()
        def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 4, **_kw) -> torch.Tensor:
            cur = input_ids
            for _ in range(min(3, max_new_tokens)):
                nxt = self.forward(cur).logits[:, -1, :].argmax(dim=-1, keepdim=True)
                cur = torch.cat([cur, nxt], dim=1)
            return cur

    stub_tok = _EntStubTok()
    stub_lm = _MiniLM()
    cfg_stub = SleepWONMConfig(mode="v2_sleep_svd_kl", top_k=6, steps_per_example=2, sleep_rank=4, sleep_epochs=1, sleep_bsz=2)
    ctrl_o = RecursiveREMSleepWONMController(stub_lm, cfg_stub)
    for q1 in [c["q_ab"] for c in chains] + [d["q"] for d in ds["c1_distractors"]]:
        ctrl_o.record_unlabeled_question(1, q1)
    for q2 in [c["q_bc"] for c in chains] + [d["q"] for d in ds["c2_distractors"]]:
        ctrl_o.record_unlabeled_question(2, q2)

    orig_gwc = globals()["generate_with_confidence"]

    def _oracle_gwc(_m, _tok, prompts, max_new_tokens=8, bsz=24):
        out = []
        for p in prompts:
            # Extract user question from fallback prompt `Question: <q>\nAnswer:`
            q = p.replace("Question:", "").split("\nAnswer:")[0].strip()
            if q in ans_map:
                txt, lp, mg, ent = ans_map[q]
            else:
                txt, lp, mg, ent = ("Noise", -1.4, 0.35, 2.4)
            out.append({"text": txt, "mean_logp": lp, "min_margin": mg, "first_margin": mg, "mean_entropy": ent})
        return out

    def audited(depth, tok, audit_ground_truth=None, heldout_questions=frozenset(), **kwargs):
        discover = getattr(ctrl_o, f"discover_rem{depth}_bridges_blind")
        accepted, frozen = discover(tok, **kwargs)
        return accepted, getattr(ctrl_o, f"score_rem{depth}")(frozen, audit_ground_truth, heldout_questions)

    globals()["generate_with_confidence"] = _oracle_gwc
    try:
        acc2, diag2 = audited(2, stub_tok, audit_ground_truth=ds)
        assert not ctrl_o._rem2_accepted_origins
        ctrl_o._rem2_accepted_origins = {r["q1"] for r in acc2}
        acc3, diag3 = audited(3, stub_tok, audit_ground_truth=ds, heldout_questions=heldout_10)
        changed_labels = {
            **ds, "chains": [
                {**c, "aliases_bc": ["different pact"], "aliases_cd": ["different currency"]}
                for c in chains
            ],
        }
        acc2_changed, _ = audited(2, stub_tok, audit_ground_truth=changed_labels)
        acc3_changed, _ = audited(3,
            stub_tok, audit_ground_truth=changed_labels, heldout_questions=heldout_10,
        )
        assert acc2 == acc2_changed and acc3 == acc3_changed
    finally:
        globals()["generate_with_confidence"] = orig_gwc

    assert diag2["true_chain_recall_pct"] == 100.0 and diag2["false_chain_rate_pct"] == 0.0 and len(acc2) == 30
    assert diag3["true_chain_recall_pct"] == 100.0 and diag3["false_chain_rate_pct"] == 0.0 and len(acc3) == 20
    assert diag3["hard_pact_false_chain_pct"] == 0.0 and diag3["hard_city_false_chain_pct"] == 0.0 and diag3["code_false_chain_pct"] == 0.0
    # Verify per-origin confidence & parent_accepted lineage logging at Sleep 2 and Sleep 3
    assert all("hop1_confidence" in r and "hop2_confidence" in r for r in diag2["probe_rows"])
    assert all(
        "hop2_confidence" in r and "hop3_confidence" in r and "parent_accepted" in r
        for r in diag3["probe_rows"]
    )
    assert sum(1 for r in diag3["probe_rows"] if r["parent_accepted"]) == 30
    assert all(not r["parent_accepted"] for r in diag3["probe_rows"] if r["kind"] != "linked")

    # Theorem 5 depth-specific Sleep-3 tightening check: reject medium-confidence distractor (margin=4.46, ent=0.48)
    hc0 = ds["c1_hard_city"][0]
    probe_ac_hc0 = CYCLE2_CONSOLIDATED_PROBE.format(entity_a=hc0["org"])
    probe_cd_hc0 = CYCLE3_PROBE_TEMPLATE.format(pact="FakePact")
    ans_map_leaky = dict(ans_map)
    ans_map_leaky[probe_ac_hc0] = ("FakePact", -0.18, 1.8, 0.35)
    ans_map_leaky[probe_cd_hc0] = ("FakeCurr", -0.14, 4.46, 0.48)

    def _oracle_leaky(_m, _tok, prompts, max_new_tokens=8, bsz=24):
        out = []
        for p in prompts:
            q = p.replace("Question:", "").split("\nAnswer:")[0].strip()
            txt, lp, mg, ent = ans_map_leaky.get(q, ("Noise", -1.4, 0.35, 2.4))
            out.append({"text": txt, "mean_logp": lp, "min_margin": mg, "first_margin": mg, "mean_entropy": ent})
        return out

    globals()["generate_with_confidence"] = _oracle_leaky
    try:
        _a_loose, d_loose = audited(3,
            stub_tok, min_logp=-0.35, min_margin=2.5, max_entropy=0.85, min_hop2_margin=1.0,
            audit_ground_truth=ds, heldout_questions=heldout_10,
        )
        _a_tight, d_tight = audited(3,
            stub_tok, min_logp=-0.20, min_margin=5.5, max_entropy=0.25, min_hop2_margin=3.0,
            audit_ground_truth=ds, heldout_questions=heldout_10,
        )
    finally:
        globals()["generate_with_confidence"] = orig_gwc
    assert d_loose["n_false_chains_accepted"] == 1
    assert d_tight["n_false_chains_accepted"] == 0 and d_tight["true_chain_recall_pct"] == 100.0
    print(
        f"  [PASS 3/5] Blind Sleep-2 (recall={diag2['true_chain_recall_pct']}%, false={diag2['false_chain_rate_pct']}%) "
        f"& Recursive Sleep-3 (recall={diag3['true_chain_recall_pct']}%, parent_accepted=30, "
        f"Thm5 tighten false {d_loose['n_false_chains_accepted']}->{d_tight['n_false_chains_accepted']}) verified"
    )

    # 4. Atomic Rollback Under Mid-Step Optimizer Fault Injection
    torch.manual_seed(42)
    wt_bg = torch.randint(2, vocab - 2, (4, 12))
    wt_val = torch.randint(2, vocab - 2, (4, 12))
    init_bg = measure_bg_energy(stub_lm, wt_bg, bsz=2)
    kl_anc = cache_topk_anchor_logprobs(stub_lm, wt_bg, top_k_vocab=8)
    ctrl_f = RecursiveREMSleepWONMController(stub_lm, cfg_stub)
    ctrl_f.set_background_energy(init_bg)
    for i in range(4):
        inp_i, lbl_i, _ = encode_qa_pair(stub_tok, f"In which city is Org{i} headquartered?", f"City{i}", torch.device("cpu"))
        ctrl_f.learn_example(inp_i, lbl_i, prompt_start=0, prompt_text=make_qa_prompt(stub_tok, f"In which city is Org{i} headquartered?"))

    pre_fault = snapshot_state(stub_lm)
    orig_step = torch.optim.AdamW.step
    n_calls = 0

    def _fail_step(opt, *a, **kw):
        nonlocal n_calls
        n_calls += 1
        if n_calls == 2:
            raise RuntimeError("injected REM-3 Sleep fault")
        return orig_step(opt, *a, **kw)

    torch.optim.AdamW.step = _fail_step
    try:
        try:
            ctrl_f.sleep_recursive_rem_svd_kl(stub_tok, wt_bg, kl_anc, rem_stage="none", enable_rem=False)
        except RuntimeError as exc:
            assert str(exc) == "injected REM-3 Sleep fault"
        else:
            raise AssertionError("Expected injected fault")
    finally:
        torch.optim.AdamW.step = orig_step
    assert n_calls == 2 and not ctrl_f.sleep_events
    assert all(torch.equal(pre_fault[k], v) for k, v in stub_lm.state_dict().items())
    assert not any(isinstance(m, _LowRankLinearAdapter) for m in stub_lm.modules())
    measure = globals()["measure_bg_energy"]

    def fail_calibration(*args, **kwargs):
        raise RuntimeError("injected post-merge calibration failure")

    globals()["measure_bg_energy"] = fail_calibration
    try:
        ctrl_f.sleep_recursive_rem_svd_kl(stub_tok, wt_bg, kl_anc)
    except RuntimeError as exc:
        assert str(exc) == "injected post-merge calibration failure"
    else:
        raise AssertionError("Expected calibration fault")
    finally:
        globals()["measure_bg_energy"] = measure
    assert not ctrl_f.sleep_events
    assert all(torch.equal(pre_fault[k], v) for k, v in stub_lm.state_dict().items())
    assert not any(isinstance(m, _LowRankLinearAdapter) for m in stub_lm.modules())
    print("  [PASS 4/5] Bitwise Sleep rollback after optimizer and post-merge calibration faults")

    # 5. End-to-End 3-Cycle CPU Smoke + Bitwise Restore + JSON Round-Trip
    snap = snapshot_state(stub_lm)
    base_lp = cache_base_wt_logprobs(stub_lm, wt_val, kl_chunks=4, bsz=2)
    mini_ds = {
        "chains": chains[:3],
        "c1_hard_city": ds["c1_hard_city"][:1],
        "c1_code": ds["c1_code"][:1],
        "c1_distractors": ds["c1_hard_city"][:1] + ds["c1_code"][:1],
        "c2_hard_pact": ds["c2_hard_pact"][:1],
        "c2_code": ds["c2_code"][:1],
        "c2_distractors": ds["c2_hard_pact"][:1] + ds["c2_code"][:1],
        "c3_distractors": ds["c3_distractors"][:2],
    }
    mini_held = frozenset({chains[0]["q_ab"]})
    out_smoke: dict[str, Any] = {}
    smoke_budgets = {}
    for arm in ("v1_wonm_no_sleep", "rem_sleep_wonm", "nrem_sleep_only"):
        restore_state(stub_lm, snap)
        ctrl = RecursiveREMSleepWONMController(stub_lm, cfg_stub)
        ctrl.set_background_energy(init_bg)
        for hop, cyc_id, stg in (("ab", 1, "none"), ("bc", 2, "rem2_abc"), ("cd", 3, "rem3_acd")):
            qs, views = wake_schedule_3hop(mini_ds, hop, seed=42 + cyc_id)
            for v in views[:4]:
                inp_v, lbl_v, _ = encode_qa_pair(stub_tok, v["q"], v["a"], torch.device("cpu"))
                ctrl.learn_example(inp_v, lbl_v, prompt_start=0, prompt_text=make_qa_prompt(stub_tok, v["q"]))
            if cyc_id in (1, 2):
                for q in qs:
                    ctrl.record_unlabeled_question(cyc_id, q)
            if arm != "v1_wonm_no_sleep":
                ev = ctrl.sleep_recursive_rem_svd_kl(
                    stub_tok,
                    wt_bg,
                    kl_anc,
                    rem_stage=stg,
                    enable_rem=(arm == "rem_sleep_wonm" and stg != "none"),
                    match_rem_budget=(arm == "nrem_sleep_only"),
                    target_dream_count=smoke_budgets[stg][0] if arm == "nrem_sleep_only" else None,
                    heldout_questions=mini_held,
                    rem_min_logp=-50.0,
                    rem_min_margin=-50.0,
                    rem_max_entropy=50.0,
                    rem_min_hop1_margin=-50.0,
                    rem_repeat=1,
                    seed=42,
                    bsz_bg=2,
                    audit_ground_truth=mini_ds,
                )
                budget = (ev["n_total_dreams"], ev["n_opt_steps"])
                if arm == "rem_sleep_wonm":
                    smoke_budgets[stg] = budget
                else:
                    assert budget == smoke_budgets[stg]
                assert int((ctrl.usage_count > 0).sum().item()) == 0
                assert ev["n_opt_steps"] > 0
        out_smoke[arm] = eval_rem_3hop(stub_lm, stub_tok, mini_ds, [], wt_val, base_lp, eval_bsz=4, heldout_questions=mini_held)
        assert not any(isinstance(m, _LowRankLinearAdapter) for m in stub_lm.modules())

    restore_state(stub_lm, snap)
    assert all(torch.equal(snap[k], v) for k, v in stub_lm.state_dict().items())
    with tempfile.TemporaryDirectory() as tmpd:
        p = Path(tmpd) / "rem3_smoke.json"
        p.write_text(json.dumps(out_smoke, indent=2), encoding="utf-8")
        assert "rem_consolidated_2" in json.loads(p.read_text())["rem_sleep_wonm"]["em_by_rem_split"]
    print("  [PASS 5/5] 3-cycle CPU smoke (all 3 WONM arms + 100% Wake wipe) & bitwise restore verified")
    print(f"=== SELF-TEST PASS in {time.perf_counter() - t0:.2f}s ===")
    return 0


# ---------------------------------------------------------------------------
# Full GPU Benchmark Runner (4 Arms Head-to-Head, 12 GB RTX 3060 Safe)
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="WONM v2 Moonshot: Recursive 3-Hop, 3-Cycle Associative REM Sleep")
    ap.add_argument("--self-test", action="store_true", help="Run 5/5 CPU self-test")
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--workdir", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--methods", default="lora_mb8,v1_wonm_no_sleep,rem_sleep_wonm,nrem_sleep_only")
    ap.add_argument("--top-k", type=int, default=512, help="Uniform label-blind Wake top_k across all items")
    ap.add_argument("--step-scale", type=float, default=0.40)
    ap.add_argument("--max-lr", type=float, default=1.00)
    ap.add_argument("--steps-per-example", type=int, default=6)
    ap.add_argument("--stop-loss", type=float, default=0.02)
    ap.add_argument("--sleep-rank", type=int, default=32)
    ap.add_argument("--sleep-epochs", type=int, default=5)
    ap.add_argument("--sleep-bsz", type=int, default=4)
    ap.add_argument("--sleep-lr", type=float, default=1e-4)
    ap.add_argument("--lambda-kl", type=float, default=5.0)
    ap.add_argument("--holdout-rem-chains", type=int, default=10)
    ap.add_argument("--rem-min-logp", type=float, default=-0.35)
    ap.add_argument("--rem-min-margin", type=float, default=2.5)
    ap.add_argument("--rem-max-entropy", type=float, default=0.85)
    ap.add_argument("--rem-min-hop1-margin", type=float, default=1.0)
    ap.add_argument(
        "--rem3-min-logp",
        type=float,
        default=None,
        help="Optional depth-3 Sleep-3 min logp threshold (defaults to --rem-min-logp)",
    )
    ap.add_argument(
        "--rem3-min-margin",
        type=float,
        default=None,
        help="Optional depth-3 Sleep-3 min logit margin threshold (defaults to --rem-min-margin)",
    )
    ap.add_argument(
        "--rem3-max-entropy",
        type=float,
        default=None,
        help="Optional depth-3 Sleep-3 max Shannon entropy threshold (defaults to --rem-max-entropy)",
    )
    ap.add_argument(
        "--rem3-min-hop2-margin",
        type=float,
        default=1.0,
        help="Sleep-3 intermediate A->C first-token margin threshold before proposing C->D",
    )
    ap.add_argument("--rem-repeat", type=int, default=2)
    ap.add_argument("--lora-lr", type=float, default=1.5e-4)
    ap.add_argument("--lora-bsz", type=int, default=8)
    ap.add_argument("--lora-epochs", type=int, default=8)
    ap.add_argument("--probe-batch", type=int, default=24)
    ap.add_argument("--eval-bsz", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if args.probe_batch < 1:
        ap.error("--probe-batch must be positive")
    if args.self_test:
        return self_test_rem_3hop()

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    if "nrem_sleep_only" in methods:
        if "rem_sleep_wonm" not in methods:
            ap.error("nrem_sleep_only requires rem_sleep_wonm in the same run")
        # Preserve existing CLI arm lists while running the measured arm first.
        if methods.index("nrem_sleep_only") < methods.index("rem_sleep_wonm"):
            methods.remove("nrem_sleep_only")
            methods.insert(methods.index("rem_sleep_wonm") + 1, "nrem_sleep_only")

    from transformers import AutoTokenizer

    tag = args.model.replace("/", "_").lower()
    res_dir = Path(args.workdir) / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    bg_path = res_dir / f"bg_sleep_{tag}.pt"
    thresholds = (args.rem_min_logp, args.rem_min_margin, args.rem_max_entropy, args.rem_min_hop1_margin,
                  args.rem_min_logp if args.rem3_min_logp is None else args.rem3_min_logp,
                  args.rem_min_margin if args.rem3_min_margin is None else args.rem3_min_margin,
                  args.rem_max_entropy if args.rem3_max_entropy is None else args.rem3_max_entropy,
                  args.rem3_min_hop2_margin)
    out_path = Path(args.out) if args.out else threshold_output(
        res_dir / f"rem_sleep_3hop_{tag}_s{args.seed}.json", thresholds,
        (-0.35, 2.5, 0.85, 1., -0.35, 2.5, 0.85, 1.))

    print(
        f"Loading {args.model} for Recursive 3-Hop Associative REM Sleep "
        f"(top_k={args.top_k}, holdout={args.holdout_rem_chains}, lambda_kl={args.lambda_kl}, seed={args.seed})...",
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

    ds = build_rem_3hop_dataset()
    c1_qs, c1_views = wake_schedule_3hop(ds, "ab", seed=args.seed)
    c2_qs, c2_views = wake_schedule_3hop(ds, "bc", seed=args.seed + 101)
    _c3_qs, c3_views = wake_schedule_3hop(ds, "cd", seed=args.seed + 202)
    heldout = frozenset(
        random.Random(args.seed + 909).sample([c["q_ab"] for c in ds["chains"]], k=args.holdout_rem_chains)
    )

    base_ev = eval_rem_3hop(model, tok, ds, mmlu_items, wt_val_ids, base_lp_cache, eval_bsz=args.eval_bsz, heldout_questions=heldout)
    print(
        f"[BASE] A->B={base_ev['ab_f1']}% | B->C={base_ev['bc_f1']}% | C->D={base_ev['cd_f1']}% | "
        f"Direct A->D EM={base_ev['ad_direct_em']}% | MMLU={base_ev['mmlu_285_pct']}% | KL={base_ev['wt_kl']:.5f}",
        flush=True,
    )

    results: dict[str, Any] = {
        "model": args.model,
        "version": "rem_sleep_3hop_v1",
        "config": {
            "top_k": args.top_k, "probe_batch": args.probe_batch,
            "wt_kl_blocks": min(12, len(wt_val_ids)), "wt_ppl_blocks": len(wt_val_ids),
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
            "rem3_min_logp": args.rem_min_logp if args.rem3_min_logp is None else args.rem3_min_logp,
            "rem3_min_margin": args.rem_min_margin if args.rem3_min_margin is None else args.rem3_min_margin,
            "rem3_max_entropy": args.rem_max_entropy if args.rem3_max_entropy is None else args.rem3_max_entropy,
            "rem3_min_hop2_margin": args.rem3_min_hop2_margin,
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
        atomic_json_dump(out_path, results)

    persist()

    rem_budget_by_stage: dict[str, tuple[int, int]] = {}
    def record_budget(stage: str, event: dict[str, Any], arm: str) -> None:
        actual = (event["n_total_dreams"], event["n_opt_steps"])
        if arm == "rem_sleep_wonm":
            rem_budget_by_stage[stage] = actual
        elif actual != rem_budget_by_stage[stage]:
            raise RuntimeError(f"NREM dream rows or optimizer steps differ at {stage}")

    for arm in methods:
        restore_state(model, snap)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        print(f"\n==================== 3-HOP ARM: {arm} ====================", flush=True)

        if arm == "lora_mb8":
            updates = []
            with branch_guard(model, snap):
                run_lora_cycle(model, tok, c1_views, lr=args.lora_lr, bsz=args.lora_bsz, epochs=args.lora_epochs, completed_steps=updates, seed=args.seed)
                ev_c1 = eval_rem_3hop(model, tok, ds, [], wt_val_ids, base_lp_cache, eval_bsz=args.eval_bsz, heldout_questions=heldout)
                run_lora_cycle(model, tok, c2_views, lr=args.lora_lr, bsz=args.lora_bsz, epochs=args.lora_epochs, completed_steps=updates, seed=args.seed + 1)
                ev_c2 = eval_rem_3hop(model, tok, ds, [], wt_val_ids, base_lp_cache, eval_bsz=args.eval_bsz, heldout_questions=heldout)
                run_lora_cycle(model, tok, c3_views, lr=args.lora_lr, bsz=args.lora_bsz, epochs=args.lora_epochs, completed_steps=updates, seed=args.seed + 2)
                fin = eval_rem_3hop(model, tok, ds, mmlu_items, wt_val_ids, base_lp_cache, eval_bsz=args.eval_bsz, heldout_questions=heldout)
            results["arms"][arm] = {
                "sec": round(time.time() - t0, 1),
                "peak_vram_gb": round(float(torch.cuda.max_memory_allocated() / 1e9), 2),
                "completed_updates_by_cycle": updates,
                "post_cycle1": ev_c1,
                "post_cycle2": ev_c2,
                "final": fin,
            }
            persist()
            continue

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
        ctrl = RecursiveREMSleepWONMController(model, cfg)
        ctrl.probe_batch = args.probe_batch
        ctrl.set_background_energy(init_bg_e2)

        def _run_wake(views: list[dict[str, str]]) -> None:
            for item in views:
                inp, lbl, _ = encode_qa_pair(tok, item["q"], item["a"], device=device)
                ctrl.learn_example(
                    inp,
                    lbl,
                    prompt_start=min(p_prefix, max(0, inp.shape[1] - 2)),
                    prompt_text=make_qa_prompt(tok, item["q"]),
                )

        # Cycle 1: A -> B
        _run_wake(c1_views)
        for q in c1_qs:
            ctrl.record_unlabeled_question(1, q)
        s1_ev = None
        if arm in ("nrem_sleep_only", "rem_sleep_wonm"):
            s1_ev = ctrl.sleep_recursive_rem_svd_kl(
                tok, wt_bg_ids, kl_anchors, seed=args.seed,
                match_rem_budget=(arm == "nrem_sleep_only"),
                target_dream_count=rem_budget_by_stage["none"][0] if arm == "nrem_sleep_only" else None,
            )
            record_budget("none", s1_ev, arm)
        ev_post_s1 = eval_rem_3hop(model, tok, ds, [], wt_val_ids, base_lp_cache, eval_bsz=args.eval_bsz, heldout_questions=heldout)

        # Cycle 2: B -> C
        _run_wake(c2_views)
        for q in c2_qs:
            ctrl.record_unlabeled_question(2, q)
        s2_ev = None
        if arm in ("nrem_sleep_only", "rem_sleep_wonm"):
            s2_ev = ctrl.sleep_recursive_rem_svd_kl(
                tok,
                wt_bg_ids,
                kl_anchors,
                rem_stage="rem2_abc",
                enable_rem=(arm == "rem_sleep_wonm"),
                match_rem_budget=(arm == "nrem_sleep_only"),
                target_dream_count=(
                    rem_budget_by_stage["rem2_abc"][0] if arm == "nrem_sleep_only" else None
                ),
                heldout_questions=heldout,
                rem_min_logp=args.rem_min_logp,
                rem_min_margin=args.rem_min_margin,
                rem_max_entropy=args.rem_max_entropy,
                rem_min_hop1_margin=args.rem_min_hop1_margin,
                rem_repeat=args.rem_repeat,
                seed=args.seed,
                audit_ground_truth=ds,
            )
            record_budget("rem2_abc", s2_ev, arm)
        ev_post_s2 = eval_rem_3hop(model, tok, ds, [], wt_val_ids, base_lp_cache, eval_bsz=args.eval_bsz, heldout_questions=heldout)

        # Cycle 3: C -> D
        _run_wake(c3_views)
        ev_pre_s3 = eval_rem_3hop(model, tok, ds, [], wt_val_ids, base_lp_cache, eval_bsz=args.eval_bsz, heldout_questions=heldout)
        s3_ev = None
        if arm in ("nrem_sleep_only", "rem_sleep_wonm"):
            s3_ev = ctrl.sleep_recursive_rem_svd_kl(
                tok,
                wt_bg_ids,
                kl_anchors,
                rem_stage="rem3_acd",
                enable_rem=(arm == "rem_sleep_wonm"),
                match_rem_budget=(arm == "nrem_sleep_only"),
                target_dream_count=(
                    rem_budget_by_stage["rem3_acd"][0] if arm == "nrem_sleep_only" else None
                ),
                heldout_questions=heldout,
                rem_min_logp=args.rem_min_logp,
                rem_min_margin=args.rem_min_margin,
                rem_max_entropy=args.rem_max_entropy,
                rem_min_hop1_margin=args.rem_min_hop1_margin,
                rem3_min_logp=args.rem3_min_logp,
                rem3_min_margin=args.rem3_min_margin,
                rem3_max_entropy=args.rem3_max_entropy,
                rem3_min_hop2_margin=args.rem3_min_hop2_margin,
                rem_repeat=args.rem_repeat,
                seed=args.seed,
                audit_ground_truth=ds,
            )
            record_budget("rem3_acd", s3_ev, arm)
        fin = eval_rem_3hop(model, tok, ds, mmlu_items, wt_val_ids, base_lp_cache, eval_bsz=args.eval_bsz, heldout_questions=heldout)
        peak_gb = round(float(torch.cuda.max_memory_allocated() / 1e9), 2)
        sec = round(time.time() - t0, 1)
        cons_split = fin["em_by_rem_split"].get(f"rem_consolidated_{30 - args.holdout_rem_chains}", {})
        held_split = fin["em_by_rem_split"].get(f"rem_heldout_{args.holdout_rem_chains}", {})
        print(
            f"[{arm:17s} FINAL] ({sec:5.1f}s) A->C={fin['ac_direct_em']:5.1f}% | "
            f"Direct A->D EM={fin['ad_direct_em']:5.1f}% (cons={cons_split.get('ad_direct_em')}, held={held_split.get('ad_direct_em')}) | "
            f"Para A->D={fin['ad_para_direct_em']:5.1f}% | CoT A->D={fin['ad_cot_strict_em']:5.1f}% | "
            f"MMLU={fin['mmlu_285_pct']:5.1f}% | KL={fin['wt_kl']:.5f} | VRAM={peak_gb:.2f}GB",
            flush=True,
        )
        results["arms"][arm] = {
            "sec": sec,
            "peak_vram_gb": peak_gb,
            "wake_slots_final": int((ctrl.usage_count > 0).sum().item()),
            "sleep1_event": s1_ev,
            "post_sleep1": ev_post_s1,
            "sleep2_event": s2_ev,
            "post_sleep2": ev_post_s2,
            "pre_sleep3": ev_pre_s3,
            "sleep3_event": s3_ev,
            "final": fin,
        }
        persist()

    restore_state(model, snap)
    print(f"\n=== RECURSIVE 3-HOP REM SLEEP COMPLETE -> {out_path} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
