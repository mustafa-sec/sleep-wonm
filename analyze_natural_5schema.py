#!/usr/bin/env python3
"""
Multi-Seed 5-Schema Natural-Language Blind REM Analyzer.

Computes strictly from archived real-GPU 5-schema natural-language REM JSON logs
(`rem_sleep_natural_5schema_smollm2-1.7b_s*.json`) using Python standard library
modules only (zero external dependencies, zero GPU required):
  1. 3-Seed Mean +/- SD (`ddof=1` sample SD when `n_seeds >= 2`, else `None`)
     and pooled counts with Wilson 95% CIs across all 4 arms
     (`rem_sleep_wonm`, `nrem_sleep_only`, `v1_wonm_no_sleep`, `lora_mb8`)
     and blind-router discovery telemetry (`rem_audit`).
  2. Per-schema breakdown across all 5 natural-language schemas
     (`venture`, `landmark`, `symphony`, `botany`, `astronomy`).
  3. Exact per-seed paired McNemar tests (`rem_sleep_wonm` vs each comparator
     on eligible direct and unseen-paraphrase EM), using exact `chain_id`-paired
     `raw_generations` when logged (`s123`, `s777`) and exact zero-comparator
     identifiability / Fréchet bounds when absent (`s42`), plus pooled multi-seed
     reference McNemar tests clearly scoped to the shared 20-origin graph.
  4. Exact blind-router ROC / AUROC / step-AP / TPR@FPR, 2D threshold plateau,
     and bit-exact gate + schema-router replay verification over all full-telemetry
     `probe_rows` (`140` probes across `s123 + s777`).

Usage:
  python3 wonm-v2/analyze_natural_5schema.py --self-test
  python3 wonm-v2/analyze_natural_5schema.py
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import string
import sys
from pathlib import Path
from typing import Any, Optional


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_RESULTS_DIR = SCRIPT_DIR / "results"
DEFAULT_GLOB = "rem_sleep_natural_5schema_smollm2-1.7b_s*.json"
DEFAULT_OUT = DEFAULT_RESULTS_DIR / "natural_5schema_3seed_audit.json"

ARM_ORDER = ("rem_sleep_wonm", "nrem_sleep_only", "v1_wonm_no_sleep", "lora_mb8")
COMPARATORS = ("nrem_sleep_only", "v1_wonm_no_sleep", "lora_mb8")
SCHEMA_ORDER = ("venture", "landmark", "symphony", "botany", "astronomy")

TAU_MARGIN_GRID = (1.5, 2.0, 2.5, 3.0, 3.5, 4.0)
TAU_ENTROPY_GRID = (0.35, 0.50, 0.65, 0.85, 1.10)

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b")
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)
_REJECT_ANSWERS = frozenset({"unknown", "none", "na", "n a", "null", "unassigned"})


def normalize_answer(s: str) -> str:
    """Exact match to rem_sleep_natural_multihop.normalize_answer."""
    s = s.lower().translate(_PUNCT_TABLE)
    s = _ARTICLES_RE.sub(" ", s)
    return " ".join(s.split())


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def mcnemar_exact_paired(n_10: int, n_01: int) -> dict[str, Any]:
    """Exact two-sided binomial McNemar test on discordant counts (n_10, n_01)."""
    n_disc = n_10 + n_01
    if n_disc == 0:
        return {"n_10": n_10, "n_01": n_01, "n_discordant": 0, "p_value": 1.0}
    k = min(n_10, n_01)
    tail = sum(math.comb(n_disc, i) for i in range(k + 1)) / (2.0**n_disc)
    return {
        "n_10": n_10,
        "n_01": n_01,
        "n_discordant": n_disc,
        "p_value": min(1.0, 2.0 * tail),
    }


def _log_hypergeom_pmf(a: int, r1: int, r2: int, c1: int, n: int) -> float:
    b = r1 - a
    c = c1 - a
    d = r2 - c
    if min(a, b, c, d) < 0:
        return float("-inf")
    return (
        math.lgamma(r1 + 1)
        + math.lgamma(r2 + 1)
        + math.lgamma(c1 + 1)
        + math.lgamma(n - c1 + 1)
        - math.lgamma(n + 1)
        - math.lgamma(a + 1)
        - math.lgamma(b + 1)
        - math.lgamma(c + 1)
        - math.lgamma(d + 1)
    )


def fisher_exact_2x2(a: int, b: int, c: int, d: int) -> float:
    r1 = a + b
    r2 = c + d
    c1 = a + c
    n = r1 + r2
    if n == 0:
        return 1.0
    lo = max(0, c1 - r2)
    hi = min(r1, c1)
    p_obs = math.exp(_log_hypergeom_pmf(a, r1, r2, c1, n))
    cutoff = p_obs * (1.0 + 1e-12)
    p_two = 0.0
    for x in range(lo, hi + 1):
        px = math.exp(_log_hypergeom_pmf(x, r1, r2, c1, n))
        if px <= cutoff:
            p_two += px
    return min(1.0, max(0.0, p_two))


def exact_roc_pr(y_true: list[int], scores: list[float]) -> dict[str, Any]:
    """Exact tie-aware trapezoidal AUROC, step-AP (AUPRC), TPR@FPR, and best F1."""
    if len(y_true) != len(scores):
        raise ValueError("y_true and scores length mismatch")
    n_pos = sum(1 for y in y_true if y == 1)
    n_neg = sum(1 for y in y_true if y == 0)
    if n_pos == 0 or n_neg == 0:
        return {
            "n_pos": n_pos,
            "n_neg": n_neg,
            "auroc": None,
            "auprc_step": None,
            "tpr_at_0pct_fpr_pct": None,
            "tpr_at_1pct_fpr_pct": None,
            "tpr_at_5pct_fpr_pct": None,
            "best_f1_pct": None,
        }

    pairs: list[tuple[float, int]] = []
    for y, s in zip(y_true, scores, strict=True):
        val = float(s) if (s is not None and math.isfinite(float(s))) else float("-inf")
        pairs.append((val, int(y)))
    pairs.sort(key=lambda t: t[0], reverse=True)

    groups: list[tuple[float, int, int]] = []
    idx = 0
    while idx < len(pairs):
        sc = pairs[idx][0]
        gp = 0
        gn = 0
        while idx < len(pairs) and pairs[idx][0] == sc:
            if pairs[idx][1] == 1:
                gp += 1
            else:
                gn += 1
            idx += 1
        groups.append((sc, gp, gn))

    tp = 0
    fp = 0
    prev_tpr = 0.0
    prev_fpr = 0.0
    auroc = 0.0
    step_ap = 0.0
    tpr_at_0 = 0.0
    tpr_at_1 = 0.0
    tpr_at_5 = 0.0
    best_f1 = 0.0
    best_thresh = float("-inf")

    for sc, gp, gn in groups:
        tp += gp
        fp += gn
        tpr = tp / n_pos
        fpr = fp / n_neg
        prec = tp / (tp + fp)
        auroc += 0.5 * (tpr + prev_tpr) * (fpr - prev_fpr)
        if gp > 0:
            step_ap += prec * (tpr - prev_tpr)
        if fpr <= 0.0 + 1e-12:
            tpr_at_0 = max(tpr_at_0, tpr)
        if fpr <= 0.01 + 1e-12:
            tpr_at_1 = max(tpr_at_1, tpr)
        if fpr <= 0.05 + 1e-12:
            tpr_at_5 = max(tpr_at_5, tpr)
        denom = prec + tpr
        f1 = (2.0 * prec * tpr / denom) if denom > 0.0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = sc
        prev_tpr = tpr
        prev_fpr = fpr

    return {
        "n_pos": n_pos,
        "n_neg": n_neg,
        "auroc": round(auroc, 6),
        "auprc_step": round(step_ap, 6),
        "tpr_at_0pct_fpr_pct": round(100.0 * tpr_at_0, 2),
        "tpr_at_1pct_fpr_pct": round(100.0 * tpr_at_1, 2),
        "tpr_at_5pct_fpr_pct": round(100.0 * tpr_at_5, 2),
        "best_f1_pct": round(100.0 * best_f1, 2),
        "best_f1_threshold": None if not math.isfinite(best_thresh) else round(best_thresh, 4),
    }


def _mean_sd_summary(values_by_seed: dict[str, float], digits: int = 2) -> dict[str, Any]:
    vals = [float(v) for v in values_by_seed.values()]
    if not vals:
        return {"n": 0, "mean": None, "sd": None, "min": None, "max": None, "by_seed": {}}
    return {
        "n": len(vals),
        "mean": round(statistics.mean(vals), digits),
        "sd": round(statistics.stdev(vals), digits) if len(vals) >= 2 else None,
        "min": round(min(vals), digits),
        "max": round(max(vals), digits),
        "by_seed": {k: round(float(v), max(digits, 5)) for k, v in values_by_seed.items()},
    }


def _parse_seed_from_path(path: Path) -> int:
    m = re.search(r"_s(\d+)\.json$", path.name)
    return int(m.group(1)) if m else 0


def discover_natural_5schema_files(
    results_dir: Path = DEFAULT_RESULTS_DIR,
    pattern: str = DEFAULT_GLOB,
) -> list[Path]:
    if not results_dir.exists():
        return []
    found: list[Path] = []
    for p in results_dir.glob(pattern):
        if not p.is_file():
            continue
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(d.get("arms"), dict) and "rem_sleep_wonm" in d["arms"]:
            found.append(p)
    found.sort(key=lambda p: (_parse_seed_from_path(p), p.name))
    return found


def replay_blind_router_winner(
    row: dict[str, Any],
    tie_order: tuple[str, ...] = SCHEMA_ORDER,
) -> Optional[str]:
    """Bit-exact replay of blind entropy-ranking schema selection."""
    cscores = row.get("candidate_scores")
    if not isinstance(cscores, dict) or not cscores:
        return None
    order_idx = {name: i for i, name in enumerate(tie_order)}

    def _sort_key(schema_name: str) -> tuple[Any, ...]:
        c = cscores[schema_name]
        text = str(c.get("text", "")).strip()
        ent = float(c["mean_entropy"]) if (c.get("mean_entropy") is not None and math.isfinite(float(c["mean_entropy"]))) else float("inf")
        logp = float(c["mean_logp"]) if (c.get("mean_logp") is not None and math.isfinite(float(c["mean_logp"]))) else float("-inf")
        marg = float(c["min_margin"]) if (c.get("min_margin") is not None and math.isfinite(float(c["min_margin"]))) else float("-inf")
        return (0 if text else 1, ent, -logp, -marg, order_idx.get(schema_name, 999), schema_name)

    return min(cscores.keys(), key=_sort_key)


def eval_blind_5schema_gate(
    row: dict[str, Any],
    min_logp: float,
    min_margin: float,
    max_entropy: float,
    min_hop1_margin: float,
    tie_order: tuple[str, ...] = SCHEMA_ORDER,
) -> tuple[bool, Optional[str]]:
    """Bit-exact replay of `rem_sleep_natural_multihop._chain_rejection_reason`."""
    winner = replay_blind_router_winner(row, tie_order=tie_order)
    h1 = row.get("hop1_confidence")
    cscores = row.get("candidate_scores")
    if winner is None or not isinstance(h1, dict) or not isinstance(cscores, dict) or winner not in cscores:
        return (False, "missing_candidate")
    h2 = cscores[winner]
    b_hat = str(h1.get("text", "")).strip()
    c_hat = str(h2.get("text", "")).strip()
    req_keys = ("mean_logp", "min_margin", "first_margin", "mean_entropy")
    for conf in (h1, h2):
        for k in req_keys:
            val = conf.get(k)
            if val is None or not math.isfinite(float(val)):
                return (False, "nonfinite_confidence")
    if min(float(h1["mean_entropy"]), float(h2["mean_entropy"])) < 0.0:
        return (False, "negative_entropy")
    if not b_hat or not c_hat:
        return (False, "empty_answer")
    if len(b_hat.split()) > 4 or len(c_hat.split()) > 4:
        return (False, "answer_too_long")
    c_low = normalize_answer(c_hat)
    if not c_low or c_low in _REJECT_ANSWERS:
        return (False, "invalid_target")
    if normalize_answer(b_hat) == c_low:
        return (False, "repeated_bridge")
    if float(h1["first_margin"]) < min_hop1_margin:
        return (False, "hop1_first_margin")
    if float(h2["mean_logp"]) < min_logp:
        return (False, "hop2_mean_logp")
    if float(h2["min_margin"]) < min_margin:
        return (False, "hop2_min_margin")
    if float(h2["mean_entropy"]) > max_entropy:
        return (False, "hop2_mean_entropy")
    return (True, None)


def _router_score_extractors() -> dict[str, Any]:
    def _winner_conf(row: dict[str, Any]) -> dict[str, Any]:
        ws = row.get("winner_schema")
        cs = row.get("candidate_scores") or {}
        return cs.get(ws, {}) if isinstance(cs, dict) else {}

    def _f(val: Any, default: float) -> float:
        if val is not None and math.isfinite(float(val)):
            return float(val)
        return default

    return {
        "neg_winner_entropy": lambda r: -_f(r.get("winner_entropy"), float("inf")),
        "winner_margin": lambda r: _f(r.get("winner_margin"), float("-inf")),
        "winner_mean_logp": lambda r: _f(_winner_conf(r).get("mean_logp"), float("-inf")),
        "entropy_gap": lambda r: _f(r.get("entropy_gap"), float("-inf")),
        "router_composite": lambda r: (
            _f(r.get("winner_margin"), float("-inf")) - 2.0 * _f(r.get("winner_entropy"), float("inf"))
        ),
    }


def analyze_probe_rows_roc_and_replay(
    probe_rows: list[dict[str, Any]],
    thresholds: dict[str, float],
    tie_order: tuple[str, ...] = SCHEMA_ORDER,
) -> dict[str, Any]:
    """Compute exact gate/router replay parity, ROC/AUROC, and 2D plateau over full-telemetry probes."""
    if not probe_rows:
        return {"has_probe_rows": False, "n_probe_rows": 0}

    min_logp = float(thresholds.get("min_logp", -0.35))
    min_margin = float(thresholds.get("min_margin", 2.5))
    max_entropy = float(thresholds.get("max_entropy", 0.85))
    min_hop1 = float(thresholds.get("min_hop1_margin", 1.0))

    winner_mismatches = 0
    gate_mismatches = 0
    for r in probe_rows:
        w = replay_blind_router_winner(r, tie_order=tie_order)
        if w != r.get("winner_schema"):
            winner_mismatches += 1
        acc, _ = eval_blind_5schema_gate(r, min_logp, min_margin, max_entropy, min_hop1, tie_order=tie_order)
        if acc != bool(r.get("accepted")):
            gate_mismatches += 1

    linked = [r for r in probe_rows if r.get("kind") == "linked"]
    hard_ss = [r for r in probe_rows if r.get("kind") == "hard_same_schema"]
    code = [r for r in probe_rows if r.get("kind") == "code"]
    unlinked = hard_ss + code

    extractors = _router_score_extractors()

    def _scope(pos: list[dict[str, Any]], neg: list[dict[str, Any]], desc: str) -> dict[str, Any]:
        comb = pos + neg
        y = [1] * len(pos) + [0] * len(neg)
        return {
            "description": desc,
            "n_rows": len(comb),
            "n_pos": len(pos),
            "n_neg": len(neg),
            "by_score": {
                name: exact_roc_pr(y, [fn(r) for r in comb])
                for name, fn in extractors.items()
            },
        }

    roc_scopes = {
        "linked_vs_all_unlinked": _scope(linked, unlinked, "Linked origins vs all unlinked distractors"),
        "linked_vs_hard_same_schema": _scope(linked, hard_ss, "Linked origins vs hard_same_schema distractors"),
        "linked_vs_code": _scope(linked, code, "Linked origins vs code distractors"),
    }

    # 2D (tau_margin, tau_entropy) blind-router sensitivity sweep
    cells: list[dict[str, Any]] = []
    n_fcr_le_5 = 0
    n_prec_ge_85 = 0
    for tm in TAU_MARGIN_GRID:
        for te in TAU_ENTROPY_GRID:
            preds = [eval_blind_5schema_gate(r, min_logp, tm, te, min_hop1, tie_order=tie_order)[0] for r in probe_rows]
            n_acc = sum(preds)
            n_tp = sum(p and r.get("kind") == "linked" for p, r in zip(preds, probe_rows, strict=True))
            n_fp_h = sum(p and r.get("kind") == "hard_same_schema" for p, r in zip(preds, probe_rows, strict=True))
            n_fp_c = sum(p and r.get("kind") == "code" for p, r in zip(preds, probe_rows, strict=True))
            n_fp = n_fp_h + n_fp_c
            fcr = (100.0 * n_fp / len(unlinked)) if unlinked else 0.0
            rec = (100.0 * n_tp / len(linked)) if linked else 0.0
            prec = (100.0 * n_tp / n_acc) if n_acc else 0.0
            f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            if fcr <= 5.0:
                n_fcr_le_5 += 1
            if prec >= 85.0:
                n_prec_ge_85 += 1
            cells.append(
                {
                    "tau_margin": tm,
                    "tau_entropy": te,
                    "n_accepted": n_acc,
                    "n_true_accepted": n_tp,
                    "n_false_unlinked": n_fp,
                    "n_hard_same_schema_false": n_fp_h,
                    "n_code_false": n_fp_c,
                    "recall_pct": round(rec, 2),
                    "origin_precision_pct": round(prec, 2),
                    "origin_f1_pct": round(f1, 2),
                    "fcr_pct": round(fcr, 2),
                }
            )

    return {
        "has_probe_rows": True,
        "n_probe_rows": len(probe_rows),
        "n_linked": len(linked),
        "n_hard_same_schema": len(hard_ss),
        "n_code": len(code),
        "n_unlinked": len(unlinked),
        "thresholds": {
            "min_logp": min_logp,
            "min_margin": min_margin,
            "max_entropy": max_entropy,
            "min_hop1_margin": min_hop1,
        },
        "router_winner_exact_parity_verified": winner_mismatches == 0,
        "router_winner_mismatches": winner_mismatches,
        "gate_exact_parity_verified": gate_mismatches == 0,
        "gate_parity_mismatches": gate_mismatches,
        "roc_pr_scopes": roc_scopes,
        "plateau_2d": {
            "tau_margin_grid": list(TAU_MARGIN_GRID),
            "tau_entropy_grid": list(TAU_ENTROPY_GRID),
            "n_cells": len(cells),
            "cells_fcr_le_5pct": n_fcr_le_5,
            "cells_origin_prec_ge_85pct": n_prec_ge_85,
            "cells": cells,
        },
    }


def _paired_comparison_for_seed(
    seed_data: dict[str, Any],
    comparator: str,
    phrasing: str,
) -> dict[str, Any]:
    """
    Compute exact per-origin paired McNemar for `rem_sleep_wonm` vs `comparator`
    on `rem_eligible_20` for phrasing in {"direct", "paraphrase"}.
    """
    eval_key = "direct_ac_em" if phrasing == "direct" else "unseen_para_ac_em"
    rem_ev = seed_data["arms"]["rem_sleep_wonm"]["eval"]
    cmp_ev = seed_data["arms"][comparator]["eval"]
    n_elig = int(rem_ev[eval_key]["n_rem_eligible"])
    k_rem = round(float(rem_ev[eval_key]["rem_eligible_20"]) * n_elig / 100.0)
    k_cmp = round(float(cmp_ev[eval_key]["rem_eligible_20"]) * n_elig / 100.0)

    rem_rg = rem_ev.get("raw_generations")
    cmp_rg = cmp_ev.get("raw_generations")
    if isinstance(rem_rg, list) and isinstance(cmp_rg, list) and rem_rg and cmp_rg:
        by_cid_rem = {r["chain_id"]: bool(r[phrasing]["exact_match"]) for r in rem_rg if r.get("rem_split") == "rem_eligible_20"}
        by_cid_cmp = {r["chain_id"]: bool(r[phrasing]["exact_match"]) for r in cmp_rg if r.get("rem_split") == "rem_eligible_20"}
        shared = sorted(set(by_cid_rem) & set(by_cid_cmp))
        both_ok = sum(1 for c in shared if by_cid_rem[c] and by_cid_cmp[c])
        n_10 = sum(1 for c in shared if by_cid_rem[c] and not by_cid_cmp[c])
        n_01 = sum(1 for c in shared if (not by_cid_rem[c]) and by_cid_cmp[c])
        both_fail = sum(1 for c in shared if (not by_cid_rem[c]) and (not by_cid_cmp[c]))
        mc = mcnemar_exact_paired(n_10, n_01)
        return {
            "source_mode": "exact_per_chain_raw_generations",
            "identifiable": True,
            "n_eligible": len(shared),
            "k_rem": k_rem,
            "k_comparator": k_cmp,
            "both_ok": both_ok,
            "n_10_rem_only": n_10,
            "n_01_cmp_only": n_01,
            "both_fail": both_fail,
            "mcnemar_p_two_sided": mc["p_value"],
            "fisher_p_two_sided": fisher_exact_2x2(k_rem, n_elig - k_rem, k_cmp, n_elig - k_cmp),
        }

    # Without per-chain raw_generations (e.g. s42): uniquely identifiable iff comparator == 0 or rem == 0
    if k_cmp == 0 or k_rem == 0:
        n_10 = k_rem
        n_01 = k_cmp
        mc = mcnemar_exact_paired(n_10, n_01)
        return {
            "source_mode": "exact_identifiable_zero_margin",
            "identifiable": True,
            "n_eligible": n_elig,
            "k_rem": k_rem,
            "k_comparator": k_cmp,
            "both_ok": 0,
            "n_10_rem_only": n_10,
            "n_01_cmp_only": n_01,
            "both_fail": n_elig - n_10 - n_01,
            "mcnemar_p_two_sided": mc["p_value"],
            "fisher_p_two_sided": fisher_exact_2x2(k_rem, n_elig - k_rem, k_cmp, n_elig - k_cmp),
        }

    # Non-identifiable paired overlap without raw_generations: compute exact Fréchet discordant bounds
    both_ok_min = max(0, k_rem + k_cmp - n_elig)
    both_ok_max = min(k_rem, k_cmp)
    n10_min = k_rem - both_ok_max
    n01_min = k_cmp - both_ok_max
    n10_max = k_rem - both_ok_min
    n01_max = k_cmp - both_ok_min
    p_bounds = [
        mcnemar_exact_paired(k_rem - b, k_cmp - b)["p_value"]
        for b in range(both_ok_min, both_ok_max + 1)
    ]
    return {
        "source_mode": "marginal_bounds_no_raw_generations",
        "identifiable": False,
        "n_eligible": n_elig,
        "k_rem": k_rem,
        "k_comparator": k_cmp,
        "n_10_range": [n10_min, n10_max],
        "n_01_range": [n01_min, n01_max],
        "mcnemar_p_two_sided": None,
        "mcnemar_p_range": [min(p_bounds), max(p_bounds)],
        "fisher_p_two_sided": fisher_exact_2x2(k_rem, n_elig - k_rem, k_cmp, n_elig - k_cmp),
    }


def analyze_natural_5schema_multiseed(
    seed_runs: list[tuple[str, dict[str, Any]]],
) -> dict[str, Any]:
    """Run complete 3-seed 5-schema aggregation, per-schema audit, McNemar, and 140-probe ROC."""
    ordered: list[tuple[int, str, dict[str, Any]]] = []
    for src, payload in seed_runs:
        seed_val = int(payload.get("seed", (payload.get("config") or {}).get("seed", _parse_seed_from_path(Path(src)))))
        ordered.append((seed_val, src, payload))
    ordered.sort(key=lambda t: (t[0], t[1]))

    if not ordered:
        raise ValueError("No 5-schema natural REM seed runs supplied")

    model = str(ordered[0][2].get("model", "unknown"))
    schemas = tuple(ordered[0][2].get("schemas") or SCHEMA_ORDER)
    base_metrics = ordered[0][2].get("base") or {}

    # 1. Per-arm metrics across seeds (Mean +/- SD + pooled counts)
    arm_series: dict[str, dict[str, dict[str, float]]] = {}
    arm_pooled: dict[str, dict[str, int]] = {}
    for arm in ARM_ORDER:
        arm_series[arm] = {
            "direct_ac_eligible_pct": {},
            "para_ac_eligible_pct": {},
            "direct_ac_heldout_pct": {},
            "para_ac_heldout_pct": {},
            "direct_ac_consolidated_pct": {},
            "para_ac_consolidated_pct": {},
            "hop1_ab_em": {},
            "hop2_bc_em": {},
            "known_f1": {},
            "mmlu_acc": {},
            "wt_ppl": {},
            "wt_kl": {},
            "peak_vram_gb": {},
            "elapsed_sec": {},
        }
        arm_pooled[arm] = {
            "n_eligible": 0,
            "direct_eligible_hits": 0,
            "para_eligible_hits": 0,
            "n_heldout": 0,
            "direct_heldout_hits": 0,
            "para_heldout_hits": 0,
            "n_consolidated": 0,
            "direct_cons_hits": 0,
            "para_cons_hits": 0,
        }

    # 2. Blind router audit metrics across seeds
    router_series: dict[str, dict[str, float]] = {
        "rem_precision_pct": {},
        "rem_recall_pct": {},
        "rem_joint_exact_pct": {},
        "blind_schema_routing_acc_pct": {},
        "accepted_schema_routing_acc_pct": {},
        "false_chain_rate_pct": {},
        "hard_same_schema_false_pct": {},
        "code_false_pct": {},
    }
    router_pooled = {
        "n_probed": 0,
        "n_true_probed": 0,
        "n_hard_same_schema_probed": 0,
        "n_code_probed": 0,
        "n_accepted": 0,
        "n_true_accepted": 0,
        "n_true_routed_exact": 0,
        "n_true_joint_exact": 0,
        "n_hard_same_schema_false": 0,
        "n_code_false": 0,
    }

    # 3. Per-schema accumulators
    schema_router: dict[str, dict[str, int]] = {
        sc: {"probed": 0, "accepted": 0, "routed_correct": 0, "joint_exact": 0, "hard_false": 0, "predicted_accepted": 0}
        for sc in schemas
    }
    schema_eval_series: dict[str, dict[str, dict[str, dict[str, float]]]] = {
        sc: {arm: {"direct_ac_eligible": {}, "para_ac_eligible": {}} for arm in ARM_ORDER}
        for sc in schemas
    }
    schema_eval_pooled: dict[str, dict[str, dict[str, int]]] = {
        sc: {arm: {"n_eligible": 0, "direct_hits": 0, "para_hits": 0} for arm in ARM_ORDER}
        for sc in schemas
    }

    per_seed_records: list[dict[str, Any]] = []
    per_seed_mcnemar: dict[str, dict[str, Any]] = {}
    full_telemetry_seeds: list[int] = []
    full_telemetry_by_seed: dict[str, dict[str, Any]] = {}
    pooled_probe_rows: list[dict[str, Any]] = []
    eff_thresholds: Optional[dict[str, float]] = None

    for seed_val, src, payload in ordered:
        skey = f"s{seed_val}"
        arms = payload["arms"]
        rem = arms["rem_sleep_wonm"]
        aud = rem["sleep_events"][1]["rem_audit"]

        for arm in ARM_ORDER:
            if arm not in arms:
                continue
            ev = arms[arm]["eval"]
            de = ev["direct_ac_em"]
            pe = ev["unseen_para_ac_em"]
            n_el = int(de["n_rem_eligible"])
            n_hd = int(de["n_rem_heldout"])
            n_co = int(de.get("n_rem_consolidated") or 0)

            arm_series[arm]["direct_ac_eligible_pct"][skey] = float(de["rem_eligible_20"])
            arm_series[arm]["para_ac_eligible_pct"][skey] = float(pe["rem_eligible_20"])
            arm_series[arm]["direct_ac_heldout_pct"][skey] = float(de["rem_heldout_10"])
            arm_series[arm]["para_ac_heldout_pct"][skey] = float(pe["rem_heldout_10"])
            if de.get("rem_consolidated") is not None:
                arm_series[arm]["direct_ac_consolidated_pct"][skey] = float(de["rem_consolidated"])
            if pe.get("rem_consolidated") is not None:
                arm_series[arm]["para_ac_consolidated_pct"][skey] = float(pe["rem_consolidated"])
            arm_series[arm]["hop1_ab_em"][skey] = float(ev["hop1_ab_em"])
            arm_series[arm]["hop2_bc_em"][skey] = float(ev["hop2_bc_em"])
            arm_series[arm]["known_f1"][skey] = float(ev["known_f1"])
            arm_series[arm]["mmlu_acc"][skey] = float(ev["mmlu_acc"])
            arm_series[arm]["wt_ppl"][skey] = float(ev["wt_ppl"])
            arm_series[arm]["wt_kl"][skey] = float(ev["wt_kl"])
            if ev.get("peak_vram_gb") is not None:
                arm_series[arm]["peak_vram_gb"][skey] = float(ev["peak_vram_gb"])
            if ev.get("elapsed_sec") is not None:
                arm_series[arm]["elapsed_sec"][skey] = float(ev["elapsed_sec"])

            ap = arm_pooled[arm]
            ap["n_eligible"] += n_el
            ap["direct_eligible_hits"] += round(float(de["rem_eligible_20"]) * n_el / 100.0)
            ap["para_eligible_hits"] += round(float(pe["rem_eligible_20"]) * n_el / 100.0)
            ap["n_heldout"] += n_hd
            ap["direct_heldout_hits"] += round(float(de["rem_heldout_10"]) * n_hd / 100.0)
            ap["para_heldout_hits"] += round(float(pe["rem_heldout_10"]) * n_hd / 100.0)
            if n_co > 0 and de.get("rem_consolidated") is not None:
                ap["n_consolidated"] += n_co
                ap["direct_cons_hits"] += round(float(de["rem_consolidated"]) * n_co / 100.0)
                ap["para_cons_hits"] += round(float(pe["rem_consolidated"]) * n_co / 100.0)

            ps_ev = ev.get("per_schema") or {}
            for sc in schemas:
                if sc not in ps_ev:
                    continue
                sc_el = int(ps_ev[sc]["n_rem_eligible"])
                sc_d = float(ps_ev[sc]["direct_ac_eligible"])
                sc_p = float(ps_ev[sc]["para_ac_eligible"])
                schema_eval_series[sc][arm]["direct_ac_eligible"][skey] = sc_d
                schema_eval_series[sc][arm]["para_ac_eligible"][skey] = sc_p
                schema_eval_pooled[sc][arm]["n_eligible"] += sc_el
                schema_eval_pooled[sc][arm]["direct_hits"] += round(sc_d * sc_el / 100.0)
                schema_eval_pooled[sc][arm]["para_hits"] += round(sc_p * sc_el / 100.0)

        for rk in router_series:
            router_series[rk][skey] = float(aud[rk])
        for pk in router_pooled:
            router_pooled[pk] += int(aud[pk])

        ps_aud = aud.get("per_schema") or {}
        for sc in schemas:
            if sc not in ps_aud:
                continue
            for ck in ("probed", "accepted", "routed_correct", "joint_exact", "hard_false", "predicted_accepted"):
                schema_router[sc][ck] += int(ps_aud[sc].get(ck, 0))

        # Per-seed exact McNemar
        per_seed_mcnemar[skey] = {}
        for cmp_arm in COMPARATORS:
            if cmp_arm not in arms:
                continue
            per_seed_mcnemar[skey][cmp_arm] = {
                "direct": _paired_comparison_for_seed(payload, cmp_arm, "direct"),
                "paraphrase": _paired_comparison_for_seed(payload, cmp_arm, "paraphrase"),
            }

        # Full-telemetry probe rows ROC + replay verification
        prows = aud.get("probe_rows")
        has_prows = isinstance(prows, list) and len(prows) > 0
        if has_prows:
            full_telemetry_seeds.append(seed_val)
            cfg = payload.get("config") or {}
            thr = prows[0].get("thresholds") or {
                "min_logp": cfg.get("min_logp", -0.35),
                "min_margin": cfg.get("min_margin", 2.5),
                "max_entropy": cfg.get("max_entropy", 0.85),
                "min_hop1_margin": cfg.get("min_hop1_margin", 1.0),
            }
            if eff_thresholds is None:
                eff_thresholds = {k: float(v) for k, v in thr.items()}
            tie_ord = tuple(aud.get("router_tie_order") or schemas)
            full_telemetry_by_seed[skey] = analyze_probe_rows_roc_and_replay(prows, thr, tie_order=tie_ord)
            pooled_probe_rows.extend(prows)

        per_seed_records.append(
            {
                "seed": seed_val,
                "source": src,
                "has_full_probe_telemetry": has_prows,
                "has_raw_generations": isinstance(rem["eval"].get("raw_generations"), list) and len(rem["eval"]["raw_generations"]) > 0,
                "rem_audit_summary": {k: aud[k] for k in router_series},
                "arms_summary": {
                    arm: {
                        "direct_ac_eligible_pct": arms[arm]["eval"]["direct_ac_em"]["rem_eligible_20"],
                        "para_ac_eligible_pct": arms[arm]["eval"]["unseen_para_ac_em"]["rem_eligible_20"],
                        "direct_ac_heldout_pct": arms[arm]["eval"]["direct_ac_em"]["rem_heldout_10"],
                        "para_ac_heldout_pct": arms[arm]["eval"]["unseen_para_ac_em"]["rem_heldout_10"],
                        "known_f1": arms[arm]["eval"]["known_f1"],
                        "mmlu_acc": arms[arm]["eval"]["mmlu_acc"],
                        "wt_ppl": arms[arm]["eval"]["wt_ppl"],
                        "wt_kl": arms[arm]["eval"]["wt_kl"],
                    }
                    for arm in ARM_ORDER
                    if arm in arms
                },
            }
        )

    # Finalize per-arm summary (Mean +/- SD + pooled Wilson CI)
    arms_summary_out: dict[str, Any] = {}
    for arm in ARM_ORDER:
        ap = arm_pooled[arm]
        n_el = ap["n_eligible"]
        d_hits = ap["direct_eligible_hits"]
        p_hits = ap["para_eligible_hits"]
        d_lo, d_hi = wilson_ci(d_hits, n_el)
        p_lo, p_hi = wilson_ci(p_hits, n_el)
        pooled_block: dict[str, Any] = {
            "n_eligible": n_el,
            "direct_eligible_hits": d_hits,
            "direct_eligible_pct": round(100.0 * d_hits / n_el, 2) if n_el else 0.0,
            "direct_eligible_ci95_pct": [round(100.0 * d_lo, 2), round(100.0 * d_hi, 2)],
            "para_eligible_hits": p_hits,
            "para_eligible_pct": round(100.0 * p_hits / n_el, 2) if n_el else 0.0,
            "para_eligible_ci95_pct": [round(100.0 * p_lo, 2), round(100.0 * p_hi, 2)],
            "n_heldout": ap["n_heldout"],
            "direct_heldout_hits": ap["direct_heldout_hits"],
            "direct_heldout_pct": round(100.0 * ap["direct_heldout_hits"] / ap["n_heldout"], 2) if ap["n_heldout"] else 0.0,
            "para_heldout_hits": ap["para_heldout_hits"],
            "para_heldout_pct": round(100.0 * ap["para_heldout_hits"] / ap["n_heldout"], 2) if ap["n_heldout"] else 0.0,
        }
        if ap["n_consolidated"] > 0:
            pooled_block["n_consolidated"] = ap["n_consolidated"]
            pooled_block["direct_cons_hits"] = ap["direct_cons_hits"]
            pooled_block["direct_cons_pct"] = round(100.0 * ap["direct_cons_hits"] / ap["n_consolidated"], 2)
            pooled_block["para_cons_hits"] = ap["para_cons_hits"]
            pooled_block["para_cons_pct"] = round(100.0 * ap["para_cons_hits"] / ap["n_consolidated"], 2)

        arms_summary_out[arm] = {
            "metrics_mean_sd": {
                k: _mean_sd_summary(v, digits=5 if k == "wt_kl" else (3 if k == "wt_ppl" else 2))
                for k, v in arm_series[arm].items()
                if v
            },
            "pooled_counts": pooled_block,
        }

    # Finalize router summary
    n_unlinked_tot = router_pooled["n_hard_same_schema_probed"] + router_pooled["n_code_probed"]
    n_false_tot = router_pooled["n_hard_same_schema_false"] + router_pooled["n_code_false"]
    fcr_lo, fcr_hi = wilson_ci(n_false_tot, n_unlinked_tot)
    prec_lo, prec_hi = wilson_ci(router_pooled["n_true_joint_exact"], router_pooled["n_accepted"])
    rec_lo, rec_hi = wilson_ci(router_pooled["n_true_accepted"], router_pooled["n_true_probed"])
    router_out = {
        "metrics_mean_sd": {k: _mean_sd_summary(v, digits=2) for k, v in router_series.items()},
        "pooled_counts": {
            **router_pooled,
            "n_unlinked_probed": n_unlinked_tot,
            "n_false_chains_accepted": n_false_tot,
            "false_chain_rate_pct": round(100.0 * n_false_tot / n_unlinked_tot, 2) if n_unlinked_tot else 0.0,
            "false_chain_rate_ci95_pct": [round(100.0 * fcr_lo, 2), round(100.0 * fcr_hi, 2)],
            "hard_same_schema_false_pct": round(
                100.0 * router_pooled["n_hard_same_schema_false"] / router_pooled["n_hard_same_schema_probed"], 2
            ) if router_pooled["n_hard_same_schema_probed"] else 0.0,
            "code_false_pct": round(
                100.0 * router_pooled["n_code_false"] / router_pooled["n_code_probed"], 2
            ) if router_pooled["n_code_probed"] else 0.0,
            "rem_precision_pct": round(
                100.0 * router_pooled["n_true_joint_exact"] / router_pooled["n_accepted"], 2
            ) if router_pooled["n_accepted"] else 0.0,
            "rem_precision_ci95_pct": [round(100.0 * prec_lo, 2), round(100.0 * prec_hi, 2)],
            "rem_recall_pct": round(
                100.0 * router_pooled["n_true_accepted"] / router_pooled["n_true_probed"], 2
            ) if router_pooled["n_true_probed"] else 0.0,
            "rem_recall_ci95_pct": [round(100.0 * rec_lo, 2), round(100.0 * rec_hi, 2)],
            "accepted_schema_routing_acc_pct": round(
                100.0 * router_pooled["n_true_routed_exact"] / router_pooled["n_true_accepted"], 2
            ) if router_pooled["n_true_accepted"] else 0.0,
        },
    }

    # Finalize per-schema breakdown
    per_schema_out: dict[str, Any] = {}
    for sc in schemas:
        sr = schema_router[sc]
        sc_arms: dict[str, Any] = {}
        for arm in ARM_ORDER:
            ep = schema_eval_pooled[sc][arm]
            n_el = ep["n_eligible"]
            sc_arms[arm] = {
                "direct_ac_eligible_mean_sd": _mean_sd_summary(schema_eval_series[sc][arm]["direct_ac_eligible"], digits=2),
                "para_ac_eligible_mean_sd": _mean_sd_summary(schema_eval_series[sc][arm]["para_ac_eligible"], digits=2),
                "pooled_n_eligible": n_el,
                "pooled_direct_hits": ep["direct_hits"],
                "pooled_direct_pct": round(100.0 * ep["direct_hits"] / n_el, 2) if n_el else 0.0,
                "pooled_para_hits": ep["para_hits"],
                "pooled_para_pct": round(100.0 * ep["para_hits"] / n_el, 2) if n_el else 0.0,
            }
        per_schema_out[sc] = {
            "router_pooled": {
                **sr,
                "recall_pct": round(100.0 * sr["accepted"] / sr["probed"], 2) if sr["probed"] else 0.0,
                "precision_pct": round(100.0 * sr["joint_exact"] / sr["predicted_accepted"], 2) if sr["predicted_accepted"] else 0.0,
            },
            "eval_by_arm": sc_arms,
        }

    # Finalize pooled paired McNemar reference across seeds
    pooled_mcnemar: dict[str, dict[str, Any]] = {}
    for cmp_arm in COMPARATORS:
        pooled_mcnemar[cmp_arm] = {}
        for phrasing in ("direct", "paraphrase"):
            seed_entries = [per_seed_mcnemar[f"s{s}"][cmp_arm][phrasing] for s, _, _ in ordered if cmp_arm in per_seed_mcnemar[f"s{s}"]]
            all_ident = all(e["identifiable"] for e in seed_entries)
            exact_only = [e for e in seed_entries if e["source_mode"] == "exact_per_chain_raw_generations"]
            block: dict[str, Any] = {
                "n_seeds_total": len(seed_entries),
                "all_seeds_identifiable": all_ident,
                "scope_note": "Pooled reference across repeated training seeds on the same 20 eligible origins.",
            }
            if all_ident:
                tot_n10 = sum(int(e["n_10_rem_only"]) for e in seed_entries)
                tot_n01 = sum(int(e["n_01_cmp_only"]) for e in seed_entries)
                tot_n = sum(int(e["n_eligible"]) for e in seed_entries)
                mc = mcnemar_exact_paired(tot_n10, tot_n01)
                block["pooled_all_seeds"] = {
                    "n_origin_evals": tot_n,
                    "n_10_rem_only": tot_n10,
                    "n_01_cmp_only": tot_n01,
                    "mcnemar_p_two_sided": mc["p_value"],
                }
            if exact_only:
                ex_n10 = sum(int(e["n_10_rem_only"]) for e in exact_only)
                ex_n01 = sum(int(e["n_01_cmp_only"]) for e in exact_only)
                ex_n = sum(int(e["n_eligible"]) for e in exact_only)
                mc_ex = mcnemar_exact_paired(ex_n10, ex_n01)
                block["pooled_exact_raw_generation_seeds"] = {
                    "n_seeds": len(exact_only),
                    "n_origin_evals": ex_n,
                    "n_10_rem_only": ex_n10,
                    "n_01_cmp_only": ex_n01,
                    "mcnemar_p_two_sided": mc_ex["p_value"],
                }
            pooled_mcnemar[cmp_arm][phrasing] = block

    pooled_roc = analyze_probe_rows_roc_and_replay(
        pooled_probe_rows,
        eff_thresholds or {"min_logp": -0.35, "min_margin": 2.5, "max_entropy": 0.85, "min_hop1_margin": 1.0},
        tie_order=schemas,
    )

    return {
        "version": "natural_5schema_3seed_audit_v1",
        "model": model,
        "schemas": list(schemas),
        "n_seeds": len(ordered),
        "seeds": [t[0] for t in ordered],
        "sources": [t[1] for t in ordered],
        "sd_definition": "sample standard deviation (ddof=1) across completed training seeds when n_seeds >= 2, else null",
        "scope_note": (
            f"Training-seed replication across {len(ordered)} seeds sharing the same 5-schema natural-language graph "
            "(20 eligible linked origins, 10 held-out linked origins, 25 hard_same_schema and 25 code distractors)."
        ),
        "base": {
            "known_f1": base_metrics.get("known_f1"),
            "mmlu_acc": base_metrics.get("mmlu_acc"),
            "wt_ppl": base_metrics.get("wt_ppl"),
            "wt_kl": base_metrics.get("wt_kl"),
        },
        "arms_3seed_summary": arms_summary_out,
        "blind_router_3seed_summary": router_out,
        "per_schema_3seed_breakdown": per_schema_out,
        "paired_mcnemar": {
            "per_seed": per_seed_mcnemar,
            "pooled_reference": pooled_mcnemar,
        },
        "blind_router_roc_full_telemetry": {
            "full_telemetry_seeds": full_telemetry_seeds,
            "n_full_telemetry_seeds": len(full_telemetry_seeds),
            "per_seed": full_telemetry_by_seed,
            "pooled": pooled_roc,
        },
        "per_seed_records": per_seed_records,
    }


def analyze_natural_5schema_workspace(
    results_dir: Path = DEFAULT_RESULTS_DIR,
    pattern: str = DEFAULT_GLOB,
) -> dict[str, Any]:
    files = discover_natural_5schema_files(results_dir=results_dir, pattern=pattern)
    if not files:
        raise FileNotFoundError(f"No matching 5-schema files under {results_dir} ({pattern})")
    runs = [(f"results/{p.name}", json.loads(p.read_text(encoding="utf-8"))) for p in files]
    return analyze_natural_5schema_multiseed(runs)


def _make_synthetic_seed_payload(
    seed: int,
    with_full_telemetry: bool,
    n_rem_dir: int,
    n_rem_para: int,
    n_nrem_para: int = 0,
    n_false_hard: int = 1,
) -> dict[str, Any]:
    thr = {"min_logp": -0.35, "min_margin": 2.5, "max_entropy": 0.85, "min_hop1_margin": 1.0}
    schemas = list(SCHEMA_ORDER)
    probe_rows: list[dict[str, Any]] = []
    n_true_acc = 14 if with_full_telemetry else 8

    def _mk_probe(idx: int, kind: str, gschema: Optional[str], sharp: bool) -> dict[str, Any]:
        cscores: dict[str, Any] = {}
        win_sc = gschema or schemas[idx % 5]
        for sc in schemas:
            is_win = sc == win_sc
            if is_win:
                ent = 0.04 if sharp else (0.95 if kind == "linked" else 1.45)
                marg = 5.8 if sharp else (1.8 if kind == "linked" else 0.9)
                logp = -0.01 if sharp else (-0.30 if kind == "linked" else -0.60)
            else:
                ent = 1.85
                marg = 0.4
                logp = -0.85
            cscores[sc] = {
                "text": f"Ans{idx}_{sc}",
                "mean_logp": logp,
                "min_margin": marg,
                "first_margin": marg + 0.5,
                "mean_entropy": ent,
            }
        row = {
            "q1": f"Q_{kind}_{idx}",
            "kind": kind,
            "chain_id": idx if kind == "linked" else None,
            "gold_schema": gschema,
            "candidate_scores": cscores,
            "thresholds": thr,
            "hop1_confidence": {
                "text": f"Bridge{idx}",
                "mean_logp": -0.02,
                "min_margin": 4.5,
                "first_margin": 6.0,
                "mean_entropy": 0.05,
            },
        }
        w = replay_blind_router_winner(row, tie_order=SCHEMA_ORDER)
        assert w is not None
        row["winner_schema"] = w
        row["winner_entropy"] = cscores[w]["mean_entropy"]
        row["winner_margin"] = cscores[w]["min_margin"]
        others = [cscores[s]["mean_entropy"] for s in schemas if s != w]
        row["runner_up_entropy"] = min(others)
        row["entropy_gap"] = row["runner_up_entropy"] - row["winner_entropy"]
        acc, rej = eval_blind_5schema_gate(row, thr["min_logp"], thr["min_margin"], thr["max_entropy"], thr["min_hop1_margin"])
        row["accepted"] = acc
        row["rejection_reason"] = rej
        return row

    if with_full_telemetry:
        for i in range(20):
            probe_rows.append(_mk_probe(i, "linked", schemas[i % 5], sharp=(i < n_true_acc)))
        for i in range(25):
            probe_rows.append(_mk_probe(100 + i, "hard_same_schema", None, sharp=(i < n_false_hard)))
        for i in range(25):
            probe_rows.append(_mk_probe(200 + i, "code", None, sharp=False))

    n_acc = n_true_acc + n_false_hard

    def _mk_raw_gens(n_dir_hits: int, n_para_hits: int) -> list[dict[str, Any]]:
        out = []
        for i in range(20):
            out.append(
                {
                    "chain_id": i,
                    "schema": schemas[i % 5],
                    "rem_split": "rem_eligible_20",
                    "direct": {"exact_match": i < n_dir_hits},
                    "paraphrase": {"exact_match": i < n_para_hits},
                    "cot": {"exact_match": False},
                }
            )
        for i in range(20, 30):
            out.append(
                {
                    "chain_id": i,
                    "schema": schemas[i % 5],
                    "rem_split": "rem_heldout_10",
                    "direct": {"exact_match": False},
                    "paraphrase": {"exact_match": False},
                    "cot": {"exact_match": False},
                }
            )
        return out

    def _mk_eval(n_dir: int, n_para: int, known: float, mmlu: float, ppl: float, kl: float, is_rem: bool) -> dict[str, Any]:
        ps = {}
        for idx, sc in enumerate(schemas):
            sc_d = sum(1 for i in range(20) if i % 5 == idx and i < n_dir)
            sc_p = sum(1 for i in range(20) if i % 5 == idx and i < n_para)
            ps[sc] = {
                "n_rem_eligible": 4,
                "direct_ac_eligible": round(100.0 * sc_d / 4.0, 2),
                "para_ac_eligible": round(100.0 * sc_p / 4.0, 2),
            }
        ev: dict[str, Any] = {
            "hop1_ab_em": 86.67,
            "hop2_bc_em": 93.33,
            "direct_ac_em": {
                "n_rem_eligible": 20,
                "n_rem_heldout": 10,
                "n_rem_consolidated": n_true_acc if is_rem else 0,
                "rem_eligible_20": round(100.0 * n_dir / 20.0, 2),
                "rem_heldout_10": 0.0,
                "rem_consolidated": round(100.0 * n_dir / n_true_acc, 2) if is_rem else None,
            },
            "unseen_para_ac_em": {
                "n_rem_eligible": 20,
                "n_rem_heldout": 10,
                "n_rem_consolidated": n_true_acc if is_rem else 0,
                "rem_eligible_20": round(100.0 * n_para / 20.0, 2),
                "rem_heldout_10": 0.0,
                "rem_consolidated": round(100.0 * n_para / n_true_acc, 2) if is_rem else None,
            },
            "per_schema": ps,
            "known_f1": known,
            "mmlu_acc": mmlu,
            "wt_ppl": ppl,
            "wt_kl": kl,
            "peak_vram_gb": 4.5,
            "elapsed_sec": 200.0,
        }
        if with_full_telemetry:
            ev["raw_generations"] = _mk_raw_gens(n_dir, n_para)
        return ev

    aud: dict[str, Any] = {
        "n_probed": 70,
        "n_true_probed": 20,
        "n_hard_same_schema_probed": 25,
        "n_code_probed": 25,
        "n_accepted": n_acc,
        "n_true_accepted": n_true_acc,
        "n_true_routed_exact": n_true_acc,
        "n_true_joint_exact": n_true_acc,
        "n_hard_same_schema_false": n_false_hard,
        "n_code_false": 0,
        "rem_precision_pct": round(100.0 * n_true_acc / n_acc, 2),
        "rem_recall_pct": round(100.0 * n_true_acc / 20.0, 2),
        "rem_joint_exact_pct": round(100.0 * n_true_acc / 20.0, 2),
        "blind_schema_routing_acc_pct": 75.0,
        "accepted_schema_routing_acc_pct": 100.0,
        "false_chain_rate_pct": round(100.0 * n_false_hard / 50.0, 2),
        "hard_same_schema_false_pct": round(100.0 * n_false_hard / 25.0, 2),
        "code_false_pct": 0.0,
        "per_schema": {
            sc: {
                "probed": 4,
                "accepted": 2,
                "routed_correct": 2,
                "joint_exact": 2,
                "hard_false": 1 if (sc == "venture" and n_false_hard > 0) else 0,
                "predicted_accepted": 2,
            }
            for sc in schemas
        },
    }
    if with_full_telemetry:
        aud["probe_rows"] = probe_rows
        aud["router_tie_order"] = schemas

    return {
        "model": "synthetic-5schema-self-test",
        "version": "rem_sleep_natural_multihop_v2",
        "schemas": schemas,
        "seed": seed,
        "config": {"seed": seed, **thr},
        "base": {"known_f1": 98.0, "mmlu_acc": 45.26, "wt_ppl": 14.587, "wt_kl": 0.0},
        "arms": {
            "rem_sleep_wonm": {
                "sleep_events": [{}, {"rem_audit": aud}],
                "eval": _mk_eval(n_rem_dir, n_rem_para, 78.0, 44.0, 14.56, 0.0109, True),
            },
            "nrem_sleep_only": {"eval": _mk_eval(1, n_nrem_para, 78.5, 45.8, 14.59, 0.0108, False)},
            "v1_wonm_no_sleep": {"eval": _mk_eval(0, 0, 71.2, 44.9, 14.70, 0.0051, False)},
            "lora_mb8": {"eval": _mk_eval(3, 0, 24.3, 43.2, 14.86, 0.0240, False)},
        },
    }


def self_test() -> int:
    print("=== WONM v2 Self-Test: 3-Seed 5-Schema Natural-Language REM Analyzer ===")

    # [1/5] Exact McNemar & tie-aware ROC invariants
    assert abs(mcnemar_exact_paired(8, 0)["p_value"] - (2.0 / 256.0)) < 1e-12
    assert abs(mcnemar_exact_paired(7, 0)["p_value"] - (2.0 / 128.0)) < 1e-12
    assert abs(mcnemar_exact_paired(4, 0)["p_value"] - 0.125) < 1e-12
    assert exact_roc_pr([1, 1, 0, 0], [3.0, 2.0, 1.0, 0.0])["auroc"] == 1.0
    assert exact_roc_pr([1, 1, 0, 0], [1.0, 1.0, 1.0, 1.0])["auroc"] == 0.5
    print("  [PASS 1/5] Exact McNemar and tie-aware ROC/step-AP invariants verified")

    # [2/5] Synthetic 3-seed aggregation (1 summary-only + 2 full-telemetry = 140 probes)
    s42 = _make_synthetic_seed_payload(42, with_full_telemetry=False, n_rem_dir=4, n_rem_para=4, n_nrem_para=0, n_false_hard=0)
    s123 = _make_synthetic_seed_payload(123, with_full_telemetry=True, n_rem_dir=9, n_rem_para=8, n_nrem_para=1, n_false_hard=1)
    s777 = _make_synthetic_seed_payload(777, with_full_telemetry=True, n_rem_dir=9, n_rem_para=7, n_nrem_para=0, n_false_hard=2)
    rep = analyze_natural_5schema_multiseed([("s777", s777), ("s42", s42), ("s123", s123)])

    assert rep["n_seeds"] == 3 and rep["seeds"] == [42, 123, 777]
    rem_ms = rep["arms_3seed_summary"]["rem_sleep_wonm"]["metrics_mean_sd"]
    assert rem_ms["direct_ac_eligible_pct"]["mean"] == pytest_approx(36.67, 0.05)
    assert rem_ms["para_ac_eligible_pct"]["mean"] == pytest_approx(31.67, 0.05)
    assert rem_ms["para_ac_eligible_pct"]["sd"] is not None and rem_ms["para_ac_eligible_pct"]["sd"] > 0.0
    print("  [PASS 2/5] 3-seed Mean +/- SD across 4 arms and 5 schemas verified")

    # [3/5] Exact per-seed and pooled McNemar verification
    pm = rep["paired_mcnemar"]
    assert pm["per_seed"]["s42"]["nrem_sleep_only"]["paraphrase"]["identifiable"] is True
    assert pm["per_seed"]["s42"]["nrem_sleep_only"]["paraphrase"]["mcnemar_p_two_sided"] == 0.125
    assert pm["per_seed"]["s42"]["nrem_sleep_only"]["direct"]["identifiable"] is False
    assert pm["per_seed"]["s123"]["nrem_sleep_only"]["paraphrase"]["n_10_rem_only"] == 7
    assert pm["per_seed"]["s777"]["nrem_sleep_only"]["paraphrase"]["n_10_rem_only"] == 7
    assert pm["pooled_reference"]["nrem_sleep_only"]["paraphrase"]["all_seeds_identifiable"] is True
    assert pm["pooled_reference"]["nrem_sleep_only"]["paraphrase"]["pooled_all_seeds"]["n_10_rem_only"] == 18
    print("  [PASS 3/5] Per-seed exact McNemar, marginal bounds, and pooled reference verified")

    # [4/5] 140-probe full-telemetry ROC & bit-exact router/gate replay
    roc = rep["blind_router_roc_full_telemetry"]
    assert roc["full_telemetry_seeds"] == [123, 777]
    p_roc = roc["pooled"]
    assert p_roc["n_probe_rows"] == 140
    assert p_roc["router_winner_exact_parity_verified"] is True
    assert p_roc["gate_exact_parity_verified"] is True
    assert p_roc["roc_pr_scopes"]["linked_vs_all_unlinked"]["by_score"]["neg_winner_entropy"]["auroc"] > 0.85
    print("  [PASS 4/5] 140-probe full-telemetry ROC and exact gate/router replay verified")

    # [5/5] Per-schema breakdown completeness
    assert set(rep["per_schema_3seed_breakdown"].keys()) == set(SCHEMA_ORDER)
    for sc in SCHEMA_ORDER:
        assert rep["per_schema_3seed_breakdown"][sc]["eval_by_arm"]["rem_sleep_wonm"]["pooled_n_eligible"] == 12
    print("  [PASS 5/5] All 5 schemas pooled breakdown verified")
    print("=== SELF-TEST PASS (5/5) ===")
    return 0


def pytest_approx(val: float, tol: float) -> Any:
    class _Approx:
        def __eq__(self, other: object) -> bool:
            return isinstance(other, (int, float)) and abs(float(other) - val) <= tol
    return _Approx()


def _print_summary(report: dict[str, Any], out_path: Path) -> None:
    print("======================================================================")
    print(" WONM v2 3-Seed 5-Schema Natural-Language Blind REM Audit Report")
    print("======================================================================")
    print(f"  Seeds ({report['n_seeds']})        : {report['seeds']}")
    for arm in ARM_ORDER:
        a = report["arms_3seed_summary"][arm]
        ms = a["metrics_mean_sd"]
        pc = a["pooled_counts"]
        print(
            f"  {arm:18s}: Dir {ms['direct_ac_eligible_pct']['mean']:5.2f}% +/- {ms['direct_ac_eligible_pct']['sd']:5.2f}% "
            f"({pc['direct_eligible_hits']:2d}/{pc['n_eligible']}) | "
            f"Para {ms['para_ac_eligible_pct']['mean']:5.2f}% +/- {ms['para_ac_eligible_pct']['sd']:5.2f}% "
            f"({pc['para_eligible_hits']:2d}/{pc['n_eligible']}) | "
            f"Known {ms['known_f1']['mean']:5.2f}% | MMLU {ms['mmlu_acc']['mean']:5.2f}% | KL {ms['wt_kl']['mean']:.5f}"
        )
    br = report["blind_router_3seed_summary"]
    bms = br["metrics_mean_sd"]
    bpc = br["pooled_counts"]
    print(
        f"  Blind Router      : Prec {bms['rem_precision_pct']['mean']:.2f}% +/- {bms['rem_precision_pct']['sd']:.2f}% "
        f"({bpc['n_true_joint_exact']}/{bpc['n_accepted']}) | "
        f"Rec {bms['rem_recall_pct']['mean']:.2f}% +/- {bms['rem_recall_pct']['sd']:.2f}% | "
        f"FCR {bms['false_chain_rate_pct']['mean']:.2f}% +/- {bms['false_chain_rate_pct']['sd']:.2f}% "
        f"(code {bms['code_false_pct']['mean']:.2f}% +/- {bms['code_false_pct']['sd']:.2f}%)"
    )
    roc_p = report["blind_router_roc_full_telemetry"]["pooled"]
    if roc_p.get("has_probe_rows"):
        sc = roc_p["roc_pr_scopes"]["linked_vs_all_unlinked"]["by_score"]
        print(
            f"  Router ROC ({roc_p['n_probe_rows']} rows): neg_ent AUROC={sc['neg_winner_entropy']['auroc']:.4f} | "
            f"margin AUROC={sc['winner_margin']['auroc']:.4f} | "
            f"composite AUROC={sc['router_composite']['auroc']:.4f} | "
            f"replay_parity={roc_p['router_winner_exact_parity_verified'] and roc_p['gate_exact_parity_verified']}"
        )
    print(f"  Wrote: {out_path}")
    print("======================================================================")


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Multi-Seed 5-Schema Natural-Language Blind REM Analyzer")
    ap.add_argument("--self-test", action="store_true", help="Run fast stdlib self-test (zero GPU/downloads).")
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR, help="Directory with 5-schema JSON logs.")
    ap.add_argument("--glob", type=str, default=DEFAULT_GLOB, help="Filename glob for 5-schema seed logs.")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output path for natural_5schema_3seed_audit.json.")
    args = ap.parse_args(argv)

    if args.self_test:
        return self_test()

    report = analyze_natural_5schema_workspace(results_dir=args.results_dir, pattern=args.glob)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _print_summary(report, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
