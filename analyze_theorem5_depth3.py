#!/usr/bin/env python3
"""
Theorem 5 Depth-3 Recursive REM Ablation, Per-Origin ROC/PR, and 2D Plateau Analyzer.

Computes strictly from archived real-GPU 3-hop REM JSON logs (zero synthetic
fabrication in live mode) using Python standard library modules only:
  1. Paired Loose Depth-2 Defaults vs Theorem-5 Tight Depth-3 Gate ablation:
     - Sleep-3 False Chain Rate (FCR) with exact two-sided Fisher's exact test,
       exact paired origin-level McNemar test, and Wilson 95% confidence intervals
     - Joint precision, consolidated recall, accepted consolidated A->D EM,
       A->C retention, MMLU-285, WikiText PPL, and exact KL
     - Pre-Sleep-3 vs Post-Sleep-3 isolation metrics when logged
  2. Exact Depth-3 Per-Origin ROC / AUROC / AUPRC (step-AP) & TPR@FPR across
     all 105 Depth-3 probe rows and per-distractor-type breakdowns
     (`hard_pact`, `hard_city`, `code`, and `heldout_linked`)
  3. Full 2D (tau_M3, tau_H3) sensitivity plateau sweep with bit-exact gate
     replay verification against `rem_sleep_2hop.is_confident_rem_chain`.
  4. Automatic multi-seed Theorem-5 aggregation across all archived
     `rem_sleep_3hop_smollm2-1.7b_thm5_s*.json` runs in `wonm-v2/results/`:
     per-seed summaries, across-seed Mean +/- SD (`ddof=1` sample SD when
     `n_seeds >= 2`), pooled counts with Wilson 95% CIs, pooled multi-seed
     Depth-3 ROC/AUROC, and Corollary 5.1 `tau_hop2 = 1.0 -> 3.0` grid shift.

Usage:
  python3 wonm-v2/analyze_theorem5_depth3.py --self-test
  python3 wonm-v2/analyze_theorem5_depth3.py
  python3 wonm-v2/analyze_theorem5_depth3.py \\
    --loose wonm-v2/results/rem_sleep_3hop_smollm2-1.7b_s42.json \\
    --tight wonm-v2/results/rem_sleep_3hop_smollm2-1.7b_thm5_s42.json \\
    --out wonm-v2/results/theorem5_depth3_ablation.json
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
DEFAULT_LOOSE = SCRIPT_DIR / "results" / "rem_sleep_3hop_smollm2-1.7b_s42.json"
DEFAULT_TIGHT = SCRIPT_DIR / "results" / "rem_sleep_3hop_smollm2-1.7b_thm5_s42.json"
DEFAULT_OUT = SCRIPT_DIR / "results" / "theorem5_depth3_ablation.json"
DEFAULT_MULTISEED_GLOB = "rem_sleep_3hop_smollm2-1.7b_thm5_s*.json"

TAU_M3_GRID = (2.5, 3.5, 4.5, 5.0, 5.5, 6.0, 6.5)
TAU_H3_GRID = (0.10, 0.20, 0.25, 0.40, 0.60, 0.85)
TAU_HOP2_GRID = (1.0, 2.0, 3.0, 4.0)

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b")
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)
_REJECT_ANSWERS = frozenset({"unknown", "none", "na", "n a", "null", "unassigned"})


def normalize_answer(s: str) -> str:
    """Exact match to rem_sleep_2hop.normalize_answer (no external imports)."""
    s = s.lower().translate(_PUNCT_TABLE)
    s = _ARTICLES_RE.sub(" ", s)
    return " ".join(s.split())


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score 95% confidence interval for a binomial proportion (in [0, 1])."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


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


def fisher_exact_2x2(a: int, b: int, c: int, d: int) -> dict[str, Any]:
    """
    Exact two-sided Fisher's exact test on 2x2 table:
      [[a, b],
       [c, d]]
    Matches scipy.stats.fisher_exact([[a, b], [c, d]], alternative='two-sided').
    """
    r1 = a + b
    r2 = c + d
    c1 = a + c
    n = r1 + r2
    if n == 0:
        return {"p_value": 1.0, "odds_ratio": None, "risk_diff": 0.0, "table": [[a, b], [c, d]]}
    lo = max(0, c1 - r2)
    hi = min(r1, c1)
    p_obs = math.exp(_log_hypergeom_pmf(a, r1, r2, c1, n))
    cutoff = p_obs * (1.0 + 1e-12)
    p_two = 0.0
    for x in range(lo, hi + 1):
        px = math.exp(_log_hypergeom_pmf(x, r1, r2, c1, n))
        if px <= cutoff:
            p_two += px
    p_two = min(1.0, max(0.0, p_two))

    if b == 0 or c == 0:
        odds_ratio: Optional[float] = None
        or_haldane = ((a + 0.5) * (d + 0.5)) / ((b + 0.5) * (c + 0.5))
    else:
        odds_ratio = (a * d) / (b * c)
        or_haldane = odds_ratio

    p1 = (a / r1) if r1 > 0 else 0.0
    p2 = (c / r2) if r2 > 0 else 0.0
    return {
        "table": [[a, b], [c, d]],
        "p_value": p_two,
        "odds_ratio": None if odds_ratio is None else round(odds_ratio, 6),
        "odds_ratio_haldane_05": round(or_haldane, 6),
        "rate_row1_pct": round(100.0 * p1, 4),
        "rate_row2_pct": round(100.0 * p2, 4),
        "risk_diff_pp": round(100.0 * (p2 - p1), 4),
    }


def mcnemar_exact_paired(n_10: int, n_01: int) -> dict[str, Any]:
    """Exact two-sided binomial McNemar test on discordant counts (n_10, n_01)."""
    n_disc = n_10 + n_01
    if n_disc == 0:
        return {"n_10": n_10, "n_01": n_01, "n_discordant": 0, "p_value": 1.0}
    k = min(n_10, n_01)
    tail = sum(math.comb(n_disc, i) for i in range(k + 1)) / (2.0**n_disc)
    p_two = min(1.0, 2.0 * tail)
    return {
        "n_10": n_10,
        "n_01": n_01,
        "n_discordant": n_disc,
        "p_value": p_two,
    }


def exact_roc_pr(y_true: list[int], scores: list[float]) -> dict[str, Any]:
    """
    Exact tie-aware ROC AUROC, step Average Precision (AUPRC), and TPR@FPR.
    Higher score predicts positive class (y == 1). Non-finite scores are treated
    as strictly worse than all finite scores (-inf).
    """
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
            "tpr_at_0pct_fpr": None,
            "tpr_at_1pct_fpr": None,
            "tpr_at_5pct_fpr": None,
            "best_f1": None,
        }

    pairs: list[tuple[float, int]] = []
    for y, s in zip(y_true, scores, strict=True):
        val = float(s) if (s is not None and math.isfinite(float(s))) else float("-inf")
        pairs.append((val, int(y)))
    pairs.sort(key=lambda t: t[0], reverse=True)

    # Group by exact tied score values to match exact trapezoidal ROC and step-AP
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
    best_f1_thresh = float("-inf")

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
            best_f1_thresh = sc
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
        "best_f1_threshold": None if not math.isfinite(best_f1_thresh) else round(best_f1_thresh, 4),
    }


def eval_depth3_gate(
    row: dict[str, Any],
    min_logp: float,
    min_margin: float,
    max_entropy: float,
    min_hop2_margin: float,
) -> bool:
    """
    Bit-exact replay of `rem_sleep_2hop.is_confident_rem_chain` on a Sleep-3
    `probe_rows` entry carrying `c_hat`, `d_hat`, `hop2_confidence`, `hop3_confidence`.
    """
    h2 = row.get("hop2_confidence")
    h3 = row.get("hop3_confidence")
    if not isinstance(h2, dict) or not isinstance(h3, dict):
        return False
    req_keys = ("mean_logp", "min_margin", "first_margin", "mean_entropy")
    for conf in (h2, h3):
        for k in req_keys:
            val = conf.get(k)
            if val is None or not math.isfinite(float(val)):
                return False
    c_hat = str(row.get("c_hat", "")).strip()
    d_hat = str(row.get("d_hat", "")).strip()
    if not c_hat or not d_hat:
        return False
    if len(c_hat.split()) > 3 or len(d_hat.split()) > 3:
        return False
    d_low = normalize_answer(d_hat)
    if not d_low or d_low in _REJECT_ANSWERS:
        return False
    if normalize_answer(c_hat) == d_low:
        return False
    if float(h2["first_margin"]) < min_hop2_margin:
        return False
    return (
        float(h3["mean_logp"]) >= min_logp
        and float(h3["min_margin"]) >= min_margin
        and float(h3["mean_entropy"]) <= max_entropy
    )


def _extract_run_summary(data: dict[str, Any], label: str) -> dict[str, Any]:
    cfg = data.get("config", {})
    arm = data["arms"]["rem_sleep_wonm"]
    s2 = arm["sleep2_event"]["rem_audit"]
    s3 = arm["sleep3_event"]["rem_audit"]
    fin = arm["final"]
    splits = fin["em_by_rem_split"]
    post_s2 = arm.get("post_sleep2", {})
    pre_s3 = arm.get("pre_sleep3")

    n_unlinked = int(s3["n_unlinked_probed"])
    n_false = int(s3["n_false_chains_accepted"])
    n_acc = int(s3["n_accepted"])
    n_joint = int(s3["n_joint_exact_accepted"])
    n_cons_probed = int(s3["n_consolidated_linked_probed"])
    n_cons_acc = int(s3["n_consolidated_true_accepted"])
    n_held_acc = int(s3["n_heldout_true_accepted"])

    rows3 = s3.get("probe_rows", [])
    n_hp_false = sum(1 for r in rows3 if r.get("kind") == "hard_pact" and r.get("accepted"))
    n_hc_false = sum(1 for r in rows3 if r.get("kind") == "hard_city" and r.get("accepted"))
    n_cd_false = sum(1 for r in rows3 if r.get("kind") == "code" and r.get("accepted"))

    fcr_lo, fcr_hi = wilson_ci(n_false, n_unlinked)
    prec_lo, prec_hi = wilson_ci(n_joint, n_acc)
    rec_lo, rec_hi = wilson_ci(n_cons_acc, n_cons_probed)

    cons_ad_direct_pct = float(splits["rem_consolidated_20"]["ad_direct_em"])
    cons_ad_para_pct = float(splits["rem_consolidated_20"]["ad_para_direct_em"])
    cons_ad_direct_n = round(cons_ad_direct_pct * n_cons_probed / 100.0)
    cons_ad_para_n = round(cons_ad_para_pct * n_cons_probed / 100.0)
    acc_cons_ad_direct_pct = round(100.0 * cons_ad_direct_n / n_cons_acc, 2) if n_cons_acc > 0 else 0.0
    acc_cons_ad_para_pct = round(100.0 * cons_ad_para_n / n_cons_acc, 2) if n_cons_acc > 0 else 0.0

    thresholds = s3.get("thresholds") or {
        "min_logp": cfg.get("rem3_min_logp", cfg.get("rem_min_logp", -0.35)),
        "min_margin": cfg.get("rem3_min_margin", cfg.get("rem_min_margin", 2.5)),
        "max_entropy": cfg.get("rem3_max_entropy", cfg.get("rem_max_entropy", 0.85)),
        "min_hop2_margin": cfg.get("rem3_min_hop2_margin", cfg.get("rem_min_hop1_margin", 1.0)),
    }

    summary: dict[str, Any] = {
        "label": label,
        "model": data.get("model"),
        "seed": cfg.get("seed"),
        "sleep3_thresholds": thresholds,
        "sleep2": {
            "n_probed": int(s2["n_probed"]),
            "n_accepted": int(s2["n_accepted"]),
            "n_false_chains": int(s2["n_false_chains_accepted"]),
            "false_chain_rate_pct": float(s2["false_chain_rate_pct"]),
            "joint_precision_pct": float(s2["joint_precision_pct"]),
            "true_chain_recall_pct": float(s2["true_chain_recall_pct"]),
        },
        "sleep3": {
            "n_probed": int(s3["n_probed"]),
            "n_accepted": n_acc,
            "n_consolidated_probed": n_cons_probed,
            "n_consolidated_accepted": n_cons_acc,
            "n_heldout_accepted": n_held_acc,
            "n_joint_exact_accepted": n_joint,
            "true_chain_recall_pct": round(100.0 * n_cons_acc / n_cons_probed, 2) if n_cons_probed else 0.0,
            "true_chain_recall_ci95_pct": [round(100.0 * rec_lo, 2), round(100.0 * rec_hi, 2)],
            "joint_precision_pct": round(100.0 * n_joint / n_acc, 2) if n_acc else 0.0,
            "joint_precision_ci95_pct": [round(100.0 * prec_lo, 2), round(100.0 * prec_hi, 2)],
            "n_unlinked_probed": n_unlinked,
            "n_false_chains_accepted": n_false,
            "false_chain_rate_pct": round(100.0 * n_false / n_unlinked, 2) if n_unlinked else 0.0,
            "false_chain_rate_ci95_pct": [round(100.0 * fcr_lo, 2), round(100.0 * fcr_hi, 2)],
            "false_by_distractor_type": {
                "hard_pact": {"n_false": n_hp_false, "n_probed": int(s3["n_hard_pact_probed"]), "pct": round(100.0 * n_hp_false / int(s3["n_hard_pact_probed"]), 2)},
                "hard_city": {"n_false": n_hc_false, "n_probed": int(s3["n_hard_city_probed"]), "pct": round(100.0 * n_hc_false / int(s3["n_hard_city_probed"]), 2)},
                "code": {"n_false": n_cd_false, "n_probed": int(s3["n_code_probed"]), "pct": round(100.0 * n_cd_false / int(s3["n_code_probed"]), 2)},
            },
            "dist_separation": s3.get("dist_separation", {}),
            "n_rem_dreams": int(arm["sleep3_event"]["n_rem_dreams"]),
            "n_total_dreams": int(arm["sleep3_event"]["n_total_dreams"]),
        },
        "final": {
            "ad_direct_em_all30_pct": float(splits["all_30"]["ad_direct_em"]),
            "ad_para_em_all30_pct": float(splits["all_30"]["ad_para_direct_em"]),
            "ad_direct_em_cons20_pct": cons_ad_direct_pct,
            "ad_direct_em_cons20_n": cons_ad_direct_n,
            "ad_para_em_cons20_pct": cons_ad_para_pct,
            "ad_para_em_cons20_n": cons_ad_para_n,
            "ad_direct_em_on_accepted_cons_pct": acc_cons_ad_direct_pct,
            "ad_para_em_on_accepted_cons_pct": acc_cons_ad_para_pct,
            "ad_direct_em_heldout10_pct": float(splits["rem_heldout_10"]["ad_direct_em"]),
            "ad_para_em_heldout10_pct": float(splits["rem_heldout_10"]["ad_para_direct_em"]),
            "ac_direct_em_all30_pct": float(splits["all_30"]["ac_direct_em"]),
            "ac_direct_em_cons20_pct": float(splits["rem_consolidated_20"]["ac_direct_em"]),
            "ac_direct_em_post_sleep2_all30_pct": float(post_s2.get("ac_direct_em", 0.0)),
            "ab_em_pct": float(fin["ab_em"]),
            "bc_em_pct": float(fin["bc_em"]),
            "cd_em_pct": float(fin["cd_em"]),
            "mmlu_285_pct": float(fin["mmlu_285_pct"]),
            "wt_ppl": float(fin["wt_ppl"]),
            "wt_kl": float(fin["wt_kl"]),
        },
    }
    if isinstance(pre_s3, dict) and "em_by_rem_split" in pre_s3:
        ps3_splits = pre_s3["em_by_rem_split"]
        summary["pre_sleep3"] = {
            "ad_direct_em_all30_pct": float(ps3_splits["all_30"]["ad_direct_em"]),
            "ad_direct_em_cons20_pct": float(ps3_splits["rem_consolidated_20"]["ad_direct_em"]),
            "ac_direct_em_all30_pct": float(ps3_splits["all_30"]["ac_direct_em"]),
            "ac_direct_em_cons20_pct": float(ps3_splits["rem_consolidated_20"]["ac_direct_em"]),
            "cd_em_pct": float(pre_s3.get("cd_em", 0.0)),
            "wt_kl": float(pre_s3.get("wt_kl", 0.0)),
        }
    if "nrem_sleep_only" in data.get("arms", {}):
        nrem_fin = data["arms"]["nrem_sleep_only"]["final"]
        nrem_sp = nrem_fin["em_by_rem_split"]
        summary["nrem_control"] = {
            "ad_direct_em_cons20_pct": float(nrem_sp["rem_consolidated_20"]["ad_direct_em"]),
            "ad_para_em_cons20_pct": float(nrem_sp["rem_consolidated_20"]["ad_para_direct_em"]),
            "ac_direct_em_all30_pct": float(nrem_sp["all_30"]["ac_direct_em"]),
            "mmlu_285_pct": float(nrem_fin["mmlu_285_pct"]),
            "wt_kl": float(nrem_fin["wt_kl"]),
        }
    return summary


def _summarize_group_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def _vals(conf_key: str, metric_key: str) -> list[float]:
        out: list[float] = []
        for r in rows:
            c = r.get(conf_key)
            if isinstance(c, dict) and c.get(metric_key) is not None and math.isfinite(float(c[metric_key])):
                out.append(float(c[metric_key]))
        return out

    def _stats(xs: list[float]) -> dict[str, Optional[float]]:
        if not xs:
            return {"mean": None, "median": None, "min": None, "max": None}
        return {
            "mean": round(statistics.mean(xs), 4),
            "median": round(statistics.median(xs), 4),
            "min": round(min(xs), 4),
            "max": round(max(xs), 4),
        }

    return {
        "n_rows": len(rows),
        "n_accepted": sum(1 for r in rows if r.get("accepted")),
        "n_parent_accepted": sum(1 for r in rows if r.get("parent_accepted")),
        "hop2_first_margin": _stats(_vals("hop2_confidence", "first_margin")),
        "hop2_mean_entropy": _stats(_vals("hop2_confidence", "mean_entropy")),
        "hop3_min_margin": _stats(_vals("hop3_confidence", "min_margin")),
        "hop3_mean_entropy": _stats(_vals("hop3_confidence", "mean_entropy")),
        "hop3_mean_logp": _stats(_vals("hop3_confidence", "mean_logp")),
    }


def _score_extractors() -> dict[str, Any]:
    def _f(conf: Any, key: str, default: float) -> float:
        if isinstance(conf, dict) and conf.get(key) is not None and math.isfinite(float(conf[key])):
            return float(conf[key])
        return default

    return {
        "neg_hop3_entropy": lambda r: -_f(r.get("hop3_confidence"), "mean_entropy", float("inf")),
        "hop3_min_margin": lambda r: _f(r.get("hop3_confidence"), "min_margin", float("-inf")),
        "hop3_mean_logp": lambda r: _f(r.get("hop3_confidence"), "mean_logp", float("-inf")),
        "hop2_first_margin": lambda r: _f(r.get("hop2_confidence"), "first_margin", float("-inf")),
        "joint_min_margin": lambda r: min(
            _f(r.get("hop2_confidence"), "first_margin", float("-inf")),
            _f(r.get("hop3_confidence"), "min_margin", float("-inf")),
        ),
        "theorem5_composite": lambda r: (
            min(
                _f(r.get("hop2_confidence"), "first_margin", float("-inf")),
                _f(r.get("hop3_confidence"), "min_margin", float("-inf")),
            )
            - 2.0 * _f(r.get("hop3_confidence"), "mean_entropy", float("inf"))
        ),
    }


def analyze_depth3_probe_rows(
    probe_rows: list[dict[str, Any]],
    recorded_thresholds: dict[str, Any],
) -> dict[str, Any]:
    """
    Exact per-origin Depth-3 ROC/AUROC/AUPRC, per-distractor breakdown,
    exact gate replay parity check, and 2D (tau_M3, tau_H3) sensitivity plateau.
    """
    has_conf = bool(probe_rows) and all(
        isinstance(r.get("hop2_confidence"), dict) and isinstance(r.get("hop3_confidence"), dict)
        for r in probe_rows
    )
    if not has_conf:
        return {
            "has_per_origin_confidence": False,
            "n_probe_rows": len(probe_rows),
            "note": "Per-origin hop2_confidence/hop3_confidence fields are absent in this archive.",
        }

    # 1. Exact gate replay verification at recorded thresholds
    rec_logp = float(recorded_thresholds["min_logp"])
    rec_margin = float(recorded_thresholds["min_margin"])
    rec_ent = float(recorded_thresholds["max_entropy"])
    rec_hop2 = float(recorded_thresholds["min_hop2_margin"])
    mismatches = 0
    for r in probe_rows:
        pred = eval_depth3_gate(r, rec_logp, rec_margin, rec_ent, rec_hop2)
        if pred != bool(r.get("accepted")):
            mismatches += 1

    # 2. Group breakdowns
    cons_rows = [r for r in probe_rows if r.get("kind") == "linked" and not r.get("heldout")]
    held_rows = [r for r in probe_rows if r.get("kind") == "linked" and r.get("heldout")]
    hp_rows = [r for r in probe_rows if r.get("kind") == "hard_pact"]
    hc_rows = [r for r in probe_rows if r.get("kind") == "hard_city"]
    cd_rows = [r for r in probe_rows if r.get("kind") == "code"]
    unlinked_rows = hp_rows + hc_rows + cd_rows

    group_stats = {
        "consolidated_linked": _summarize_group_stats(cons_rows),
        "heldout_linked": _summarize_group_stats(held_rows),
        "hard_pact": _summarize_group_stats(hp_rows),
        "hard_city": _summarize_group_stats(hc_rows),
        "code": _summarize_group_stats(cd_rows),
        "all_unlinked": _summarize_group_stats(unlinked_rows),
    }

    # 3. Exact ROC / AUPRC across scopes and distractor subtypes
    extractors = _score_extractors()

    def _eval_scope(pos_rows: list[dict[str, Any]], neg_rows: list[dict[str, Any]], desc: str) -> dict[str, Any]:
        combined = pos_rows + neg_rows
        y = [1] * len(pos_rows) + [0] * len(neg_rows)
        return {
            "description": desc,
            "n_rows": len(combined),
            "n_pos": len(pos_rows),
            "n_neg": len(neg_rows),
            "by_score": {
                sname: exact_roc_pr(y, [fn(r) for r in combined])
                for sname, fn in extractors.items()
            },
        }

    roc_scopes = {
        "consolidated_20_vs_unlinked_75": _eval_scope(
            cons_rows, unlinked_rows, "20 consolidated linked chains vs 75 unlinked distractors"
        ),
        "consolidated_20_vs_rest_85_all_105": _eval_scope(
            cons_rows, held_rows + unlinked_rows, "All 105 Sleep-3 origins: 20 consolidated linked vs 85 non-consolidated"
        ),
        "all_linked_30_vs_unlinked_75_all_105": _eval_scope(
            cons_rows + held_rows, unlinked_rows, "All 105 Sleep-3 origins: 30 linked vs 75 unlinked"
        ),
        "vs_hard_pact_only": _eval_scope(cons_rows, hp_rows, "20 consolidated linked vs 25 hard_pact distractors"),
        "vs_hard_city_only": _eval_scope(cons_rows, hc_rows, "20 consolidated linked vs 25 hard_city distractors"),
        "vs_code_only": _eval_scope(cons_rows, cd_rows, "20 consolidated linked vs 25 code distractors"),
        "vs_heldout_only": _eval_scope(cons_rows, held_rows, "20 consolidated linked vs 10 held-out linked origins"),
    }

    # 4. 2D (tau_M3, tau_H3) sensitivity plateau sweep
    def _sweep_2d(fixed_hop2_margin: float) -> dict[str, Any]:
        cells: list[dict[str, Any]] = []
        n_zero_fcr = 0
        n_prec_ge_90 = 0
        n_f1_ge_85 = 0
        for tm in TAU_M3_GRID:
            for th in TAU_H3_GRID:
                preds = [eval_depth3_gate(r, rec_logp, tm, th, fixed_hop2_margin) for r in probe_rows]
                n_acc = sum(preds)
                n_cons = sum(p and (r.get("kind") == "linked") and (not r.get("heldout")) for p, r in zip(preds, probe_rows, strict=True))
                n_held = sum(p and (r.get("kind") == "linked") and bool(r.get("heldout")) for p, r in zip(preds, probe_rows, strict=True))
                n_joint = sum(p and bool(r.get("joint_exact")) for p, r in zip(preds, probe_rows, strict=True))
                n_hp = sum(p and r.get("kind") == "hard_pact" for p, r in zip(preds, probe_rows, strict=True))
                n_hc = sum(p and r.get("kind") == "hard_city" for p, r in zip(preds, probe_rows, strict=True))
                n_cd = sum(p and r.get("kind") == "code" for p, r in zip(preds, probe_rows, strict=True))
                n_false = n_hp + n_hc + n_cd
                fcr = (100.0 * n_false / len(unlinked_rows)) if unlinked_rows else 0.0
                rec = (100.0 * n_cons / len(cons_rows)) if cons_rows else 0.0
                prec = (100.0 * n_joint / n_acc) if n_acc > 0 else 0.0
                orig_prec = (100.0 * n_cons / n_acc) if n_acc > 0 else 0.0
                orig_f1 = (2.0 * orig_prec * rec / (orig_prec + rec)) if (orig_prec + rec) > 0 else 0.0
                if n_false == 0:
                    n_zero_fcr += 1
                if prec >= 90.0:
                    n_prec_ge_90 += 1
                if orig_f1 >= 85.0:
                    n_f1_ge_85 += 1
                cells.append(
                    {
                        "tau_M3": tm,
                        "tau_H3": th,
                        "tau_hop2": fixed_hop2_margin,
                        "n_accepted": n_acc,
                        "n_consolidated_accepted": n_cons,
                        "n_heldout_accepted": n_held,
                        "n_joint_exact": n_joint,
                        "cons_recall_pct": round(rec, 2),
                        "joint_precision_pct": round(prec, 2),
                        "origin_f1_pct": round(orig_f1, 2),
                        "n_false_unlinked": n_false,
                        "fcr_pct": round(fcr, 2),
                        "n_hard_pact_false": n_hp,
                        "n_hard_city_false": n_hc,
                        "n_code_false": n_cd,
                    }
                )
        return {
            "fixed_min_logp": rec_logp,
            "fixed_min_hop2_margin": fixed_hop2_margin,
            "tau_M3_grid": list(TAU_M3_GRID),
            "tau_H3_grid": list(TAU_H3_GRID),
            "n_cells": len(cells),
            "cells_zero_fcr": n_zero_fcr,
            "cells_joint_prec_ge_90": n_prec_ge_90,
            "cells_origin_f1_ge_85": n_f1_ge_85,
            "cells": cells,
        }

    hop2_sweep: list[dict[str, Any]] = []
    for th2 in TAU_HOP2_GRID:
        preds = [eval_depth3_gate(r, rec_logp, rec_margin, rec_ent, th2) for r in probe_rows]
        n_acc = sum(preds)
        n_cons = sum(p and r.get("kind") == "linked" and not r.get("heldout") for p, r in zip(preds, probe_rows, strict=True))
        n_joint = sum(p and bool(r.get("joint_exact")) for p, r in zip(preds, probe_rows, strict=True))
        n_false = sum(p and r.get("kind") in ("hard_pact", "hard_city", "code") for p, r in zip(preds, probe_rows, strict=True))
        hop2_sweep.append(
            {
                "tau_hop2": th2,
                "tau_M3": rec_margin,
                "tau_H3": rec_ent,
                "n_accepted": n_acc,
                "n_consolidated_accepted": n_cons,
                "n_joint_exact": n_joint,
                "joint_precision_pct": round(100.0 * n_joint / n_acc, 2) if n_acc else 0.0,
                "n_false_unlinked": n_false,
                "fcr_pct": round(100.0 * n_false / len(unlinked_rows), 2) if unlinked_rows else 0.0,
            }
        )

    return {
        "has_per_origin_confidence": True,
        "n_probe_rows": len(probe_rows),
        "recorded_thresholds": recorded_thresholds,
        "gate_exact_parity_verified": mismatches == 0,
        "gate_parity_mismatches": mismatches,
        "group_confidence_stats": group_stats,
        "roc_pr_scopes": roc_scopes,
        "plateau_2d_at_recorded_hop2": _sweep_2d(rec_hop2),
        "plateau_2d_at_legacy_hop2_1_0": _sweep_2d(1.0),
        "hop2_margin_ablation": hop2_sweep,
    }


def _parse_seed_from_path(path: Path) -> int:
    m = re.search(r"_s(\d+)\.json$", path.name)
    return int(m.group(1)) if m else 0


def _is_complete_3hop_payload(data: dict[str, Any]) -> bool:
    arms = data.get("arms")
    if not isinstance(arms, dict):
        return False
    rem = arms.get("rem_sleep_wonm")
    if not isinstance(rem, dict):
        return False
    s2 = (rem.get("sleep2_event") or {}).get("rem_audit")
    s3 = (rem.get("sleep3_event") or {}).get("rem_audit")
    fin = rem.get("final")
    return isinstance(s2, dict) and isinstance(s3, dict) and isinstance(fin, dict) and isinstance(fin.get("em_by_rem_split"), dict)


def discover_theorem5_seed_files(
    results_dir: Path,
    pattern: str = DEFAULT_MULTISEED_GLOB,
    include_paths: Optional[list[Path]] = None,
) -> list[Path]:
    """Discover and numerically sort completed Theorem-5 tight-gate seed JSONs."""
    candidates: dict[Path, Path] = {}
    if results_dir.exists():
        for p in results_dir.glob(pattern):
            if p.is_file():
                candidates[p.resolve()] = p
    for p in include_paths or []:
        if p.is_file():
            candidates[p.resolve()] = p
    valid: list[Path] = []
    for p in candidates.values():
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if _is_complete_3hop_payload(payload):
            valid.append(p)
    valid.sort(key=lambda p: (_parse_seed_from_path(p), p.name))
    return valid


def _mean_sd_summary(values_by_seed: dict[str, float], digits: int = 4) -> dict[str, Any]:
    """Compute across-seed mean, sample SD (ddof=1 when n >= 2, else None), min, max."""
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


def _fixed_leaf_hop2_counts(
    probe_rows: list[dict[str, Any]],
    min_logp: float,
    min_margin: float,
    max_entropy: float,
    min_hop2_margin: float,
) -> dict[str, Any]:
    preds = [eval_depth3_gate(r, min_logp, min_margin, max_entropy, min_hop2_margin) for r in probe_rows]
    n_acc = sum(preds)
    n_cons = sum(p and r.get("kind") == "linked" and not r.get("heldout") for p, r in zip(preds, probe_rows, strict=True))
    n_joint = sum(p and bool(r.get("joint_exact")) for p, r in zip(preds, probe_rows, strict=True))
    n_false = sum(p and r.get("kind") in ("hard_pact", "hard_city", "code") for p, r in zip(preds, probe_rows, strict=True))
    n_unlinked = sum(1 for r in probe_rows if r.get("kind") in ("hard_pact", "hard_city", "code"))
    return {
        "n_accepted": n_acc,
        "n_consolidated_retained": n_cons,
        "n_joint_exact": n_joint,
        "n_false_unlinked": n_false,
        "fcr_pct": round(100.0 * n_false / n_unlinked, 2) if n_unlinked else 0.0,
        "joint_precision_pct": round(100.0 * n_joint / n_acc, 2) if n_acc else 0.0,
    }


def aggregate_multiseed_theorem5(
    seed_runs: list[tuple[str, dict[str, Any]]],
) -> dict[str, Any]:
    """
    Aggregate all completed Theorem-5 tight-gate seed runs (`s42`, `s123`, `s777`, ...).

    Computes:
      - Per-seed summaries, ROC/AUROC, and 42-cell Corollary 5.1 grid shifts
      - Across-seed Mean +/- SD (`ddof=1` sample SD when `n_seeds >= 2`, else `None`)
      - Pooled counts with Wilson 95% CIs across all runs
      - Pooled multi-seed Depth-3 ROC/AUROC across `n_seeds * 105` probe rows
      - Multi-seed Corollary 5.1 `tau_hop2 = 1.0 -> 3.0` zero-FCR grid shift
    """
    ordered: list[tuple[int, str, dict[str, Any]]] = []
    for src, payload in seed_runs:
        cfg_seed = (payload.get("config") or {}).get("seed")
        if cfg_seed is not None:
            seed_val = int(cfg_seed)
        else:
            seed_val = _parse_seed_from_path(Path(src))
        ordered.append((seed_val, src, payload))
    ordered.sort(key=lambda t: (t[0], t[1]))

    per_seed_records: list[dict[str, Any]] = []
    metric_series: dict[str, dict[str, float]] = {
        "cons_ad_direct_em_pct": {},
        "cons_ad_para_em_pct": {},
        "ad_direct_em_all30_pct": {},
        "ad_para_em_all30_pct": {},
        "heldout_ad_direct_em_pct": {},
        "heldout_ad_para_em_pct": {},
        "ac_retention_all30_pct": {},
        "fcr_pct": {},
        "hard_pact_fcr_pct": {},
        "hard_city_fcr_pct": {},
        "code_fcr_pct": {},
        "joint_precision_pct": {},
        "cons_recall_pct": {},
        "mmlu_285_pct": {},
        "wt_ppl": {},
        "wt_kl": {},
        "nrem_ad_direct_em_cons20_pct": {},
        "nrem_ad_para_em_cons20_pct": {},
        "auroc_theorem5_composite_20v75": {},
        "auroc_neg_hop3_entropy_20v75": {},
        "cells_zero_fcr_hop2_1_0": {},
        "cells_zero_fcr_hop2_tight": {},
        "cells_prec_ge_90_hop2_1_0": {},
        "cells_prec_ge_90_hop2_tight": {},
    }

    pooled_rows: list[dict[str, Any]] = []
    per_seed_cor51: list[dict[str, Any]] = []
    recorded_thresholds: Optional[dict[str, Any]] = None

    tot_probed = 0
    tot_unlinked = 0
    tot_false = 0
    tot_hp_false = 0
    tot_hp_probed = 0
    tot_hc_false = 0
    tot_hc_probed = 0
    tot_cd_false = 0
    tot_cd_probed = 0
    tot_acc = 0
    tot_joint = 0
    tot_cons_probed = 0
    tot_cons_acc = 0
    tot_cons_ad_dir = 0
    tot_cons_ad_para = 0
    tot_nrem_cons_probed = 0
    tot_nrem_cons_ad_dir = 0
    tot_nrem_cons_ad_para = 0

    for seed_val, src, payload in ordered:
        skey = f"s{seed_val}"
        rsum = _extract_run_summary(payload, f"theorem5_{skey}")
        s3 = rsum["sleep3"]
        fin = rsum["final"]
        thr = rsum["sleep3_thresholds"]
        if recorded_thresholds is None:
            recorded_thresholds = dict(thr)

        rows3 = payload["arms"]["rem_sleep_wonm"]["sleep3_event"]["rem_audit"].get("probe_rows", [])
        roc_seed = analyze_depth3_probe_rows(rows3, thr)
        pooled_rows.extend(rows3)

        metric_series["cons_ad_direct_em_pct"][skey] = fin["ad_direct_em_cons20_pct"]
        metric_series["cons_ad_para_em_pct"][skey] = fin["ad_para_em_cons20_pct"]
        metric_series["ad_direct_em_all30_pct"][skey] = fin["ad_direct_em_all30_pct"]
        metric_series["ad_para_em_all30_pct"][skey] = fin["ad_para_em_all30_pct"]
        metric_series["heldout_ad_direct_em_pct"][skey] = fin["ad_direct_em_heldout10_pct"]
        metric_series["heldout_ad_para_em_pct"][skey] = fin["ad_para_em_heldout10_pct"]
        metric_series["ac_retention_all30_pct"][skey] = fin["ac_direct_em_all30_pct"]
        metric_series["fcr_pct"][skey] = s3["false_chain_rate_pct"]
        metric_series["hard_pact_fcr_pct"][skey] = s3["false_by_distractor_type"]["hard_pact"]["pct"]
        metric_series["hard_city_fcr_pct"][skey] = s3["false_by_distractor_type"]["hard_city"]["pct"]
        metric_series["code_fcr_pct"][skey] = s3["false_by_distractor_type"]["code"]["pct"]
        metric_series["joint_precision_pct"][skey] = s3["joint_precision_pct"]
        metric_series["cons_recall_pct"][skey] = s3["true_chain_recall_pct"]
        metric_series["mmlu_285_pct"][skey] = fin["mmlu_285_pct"]
        metric_series["wt_ppl"][skey] = fin["wt_ppl"]
        metric_series["wt_kl"][skey] = fin["wt_kl"]

        if "nrem_control" in rsum:
            nc = rsum["nrem_control"]
            metric_series["nrem_ad_direct_em_cons20_pct"][skey] = nc["ad_direct_em_cons20_pct"]
            metric_series["nrem_ad_para_em_cons20_pct"][skey] = nc["ad_para_em_cons20_pct"]
            tot_nrem_cons_probed += s3["n_consolidated_probed"]
            tot_nrem_cons_ad_dir += round(nc["ad_direct_em_cons20_pct"] * s3["n_consolidated_probed"] / 100.0)
            tot_nrem_cons_ad_para += round(nc["ad_para_em_cons20_pct"] * s3["n_consolidated_probed"] / 100.0)

        tot_probed += s3["n_probed"]
        tot_unlinked += s3["n_unlinked_probed"]
        tot_false += s3["n_false_chains_accepted"]
        tot_hp_false += s3["false_by_distractor_type"]["hard_pact"]["n_false"]
        tot_hp_probed += s3["false_by_distractor_type"]["hard_pact"]["n_probed"]
        tot_hc_false += s3["false_by_distractor_type"]["hard_city"]["n_false"]
        tot_hc_probed += s3["false_by_distractor_type"]["hard_city"]["n_probed"]
        tot_cd_false += s3["false_by_distractor_type"]["code"]["n_false"]
        tot_cd_probed += s3["false_by_distractor_type"]["code"]["n_probed"]
        tot_acc += s3["n_accepted"]
        tot_joint += s3["n_joint_exact_accepted"]
        tot_cons_probed += s3["n_consolidated_probed"]
        tot_cons_acc += s3["n_consolidated_accepted"]
        tot_cons_ad_dir += fin["ad_direct_em_cons20_n"]
        tot_cons_ad_para += fin["ad_para_em_cons20_n"]

        seed_roc_summary: dict[str, Any] = {"has_per_origin_confidence": False}
        if roc_seed.get("has_per_origin_confidence"):
            sc20 = roc_seed["roc_pr_scopes"]["consolidated_20_vs_unlinked_75"]["by_score"]
            p_leg = roc_seed["plateau_2d_at_legacy_hop2_1_0"]
            p_rec = roc_seed["plateau_2d_at_recorded_hop2"]
            auroc_comp = float(sc20["theorem5_composite"]["auroc"])
            auroc_ent = float(sc20["neg_hop3_entropy"]["auroc"])
            metric_series["auroc_theorem5_composite_20v75"][skey] = auroc_comp
            metric_series["auroc_neg_hop3_entropy_20v75"][skey] = auroc_ent
            metric_series["cells_zero_fcr_hop2_1_0"][skey] = float(p_leg["cells_zero_fcr"])
            metric_series["cells_zero_fcr_hop2_tight"][skey] = float(p_rec["cells_zero_fcr"])
            metric_series["cells_prec_ge_90_hop2_1_0"][skey] = float(p_leg["cells_joint_prec_ge_90"])
            metric_series["cells_prec_ge_90_hop2_tight"][skey] = float(p_rec["cells_joint_prec_ge_90"])

            fl_leg = _fixed_leaf_hop2_counts(
                rows3, float(thr["min_logp"]), float(thr["min_margin"]), float(thr["max_entropy"]), 1.0
            )
            fl_rec = _fixed_leaf_hop2_counts(
                rows3, float(thr["min_logp"]), float(thr["min_margin"]), float(thr["max_entropy"]), float(thr["min_hop2_margin"])
            )
            per_seed_cor51.append(
                {
                    "seed": seed_val,
                    "source": src,
                    "n_cells": p_rec["n_cells"],
                    "tau_hop2_legacy": 1.0,
                    "tau_hop2_tight": float(thr["min_hop2_margin"]),
                    "cells_zero_fcr_hop2_1_0": p_leg["cells_zero_fcr"],
                    "cells_zero_fcr_hop2_tight": p_rec["cells_zero_fcr"],
                    "delta_zero_fcr_cells": p_rec["cells_zero_fcr"] - p_leg["cells_zero_fcr"],
                    "cells_prec_ge_90_hop2_1_0": p_leg["cells_joint_prec_ge_90"],
                    "cells_prec_ge_90_hop2_tight": p_rec["cells_joint_prec_ge_90"],
                    "delta_prec_ge_90_cells": p_rec["cells_joint_prec_ge_90"] - p_leg["cells_joint_prec_ge_90"],
                    "fixed_leaf_at_hop2_1_0": fl_leg,
                    "fixed_leaf_at_hop2_tight": fl_rec,
                }
            )
            seed_roc_summary = {
                "has_per_origin_confidence": True,
                "n_probe_rows": roc_seed["n_probe_rows"],
                "gate_exact_parity_verified": roc_seed["gate_exact_parity_verified"],
                "auroc_theorem5_composite_20v75": auroc_comp,
                "auroc_neg_hop3_entropy_20v75": auroc_ent,
                "cells_zero_fcr_hop2_1_0": p_leg["cells_zero_fcr"],
                "cells_zero_fcr_hop2_tight": p_rec["cells_zero_fcr"],
            }

        per_seed_records.append(
            {
                "seed": seed_val,
                "source": src,
                "summary": rsum,
                "roc_and_plateau_summary": seed_roc_summary,
            }
        )

    eff_thr = recorded_thresholds or {
        "min_logp": -0.35,
        "min_margin": 5.5,
        "max_entropy": 0.25,
        "min_hop2_margin": 3.0,
    }
    pooled_roc = analyze_depth3_probe_rows(pooled_rows, eff_thr)

    pooled_cor51: dict[str, Any] = {
        "tau_hop2_legacy": 1.0,
        "tau_hop2_tight": float(eff_thr["min_hop2_margin"]),
        "per_seed": per_seed_cor51,
        "mean_sd_cells_zero_fcr_hop2_1_0": _mean_sd_summary(metric_series["cells_zero_fcr_hop2_1_0"], digits=2),
        "mean_sd_cells_zero_fcr_hop2_tight": _mean_sd_summary(metric_series["cells_zero_fcr_hop2_tight"], digits=2),
        "mean_sd_cells_prec_ge_90_hop2_1_0": _mean_sd_summary(metric_series["cells_prec_ge_90_hop2_1_0"], digits=2),
        "mean_sd_cells_prec_ge_90_hop2_tight": _mean_sd_summary(metric_series["cells_prec_ge_90_hop2_tight"], digits=2),
    }
    if pooled_roc.get("has_per_origin_confidence"):
        pl_leg = pooled_roc["plateau_2d_at_legacy_hop2_1_0"]
        pl_rec = pooled_roc["plateau_2d_at_recorded_hop2"]
        pooled_cor51["pooled_rows_grid"] = {
            "n_probe_rows": pooled_roc["n_probe_rows"],
            "n_cells": pl_rec["n_cells"],
            "cells_zero_fcr_hop2_1_0": pl_leg["cells_zero_fcr"],
            "cells_zero_fcr_hop2_tight": pl_rec["cells_zero_fcr"],
            "delta_zero_fcr_cells": pl_rec["cells_zero_fcr"] - pl_leg["cells_zero_fcr"],
            "cells_fcr_le_5pct_hop2_1_0": sum(1 for c in pl_leg["cells"] if c["fcr_pct"] <= 5.0),
            "cells_fcr_le_5pct_hop2_tight": sum(1 for c in pl_rec["cells"] if c["fcr_pct"] <= 5.0),
            "cells_joint_prec_ge_90_hop2_1_0": pl_leg["cells_joint_prec_ge_90"],
            "cells_joint_prec_ge_90_hop2_tight": pl_rec["cells_joint_prec_ge_90"],
            "delta_joint_prec_ge_90_cells": pl_rec["cells_joint_prec_ge_90"] - pl_leg["cells_joint_prec_ge_90"],
            "fixed_leaf_at_hop2_1_0": _fixed_leaf_hop2_counts(
                pooled_rows, float(eff_thr["min_logp"]), float(eff_thr["min_margin"]), float(eff_thr["max_entropy"]), 1.0
            ),
            "fixed_leaf_at_hop2_tight": _fixed_leaf_hop2_counts(
                pooled_rows,
                float(eff_thr["min_logp"]),
                float(eff_thr["min_margin"]),
                float(eff_thr["max_entropy"]),
                float(eff_thr["min_hop2_margin"]),
            ),
        }

    fcr_lo, fcr_hi = wilson_ci(tot_false, tot_unlinked)
    prec_lo, prec_hi = wilson_ci(tot_joint, tot_acc)
    rec_lo, rec_hi = wilson_ci(tot_cons_acc, tot_cons_probed)
    em_dir_lo, em_dir_hi = wilson_ci(tot_cons_ad_dir, tot_cons_probed)
    em_para_lo, em_para_hi = wilson_ci(tot_cons_ad_para, tot_cons_probed)

    pooled_counts: dict[str, Any] = {
        "n_seeds": len(ordered),
        "n_probed": tot_probed,
        "n_unlinked_probed": tot_unlinked,
        "n_false_chains_accepted": tot_false,
        "false_chain_rate_pct": round(100.0 * tot_false / tot_unlinked, 2) if tot_unlinked else 0.0,
        "false_chain_rate_ci95_pct": [round(100.0 * fcr_lo, 2), round(100.0 * fcr_hi, 2)],
        "false_by_distractor_type": {
            "hard_pact": {
                "n_false": tot_hp_false,
                "n_probed": tot_hp_probed,
                "pct": round(100.0 * tot_hp_false / tot_hp_probed, 2) if tot_hp_probed else 0.0,
            },
            "hard_city": {
                "n_false": tot_hc_false,
                "n_probed": tot_hc_probed,
                "pct": round(100.0 * tot_hc_false / tot_hc_probed, 2) if tot_hc_probed else 0.0,
            },
            "code": {
                "n_false": tot_cd_false,
                "n_probed": tot_cd_probed,
                "pct": round(100.0 * tot_cd_false / tot_cd_probed, 2) if tot_cd_probed else 0.0,
            },
        },
        "n_accepted": tot_acc,
        "n_joint_exact_accepted": tot_joint,
        "joint_precision_pct": round(100.0 * tot_joint / tot_acc, 2) if tot_acc else 0.0,
        "joint_precision_ci95_pct": [round(100.0 * prec_lo, 2), round(100.0 * prec_hi, 2)],
        "n_consolidated_probed": tot_cons_probed,
        "n_consolidated_accepted": tot_cons_acc,
        "cons_recall_pct": round(100.0 * tot_cons_acc / tot_cons_probed, 2) if tot_cons_probed else 0.0,
        "cons_recall_ci95_pct": [round(100.0 * rec_lo, 2), round(100.0 * rec_hi, 2)],
        "cons_ad_direct_em_n": tot_cons_ad_dir,
        "cons_ad_direct_em_pct": round(100.0 * tot_cons_ad_dir / tot_cons_probed, 2) if tot_cons_probed else 0.0,
        "cons_ad_direct_em_ci95_pct": [round(100.0 * em_dir_lo, 2), round(100.0 * em_dir_hi, 2)],
        "cons_ad_para_em_n": tot_cons_ad_para,
        "cons_ad_para_em_pct": round(100.0 * tot_cons_ad_para / tot_cons_probed, 2) if tot_cons_probed else 0.0,
        "cons_ad_para_em_ci95_pct": [round(100.0 * em_para_lo, 2), round(100.0 * em_para_hi, 2)],
    }
    if tot_nrem_cons_probed > 0:
        pooled_counts["nrem_cons_ad_direct_em_n"] = tot_nrem_cons_ad_dir
        pooled_counts["nrem_cons_ad_direct_em_pct"] = round(100.0 * tot_nrem_cons_ad_dir / tot_nrem_cons_probed, 2)
        pooled_counts["nrem_cons_ad_para_em_n"] = tot_nrem_cons_ad_para
        pooled_counts["nrem_cons_ad_para_em_pct"] = round(100.0 * tot_nrem_cons_ad_para / tot_nrem_cons_probed, 2)

    metrics_mean_sd = {
        k: _mean_sd_summary(v, digits=5 if k == "wt_kl" else (4 if ("auroc" in k or k == "wt_ppl") else 2))
        for k, v in metric_series.items()
        if v
    }

    return {
        "n_seeds": len(ordered),
        "seeds": [t[0] for t in ordered],
        "sources": [t[1] for t in ordered],
        "sd_definition": "sample standard deviation (ddof=1) across completed training seeds when n_seeds >= 2, else null",
        "scope_note": (
            f"Aggregates {len(ordered)} Theorem-5 tight-gate training seed(s) sharing the same 105-origin "
            "Depth-3 benchmark graph. Pooled ROC and counts pool repeated seed observations over that graph."
        ),
        "metrics_mean_sd": metrics_mean_sd,
        "pooled_counts": pooled_counts,
        "corollary51_grid_shift": pooled_cor51,
        "pooled_depth3_roc_and_plateau": pooled_roc,
        "per_seed": per_seed_records,
    }


def analyze_theorem5_depth3(
    loose_data: dict[str, Any],
    tight_data: dict[str, Any],
    loose_source: str = "results/rem_sleep_3hop_smollm2-1.7b_s42.json",
    tight_source: str = "results/rem_sleep_3hop_smollm2-1.7b_thm5_s42.json",
    multiseed_runs: Optional[list[tuple[str, dict[str, Any]]]] = None,
) -> dict[str, Any]:
    """Compute complete paired Loose vs Theorem-5 Tight ablation + Depth-3 ROC/plateau."""
    loose_sum = _extract_run_summary(loose_data, "loose_depth2_defaults")
    tight_sum = _extract_run_summary(tight_data, "theorem5_depth3_tight")

    ls3 = loose_sum["sleep3"]
    ts3 = tight_sum["sleep3"]

    # Exact 2x2 Fisher tests
    fcr_fisher = fisher_exact_2x2(
        ls3["n_false_chains_accepted"],
        ls3["n_unlinked_probed"] - ls3["n_false_chains_accepted"],
        ts3["n_false_chains_accepted"],
        ts3["n_unlinked_probed"] - ts3["n_false_chains_accepted"],
    )
    prec_fisher = fisher_exact_2x2(
        ls3["n_joint_exact_accepted"],
        ls3["n_accepted"] - ls3["n_joint_exact_accepted"],
        ts3["n_joint_exact_accepted"],
        ts3["n_accepted"] - ts3["n_joint_exact_accepted"],
    )

    # Exact paired origin-level McNemar test on matched q1 origins across the 75 distractors
    loose_rows = loose_data["arms"]["rem_sleep_wonm"]["sleep3_event"]["rem_audit"].get("probe_rows", [])
    tight_rows = tight_data["arms"]["rem_sleep_wonm"]["sleep3_event"]["rem_audit"].get("probe_rows", [])
    loose_by_q = {r["q1"]: r for r in loose_rows if "q1" in r}
    tight_by_q = {r["q1"]: r for r in tight_rows if "q1" in r}
    shared_unlinked = [
        q for q in sorted(set(loose_by_q) & set(tight_by_q))
        if loose_by_q[q].get("kind") in ("hard_pact", "hard_city", "code")
    ]
    n_10 = sum(1 for q in shared_unlinked if bool(loose_by_q[q].get("accepted")) and not bool(tight_by_q[q].get("accepted")))
    n_01 = sum(1 for q in shared_unlinked if not bool(loose_by_q[q].get("accepted")) and bool(tight_by_q[q].get("accepted")))
    fcr_mcnemar = mcnemar_exact_paired(n_10, n_01)

    per_distractor_fisher: dict[str, Any] = {}
    for dtype in ("hard_pact", "hard_city", "code"):
        ld = ls3["false_by_distractor_type"][dtype]
        td = ts3["false_by_distractor_type"][dtype]
        per_distractor_fisher[dtype] = fisher_exact_2x2(
            ld["n_false"],
            ld["n_probed"] - ld["n_false"],
            td["n_false"],
            td["n_probed"] - td["n_false"],
        )

    deltas = {
        "fcr_delta_pp": round(ts3["false_chain_rate_pct"] - ls3["false_chain_rate_pct"], 2),
        "joint_precision_delta_pp": round(ts3["joint_precision_pct"] - ls3["joint_precision_pct"], 2),
        "cons_recall_delta_pp": round(ts3["true_chain_recall_pct"] - ls3["true_chain_recall_pct"], 2),
        "ac_retention_all30_delta_pp": round(
            tight_sum["final"]["ac_direct_em_all30_pct"] - loose_sum["final"]["ac_direct_em_all30_pct"], 2
        ),
        "ac_retention_cons20_delta_pp": round(
            tight_sum["final"]["ac_direct_em_cons20_pct"] - loose_sum["final"]["ac_direct_em_cons20_pct"], 2
        ),
        "mmlu_delta_pp": round(
            tight_sum["final"]["mmlu_285_pct"] - loose_sum["final"]["mmlu_285_pct"], 2
        ),
        "wt_kl_delta": round(tight_sum["final"]["wt_kl"] - loose_sum["final"]["wt_kl"], 5),
    }

    depth3_roc = analyze_depth3_probe_rows(tight_rows, tight_sum["sleep3_thresholds"])
    eff_multiseed = multiseed_runs if multiseed_runs else [(tight_source, tight_data)]
    multiseed_block = aggregate_multiseed_theorem5(eff_multiseed)

    return {
        "version": "theorem5_depth3_ablation_v1",
        "model": tight_sum["model"] or loose_sum["model"],
        "seed": tight_sum["seed"],
        "sources": {
            "loose": loose_source,
            "tight": tight_source,
            "multiseed_tight": multiseed_block["sources"],
        },
        "paired_ablation": {
            "loose": loose_sum,
            "tight": tight_sum,
            "deltas_tight_minus_loose": deltas,
            "hypothesis_tests": {
                "sleep3_fcr_fisher_exact": fcr_fisher,
                "sleep3_fcr_paired_mcnemar_75_unlinked": {
                    "n_shared_unlinked": len(shared_unlinked),
                    **fcr_mcnemar,
                },
                "sleep3_joint_precision_fisher_exact": prec_fisher,
                "sleep3_fcr_by_distractor_fisher": per_distractor_fisher,
            },
        },
        "depth3_per_origin_roc_and_plateau": depth3_roc,
        "multiseed_theorem5": multiseed_block,
    }


def analyze_theorem5_workspace(
    loose_path: Path = DEFAULT_LOOSE,
    tight_path: Path = DEFAULT_TIGHT,
    results_dir: Optional[Path] = None,
    multiseed_glob: str = DEFAULT_MULTISEED_GLOB,
) -> dict[str, Any]:
    """Load Seed-42 loose/tight plus all discovered Theorem-5 seeds in `results_dir`."""
    res_dir = results_dir or tight_path.parent
    loose_data = json.loads(loose_path.read_text(encoding="utf-8"))
    tight_data = json.loads(tight_path.read_text(encoding="utf-8"))
    seed_files = discover_theorem5_seed_files(
        res_dir,
        pattern=multiseed_glob,
        include_paths=[tight_path],
    )
    seed_runs: list[tuple[str, dict[str, Any]]] = []
    for p in seed_files:
        payload = tight_data if p.resolve() == tight_path.resolve() else json.loads(p.read_text(encoding="utf-8"))
        seed_runs.append((f"results/{p.name}", payload))
    return analyze_theorem5_depth3(
        loose_data,
        tight_data,
        loose_source=f"results/{loose_path.name}",
        tight_source=f"results/{tight_path.name}",
        multiseed_runs=seed_runs,
    )


def _make_synthetic_3hop_payload(
    tight: bool,
    seed: int = 42,
    n_sharp_cons: int = 16,
    n_hard_city_leak_tight: int = 0,
    mmlu_pct: Optional[float] = None,
    wt_kl: Optional[float] = None,
) -> dict[str, Any]:
    """Deterministic 105-origin synthetic payload solely for `--self-test`."""
    thr = (
        {"min_logp": -0.35, "min_margin": 5.5, "max_entropy": 0.25, "min_hop2_margin": 3.0}
        if tight
        else {"min_logp": -0.35, "min_margin": 2.5, "max_entropy": 0.85, "min_hop2_margin": 1.0}
    )
    rows: list[dict[str, Any]] = []

    def _mk_conf(logp: float, margin: float, ent: float, first_margin: Optional[float] = None) -> dict[str, float]:
        return {
            "mean_logp": logp,
            "min_margin": margin,
            "first_margin": margin if first_margin is None else first_margin,
            "mean_entropy": ent,
        }

    # 20 consolidated linked chains: n_sharp_cons very sharp (accepted under tight), remainder moderate
    for i in range(20):
        sharp = i < n_sharp_cons
        h2 = _mk_conf(-0.01 if sharp else -0.15, 6.2 if sharp else 2.2, 0.03 if sharp else 0.35)
        h3 = _mk_conf(-0.005 if sharp else -0.18, 7.1 if sharp else 4.2, 0.03 if sharp else 0.42)
        row = {
            "q1": f"In which city is LinkedOrg{i:02d} headquartered?",
            "subject_a": f"LinkedOrg{i:02d}",
            "kind": "linked",
            "heldout": False,
            "parent_accepted": True,
            "c_hat": f"Pact{i:02d}",
            "d_hat": f"Coin{i:02d}",
            "c_exact": True,
            "d_exact": True,
            "joint_exact": True,
            "hop2_confidence": h2,
            "hop3_confidence": h3,
        }
        row["accepted"] = eval_depth3_gate(row, thr["min_logp"], thr["min_margin"], thr["max_entropy"], thr["min_hop2_margin"])
        rows.append(row)

    # 10 held-out linked origins: 1 accepted under tight, 6 accepted under loose
    for i in range(10):
        if i == 0:
            h2 = _mk_conf(-0.05, 4.1, 0.12)
            h3 = _mk_conf(-0.08, 5.8, 0.18)
        elif i < 6:
            h2 = _mk_conf(-0.18, 2.0, 0.45)
            h3 = _mk_conf(-0.20, 3.6, 0.55)
        else:
            h2 = _mk_conf(-0.65, 0.8, 1.40)
            h3 = _mk_conf(-0.72, 0.9, 1.50)
        row = {
            "q1": f"In which city is HeldOrg{i:02d} headquartered?",
            "subject_a": f"HeldOrg{i:02d}",
            "kind": "linked",
            "heldout": True,
            "parent_accepted": True,
            "c_hat": f"WrongPact{i:02d}",
            "d_hat": f"WrongCoin{i:02d}",
            "c_exact": False,
            "d_exact": False,
            "joint_exact": False,
            "hop2_confidence": h2,
            "hop3_confidence": h3,
        }
        row["accepted"] = eval_depth3_gate(row, thr["min_logp"], thr["min_margin"], thr["max_entropy"], thr["min_hop2_margin"])
        rows.append(row)

    # 25 hard_city distractors: optional tight leaks + moderate ancestral-margin leaks (hop2 in [1.0, 3.0))
    for i in range(25):
        if tight and i < n_hard_city_leak_tight:
            h2 = _mk_conf(-0.08, 3.4, 0.14)
            h3 = _mk_conf(-0.09, 5.7, 0.21)
        elif i < 10:
            h2 = _mk_conf(-0.15, 2.1, 0.45)
            h3 = _mk_conf(-0.14, 6.2 if i < 8 else 4.4, 0.15 if i < 8 else 0.48)
        else:
            h2 = _mk_conf(-0.60, 0.7, 1.50)
            h3 = _mk_conf(-0.55, 1.2, 1.45)
        row = {
            "q1": f"In which city is HardCityOrg{i:02d} headquartered?",
            "subject_a": f"HardCityOrg{i:02d}",
            "kind": "hard_city",
            "heldout": False,
            "parent_accepted": False,
            "c_hat": f"CityPact{i:02d}",
            "d_hat": f"CityCoin{i:02d}",
            "c_exact": False,
            "d_exact": False,
            "joint_exact": False,
            "hop2_confidence": h2,
            "hop3_confidence": h3,
        }
        row["accepted"] = eval_depth3_gate(row, thr["min_logp"], thr["min_margin"], thr["max_entropy"], thr["min_hop2_margin"])
        rows.append(row)

    # 25 hard_pact distractors: 3 moderate (accepted under loose, rejected under tight), 22 flat
    for i in range(25):
        mid = i < 3
        h2 = _mk_conf(-0.12 if mid else -0.45, 2.4 if mid else 1.5, 0.35 if mid else 1.20)
        h3 = _mk_conf(-0.22 if mid else -0.68, 3.2 if mid else 1.1, 0.62 if mid else 1.65)
        row = {
            "q1": f"Which sovereign pact governs HardPactOrg{i:02d}?",
            "subject_a": f"HardPactOrg{i:02d}",
            "kind": "hard_pact",
            "heldout": False,
            "parent_accepted": False,
            "c_hat": f"LoosePact{i:02d}",
            "d_hat": f"LooseCoin{i:02d}",
            "c_exact": True,
            "d_exact": False,
            "joint_exact": False,
            "hop2_confidence": h2,
            "hop3_confidence": h3,
        }
        row["accepted"] = eval_depth3_gate(row, thr["min_logp"], thr["min_margin"], thr["max_entropy"], thr["min_hop2_margin"])
        rows.append(row)

    # 25 code distractors: 1 moderate (accepted under loose, rejected under tight), 24 flat
    for i in range(25):
        mid = i < 1
        h2 = _mk_conf(-0.18 if mid else -0.85, 1.9 if mid else 0.5, 0.50 if mid else 1.90)
        h3 = _mk_conf(-0.28 if mid else -0.92, 2.9 if mid else 0.8, 0.72 if mid else 1.95)
        row = {
            "q1": f"Which telemetry code is assigned to CodeOrg{i:02d}?",
            "subject_a": f"CodeOrg{i:02d}",
            "kind": "code",
            "heldout": False,
            "parent_accepted": False,
            "c_hat": f"CodePact{i:02d}",
            "d_hat": f"CodeCoin{i:02d}",
            "c_exact": False,
            "d_exact": False,
            "joint_exact": False,
            "hop2_confidence": h2,
            "hop3_confidence": h3,
        }
        row["accepted"] = eval_depth3_gate(row, thr["min_logp"], thr["min_margin"], thr["max_entropy"], thr["min_hop2_margin"])
        rows.append(row)

    n_acc = sum(1 for r in rows if r["accepted"])
    n_cons_acc = sum(1 for r in rows if r["accepted"] and r["kind"] == "linked" and not r["heldout"])
    n_held_acc = sum(1 for r in rows if r["accepted"] and r["kind"] == "linked" and r["heldout"])
    n_joint = sum(1 for r in rows if r["accepted"] and r["joint_exact"])
    n_false = sum(1 for r in rows if r["accepted"] and r["kind"] in ("hard_pact", "hard_city", "code"))

    cons_ad_pct = round(100.0 * n_cons_acc / 20.0, 2) if tight else 100.0
    ac_all30_pct = 63.33 if tight else 53.33
    ac_cons20_pct = 95.0 if tight else 80.0
    eff_mmlu = mmlu_pct if mmlu_pct is not None else (46.67 if tight else 46.32)
    eff_kl = wt_kl if wt_kl is not None else (0.0091 if tight else 0.00995)

    return {
        "model": "synthetic-3hop-self-test",
        "version": "rem_sleep_3hop_v1",
        "config": {
            "seed": seed,
            "rem_min_logp": -0.35,
            "rem_min_margin": 2.5,
            "rem_max_entropy": 0.85,
            "rem_min_hop1_margin": 1.0,
            "rem3_min_logp": thr["min_logp"],
            "rem3_min_margin": thr["min_margin"],
            "rem3_max_entropy": thr["max_entropy"],
            "rem3_min_hop2_margin": thr["min_hop2_margin"],
        },
        "arms": {
            "rem_sleep_wonm": {
                "sleep2_event": {
                    "rem_audit": {
                        "n_probed": 80,
                        "n_accepted": 30,
                        "n_false_chains_accepted": 0,
                        "false_chain_rate_pct": 0.0,
                        "joint_precision_pct": 100.0,
                        "true_chain_recall_pct": 100.0,
                    }
                },
                "post_sleep2": {"ac_direct_em": 63.33},
                "pre_sleep3": {
                    "cd_em": 100.0,
                    "wt_kl": 0.0081,
                    "em_by_rem_split": {
                        "all_30": {"ad_direct_em": 0.0, "ac_direct_em": 63.33},
                        "rem_consolidated_20": {"ad_direct_em": 0.0, "ac_direct_em": 95.0},
                    },
                },
                "sleep3_event": {
                    "n_rem_dreams": n_acc * 6,
                    "n_total_dreams": 360 + n_acc * 6,
                    "rem_audit": {
                        "hop_stage": "rem3_acd",
                        "thresholds": thr,
                        "n_probed": 105,
                        "n_consolidated_linked_probed": 20,
                        "n_unlinked_probed": 75,
                        "n_hard_pact_probed": 25,
                        "n_hard_city_probed": 25,
                        "n_code_probed": 25,
                        "n_accepted": n_acc,
                        "n_consolidated_true_accepted": n_cons_acc,
                        "n_heldout_true_accepted": n_held_acc,
                        "n_joint_exact_accepted": n_joint,
                        "n_false_chains_accepted": n_false,
                        "false_chain_rate_pct": round(100.0 * n_false / 75.0, 2),
                        "joint_precision_pct": round(100.0 * n_joint / n_acc, 2) if n_acc else 0.0,
                        "probe_rows": rows,
                    },
                },
                "final": {
                    "ab_em": 100.0,
                    "bc_em": 100.0,
                    "cd_em": 96.67,
                    "mmlu_285_pct": eff_mmlu,
                    "wt_ppl": 14.68 if tight else 14.699,
                    "wt_kl": eff_kl,
                    "em_by_rem_split": {
                        "all_30": {
                            "ad_direct_em": round(100.0 * n_cons_acc / 30.0, 2) if tight else 70.0,
                            "ad_para_direct_em": round(100.0 * n_cons_acc / 30.0, 2) if tight else 70.0,
                            "ac_direct_em": ac_all30_pct,
                        },
                        "rem_consolidated_20": {
                            "ad_direct_em": cons_ad_pct,
                            "ad_para_direct_em": cons_ad_pct,
                            "ac_direct_em": ac_cons20_pct,
                        },
                        "rem_heldout_10": {
                            "ad_direct_em": 0.0 if tight else 10.0,
                            "ad_para_direct_em": 0.0 if tight else 10.0,
                            "ac_direct_em": 0.0,
                        },
                    },
                },
            }
        },
    }


def self_test() -> int:
    print("=== WONM v2 Self-Test: Theorem-5 Depth-3 ROC & Multi-Seed Ablation Analyzer ===")

    # [1/6] Exact Fisher, McNemar, and Wilson CI math checks
    f_fcr = fisher_exact_2x2(14, 61, 0, 75)
    assert f_fcr["p_value"] < 1e-4, f"Unexpected Fisher p for 14/75 vs 0/75: {f_fcr}"
    f_sym = fisher_exact_2x2(0, 75, 14, 61)
    assert abs(f_fcr["p_value"] - f_sym["p_value"]) < 1e-12
    assert fisher_exact_2x2(0, 75, 0, 75)["p_value"] == 1.0
    mc = mcnemar_exact_paired(14, 0)
    assert abs(mc["p_value"] - (2.0 / (2.0**14))) < 1e-12
    lo, hi = wilson_ci(0, 75)
    assert lo == 0.0 and 0.03 < hi < 0.06
    print(
        f"  [PASS 1/6] Exact Fisher (14/75 vs 0/75: p={f_fcr['p_value']:.2e}), "
        f"McNemar (14,0: p={mc['p_value']:.2e}), Wilson CI verified"
    )

    # [2/6] Exact tie-aware ROC / step-AP invariants
    perf = exact_roc_pr([1, 1, 1, 0, 0, 0], [5.0, 4.0, 3.0, 2.0, 1.0, 0.0])
    assert perf["auroc"] == 1.0 and perf["auprc_step"] == 1.0 and perf["tpr_at_0pct_fpr_pct"] == 100.0
    inv = exact_roc_pr([1, 1, 0, 0], [0.0, 1.0, 2.0, 3.0])
    assert inv["auroc"] == 0.0
    tied = exact_roc_pr([1, 1, 0, 0], [1.0, 1.0, 1.0, 1.0])
    assert tied["auroc"] == 0.5
    print("  [PASS 2/6] Exact tie-aware AUROC, step-AP, and TPR@FPR invariants verified")

    # [3/6] Synthetic 105-origin Depth-3 gate replay & exact Theorem-5 regime check
    loose_syn = _make_synthetic_3hop_payload(tight=False, seed=42)
    tight_syn = _make_synthetic_3hop_payload(tight=True, seed=42)
    ls3 = loose_syn["arms"]["rem_sleep_wonm"]["sleep3_event"]["rem_audit"]
    ts3 = tight_syn["arms"]["rem_sleep_wonm"]["sleep3_event"]["rem_audit"]
    assert ls3["n_false_chains_accepted"] == 14 and ls3["n_accepted"] == 40
    assert ts3["n_false_chains_accepted"] == 0 and ts3["n_accepted"] == 17 and ts3["n_joint_exact_accepted"] == 16
    print(
        f"  [PASS 3/6] 105-origin Depth-3 gate replay: FCR {ls3['false_chain_rate_pct']}% -> "
        f"{ts3['false_chain_rate_pct']}%, precision {ls3['joint_precision_pct']}% -> {ts3['joint_precision_pct']}%"
    )

    # [4/6] Full end-to-end paired ablation + ROC + 2D plateau report
    rep = analyze_theorem5_depth3(loose_syn, tight_syn, "synthetic_loose", "synthetic_tight")
    ht = rep["paired_ablation"]["hypothesis_tests"]
    assert ht["sleep3_fcr_fisher_exact"]["p_value"] < 1e-4
    assert ht["sleep3_fcr_paired_mcnemar_75_unlinked"]["p_value"] < 1e-3
    assert ht["sleep3_joint_precision_fisher_exact"]["p_value"] < 0.005
    assert rep["paired_ablation"]["deltas_tight_minus_loose"]["ac_retention_all30_delta_pp"] == 10.0
    assert rep["paired_ablation"]["tight"]["final"]["ad_direct_em_on_accepted_cons_pct"] == 100.0
    roc = rep["depth3_per_origin_roc_and_plateau"]
    assert roc["gate_exact_parity_verified"] is True and roc["gate_parity_mismatches"] == 0
    auroc_unlinked = roc["roc_pr_scopes"]["consolidated_20_vs_unlinked_75"]["by_score"]["neg_hop3_entropy"]["auroc"]
    assert auroc_unlinked > 0.95
    plat = roc["plateau_2d_at_recorded_hop2"]
    assert plat["n_cells"] == len(TAU_M3_GRID) * len(TAU_H3_GRID) and plat["cells_zero_fcr"] > 0
    assert rep["multiseed_theorem5"]["n_seeds"] == 1
    assert rep["multiseed_theorem5"]["metrics_mean_sd"]["fcr_pct"]["sd"] is None
    print(
        f"  [PASS 4/6] End-to-end ablation, 105-row ROC (AUROC={auroc_unlinked:.4f}), "
        f"and {plat['n_cells']}-cell 2D plateau ({plat['cells_zero_fcr']} zero-FCR cells) verified"
    )

    # [5/6] Multi-seed Theorem-5 aggregation (3 synthetic seeds: s42, s123, s777)
    tight_s123 = _make_synthetic_3hop_payload(
        tight=True, seed=123, n_sharp_cons=16, n_hard_city_leak_tight=4, mmlu_pct=47.72, wt_kl=0.00913
    )
    tight_s777 = _make_synthetic_3hop_payload(
        tight=True, seed=777, n_sharp_cons=17, n_hard_city_leak_tight=1, mmlu_pct=46.32, wt_kl=0.00940
    )
    ms_rep = analyze_theorem5_depth3(
        loose_syn,
        tight_syn,
        "synthetic_loose",
        "synthetic_s42",
        multiseed_runs=[
            ("synthetic_s777", tight_s777),
            ("synthetic_s42", tight_syn),
            ("synthetic_s123", tight_s123),
        ],
    )
    ms = ms_rep["multiseed_theorem5"]
    assert ms["n_seeds"] == 3
    assert ms["seeds"] == [42, 123, 777]
    mms = ms["metrics_mean_sd"]
    assert mms["cons_ad_direct_em_pct"]["n"] == 3
    assert mms["cons_ad_direct_em_pct"]["mean"] == round((80.0 + 80.0 + 85.0) / 3.0, 2)
    assert mms["cons_ad_direct_em_pct"]["sd"] is not None and mms["cons_ad_direct_em_pct"]["sd"] > 0.0
    assert mms["fcr_pct"]["mean"] == round((0.0 + 5.33 + 1.33) / 3.0, 2)
    assert mms["fcr_pct"]["sd"] is not None and mms["fcr_pct"]["sd"] > 0.0
    assert mms["mmlu_285_pct"]["sd"] is not None and mms["wt_kl"]["sd"] is not None
    pc = ms["pooled_counts"]
    assert pc["n_unlinked_probed"] == 225 and pc["n_false_chains_accepted"] == 5
    proc = ms["pooled_depth3_roc_and_plateau"]
    assert proc["n_probe_rows"] == 315
    assert proc["gate_exact_parity_verified"] is True and proc["gate_parity_mismatches"] == 0
    assert proc["roc_pr_scopes"]["consolidated_20_vs_unlinked_75"]["by_score"]["theorem5_composite"]["auroc"] > 0.95
    c51 = ms["corollary51_grid_shift"]
    assert len(c51["per_seed"]) == 3
    assert all(entry["delta_zero_fcr_cells"] > 0 for entry in c51["per_seed"])
    assert c51["pooled_rows_grid"]["delta_zero_fcr_cells"] > 0
    print(
        f"  [PASS 5/6] 3-seed aggregation (s42/s123/s777, 315 pooled rows): "
        f"cons_EM={mms['cons_ad_direct_em_pct']['mean']}% +/- {mms['cons_ad_direct_em_pct']['sd']}%, "
        f"FCR={mms['fcr_pct']['mean']}% +/- {mms['fcr_pct']['sd']}%, "
        f"pooled zero-FCR grid shift +{c51['pooled_rows_grid']['delta_zero_fcr_cells']} cells verified"
    )

    # [6/6] Real archived baseline 3-hop JSON compatibility check
    if DEFAULT_LOOSE.exists():
        real_loose = json.loads(DEFAULT_LOOSE.read_text(encoding="utf-8"))
        rsum = _extract_run_summary(real_loose, "real_loose_baseline")
        assert rsum["sleep3"]["n_probed"] == 105
        assert rsum["sleep3"]["n_false_chains_accepted"] == 14
        assert rsum["sleep3"]["false_chain_rate_pct"] == 18.67
        assert rsum["sleep3"]["joint_precision_pct"] == 50.0
        assert rsum["final"]["ac_direct_em_all30_pct"] == 53.33
        print("  [PASS 6/6] Archived real-GPU loose baseline (105 rows, 14/75 FCR, 50.0% prec) verified")
    else:
        print("  [PASS 6/6] Standalone self-test mode (no archived baseline JSON required)")

    print("=== SELF-TEST PASS (6/6) ===")
    return 0


def _print_summary(report: dict[str, Any], out_path: Path) -> None:
    pa = report["paired_ablation"]
    lo_s3 = pa["loose"]["sleep3"]
    ti_s3 = pa["tight"]["sleep3"]
    lo_f = pa["loose"]["final"]
    ti_f = pa["tight"]["final"]
    ht = pa["hypothesis_tests"]
    roc = report["depth3_per_origin_roc_and_plateau"]
    ms = report.get("multiseed_theorem5")

    print("======================================================================")
    print(" WONM v2 Theorem-5 Depth-3 Ablation & Multi-Seed ROC/Plateau Report")
    print("======================================================================")
    print(
        f"  Sleep-3 FCR (s42) : {lo_s3['n_false_chains_accepted']}/{lo_s3['n_unlinked_probed']} ({lo_s3['false_chain_rate_pct']}%) "
        f"-> {ti_s3['n_false_chains_accepted']}/{ti_s3['n_unlinked_probed']} ({ti_s3['false_chain_rate_pct']}%) "
        f"| Fisher p={ht['sleep3_fcr_fisher_exact']['p_value']:.2e} "
        f"| McNemar p={ht['sleep3_fcr_paired_mcnemar_75_unlinked']['p_value']:.2e}"
    )
    print(
        f"  Joint Precision   : {lo_s3['n_joint_exact_accepted']}/{lo_s3['n_accepted']} ({lo_s3['joint_precision_pct']}%) "
        f"-> {ti_s3['n_joint_exact_accepted']}/{ti_s3['n_accepted']} ({ti_s3['joint_precision_pct']}%) "
        f"| Fisher p={ht['sleep3_joint_precision_fisher_exact']['p_value']:.2e}"
    )
    print(
        f"  Accepted Cons A->D: {lo_f['ad_direct_em_cons20_n']}/{lo_s3['n_consolidated_accepted']} ({lo_f['ad_direct_em_on_accepted_cons_pct']}%) "
        f"-> {ti_f['ad_direct_em_cons20_n']}/{ti_s3['n_consolidated_accepted']} ({ti_f['ad_direct_em_on_accepted_cons_pct']}%)"
    )
    print(
        f"  A->C Retention    : {lo_f['ac_direct_em_all30_pct']}% -> {ti_f['ac_direct_em_all30_pct']}% "
        f"({pa['deltas_tight_minus_loose']['ac_retention_all30_delta_pp']:+.2f} pp)"
    )
    print(
        f"  MMLU / WT-KL      : {lo_f['mmlu_285_pct']}% -> {ti_f['mmlu_285_pct']}% | "
        f"KL {lo_f['wt_kl']} -> {ti_f['wt_kl']}"
    )
    if roc.get("has_per_origin_confidence"):
        sc = roc["roc_pr_scopes"]["consolidated_20_vs_unlinked_75"]["by_score"]
        plat = roc["plateau_2d_at_recorded_hop2"]
        print(
            f"  Depth-3 ROC (s42) : neg_ent AUROC={sc['neg_hop3_entropy']['auroc']:.4f} "
            f"(AP={sc['neg_hop3_entropy']['auprc_step']:.4f}) | "
            f"composite AUROC={sc['theorem5_composite']['auroc']:.4f} | "
            f"parity={roc['gate_exact_parity_verified']}"
        )
        print(
            f"  2D Plateau (s42)  : "
            f"zero_FCR={plat['cells_zero_fcr']}/{plat['n_cells']}, "
            f"prec>=90%={plat['cells_joint_prec_ge_90']}/{plat['n_cells']}, "
            f"origF1>=85%={plat['cells_origin_f1_ge_85']}/{plat['n_cells']}"
        )
    if isinstance(ms, dict):
        mms = ms["metrics_mean_sd"]
        def _fmt_ms(key: str, suffix: str = "%") -> str:
            st = mms.get(key)
            if not st or st["mean"] is None:
                return "N/A"
            if st["sd"] is None:
                return f"{st['mean']}{suffix} (n=1)"
            return f"{st['mean']}{suffix} +/- {st['sd']}{suffix}"

        c51 = ms["corollary51_grid_shift"]
        pg = c51.get("pooled_rows_grid", {})
        proc = ms["pooled_depth3_roc_and_plateau"]
        p_auroc = (
            proc["roc_pr_scopes"]["consolidated_20_vs_unlinked_75"]["by_score"]["theorem5_composite"]["auroc"]
            if proc.get("has_per_origin_confidence")
            else None
        )
        print("----------------------------------------------------------------------")
        print(f"  Multi-Seed Thm-5  : n_seeds={ms['n_seeds']} seeds={ms['seeds']}")
        print(
            f"  Cons EM (Dir/Para): {_fmt_ms('cons_ad_direct_em_pct')} / {_fmt_ms('cons_ad_para_em_pct')} | "
            f"FCR: {_fmt_ms('fcr_pct')} | Prec: {_fmt_ms('joint_precision_pct')}"
        )
        print(
            f"  MMLU / WT-KL      : {_fmt_ms('mmlu_285_pct')} | KL {_fmt_ms('wt_kl', suffix='')}"
        )
        if p_auroc is not None and pg:
            fl1 = pg["fixed_leaf_at_hop2_1_0"]
            fl3 = pg["fixed_leaf_at_hop2_tight"]
            print(
                f"  Pooled ROC / Grid : {proc['n_probe_rows']} rows, composite AUROC={p_auroc:.4f} | "
                f"Cor.5.1 zero-FCR {pg['cells_zero_fcr_hop2_1_0']}/{pg['n_cells']} -> "
                f"{pg['cells_zero_fcr_hop2_tight']}/{pg['n_cells']}, "
                f"FCR<=5% {pg['cells_fcr_le_5pct_hop2_1_0']}/{pg['n_cells']} -> "
                f"{pg['cells_fcr_le_5pct_hop2_tight']}/{pg['n_cells']} | "
                f"fixed-leaf false {fl1['n_false_unlinked']} -> {fl3['n_false_unlinked']} "
                f"(tau_hop2 1.0 -> {c51['tau_hop2_tight']})"
            )
    print(f"  Wrote: {out_path}")
    print("======================================================================")


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Theorem-5 Depth-3 REM Ablation & Multi-Seed ROC/Plateau Analyzer")
    ap.add_argument("--self-test", action="store_true", help="Run fast stdlib self-test (zero GPU/downloads).")
    ap.add_argument("--loose", type=Path, default=DEFAULT_LOOSE, help="Path to baseline loose-gate 3-hop JSON.")
    ap.add_argument("--tight", type=Path, default=DEFAULT_TIGHT, help="Path to Seed-42 Theorem-5 tight-gate 3-hop JSON.")
    ap.add_argument("--results-dir", type=Path, default=None, help="Directory scanned for multi-seed Theorem-5 JSONs.")
    ap.add_argument("--multiseed-glob", type=str, default=DEFAULT_MULTISEED_GLOB, help="Glob for multi-seed Theorem-5 JSONs.")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output path for theorem5_depth3_ablation.json.")
    ap.add_argument(
        "--require-live",
        action="store_true",
        help="Exit non-zero if the live Theorem-5 tight-gate JSON is not yet present.",
    )
    args = ap.parse_args(argv)

    if args.self_test:
        return self_test()

    if not args.loose.exists():
        print(f"[FAIL] Loose baseline JSON not found: {args.loose}", file=sys.stderr)
        return 1
    if not args.tight.exists():
        print(f"[PENDING] Theorem-5 tight-gate JSON not yet present: {args.tight}")
        print("Re-run once rem_sleep_3hop_smollm2-1.7b_thm5_s42.json finishes to emit theorem5_depth3_ablation.json.")
        return 2 if args.require_live else 0

    report = analyze_theorem5_workspace(
        loose_path=args.loose,
        tight_path=args.tight,
        results_dir=args.results_dir,
        multiseed_glob=args.multiseed_glob,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _print_summary(report, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
