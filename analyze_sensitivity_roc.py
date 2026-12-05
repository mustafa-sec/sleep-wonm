#!/usr/bin/env python3
"""
WONM v2 Statistical Rigor, ROC/PR Calibration, and Theory-vs-Experiment Fit
(`analyze_sensitivity_roc.py`)
===========================================================================

Computes exact post-hoc statistical calibration, threshold-sensitivity plateaus,
Zero-Buffer contrastive lift, and Theorem 1 / Theorem 4 empirical KL scaling
fits strictly from archived GPU result JSON files under `wonm-v2/results/`
(zero synthetic fabrication):

  1. Blind REM Gate Exact ROC / PR / 2D Plateau Analysis (400 real GPU probe rows
     across 5 fixed-entropy runs: Qwen3-4B s42 & s123, SmolLM2-1.7B s42, s123 & s777):
       - Exact AUROC, AUPRC, TPR@0%FPR, TPR@1%FPR, TPR@5%FPR for Hop-2 negative
         Shannon entropy, Hop-2 min logit margin, Hop-2 mean logprob, and combined score.
       - Full 2D sensitivity sweep over `tau_M in [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]`
         and `tau_H in [0.25, 0.50, 0.85, 1.20, 1.50]` (35 grid cells) demonstrating
         a wide flat near-optimal operating plateau.

  2. Zero-Buffer Contrastive Wake-Delta Surprise-Gate Audit across
     `zerobuf_ortho_qwen3-4b_n600.json` and `zerobuf_sleep_smollm2-1.7b_n900_w300.json`:
       - Exact `gamma=0` vs `gamma=1.2` precision/coverage lifts, literal 0-byte
         prompt buffer audit, and Ortho-ZeroBuf KL suppression vs prompted upper bound.

  3. Descriptive KL fits and sketch diagnostics accompanying Theorems 1 and 4:
       - KL slopes by Wake exposure and completed Sleeps across Qwen3-4B N=5,000, SmolLM2-1.7B
         N=3,000, and SmolLM2-1.7B N=5,000 head-to-head runs, comparing Ortho-Sleep
         against unprojected SVD+KL Sleep and Soft-Rollover. Endpoint WikiText KL,
         sketch response, and theoretical operator attenuation are separate observables.

Outputs:
  `wonm-v2/results/sensitivity_roc_audit.json`

Usage:
  python3 wonm-v2/analyze_sensitivity_roc.py
"""
from __future__ import annotations

import argparse
import json
import math
from bisect import bisect_left
from pathlib import Path
import re
import statistics
import string
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_RESULTS_DIR = SCRIPT_DIR / "results"
DEFAULT_OUT_PATH = DEFAULT_RESULTS_DIR / "sensitivity_roc_audit.json"

REM_FIXED_ENTROPY_FILES: tuple[tuple[str, str, int], ...] = (
    ("rem_sleep_2hop_qwen_qwen3-4b_entropy_s42.json", "Qwen/Qwen3-4B", 42),
    ("rem_sleep_2hop_qwen_qwen3-4b_entropy_s123.json", "Qwen/Qwen3-4B", 123),
    ("rem_sleep_2hop_smollm2-1.7b.json", "HuggingFaceTB/SmolLM2-1.7B-Instruct", 42),
    ("rem_sleep_2hop_smollm2-1.7b_s123.json", "HuggingFaceTB/SmolLM2-1.7B-Instruct", 123),
    ("rem_sleep_2hop_smollm2-1.7b_s777.json", "HuggingFaceTB/SmolLM2-1.7B-Instruct", 777),
)

TAU_M_GRID: tuple[float, ...] = (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0)
TAU_H_GRID: tuple[float, ...] = (0.25, 0.50, 0.85, 1.20, 1.50)


# ---------------------------------------------------------------------------
# Exact Ranking Metrics (AUROC, AUPRC, TPR@FPR) with Exact Tie Handling
# ---------------------------------------------------------------------------
def _normalize_text(s: str) -> str:
    low = s.lower()
    low = "".join(ch for ch in low if ch not in set(string.punctuation))
    low = re.sub(r"\b(a|an|the)\b", " ", low)
    return " ".join(low.split())


def compute_exact_roc_pr(labels: list[int], scores: list[float]) -> dict[str, Any]:
    """
    Compute exact tie-aware AUROC, exact Average Precision (AUPRC), and exact
    TPR at FPR <= 0%, <= 1%, and <= 5% from binary labels {0, 1} and continuous scores.
    Higher score indicates positive class (true linked chain).
    """
    if len(labels) != len(scores) or any(y not in (0, 1) for y in labels):
        raise ValueError("Expected one binary label per score")
    if not all(math.isfinite(score) for score in scores):
        raise ValueError("Ranking scores must be finite")
    n_pos = sum(1 for y in labels if y == 1)
    n_neg = sum(1 for y in labels if y == 0)
    if n_pos == 0 or n_neg == 0:
        return {
            "n_pos": n_pos,
            "n_neg": n_neg,
            "auroc": None,
            "auprc": 1.0 if n_pos else None,
            "tpr_at_0pct_fpr": None,
            "tpr_at_1pct_fpr": None,
            "tpr_at_5pct_fpr": None,
        }

    # Group by identical score descending for exact tie-aware ROC & PR geometry
    paired = sorted(zip(scores, labels), key=lambda x: x[0], reverse=True)
    grouped: list[tuple[float, int, int]] = []
    idx = 0
    n_tot = len(paired)
    while idx < n_tot:
        sc = paired[idx][0]
        p_grp = 0
        n_grp = 0
        while idx < n_tot and paired[idx][0] == sc:
            if paired[idx][1] == 1:
                p_grp += 1
            else:
                n_grp += 1
            idx += 1
        grouped.append((sc, p_grp, n_grp))

    tp = 0
    fp = 0
    prev_tpr = 0.0
    prev_fpr = 0.0
    auroc = 0.0
    auprc = 0.0
    tpr_at_0 = 0.0
    tpr_at_1 = 0.0
    tpr_at_5 = 0.0

    for _sc, p_grp, n_grp in grouped:
        tp += p_grp
        fp += n_grp
        tpr = tp / n_pos
        fpr = fp / n_neg
        prec = tp / max(1, tp + fp)

        # Exact trapezoidal AUROC over tie block
        auroc += 0.5 * (tpr + prev_tpr) * (fpr - prev_fpr)
        # Exact step Average Precision (sklearn average_precision_score convention)
        auprc += (tpr - prev_tpr) * prec

        if fp == 0:
            tpr_at_0 = max(tpr_at_0, tpr)
        if 100 * fp <= n_neg:
            tpr_at_1 = max(tpr_at_1, tpr)
        if 100 * fp <= 5 * n_neg:
            tpr_at_5 = max(tpr_at_5, tpr)

        prev_tpr = tpr
        prev_fpr = fpr

    return {
        "n_pos": n_pos,
        "n_neg": n_neg,
        "auroc": auroc,
        "auprc": auprc,
        "tpr_at_0pct_fpr": 100.0 * tpr_at_0,
        "tpr_at_1pct_fpr": 100.0 * tpr_at_1,
        "tpr_at_5pct_fpr": 100.0 * tpr_at_5,
    }


def _passes_rem_gate_row(
    row: dict[str, Any],
    tau_m: float,
    tau_h: float,
    min_logp: float = -0.35,
    min_hop1_margin: float = 1.0,
) -> bool:
    """Exact reproduction of `rem_sleep_2hop.is_confident_rem_chain` on an archived probe row."""
    h1 = row.get("hop1_confidence") or {}
    h2 = row.get("hop2_confidence") or {}
    req_keys = ("mean_logp", "min_margin", "first_margin", "mean_entropy")
    for conf in (h1, h2):
        for k in req_keys:
            v = conf.get(k)
            if v is None or not math.isfinite(float(v)):
                return False
    b_hat = str(row.get("b_hat", "")).strip()
    c_hat = str(row.get("c_hat", "")).strip()
    if not b_hat or not c_hat:
        return False
    if len(b_hat.split()) > 3 or len(c_hat.split()) > 3:
        return False
    c_low = _normalize_text(c_hat)
    if not c_low or c_low in {"unknown", "none", "na", "n a", "null", "unassigned"}:
        return False
    if _normalize_text(b_hat) == c_low:
        return False
    if float(h1["first_margin"]) < min_hop1_margin:
        return False
    return (
        float(h2["mean_logp"]) >= min_logp
        and float(h2["min_margin"]) >= tau_m
        and float(h2["mean_entropy"]) <= tau_h
    )


def _eval_2d_grid(rows: list[dict[str, Any]]) -> dict[str, Any]:
    grid: list[dict[str, Any]] = []
    n_pos_tot = sum(1 for r in rows if r["kind"] == "linked")
    n_neg_tot = sum(1 for r in rows if r["kind"] != "linked")
    n_hard_tot = sum(1 for r in rows if r["kind"] == "hard_city")
    n_code_tot = sum(1 for r in rows if r["kind"] == "code")

    for tau_m in TAU_M_GRID:
        for tau_h in TAU_H_GRID:
            tp = fp = fp_hard = fp_code = joint_tp = 0
            for r in rows:
                acc = _passes_rem_gate_row(r, tau_m=tau_m, tau_h=tau_h)
                if not acc:
                    continue
                if r["kind"] == "linked":
                    tp += 1
                    if r.get("joint_exact"):
                        joint_tp += 1
                else:
                    fp += 1
                    if r["kind"] == "hard_city":
                        fp_hard += 1
                    elif r["kind"] == "code":
                        fp_code += 1

            n_acc = tp + fp
            prec = 100.0 * tp / n_acc if n_acc > 0 else 0.0
            rec = 100.0 * tp / max(1, n_pos_tot)
            f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            fpr = 100.0 * fp / max(1, n_neg_tot)
            hard_fpr = 100.0 * fp_hard / max(1, n_hard_tot)
            code_fpr = 100.0 * fp_code / max(1, n_code_tot)
            joint_prec = 100.0 * joint_tp / n_acc if n_acc > 0 else 0.0
            grid.append({
                "tau_M": tau_m,
                "tau_H": tau_h,
                "n_accepted": n_acc,
                "tp": tp,
                "fp": fp,
                "fp_hard_city": fp_hard,
                "fp_code": fp_code,
                "precision_pct": round(prec, 2),
                "recall_pct": round(rec, 2),
                "f1_pct": round(f1, 2),
                "fpr_pct": round(fpr, 2),
                "hard_city_fpr_pct": round(hard_fpr, 2),
                "code_fpr_pct": round(code_fpr, 2),
                "joint_precision_pct": round(joint_prec, 2),
            })

    best_cell = max(grid, key=lambda c: (c["f1_pct"], -c["fpr_pct"], c["precision_pct"]))
    default_cell = next(c for c in grid if c["tau_M"] == 2.5 and c["tau_H"] == 0.85)
    f1_vals = [c["f1_pct"] for c in grid]
    return {
        "tau_M_grid": list(TAU_M_GRID),
        "tau_H_grid": list(TAU_H_GRID),
        "n_grid_cells": len(grid),
        "n_cells_f1_ge_95": sum(1 for v in f1_vals if v >= 95.0),
        "n_cells_f1_ge_93": sum(1 for v in f1_vals if v >= 93.0),
        "n_cells_f1_ge_90": sum(1 for v in f1_vals if v >= 90.0),
        "min_f1_pct": min(f1_vals),
        "median_f1_pct": round(float(statistics.median(f1_vals)), 2),
        "max_f1_pct": max(f1_vals),
        "default_cell_2_5_0_85": default_cell,
        "best_cell": best_cell,
        "cells": grid,
    }


def _score_subset_roc_pr(rows: list[dict[str, Any]]) -> dict[str, Any]:
    labels = [1 if r["kind"] == "linked" else 0 for r in rows]

    # Preserve finite scores recorded by the generator, including its explicit
    # empty-generation sentinel. A missing measurement invalidates the archive.
    neg_ent = [-float(r["hop2_confidence"]["mean_entropy"]) for r in rows]
    margin = [float(r["hop2_confidence"]["min_margin"]) for r in rows]
    logp = [float(r["hop2_confidence"]["mean_logp"]) for r in rows]
    combined = [m + 2.0 * ne for m, ne in zip(margin, neg_ent)]

    def _struct_ok(r: dict[str, Any]) -> bool:
        b = str(r.get("b_hat", "")).strip()
        c = str(r.get("c_hat", "")).strip()
        if not b or not c or len(b.split()) > 3 or len(c.split()) > 3:
            return False
        cl = _normalize_text(c)
        return bool(cl) and cl not in {"unknown", "none", "na", "n a", "null", "unassigned"} and _normalize_text(b) != cl

    ranks = {score: rank for rank, score in enumerate(sorted(set(combined)), start=1)}
    gated_combined = [ranks[score] if _struct_ok(row) else 0 for score, row in zip(combined, rows)]

    return {
        "positive_class": "linked origin, independent of generated endpoint correctness",
        "pr_area": "step average precision at distinct observed scores",
        "n_empty_hop2": sum(not r["c_hat"].strip() for r in rows),
        "n_rows": len(rows),
        "n_linked": sum(labels),
        "n_unlinked": len(labels) - sum(labels),
        "by_score": {
            "neg_hop2_entropy": compute_exact_roc_pr(labels, neg_ent),
            "hop2_min_margin": compute_exact_roc_pr(labels, margin),
            "hop2_mean_logp": compute_exact_roc_pr(labels, logp),
            "margin_minus_2entropy": compute_exact_roc_pr(labels, combined),
            "struct_gated_margin_minus_2entropy": compute_exact_roc_pr(labels, gated_combined),
        },
    }


def analyze_rem_roc_and_plateau(results_dir: Path) -> dict[str, Any]:
    all_rows: list[dict[str, Any]] = []
    qwen_rows: list[dict[str, Any]] = []
    smol_rows: list[dict[str, Any]] = []
    run_summaries: list[dict[str, Any]] = []

    for fname, model_name, seed in REM_FIXED_ENTROPY_FILES:
        fpath = results_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Missing archived REM file: {fpath}")
        data = json.loads(fpath.read_text(encoding="utf-8"))
        rem_arm = data["arms"]["rem_sleep_wonm"]
        ra = rem_arm["sleep2_event"]["rem_audit"]
        rows = list(ra["probe_rows"])
        if len(rows) != 80 or len({r["q1"] for r in rows}) != 80:
            raise ValueError(f"Expected 80 distinct probe origins in {fname}")

        # Sanity check exact parity between re-evaluated default gate and archived `accepted` flag
        mismatches = sum(
            1 for r in rows if _passes_rem_gate_row(r, tau_m=2.5, tau_h=0.85) != bool(r["accepted"])
        )
        if mismatches:
            raise ValueError(f"Gate parity mismatch on {fname}: {mismatches} rows differed")

        all_rows.extend(rows)
        if "qwen3" in fname.lower():
            qwen_rows.extend(rows)
        else:
            smol_rows.extend(rows)

        splits = rem_arm["final"]["em_by_rem_split"]
        nrem_splits = data["arms"]["nrem_sleep_only"]["final"]["em_by_rem_split"]
        sep = ra["dist_separation"]
        ent_t = float(sep["true_chains"]["mean_entropy"])
        ent_h = float(sep["hard_city_distractors"]["mean_entropy"])
        ent_c = float(sep["code_distractors"]["mean_entropy"])
        run_summaries.append({
            "file": f"results/{fname}",
            "model": model_name,
            "seed": seed,
            "n_probe_rows": len(rows),
            "true_chain_recall_pct": float(ra["true_chain_recall_pct"]),
            "joint_precision_pct": round(float(ra["joint_precision_pct"]), 2),
            "false_chain_rate_pct": float(ra["false_chain_rate_pct"]),
            "hard_city_false_chain_pct": float(ra["hard_city_false_chain_pct"]),
            "code_false_chain_pct": float(ra["code_false_chain_pct"]),
            "ent_true": ent_t,
            "ent_hard_city": ent_h,
            "ent_code": ent_c,
            "ent_ratio_hard_over_true": _rounded_ratio(ent_h, ent_t, 2),
            "ent_ratio_code_over_true": _rounded_ratio(ent_c, ent_t, 2),
            "rem_cons20_direct_em": float(splits["rem_consolidated_20"]["ac_direct_em"]),
            "rem_cons20_para_em": float(splits["rem_consolidated_20"]["ac_para_direct_em"]),
            "rem_held10_direct_em": float(splits["rem_heldout_10"]["ac_direct_em"]),
            "nrem_cons20_direct_em": float(nrem_splits["rem_consolidated_20"]["ac_direct_em"]),
            "nrem_cons20_para_em": float(nrem_splits["rem_consolidated_20"]["ac_para_direct_em"]),
        })

    hard_only = [r for r in all_rows if r["kind"] in ("linked", "hard_city")]
    code_only = [r for r in all_rows if r["kind"] in ("linked", "code")]

    return {
        "n_runs": len(REM_FIXED_ENTROPY_FILES),
        "total_probe_rows": len(all_rows),
        "distinct_probe_questions": len({row["q1"] for row in all_rows}),
        "gate_exact_parity_verified": True,
        "runs": run_summaries,
        "pooled_400": _score_subset_roc_pr(all_rows),
        "pooled_vs_hard_city_only": _score_subset_roc_pr(hard_only),
        "pooled_vs_code_only": _score_subset_roc_pr(code_only),
        "qwen3_4b_160": _score_subset_roc_pr(qwen_rows),
        "smollm2_1_7b_240": _score_subset_roc_pr(smol_rows),
        "grid_2d_pooled_400": _eval_2d_grid(all_rows),
        "grid_2d_qwen3_4b_160": _eval_2d_grid(qwen_rows),
        "grid_2d_smollm2_1_7b_240": _eval_2d_grid(smol_rows),
    }


# ---------------------------------------------------------------------------
# Section (b): Zero-Buffer Contrastive Wake-Delta Surprise-Gate Audit
# ---------------------------------------------------------------------------
def _rounded_ratio(numerator: float, denominator: float, digits: int) -> float | None:
    return round(numerator / denominator, digits) if denominator > 0 else None


def _summarize_zerobuf_file(fpath: Path) -> dict[str, Any]:
    data = json.loads(fpath.read_text(encoding="utf-8"))
    trajs = data["trajectories"]
    arm_table: dict[str, Any] = {}
    for arm_name, tr in trajs.items():
        pts = tr["points"]
        last = pts[-1]
        sevs = tr.get("sleep_events", [])
        cyc_recs = []
        for ev in sevs:
            rt = ev.get("recovery_telemetry")
            if rt is not None:
                cyc_recs.append({
                    "cycle": int(ev["cycle"]),
                    "n_scored": int(rt["n_scored"]),
                    "n_kept": int(rt["n_kept"]),
                    "all_pct_j40": float(rt["all_pct_jaccard_ge_040"]),
                    "kept_pct_j40": float(rt["kept_pct_jaccard_ge_040"]),
                    "cov_j40": float(rt["true_coverage_ge_040"]),
                    "all_pct_j60": float(rt["all_pct_jaccard_ge_060"]),
                    "kept_pct_j60": float(rt["kept_pct_jaccard_ge_060"]),
                    "cov_j60": float(rt["true_coverage_ge_060"]),
                    "surprise_precision_lift_j40": _rounded_ratio(
                        float(rt["kept_pct_jaccard_ge_040"]), float(rt["all_pct_jaccard_ge_040"]), 3
                    ),
                })
        bg_ratios = [float(ev["bg_proj_energy_ratio"]) for ev in sevs if "bg_proj_energy_ratio" in ev]
        arm_table[arm_name] = {
            "stored_prompt_bytes": int(tr["stored_prompt_bytes"]),
            "final_new_f1": float(last["new_f1"]),
            "final_known_f1": float(last["known_f1"]),
            "final_mmlu_acc": float(last["mmlu_acc"]),
            "final_wt_ppl": float(last["wt_ppl"]),
            "final_wt_kl": float(last["wt_kl"]),
            "max_bg_proj_energy_ratio": round(max(bg_ratios), 6) if bg_ratios else None,
            "cycle_recovery": cyc_recs,
        }

    naive = arm_table["sleep_naive_free"]
    contr = arm_table["sleep_zerobuf_contrastive"]
    ortho_zb = arm_table["sleep_ortho_zerobuf_contrastive"]
    upper = arm_table["sleep_prompted_upper"]

    n_c2 = naive["cycle_recovery"][-1]
    c_c2 = contr["cycle_recovery"][-1]
    o_c2 = ortho_zb["cycle_recovery"][-1]

    return {
        "file": f"results/{fpath.name}",
        "model": data["model"],
        "n_total": int(data["n_total"]),
        "sleep_every": int(data["sleep_every"]),
        "arms": arm_table,
        "comparisons": {
            "gamma1_2_vs_gamma0_cycle2_all_j40_lift": _rounded_ratio(c_c2["all_pct_j40"], n_c2["all_pct_j40"], 3),
            "gamma1_2_vs_gamma0_cycle2_kept_j40_lift": _rounded_ratio(c_c2["kept_pct_j40"], n_c2["kept_pct_j40"], 3),
            "gamma1_2_vs_gamma0_cycle2_cov_j60_lift": _rounded_ratio(c_c2["cov_j60"], n_c2["cov_j60"], 3),
            "ortho_zb_vs_gamma0_cycle2_all_j40_lift": _rounded_ratio(o_c2["all_pct_j40"], n_c2["all_pct_j40"], 3),
            "ortho_zb_vs_gamma0_cycle2_cov_j60_lift": _rounded_ratio(o_c2["cov_j60"], n_c2["cov_j60"], 3),
            "gamma1_2_vs_gamma0_new_f1_gain_pp": round(contr["final_new_f1"] - naive["final_new_f1"], 2),
            "ortho_zb_vs_upper_kl_suppression_ratio": _rounded_ratio(
                upper["final_wt_kl"], ortho_zb["final_wt_kl"], 3
            ),
            "ortho_zb_vs_naive_kl_suppression_ratio": _rounded_ratio(
                naive["final_wt_kl"], ortho_zb["final_wt_kl"], 3
            ),
            "ortho_zb_vs_upper_known_gain_pp": round(ortho_zb["final_known_f1"] - upper["final_known_f1"], 2),
            "ortho_zb_vs_upper_mmlu_gain_pp": round(ortho_zb["final_mmlu_acc"] - upper["final_mmlu_acc"], 2),
            "all_zerobuf_arms_zero_bytes": all(
                arm_table[a]["stored_prompt_bytes"] == 0
                for a in ("v1_hard_c1", "sleep_naive_free", "sleep_zerobuf_contrastive", "sleep_ortho_zerobuf_contrastive")
            ),
        },
    }


def analyze_zerobuf_audit(results_dir: Path) -> dict[str, Any]:
    qwen_p = results_dir / "zerobuf_ortho_qwen3-4b_n600.json"
    smol_p = results_dir / "zerobuf_sleep_smollm2-1.7b_n900_w300.json"
    return {
        "qwen3_4b_n600": _summarize_zerobuf_file(qwen_p),
        "smollm2_1_7b_n900": _summarize_zerobuf_file(smol_p),
    }


# ---------------------------------------------------------------------------
# Section (c): Quantitative Theorem 1 & Theorem 4 Empirical Scaling Fit (R^2)
# ---------------------------------------------------------------------------
def _ols_1d(xs: list[float], ys: list[float]) -> tuple[float, float, float | None]:
    """Least squares with an intercept. Constant responses have undefined R squared."""
    if len(xs) != len(ys) or len(xs) < 2 or not all(map(math.isfinite, (*xs, *ys))):
        raise ValueError("Expected at least two paired finite observations")
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    sxx = math.fsum((x - mx) ** 2 for x in xs)
    if not sxx:
        raise ValueError("Slope is unidentified for a constant predictor")
    slope = math.fsum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    intercept = my - slope * mx
    ss_res = math.fsum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    ss_tot = math.fsum((y - my) ** 2 for y in ys)
    return slope, intercept, 1 - ss_res / ss_tot if ss_tot else None


def _ols_kl_scaling_fit(points, sleep_events, window_size):
    seen = [p["n_seen"] for p in points]
    if window_size <= 0 or any(n <= 0 for n in seen) or seen != sorted(set(seen)):
        raise ValueError("Expected positive window size and strictly increasing checkpoint counts")
    boundaries = [ev["t_boundary"] for ev in sleep_events]
    if boundaries != sorted(set(boundaries)):
        raise ValueError("Sleep boundaries must be strictly increasing")
    # Evaluation at a boundary precedes its Sleep. Rollover never sleeps.
    completed = [bisect_left(boundaries, n) for n in seen]
    kls = [float(p["wt_kl"]) for p in points]
    slope_w, intercept_w, r2 = _ols_1d([n / window_size for n in seen], kls)
    slope_1k, _, _ = _ols_1d([n / 1000 for n in seen], kls)
    cycle_fit = _ols_1d(completed, kls) if len(set(completed)) >= 2 else (None, None, None)

    bg_ratios = [float(ev["bg_proj_energy_ratio"]) for ev in sleep_events if "bg_proj_energy_ratio" in ev]
    mem_ratios = [float(ev["mem_proj_energy_ratio"]) for ev in sleep_events if "mem_proj_energy_ratio" in ev]

    return {
        "n_checkpoints": len(points),
        "n_sleep_events": len(boundaries),
        "completed_sleeps_at_checkpoints": completed,
        "wake_window_size": window_size,
        "n_total": int(points[-1]["n_seen"]),
        "kl_first": kls[0],
        "kl_final": kls[-1],
        "slope_dkl_per_wake_window": slope_w,
        "slope_dkl_per_cycle": cycle_fit[0],
        "intercept_kl_by_completed_sleeps": cycle_fit[1],
        "r_squared_by_completed_sleeps": cycle_fit[2],
        "intercept_kl": intercept_w,
        "slope_dkl_per_1k_facts": slope_1k,
        "r_squared": r2,
        "mean_bg_proj_energy_ratio": round(float(statistics.fmean(bg_ratios)), 6) if bg_ratios else None,
        "max_bg_proj_energy_ratio": round(float(max(bg_ratios)), 6) if bg_ratios else None,
        "mean_mem_proj_energy_ratio": round(float(statistics.fmean(mem_ratios)), 6) if mem_ratios else None,
        "final_new_f1": float(points[-1]["new_f1"]),
        "final_known_f1": float(points[-1]["known_f1"]),
        "final_mmlu_acc": float(points[-1]["mmlu_acc"]),
        "final_wt_ppl": float(points[-1]["wt_ppl"]),
    }


def analyze_theorem_scaling_fits(results_dir: Path) -> dict[str, Any]:
    def _load_arm(fname: str, arm: str) -> dict[str, Any]:
        d = json.loads((results_dir / fname).read_text(encoding="utf-8"))
        tr = d["trajectories"][arm]
        fit = _ols_kl_scaling_fit(tr["points"], tr.get("sleep_events", []), d["sleep_every"])
        fit["file"] = f"results/{fname}"
        fit["arm"] = arm
        fit["lambda_null"] = d.get("lambda_null") if arm == "v2_ortho_sleep_kl" else None
        if fit["lambda_null"] is not None:
            lam = fit["lambda_null"]
            fit["attenuation_at_reference_eigenvalue"] = lam / (1 + lam)
        return fit

    q5_ortho = _load_arm("wonm_ortho_sleep_v2_qwen_qwen3-4b_n5000_kl5.json", "v2_ortho_sleep_kl")
    q5_unproj = _load_arm("wonm_sleep_v2_qwen_qwen3-4b_n5000_kl5.json", "v2_sleep_svd_kl")
    q5_v1 = _load_arm("wonm_sleep_v2_qwen_qwen3-4b_n5000_kl5.json", "v1_soft_rollover")

    s3_ortho = _load_arm("ortho_sleep_smollm2-1.7b_n3000.json", "v2_ortho_sleep_kl")
    s3_unproj = _load_arm("wonm_sleep_v2_smollm2-1.7b_n3000_w300_kl10_slr3e-4.json", "v2_sleep_svd_kl")
    s3_v1 = _load_arm("wonm_sleep_v2_smollm2-1.7b_n3000_w300_kl10_slr3e-4.json", "v1_soft_rollover")

    s5_ortho = _load_arm("ortho_sleep_smollm2-1.7b_n5000_head2head.json", "v2_ortho_sleep_kl")
    s5_v1 = _load_arm("ortho_sleep_smollm2-1.7b_n5000_head2head.json", "v1_soft_rollover")

    def positive_ratio(a, b):
        return a / b if a > 0 and b > 0 else None

    return {
        "interpretation": "Descriptive fits to rounded base-to-checkpoint WikiText KL during Wake plus Sleep. "
                          "Slope ratios compare equal Wake exposure. The normalized sketch response is an "
                          "RMS amplitude ratio. A theorem certificate needs spectrum, coverage and cross-cycle terms.",
        "qwen3_4b_n5000": {
            "v2_ortho_sleep_kl": q5_ortho,
            "v2_sleep_svd_kl_unprojected": q5_unproj,
            "v1_soft_rollover": q5_v1,
            "slope_reduction_vs_unprojected": positive_ratio(q5_unproj["slope_dkl_per_wake_window"], q5_ortho["slope_dkl_per_wake_window"]),
            "final_kl_reduction_vs_unprojected": positive_ratio(q5_unproj["kl_final"], q5_ortho["kl_final"]),
            "slope_reduction_vs_v1_soft": positive_ratio(q5_v1["slope_dkl_per_wake_window"], q5_ortho["slope_dkl_per_wake_window"]),
            "final_kl_reduction_vs_v1_soft": positive_ratio(q5_v1["kl_final"], q5_ortho["kl_final"]),
            "bg_ratio_below_0_001": bool(q5_ortho["max_bg_proj_energy_ratio"] < 0.001),
        },
        "smollm2_1_7b_n3000": {
            "v2_ortho_sleep_kl": s3_ortho,
            "v2_sleep_svd_kl_unprojected": s3_unproj,
            "v1_soft_rollover": s3_v1,
            "slope_reduction_vs_unprojected": positive_ratio(s3_unproj["slope_dkl_per_wake_window"], s3_ortho["slope_dkl_per_wake_window"]),
            "final_kl_reduction_vs_unprojected": positive_ratio(s3_unproj["kl_final"], s3_ortho["kl_final"]),
            "slope_reduction_vs_v1_soft": positive_ratio(s3_v1["slope_dkl_per_wake_window"], s3_ortho["slope_dkl_per_wake_window"]),
            "final_kl_reduction_vs_v1_soft": positive_ratio(s3_v1["kl_final"], s3_ortho["kl_final"]),
            "bg_ratio_below_0_001": bool(s3_ortho["max_bg_proj_energy_ratio"] < 0.001),
        },
        "smollm2_1_7b_n5000_head2head": {
            "v2_ortho_sleep_kl": s5_ortho,
            "v1_soft_rollover": s5_v1,
            "slope_reduction_vs_v1_soft": positive_ratio(s5_v1["slope_dkl_per_wake_window"], s5_ortho["slope_dkl_per_wake_window"]),
            "final_kl_reduction_vs_v1_soft": positive_ratio(s5_v1["kl_final"], s5_ortho["kl_final"]),
            "mmlu_gain_pp": round(s5_ortho["final_mmlu_acc"] - s5_v1["final_mmlu_acc"], 2),
            "known_gain_pp": round(s5_ortho["final_known_f1"] - s5_v1["final_known_f1"], 2),
            "ppl_improvement": round(s5_v1["final_wt_ppl"] - s5_ortho["final_wt_ppl"], 3),
            "bg_ratio_below_0_001": bool(s5_ortho["max_bg_proj_energy_ratio"] < 0.001),
        },
    }


def build_full_audit(results_dir: Path) -> dict[str, Any]:
    return {
        "version": "sensitivity_roc_audit_v2",
        "model": "multi_model_archived_gpu_audit",
        "rem_seeds": sorted({seed for _, _, seed in REM_FIXED_ENTROPY_FILES}),
        "source_results_dir": "results",
        "rem_blind_gate_roc_and_plateau": analyze_rem_roc_and_plateau(results_dir),
        "zerobuf_contrastive_surprise_audit": analyze_zerobuf_audit(results_dir),
        "theorem1_theorem4_kl_scaling_fits": analyze_theorem_scaling_fits(results_dir),
    }


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Compute exact REM ROC/PR/plateau, Zero-Buffer lift, and Theorem 1/4 KL scaling fits from archived GPU logs"
    )
    ap.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    ap.add_argument("--out", default=str(DEFAULT_OUT_PATH))
    args = ap.parse_args()

    results_dir = Path(args.results_dir)
    out_path = Path(args.out)
    audit = build_full_audit(results_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    # Concise console summary
    rem = audit["rem_blind_gate_roc_and_plateau"]
    p400 = rem["pooled_400"]["by_score"]
    g400 = rem["grid_2d_pooled_400"]
    zb_q = audit["zerobuf_contrastive_surprise_audit"]["qwen3_4b_n600"]["comparisons"]
    th = audit["theorem1_theorem4_kl_scaling_fits"]

    print(f"Wrote {out_path.name} from real archived GPU logs:")
    print(
        f"  [REM ROC/PR N={rem['total_probe_rows']}] "
        f"neg_H: AUROC={p400['neg_hop2_entropy']['auroc']:.4f} AUPRC={p400['neg_hop2_entropy']['auprc']:.4f} "
        f"TPR@5%FPR={p400['neg_hop2_entropy']['tpr_at_5pct_fpr']:.1f}% | "
        f"margin: AUROC={p400['hop2_min_margin']['auroc']:.4f} AUPRC={p400['hop2_min_margin']['auprc']:.4f} | "
        f"gated_comb: AUROC={p400['struct_gated_margin_minus_2entropy']['auroc']:.4f} "
        f"TPR@0%FPR={p400['struct_gated_margin_minus_2entropy']['tpr_at_0pct_fpr']:.1f}%"
    )
    print(
        f"  [REM 2D Plateau 35 cells] F1>=95%: {g400['n_cells_f1_ge_95']}/35 | "
        f"F1>=93%: {g400['n_cells_f1_ge_93']}/35 | "
        f"default(2.5,0.85) F1={g400['default_cell_2_5_0_85']['f1_pct']:.2f}% | "
        f"best({g400['best_cell']['tau_M']},{g400['best_cell']['tau_H']}) F1={g400['best_cell']['f1_pct']:.2f}%"
    )
    def display(value, digits, suffix=""):
        return "undefined" if value is None else f"{value:.{digits}f}{suffix}"

    print(
        f"  [ZeroBuf Qwen3-4B] C2 all_j40 lift={display(zb_q['gamma1_2_vs_gamma0_cycle2_all_j40_lift'], 2, 'x')} | "
        f"kept_j40 lift={display(zb_q['gamma1_2_vs_gamma0_cycle2_kept_j40_lift'], 2, 'x')} | "
        f"Ortho-ZB vs upper KL suppression={display(zb_q['ortho_zb_vs_upper_kl_suppression_ratio'], 2, 'x')}"
    )
    for experiment, baseline in (("qwen3_4b_n5000", "unprojected"),
                                 ("smollm2_1_7b_n3000", "unprojected"),
                                 ("smollm2_1_7b_n5000_head2head", "v1_soft")):
        result = th[experiment]
        ortho = result["v2_ortho_sleep_kl"]
        slope = display(result[f"slope_reduction_vs_{baseline}"], 2, "x")
        final = display(result[f"final_kl_reduction_vs_{baseline}"], 2, "x")
        print(f"  [{experiment} vs {baseline}] window KL slope ratio={slope} | final KL ratio={final} | "
              f"Ortho R2={display(ortho['r_squared'], 4)} | max_bg={display(ortho['max_bg_proj_energy_ratio'], 6)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
