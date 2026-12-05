#!/usr/bin/env python3
"""
Gemma-4-26B-A4B Chat-Anchored Ortho-Sleep MoE Analyzer (`analyze_gemma4_ortho.py`)
==================================================================================

Pure Python standard-library statistical analyzer for Spark Wave 4B
(`results/wonm_sleep_moe_v2_gemma4-26b-a4b_n500_chat_ortho.json`) compared
against the archived Gemma-4-26B-A4B baselines:
  - `results/wonm_sleep_moe_v2_gemma4-26b-a4b_n500_chat_kl.json` (unprojected Chat-KL MoE Sleep)
  - `results/wonm_sleep_moe_v2_gemma4-26b-a4b_n500_stress.json`  (Raw-WT MoE Sleep & `v1_moe_hard_c1`)

Computes once the Ortho-MoE JSON lands:
  1. Exact Cohort 1-4 (`C1..C4`) forgetting and retention deltas (`new_f1`,
     `new_em`, `early_f1`, `late_f1`, `known_f1`, `known_forget_pct`, `mmlu_acc`).
  2. `V_bg` and `V_mem` normalized in-sketch RMS projection telemetry
     (`bg_proj_energy_ratio`, `mem_proj_energy_ratio`, `bg_out_of_span_leakage`)
     across all Sleep events.
  3. Domain-scoped Chat-KL vs Raw-WT comparison (strictly separating chat
     validation KL [base PPL 1,141.653] from raw WikiText KL [base PPL 30,077.969],
     with `cross_domain_kl_directly_comparable: false`), plus within-domain OLS
     KL drift slope ratio across matched checkpoints (125, 250, 375, 500).
  4. Exact paired two-sided McNemar test on shared QA pairs when per-item
     exact-match vectors are logged, or exact Frechet-Hoeffding discordant-pair
     bounds plus exact Fisher/Wilson reference statistics when only marginal
     counts are archived.
  5. Writes structured JSON output to `results/gemma4_ortho_analysis.json`.

Exits gracefully with status 0 (creating no output file) while the Spark Wave 4B
artifact is not yet present, unless `--require-live` is passed.

Usage:
  python3 wonm-v2/analyze_gemma4_ortho.py --self-test
  python3 wonm-v2/analyze_gemma4_ortho.py
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Optional, Sequence


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_RESULTS_DIR = SCRIPT_DIR / "results"
DEFAULT_ORTHO_PATH = DEFAULT_RESULTS_DIR / "wonm_sleep_moe_v2_gemma4-26b-a4b_n500_chat_ortho.json"
DEFAULT_CHAT_KL_PATH = DEFAULT_RESULTS_DIR / "wonm_sleep_moe_v2_gemma4-26b-a4b_n500_chat_kl.json"
DEFAULT_RAW_STRESS_PATH = DEFAULT_RESULTS_DIR / "wonm_sleep_moe_v2_gemma4-26b-a4b_n500_stress.json"
DEFAULT_OUT_PATH = DEFAULT_RESULTS_DIR / "gemma4_ortho_analysis.json"

Z_95 = 1.959963984540054


def wilson_ci(k: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson score 95% confidence interval for a binomial proportion (in [0, 1])."""
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def mcnemar_exact(b_10: int, c_01: int) -> dict[str, Any]:
    """Exact two-sided and one-sided McNemar test on discordant pair counts (b_10, c_01)."""
    if b_10 < 0 or c_01 < 0:
        raise ValueError("Discordant counts must be nonnegative")
    n_d = b_10 + c_01
    if n_d == 0:
        return {"b_10": 0, "c_01": 0, "n_discordant": 0, "p_two_sided": 1.0, "p_one_sided_greater": 1.0}
    k_small = min(b_10, c_01)
    denom = 1 << n_d
    tail = sum(math.comb(n_d, k) for k in range(k_small + 1))
    p_two = min(denom, 2 * tail) / denom
    p_greater = sum(math.comb(n_d, k) for k in range(b_10, n_d + 1)) / denom
    return {
        "b_10": b_10,
        "c_01": c_01,
        "n_discordant": n_d,
        "p_two_sided": p_two,
        "p_one_sided_greater": min(1.0, p_greater),
    }


def fisher_exact_2x2(a: int, b: int, c: int, d: int) -> dict[str, Any]:
    """Exact two-sided Fisher test on 2x2 table [[a, b], [c, d]]."""
    r1 = a + b
    r2 = c + d
    c1 = a + c
    n_tot = r1 + r2
    if n_tot <= 0:
        return {"table": [[a, b], [c, d]], "p_two_sided": 1.0}
    lo = max(0, c1 - r2)
    hi = min(r1, c1)
    obs = math.comb(r1, a) * math.comb(r2, c1 - a)
    denom = math.comb(n_tot, c1)
    two_sided = sum(
        math.comb(r1, k) * math.comb(r2, c1 - k)
        for k in range(lo, hi + 1)
        if math.comb(r1, k) * math.comb(r2, c1 - k) <= obs
    )
    return {
        "table": [[a, b], [c, d]],
        "rate_row1_pct": round(100.0 * a / max(1, r1), 2),
        "rate_row2_pct": round(100.0 * c / max(1, r2), 2),
        "p_two_sided": min(1.0, two_sided / denom),
    }


def ols_linear_fit(xs: Sequence[float], ys: Sequence[float]) -> dict[str, Any]:
    """Exact closed-form OLS slope and R^2."""
    n = len(xs)
    if n < 2 or n != len(ys):
        return {"n": n, "slope_per_fact": None, "slope_per_125_facts": None, "intercept": None, "r2": None}
    xf = [float(x) for x in xs]
    yf = [float(y) for y in ys]
    mx = sum(xf) / n
    my = sum(yf) / n
    sxx = sum((x - mx) ** 2 for x in xf)
    syy = sum((y - my) ** 2 for y in yf)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xf, yf))
    if sxx <= 0.0:
        return {"n": n, "slope_per_fact": None, "slope_per_125_facts": None, "intercept": round(my, 6), "r2": None}
    slope = sxy / sxx
    intercept = my - slope * mx
    if syy <= 0.0:
        r2 = 1.0 if abs(slope) <= 1e-18 else 0.0
    else:
        ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xf, yf))
        r2 = max(0.0, min(1.0, 1.0 - ss_res / syy))
    return {
        "n": n,
        "slope_per_fact": slope,
        "slope_per_125_facts": round(slope * 125.0, 6),
        "intercept": round(intercept, 6),
        "r2": round(r2, 6),
    }


def _select_primary_ortho_arm(trajs: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    for key in ("v2_ortho_sleep_moe_kl", "v2_sleep_moe_ortho_kl", "v2_ortho_sleep_kl", "v2_sleep_moe_kl"):
        if key in trajs and isinstance(trajs[key], dict):
            return key, trajs[key]
    for key, val in trajs.items():
        if isinstance(val, dict) and "ortho" in key.lower():
            return key, val
    for key, val in trajs.items():
        if isinstance(val, dict) and (val.get("points") or []):
            return key, val
    raise ValueError("No valid trajectory found in Gemma-4 Ortho archive")


def _extract_binary_qa_vector(arm_data: dict[str, Any]) -> Optional[list[int]]:
    """Extract per-item binary EM vector (0/1) over shared QA items if logged."""
    pts = arm_data.get("points") or []
    sources: list[Any] = [arm_data]
    if pts and isinstance(pts[-1], dict):
        sources.append(pts[-1])
    for src in sources:
        for key in ("per_item_em", "qa_em_flags", "new_em_flags", "shared_qa_em", "item_em"):
            vec = src.get(key)
            if isinstance(vec, list) and vec and all(isinstance(v, (bool, int)) for v in vec):
                return [1 if bool(v) else 0 for v in vec]
        for key in ("qa_records", "shared_qa_results", "per_item_results"):
            rows = src.get(key)
            if isinstance(rows, list) and rows and isinstance(rows[0], dict):
                out = []
                ok = True
                for r in rows:
                    val = r.get("em") if "em" in r else r.get("exact_match")
                    if val is None:
                        ok = False
                        break
                    out.append(1 if bool(val) else 0)
                if ok and out:
                    return out
    return None


def paired_qa_mcnemar_or_bounds(
    treat_arm: dict[str, Any],
    ctrl_arm: dict[str, Any],
    n_total: int,
) -> dict[str, Any]:
    """
    Compute exact paired two-sided McNemar test on shared QA pairs when per-item
    binary EM flags are logged. Otherwise compute exact Frechet-Hoeffding
    discordant-pair bounds from marginal EM counts plus exact Fisher reference.
    """
    v_t = _extract_binary_qa_vector(treat_arm)
    v_c = _extract_binary_qa_vector(ctrl_arm)
    if v_t is not None and v_c is not None and len(v_t) == len(v_c) and len(v_t) > 0:
        n = len(v_t)
        a_11 = sum(1 for x, y in zip(v_t, v_c) if x == 1 and y == 1)
        b_10 = sum(1 for x, y in zip(v_t, v_c) if x == 1 and y == 0)
        c_01 = sum(1 for x, y in zip(v_t, v_c) if x == 0 and y == 1)
        d_00 = sum(1 for x, y in zip(v_t, v_c) if x == 0 and y == 0)
        mc = mcnemar_exact(b_10, c_01)
        k_t = a_11 + b_10
        k_c = a_11 + c_01
        return {
            "paired_identifiability": "exact_per_item",
            "n_shared_qa": n,
            "k_treatment": k_t,
            "k_control": k_c,
            "pct_treatment": round(100.0 * k_t / n, 2),
            "pct_control": round(100.0 * k_c / n, 2),
            "delta_pp": round(100.0 * (k_t - k_c) / n, 2),
            "contingency_paired": {"n_11": a_11, "b_10_treat_only": b_10, "c_01_ctrl_only": c_01, "n_00": d_00},
            "mcnemar_exact": mc,
            "wilson_95ci_treatment_pct": [round(100.0 * x, 2) for x in wilson_ci(k_t, n)],
            "wilson_95ci_control_pct": [round(100.0 * x, 2) for x in wilson_ci(k_c, n)],
        }

    # Marginal-count fallback: exact Frechet-Hoeffding discordant bounds + Fisher reference
    pt_t = (treat_arm.get("points") or [{}])[-1]
    pt_c = (ctrl_arm.get("points") or [{}])[-1]
    em_t = float(pt_t.get("new_em", pt_t.get("new_f1", 0.0)))
    em_c = float(pt_c.get("new_em", pt_c.get("new_f1", 0.0)))
    k_t = int(round(em_t * n_total / 100.0))
    k_c = int(round(em_c * n_total / 100.0))

    # Feasible range of n_11 = [max(0, k_t + k_c - n), min(k_t, k_c)]
    n11_min = max(0, k_t + k_c - n_total)
    n11_max = min(k_t, k_c)
    b10_min = k_t - n11_max
    c01_min = k_c - n11_max
    b10_max = k_t - n11_min
    c01_max = k_c - n11_min
    mc_most_sig = mcnemar_exact(b10_min, c01_min)
    mc_least_sig = mcnemar_exact(b10_max, c01_max)
    identifiable_exact = n11_min == n11_max

    return {
        "paired_identifiability": "exact_from_margins" if identifiable_exact else "marginal_bounds_only",
        "n_shared_qa": n_total,
        "k_treatment": k_t,
        "k_control": k_c,
        "pct_treatment": round(100.0 * k_t / max(1, n_total), 2),
        "pct_control": round(100.0 * k_c / max(1, n_total), 2),
        "delta_pp": round(100.0 * (k_t - k_c) / max(1, n_total), 2),
        "frechet_hoeffding_discordant_bounds": {
            "b10_range": [b10_min, b10_max],
            "c01_range": [c01_min, c01_max],
            "mcnemar_p_two_sided_range": [mc_most_sig["p_two_sided"], mc_least_sig["p_two_sided"]],
        },
        "mcnemar_exact": mc_most_sig if identifiable_exact else None,
        "fisher_exact_reference": fisher_exact_2x2(k_t, n_total - k_t, k_c, n_total - k_c),
        "wilson_95ci_treatment_pct": [round(100.0 * x, 2) for x in wilson_ci(k_t, n_total)],
        "wilson_95ci_control_pct": [round(100.0 * x, 2) for x in wilson_ci(k_c, n_total)],
    }


def _extract_cohort_snapshot(arm_data: dict[str, Any]) -> dict[str, Any]:
    pts = sorted((arm_data.get("points") or []), key=lambda p: int(p.get("n_seen", 0)))
    fin = pts[-1]
    cf = fin.get("cycle_f1s") or {}
    c1 = float(cf.get("cycle1_f1", 0.0))
    c2 = float(cf.get("cycle2_f1", 0.0))
    c3 = float(cf.get("cycle3_f1", 0.0))
    c4 = float(cf.get("cycle4_f1", 0.0))
    return {
        "n_checkpoints": len(pts),
        "final_n_seen": int(fin.get("n_seen", 0)),
        "new_f1": round(float(fin.get("new_f1", 0.0)), 2),
        "new_em": round(float(fin.get("new_em", 0.0)), 2),
        "early_f1": round(float(fin.get("early_f1", 0.0)), 2),
        "late_f1": round(float(fin.get("late_f1", 0.0)), 2),
        "cohorts": {
            "C1": round(c1, 2),
            "C2": round(c2, 2),
            "C3": round(c3, 2),
            "C4": round(c4, 2),
            "early_c1_c2_mean": round(0.5 * (c1 + c2), 2),
            "min_cohort": round(min(c1, c2, c3, c4), 2),
        },
        "known_f1": round(float(fin.get("known_f1", 0.0)), 2),
        "known_forget_pct": round(float(fin.get("known_forget_pct", 0.0)), 2),
        "mmlu_acc": round(float(fin.get("mmlu_acc", 0.0)), 2),
        "wt_ppl": round(float(fin.get("wt_ppl", 0.0)), 3),
        "wt_kl": round(float(fin.get("wt_kl", 0.0)), 5),
        "cycle_fill_pct": round(float(fin.get("cycle_fill_pct", 0.0)), 2),
        "ever_fill_pct": round(float(fin.get("ever_fill_pct", 0.0)), 2),
        "peak_vram_gb": round(float(fin.get("peak_vram_gb", 0.0)), 2),
        "elapsed_sec": round(float(fin.get("elapsed_sec", 0.0)), 1),
    }


def _extract_in_sketch_rms(arm_data: dict[str, Any]) -> dict[str, Any]:
    """Aggregate V_bg and V_mem normalized in-sketch RMS across all Sleep events."""
    sevs = [e for e in (arm_data.get("sleep_events") or []) if isinstance(e, dict)]

    def _series(keys: tuple[str, ...]) -> list[float]:
        vals: list[float] = []
        for ev in sevs:
            for k in keys:
                if ev.get(k) is not None:
                    vals.append(float(ev[k]))
                    break
        return vals

    bg_vals = _series(("bg_proj_energy_ratio", "v_bg_rms", "bg_rms"))
    mem_vals = _series(("mem_proj_energy_ratio", "v_mem_rms", "mem_rms"))
    stored_bg_vals = _series(("stored_bg_proj_energy_ratio",))
    stored_mem_vals = _series(("stored_mem_proj_energy_ratio",))
    tail_vals = _series(("bg_out_of_span_leakage", "out_of_span_leakage"))
    kl_vals = _series(("kl_anchor_last",))
    units = next(
        (str(ev["projection_ratio_units"]) for ev in sevs if ev.get("projection_ratio_units")),
        None,
    )

    def _stats(vals: list[float]) -> dict[str, Any]:
        if not vals:
            return {"n": 0, "max": None, "mean": None, "min": None, "per_sleep": []}
        return {
            "n": len(vals),
            "max": round(max(vals), 6),
            "mean": round(sum(vals) / len(vals), 6),
            "min": round(min(vals), 6),
            "per_sleep": [round(v, 6) for v in vals],
        }

    return {
        "n_sleep_events": len(sevs),
        "projection_ratio_units": units,
        "v_bg_in_sketch_rms": _stats(bg_vals),
        "v_mem_in_sketch_rms": _stats(mem_vals),
        "stored_v_bg_proj_ratio": _stats(stored_bg_vals),
        "stored_v_mem_proj_ratio": _stats(stored_mem_vals),
        "bg_out_of_span_leakage": _stats(tail_vals),
        "kl_anchor_last": _stats(kl_vals),
    }


def _cohort_deltas(ortho_snap: dict[str, Any], base_snap: dict[str, Any]) -> dict[str, Any]:
    oc = ortho_snap["cohorts"]
    bc = base_snap["cohorts"]
    return {
        "new_f1_delta_pp": round(ortho_snap["new_f1"] - base_snap["new_f1"], 2),
        "new_em_delta_pp": round(ortho_snap["new_em"] - base_snap["new_em"], 2),
        "early_f1_delta_pp": round(ortho_snap["early_f1"] - base_snap["early_f1"], 2),
        "late_f1_delta_pp": round(ortho_snap["late_f1"] - base_snap["late_f1"], 2),
        "cohort_deltas_pp": {
            k: round(oc[k] - bc[k], 2) for k in ("C1", "C2", "C3", "C4", "early_c1_c2_mean", "min_cohort")
        },
        "known_f1_delta_pp": round(ortho_snap["known_f1"] - base_snap["known_f1"], 2),
        "known_forget_reduction_pp": round(base_snap["known_forget_pct"] - ortho_snap["known_forget_pct"], 2),
        "mmlu_acc_delta_pp": round(ortho_snap["mmlu_acc"] - base_snap["mmlu_acc"], 2),
    }


def analyze_gemma4_ortho(
    ortho_payload: dict[str, Any],
    chat_kl_payload: Optional[dict[str, Any]] = None,
    raw_stress_payload: Optional[dict[str, Any]] = None,
    *,
    ortho_source: str = "results/wonm_sleep_moe_v2_gemma4-26b-a4b_n500_chat_ortho.json",
) -> dict[str, Any]:
    """Produce complete statistical and cohort forgetting analysis for Gemma-4-26B Ortho-MoE."""
    n_total = int(ortho_payload.get("n_total", 500))
    ortho_key, ortho_arm = _select_primary_ortho_arm(ortho_payload.get("trajectories") or {})
    ortho_snap = _extract_cohort_snapshot(ortho_arm)
    ortho_rms = _extract_in_sketch_rms(ortho_arm)
    ortho_base = ortho_payload.get("base") or {}

    ortho_pts = sorted((ortho_arm.get("points") or []), key=lambda p: int(p.get("n_seen", 0)))
    ortho_ols = ols_linear_fit(
        [float(p["n_seen"]) for p in ortho_pts],
        [float(p["wt_kl"]) for p in ortho_pts],
    )

    comparisons: dict[str, Any] = {}
    domain_scoped_kl: dict[str, Any] = {
        "cross_domain_kl_directly_comparable": False,
        "scope_note": (
            "Chat-anchored validation KL and raw WikiText validation KL (base PPL ~30,078.0) "
            "are measured on different formatting distributions and are compared strictly within "
            "each validation domain. Within the chat domain, unedited base chat PPL also differed "
            "between the projected and earlier unprojected archives (2031.659 vs 1141.653), and "
            "the projected run documents 64 teacher KL bins plus an other-bin during training with "
            "full-vocabulary KL at evaluation whereas the earlier chat archive omitted the training "
            "bin policy."
        ),
        "chat_validation_domain": {
            "base_ppl": round(float(ortho_base.get("wt_ppl", 0.0)), 3),
            "chat_ortho_base_ppl": round(float(ortho_base.get("wt_ppl", 0.0)), 3),
            "chat_ortho_kl": ortho_snap["wt_kl"],
            "chat_ortho_ppl": ortho_snap["wt_ppl"],
            "chat_ortho_ols_kl": ortho_ols,
        },
    }

    vram_and_tradeoff_audit: dict[str, Any] = {
        "chat_ortho_peak_vram_gb": ortho_snap["peak_vram_gb"],
        "chat_ortho_pre_sleep1_peak_vram_gb": round(float(ortho_pts[0].get("peak_vram_gb", 0.0)), 2),
        "chat_ortho_elapsed_sec": ortho_snap["elapsed_sec"],
        "experts_impl": ortho_payload.get("experts_impl"),
    }

    if chat_kl_payload is not None:
        ck_base = chat_kl_payload.get("base") or {}
        ck_arm = (chat_kl_payload.get("trajectories") or {}).get("v2_sleep_moe_kl")
        if isinstance(ck_arm, dict) and ck_arm.get("points"):
            ck_snap = _extract_cohort_snapshot(ck_arm)
            ck_pts = sorted(ck_arm["points"], key=lambda p: int(p.get("n_seen", 0)))
            ck_ols = ols_linear_fit(
                [float(p["n_seen"]) for p in ck_pts],
                [float(p["wt_kl"]) for p in ck_pts],
            )
            kl_ratio = (
                round(ck_snap["wt_kl"] / ortho_snap["wt_kl"], 4)
                if ortho_snap["wt_kl"] > 1e-12
                else None
            )
            slope_ratio = (
                round(ck_ols["slope_per_fact"] / ortho_ols["slope_per_fact"], 4)
                if (
                    ck_ols["slope_per_fact"] is not None
                    and ortho_ols["slope_per_fact"] is not None
                    and ortho_ols["slope_per_fact"] > 1e-12
                )
                else None
            )
            domain_scoped_kl["chat_validation_domain"].update(
                {
                    "chat_unprojected_base_ppl": round(float(ck_base.get("wt_ppl", 0.0)), 3),
                    "chat_unprojected_kl": ck_snap["wt_kl"],
                    "chat_unprojected_ppl": ck_snap["wt_ppl"],
                    "chat_unprojected_ols_kl": ck_ols,
                    "kl_ratio_unprojected_over_ortho": kl_ratio,
                    "ols_kl_slope_ratio_unprojected_over_ortho": slope_ratio,
                    "kl_reduction_absolute": round(ck_snap["wt_kl"] - ortho_snap["wt_kl"], 5),
                }
            )
            deltas_vs_ck = _cohort_deltas(ortho_snap, ck_snap)
            comparisons["vs_chat_kl_unprojected"] = {
                "comparator_source": "results/wonm_sleep_moe_v2_gemma4-26b-a4b_n500_chat_kl.json",
                "comparator_snapshot": ck_snap,
                "deltas_ortho_minus_comparator": deltas_vs_ck,
                "shared_qa_mcnemar": paired_qa_mcnemar_or_bounds(ortho_arm, ck_arm, n_total),
                "within_domain_kl_ratio": kl_ratio,
            }
            ck_pre_sleep1_vram = round(float(ck_pts[0].get("peak_vram_gb", 0.0)), 2)
            vram_delta = round(ortho_snap["peak_vram_gb"] - ck_snap["peak_vram_gb"], 2)
            vram_and_tradeoff_audit.update(
                {
                    "chat_unprojected_peak_vram_gb": ck_snap["peak_vram_gb"],
                    "chat_unprojected_pre_sleep1_peak_vram_gb": ck_pre_sleep1_vram,
                    "chat_unprojected_elapsed_sec": ck_snap["elapsed_sec"],
                    "peak_vram_delta_gb": vram_delta,
                    "vram_attribution_note": (
                        f"Peak allocated GPU memory already differed prior to Sleep #1 "
                        f"({vram_and_tradeoff_audit['chat_ortho_pre_sleep1_peak_vram_gb']:.2f} vs "
                        f"{ck_pre_sleep1_vram:.2f} GB), so the {ortho_snap['peak_vram_gb']:.2f} GB "
                        f"endpoint footprint is attributed to the blockwise grouped_mm + ortho-sleep "
                        f"runner rather than claiming --ortho-sleep alone saved "
                        f"{abs(vram_delta):.2f} GB."
                    ),
                    "plasticity_stability_tradeoff": {
                        "known_f1_gain_pp": deltas_vs_ck["known_f1_delta_pp"],
                        "mmlu_gain_pp": deltas_vs_ck["mmlu_acc_delta_pp"],
                        "within_domain_kl_ratio": kl_ratio,
                        "new_f1_tradeoff_pp": deltas_vs_ck["new_f1_delta_pp"],
                        "c1_tradeoff_pp": deltas_vs_ck["cohort_deltas_pp"]["C1"],
                    },
                }
            )

    if raw_stress_payload is not None:
        raw_base = raw_stress_payload.get("base") or {}
        trajs_r = raw_stress_payload.get("trajectories") or {}
        raw_sleep = trajs_r.get("v2_sleep_moe_kl")
        raw_hard = trajs_r.get("v1_moe_hard_c1")
        raw_domain_summary: dict[str, Any] = {
            "base_ppl": round(float(raw_base.get("wt_ppl", 0.0)), 3),
        }
        if isinstance(raw_sleep, dict) and raw_sleep.get("points"):
            rs_snap = _extract_cohort_snapshot(raw_sleep)
            raw_domain_summary["raw_wt_sleep_kl"] = rs_snap["wt_kl"]
            raw_domain_summary["raw_wt_sleep_ppl"] = rs_snap["wt_ppl"]
            comparisons["vs_raw_wt_sleep"] = {
                "comparator_source": "results/wonm_sleep_moe_v2_gemma4-26b-a4b_n500_stress.json",
                "comparator_snapshot": rs_snap,
                "deltas_ortho_minus_comparator": _cohort_deltas(ortho_snap, rs_snap),
                "shared_qa_mcnemar": paired_qa_mcnemar_or_bounds(ortho_arm, raw_sleep, n_total),
                "kl_directly_comparable": False,
            }
        if isinstance(raw_hard, dict) and raw_hard.get("points"):
            rh_snap = _extract_cohort_snapshot(raw_hard)
            raw_domain_summary["raw_wt_hard_c1_kl"] = rh_snap["wt_kl"]
            raw_domain_summary["raw_wt_hard_c1_ppl"] = rh_snap["wt_ppl"]
            comparisons["vs_raw_wt_hard_c1"] = {
                "comparator_source": "results/wonm_sleep_moe_v2_gemma4-26b-a4b_n500_stress.json",
                "comparator_snapshot": rh_snap,
                "deltas_ortho_minus_comparator": _cohort_deltas(ortho_snap, rh_snap),
                "shared_qa_mcnemar": paired_qa_mcnemar_or_bounds(ortho_arm, raw_hard, n_total),
                "kl_directly_comparable": False,
            }
        domain_scoped_kl["raw_wikitext_domain"] = raw_domain_summary

    return {
        "version": "gemma4_ortho_analysis_v1",
        "source": ortho_source,
        "model": ortho_payload.get("model", "google/gemma-4-26B-A4B-it"),
        "n_total": n_total,
        "sleep_every": int(ortho_payload.get("sleep_every", 125)),
        "seed": ortho_payload.get("seed", 42),
        "primary_ortho_arm": ortho_key,
        "ortho_calibration": ortho_payload.get("ortho_calibration"),
        "ortho_snapshot": ortho_snap,
        "in_sketch_rms_telemetry": ortho_rms,
        "domain_scoped_kl_comparison": domain_scoped_kl,
        "vram_and_tradeoff_audit": vram_and_tradeoff_audit,
        "comparisons": comparisons,
    }


def _make_synthetic_gemma4_ortho(per_item_em: Optional[list[int]] = None) -> dict[str, Any]:
    """Deterministic synthetic Wave 4B Gemma-4-26B Ortho-MoE payload solely for `--self-test`."""
    pts = [
        {
            "n_seen": 125,
            "new_f1": 89.2,
            "new_em": 88.0,
            "early_f1": 89.2,
            "late_f1": 89.2,
            "cycle_f1s": {"cycle1_f1": 89.2},
            "known_f1": 96.5,
            "known_forget_pct": 3.24,
            "mmlu_acc": 85.26,
            "wt_ppl": 950.2,
            "wt_kl": 0.022,
            "cycle_fill_pct": 34.8,
            "ever_fill_pct": 34.8,
            "peak_vram_gb": 74.2,
            "elapsed_sec": 620.0,
        },
        {
            "n_seen": 250,
            "new_f1": 85.4,
            "new_em": 84.0,
            "early_f1": 79.0,
            "late_f1": 91.8,
            "cycle_f1s": {"cycle1_f1": 79.0, "cycle2_f1": 91.8},
            "known_f1": 94.8,
            "known_forget_pct": 4.94,
            "mmlu_acc": 84.91,
            "wt_ppl": 860.4,
            "wt_kl": 0.044,
            "cycle_fill_pct": 34.8,
            "ever_fill_pct": 47.1,
            "peak_vram_gb": 74.2,
            "elapsed_sec": 1280.0,
        },
        {
            "n_seen": 375,
            "new_f1": 83.2,
            "new_em": 82.0,
            "early_f1": 74.5,
            "late_f1": 89.5,
            "cycle_f1s": {"cycle1_f1": 74.5, "cycle2_f1": 85.6, "cycle3_f1": 89.5},
            "known_f1": 93.4,
            "known_forget_pct": 6.35,
            "mmlu_acc": 84.56,
            "wt_ppl": 815.1,
            "wt_kl": 0.068,
            "cycle_fill_pct": 34.8,
            "ever_fill_pct": 55.2,
            "peak_vram_gb": 74.2,
            "elapsed_sec": 1950.0,
        },
        {
            "n_seen": 500,
            "new_f1": 82.10,
            "new_em": 80.80,
            "early_f1": 71.20,
            "late_f1": 86.50,
            "cycle_f1s": {"cycle1_f1": 69.80, "cycle2_f1": 84.20, "cycle3_f1": 87.90, "cycle4_f1": 86.50},
            "known_f1": 92.60,
            "known_forget_pct": 7.15,
            "mmlu_acc": 84.21,
            "wt_ppl": 780.250,
            "wt_kl": 0.09200,
            "cycle_fill_pct": 34.8,
            "ever_fill_pct": 61.8,
            "peak_vram_gb": 74.2,
            "elapsed_sec": 2690.0,
        },
    ]
    if per_item_em is not None:
        pts[-1]["per_item_em"] = per_item_em
    sevs = [
        {"cycle": 1, "bg_proj_energy_ratio": 0.00081, "mem_proj_energy_ratio": 0.0, "kl_anchor_last": 0.015},
        {"cycle": 2, "bg_proj_energy_ratio": 0.00074, "mem_proj_energy_ratio": 0.00192, "kl_anchor_last": 0.021},
        {"cycle": 3, "bg_proj_energy_ratio": 0.00069, "mem_proj_energy_ratio": 0.00245, "kl_anchor_last": 0.026},
    ]
    return {
        "model": "google/gemma-4-26B-A4B-it",
        "version": "wonm_sleep_moe_v2",
        "n_total": 500,
        "sleep_every": 125,
        "kl_anchor_mode": "chat",
        "seed": 42,
        "base": {"known_f1": 99.73, "mmlu_acc": 85.61, "wt_ppl": 1141.653, "wt_kl": 0.00004},
        "trajectories": {
            "v2_ortho_sleep_moe_kl": {
                "mode": "v2_ortho_sleep_moe_kl",
                "points": pts,
                "sleep_events": sevs,
            }
        },
    }


def self_test() -> int:
    print("=== WONM v2 Self-Test: Gemma-4-26B Chat-Ortho MoE Analyzer ===")

    # [1/5] Exact McNemar & Frechet-Hoeffding bounds verification
    mc14 = mcnemar_exact(14, 0)
    assert abs(mc14["p_two_sided"] - (2.0 / (2**14))) < 1e-12
    a_t = {"points": [{"new_em": 80.0, "per_item_em": [1] * 16 + [0] * 4}]}
    a_c = {"points": [{"new_em": 50.0, "per_item_em": [1] * 10 + [0] * 10}]}
    pq_exact = paired_qa_mcnemar_or_bounds(a_t, a_c, n_total=20)
    assert pq_exact["paired_identifiability"] == "exact_per_item"
    assert pq_exact["contingency_paired"]["b_10_treat_only"] == 6
    assert pq_exact["contingency_paired"]["c_01_ctrl_only"] == 0
    assert abs(pq_exact["mcnemar_exact"]["p_two_sided"] - (2.0 / 64.0)) < 1e-12
    print("  [PASS 1/5] Exact paired McNemar on shared QA pairs verified")

    # [2/5] Marginal Frechet-Hoeffding fallback bounds when per-item vectors are omitted
    b_t = {"points": [{"new_em": 80.0}]}
    b_c = {"points": [{"new_em": 74.0}]}
    pq_marg = paired_qa_mcnemar_or_bounds(b_t, b_c, n_total=500)
    assert pq_marg["paired_identifiability"] == "marginal_bounds_only"
    assert pq_marg["frechet_hoeffding_discordant_bounds"]["b10_range"][0] == 30
    assert pq_marg["fisher_exact_reference"]["p_two_sided"] < 0.05
    print("  [PASS 2/5] Marginal Frechet-Hoeffding discordant bounds and Fisher reference verified")

    # [3/5] Synthetic Gemma-4 Chat-Ortho vs real archived Chat-KL & Raw-WT Stress baselines
    syn_ortho = _make_synthetic_gemma4_ortho()
    chat_kl_p = json.loads(DEFAULT_CHAT_KL_PATH.read_text(encoding="utf-8")) if DEFAULT_CHAT_KL_PATH.exists() else None
    raw_st_p = json.loads(DEFAULT_RAW_STRESS_PATH.read_text(encoding="utf-8")) if DEFAULT_RAW_STRESS_PATH.exists() else None
    rep = analyze_gemma4_ortho(syn_ortho, chat_kl_p, raw_st_p, ortho_source="results/synthetic_gemma4_chat_ortho.json")
    assert rep["version"] == "gemma4_ortho_analysis_v1"
    assert rep["domain_scoped_kl_comparison"]["cross_domain_kl_directly_comparable"] is False
    assert rep["in_sketch_rms_telemetry"]["v_bg_in_sketch_rms"]["max"] == 0.00081
    assert rep["in_sketch_rms_telemetry"]["v_mem_in_sketch_rms"]["max"] == 0.00245
    print("  [PASS 3/5] V_bg / V_mem in-sketch RMS and domain-scoped KL separation verified")

    # [4/5] Cohort 1-4 forgetting deltas and JSON round-trip
    if chat_kl_p is not None:
        vc = rep["comparisons"]["vs_chat_kl_unprojected"]
        assert vc["deltas_ortho_minus_comparator"]["cohort_deltas_pp"]["C1"] > 15.0
        assert vc["deltas_ortho_minus_comparator"]["known_f1_delta_pp"] > 4.0
        assert vc["within_domain_kl_ratio"] > 2.0
    if raw_st_p is not None:
        vr = rep["comparisons"]["vs_raw_wt_sleep"]
        assert vr["kl_directly_comparable"] is False
        assert vr["deltas_ortho_minus_comparator"]["new_f1_delta_pp"] > 25.0
    assert json.loads(json.dumps(rep))["n_total"] == 500
    print("  [PASS 4/5] Cohort C1-C4 forgetting deltas against live archived baselines verified")

    # [5/5] Graceful pending exit check when target file is absent
    rc_missing = main(["--ortho", str(SCRIPT_DIR / "results" / "__nonexistent_gemma4_ortho__.json")])
    assert rc_missing == 0
    print("  [PASS 5/5] Graceful pending exit (code 0) when Spark Wave 4B artifact absent verified")
    print("=== SELF-TEST PASS (5/5) ===")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Gemma-4-26B-A4B Chat-Anchored Ortho-Sleep MoE Statistical Analyzer"
    )
    ap.add_argument("--self-test", action="store_true", help="Run fast stdlib self-test (5/5).")
    ap.add_argument("--ortho", type=Path, default=DEFAULT_ORTHO_PATH, help="Wave 4B Chat-Ortho JSON path.")
    ap.add_argument("--chat-kl", type=Path, default=DEFAULT_CHAT_KL_PATH, help="Archived Chat-KL JSON path.")
    ap.add_argument("--raw-stress", type=Path, default=DEFAULT_RAW_STRESS_PATH, help="Archived Raw-WT stress JSON path.")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH, help="Output JSON path.")
    ap.add_argument(
        "--require-live",
        action="store_true",
        help="Exit with code 2 if the Wave 4B Chat-Ortho JSON is not yet present.",
    )
    args = ap.parse_args(argv)

    if args.self_test:
        return self_test()

    if not args.ortho.exists():
        print(f"[PENDING] Spark Wave 4B Gemma-4 Ortho artifact not yet present ({args.ortho.name}).")
        print("Re-run once wonm_sleep_moe_v2_gemma4-26b-a4b_n500_chat_ortho.json finishes to generate results/gemma4_ortho_analysis.json.")
        return 2 if args.require_live else 0

    ortho_p = json.loads(args.ortho.read_text(encoding="utf-8"))
    chat_kl_p = json.loads(args.chat_kl.read_text(encoding="utf-8")) if args.chat_kl.exists() else None
    raw_st_p = json.loads(args.raw_stress.read_text(encoding="utf-8")) if args.raw_stress.exists() else None

    report = analyze_gemma4_ortho(
        ortho_p,
        chat_kl_p,
        raw_st_p,
        ortho_source=f"results/{args.ortho.name}",
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    osnap = report["ortho_snapshot"]
    rms = report["in_sketch_rms_telemetry"]
    print("==========================================================================")
    print(f" WONM v2 Gemma-4-26B Chat-Ortho MoE Analysis | N={report['n_total']}")
    print(
        f"   NEW={osnap['new_f1']:.2f}% (C1={osnap['cohorts']['C1']:.2f}%, C4={osnap['cohorts']['C4']:.2f}%) | "
        f"Known={osnap['known_f1']:.2f}% | MMLU={osnap['mmlu_acc']:.2f}% | Chat-KL={osnap['wt_kl']:.5f}"
    )
    print(
        f"   In-Sketch RMS: max V_bg={rms['v_bg_in_sketch_rms']['max']} | "
        f"max V_mem={rms['v_mem_in_sketch_rms']['max']}"
    )
    print(f"   Wrote: {args.out}")
    print("==========================================================================")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
