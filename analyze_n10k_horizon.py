#!/usr/bin/env python3
"""
Extreme-Horizon N=10,000 Continual Learning & Theorem 4 Saturation Analyzer
===========================================================================

Pure Python standard-library statistical and theoretical analyzer for the
extreme-horizon Qwen3-4B N=10,000 continual learning benchmark
(`results/wonm_ortho_sleep_v2_qwen_qwen3-4b_n10000_tuned.json` or
`results/ortho_sleep_qwen3-4b_n10000_tuned.json`).

Computes:
  1. Exact OLS KL drift slopes (per fact, per 500 facts, per 1k facts), R^2,
     and pairwise OLS KL slope ratios vs `v2_ortho_sleep_kl`.
  2. v1 vs v2 late-horizon plasticity-extinction gap (both final checkpoint and
     post-saturation cycles where `n_seen > T_fill`) with exact two-sided
     sign-flip permutation / binomial sign tests and deterministic seeded
     bootstrap 95% confidence intervals (n_boot=10,000, seed=42).
  3. Theorem 4 fill-horizon saturation diagnostic: exact writable slot capacity
     K, full-allocation capacity `floor(K / top_k)`, cumulative demand ratio
     `N * top_k / K`, within-window demand ratio `W * top_k / K`, observed peak
     fill percentages, and Ortho-Sleep null-space leakage (`bg_proj_energy_ratio`).
  4. Structured JSON output written to `results/n10k_horizon_analysis.json`.

Exits gracefully with status 0 (creating no output file) when the target N=10,000
GPU artifact is not yet present, unless `--require-live` is passed.

Usage:
  python3 wonm-v2/analyze_n10k_horizon.py --self-test
  python3 wonm-v2/analyze_n10k_horizon.py
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
from typing import Any, Optional, Sequence


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_RESULTS_DIR = SCRIPT_DIR / "results"
DEFAULT_CANDIDATE_INPUTS: tuple[Path, ...] = (
    DEFAULT_RESULTS_DIR / "wonm_ortho_sleep_v2_qwen_qwen3-4b_n10000_tuned.json",
    DEFAULT_RESULTS_DIR / "ortho_sleep_qwen3-4b_n10000_tuned.json",
)
DEFAULT_OUT = DEFAULT_RESULTS_DIR / "n10k_horizon_analysis.json"
PRIMARY_ARM = "v2_ortho_sleep_kl"

# Exact protected-capacity lookup (sum over layers of floor(d_ff * 0.85))
_KNOWN_WRITABLE_SLOTS: dict[str, int] = {
    "qwen3-4b": 36 * 8268,      # 297,648 -> 1,162 full allocations + 176 remainder at k=256
    "smollm2-1.7b": 24 * 6963,  # 167,112 ->   652 full allocations + 200 remainder at k=256
}


def ps_harmonic_mean(new_f1: float, known_f1: float) -> float:
    """Plasticity-Stability harmonic mean 2 * NEW * Known / (NEW + Known)."""
    if new_f1 <= 0.0 or known_f1 <= 0.0:
        return 0.0
    return (2.0 * new_f1 * known_f1) / (new_f1 + known_f1)


def ols_linear_fit(xs: Sequence[float], ys: Sequence[float]) -> dict[str, Any]:
    """Exact closed-form ordinary least squares fit y = intercept + slope * x."""
    if len(xs) != len(ys):
        raise ValueError("xs and ys must have identical lengths")
    n = len(xs)
    if n < 2:
        return {
            "n": n,
            "slope_per_fact": None,
            "slope_per_500_facts": None,
            "slope_per_1k_facts": None,
            "intercept": None,
            "r2": None,
        }
    xf = [float(x) for x in xs]
    yf = [float(y) for y in ys]
    mx = sum(xf) / n
    my = sum(yf) / n
    sxx = sum((x - mx) ** 2 for x in xf)
    syy = sum((y - my) ** 2 for y in yf)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xf, yf))
    if sxx <= 0.0:
        return {
            "n": n,
            "slope_per_fact": None,
            "slope_per_500_facts": None,
            "slope_per_1k_facts": None,
            "intercept": my,
            "r2": None,
        }
    slope = sxy / sxx
    intercept = my - slope * mx
    if syy <= 0.0:
        r2 = 1.0 if abs(slope) <= 1e-18 else 0.0
    else:
        ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xf, yf))
        r2 = max(0.0, min(1.0, 1.0 - (ss_res / syy)))
    return {
        "n": n,
        "slope_per_fact": slope,
        "slope_per_500_facts": round(slope * 500.0, 8),
        "slope_per_1k_facts": round(slope * 1000.0, 8),
        "intercept": round(intercept, 8),
        "r2": round(r2, 6),
    }


def deterministic_bootstrap_ci(
    values: Sequence[float],
    *,
    n_boot: int = 10_000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Deterministic percentile bootstrap 95% confidence interval for the mean."""
    vals = [float(v) for v in values]
    n = len(vals)
    if n == 0:
        return {"n": 0, "mean": None, "ci95_lo": None, "ci95_hi": None, "n_boot": n_boot, "seed": seed}
    mean_v = sum(vals) / n
    if n == 1:
        return {
            "n": 1,
            "mean": round(mean_v, 6),
            "ci95_lo": round(mean_v, 6),
            "ci95_hi": round(mean_v, 6),
            "n_boot": n_boot,
            "seed": seed,
        }
    rng = random.Random(seed)
    means: list[float] = []
    inv_n = 1.0 / n
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += vals[rng.randrange(n)]
        means.append(s * inv_n)
    means.sort()
    lo_idx = max(0, min(n_boot - 1, int(math.floor((alpha / 2.0) * (n_boot - 1)))))
    hi_idx = max(0, min(n_boot - 1, int(math.ceil((1.0 - alpha / 2.0) * (n_boot - 1)))))
    return {
        "n": n,
        "mean": round(mean_v, 6),
        "ci95_lo": round(means[lo_idx], 6),
        "ci95_hi": round(means[hi_idx], 6),
        "n_boot": n_boot,
        "seed": seed,
    }


def paired_sign_flip_and_bootstrap(
    diffs: Sequence[float],
    *,
    n_boot: int = 10_000,
    n_perm_mc: int = 20_000,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Paired advantage test on per-cycle differences `diffs` (positive favors Ortho-Sleep):
      - Exact 2^n two-sided sign-flip permutation test when n <= 16
        (or deterministic seeded Monte Carlo sign-flip test when n > 16).
      - Exact two-sided binomial sign test for any n.
      - Deterministic seeded bootstrap 95% confidence interval for the mean gap.
    """
    ds = [float(x) for x in diffs]
    n = len(ds)
    if n == 0:
        return {
            "n_pairs": 0,
            "mean_diff": None,
            "median_diff": None,
            "min_diff": None,
            "max_diff": None,
            "n_wins": 0,
            "n_losses": 0,
            "n_ties": 0,
            "p_sign_two_sided": 1.0,
            "p_sign_flip_two_sided": 1.0,
            "sign_flip_method": "empty",
            "bootstrap_ci95": deterministic_bootstrap_ci([], n_boot=n_boot, seed=seed),
        }

    mean_d = sum(ds) / n
    sorted_d = sorted(ds)
    mid = n // 2
    med_d = sorted_d[mid] if (n % 2 == 1) else 0.5 * (sorted_d[mid - 1] + sorted_d[mid])
    n_wins = sum(1 for x in ds if x > 1e-12)
    n_losses = sum(1 for x in ds if x < -1e-12)
    n_ties = n - n_wins - n_losses

    n_nz = n_wins + n_losses
    if n_nz == 0:
        p_sign = 1.0
    else:
        k = min(n_wins, n_losses)
        p_sign = min(1.0, 2.0 * sum(math.comb(n_nz, i) for i in range(k + 1)) / (2.0**n_nz))

    obs_abs = abs(sum(ds))
    tol = 1e-12
    if n <= 16:
        n_ge = 0
        total = 1 << n
        for mask in range(total):
            s = 0.0
            for i in range(n):
                s += ds[i] if ((mask >> i) & 1) else -ds[i]
            if abs(s) + tol >= obs_abs:
                n_ge += 1
        p_flip = n_ge / float(total)
        method = f"exact_2^{n}"
    else:
        rng = random.Random(seed + 1009)
        n_ge = 1  # include observed statistic for conservative finite-sample validity
        for _ in range(n_perm_mc):
            s = 0.0
            for x in ds:
                s += x if rng.getrandbits(1) else -x
            if abs(s) + tol >= obs_abs:
                n_ge += 1
        p_flip = n_ge / float(n_perm_mc + 1)
        method = f"seeded_mc_{n_perm_mc}"

    return {
        "n_pairs": n,
        "mean_diff": round(mean_d, 6),
        "median_diff": round(med_d, 6),
        "min_diff": round(min(ds), 6),
        "max_diff": round(max(ds), 6),
        "n_wins": n_wins,
        "n_losses": n_losses,
        "n_ties": n_ties,
        "p_sign_two_sided": p_sign,
        "p_sign_flip_two_sided": p_flip,
        "sign_flip_method": method,
        "bootstrap_ci95": deterministic_bootstrap_ci(ds, n_boot=n_boot, seed=seed),
    }


def _infer_writable_capacity(payload: dict[str, Any]) -> tuple[int, str]:
    """Infer total writable slot capacity K (exact architecture table or observed fill ratio)."""
    model_low = str(payload.get("model", "")).lower()
    for tag, exact_k in _KNOWN_WRITABLE_SLOTS.items():
        if tag in model_low:
            return exact_k, f"exact_architecture_table:{tag}"

    # Fallback: infer from observed unique_slots / (fill_pct / 100)
    estimates: list[float] = []
    for arm_data in (payload.get("trajectories") or {}).values():
        if not isinstance(arm_data, dict):
            continue
        for pt in arm_data.get("points") or []:
            for u_key, f_key in (("unique_slots_cycle", "cycle_fill_pct"), ("unique_slots_ever", "ever_fill_pct")):
                u = pt.get(u_key)
                f = pt.get(f_key)
                if isinstance(u, (int, float)) and isinstance(f, (int, float)) and u > 0 and f > 0:
                    estimates.append(float(u) / (float(f) / 100.0))
    if estimates:
        estimates.sort()
        return int(round(estimates[len(estimates) // 2])), "inferred_from_fill_ratio"
    return 0, "unknown"


def compute_theorem4_fill_diagnostic(payload: dict[str, Any]) -> dict[str, Any]:
    """
    Theorem 4 Fill-Horizon Saturation Diagnostic:
      - Writable protected slot capacity K
      - Exact full-allocation count floor(K / top_k) and remainder K % top_k
      - Cumulative stream demand N * top_k / K vs within-window demand W * top_k / K
      - Observed per-arm fill percentages, max hits, and null-space bg_proj_energy_ratio.
    """
    n_total = int(payload.get("n_total", 0))
    sleep_every = int(payload.get("sleep_every", 500))
    top_k = int(payload.get("top_k", 256))
    cap_k, cap_source = _infer_writable_capacity(payload)

    full_allocs = (cap_k // top_k) if (cap_k > 0 and top_k > 0) else None
    remainder_slots = (cap_k % top_k) if (cap_k > 0 and top_k > 0) else None
    cum_demand_slots = n_total * top_k
    window_demand_slots = sleep_every * top_k
    cum_demand_pct = round(100.0 * cum_demand_slots / cap_k, 2) if cap_k > 0 else None
    cum_demand_multiple = round(cum_demand_slots / cap_k, 4) if cap_k > 0 else None
    window_demand_pct = round(100.0 * window_demand_slots / cap_k, 2) if cap_k > 0 else None

    per_arm_obs: dict[str, Any] = {}
    for arm, arm_data in (payload.get("trajectories") or {}).items():
        if not isinstance(arm_data, dict):
            continue
        pts = [p for p in (arm_data.get("points") or []) if isinstance(p, dict)]
        sevs = [e for e in (arm_data.get("sleep_events") or []) if isinstance(e, dict)]
        cyc_fills = [float(p["cycle_fill_pct"]) for p in pts if p.get("cycle_fill_pct") is not None]
        ever_fills = [float(p["ever_fill_pct"]) for p in pts if p.get("ever_fill_pct") is not None]
        max_hits = [int(p["max_cycle_hits"]) for p in pts if p.get("max_cycle_hits") is not None]
        bg_ratios = [float(e["bg_proj_energy_ratio"]) for e in sevs if e.get("bg_proj_energy_ratio") is not None]
        mem_ratios = [float(e["mem_proj_energy_ratio"]) for e in sevs if e.get("mem_proj_energy_ratio") is not None]
        n_post_cap = (
            sum(1 for p in pts if int(p.get("n_seen", 0)) > full_allocs)
            if full_allocs is not None
            else 0
        )
        max_h = max(max_hits) if max_hits else None
        late_vals = [float(p["late_f1"]) for p in pts if p.get("late_f1") is not None]
        c_max_ext_n = (max_h * full_allocs) if (max_h is not None and max_h > 1 and full_allocs is not None) else None
        per_arm_obs[arm] = {
            "n_checkpoints": len(pts),
            "n_sleep_events": len(sevs),
            "n_checkpoints_beyond_t_fill": n_post_cap,
            "max_cycle_fill_pct": round(max(cyc_fills), 2) if cyc_fills else None,
            "final_cycle_fill_pct": round(cyc_fills[-1], 2) if cyc_fills else None,
            "max_ever_fill_pct": round(max(ever_fills), 2) if ever_fills else None,
            "max_cycle_hits": max_h,
            "soft_rollover_c_max_extinction_n": c_max_ext_n,
            "late_f1_peak": round(max(late_vals), 2) if late_vals else None,
            "late_f1_final": round(late_vals[-1], 2) if late_vals else None,
            "late_f1_extinction_detected": (
                (max(late_vals) >= 80.0 and late_vals[-1] < 50.0) if late_vals else None
            ),
            "peak_bg_proj_energy_ratio": round(max(bg_ratios), 6) if bg_ratios else None,
            "mean_bg_proj_energy_ratio": round(sum(bg_ratios) / len(bg_ratios), 6) if bg_ratios else None,
            "peak_mem_proj_energy_ratio": round(max(mem_ratios), 6) if mem_ratios else None,
            "within_window_saturation_avoided": (
                (max(cyc_fills) < 99.5) if cyc_fills else None
            ),
        }

    return {
        "model": payload.get("model"),
        "n_total": n_total,
        "sleep_every": sleep_every,
        "top_k": top_k,
        "writable_capacity_slots": cap_k,
        "capacity_source": cap_source,
        "full_allocations_capacity_t_fill": full_allocs,
        "remainder_slots": remainder_slots,
        "cumulative_demand_slots": cum_demand_slots,
        "cumulative_demand_pct_of_capacity": cum_demand_pct,
        "cumulative_demand_multiple": cum_demand_multiple,
        "within_window_demand_slots": window_demand_slots,
        "within_window_demand_pct_of_capacity": window_demand_pct,
        "per_arm_observed": per_arm_obs,
    }


def _arm_summary(arm: str, arm_data: dict[str, Any], base: dict[str, Any]) -> dict[str, Any]:
    pts = [p for p in (arm_data.get("points") or []) if isinstance(p, dict)]
    if not pts:
        return {"arm": arm, "n_checkpoints": 0, "complete": False}
    pts_sorted = sorted(pts, key=lambda p: int(p.get("n_seen", 0)))
    xs = [float(p["n_seen"]) for p in pts_sorted]
    kls = [float(p["wt_kl"]) for p in pts_sorted]
    base_kl = float(base.get("wt_kl", 0.0))

    ols_ckpt = ols_linear_fit(xs, kls)
    ols_origin = ols_linear_fit([0.0] + xs, [base_kl] + kls)
    fin = pts_sorted[-1]
    cyc_f1s = fin.get("cycle_f1s") or {}
    sorted_cyc_keys = sorted(
        cyc_f1s.keys(),
        key=lambda k: int("".join(ch for ch in k if ch.isdigit()) or "0"),
    )
    first_cyc_f1 = float(cyc_f1s[sorted_cyc_keys[0]]) if sorted_cyc_keys else None
    last_cyc_f1 = float(cyc_f1s[sorted_cyc_keys[-1]]) if sorted_cyc_keys else None

    new_f1 = float(fin["new_f1"])
    known_f1 = float(fin["known_f1"])
    mmlu_acc = float(fin["mmlu_acc"])
    wt_ppl = float(fin["wt_ppl"])
    wt_kl = float(fin["wt_kl"])
    early_f1 = float(fin["early_f1"]) if fin.get("early_f1") is not None else first_cyc_f1
    late_f1 = float(fin["late_f1"]) if fin.get("late_f1") is not None else last_cyc_f1
    base_mmlu = float(base.get("mmlu_acc", mmlu_acc))

    return {
        "arm": arm,
        "n_checkpoints": len(pts_sorted),
        "final_n_seen": int(fin["n_seen"]),
        "final": {
            "new_f1": round(new_f1, 2),
            "known_f1": round(known_f1, 2),
            "known_forget_pct": round(float(fin.get("known_forget_pct", 0.0)), 2),
            "mmlu_acc": round(mmlu_acc, 2),
            "mmlu_delta_pp": round(mmlu_acc - base_mmlu, 2),
            "wt_ppl": round(wt_ppl, 3),
            "wt_kl": round(wt_kl, 5),
            "early_f1": round(early_f1, 2) if early_f1 is not None else None,
            "late_f1": round(late_f1, 2) if late_f1 is not None else None,
            "first_cycle_f1": round(first_cyc_f1, 2) if first_cyc_f1 is not None else None,
            "last_cycle_f1": round(last_cyc_f1, 2) if last_cyc_f1 is not None else None,
            "ps_harmonic_mean": round(ps_harmonic_mean(new_f1, known_f1), 2),
            "peak_vram_gb": round(float(fin.get("peak_vram_gb", 0.0)), 2),
        },
        "ols_kl_checkpoints": ols_ckpt,
        "ols_kl_with_origin": ols_origin,
        "n_sleep_events": len(arm_data.get("sleep_events") or []),
    }


def analyze_horizon_payload(
    payload: dict[str, Any],
    source_path: str,
    *,
    n_boot: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Analyze a multi-cycle continual learning horizon artifact (e.g. N=10,000 Qwen3-4B)."""
    trajs = payload.get("trajectories") or {}
    base = payload.get("base") or {}
    thm4 = compute_theorem4_fill_diagnostic(payload)
    t_fill = thm4["full_allocations_capacity_t_fill"]

    arm_summaries: dict[str, Any] = {}
    pts_by_arm: dict[str, dict[int, dict[str, Any]]] = {}
    for arm, arm_data in trajs.items():
        if not isinstance(arm_data, dict):
            continue
        arm_summaries[arm] = _arm_summary(arm, arm_data, base)
        pts_by_arm[arm] = {
            int(p["n_seen"]): p
            for p in (arm_data.get("points") or [])
            if isinstance(p, dict) and p.get("n_seen") is not None
        }

    ortho_arm = PRIMARY_ARM if PRIMARY_ARM in arm_summaries else None
    comparisons_vs_ortho: dict[str, Any] = {}

    if ortho_arm is not None:
        o_sum = arm_summaries[ortho_arm]
        o_slope = o_sum["ols_kl_checkpoints"]["slope_per_fact"]
        o_slope_orig = o_sum["ols_kl_with_origin"]["slope_per_fact"]
        o_final = o_sum["final"]
        o_pts = pts_by_arm[ortho_arm]

        for arm, b_sum in arm_summaries.items():
            if arm == ortho_arm or b_sum["n_checkpoints"] == 0:
                continue
            b_pts = pts_by_arm[arm]
            matched_ns = sorted(set(o_pts.keys()) & set(b_pts.keys()))
            if not matched_ns:
                continue
            matched_end_n = matched_ns[-1]
            o_end_m = o_pts[matched_end_n]
            b_end_m = b_pts[matched_end_n]
            n_total_cfg = int(payload.get("n_total", 0))
            matched_complete = (
                o_sum["final_n_seen"] == b_sum["final_n_seen"]
                and (n_total_cfg <= 0 or matched_end_n >= n_total_cfg)
            )

            # Matched-horizon OLS KL fits (strictly apples-to-apples even on partial snapshots)
            base_kl = float(base.get("wt_kl", 0.0))
            xs_m = [float(n) for n in matched_ns]
            o_kls_m = [float(o_pts[n]["wt_kl"]) for n in matched_ns]
            b_kls_m = [float(b_pts[n]["wt_kl"]) for n in matched_ns]
            o_ols_m = ols_linear_fit(xs_m, o_kls_m)
            b_ols_m = ols_linear_fit(xs_m, b_kls_m)
            o_ols_orig_m = ols_linear_fit([0.0] + xs_m, [base_kl] + o_kls_m)
            b_ols_orig_m = ols_linear_fit([0.0] + xs_m, [base_kl] + b_kls_m)

            o_sl_m = o_ols_m["slope_per_fact"]
            b_sl_m = b_ols_m["slope_per_fact"]
            o_sl_om = o_ols_orig_m["slope_per_fact"]
            b_sl_om = b_ols_orig_m["slope_per_fact"]

            kl_slope_ratio = (
                round(b_sl_m / o_sl_m, 4)
                if (o_sl_m is not None and b_sl_m is not None and o_sl_m > 1e-12)
                else None
            )
            kl_slope_ratio_orig = (
                round(b_sl_om / o_sl_om, 4)
                if (o_sl_om is not None and b_sl_om is not None and o_sl_om > 1e-12)
                else None
            )

            o_m_kl = float(o_end_m["wt_kl"])
            b_m_kl = float(b_end_m["wt_kl"])
            o_m_new = float(o_end_m["new_f1"])
            b_m_new = float(b_end_m["new_f1"])
            o_m_known = float(o_end_m["known_f1"])
            b_m_known = float(b_end_m["known_f1"])
            o_m_ps = ps_harmonic_mean(o_m_new, o_m_known)
            b_m_ps = ps_harmonic_mean(b_m_new, b_m_known)
            final_kl_ratio = round(b_m_kl / o_m_kl, 4) if o_m_kl > 1e-12 else None
            # KL cost per unit retained NEW F1 (reveals plasticity-extinction trade-off)
            o_kl_per_new = o_m_kl / max(1e-6, o_m_new / 100.0)
            b_kl_per_new = b_m_kl / max(1e-6, b_m_new / 100.0)
            kl_per_new_ratio = round(b_kl_per_new / o_kl_per_new, 4) if o_kl_per_new > 1e-12 else None

            # Paired per-cycle differences (positive favors v2_ortho_sleep_kl)
            diff_new = [float(o_pts[n]["new_f1"]) - float(b_pts[n]["new_f1"]) for n in matched_ns]
            diff_known = [float(o_pts[n]["known_f1"]) - float(b_pts[n]["known_f1"]) for n in matched_ns]
            diff_mmlu = [float(o_pts[n]["mmlu_acc"]) - float(b_pts[n]["mmlu_acc"]) for n in matched_ns]
            diff_kl_red = [float(b_pts[n]["wt_kl"]) - float(o_pts[n]["wt_kl"]) for n in matched_ns]
            diff_ppl_red = [float(b_pts[n]["wt_ppl"]) - float(o_pts[n]["wt_ppl"]) for n in matched_ns]
            diff_late = [
                float(o_pts[n]["late_f1"]) - float(b_pts[n]["late_f1"])
                for n in matched_ns
                if o_pts[n].get("late_f1") is not None and b_pts[n].get("late_f1") is not None
            ]

            # Late-horizon / post-T_fill plasticity-extinction subset
            if t_fill is not None:
                post_ns = [n for n in matched_ns if n > t_fill]
            else:
                post_ns = matched_ns[len(matched_ns) // 2 :]
            late_half_ns = matched_ns[len(matched_ns) // 2 :]

            def _mean_gap(ns_sub: list[int], key: str, invert: bool = False) -> Optional[float]:
                vals = [
                    (float(b_pts[n][key]) - float(o_pts[n][key])) if invert else (float(o_pts[n][key]) - float(b_pts[n][key]))
                    for n in ns_sub
                    if o_pts[n].get(key) is not None and b_pts[n].get(key) is not None
                ]
                return round(sum(vals) / len(vals), 4) if vals else None

            comparisons_vs_ortho[arm] = {
                "matched_checkpoints": matched_ns,
                "matched_endpoint_n": matched_end_n,
                "ortho_final_n_seen": o_sum["final_n_seen"],
                "baseline_final_n_seen": b_sum["final_n_seen"],
                "matched_horizon_complete": matched_complete,
                "ols_kl_slope_ratio_baseline_over_ortho": kl_slope_ratio,
                "ols_kl_slope_ratio_with_origin": kl_slope_ratio_orig,
                "matched_ols_kl_ortho": o_ols_m,
                "matched_ols_kl_baseline": b_ols_m,
                "final_kl_ratio_baseline_over_ortho": final_kl_ratio,
                "kl_per_unit_new_f1_ratio_baseline_over_ortho": kl_per_new_ratio,
                "final_gaps_ortho_minus_baseline": {
                    "evaluated_at_matched_n": matched_end_n,
                    "new_f1_pp": round(o_m_new - b_m_new, 2),
                    "known_f1_pp": round(o_m_known - b_m_known, 2),
                    "mmlu_acc_pp": round(float(o_end_m["mmlu_acc"]) - float(b_end_m["mmlu_acc"]), 2),
                    "ps_harmonic_mean_pp": round(o_m_ps - b_m_ps, 2),
                    "late_f1_pp": (
                        round(float(o_end_m["late_f1"]) - float(b_end_m["late_f1"]), 2)
                        if (o_end_m.get("late_f1") is not None and b_end_m.get("late_f1") is not None)
                        else None
                    ),
                    "wt_kl_reduction": round(b_m_kl - o_m_kl, 5),
                    "wt_ppl_reduction": round(float(b_end_m["wt_ppl"]) - float(o_end_m["wt_ppl"]), 3),
                },
                "late_horizon_plasticity_extinction_gap": {
                    "post_t_fill_checkpoints": post_ns,
                    "post_t_fill_mean_new_f1_gap_pp": _mean_gap(post_ns, "new_f1"),
                    "post_t_fill_mean_late_f1_gap_pp": _mean_gap(post_ns, "late_f1"),
                    "post_t_fill_mean_known_f1_gap_pp": _mean_gap(post_ns, "known_f1"),
                    "post_t_fill_mean_kl_reduction": _mean_gap(post_ns, "wt_kl", invert=True),
                    "second_half_checkpoints": late_half_ns,
                    "second_half_mean_new_f1_gap_pp": _mean_gap(late_half_ns, "new_f1"),
                    "second_half_mean_late_f1_gap_pp": _mean_gap(late_half_ns, "late_f1"),
                    "second_half_new_f1_paired_test": paired_sign_flip_and_bootstrap(
                        [float(o_pts[n]["new_f1"]) - float(b_pts[n]["new_f1"]) for n in late_half_ns],
                        n_boot=n_boot,
                        seed=seed + 7,
                    ),
                },
                "paired_per_cycle_tests": {
                    "new_f1_advantage_pp": paired_sign_flip_and_bootstrap(diff_new, n_boot=n_boot, seed=seed),
                    "known_f1_advantage_pp": paired_sign_flip_and_bootstrap(diff_known, n_boot=n_boot, seed=seed + 1),
                    "mmlu_advantage_pp": paired_sign_flip_and_bootstrap(diff_mmlu, n_boot=n_boot, seed=seed + 2),
                    "late_f1_advantage_pp": paired_sign_flip_and_bootstrap(diff_late, n_boot=n_boot, seed=seed + 3),
                    "kl_reduction": paired_sign_flip_and_bootstrap(diff_kl_red, n_boot=n_boot, seed=seed + 4),
                    "ppl_reduction": paired_sign_flip_and_bootstrap(diff_ppl_red, n_boot=n_boot, seed=seed + 5),
                },
            }

    return {
        "version": "n10k_horizon_analysis_v1",
        "source": source_path,
        "model": payload.get("model"),
        "n_total": int(payload.get("n_total", 0)),
        "sleep_every": int(payload.get("sleep_every", 500)),
        "top_k": int(payload.get("top_k", 256)),
        "seed": payload.get("seed"),
        "base": base,
        "theorem4_fill_diagnostic": thm4,
        "arms": arm_summaries,
        "comparisons_vs_ortho": comparisons_vs_ortho,
    }


def _make_synthetic_n10k_payload() -> dict[str, Any]:
    """Deterministic synthetic N=10,000 20-cycle 3-arm Qwen3-4B payload solely for `--self-test`."""
    n_cycles = 20
    step = 500
    cap_k = 36 * 8268  # 297,648

    def _pts(mode: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        pts: list[dict[str, Any]] = []
        sevs: list[dict[str, Any]] = []
        for ci in range(1, n_cycles + 1):
            n_seen = ci * step
            if mode == "v1_hard_c1":
                # Plasticity extinction once cumulative demand passes 1,162 facts
                frac_learned = min(1.0, 1162.0 / n_seen)
                new_f1 = round(92.0 * frac_learned, 2)
                late_f1 = 92.0 if n_seen <= 1000 else (28.0 if n_seen == 1500 else 1.5)
                known_f1 = round(94.0 - 0.5 * ci, 2)
                mmlu = round(73.68 - 0.12 * ci, 2)
                wt_kl = round(0.004 + 0.0012 * min(ci, 3), 5)
                wt_ppl = round(20.00 + 0.04 * min(ci, 3), 3)
                cyc_fill = min(100.0, round(100.0 * n_seen * 256 / cap_k, 2))
                ever_fill = cyc_fill
                hits = 1
            elif mode == "v1_soft_rollover":
                new_f1 = round(89.0 - 1.15 * ci, 2)
                late_f1 = round(91.0 - 0.35 * ci, 2)
                known_f1 = round(88.0 - 1.90 * ci, 2)
                mmlu = round(73.68 - 0.45 * ci, 2)
                wt_kl = round(0.0045 + 0.0038 * ci, 5)
                wt_ppl = round(20.02 + 0.08 * ci, 3)
                cyc_fill = min(100.0, round(100.0 * n_seen * 256 / cap_k, 2))
                ever_fill = cyc_fill
                hits = max(1, int(math.ceil(n_seen * 256 / cap_k)))
            else:  # v2_ortho_sleep_kl
                new_f1 = round(84.5 - 0.55 * ci, 2)
                late_f1 = round(92.5 - 0.05 * ci, 2)
                known_f1 = round(88.5 - 0.55 * ci, 2)
                mmlu = round(73.68 - 0.02 * ci, 2)
                wt_kl = round(0.0030 + 0.0011 * ci, 5)
                wt_ppl = round(19.95 + 0.015 * ci, 3)
                cyc_fill = 42.95
                ever_fill = min(92.0, round(42.95 + 2.4 * ci, 2))
                hits = 1
                if ci < n_cycles:
                    sevs.append(
                        {
                            "cycle": ci,
                            "kind": "ortho_sleep_kl",
                            "t_boundary": n_seen,
                            "bg_proj_energy_ratio": 0.00068,
                            "mem_proj_energy_ratio": 0.0021,
                        }
                    )
            pts.append(
                {
                    "n_seen": n_seen,
                    "new_f1": new_f1,
                    "early_f1": round(max(10.0, new_f1 - 12.0), 2),
                    "late_f1": late_f1,
                    "cycle_f1s": {f"cycle{j}_f1": round(max(1.0, late_f1 - (ci - j)), 2) for j in range(1, ci + 1)},
                    "known_f1": known_f1,
                    "known_forget_pct": round(99.24 - known_f1, 2),
                    "mmlu_acc": mmlu,
                    "wt_ppl": wt_ppl,
                    "wt_kl": wt_kl,
                    "unique_slots_cycle": int(round(cap_k * cyc_fill / 100.0)),
                    "unique_slots_ever": int(round(cap_k * ever_fill / 100.0)),
                    "cycle_fill_pct": cyc_fill,
                    "ever_fill_pct": ever_fill,
                    "max_cycle_hits": hits,
                    "peak_vram_gb": 10.35,
                }
            )
        return pts, sevs

    trajs = {}
    for arm in ("v1_hard_c1", "v1_soft_rollover", "v2_ortho_sleep_kl"):
        pts, sevs = _pts(arm)
        trajs[arm] = {"mode": arm, "points": pts, "sleep_events": sevs}
    return {
        "model": "Qwen/Qwen3-4B",
        "version": "wonm_ortho_sleep_v2",
        "n_total": 10000,
        "sleep_every": 500,
        "top_k": 256,
        "seed": 42,
        "base": {"known_f1": 99.24, "mmlu_acc": 73.68, "wt_ppl": 19.967, "wt_kl": 0.00006},
        "trajectories": trajs,
    }


def self_test() -> int:
    print("=== WONM v2 Self-Test: Extreme-Horizon N=10,000 & Theorem 4 Analyzer ===")

    # [1/5] Exact OLS linear fit & slope ratio invariants
    xs = [500.0, 1000.0, 1500.0, 2000.0]
    ys_a = [0.002, 0.004, 0.006, 0.008]
    ys_b = [0.006, 0.012, 0.018, 0.024]
    fit_a = ols_linear_fit(xs, ys_a)
    fit_b = ols_linear_fit(xs, ys_b)
    assert abs(fit_a["slope_per_fact"] - 4e-6) < 1e-12
    assert abs(fit_a["r2"] - 1.0) < 1e-9
    assert abs((fit_b["slope_per_fact"] / fit_a["slope_per_fact"]) - 3.0) < 1e-9
    print("  [PASS 1/5] Exact OLS KL slope, R^2, and slope-ratio invariants verified")

    # [2/5] Paired sign-flip permutation, exact sign test, and seeded bootstrap CI
    p8 = paired_sign_flip_and_bootstrap([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], n_boot=2000, seed=42)
    assert p8["n_wins"] == 8 and p8["n_losses"] == 0
    assert abs(p8["p_sign_flip_two_sided"] - (2.0 / 256.0)) < 1e-12
    assert abs(p8["p_sign_two_sided"] - (2.0 / 256.0)) < 1e-12
    assert p8["bootstrap_ci95"]["ci95_lo"] > 0.0
    p20 = paired_sign_flip_and_bootstrap([float(i + 1) for i in range(20)], n_boot=2000, n_perm_mc=4000, seed=42)
    assert p20["n_wins"] == 20 and p20["p_sign_two_sided"] < 1e-5 and p20["p_sign_flip_two_sided"] < 0.001
    print("  [PASS 2/5] Exact 2^n / seeded MC sign-flip tests and bootstrap 95% CIs verified")

    # [3/5] Theorem 4 exact fill-horizon capacity arithmetic (Qwen3-4B & SmolLM2-1.7B)
    syn = _make_synthetic_n10k_payload()
    thm4_qwen = compute_theorem4_fill_diagnostic(syn)
    assert thm4_qwen["writable_capacity_slots"] == 297_648
    assert thm4_qwen["full_allocations_capacity_t_fill"] == 1162
    assert thm4_qwen["remainder_slots"] == 176
    assert abs(thm4_qwen["cumulative_demand_pct_of_capacity"] - 860.08) < 0.05
    assert abs(thm4_qwen["within_window_demand_pct_of_capacity"] - 43.0) < 0.05
    thm4_smol = compute_theorem4_fill_diagnostic(
        {"model": "HuggingFaceTB/SmolLM2-1.7B-Instruct", "n_total": 5000, "sleep_every": 500, "top_k": 256, "trajectories": {}}
    )
    assert thm4_smol["writable_capacity_slots"] == 167_112
    assert thm4_smol["full_allocations_capacity_t_fill"] == 652
    assert thm4_smol["remainder_slots"] == 200
    print("  [PASS 3/5] Theorem 4 fill-horizon exact capacities verified (Qwen3-4B: 1,162; SmolLM2: 652)")

    # [4/5] Synthetic N=10,000 20-cycle 3-arm end-to-end analysis & JSON round-trip
    rep = analyze_horizon_payload(syn, "results/synthetic_qwen3_4b_n10000.json", n_boot=2000, seed=42)
    assert rep["version"] == "n10k_horizon_analysis_v1"
    c_soft = rep["comparisons_vs_ortho"]["v1_soft_rollover"]
    c_hard = rep["comparisons_vs_ortho"]["v1_hard_c1"]
    assert c_soft["ols_kl_slope_ratio_baseline_over_ortho"] > 3.0
    assert c_soft["paired_per_cycle_tests"]["kl_reduction"]["n_wins"] == 20
    assert c_hard["late_horizon_plasticity_extinction_gap"]["post_t_fill_mean_late_f1_gap_pp"] > 80.0
    assert c_hard["final_gaps_ortho_minus_baseline"]["new_f1_pp"] > 50.0
    assert c_soft["matched_horizon_complete"] is True and c_soft["matched_endpoint_n"] == 10000
    # Verify partial-snapshot matched-horizon safety (17 vs 20 checkpoints compares strictly at n=8,500)
    syn_part = json.loads(json.dumps(syn))
    syn_part["trajectories"]["v2_ortho_sleep_kl"]["points"] = syn_part["trajectories"]["v2_ortho_sleep_kl"]["points"][:17]
    rep_part = analyze_horizon_payload(syn_part, "results/synthetic_partial.json", n_boot=500, seed=42)
    cp_soft = rep_part["comparisons_vs_ortho"]["v1_soft_rollover"]
    assert cp_soft["matched_endpoint_n"] == 8500 and cp_soft["matched_horizon_complete"] is False
    assert cp_soft["final_gaps_ortho_minus_baseline"]["evaluated_at_matched_n"] == 8500
    assert json.loads(json.dumps(rep))["n_total"] == 10000
    print("  [PASS 4/5] Synthetic N=10,000 3-arm plasticity-extinction, KL slope, and partial-snapshot safety verified")

    # [5/5] Live compatibility check on archived N=5,000 artifacts
    checked = 0
    for fname in (
        "ortho_sleep_smollm2-1.7b_n5000_head2head.json",
        "wonm_ortho_sleep_v2_qwen_qwen3-4b_n5000_kl5.json",
    ):
        p = DEFAULT_RESULTS_DIR / fname
        if p.exists():
            live_payload = json.loads(p.read_text(encoding="utf-8"))
            live_rep = analyze_horizon_payload(live_payload, f"results/{fname}", n_boot=1000, seed=42)
            assert PRIMARY_ARM in live_rep["arms"]
            checked += 1
    assert checked >= 1
    print(f"  [PASS 5/5] Live archived N=5,000 schema compatibility verified ({checked} file(s))")
    print("=== SELF-TEST PASS (5/5) ===")
    return 0


def _resolve_input_path(explicit: Optional[Path]) -> Optional[Path]:
    if explicit is not None:
        return explicit if explicit.exists() else None
    for cand in DEFAULT_CANDIDATE_INPUTS:
        if cand.exists():
            return cand
    return None


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Extreme-Horizon N=10,000 Continual Learning & Theorem 4 Saturation Analyzer"
    )
    ap.add_argument("--self-test", action="store_true", help="Run fast stdlib self-test (5/5).")
    ap.add_argument("--in", dest="in_path", type=Path, default=None, help="Input trajectory JSON path.")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output analysis JSON path.")
    ap.add_argument("--n-boot", type=int, default=10_000, help="Bootstrap resamples for 95%% CIs.")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic PRNG seed.")
    ap.add_argument(
        "--require-live",
        action="store_true",
        help="Exit with code 2 if the N=10,000 trajectory JSON is not yet present.",
    )
    args = ap.parse_args(argv)

    if args.self_test:
        return self_test()

    src = _resolve_input_path(args.in_path)
    if src is None:
        checked = str(args.in_path) if args.in_path is not None else ", ".join(p.name for p in DEFAULT_CANDIDATE_INPUTS)
        print(f"[PENDING] N=10,000 trajectory artifact not yet present ({checked}).")
        print("Re-run once the Qwen3-4B N=10,000 run completes to generate results/n10k_horizon_analysis.json.")
        return 2 if args.require_live else 0

    payload = json.loads(src.read_text(encoding="utf-8"))
    report = analyze_horizon_payload(
        payload,
        source_path=f"results/{src.name}",
        n_boot=args.n_boot,
        seed=args.seed,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    thm4 = report["theorem4_fill_diagnostic"]
    print("==========================================================================")
    print(f" WONM v2 Extreme-Horizon Analyzer | {report['model']} | N={report['n_total']}")
    print(
        f" Theorem 4 Capacity: K={thm4['writable_capacity_slots']} slots | "
        f"T_fill={thm4['full_allocations_capacity_t_fill']} facts | "
        f"Demand={thm4['cumulative_demand_pct_of_capacity']}%"
    )
    for arm, info in report["arms"].items():
        f = info["final"]
        sl = info["ols_kl_checkpoints"]["slope_per_500_facts"]
        print(
            f"   {arm:<20s} | NEW={f['new_f1']:5.2f} | Known={f['known_f1']:5.2f} | "
            f"MMLU={f['mmlu_acc']:5.2f} | KL={f['wt_kl']:.5f} | slope/500={sl}"
        )
    print(f" Wrote: {args.out}")
    print("==========================================================================")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
