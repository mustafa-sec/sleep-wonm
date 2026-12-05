#!/usr/bin/env python3
"""
Five-Arm Continual Learning & Model Editing Head-to-Head Statistical Analyzer.

Analyzes archived real-GPU `baselines_cl_head2head_*.json` logs under
`wonm-v2/results/` using Python standard library modules only (zero external
dependencies, zero GPU required, zero synthetic fabrication in live mode):
  (a) Complete per-arm final & per-cycle trajectory comparison table
      (`NEW F1`, `C1..Ck`, `Known-150`, `MMLU-285`, `WT PPL`, `Exact KL`,
      `KL ratio vs Ortho-Sleep`, `aux_bytes`, `peak_vram_gb`, `elapsed_s`).
  (b) Pareto-frontier dominance matrix over `(NEW F1, Known-150, MMLU-285,
      Exact KL)` plus 5-objective `(with WT PPL)` and composite
      plasticity-stability harmonic mean `2 * NEW * Known / (NEW + Known)`.
  (c) Exact paired per-cycle KL and Known-150 advantage tests (`v2_ortho_sleep_kl`
      vs every baseline arm): exact sign-flip permutation test, exact Wilcoxon
      signed-rank test, exact binomial sign test, and Cohen's d_z, both per
      model and pooled across all available `baselines_cl_head2head_*.json` runs.

Usage:
  python3 wonm-v2/analyze_baselines_cl.py --self-test
  python3 wonm-v2/analyze_baselines_cl.py
  python3 wonm-v2/analyze_baselines_cl.py --out wonm-v2/results/baselines_cl_analysis.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import re
import statistics
import sys
from pathlib import Path
from typing import Any, Optional


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_RESULTS_DIR = SCRIPT_DIR / "results"
DEFAULT_OUT = DEFAULT_RESULTS_DIR / "baselines_cl_analysis.json"
CANONICAL_ARM_ORDER = (
    "ewc_online",
    "o_lora",
    "replay_lora",
    "seq_mlp_edit",
    "v2_ortho_sleep_kl",
)
ANCHOR_METHOD = "v2_ortho_sleep_kl"


def ps_harmonic_mean(new_f1: float, known_f1: float) -> float:
    """Composite plasticity-stability harmonic mean: 2 * NEW * Known / (NEW + Known)."""
    a = max(0.0, float(new_f1))
    b = max(0.0, float(known_f1))
    denom = a + b
    if denom <= 0.0:
        return 0.0
    return (2.0 * a * b) / denom


def triple_harmonic_mean(new_f1: float, known_f1: float, mmlu_acc: float) -> float:
    """Auxiliary 3-way harmonic mean over (NEW F1, Known-150, MMLU-285)."""
    vals = [max(0.0, float(v)) for v in (new_f1, known_f1, mmlu_acc)]
    if any(v <= 0.0 for v in vals):
        return 0.0
    return 3.0 / sum(1.0 / v for v in vals)


def _extract_aux_bytes(point: dict[str, Any], traj: dict[str, Any]) -> int:
    st = point.get("storage")
    if isinstance(st, dict) and st.get("total_aux_bytes") is not None:
        return int(st["total_aux_bytes"])
    fst = traj.get("final_storage")
    if isinstance(fst, dict) and fst.get("total_aux_bytes") is not None:
        return int(fst["total_aux_bytes"])
    if point.get("total_aux_state_bytes") is not None:
        return int(point["total_aux_state_bytes"])
    return 0


def _ordered_cycle_f1s(raw: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    items: list[tuple[int, str, float]] = []
    for k, v in (raw or {}).items():
        m = re.search(r"cycle(\d+)", str(k), re.IGNORECASE)
        idx = int(m.group(1)) if m else 0
        items.append((idx, f"C{idx}" if idx > 0 else str(k), round(float(v), 2)))
    for _, label, val in sorted(items, key=lambda t: (t[0], t[1])):
        out[label] = val
    return out


def exact_paired_advantage_tests(diffs: list[float]) -> dict[str, Any]:
    """
    Exact paired tests for a vector of paired differences `diffs` where positive
    values favor `v2_ortho_sleep_kl` over the baseline comparator.
    Uses exact 2^n enumeration for n <= 16 (zero Monte Carlo variance).
    """
    n = len(diffs)
    if n == 0:
        return {
            "n_pairs": 0,
            "n_wins": 0,
            "n_losses": 0,
            "n_ties": 0,
            "mean_diff": 0.0,
            "sd_diff": None,
            "cohens_dz": None,
            "p_sign_two_sided": 1.0,
            "p_sign_flip_perm_two_sided": 1.0,
            "p_wilcoxon_exact_two_sided": 1.0,
            "perm_mode": "empty",
        }

    n_pos = sum(1 for d in diffs if d > 1e-12)
    n_neg = sum(1 for d in diffs if d < -1e-12)
    n_ties = n - n_pos - n_neg
    mean_d = statistics.mean(diffs)
    sd_d = statistics.stdev(diffs) if n >= 2 else None
    dz = (mean_d / sd_d) if (sd_d is not None and sd_d > 1e-12) else None

    # 1. Exact two-sided binomial sign test
    n_nz = n_pos + n_neg
    if n_nz == 0:
        p_sign = 1.0
    else:
        k_min = min(n_pos, n_neg)
        p_sign = min(1.0, 2.0 * sum(math.comb(n_nz, i) for i in range(k_min + 1)) / (2.0**n_nz))

    # 2. Exact two-sided sign-flip permutation test on the mean difference
    obs_abs = abs(sum(diffs))
    if n <= 16:
        total_flips = 1 << n
        ge_count = 0
        for signs in itertools.product((-1.0, 1.0), repeat=n):
            s_val = sum(sg * d for sg, d in zip(signs, diffs, strict=True))
            if abs(s_val) >= obs_abs - 1e-12:
                ge_count += 1
        p_perm = ge_count / total_flips
        perm_mode = f"exact_2^{n}"
    else:
        # Normal approximation fallback for very large n
        denom = math.sqrt(sum(d * d for d in diffs))
        z = abs(sum(diffs)) / denom if denom > 1e-12 else 0.0
        p_perm = math.erfc(z / math.sqrt(2.0))
        perm_mode = "normal_approx"

    # 3. Exact two-sided Wilcoxon signed-rank test (excluding zero differences, midranks for ties)
    nz_diffs = [d for d in diffs if abs(d) > 1e-12]
    m = len(nz_diffs)
    if m == 0:
        p_wilcoxon = 1.0
        w_plus = 0.0
    else:
        abs_pairs = sorted((abs(d), i) for i, d in enumerate(nz_diffs))
        ranks = [0.0] * m
        idx = 0
        while idx < m:
            j = idx
            while j + 1 < m and abs(abs_pairs[j + 1][0] - abs_pairs[idx][0]) <= 1e-12:
                j += 1
            avg_rank = 0.5 * ((idx + 1) + (j + 1))
            for k in range(idx, j + 1):
                ranks[abs_pairs[k][1]] = avg_rank
            idx = j + 1
        total_rank_sum = sum(ranks)
        w_plus = sum(r for r, d in zip(ranks, nz_diffs, strict=True) if d > 0.0)
        obs_dev = abs(w_plus - 0.5 * total_rank_sum)
        if m <= 16:
            ge_w = 0
            for mask in range(1 << m):
                s_w = sum(ranks[bit] for bit in range(m) if (mask >> bit) & 1)
                if abs(s_w - 0.5 * total_rank_sum) >= obs_dev - 1e-12:
                    ge_w += 1
            p_wilcoxon = ge_w / (1 << m)
        else:
            var_w = sum(r * r for r in ranks) / 4.0
            z_w = obs_dev / math.sqrt(var_w) if var_w > 1e-12 else 0.0
            p_wilcoxon = math.erfc(z_w / math.sqrt(2.0))

    return {
        "n_pairs": n,
        "n_wins": n_pos,
        "n_losses": n_neg,
        "n_ties": n_ties,
        "mean_diff": round(mean_d, 6),
        "sd_diff": None if sd_d is None else round(sd_d, 6),
        "cohens_dz": None if dz is None else round(dz, 4),
        "p_sign_two_sided": p_sign,
        "p_sign_flip_perm_two_sided": p_perm,
        "p_wilcoxon_exact_two_sided": p_wilcoxon,
        "wilcoxon_w_plus": round(w_plus, 2) if m > 0 else 0.0,
        "perm_mode": perm_mode,
    }


def compute_pareto_dominance(
    final_by_arm: dict[str, dict[str, Any]],
    objectives: tuple[tuple[str, str], ...] = (
        ("new_f1", "max"),
        ("known_f1", "max"),
        ("mmlu_acc", "max"),
        ("wt_kl", "min"),
    ),
) -> dict[str, Any]:
    """
    Compute full pairwise Pareto-dominance matrix and non-dominated frontier.
    An arm A dominates arm B iff A is at least as good as B on every objective
    and strictly better on at least one objective (tolerance 1e-9).
    """
    arms = list(final_by_arm.keys())
    matrix: dict[str, dict[str, Any]] = {}
    dominated_by: dict[str, list[str]] = {a: [] for a in arms}
    dominates_list: dict[str, list[str]] = {a: [] for a in arms}

    for a in arms:
        matrix[a] = {}
        fa = final_by_arm[a]
        for b in arms:
            if a == b:
                continue
            fb = final_by_arm[b]
            wins: list[str] = []
            losses: list[str] = []
            ties: list[str] = []
            for key, direction in objectives:
                va = float(fa[key])
                vb = float(fb[key])
                diff = (va - vb) if direction == "max" else (vb - va)
                if diff > 1e-9:
                    wins.append(key)
                elif diff < -1e-9:
                    losses.append(key)
                else:
                    ties.append(key)
            dom = (len(losses) == 0) and (len(wins) > 0)
            if dom:
                dominates_list[a].append(b)
                dominated_by[b].append(a)
            matrix[a][b] = {
                "dominates": dom,
                "wins": wins,
                "losses": losses,
                "ties": ties,
            }

    frontier = [a for a in arms if len(dominated_by[a]) == 0]
    return {
        "objectives": [{"metric": k, "direction": d} for k, d in objectives],
        "pareto_frontier": frontier,
        "strictly_dominant_arm": frontier[0] if (len(frontier) == 1 and len(arms) > 1) else None,
        "dominates_by_arm": dominates_list,
        "dominated_by_arm": dominated_by,
        "dominance_matrix": matrix,
    }


def analyze_single_run(data: dict[str, Any], source_rel: str) -> dict[str, Any]:
    trajs = data.get("trajectories", {})
    base = data.get("base", {})
    base_mmlu = float(base.get("mmlu_acc", 0.0))
    base_known = float(base.get("known_f1", 0.0))
    n_total = int(data.get("n_total", 0))
    sleep_every = int(data.get("sleep_every", 0))

    # Order arms canonically, appending any extra methods sorted
    ordered_arms = [m for m in CANONICAL_ARM_ORDER if m in trajs] + sorted(
        m for m in trajs if m not in CANONICAL_ARM_ORDER
    )

    complete_arms: list[str] = []
    incomplete_arms: list[str] = []
    for arm in ordered_arms:
        pts = trajs[arm].get("points", [])
        if pts and (n_total == 0 or int(pts[-1].get("n_seen", 0)) >= n_total):
            complete_arms.append(arm)
        else:
            incomplete_arms.append(arm)

    ortho_final_kl: Optional[float] = None
    if ANCHOR_METHOD in complete_arms:
        ortho_final_kl = float(trajs[ANCHOR_METHOD]["points"][-1]["wt_kl"])

    final_table: dict[str, dict[str, Any]] = {}
    trajectories_compact: dict[str, list[dict[str, Any]]] = {}

    for arm in complete_arms:
        tr = trajs[arm]
        pts = tr["points"]
        last = pts[-1]
        new_f1 = round(float(last["new_f1"]), 2)
        known_f1 = round(float(last["known_f1"]), 2)
        mmlu_acc = round(float(last["mmlu_acc"]), 2)
        wt_ppl = round(float(last["wt_ppl"]), 3)
        wt_kl = round(float(last["wt_kl"]), 5)
        aux_bytes = _extract_aux_bytes(last, tr)
        peak_vram = round(float(max(float(p.get("peak_vram_gb", 0.0)) for p in pts)), 2)
        elapsed_s = round(float(last.get("elapsed_sec", 0.0)), 1)
        kl_ratio = (
            round(wt_kl / ortho_final_kl, 4)
            if (ortho_final_kl is not None and ortho_final_kl > 1e-12)
            else None
        )

        final_table[arm] = {
            "n_seen": int(last.get("n_seen", n_total)),
            "n_checkpoints": len(pts),
            "new_f1": new_f1,
            "cycle_f1s": _ordered_cycle_f1s(last.get("cycle_f1s", {})),
            "known_f1": known_f1,
            "known_forget_pct": round(float(last.get("known_forget_pct", 0.0)), 2),
            "mmlu_acc": mmlu_acc,
            "mmlu_delta_vs_base_pp": round(mmlu_acc - base_mmlu, 2),
            "wt_ppl": wt_ppl,
            "wt_kl": wt_kl,
            "kl_ratio_vs_ortho": kl_ratio,
            "ps_harmonic_mean": round(ps_harmonic_mean(new_f1, known_f1), 2),
            "triple_harmonic_mean": round(triple_harmonic_mean(new_f1, known_f1, mmlu_acc), 2),
            "aux_bytes": aux_bytes,
            "aux_mb": round(aux_bytes / 1e6, 2),
            "peak_vram_gb": peak_vram,
            "elapsed_s": elapsed_s,
        }

        trajectories_compact[arm] = [
            {
                "n_seen": int(p.get("n_seen", 0)),
                "new_f1": round(float(p["new_f1"]), 2),
                "cycle_f1s": _ordered_cycle_f1s(p.get("cycle_f1s", {})),
                "known_f1": round(float(p["known_f1"]), 2),
                "mmlu_acc": round(float(p["mmlu_acc"]), 2),
                "wt_ppl": round(float(p["wt_ppl"]), 3),
                "wt_kl": round(float(p["wt_kl"]), 5),
                "ps_harmonic_mean": round(ps_harmonic_mean(float(p["new_f1"]), float(p["known_f1"])), 2),
                "aux_bytes": _extract_aux_bytes(p, tr),
                "peak_vram_gb": round(float(p.get("peak_vram_gb", 0.0)), 2),
                "elapsed_s": round(float(p.get("elapsed_sec", 0.0)), 1),
            }
            for p in pts
        ]

    pareto_4obj = compute_pareto_dominance(
        final_table,
        objectives=(("new_f1", "max"), ("known_f1", "max"), ("mmlu_acc", "max"), ("wt_kl", "min")),
    )
    pareto_5obj = compute_pareto_dominance(
        final_table,
        objectives=(
            ("new_f1", "max"),
            ("known_f1", "max"),
            ("mmlu_acc", "max"),
            ("wt_kl", "min"),
            ("wt_ppl", "min"),
        ),
    )

    ranking_ps_hmean = sorted(
        complete_arms,
        key=lambda a: final_table[a]["ps_harmonic_mean"],
        reverse=True,
    )

    # Paired per-cycle KL and Known advantage tests (Ortho-Sleep vs each baseline)
    paired_vs_ortho: dict[str, Any] = {}
    if ANCHOR_METHOD in complete_arms:
        ortho_by_n = {int(p["n_seen"]): p for p in trajectories_compact[ANCHOR_METHOD]}
        for arm in complete_arms:
            if arm == ANCHOR_METHOD:
                continue
            arm_by_n = {int(p["n_seen"]): p for p in trajectories_compact[arm]}
            shared_ns = sorted(set(ortho_by_n) & set(arm_by_n))
            # Positive diff = Ortho-Sleep better (lower KL, higher Known, higher MMLU, higher PS-HMean)
            kl_diffs = [arm_by_n[n]["wt_kl"] - ortho_by_n[n]["wt_kl"] for n in shared_ns]
            known_diffs = [ortho_by_n[n]["known_f1"] - arm_by_n[n]["known_f1"] for n in shared_ns]
            mmlu_diffs = [ortho_by_n[n]["mmlu_acc"] - arm_by_n[n]["mmlu_acc"] for n in shared_ns]
            new_diffs = [ortho_by_n[n]["new_f1"] - arm_by_n[n]["new_f1"] for n in shared_ns]
            ps_diffs = [ortho_by_n[n]["ps_harmonic_mean"] - arm_by_n[n]["ps_harmonic_mean"] for n in shared_ns]
            paired_vs_ortho[arm] = {
                "matched_checkpoints": shared_ns,
                "final_kl_ratio_baseline_over_ortho": final_table[arm]["kl_ratio_vs_ortho"],
                "final_known_advantage_pp": round(
                    final_table[ANCHOR_METHOD]["known_f1"] - final_table[arm]["known_f1"], 2
                ),
                "final_new_advantage_pp": round(
                    final_table[ANCHOR_METHOD]["new_f1"] - final_table[arm]["new_f1"], 2
                ),
                "final_mmlu_advantage_pp": round(
                    final_table[ANCHOR_METHOD]["mmlu_acc"] - final_table[arm]["mmlu_acc"], 2
                ),
                "final_ps_hmean_advantage_pp": round(
                    final_table[ANCHOR_METHOD]["ps_harmonic_mean"] - final_table[arm]["ps_harmonic_mean"], 2
                ),
                "kl_reduction_per_cycle": exact_paired_advantage_tests(kl_diffs),
                "known_advantage_per_cycle": exact_paired_advantage_tests(known_diffs),
                "mmlu_advantage_per_cycle": exact_paired_advantage_tests(mmlu_diffs),
                "new_f1_advantage_per_cycle": exact_paired_advantage_tests(new_diffs),
                "ps_hmean_advantage_per_cycle": exact_paired_advantage_tests(ps_diffs),
            }

    return {
        "source": source_rel,
        "model": data.get("model"),
        "seed": data.get("seed"),
        "n_total": n_total,
        "sleep_every": sleep_every,
        "dtype": data.get("dtype"),
        "base": {
            "known_f1": round(base_known, 2),
            "mmlu_acc": round(base_mmlu, 2),
            "wt_ppl": round(float(base.get("wt_ppl", 0.0)), 3),
            "wt_kl": round(float(base.get("wt_kl", 0.0)), 5),
        },
        "complete_arms": complete_arms,
        "incomplete_arms": incomplete_arms,
        "final_comparison": final_table,
        "ranking_by_ps_harmonic_mean": ranking_ps_hmean,
        "pareto_4obj_accuracy_kl": pareto_4obj,
        "pareto_5obj_accuracy_kl_ppl": pareto_5obj,
        "paired_per_cycle_vs_ortho": paired_vs_ortho,
        "trajectories": trajectories_compact,
    }


def _mean_sd_stats(vals: list[float], ndigits: int = 4) -> dict[str, Any]:
    """Compute exact across-seed mean, sample SD (ddof=1), min, and max."""
    n = len(vals)
    if n == 0:
        return {"n": 0, "mean": None, "sd": None, "min": None, "max": None}
    m = sum(vals) / n
    if n >= 2:
        var = sum((x - m) ** 2 for x in vals) / (n - 1)
        sd: Optional[float] = round(math.sqrt(max(0.0, var)), ndigits)
    else:
        sd = None
    return {
        "n": n,
        "mean": round(m, ndigits),
        "sd": sd,
        "min": round(min(vals), ndigits),
        "max": round(max(vals), ndigits),
    }


def _ols_kl_fit(xs: list[float], ys: list[float]) -> dict[str, Any]:
    """Exact closed-form OLS slope and R^2 for KL drift over stream horizon."""
    n = len(xs)
    if n < 2 or n != len(ys):
        return {"n": n, "slope_per_fact": None, "slope_per_1k_facts": None, "intercept": None, "r2": None}
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    if sxx <= 0.0:
        return {"n": n, "slope_per_fact": None, "slope_per_1k_facts": None, "intercept": round(my, 8), "r2": None}
    slope = sxy / sxx
    intercept = my - slope * mx
    if syy <= 0.0:
        r2 = 1.0 if abs(slope) <= 1e-18 else 0.0
    else:
        ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
        r2 = max(0.0, min(1.0, 1.0 - ss_res / syy))
    return {
        "n": n,
        "slope_per_fact": slope,
        "slope_per_1k_facts": round(slope * 1000.0, 8),
        "intercept": round(intercept, 8),
        "r2": round(r2, 6),
    }


def aggregate_multiseed_n1000(per_run: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """
    Aggregate all complete N=1,000 continual-learning head-to-head runs by model
    across seeds (e.g. s42, s123, s777), reporting across-seed Mean +/- SD (ddof=1).
    """
    grouped: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for run_key, rep in per_run.items():
        if int(rep.get("n_total", 0)) == 1000 and rep.get("complete_arms"):
            model_key = str(rep.get("model", "unknown"))
            grouped.setdefault(model_key, []).append((run_key, rep))

    metrics_spec: tuple[tuple[str, int], ...] = (
        ("new_f1", 2),
        ("known_f1", 2),
        ("known_forget_pct", 2),
        ("mmlu_acc", 2),
        ("wt_ppl", 3),
        ("wt_kl", 5),
        ("kl_ratio_vs_ortho", 3),
        ("ps_harmonic_mean", 2),
        ("aux_mb", 2),
        ("peak_vram_gb", 2),
        ("elapsed_s", 1),
    )

    by_model: dict[str, Any] = {}
    for model_key, items in sorted(grouped.items()):
        items_sorted = sorted(items, key=lambda kv: (int(kv[1].get("seed") or 0), kv[0]))
        seeds = [int(rep["seed"]) for _, rep in items_sorted if rep.get("seed") is not None]
        run_keys = [rk for rk, _ in items_sorted]
        all_arms = sorted({arm for _, rep in items_sorted for arm in rep["complete_arms"]})

        arm_agg: dict[str, Any] = {}
        for arm in all_arms:
            per_metric: dict[str, Any] = {}
            for mkey, ndig in metrics_spec:
                vals = [
                    float(rep["final_comparison"][arm][mkey])
                    for _, rep in items_sorted
                    if arm in rep["final_comparison"] and rep["final_comparison"][arm].get(mkey) is not None
                ]
                per_metric[mkey] = _mean_sd_stats(vals, ndigits=ndig)
            arm_agg[arm] = per_metric

        ortho_dom_all = all(
            rep["pareto_4obj_accuracy_kl"].get("strictly_dominant_arm") == ANCHOR_METHOD
            for _, rep in items_sorted
        )
        ortho_rank1_all = all(
            bool(rep.get("ranking_by_ps_harmonic_mean")) and rep["ranking_by_ps_harmonic_mean"][0] == ANCHOR_METHOD
            for _, rep in items_sorted
        )
        # Pure N=1,000 pooled paired per-cycle tests across seeds (strictly separate from N=2,000)
        ms_kl: dict[str, list[float]] = {}
        ms_known: dict[str, list[float]] = {}
        ms_new: dict[str, list[float]] = {}
        ms_mmlu: dict[str, list[float]] = {}
        ms_ps: dict[str, list[float]] = {}
        for _, rep in items_sorted:
            if ANCHOR_METHOD not in rep["complete_arms"]:
                continue
            o_by_n = {int(p["n_seen"]): p for p in rep["trajectories"][ANCHOR_METHOD]}
            for arm in rep["complete_arms"]:
                if arm == ANCHOR_METHOD:
                    continue
                a_by_n = {int(p["n_seen"]): p for p in rep["trajectories"][arm]}
                for n in sorted(set(o_by_n) & set(a_by_n)):
                    ms_kl.setdefault(arm, []).append(a_by_n[n]["wt_kl"] - o_by_n[n]["wt_kl"])
                    ms_known.setdefault(arm, []).append(o_by_n[n]["known_f1"] - a_by_n[n]["known_f1"])
                    ms_new.setdefault(arm, []).append(o_by_n[n]["new_f1"] - a_by_n[n]["new_f1"])
                    ms_mmlu.setdefault(arm, []).append(o_by_n[n]["mmlu_acc"] - a_by_n[n]["mmlu_acc"])
                    ms_ps.setdefault(arm, []).append(o_by_n[n]["ps_harmonic_mean"] - a_by_n[n]["ps_harmonic_mean"])
        pooled_n1000_vs_ortho = {
            arm: {
                "kl_reduction_per_cycle": exact_paired_advantage_tests(ms_kl[arm]),
                "known_advantage_per_cycle": exact_paired_advantage_tests(ms_known[arm]),
                "new_f1_advantage_per_cycle": exact_paired_advantage_tests(ms_new[arm]),
                "mmlu_advantage_per_cycle": exact_paired_advantage_tests(ms_mmlu[arm]),
                "ps_hmean_advantage_per_cycle": exact_paired_advantage_tests(ms_ps[arm]),
            }
            for arm in sorted(ms_kl.keys())
        }
        by_model[model_key] = {
            "model": model_key,
            "n_runs": len(items_sorted),
            "n_unique_seeds": len(set(seeds)),
            "seeds": seeds,
            "run_keys": run_keys,
            "is_complete_3seed": len(set(seeds)) >= 3,
            "ortho_pareto_dominant_all_seeds": ortho_dom_all,
            "ortho_ps_hmean_rank1_all_seeds": ortho_rank1_all,
            "arms": arm_agg,
            "pooled_n1000_per_cycle_vs_ortho": pooled_n1000_vs_ortho,
        }

    return {
        "n_models": len(by_model),
        "by_model": by_model,
    }


def aggregate_multiseed_n2000(
    per_run: dict[str, dict[str, Any]],
    eh_runs: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """
    Aggregate all complete N >= 2,000 continual-learning extreme-horizon runs by
    model across seeds (e.g. s42, s123, s777), reporting across-seed Mean +/- SD
    (ddof=1), cohort retention (C1, C4, C8, min C1..Ck), OLS KL slopes, and
    pooled 24-cycle (8 cycles x 3 seeds) exact paired sign tests.
    """
    grouped: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for run_key, rep in per_run.items():
        if int(rep.get("n_total", 0)) >= 2000 and rep.get("complete_arms"):
            model_key = str(rep.get("model", "unknown"))
            grouped.setdefault(model_key, []).append((run_key, rep))

    metrics_spec: tuple[tuple[str, int], ...] = (
        ("new_f1", 2),
        ("known_f1", 2),
        ("known_forget_pct", 2),
        ("mmlu_acc", 2),
        ("wt_ppl", 3),
        ("wt_kl", 5),
        ("kl_ratio_vs_ortho", 3),
        ("ps_harmonic_mean", 2),
        ("aux_mb", 2),
        ("peak_vram_gb", 2),
        ("elapsed_s", 1),
    )

    by_model: dict[str, Any] = {}
    for model_key, items in sorted(grouped.items()):
        items_sorted = sorted(items, key=lambda kv: (int(kv[1].get("seed") or 0), kv[0]))
        seeds = [int(rep["seed"]) for _, rep in items_sorted if rep.get("seed") is not None]
        run_keys = [rk for rk, _ in items_sorted]
        all_arms = sorted({arm for _, rep in items_sorted for arm in rep["complete_arms"]})

        arm_agg: dict[str, Any] = {}
        for arm in all_arms:
            per_metric: dict[str, Any] = {}
            for mkey, ndig in metrics_spec:
                vals = [
                    float(rep["final_comparison"][arm][mkey])
                    for _, rep in items_sorted
                    if arm in rep["final_comparison"] and rep["final_comparison"][arm].get(mkey) is not None
                ]
                per_metric[mkey] = _mean_sd_stats(vals, ndigits=ndig)

            c1_vals: list[float] = []
            c4_vals: list[float] = []
            c8_vals: list[float] = []
            min_c_vals: list[float] = []
            slope_1k_vals: list[float] = []
            slope_ratio_vals: list[float] = []
            for rk, rep in items_sorted:
                if arm not in rep["final_comparison"]:
                    continue
                cf = rep["final_comparison"][arm].get("cycle_f1s") or {}
                ck = sorted(cf.keys(), key=lambda k: int("".join(ch for ch in k if ch.isdigit()) or "0"))
                if ck:
                    cvals = [float(cf[k]) for k in ck]
                    c1_vals.append(cvals[0])
                    if len(cvals) >= 4:
                        c4_vals.append(cvals[3])
                    c8_vals.append(cvals[-1])
                    min_c_vals.append(min(cvals))
                eh_arm = ((eh_runs.get(rk) or {}).get("arms") or {}).get(arm) or {}
                sl_1k = (eh_arm.get("ols_kl") or {}).get("slope_per_1k_facts")
                if sl_1k is not None:
                    slope_1k_vals.append(float(sl_1k))
                sl_rat = eh_arm.get("kl_slope_ratio_vs_ortho")
                if sl_rat is not None:
                    slope_ratio_vals.append(float(sl_rat))

            per_metric["cycle1_f1"] = _mean_sd_stats(c1_vals, ndigits=2)
            per_metric["cycle4_f1"] = _mean_sd_stats(c4_vals, ndigits=2)
            per_metric["cycle8_f1"] = _mean_sd_stats(c8_vals, ndigits=2)
            per_metric["min_cycle_f1"] = _mean_sd_stats(min_c_vals, ndigits=2)
            per_metric["ols_kl_slope_per_1k"] = _mean_sd_stats(slope_1k_vals, ndigits=5)
            per_metric["ols_kl_slope_ratio_vs_ortho"] = _mean_sd_stats(slope_ratio_vals, ndigits=2)
            arm_agg[arm] = per_metric

        # Exact ratio of 3-seed mean KLs (arm_mean_kl / ortho_mean_kl) alongside mean of per-seed ratios
        ortho_kl_vals = [
            float(rep["final_comparison"][ANCHOR_METHOD]["wt_kl"])
            for _, rep in items_sorted
            if ANCHOR_METHOD in rep["final_comparison"]
        ]
        ortho_kl_mean = statistics.mean(ortho_kl_vals) if ortho_kl_vals else None
        for arm in all_arms:
            arm_kl_vals = [
                float(rep["final_comparison"][arm]["wt_kl"])
                for _, rep in items_sorted
                if arm in rep["final_comparison"]
            ]
            if ortho_kl_mean and ortho_kl_mean > 1e-12 and arm_kl_vals:
                arm_agg[arm]["kl_ratio_of_means_vs_ortho"] = round(statistics.mean(arm_kl_vals) / ortho_kl_mean, 4)
            else:
                arm_agg[arm]["kl_ratio_of_means_vs_ortho"] = None

        ortho_rank1_ps = all(
            bool(rep.get("ranking_by_ps_harmonic_mean")) and rep["ranking_by_ps_harmonic_mean"][0] == ANCHOR_METHOD
            for _, rep in items_sorted
        )
        ortho_rank1_new = all(
            ANCHOR_METHOD in rep["final_comparison"]
            and all(
                rep["final_comparison"][ANCHOR_METHOD]["new_f1"] >= rep["final_comparison"][a]["new_f1"]
                for a in rep["complete_arms"]
            )
            for _, rep in items_sorted
        )
        ortho_rank1_known = all(
            ANCHOR_METHOD in rep["final_comparison"]
            and all(
                rep["final_comparison"][ANCHOR_METHOD]["known_f1"] >= rep["final_comparison"][a]["known_f1"]
                for a in rep["complete_arms"]
            )
            for _, rep in items_sorted
        )
        ortho_lowest_kl = all(
            ANCHOR_METHOD in rep["final_comparison"]
            and all(
                rep["final_comparison"][ANCHOR_METHOD]["wt_kl"] <= rep["final_comparison"][a]["wt_kl"]
                for a in rep["complete_arms"]
            )
            for _, rep in items_sorted
        )
        ortho_lowest_ppl = all(
            ANCHOR_METHOD in rep["final_comparison"]
            and all(
                rep["final_comparison"][ANCHOR_METHOD]["wt_ppl"] <= rep["final_comparison"][a]["wt_ppl"]
                for a in rep["complete_arms"]
            )
            for _, rep in items_sorted
        )
        per_seed_frontiers = {
            f"s{rep['seed']}": rep["pareto_4obj_accuracy_kl"]["pareto_frontier"] for _, rep in items_sorted
        }

        # Pure N=2,000 pooled paired per-cycle tests across all 8 cycles x 3 seeds (24 checkpoints)
        ms_kl: dict[str, list[float]] = {}
        ms_known: dict[str, list[float]] = {}
        ms_new: dict[str, list[float]] = {}
        ms_mmlu: dict[str, list[float]] = {}
        ms_ppl: dict[str, list[float]] = {}
        ms_ps: dict[str, list[float]] = {}
        for _, rep in items_sorted:
            if ANCHOR_METHOD not in rep["complete_arms"]:
                continue
            o_by_n = {int(p["n_seen"]): p for p in rep["trajectories"][ANCHOR_METHOD]}
            for arm in rep["complete_arms"]:
                if arm == ANCHOR_METHOD:
                    continue
                a_by_n = {int(p["n_seen"]): p for p in rep["trajectories"][arm]}
                for n in sorted(set(o_by_n) & set(a_by_n)):
                    ms_kl.setdefault(arm, []).append(a_by_n[n]["wt_kl"] - o_by_n[n]["wt_kl"])
                    ms_known.setdefault(arm, []).append(o_by_n[n]["known_f1"] - a_by_n[n]["known_f1"])
                    ms_new.setdefault(arm, []).append(o_by_n[n]["new_f1"] - a_by_n[n]["new_f1"])
                    ms_mmlu.setdefault(arm, []).append(o_by_n[n]["mmlu_acc"] - a_by_n[n]["mmlu_acc"])
                    ms_ppl.setdefault(arm, []).append(a_by_n[n]["wt_ppl"] - o_by_n[n]["wt_ppl"])
                    ms_ps.setdefault(arm, []).append(o_by_n[n]["ps_harmonic_mean"] - a_by_n[n]["ps_harmonic_mean"])
        pooled_n2000_vs_ortho = {
            arm: {
                "kl_reduction_per_cycle": exact_paired_advantage_tests(ms_kl[arm]),
                "known_advantage_per_cycle": exact_paired_advantage_tests(ms_known[arm]),
                "new_f1_advantage_per_cycle": exact_paired_advantage_tests(ms_new[arm]),
                "mmlu_advantage_per_cycle": exact_paired_advantage_tests(ms_mmlu[arm]),
                "ppl_reduction_per_cycle": exact_paired_advantage_tests(ms_ppl[arm]),
                "ps_hmean_advantage_per_cycle": exact_paired_advantage_tests(ms_ps[arm]),
            }
            for arm in sorted(ms_kl.keys())
        }
        by_model[model_key] = {
            "model": model_key,
            "n_total": int(items_sorted[0][1].get("n_total", 2000)),
            "n_runs": len(items_sorted),
            "n_unique_seeds": len(set(seeds)),
            "seeds": seeds,
            "run_keys": run_keys,
            "is_complete_3seed": len(set(seeds)) >= 3,
            "ortho_ps_hmean_rank1_all_seeds": ortho_rank1_ps,
            "ortho_new_f1_rank1_all_seeds": ortho_rank1_new,
            "ortho_known_f1_rank1_all_seeds": ortho_rank1_known,
            "ortho_lowest_kl_all_seeds": ortho_lowest_kl,
            "ortho_lowest_ppl_all_seeds": ortho_lowest_ppl,
            "per_seed_pareto_4obj_frontiers": per_seed_frontiers,
            "arms": arm_agg,
            "pooled_n2000_per_cycle_vs_ortho": pooled_n2000_vs_ortho,
        }

    return {
        "n_models": len(by_model),
        "by_model": by_model,
    }


def analyze_extreme_horizon_n2000(per_run: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """
    Analyze extreme-horizon N >= 2,000 CL baseline showdowns (e.g. 3-arm
    `baselines_cl_head2head_smollm2-1.7b_n2000.json`), computing per-arm OLS KL
    slopes, OLS KL slope ratios vs Ortho-Sleep, early-vs-late cohort retention
    decay, and exact paired per-cycle advantage tests.
    """
    horizon_runs: dict[str, Any] = {}
    for run_key, rep in sorted(per_run.items()):
        if int(rep.get("n_total", 0)) < 2000:
            continue
        arms_out: dict[str, Any] = {}
        ortho_slope: Optional[float] = None

        for arm in rep["complete_arms"]:
            pts = rep["trajectories"].get(arm) or []
            xs = [float(p["n_seen"]) for p in pts]
            kls = [float(p["wt_kl"]) for p in pts]
            ols = _ols_kl_fit(xs, kls)
            if arm == ANCHOR_METHOD:
                ortho_slope = ols["slope_per_fact"]

            fin = rep["final_comparison"][arm]
            cyc_map = fin.get("cycle_f1s") or {}
            cyc_keys = sorted(cyc_map.keys(), key=lambda k: int("".join(ch for ch in k if ch.isdigit()) or "0"))
            c1 = float(cyc_map[cyc_keys[0]]) if cyc_keys else None
            clast = float(cyc_map[cyc_keys[-1]]) if cyc_keys else None
            decay = round(clast - c1, 2) if (c1 is not None and clast is not None) else None

            arms_out[arm] = {
                "n_checkpoints": len(pts),
                "final_new_f1": fin["new_f1"],
                "final_known_f1": fin["known_f1"],
                "final_mmlu_acc": fin["mmlu_acc"],
                "final_wt_ppl": fin["wt_ppl"],
                "final_wt_kl": fin["wt_kl"],
                "ps_harmonic_mean": fin["ps_harmonic_mean"],
                "cycle1_f1": c1,
                "final_cycle_f1": clast,
                "early_to_late_gap_pp": decay,
                "ols_kl": ols,
                "kl_slope_ratio_vs_ortho": None,
            }

        if ortho_slope is not None and ortho_slope > 1e-12:
            for arm, ainfo in arms_out.items():
                sl = ainfo["ols_kl"]["slope_per_fact"]
                if sl is not None:
                    ainfo["kl_slope_ratio_vs_ortho"] = round(sl / ortho_slope, 4)

        horizon_runs[run_key] = {
            "model": rep["model"],
            "n_total": rep["n_total"],
            "sleep_every": rep["sleep_every"],
            "seed": rep["seed"],
            "complete_arms": rep["complete_arms"],
            "pareto_4obj_accuracy_kl": rep["pareto_4obj_accuracy_kl"],
            "arms": arms_out,
            "paired_per_cycle_vs_ortho": rep["paired_per_cycle_vs_ortho"],
        }

    return {
        "n_runs": len(horizon_runs),
        "runs": horizon_runs,
        "multiseed_summary": aggregate_multiseed_n2000(per_run, horizon_runs),
    }


def analyze_baselines_multi_model(inputs: list[tuple[str, dict[str, Any]]]) -> dict[str, Any]:
    per_run: dict[str, Any] = {}
    pooled_kl_diffs: dict[str, list[float]] = {}
    pooled_known_diffs: dict[str, list[float]] = {}
    pooled_mmlu_diffs: dict[str, list[float]] = {}
    pooled_ps_diffs: dict[str, list[float]] = {}

    for rel_path, payload in inputs:
        run_key = Path(rel_path).stem
        run_rep = analyze_single_run(payload, rel_path)
        per_run[run_key] = run_rep

        if ANCHOR_METHOD in run_rep["complete_arms"]:
            ortho_by_n = {int(p["n_seen"]): p for p in run_rep["trajectories"][ANCHOR_METHOD]}
            for arm in run_rep["complete_arms"]:
                if arm == ANCHOR_METHOD:
                    continue
                arm_by_n = {int(p["n_seen"]): p for p in run_rep["trajectories"][arm]}
                for n in sorted(set(ortho_by_n) & set(arm_by_n)):
                    pooled_kl_diffs.setdefault(arm, []).append(arm_by_n[n]["wt_kl"] - ortho_by_n[n]["wt_kl"])
                    pooled_known_diffs.setdefault(arm, []).append(ortho_by_n[n]["known_f1"] - arm_by_n[n]["known_f1"])
                    pooled_mmlu_diffs.setdefault(arm, []).append(ortho_by_n[n]["mmlu_acc"] - arm_by_n[n]["mmlu_acc"])
                    pooled_ps_diffs.setdefault(arm, []).append(
                        ortho_by_n[n]["ps_harmonic_mean"] - arm_by_n[n]["ps_harmonic_mean"]
                    )

    pooled_vs_ortho: dict[str, Any] = {}
    for arm in sorted(pooled_kl_diffs.keys()):
        pooled_vs_ortho[arm] = {
            "kl_reduction_pooled_cycles": exact_paired_advantage_tests(pooled_kl_diffs[arm]),
            "known_advantage_pooled_cycles": exact_paired_advantage_tests(pooled_known_diffs[arm]),
            "mmlu_advantage_pooled_cycles": exact_paired_advantage_tests(pooled_mmlu_diffs[arm]),
            "ps_hmean_advantage_pooled_cycles": exact_paired_advantage_tests(pooled_ps_diffs[arm]),
        }

    eh_n2000 = analyze_extreme_horizon_n2000(per_run)
    return {
        "version": "baselines_cl_analysis_v1",
        "model": "multi_model_5arm_cl_head2head",
        "n_runs": len(per_run),
        "sources": [rel for rel, _ in inputs],
        "anchor_method": ANCHOR_METHOD,
        "scope_note": (
            "Paired per-cycle tests evaluate exact 2^n sign-flip permutations and exact Wilcoxon "
            "signed-rank statistics for n <= 16 plus exact two-sided binomial sign tests for all n "
            "(including 24 pooled checkpoints across 8 cycles x 3 seeds at N = 2,000) over matched "
            "sequential stream checkpoints. Resource trade-offs (aux_bytes, peak_vram_gb, elapsed_s) "
            "are reported alongside accuracy/KL Pareto dominance."
        ),
        "runs": per_run,
        "pooled_per_cycle_vs_ortho": pooled_vs_ortho,
        "multiseed_n1000_summary": aggregate_multiseed_n1000(per_run),
        "multiseed_n2000_summary": eh_n2000["multiseed_summary"],
        "extreme_horizon_n2000": eh_n2000,
    }


def _make_synthetic_5arm_run(model_name: str, seed: int = 42, shift: float = 0.0) -> dict[str, Any]:
    """Deterministic synthetic 5-arm payload solely for `--self-test`."""
    specs = {
        "ewc_online": {
            "new": [68.0, 61.0, 55.2, 50.9],
            "c_last": [68.0, 56.0, 42.6, 37.0],
            "known": [90.0, 85.0, 81.2, 78.4],
            "mmlu": [44.2, 43.8, 43.2, 42.8],
            "ppl": [14.70, 14.82, 14.95, 15.10],
            "kl": [0.008, 0.014, 0.021, 0.029],
            "aux": 620_000_000,
            "vram": 4.95,
            "sec": 410.0,
        },
        "o_lora": {
            "new": [89.0, 82.0, 74.5, 69.2],
            "c_last": [62.0, 66.0, 71.0, 77.8],
            "known": [80.0, 68.0, 56.5, 48.0],
            "mmlu": [44.0, 42.5, 41.1, 40.0],
            "ppl": [15.40, 16.80, 18.10, 19.54],
            "kl": [0.055, 0.140, 0.242, 0.345],
            "aux": 210_000_000,
            "vram": 4.65,
            "sec": 355.0,
        },
        "replay_lora": {
            "new": [90.5, 86.0, 81.5, 78.0],
            "c_last": [72.0, 75.0, 79.0, 86.0],
            "known": [81.0, 73.5, 67.2, 61.9],
            "mmlu": [44.5, 43.2, 42.4, 41.8],
            "ppl": [14.72, 14.84, 14.98, 15.12],
            "kl": [0.0052, 0.0094, 0.0138, 0.01821],
            "aux": 145_000_000,
            "vram": 4.55,
            "sec": 390.0,
        },
        "seq_mlp_edit": {
            "new": [75.0, 65.0, 56.8, 50.2],
            "c_last": [44.0, 48.0, 52.0, 56.8],
            "known": [78.0, 64.0, 52.5, 44.1],
            "mmlu": [40.0, 34.0, 28.5, 24.9],
            "ppl": [15.30, 16.20, 17.50, 18.90],
            "kl": [0.028, 0.064, 0.105, 0.1479],
            "aux": 320_000_000,
            "vram": 4.80,
            "sec": 520.0,
        },
        "v2_ortho_sleep_kl": {
            "new": [96.5, 93.8, 91.4, 89.6],
            "c_last": [86.0, 88.2, 90.4, 93.8],
            "known": [93.2, 89.5, 86.8, 84.5],
            "mmlu": [45.6, 45.3, 45.1, 44.9],
            "ppl": [14.61, 14.64, 14.68, 14.72],
            "kl": [0.0021, 0.0044, 0.0067, 0.0089],
            "aux": 780_000_000,
            "vram": 4.68,
            "sec": 480.0,
        },
    }
    trajs: dict[str, Any] = {}
    for arm, sp in specs.items():
        pts = []
        for ci in range(4):
            c_end = (ci + 1) * 250
            cyc_f1s = {f"cycle{j + 1}_f1": round(sp["c_last"][j] + shift, 2) for j in range(ci + 1)}
            pts.append(
                {
                    "n_seen": c_end,
                    "new_f1": round(sp["new"][ci] + shift, 2),
                    "cycle_f1s": cyc_f1s,
                    "known_f1": round(sp["known"][ci] + shift, 2),
                    "known_forget_pct": round(96.89 - (sp["known"][ci] + shift), 2),
                    "mmlu_acc": round(sp["mmlu"][ci] + 0.5 * shift, 2),
                    "wt_ppl": sp["ppl"][ci],
                    "wt_kl": sp["kl"][ci],
                    "peak_vram_gb": sp["vram"],
                    "elapsed_sec": round(sp["sec"] * (ci + 1) / 4.0, 1),
                    "storage": {"total_aux_bytes": sp["aux"]},
                }
            )
        trajs[arm] = {"method": arm, "points": pts, "cycle_events": []}
    return {
        "model": model_name,
        "seed": seed,
        "n_total": 1000,
        "sleep_every": 250,
        "dtype": "bf16",
        "base": {"known_f1": 96.89, "mmlu_acc": 45.26, "wt_ppl": 14.587, "wt_kl": 0.00008},
        "trajectories": trajs,
    }


def _make_synthetic_n2000_3arm_run(model_name: str, seed: int = 42, shift: float = 0.0) -> dict[str, Any]:
    """Deterministic synthetic 3-arm N=2,000 8-cycle payload solely for `--self-test`."""
    specs = {
        "o_lora": {
            "new": [89.0, 82.0, 75.0, 69.0, 62.5, 56.0, 49.5, 43.0],
            "known": [80.0, 68.0, 56.0, 47.0, 39.0, 32.0, 26.0, 21.0],
            "mmlu": [44.0, 42.5, 41.0, 39.8, 38.2, 36.8, 35.5, 34.0],
            "ppl": [15.4, 16.8, 18.1, 19.5, 21.0, 22.6, 24.3, 26.1],
            "kl": [0.055, 0.135, 0.235, 0.345, 0.460, 0.585, 0.720, 0.860],
            "aux": 210_000_000,
            "vram": 4.65,
            "sec": 710.0,
        },
        "replay_lora": {
            "new": [90.5, 86.0, 81.5, 78.0, 74.2, 70.5, 67.0, 63.8],
            "known": [81.0, 73.5, 67.2, 61.9, 57.1, 52.8, 48.9, 45.2],
            "mmlu": [44.5, 43.2, 42.4, 41.8, 41.1, 40.5, 39.9, 39.3],
            "ppl": [14.72, 14.84, 14.98, 15.12, 15.27, 15.42, 15.58, 15.75],
            "kl": [0.0052, 0.0094, 0.0138, 0.0182, 0.0230, 0.0282, 0.0338, 0.0396],
            "aux": 145_000_000,
            "vram": 4.55,
            "sec": 780.0,
        },
        "v2_ortho_sleep_kl": {
            "new": [96.5, 94.0, 91.8, 89.8, 87.9, 86.2, 84.5, 83.0],
            "known": [93.2, 89.5, 86.8, 84.5, 82.4, 80.5, 78.8, 77.2],
            "mmlu": [45.6, 45.3, 45.1, 44.9, 44.8, 44.7, 44.6, 44.5],
            "ppl": [14.61, 14.64, 14.68, 14.72, 14.76, 14.80, 14.84, 14.89],
            "kl": [0.0021, 0.0044, 0.0067, 0.0089, 0.0112, 0.0135, 0.0158, 0.0181],
            "aux": 780_000_000,
            "vram": 4.68,
            "sec": 950.0,
        },
    }
    trajs: dict[str, Any] = {}
    for arm, sp in specs.items():
        pts = []
        for ci in range(8):
            c_end = (ci + 1) * 250
            cyc_f1s = {f"cycle{j + 1}_f1": round(max(20.0, sp["new"][ci] + shift - 1.5 * (ci - j)), 2) for j in range(ci + 1)}
            pts.append(
                {
                    "n_seen": c_end,
                    "new_f1": round(sp["new"][ci] + shift, 2),
                    "cycle_f1s": cyc_f1s,
                    "known_f1": round(sp["known"][ci] + shift, 2),
                    "known_forget_pct": round(96.89 - (sp["known"][ci] + shift), 2),
                    "mmlu_acc": round(sp["mmlu"][ci] + 0.5 * shift, 2),
                    "wt_ppl": sp["ppl"][ci],
                    "wt_kl": sp["kl"][ci],
                    "peak_vram_gb": sp["vram"],
                    "elapsed_sec": round(sp["sec"] * (ci + 1) / 8.0, 1),
                    "storage": {"total_aux_bytes": sp["aux"]},
                }
            )
        trajs[arm] = {"method": arm, "points": pts, "cycle_events": []}
    return {
        "model": model_name,
        "seed": seed,
        "n_total": 2000,
        "sleep_every": 250,
        "dtype": "bf16",
        "base": {"known_f1": 96.89, "mmlu_acc": 45.26, "wt_ppl": 14.587, "wt_kl": 0.00008},
        "trajectories": trajs,
    }


def self_test() -> int:
    print("=== WONM v2 Self-Test: 5-Arm CL Baselines Statistical Analyzer ===")

    # [1/5] Harmonic mean invariants
    assert abs(ps_harmonic_mean(80.0, 80.0) - 80.0) < 1e-12
    assert abs(ps_harmonic_mean(90.0, 60.0) - 72.0) < 1e-12
    assert ps_harmonic_mean(0.0, 80.0) == 0.0
    assert ps_harmonic_mean(90.0, 60.0) == ps_harmonic_mean(60.0, 90.0)
    print("  [PASS 1/5] Plasticity-Stability harmonic mean invariants verified")

    # [2/5] Exact paired tests on 4 and 8 cycles
    t4 = exact_paired_advantage_tests([0.01, 0.02, 0.03, 0.04])
    assert t4["n_wins"] == 4 and t4["n_losses"] == 0
    assert abs(t4["p_sign_flip_perm_two_sided"] - 0.125) < 1e-12
    assert abs(t4["p_wilcoxon_exact_two_sided"] - 0.125) < 1e-12
    assert abs(t4["p_sign_two_sided"] - 0.125) < 1e-12
    t8 = exact_paired_advantage_tests([0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08])
    assert abs(t8["p_sign_flip_perm_two_sided"] - (2.0 / 256.0)) < 1e-12
    assert abs(t8["p_wilcoxon_exact_two_sided"] - (2.0 / 256.0)) < 1e-12
    print("  [PASS 2/5] Exact 2^n sign-flip permutation, Wilcoxon, and sign tests verified")

    # [3/5] 5-arm Pareto dominance & paired per-cycle analysis
    run1 = _make_synthetic_5arm_run("synthetic-smollm2-1.7b", seed=42, shift=0.0)
    rep1 = analyze_single_run(run1, "results/synthetic_smollm2.json")
    assert rep1["pareto_4obj_accuracy_kl"]["pareto_frontier"] == ["v2_ortho_sleep_kl"]
    assert rep1["pareto_4obj_accuracy_kl"]["strictly_dominant_arm"] == "v2_ortho_sleep_kl"
    assert rep1["pareto_5obj_accuracy_kl_ppl"]["strictly_dominant_arm"] == "v2_ortho_sleep_kl"
    assert rep1["ranking_by_ps_harmonic_mean"][0] == "v2_ortho_sleep_kl"
    for arm in ("ewc_online", "o_lora", "replay_lora", "seq_mlp_edit"):
        pv = rep1["paired_per_cycle_vs_ortho"][arm]
        assert pv["kl_reduction_per_cycle"]["n_wins"] == 4
        assert pv["known_advantage_per_cycle"]["n_wins"] == 4
        assert pv["final_kl_ratio_baseline_over_ortho"] > 2.0
    print("  [PASS 3/5] 5-arm Pareto dominance matrix & per-cycle KL/Known advantage tests verified")

    # [4/5] Multi-seed N=1000 & N=2000 aggregation (s42/s123/s777) + 24-cycle exact sign tests
    run_s123 = _make_synthetic_5arm_run("synthetic-smollm2-1.7b", seed=123, shift=0.4)
    run_s777 = _make_synthetic_5arm_run("synthetic-smollm2-1.7b", seed=777, shift=-0.3)
    run_n2k_42 = _make_synthetic_n2000_3arm_run("synthetic-smollm2-1.7b", seed=42, shift=0.0)
    run_n2k_123 = _make_synthetic_n2000_3arm_run("synthetic-smollm2-1.7b", seed=123, shift=0.3)
    run_n2k_777 = _make_synthetic_n2000_3arm_run("synthetic-smollm2-1.7b", seed=777, shift=-0.2)
    multi = analyze_baselines_multi_model(
        [
            ("results/synthetic_smollm2_n1000_s42.json", run1),
            ("results/synthetic_smollm2_n1000_s123.json", run_s123),
            ("results/synthetic_smollm2_n1000_s777.json", run_s777),
            ("results/synthetic_smollm2_n2000.json", run_n2k_42),
            ("results/synthetic_smollm2_n2000_s123.json", run_n2k_123),
            ("results/synthetic_smollm2_n2000_s777.json", run_n2k_777),
        ]
    )
    assert multi["n_runs"] == 6
    ms = multi["multiseed_n1000_summary"]["by_model"]["synthetic-smollm2-1.7b"]
    assert ms["n_unique_seeds"] == 3 and ms["seeds"] == [42, 123, 777]
    assert ms["is_complete_3seed"] is True
    assert ms["ortho_pareto_dominant_all_seeds"] is True
    assert ms["arms"]["v2_ortho_sleep_kl"]["new_f1"]["sd"] is not None
    eh = multi["extreme_horizon_n2000"]
    assert eh["n_runs"] == 3
    eh_run = eh["runs"]["synthetic_smollm2_n2000"]
    assert eh_run["arms"]["replay_lora"]["kl_slope_ratio_vs_ortho"] > 2.0
    assert eh_run["arms"]["o_lora"]["kl_slope_ratio_vs_ortho"] > 30.0
    assert abs(eh_run["paired_per_cycle_vs_ortho"]["replay_lora"]["kl_reduction_per_cycle"]["p_sign_flip_perm_two_sided"] - (2.0 / 256.0)) < 1e-12
    ms2k = multi["multiseed_n2000_summary"]["by_model"]["synthetic-smollm2-1.7b"]
    assert ms2k["is_complete_3seed"] is True and ms2k["seeds"] == [42, 123, 777]
    assert ms2k["ortho_ps_hmean_rank1_all_seeds"] is True
    assert ms2k["ortho_lowest_kl_all_seeds"] is True
    assert ms2k["arms"]["v2_ortho_sleep_kl"]["min_cycle_f1"]["mean"] is not None
    p24_kl = ms2k["pooled_n2000_per_cycle_vs_ortho"]["replay_lora"]["kl_reduction_per_cycle"]
    assert p24_kl["n_wins"] == 24 and p24_kl["n_pairs"] == 24
    assert abs(p24_kl["p_sign_two_sided"] - (2.0 / (2**24))) < 1e-12
    encoded = json.dumps(multi)
    assert json.loads(encoded)["n_runs"] == 6
    print("  [PASS 4/5] Multi-seed N=1000 (3 seeds) & N=2000 3-seed 3-arm horizon (24/24 sign p=1.19e-7) verified")

    # [5/5] Live results directory discovery sanity check
    live_files = sorted(DEFAULT_RESULTS_DIR.glob("baselines_cl_head2head_*.json"))
    for lf in live_files:
        parsed = json.loads(lf.read_text(encoding="utf-8"))
        analyze_single_run(parsed, f"results/{lf.name}")
    print(f"  [PASS 5/5] Live results discovery verified ({len(live_files)} baselines_cl_head2head_*.json file(s))")
    print("=== SELF-TEST PASS (5/5) ===")
    return 0


def _print_summary(report: dict[str, Any], out_path: Path) -> None:
    print("==========================================================================")
    print(f" WONM v2 5-Arm CL Baselines Analysis ({report['n_runs']} run(s))")
    print("==========================================================================")
    for rkey, r in report["runs"].items():
        print(f"\n  Run: {rkey} | model={r['model']} | N={r['n_total']} W={r['sleep_every']} seed={r['seed']}")
        print(
            "  Method             |   NEW | Known |  MMLU |   PPL |      KL | KL/Or | PS-HM | VRAM  |   Time"
        )
        print("  " + "-" * 92)
        for arm in r["complete_arms"]:
            f = r["final_comparison"][arm]
            kr = f"{f['kl_ratio_vs_ortho']:5.2f}x" if f["kl_ratio_vs_ortho"] is not None else "   N/A"
            print(
                f"  {arm:<18s} | {f['new_f1']:5.1f} | {f['known_f1']:5.1f} | {f['mmlu_acc']:5.1f} | "
                f"{f['wt_ppl']:5.2f} | {f['wt_kl']:7.5f} | {kr} | {f['ps_harmonic_mean']:5.1f} | "
                f"{f['peak_vram_gb']:4.2f}G | {f['elapsed_s']:6.1f}s"
            )
        p4 = r["pareto_4obj_accuracy_kl"]
        print(f"  Pareto Frontier (4-obj NEW/Known/MMLU/KL): {p4['pareto_frontier']}")
        if r["incomplete_arms"]:
            print(f"  Incomplete arms (skipped): {r['incomplete_arms']}")
    print(f"\n  Wrote: {out_path}")
    print("==========================================================================")


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="5-Arm Continual Learning & Model Editing Statistical Analyzer")
    ap.add_argument("--self-test", action="store_true", help="Run fast stdlib self-test (zero GPU/downloads).")
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument(
        "--require-live",
        action="store_true",
        help="Exit non-zero if no complete baselines_cl_head2head_*.json file exists yet.",
    )
    args = ap.parse_args(argv)

    if args.self_test:
        return self_test()

    files = sorted(args.results_dir.glob("baselines_cl_head2head_*.json"), key=lambda p: p.name)
    loaded: list[tuple[str, dict[str, Any]]] = []
    for p in files:
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(payload.get("trajectories"), dict) and payload["trajectories"]:
            loaded.append((f"results/{p.name}", payload))

    if not loaded:
        print(f"[PENDING] No baselines_cl_head2head_*.json archives found yet in {args.results_dir}.")
        print("Re-run once GPU baseline runs finish to generate results/baselines_cl_analysis.json.")
        return 2 if args.require_live else 0

    report = analyze_baselines_multi_model(loaded)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _print_summary(report, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
