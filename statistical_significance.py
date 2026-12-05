#!/usr/bin/env python3
"""Audit archived WONM experiments using the Python standard library.

REM endpoint tests pair one graph origin across arms within one fitted run
and one phrasing. Repeated evaluations of the graph are summarized by counts.
Legacy unpaired and row-independence calculations are labeled as references.
Run python3 wonm-v2/statistical_significance.py to regenerate the JSON.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from collections import Counter
import random
import statistics
import sys
import tempfile
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_RESULTS_DIR = SCRIPT_DIR / "results"
DEFAULT_OUT_PATH = DEFAULT_RESULTS_DIR / "statistical_significance_audit.json"
DEFAULT_MASTER_OUT_PATH = DEFAULT_RESULTS_DIR / "master_significance_summary.json"

Z_95 = 1.959963984540054

REM_2HOP_FILES: tuple[tuple[str, str, int], ...] = (
    ("rem_sleep_2hop_qwen_qwen3-4b_entropy_s42.json", "Qwen/Qwen3-4B", 42),
    ("rem_sleep_2hop_qwen_qwen3-4b_entropy_s123.json", "Qwen/Qwen3-4B", 123),
    ("rem_sleep_2hop_smollm2-1.7b.json", "HuggingFaceTB/SmolLM2-1.7B-Instruct", 42),
    ("rem_sleep_2hop_smollm2-1.7b_s123.json", "HuggingFaceTB/SmolLM2-1.7B-Instruct", 123),
    ("rem_sleep_2hop_smollm2-1.7b_s777.json", "HuggingFaceTB/SmolLM2-1.7B-Instruct", 777),
)


# ---------------------------------------------------------------------------
# Pure Stdlib Statistical Primitives (Exact FP64)
# ---------------------------------------------------------------------------
def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    """Acklam rational approximation to standard normal quantile (error < 1.15e-9)."""
    p = min(max(p, 1e-15), 1.0 - 1e-15)
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    p_low = 0.02425
    p_high = 1.0 - p_low
    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p <= p_high:
        q = p - 0.5
        r = q * q
        return (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
        ) / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
    )


def wilson_ci(k: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson score 95% confidence interval for a binomial proportion (in [0, 1])."""
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def fishers_exact_2x2(a: int, b: int, c: int, d: int) -> dict[str, Any]:
    """
    Exact Fisher's exact test on 2x2 contingency table [[a, b], [c, d]]:
      row 1 (treatment): a successes, b failures
      row 2 (control):   c successes, d failures
    Returns exact two-sided p, exact one-sided p (greater), Haldane-Anscombe OR, and risk difference.
    """
    r1 = a + b
    r2 = c + d
    c1 = a + c
    n_tot = r1 + r2
    k_min = max(0, c1 - r2)
    k_max = min(r1, c1)

    # All feasible hypergeometric probabilities have the same denominator.
    # Integer comparisons include exact ties even in the extreme tails.
    observed = math.comb(r1, a) * math.comb(r2, c1 - a)
    denom = math.comb(n_tot, c1)
    two_sided = greater = 0
    for k in range(k_min, k_max + 1):
        mass = math.comb(r1, k) * math.comb(r2, c1 - k)
        if mass <= observed:
            two_sided += mass
        if k >= a:
            greater += mass
    p_two, p_greater = two_sided / denom, greater / denom

    p1 = a / max(1, r1)
    p2 = c / max(1, r2)
    or_raw = (a * d) / (b * c) if (b * c) > 0 else None
    or_haldane = ((a + 0.5) * (d + 0.5)) / ((b + 0.5) * (c + 0.5))
    return {
        "table": [[a, b], [c, d]],
        "rate_treatment": round(p1, 6),
        "rate_control": round(p2, 6),
        "risk_difference": round(p1 - p2, 6),
        "p_two_sided": p_two,
        "p_one_sided_greater": p_greater,
        "odds_ratio_raw": round(or_raw, 4) if or_raw is not None else None,
        "odds_ratio_haldane": round(or_haldane, 4),
    }


def mcnemar_exact(b_10: int, c_01: int) -> dict[str, Any]:
    """Exact two-sided and one-sided McNemar test via exact binomial tail on discordant pairs."""
    if any(type(v) is not int or v < 0 for v in (b_10, c_01)):
        raise ValueError("Discordances must be nonnegative integer counts")
    n_d = b_10 + c_01
    if n_d == 0:
        return {"b_10": 0, "c_01": 0, "n_discordant": 0, "p_two_sided": 1.0, "p_one_sided_greater": 1.0}
    k_small = min(b_10, c_01)
    denom = 1 << n_d
    tail_weight = sum(math.comb(n_d, k) for k in range(k_small + 1))
    p_two = min(denom, 2 * tail_weight) / denom
    p_greater = sum(math.comb(n_d, k) for k in range(b_10, n_d + 1)) / denom
    return {
        "b_10": b_10,
        "c_01": c_01,
        "n_discordant": n_d,
        "p_two_sided": p_two,
        "p_one_sided_greater": min(1.0, p_greater),
    }


def binomial_exact_two_sided(k: int, n: int, p0: float = 0.5) -> float:
    """Exact two-sided binomial p-value for observing k successes in n trials under H0: p = p0."""
    if n <= 0:
        return 1.0
    p_obs = math.comb(n, k) * (p0 ** k) * ((1.0 - p0) ** (n - k))
    total = 0.0
    for i in range(n + 1):
        pi = math.comb(n, i) * (p0 ** i) * ((1.0 - p0) ** (n - i))
        if pi <= p_obs * (1.0 + 1e-12):
            total += pi
    return min(1.0, total)


def bca_bootstrap_ci(
    values: list[float],
    n_resamples: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Monte Carlo bias-corrected and accelerated (BCa) bootstrap confidence interval
    for the sample mean over `n_resamples = 10,000` seeded resamples.
    """
    n = len(values)
    if n == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n_resamples": n_resamples}
    theta_hat = sum(values) / n
    if n == 1 or max(values) == min(values):
        return {
            "mean": round(theta_hat, 6),
            "ci_low": round(theta_hat, 6),
            "ci_high": round(theta_hat, 6),
            "n_resamples": n_resamples,
        }

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(n_resamples):
        s = 0.0
        for _i in range(n):
            s += values[rng.randrange(n)]
        boot_means.append(s / n)
    boot_means.sort()

    # Bias-correction z0
    n_less = sum(1 for x in boot_means if x < theta_hat)
    n_eq = sum(1 for x in boot_means if x == theta_hat)
    prop = (n_less + 0.5 * n_eq) / n_resamples
    prop = min(max(prop, 1.0 / (n_resamples + 1.0)), n_resamples / (n_resamples + 1.0))
    z0 = _norm_ppf(prop)

    # Exact jackknife acceleration a
    tot = sum(values)
    jack = [(tot - values[i]) / (n - 1) for i in range(n)]
    jack_mean = sum(jack) / n
    num = sum((jack_mean - j) ** 3 for j in jack)
    den = sum((jack_mean - j) ** 2 for j in jack)
    acc = num / (6.0 * (den ** 1.5)) if den > 1e-24 else 0.0

    z_lo = _norm_ppf(alpha / 2.0)
    z_hi = _norm_ppf(1.0 - alpha / 2.0)

    def _adj_q(z_a: float) -> float:
        denom_q = 1.0 - acc * (z0 + z_a)
        if abs(denom_q) < 1e-12:
            return 0.5
        return _norm_cdf(z0 + (z0 + z_a) / denom_q)

    q_lo = min(max(_adj_q(z_lo), 0.0), 1.0)
    q_hi = min(max(_adj_q(z_hi), 0.0), 1.0)
    idx_lo = min(n_resamples - 1, max(0, int(round(q_lo * (n_resamples - 1)))))
    idx_hi = min(n_resamples - 1, max(0, int(round(q_hi * (n_resamples - 1)))))
    lo_v, hi_v = boot_means[idx_lo], boot_means[idx_hi]
    if lo_v > hi_v:
        lo_v, hi_v = hi_v, lo_v

    return {
        "mean": round(theta_hat, 6),
        "ci_low": round(lo_v, 6),
        "ci_high": round(hi_v, 6),
        "n_resamples": n_resamples,
    }


def _average_ranks(vals: list[float]) -> tuple[list[float], float]:
    """Compute 1-based tie-averaged ranks and tie correction sum(t^3 - t)."""
    indexed = sorted(enumerate(vals), key=lambda x: x[1])
    n = len(vals)
    ranks = [0.0] * n
    tie_corr = 0.0
    i = 0
    while i < n:
        j = i
        while j + 1 < n and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_r
        t = j - i + 1
        if t > 1:
            tie_corr += t * (t * t - 1)
        i = j + 1
    return ranks, tie_corr


def paired_permutation_and_wilcoxon(
    diffs: list[float],
    n_perms: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Paired significance analysis on differences `d_i = treat_i - ctrl_i`:
      - Exact 2^n sign-flip permutation test when n <= 14, else 10,000-resample Monte Carlo.
      - Wilcoxon signed-rank normal approximation with tie and continuity corrections.
      - Paired Cohen's d_z = mean(d) / sd(d) and 10,000-resample BCa bootstrap 95% CI.
    """
    n = len(diffs)
    if n == 0:
        raise ValueError("At least one paired difference is required")
    mean_d = sum(diffs) / n
    sd_d = statistics.stdev(diffs) if n >= 2 else 0.0
    cohens_dz = (mean_d / sd_d) if sd_d > 1e-18 else None
    obs_abs = abs(mean_d)

    if n <= 14:
        n_total = 1 << n
        ge = 0
        for mask in range(n_total):
            s = 0.0
            for i in range(n):
                s += diffs[i] if ((mask >> i) & 1) else -diffs[i]
            if abs(s / n) >= obs_abs - 1e-15:
                ge += 1
        p_perm = ge / n_total
        perm_mode = f"exact_2^{n}"
    else:
        rng = random.Random(seed)
        ge = 0
        for _ in range(n_perms):
            s = 0.0
            for d in diffs:
                s += d if rng.getrandbits(1) else -d
            if abs(s / n) >= obs_abs - 1e-15:
                ge += 1
        p_perm = (1 + ge) / (1 + n_perms)
        perm_mode = f"monte_carlo_{n_perms}"

    # Wilcoxon signed-rank on non-zero differences
    nz = [d for d in diffs if abs(d) > 1e-15]
    n_nz = len(nz)
    if n_nz == 0:
        w_plus = 0.0
        p_wilcoxon = 1.0
    else:
        ranks, tie_corr = _average_ranks([abs(d) for d in nz])
        w_plus = sum(r for r, d in zip(ranks, nz) if d > 0.0)
        mean_w = n_nz * (n_nz + 1) / 4.0
        var_w = (n_nz * (n_nz + 1) * (2 * n_nz + 1) - 0.5 * tie_corr) / 24.0
        if var_w > 1e-18:
            z_w = (abs(w_plus - mean_w) - 0.5) / math.sqrt(var_w)
            p_wilcoxon = min(1.0, math.erfc(max(0.0, z_w) / math.sqrt(2)))
        else:
            p_wilcoxon = 1.0

    bca = bca_bootstrap_ci(diffs, n_resamples=10000, seed=seed + 11)
    n_pos = sum(1 for d in diffs if d > 0.0)
    n_neg = sum(1 for d in diffs if d < 0.0)
    p_sign = binomial_exact_two_sided(n_pos, n_pos + n_neg, 0.5)

    return {
        "n_pairs": n,
        "n_positive": n_pos,
        "n_negative": n_neg,
        "mean_diff": round(mean_d, 6),
        "sd_diff": round(sd_d, 6),
        "cohens_dz": round(cohens_dz, 4) if cohens_dz is not None else None,
        "bca_95ci": [bca["ci_low"], bca["ci_high"]],
        "perm_mode": perm_mode,
        "p_perm_two_sided": p_perm,
        "wilcoxon_w_plus": round(w_plus, 2),
        "p_wilcoxon_two_sided": p_wilcoxon,
        "p_sign_two_sided": p_sign,
    }


def _rank_summary(x: list[float], y: list[float]) -> dict[str, Any]:
    """Rank separation and an asymptotic, tie-corrected Mann-Whitney test."""
    nx, ny = len(x), len(y)
    comb = list(x) + list(y)
    ranks, tie_corr = _average_ranks(comb)
    r_x = sum(ranks[:nx])
    u_x = r_x - nx * (nx + 1) / 2.0
    u_y = nx * ny - u_x
    mean_u = nx * ny / 2.0
    n_tot = nx + ny
    var_u = (nx * ny / 12.0) * ((n_tot + 1.0) - tie_corr / max(1.0, float(n_tot * (n_tot - 1))))
    if var_u > 1e-18:
        z_u = (abs(u_x - mean_u) - 0.5) / math.sqrt(var_u)
        p_mw = min(1.0, math.erfc(max(0.0, z_u) / math.sqrt(2)))
    else:
        p_mw = 1.0

    # Rank-biserial correlation (in [-1, 1]; +1 means every x > every y, -1 means every x < every y)
    rank_biserial = (2.0 * u_x) / max(1.0, float(nx * ny)) - 1.0

    mx = sum(x) / nx
    my = sum(y) / ny
    vx = statistics.variance(x) if nx >= 2 else 0.0
    vy = statistics.variance(y) if ny >= 2 else 0.0
    pooled_sd = math.sqrt(((nx - 1) * vx + (ny - 1) * vy) / max(1, nx + ny - 2))
    cohens_d = (mx - my) / pooled_sd if pooled_sd > 0 else None

    return {
        "n_x": nx,
        "n_y": ny,
        "mean_x": round(mx, 6),
        "mean_y": round(my, 6),
        "ratio_y_over_x": round(my / max(1e-12, mx), 2) if mx > 0 else None,
        "mann_whitney_u_x": round(u_x, 2),
        "mann_whitney_u_y": round(u_y, 2),
        "p_mann_whitney_two_sided": p_mw,
        "rank_biserial_r": round(rank_biserial, 5),
        "cohens_d": round(cohens_d, 4) if cohens_d is not None else None,
    }


def mann_whitney_u_and_perm(
    x: list[float], y: list[float], n_perms: int = 10000, seed: int = 42,
) -> dict[str, Any]:
    """Compare two independent samples. The shared-graph audit uses descriptive ranks."""
    summary = _rank_summary(x, y)
    observed = abs(statistics.fmean(x) - statistics.fmean(y))
    rng = random.Random(seed)
    pool = list(x) + list(y)
    total = sum(pool)
    extreme = 0
    for _ in range(n_perms):
        rng.shuffle(pool)
        first = sum(pool[:len(x)])
        if abs(first / len(x) - (total - first) / len(y)) >= observed - 1e-15:
            extreme += 1
    for label, sample, offset in (("x", x, 1), ("y", y, 2)):
        interval = bca_bootstrap_ci(sample, n_resamples=10000, seed=seed + offset)
        summary[f"bca_95ci_{label}"] = [interval["ci_low"], interval["ci_high"]]
    return {**summary, "p_perm_two_sided": (1 + extreme) / (1 + n_perms)}


ORIGIN_UNIT = "one matched graph origin in one fitted model, seed, split and phrasing"
SIGN_NULL = "Conditional on the discordant pairs, their signs are independent fair coin flips under the null."
POOLED_REFERENCE = (
    "Legacy independent-row reference only. Repeated observations of the shared graph "
    "violate the sampling design of this calculation. Exclude this p-value from inference."
)


def _binary_rates(k_treat: int, k_ctrl: int, n: int) -> dict[str, Any]:
    if (any(type(v) is not int for v in (k_treat, k_ctrl, n)) or n <= 0
            or not (0 <= k_treat <= n and 0 <= k_ctrl <= n)):
        raise ValueError("Invalid binary endpoint counts")
    return {
        "n": n, "k_treatment": k_treat, "k_control": k_ctrl,
        "pct_treatment": round(100 * k_treat / n, 2),
        "pct_control": round(100 * k_ctrl / n, 2),
        "difference_pp": round(100 * (k_treat - k_ctrl) / n, 2),
    }


def _binary_paired_comparison(
    k_treat: int, k_ctrl: int, n: int, b_10: int | None = None,
    c_01: int | None = None, seed: int = 42, unit: str = ORIGIN_UNIT,
    reference_only: bool = False,
) -> dict[str, Any]:
    """Compute a paired test only when the discordance table is identified."""
    rates = _binary_rates(k_treat, k_ctrl, n)
    lo, hi = max(0, k_treat + k_ctrl - n), min(k_treat, k_ctrl)
    if (b_10 is None) != (c_01 is None):
        raise ValueError("Both discordance counts must be supplied together")
    if b_10 is None:
        provenance = "unidentified_from_margins"
        if lo == hi:
            b_10, c_01 = k_treat - lo, k_ctrl - lo
            provenance = "uniquely_identified_from_margins"
    else:
        if (type(b_10) is not int or type(c_01) is not int or
                not lo <= k_treat - b_10 == k_ctrl - c_01 <= hi):
            raise ValueError("Discordance counts are inconsistent with paired margins")
        provenance = "observed_matched_keys"

    paired_test = interval = None
    if b_10 is not None:
        paired_test = {
            **mcnemar_exact(b_10, c_01), "mode": "exact_conditional_binomial",
            "pairing_source": provenance, "unit": unit, "null": SIGN_NULL,
            "reference_only": reference_only,
        }
        diffs = [1.0] * b_10 + [-1.0] * c_01 + [0.0] * (n - b_10 - c_01)
        if not reference_only and len(set(diffs)) > 1:
            bca = bca_bootstrap_ci(diffs, n_resamples=10000, seed=seed)
            interval = [round(100 * bca[k], 2) for k in ("ci_low", "ci_high")]
    # The unpaired calculation is retained for consumers of the v1 schema.
    fisher_ref = fishers_exact_2x2(k_treat, n - k_treat, k_ctrl, n - k_ctrl)
    return {
        **rates, "unit": unit, "pairing_source": provenance,
        "both_success_bounds_from_margins": [lo, hi], "mcnemar": paired_test,
        "fisher": {**fisher_ref, "reference_only": True,
                   "scope": "Unpaired marginal reference. The two arms share evaluation units."},
        "interval_scope": "Marginal Wilson and paired BCa intervals assume independent sampled units.",
        "wilson_95ci_treatment_pct": [round(100*v, 2) for v in wilson_ci(k_treat, n)] if not reference_only else None,
        "wilson_95ci_control_pct": [round(100*v, 2) for v in wilson_ci(k_ctrl, n)] if not reference_only else None,
        "bca_95ci_diff_pct": interval,
    }


def _em_count(split: dict[str, Any], metric: str, expected_n: int) -> int:
    """Recover a unique integer count from an EM percentage rounded to two decimals."""
    if split["n"] != expected_n:
        raise ValueError(f"Unequal or unexpected split size for {metric}: {split['n']}")
    pct = float(split[metric])
    counts = [k for k in range(expected_n + 1) if abs(100 * k / expected_n - pct) <= 0.005000001]
    if len(counts) != 1:
        raise ValueError(f"Percentage {pct} does not identify one count in {expected_n} origins")
    return counts[0]


# ---------------------------------------------------------------------------
# (a) Breakthrough C: 2-Hop REM vs Budget-Matched NREM (5 Fixed-Entropy Runs)
# ---------------------------------------------------------------------------
def analyze_breakthrough_c_2hop(results_dir: Path) -> dict[str, Any]:
    per_run: list[dict[str, Any]] = []
    graph = None
    consolidated_sets = []
    score_groups = {field: {kind: [] for kind in ("linked", "hard_city", "code")}
                    for field in ("mean_entropy", "min_margin")}
    for fname, model, seed in REM_2HOP_FILES:
        d = json.loads((results_dir / fname).read_text(encoding="utf-8"))
        if (d["model"], d["config"]["seed"]) != (model, seed):
            raise ValueError(f"Model or seed differs from manifest for {fname}")
        rem = d["arms"]["rem_sleep_wonm"]
        nrem = d["arms"]["nrem_sleep_only"]
        rows = rem["sleep2_event"]["rem_audit"]["probe_rows"]
        run_graph = {r["q1"]: r["kind"] for r in rows}
        counts = dict(Counter(run_graph.values()))
        if len(rows) != len(run_graph) or counts != {"linked": 30, "hard_city": 25, "code": 25} or len(rows) != 80:
            raise ValueError(f"Unexpected or repeated graph origins in {fname}")
        if graph is not None and run_graph != graph:
            raise ValueError(f"Graph origin identity or kind differs across runs in {fname}")
        graph = run_graph
        linked = {q for q, kind in graph.items() if kind == "linked"}
        held = {r["q1"] for r in rows if r["heldout"]}
        if len(held) != 10 or not held <= linked or held != set(d["config"]["rem_heldout_questions"]):
            raise ValueError(f"Inconsistent held-out graph partition in {fname}")
        consolidated_sets.append(linked - held)
        rem_split, nrem_split = (arm["final"]["em_by_rem_split"]["rem_consolidated_20"] for arm in (rem, nrem))
        run = {"file": f"results/{fname}", "model": model, "seed": seed}
        for label, metric in (("direct_ac_cons20", "ac_direct_em"), ("para_ac_cons20", "ac_para_direct_em")):
            run[label] = _binary_paired_comparison(
                _em_count(rem_split, metric, 20), _em_count(nrem_split, metric, 20), 20, seed=seed
            )
        per_run.append(run)
        for row in rows:
            for field, groups in score_groups.items():
                groups[row["kind"]].append(float(row["hop2_confidence"][field]))

    def pooled_rates(runs, endpoint, legacy_fisher=False):
        comparisons = [run[endpoint] for run in runs]
        kt, kc, n = (sum(row[key] for row in comparisons) for key in ("k_treatment", "k_control", "n"))
        summary = {**_binary_rates(kt, kc, n), "unit": "origin-run exposure", "use": "descriptive"}
        if legacy_fisher:
            # The v1 table formatter requires a numeric field. Calibrate the
            # signed McNemar score b-c = kt-kc by swapping *all* arm labels on
            # the single graph together. This needs only the observed margins.
            score = kt - kc
            orbit = [score, -score]
            summary["mcnemar"] = {
                "method": "whole_graph_swap_of_signed_mcnemar_score",
                "reference_only": True, "unit": "one shared graph", "n_blocks": 1,
                "scores_under_global_arm_swap": orbit,
                "p_two_sided": sum(abs(s) >= abs(score) for s in orbit) / len(orbit),
                "scope": "Under joint arm-label exchangeability the two global swaps have identical absolute scores. One graph gives this reference zero power. Origin-level exact tests are in per_run.",
            }
            summary["fisher"] = {**fishers_exact_2x2(kt, n-kt, kc, n-kc),
                                 "reference_only": True, "scope": POOLED_REFERENCE}
        return summary

    def family_summary(model):
        runs = [run for run in per_run if run["model"] == model]
        return {"direct_ac": pooled_rates(runs, "direct_ac_cons20"),
                "para_ac": pooled_rates(runs, "para_ac_cons20")}

    def score_summary(field):
        groups = score_groups[field]
        summaries = {}
        for kind in ("hard_city", "code"):
            summaries[f"true_vs_{kind}"] = {
                **_rank_summary(groups["linked"], groups[kind]),
                "p_value_reference_only": True,
                "p_value_scope": POOLED_REFERENCE,
            }
        return summaries

    return {
        "n_runs": len(per_run),
        "shared_graph": {
            "n_origins": len(graph), "by_kind": counts,
            "probe_origin_run_rows": sum(len(group) for group in score_groups["mean_entropy"].values()),
            "consolidated_origin_run_exposures": sum(map(len, consolidated_sets)),
            "distinct_consolidated_origins_across_runs": len(set.union(*consolidated_sets)),
            "origins_consolidated_in_every_run": len(set.intersection(*consolidated_sets)),
            "identity_check": "Matched q1 and kind across all five runs. The 20/10 linked split varies by seed.",
        },
        "inference_scope": (
            "One exact McNemar test per identified endpoint within a fitted model and seed, "
            "conditional on independent fair signs among discordant origins. Direct and paraphrase "
            "share origins. The five runs reuse the same 80-item graph. Pooled totals describe "
            "repeated exposures. They provide no independent-graph or across-seed significance test."
        ),
        "per_run": per_run,
        "pooled_descriptive": {
            "direct_ac": pooled_rates(per_run, "direct_ac_cons20"),
            "para_ac": pooled_rates(per_run, "para_ac_cons20"),
        },
        "legacy_field_policy": "Use pooled_descriptive for counts and per_run for origin-level McNemar tests. Under the legacy pooled keys, mcnemar is a one-block label-swap reference and fisher is counterfactual independent-row arithmetic.",
        "pooled_n_consolidated": sum(map(len, consolidated_sets)),
        "pooled_direct_ac_rem_vs_nrem": pooled_rates(per_run, "direct_ac_cons20", legacy_fisher=True),
        "pooled_para_ac_rem_vs_nrem": pooled_rates(per_run, "para_ac_cons20", legacy_fisher=True),
        "qwen3_4b_n40": family_summary("Qwen/Qwen3-4B"),
        "smollm2_1_7b_n60": family_summary("HuggingFaceTB/SmolLM2-1.7B-Instruct"),
        "per_row_entropy_separation_400": score_summary("mean_entropy"),
        "per_row_margin_separation_400": score_summary("min_margin"),
    }


# ---------------------------------------------------------------------------
# (b) Breakthrough C++: Recursive 3-Hop REM vs Budget-Matched NREM
# ---------------------------------------------------------------------------
def analyze_breakthrough_c_plus_3hop(results_dir: Path) -> dict[str, Any]:
    fpath = results_dir / "rem_sleep_3hop_smollm2-1.7b_s42.json"
    d = json.loads(fpath.read_text(encoding="utf-8"))
    arms = d["arms"]

    def _cnt(arm: str, split: str, metric: str) -> tuple[int, int]:
        sp = arms[arm]["final"]["em_by_rem_split"][split]
        n = {"rem_consolidated_20": 20, "rem_heldout_10": 10, "all_30": 30}[split]
        return _em_count(sp, metric, n), n

    ad_rem_20, n20 = _cnt("rem_sleep_wonm", "rem_consolidated_20", "ad_direct_em")
    ad_nrem_20, _ = _cnt("nrem_sleep_only", "rem_consolidated_20", "ad_direct_em")
    ad_wake_20, _ = _cnt("v1_wonm_no_sleep", "rem_consolidated_20", "ad_direct_em")
    ad_lora_20, _ = _cnt("lora_mb8", "rem_consolidated_20", "ad_direct_em")

    adp_rem_20, _ = _cnt("rem_sleep_wonm", "rem_consolidated_20", "ad_para_direct_em")
    adp_nrem_20, _ = _cnt("nrem_sleep_only", "rem_consolidated_20", "ad_para_direct_em")

    ac_rem_20, _ = _cnt("rem_sleep_wonm", "rem_consolidated_20", "ac_direct_em")
    ac_nrem_20, _ = _cnt("nrem_sleep_only", "rem_consolidated_20", "ac_direct_em")

    ad_rem_30, n30 = _cnt("rem_sleep_wonm", "all_30", "ad_direct_em")
    ad_nrem_30, _ = _cnt("nrem_sleep_only", "all_30", "ad_direct_em")
    ad_rem_held, n10 = _cnt("rem_sleep_wonm", "rem_heldout_10", "ad_direct_em")

    # Sleep-2 (rem2_abc) and Sleep-3 (rem3_acd) exact Fisher gating discrimination & archived separation
    ra2 = arms["rem_sleep_wonm"]["sleep2_event"]["rem_audit"]
    ra3 = arms["rem_sleep_wonm"]["sleep3_event"]["rem_audit"]
    sep2 = ra2["dist_separation"]
    sep3 = ra3["dist_separation"]

    rows3 = ra3["probe_rows"]
    hp_acc = sum(1 for r in rows3 if r["kind"] == "hard_pact" and r["accepted"])
    hp_tot = sum(1 for r in rows3 if r["kind"] == "hard_pact")
    cd_acc = sum(1 for r in rows3 if r["kind"] == "code" and r["accepted"])
    cd_tot = sum(1 for r in rows3 if r["kind"] == "code")

    return {
        "file": "results/rem_sleep_3hop_smollm2-1.7b_s42.json",
        "model": d["model"],
        "seed": d["config"]["seed"],
        "inference_scope": (
            "One fitted run on a fixed graph. Within each endpoint REM and control share origins. "
            "Direct and paraphrase reuse these origins. All-30 includes the consolidated 20. "
            "Each reported p-value is per comparison, conditional on the stated null."
        ),
        "direct_ad_cons20_rem_vs_nrem": _binary_paired_comparison(ad_rem_20, ad_nrem_20, n20, seed=60),
        "direct_ad_cons20_rem_vs_wake_only": _binary_paired_comparison(ad_rem_20, ad_wake_20, n20, seed=61),
        "direct_ad_cons20_rem_vs_lora": _binary_paired_comparison(ad_rem_20, ad_lora_20, n20, seed=62),
        "para_ad_cons20_rem_vs_nrem": _binary_paired_comparison(adp_rem_20, adp_nrem_20, n20, seed=63),
        "direct_ac_cons20_rem_vs_nrem": _binary_paired_comparison(ac_rem_20, ac_nrem_20, n20, seed=64),
        "direct_ad_all30_rem_vs_nrem": _binary_paired_comparison(ad_rem_30, ad_nrem_30, n30, seed=65),
        "direct_ad_consolidated_vs_heldout_within_rem": fishers_exact_2x2(
            ad_rem_20, n20 - ad_rem_20, ad_rem_held, n10 - ad_rem_held
        ),
        "sleep2_rem2_abc_gating": {
            "fisher_linked_vs_all_unlinked": fishers_exact_2x2(
                int(ra2["n_true_chains_accepted"]),
                int(ra2["n_linked_probed"]) - int(ra2["n_true_chains_accepted"]),
                int(ra2["n_false_chains_accepted"]),
                int(ra2["n_unlinked_probed"]) - int(ra2["n_false_chains_accepted"]),
            ),
            "entropy_true_mean": float(sep2["true_chains"]["mean_entropy"]),
            "entropy_hard_city_mean": float(sep2["hard_city_distractors"]["mean_entropy"]),
            "entropy_code_mean": float(sep2["code_distractors"]["mean_entropy"]),
            "entropy_ratio_hard_city_over_true": round(
                float(sep2["hard_city_distractors"]["mean_entropy"]) / float(sep2["true_chains"]["mean_entropy"]), 2
            ),
            "entropy_ratio_code_over_true": round(
                float(sep2["code_distractors"]["mean_entropy"]) / float(sep2["true_chains"]["mean_entropy"]), 2
            ),
        },
        "sleep3_rem3_acd_gating": {
            "fisher_cons_linked_vs_all_unlinked": fishers_exact_2x2(
                int(ra3["n_consolidated_true_accepted"]),
                int(ra3["n_consolidated_linked_probed"]) - int(ra3["n_consolidated_true_accepted"]),
                int(ra3["n_false_chains_accepted"]),
                int(ra3["n_unlinked_probed"]) - int(ra3["n_false_chains_accepted"]),
            ),
            "fisher_cons_linked_vs_hard_pact": fishers_exact_2x2(
                int(ra3["n_consolidated_true_accepted"]),
                int(ra3["n_consolidated_linked_probed"]) - int(ra3["n_consolidated_true_accepted"]),
                hp_acc,
                hp_tot - hp_acc,
            ),
            "fisher_cons_linked_vs_code": fishers_exact_2x2(
                int(ra3["n_consolidated_true_accepted"]),
                int(ra3["n_consolidated_linked_probed"]) - int(ra3["n_consolidated_true_accepted"]),
                cd_acc,
                cd_tot - cd_acc,
            ),
            "entropy_true_cons_mean": float(sep3["true_consolidated_chains"]["mean_entropy"]),
            "entropy_hard_pact_mean": float(sep3["hard_pact_distractors"]["mean_entropy"]),
            "entropy_hard_city_mean": float(sep3["hard_city_distractors"]["mean_entropy"]),
            "entropy_code_mean": float(sep3["code_distractors"]["mean_entropy"]),
            "entropy_ratio_hard_pact_over_true": round(
                float(sep3["hard_pact_distractors"]["mean_entropy"]) / float(sep3["true_consolidated_chains"]["mean_entropy"]), 2
            ),
            "entropy_ratio_hard_city_over_true": round(
                float(sep3["hard_city_distractors"]["mean_entropy"]) / float(sep3["true_consolidated_chains"]["mean_entropy"]), 2
            ),
            "entropy_ratio_code_over_true": round(
                float(sep3["code_distractors"]["mean_entropy"]) / float(sep3["true_consolidated_chains"]["mean_entropy"]), 2
            ),
        },
        "kl_vs_lora_reduction_ratio": round(
            float(arms["lora_mb8"]["final"]["wt_kl"]) / float(arms["rem_sleep_wonm"]["final"]["wt_kl"]), 3
        ),
    }


# ---------------------------------------------------------------------------
# (c) Breakthrough D: Schema-Sleep Code v3.1 vs NREM & Wake-Only (24 Tasks)
# ---------------------------------------------------------------------------
def _extract_code_tasks(run_obj: dict[str, Any]) -> list[dict[str, Any]]:
    p1 = run_obj["phase1_v1"]
    p2 = run_obj["phase2_v2"]
    out: list[dict[str, Any]] = []
    for stage, rows in (
        ("p1_v1", p1["v1_unseen_details"]),
        ("p2_mig", p2["v2_migration_details"]),
        ("p2_sib", p2["sibling_details"]),
    ):
        for r in rows:
            out.append({
                "key": f"{stage}:{r['repo']}",
                "passed": bool(r["passed"]),
                "import_recall_pct": float(r["import_recall_pct"]),
                "symbol_recall_pct": float(r["symbol_recall_pct"]),
            })
    return out


def _compare_code_arms(
    treat_tasks: list[dict[str, Any]],
    ctrl_tasks: list[dict[str, Any]],
    seed: int, *, pooled: bool = False,
) -> dict[str, Any]:
    treat_tasks = sorted(treat_tasks, key=lambda r: r["key"])
    ctrl_tasks = sorted(ctrl_tasks, key=lambda r: r["key"])
    keys = [t["key"] for t in treat_tasks]
    if len(keys) != len(set(keys)) or keys != [c["key"] for c in ctrl_tasks]:
        raise ValueError("Coding arms must have unique, identical task keys")
    n = len(treat_tasks)
    k_t = sum(1 for t in treat_tasks if t["passed"])
    k_c = sum(1 for c in ctrl_tasks if c["passed"])
    b_10 = sum(1 for t, c in zip(treat_tasks, ctrl_tasks) if t["passed"] and not c["passed"])
    c_01 = sum(1 for t, c in zip(treat_tasks, ctrl_tasks) if not t["passed"] and c["passed"])

    imp_diffs = [t["import_recall_pct"] - c["import_recall_pct"] for t, c in zip(treat_tasks, ctrl_tasks)]
    sym_diffs = [t["symbol_recall_pct"] - c["symbol_recall_pct"] for t, c in zip(treat_tasks, ctrl_tasks)]
    return {
        "unseen_pytest_pass": _binary_paired_comparison(
            k_t, k_c, n, b_10=b_10, c_01=c_01, seed=seed,
            unit="model by repository-stage task" if pooled else "repository-stage task within one fitted model",
            reference_only=pooled,
        ),
        "import_recall_mean_treat": round(statistics.fmean(t["import_recall_pct"] for t in treat_tasks), 2),
        "import_recall_mean_ctrl": round(statistics.fmean(c["import_recall_pct"] for c in ctrl_tasks), 2),
        "import_recall_paired": paired_permutation_and_wilcoxon(imp_diffs, n_perms=10000, seed=seed + 1),
        "symbol_recall_mean_treat": round(statistics.fmean(t["symbol_recall_pct"] for t in treat_tasks), 2),
        "symbol_recall_mean_ctrl": round(statistics.fmean(c["symbol_recall_pct"] for c in ctrl_tasks), 2),
        "symbol_recall_paired": paired_permutation_and_wilcoxon(sym_diffs, n_perms=10000, seed=seed + 2),
    }


def analyze_breakthrough_d_code_v31(results_dir: Path) -> dict[str, Any]:
    files = (
        ("qwen3_4b_linux", "repo_sleep_v3_1_qwen_qwen3-4b_linux.json"),
        ("smollm2_1_7b", "repo_sleep_v3_1_smollm2-1.7b.json"),
    )
    pooled: dict[str, list[dict[str, Any]]] = {"schema_sleep_code": [], "nrem_sleep_code": [], "wake_only_wonm": []}
    per_model: dict[str, Any] = {}

    for idx_m, (label, fname) in enumerate(files):
        d = json.loads((results_dir / fname).read_text(encoding="utf-8"))
        by_name = {r["name"]: _extract_code_tasks(r) for r in d["runs"]}
        for arm in pooled:
            pooled[arm].extend(
                [{**row, "key": f"{label}:{row['key']}"} for row in by_name[arm]]
            )
        per_model[label] = {
            "file": f"results/{fname}",
            "model": d["model"],
            "schema_vs_nrem": _compare_code_arms(by_name["schema_sleep_code"], by_name["nrem_sleep_code"], seed=70 + 10 * idx_m),
            "schema_vs_wake_only": _compare_code_arms(by_name["schema_sleep_code"], by_name["wake_only_wonm"], seed=75 + 10 * idx_m),
        }

    return {
        "scope": "The 12 repository-stage tasks reuse six repositories. Per-model tests assume independent task signs.",
        "pooled_24_tasks": {
            "scope": "Two models evaluated the same tasks. All pooled tests and intervals are row-independence references only.",
            "schema_vs_nrem": _compare_code_arms(pooled["schema_sleep_code"], pooled["nrem_sleep_code"], seed=90, pooled=True),
            "schema_vs_wake_only": _compare_code_arms(pooled["schema_sleep_code"], pooled["wake_only_wonm"], seed=95, pooled=True),
        },
        "per_model": per_model,
    }


# ---------------------------------------------------------------------------
# (d) Breakthrough B: Zero-Buffer Contrastive vs Naive Free & Ortho vs Upper
# ---------------------------------------------------------------------------
def _zerobuf_family_stats(fpath: Path, seed: int) -> dict[str, Any]:
    d = json.loads(fpath.read_text(encoding="utf-8"))
    trajs = d["trajectories"]
    naive_c2 = trajs["sleep_naive_free"]["sleep_events"][-1]["recovery_telemetry"]
    contr_c2 = trajs["sleep_zerobuf_contrastive"]["sleep_events"][-1]["recovery_telemetry"]
    ortho_c2 = trajs["sleep_ortho_zerobuf_contrastive"]["sleep_events"][-1]["recovery_telemetry"]

    def _counts(rt: dict[str, Any], pct_key: str, n_key: str) -> tuple[int, int]:
        n = int(rt[n_key])
        k = int(round(float(rt[pct_key]) * n / 100.0))
        return k, n

    c_all40_k, c_all40_n = _counts(contr_c2, "all_pct_jaccard_ge_040", "n_scored")
    n_all40_k, n_all40_n = _counts(naive_c2, "all_pct_jaccard_ge_040", "n_scored")
    c_kept40_k, c_kept40_n = _counts(contr_c2, "kept_pct_jaccard_ge_040", "n_kept")
    n_kept40_k, n_kept40_n = _counts(naive_c2, "kept_pct_jaccard_ge_040", "n_kept")
    o_all40_k, o_all40_n = _counts(ortho_c2, "all_pct_jaccard_ge_040", "n_scored")

    kl_naive = float(trajs["sleep_naive_free"]["points"][-1]["wt_kl"])
    kl_contr = float(trajs["sleep_zerobuf_contrastive"]["points"][-1]["wt_kl"])
    kl_ortho = float(trajs["sleep_ortho_zerobuf_contrastive"]["points"][-1]["wt_kl"])
    kl_upper = float(trajs["sleep_prompted_upper"]["points"][-1]["wt_kl"])

    return {
        "file": f"results/{fpath.name}",
        "model": d["model"],
        "stored_prompt_bytes_zerobuf": int(trajs["sleep_ortho_zerobuf_contrastive"]["stored_prompt_bytes"]),
        "stored_prompt_bytes_upper": int(trajs["sleep_prompted_upper"]["stored_prompt_bytes"]),
        "cycle2_all_j40_contrastive_vs_naive": fishers_exact_2x2(
            c_all40_k, c_all40_n - c_all40_k, n_all40_k, n_all40_n - n_all40_k
        ),
        "cycle2_kept_j40_contrastive_vs_naive": fishers_exact_2x2(
            c_kept40_k, c_kept40_n - c_kept40_k, n_kept40_k, n_kept40_n - n_kept40_k
        ),
        "cycle2_all_j40_ortho_zb_vs_naive": fishers_exact_2x2(
            o_all40_k, o_all40_n - o_all40_k, n_all40_k, n_all40_n - n_all40_k
        ),
        "wilson_95ci_contrastive_all_j40_pct": [round(100.0 * v, 2) for v in wilson_ci(c_all40_k, c_all40_n)],
        "wilson_95ci_naive_all_j40_pct": [round(100.0 * v, 2) for v in wilson_ci(n_all40_k, n_all40_n)],
        "kl_summary": {
            "naive_kl": kl_naive,
            "contrastive_kl": kl_contr,
            "ortho_zerobuf_kl": kl_ortho,
            "prompted_upper_kl": kl_upper,
            "ortho_zb_vs_upper_kl_ratio": round(kl_upper / max(1e-12, kl_ortho), 3),
            "ortho_zb_vs_naive_kl_ratio": round(kl_naive / max(1e-12, kl_ortho), 3),
        },
        "_raw_counts": {
            "c_all40": (c_all40_k, c_all40_n),
            "n_all40": (n_all40_k, n_all40_n),
            "c_kept40": (c_kept40_k, c_kept40_n),
            "n_kept40": (n_kept40_k, n_kept40_n),
        },
    }


def analyze_breakthrough_b_zerobuf(results_dir: Path) -> dict[str, Any]:
    q = _zerobuf_family_stats(results_dir / "zerobuf_ortho_qwen3-4b_n600.json", seed=100)
    s = _zerobuf_family_stats(results_dir / "zerobuf_sleep_smollm2-1.7b_n900_w300.json", seed=101)

    qc_k, qc_n = q.pop("_raw_counts")["c_all40"]
    # Re-fetch cleanly via tables
    q_tab_all = q["cycle2_all_j40_contrastive_vs_naive"]["table"]
    s_tab_all = s["cycle2_all_j40_contrastive_vs_naive"]["table"]
    q_tab_kept = q["cycle2_kept_j40_contrastive_vs_naive"]["table"]
    s_tab_kept = s["cycle2_kept_j40_contrastive_vs_naive"]["table"]
    s.pop("_raw_counts")

    pooled_all = fishers_exact_2x2(
        q_tab_all[0][0] + s_tab_all[0][0],
        q_tab_all[0][1] + s_tab_all[0][1],
        q_tab_all[1][0] + s_tab_all[1][0],
        q_tab_all[1][1] + s_tab_all[1][1],
    )
    pooled_kept = fishers_exact_2x2(
        q_tab_kept[0][0] + s_tab_kept[0][0],
        q_tab_kept[0][1] + s_tab_kept[0][1],
        q_tab_kept[1][0] + s_tab_kept[1][0],
        q_tab_kept[1][1] + s_tab_kept[1][1],
    )
    return {
        "scope": "Pooled Fisher values assume independent dream rows. Shared model states and repeated dreams limit them to row-level references.",
        "pooled_cycle2_all_j40_contrastive_vs_naive": pooled_all,
        "pooled_cycle2_kept_j40_contrastive_vs_naive": pooled_kept,
        "qwen3_4b_n600": q,
        "smollm2_1_7b_n900": s,
    }


# ---------------------------------------------------------------------------
# (e) Breakthrough A: Ortho-Sleep vs Unprojected & Rollover (All 30 Cycles!)
# ---------------------------------------------------------------------------
def analyze_breakthrough_a_ortho(results_dir: Path) -> dict[str, Any]:
    def _kls(fname: str, arm: str) -> dict[int, float]:
        d = json.loads((results_dir / fname).read_text(encoding="utf-8"))
        points = d["trajectories"][arm]["points"]
        by_horizon = {p["n_seen"]: float(p["wt_kl"]) for p in points}
        if len(by_horizon) != len(points):
            raise ValueError(f"Duplicate checkpoint in {fname}, {arm}")
        return by_horizon

    q5_o = _kls("wonm_ortho_sleep_v2_qwen_qwen3-4b_n5000_kl5.json", "v2_ortho_sleep_kl")
    q5_u = _kls("wonm_sleep_v2_qwen_qwen3-4b_n5000_kl5.json", "v2_sleep_svd_kl")
    q5_v1 = _kls("wonm_sleep_v2_qwen_qwen3-4b_n5000_kl5.json", "v1_soft_rollover")

    s3_o = _kls("ortho_sleep_smollm2-1.7b_n3000.json", "v2_ortho_sleep_kl")
    s3_u = _kls("wonm_sleep_v2_smollm2-1.7b_n3000_w300_kl10_slr3e-4.json", "v2_sleep_svd_kl")
    s3_v1 = _kls("wonm_sleep_v2_smollm2-1.7b_n3000_w300_kl10_slr3e-4.json", "v1_soft_rollover")

    s5_o = _kls("ortho_sleep_smollm2-1.7b_n5000_head2head.json", "v2_ortho_sleep_kl")
    s5_v1 = _kls("ortho_sleep_smollm2-1.7b_n5000_head2head.json", "v1_soft_rollover")

    def _kl_red(base: dict[int, float], ortho: dict[int, float]) -> list[float]:
        if base.keys() != ortho.keys():
            raise ValueError("KL comparison requires matched exposure checkpoints")
        return [base[h] - ortho[h] for h in sorted(base)]

    d_q5_u = _kl_red(q5_u, q5_o)
    d_s3_u = _kl_red(s3_u, s3_o)
    d_q5_v1 = _kl_red(q5_v1, q5_o)
    d_s3_v1 = _kl_red(s3_v1, s3_o)
    d_s5_v1 = _kl_red(s5_v1, s5_o)

    # Pooled 20 cycles vs unprojected SVD+KL, and pooled 30 cycles vs v1_soft_rollover
    pooled_20_unproj = d_q5_u + d_s3_u
    pooled_30_v1soft = d_q5_v1 + d_s3_v1 + d_s5_v1

    return {
        "scope": "Checkpoint pairs within a trajectory are sequential. All sign tests, permutations and intervals here are independent-checkpoint reference calculations only.",
        "pooled_20_cycles_vs_unprojected_svd_kl": paired_permutation_and_wilcoxon(pooled_20_unproj, n_perms=10000, seed=110),
        "pooled_30_cycles_vs_v1_soft_rollover": paired_permutation_and_wilcoxon(pooled_30_v1soft, n_perms=10000, seed=111),
        "per_benchmark": {
            "qwen3_4b_n5000_vs_unprojected": paired_permutation_and_wilcoxon(d_q5_u, n_perms=10000, seed=112),
            "qwen3_4b_n5000_vs_v1_soft": paired_permutation_and_wilcoxon(d_q5_v1, n_perms=10000, seed=113),
            "smollm2_1_7b_n3000_vs_unprojected": paired_permutation_and_wilcoxon(d_s3_u, n_perms=10000, seed=114),
            "smollm2_1_7b_n3000_vs_v1_soft": paired_permutation_and_wilcoxon(d_s3_v1, n_perms=10000, seed=115),
            "smollm2_1_7b_n5000_vs_v1_soft": paired_permutation_and_wilcoxon(d_s5_v1, n_perms=10000, seed=116),
        },
    }


def build_statistical_audit(results_dir: Path) -> dict[str, Any]:
    return {
        "version": "statistical_significance_audit_v2",
        "model": "multi_model_archived_gpu_audit",
        "multiplicity": "All p-values are per endpoint and comparison, without multiplicity adjustment.",
        "mcnemar_method_reference": "https://www.statsmodels.org/stable/generated/statsmodels.stats.contingency_tables.mcnemar.html",
        "n_bootstrap_resamples": 10000,
        "n_permutations": 10000,
        "breakthrough_c_2hop_rem": analyze_breakthrough_c_2hop(results_dir),
        "breakthrough_c_plus_3hop_rem": analyze_breakthrough_c_plus_3hop(results_dir),
        "breakthrough_d_code_schema_v31": analyze_breakthrough_d_code_v31(results_dir),
        "breakthrough_b_zerobuf_contrastive": analyze_breakthrough_b_zerobuf(results_dir),
        "breakthrough_a_ortho_sleep_30cycles": analyze_breakthrough_a_ortho(results_dir),
    }


def _load_optional_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _auto_pickup_n10k_horizon(results_dir: Path) -> dict[str, Any]:
    """Auto-pickup N=10,000 Qwen3-4B horizon analysis once live JSON lands."""
    derived = _load_optional_json(results_dir / "n10k_horizon_analysis.json")
    if derived is not None:
        return {"status": "complete", "source": "results/n10k_horizon_analysis.json", "analysis": derived}
    for cand_name in ("wonm_ortho_sleep_v2_qwen_qwen3-4b_n10000_tuned.json", "ortho_sleep_qwen3-4b_n10000_tuned.json"):
        raw = _load_optional_json(results_dir / cand_name)
        if raw is not None:
            if str(SCRIPT_DIR) not in sys.path:
                sys.path.insert(0, str(SCRIPT_DIR))
            import analyze_n10k_horizon as an10k

            return {
                "status": "complete",
                "source": f"results/{cand_name}",
                "analysis": an10k.analyze_horizon_payload(raw, f"results/{cand_name}", n_boot=2000, seed=42),
            }
    return {
        "status": "pending",
        "expected_files": [
            "results/wonm_ortho_sleep_v2_qwen_qwen3-4b_n10000_tuned.json",
            "results/ortho_sleep_qwen3-4b_n10000_tuned.json",
        ],
    }


def _auto_pickup_gemma4_ortho(results_dir: Path) -> dict[str, Any]:
    """Auto-pickup Spark Wave 4B Gemma-4-26B Chat-Ortho MoE analysis once live JSON lands."""
    derived = _load_optional_json(results_dir / "gemma4_ortho_analysis.json")
    if derived is not None:
        return {"status": "complete", "source": "results/gemma4_ortho_analysis.json", "analysis": derived}
    raw = _load_optional_json(results_dir / "wonm_sleep_moe_v2_gemma4-26b-a4b_n500_chat_ortho.json")
    if raw is not None:
        if str(SCRIPT_DIR) not in sys.path:
            sys.path.insert(0, str(SCRIPT_DIR))
        import analyze_gemma4_ortho as ago

        ck = _load_optional_json(results_dir / "wonm_sleep_moe_v2_gemma4-26b-a4b_n500_chat_kl.json")
        rs = _load_optional_json(results_dir / "wonm_sleep_moe_v2_gemma4-26b-a4b_n500_stress.json")
        return {
            "status": "complete",
            "source": "results/wonm_sleep_moe_v2_gemma4-26b-a4b_n500_chat_ortho.json",
            "analysis": ago.analyze_gemma4_ortho(
                raw,
                ck,
                rs,
                ortho_source="results/wonm_sleep_moe_v2_gemma4-26b-a4b_n500_chat_ortho.json",
            ),
        }
    return {
        "status": "pending",
        "expected_file": "results/wonm_sleep_moe_v2_gemma4-26b-a4b_n500_chat_ortho.json",
    }


def _summarize_mechanistic_causal(results_dir: Path) -> dict[str, Any]:
    mech = _load_optional_json(results_dir / "mechanistic_audit_smollm2-1.7b.json")
    ctrl = _load_optional_json(results_dir / "mechanistic_audit_smollm2-1.7b_v2_controls.json")
    if ctrl is None:
        return {"status": "pending", "expected_file": "results/mechanistic_audit_smollm2-1.7b_v2_controls.json"}

    ortho_projs = ctrl["weight_geometry"]["arms"]["ortho"]["projections"]
    unproj_projs = (mech or ctrl)["weight_geometry"]["arms"]["unprojected"]["projections"]
    intended_ortho_deg = round(statistics.mean(min(p["adapter"]["principal_angles_deg"]) for p in ortho_projs), 2)
    intended_unproj_deg = round(statistics.mean(min(p["adapter"]["principal_angles_deg"]) for p in unproj_projs), 2)
    stored_l32_deg = round(
        statistics.mean(
            math.degrees(math.acos(min(1.0, max(p["stored"]["leading_principal_cosines"]))))
            for p in ortho_projs
        ),
        2,
    )
    stored_full_deg = round(statistics.mean(min(p["stored"]["principal_angles_deg"]) for p in ortho_projs), 2)
    stored_ortho_frac = statistics.mean(p["stored"]["bg_energy_fraction"] for p in ortho_projs)
    stored_unproj_frac = statistics.mean(p["stored"]["bg_energy_fraction"] for p in unproj_projs)

    m_patch = ctrl["rem"]["causal_mlp_patching"]
    nm = m_patch["norm_matching"]
    iv = m_patch["interventions"]
    late_cons = iv["late"]["by_split"]["consolidated"]
    ctrl_sw_cons = iv["norm_matched_same_width"]["by_split"]["consolidated"]
    ctrl_nl_cons = iv["norm_matched_nonlate"]["by_split"]["consolidated"]

    cons_idx = [i for i, p in enumerate(ctrl["rem"]["probes"]) if not p.get("held_out_of_rem")]
    late_pp = {r["probe_index"]: bool(r["direct_em"]) for r in iv["late"]["per_probe"]}
    sw_pp = {r["probe_index"]: bool(r["direct_em"]) for r in iv["norm_matched_same_width"]["per_probe"]}
    nl_pp = {r["probe_index"]: bool(r["direct_em"]) for r in iv["norm_matched_nonlate"]["per_probe"]}
    sw_only = sum(1 for i in cons_idx if sw_pp[i] and not late_pp[i])
    late_only_sw = sum(1 for i in cons_idx if late_pp[i] and not sw_pp[i])
    nl_only = sum(1 for i in cons_idx if nl_pp[i] and not late_pp[i])
    late_only_nl = sum(1 for i in cons_idx if late_pp[i] and not nl_pp[i])
    mc_sw = mcnemar_exact(sw_only, late_only_sw)
    mc_nl = mcnemar_exact(nl_only, late_only_nl)

    # Full 3-seed (s42, s123, s777) norm-matched causal MLP patching aggregation
    seed_files: tuple[tuple[int, str], ...] = (
        (42, "mechanistic_audit_smollm2-1.7b_v2_controls.json"),
        (123, "mechanistic_audit_smollm2-1.7b_v2_controls_s123.json"),
        (777, "mechanistic_audit_smollm2-1.7b_v2_controls_s777.json"),
    )
    per_seed_mech: dict[str, Any] = {}
    em_deltas: dict[str, list[float]] = {
        "late": [],
        "norm_matched_nonlate": [],
        "norm_matched_same_width": [],
    }
    c_drops: dict[str, list[float]] = {
        "late": [],
        "norm_matched_nonlate": [],
        "norm_matched_same_width": [],
    }
    intact_total = 0
    late_broken_total = 0
    nl_net_lost_total = 0
    sw_net_lost_total = 0
    nl_vs_late_b = nl_vs_late_c = 0
    sw_vs_late_b = sw_vs_late_c = 0
    origin_diffs_nl: dict[str, int] = {}
    origin_diffs_sw: dict[str, int] = {}
    all_mlp_matches_all = True
    n_total_probes_all = 0
    loaded_seeds: list[int] = []

    for seed, fname in seed_files:
        sd_obj = ctrl if seed == 42 else _load_optional_json(results_dir / fname)
        if sd_obj is None:
            continue
        loaded_seeds.append(seed)
        s_probes = sd_obj["rem"]["probes"]
        n_total_probes_all += len(s_probes)
        all_mlp_matches_all = all_mlp_matches_all and bool(sd_obj["rem"].get("all_mlp_replacement_matches_nrem"))
        s_cons = [i for i, p in enumerate(s_probes) if not p.get("held_out_of_rem")]
        s_mp = sd_obj["rem"]["causal_mlp_patching"]
        s_iv = s_mp["interventions"]
        s_nm = s_mp["norm_matching"]

        base_map = {r["probe_index"]: bool(r["intact_direct_em"]) for r in s_iv["late"]["per_probe"]}
        l_map = {r["probe_index"]: bool(r["direct_em"]) for r in s_iv["late"]["per_probe"]}
        n_map = {r["probe_index"]: bool(r["direct_em"]) for r in s_iv["norm_matched_nonlate"]["per_probe"]}
        w_map = {r["probe_index"]: bool(r["direct_em"]) for r in s_iv["norm_matched_same_width"]["per_probe"]}

        n_c = len(s_cons)
        b_hits = sum(1 for i in s_cons if base_map[i])
        l_hits = sum(1 for i in s_cons if l_map[i])
        n_hits = sum(1 for i in s_cons if n_map[i])
        w_hits = sum(1 for i in s_cons if w_map[i])

        intact_total += b_hits
        late_broken_total += (b_hits - l_hits)
        nl_net_lost_total += (b_hits - n_hits)
        sw_net_lost_total += (b_hits - w_hits)

        em_deltas["late"].append(100.0 * (l_hits - b_hits) / max(1, n_c))
        em_deltas["norm_matched_nonlate"].append(100.0 * (n_hits - b_hits) / max(1, n_c))
        em_deltas["norm_matched_same_width"].append(100.0 * (w_hits - b_hits) / max(1, n_c))
        for k_arm in c_drops:
            c_drops[k_arm].append(float(s_iv[k_arm]["by_split"]["consolidated"]["mean_C_drop"]))

        b_nl = sum(1 for i in s_cons if n_map[i] and not l_map[i])
        c_nl = sum(1 for i in s_cons if l_map[i] and not n_map[i])
        b_sw = sum(1 for i in s_cons if w_map[i] and not l_map[i])
        c_sw = sum(1 for i in s_cons if l_map[i] and not w_map[i])
        nl_vs_late_b += b_nl
        nl_vs_late_c += c_nl
        sw_vs_late_b += b_sw
        sw_vs_late_c += c_sw

        for i in s_cons:
            oid = str(s_probes[i].get("org", i))
            origin_diffs_nl[oid] = origin_diffs_nl.get(oid, 0) + (int(n_map[i]) - int(l_map[i]))
            origin_diffs_sw[oid] = origin_diffs_sw.get(oid, 0) + (int(w_map[i]) - int(l_map[i]))

        per_seed_mech[f"s{seed}"] = {
            "source": f"results/{fname}",
            "n_consolidated": n_c,
            "intact_em_correct": b_hits,
            "late_em_correct": l_hits,
            "norm_matched_nonlate_em_correct": n_hits,
            "norm_matched_same_width_em_correct": w_hits,
            "late_em_delta_pp": round(100.0 * (l_hits - b_hits) / max(1, n_c), 2),
            "norm_matched_nonlate_em_delta_pp": round(100.0 * (n_hits - b_hits) / max(1, n_c), 2),
            "norm_matched_same_width_em_delta_pp": round(100.0 * (w_hits - b_hits) / max(1, n_c), 2),
            "late_frobenius_norm": round(float(s_nm["late_frobenius_norm"]), 4),
            "nonlate_relative_norm_gap": s_nm["controls"]["norm_matched_nonlate"]["relative_norm_gap"],
            "same_width_relative_norm_gap": s_nm["controls"]["norm_matched_same_width"]["relative_norm_gap"],
            "paired_mcnemar_nonlate_vs_late": mcnemar_exact(b_nl, c_nl),
            "paired_mcnemar_same_width_vs_late": mcnemar_exact(b_sw, c_sw),
        }

    def _ms_stat(vals: list[float], ndigits: int = 2) -> dict[str, Any]:
        return {
            "mean": round(statistics.mean(vals), ndigits) if vals else 0.0,
            "sd": round(statistics.stdev(vals), ndigits) if len(vals) >= 2 else 0.0,
            "per_seed": [round(v, ndigits) for v in vals],
        }

    nz_nl = [v for v in origin_diffs_nl.values() if v != 0]
    nz_sw = [v for v in origin_diffs_sw.values() if v != 0]
    pos_nl = sum(1 for v in nz_nl if v > 0)
    pos_sw = sum(1 for v in nz_sw if v > 0)
    p_cluster_nl = binomial_exact_two_sided(pos_nl, len(nz_nl), 0.5) if nz_nl else 1.0
    p_cluster_sw = binomial_exact_two_sided(pos_sw, len(nz_sw), 0.5) if nz_sw else 1.0

    multiseed_3seed = {
        "n_seeds": len(loaded_seeds),
        "seeds": loaded_seeds,
        "is_complete_3seed": set(loaded_seeds) == {42, 123, 777},
        "per_seed": per_seed_mech,
        "pooled_60_rows": {
            "n_consolidated_rows": sum(v["n_consolidated"] for v in per_seed_mech.values()),
            "intact_em_correct": intact_total,
            "late_broken_of_intact": late_broken_total,
            "nonlate_net_lost_of_intact": nl_net_lost_total,
            "same_width_net_lost_of_intact": sw_net_lost_total,
            "causal_concentration_ratio_vs_same_width": round(
                late_broken_total / max(1, sw_net_lost_total), 2
            ),
            "em_delta_pp_mean_sd": {k: _ms_stat(v, 2) for k, v in em_deltas.items()},
            "mean_c_drop_nats_mean_sd": {k: _ms_stat(v, 4) for k, v in c_drops.items()},
            "pooled_mcnemar_nonlate_vs_late_reference": mcnemar_exact(nl_vs_late_b, nl_vs_late_c),
            "pooled_mcnemar_same_width_vs_late_reference": mcnemar_exact(sw_vs_late_b, sw_vs_late_c),
            "origin_cluster_sign_flip_sensitivity": {
                "n_distinct_consolidated_origins": len(origin_diffs_nl),
                "nonlate_vs_late_nonzero_origins": len(nz_nl),
                "nonlate_vs_late_favoring_control": pos_nl,
                "nonlate_vs_late_p_two_sided": p_cluster_nl,
                "same_width_vs_late_nonzero_origins": len(nz_sw),
                "same_width_vs_late_favoring_control": pos_sw,
                "same_width_vs_late_p_two_sided": p_cluster_sw,
            },
            "all_mlp_replacement_matches_nrem_all_seeds": all_mlp_matches_all,
            "n_total_seed_origin_probes_verified": n_total_probes_all,
        },
    }

    return {
        "status": "complete",
        "source": "results/mechanistic_audit_smollm2-1.7b_v2_controls.json",
        "model": ctrl.get("model", "HuggingFaceTB/SmolLM2-1.7B-Instruct"),
        "weight_geometry": {
            "intended_ortho_angle_deg": intended_ortho_deg,
            "intended_unproj_angle_deg": intended_unproj_deg,
            "stored_leading32_angle_deg": stored_l32_deg,
            "stored_full_effective_rank_angle_deg": stored_full_deg,
            "stored_ortho_bg_energy_pct": round(stored_ortho_frac * 100.0, 4),
            "stored_unproj_bg_energy_pct": round(stored_unproj_frac * 100.0, 4),
            "stored_bg_energy_ratio_unproj_over_ortho": round(stored_unproj_frac / max(1e-12, stored_ortho_frac), 2),
        },
        "norm_matched_causal_mlp_patching": {
            "late_frobenius_norm": round(float(nm["late_frobenius_norm"]), 4),
            "same_width_relative_norm_gap": nm["controls"]["norm_matched_same_width"]["relative_norm_gap"],
            "nonlate_10l_relative_norm_gap": nm["controls"]["norm_matched_nonlate"]["relative_norm_gap"],
            "late_em_pct": round(late_cons["patched_em_fraction"] * 100.0, 2),
            "late_em_correct": int(late_cons["patched_em_correct"]),
            "n_consolidated": int(late_cons["count"]),
            "norm_matched_same_width_em_pct": round(ctrl_sw_cons["patched_em_fraction"] * 100.0, 2),
            "norm_matched_nonlate_em_pct": round(ctrl_nl_cons["patched_em_fraction"] * 100.0, 2),
            "lost_answer_ratio_late_over_control": round(
                late_cons["em_drop_fraction"] / max(1e-12, ctrl_sw_cons["em_drop_fraction"]), 2
            ),
            "c_drop_ratio_late_over_same_width": round(
                late_cons["mean_C_drop"] / max(1e-12, ctrl_sw_cons["mean_C_drop"]), 2
            ),
            "paired_mcnemar_late_vs_same_width": mc_sw,
            "paired_mcnemar_late_vs_nonlate_10l": mc_nl,
            "all_mlp_replacement_matches_nrem": bool(ctrl["rem"]["all_mlp_replacement_matches_nrem"]),
        },
        "multiseed_3seed": multiseed_3seed,
    }


def _summarize_theorem6_replay(results_dir: Path) -> dict[str, Any]:
    """Fixed-proposal Theorem 6 minimum-margin ablation across s123 and s777 (700 candidates)."""
    out_seeds: dict[str, Any] = {}
    for seed in (123, 777):
        d = _load_optional_json(results_dir / f"rem_sleep_natural_5schema_smollm2-1.7b_s{seed}.json")
        if d is None:
            continue
        rows = d["arms"]["rem_sleep_wonm"]["sleep_events"][1]["rem_audit"]["probe_rows"]
        # Recompute exact with-margin vs without-margin counts on the 70 saved probes
        with_acc = with_joint = no_margin_acc = no_margin_joint = 0
        for r in rows:
            ws = r["winner_schema"]
            wc = r["candidate_scores"][ws]
            is_linked = r.get("kind") == "linked"
            # Determine joint exact match from gold aliases
            b_norm = str(r["hop1_confidence"]["text"]).strip().lower()
            c_norm = str(wc["text"]).strip().lower()
            b_ok = any(b_norm == str(a).strip().lower() for a in r.get("gold_bridge_aliases", []))
            c_ok = any(c_norm == str(a).strip().lower() for a in r.get("gold_target_aliases", []))
            joint_ok = is_linked and (ws == r.get("gold_schema")) and b_ok and c_ok
            rej = r.get("rejection_reason")
            if r.get("accepted"):
                with_acc += 1
                if joint_ok:
                    with_joint += 1
            # Passes without min_margin check iff accepted OR rejected solely by hop2_min_margin
            # (and still passes hop2_mean_entropy <= 0.85)
            passes_without_margin = bool(r.get("accepted")) or (
                rej == "hop2_min_margin" and float(wc["mean_entropy"]) <= float(r["thresholds"]["max_entropy"])
            )
            if passes_without_margin:
                no_margin_acc += 1
                if joint_ok:
                    no_margin_joint += 1
        out_seeds[f"s{seed}"] = {
            "n_probes": len(rows),
            "n_candidates": len(rows) * 5,
            "without_min_margin_joint_exact": no_margin_joint,
            "without_min_margin_accepted": no_margin_acc,
            "without_min_margin_precision_pct": round(100.0 * no_margin_joint / max(1, no_margin_acc), 2),
            "with_min_margin_joint_exact": with_joint,
            "with_min_margin_accepted": with_acc,
            "with_min_margin_precision_pct": round(100.0 * with_joint / max(1, with_acc), 2),
            "false_writes_removed": (no_margin_acc - no_margin_joint) - (with_acc - with_joint),
            "true_writes_removed": no_margin_joint - with_joint,
            "fisher_exact_precision_lift_reference": fishers_exact_2x2(
                with_joint,
                with_acc - with_joint,
                no_margin_joint,
                no_margin_acc - no_margin_joint,
            ),
        }
    return {
        "theorem": "Theorem 6: Multi-Schema Competitive Entropy-Margin Routing Identifiability and Joint Precision Bound",
        "scope": "Fixed-proposal replay across all 700 saved candidates on 140 observations of the shared 70-origin 5-schema graph.",
        "per_seed": out_seeds,
    }


def _summarize_zerobuf_3seed(results_dir: Path) -> dict[str, Any]:
    """
    Aggregate the complete 3-seed (s42, s123, s777) Tuned Zero-Buffer
    (`zerobuf_v2_smollm2-1.7b_n900_s{42,123,777}.json`, 0 B prompts, N = 900,
    137.9% raw one-use cap) across all five arms with exact Mean +/- Sample SD,
    prompt-retention audit, Ortho projection RMS, and pooled Sleep-2 recovery
    Fisher exact references.
    """
    seed_files: tuple[tuple[int, str], ...] = (
        (42, "zerobuf_v2_smollm2-1.7b_n900_s42.json"),
        (123, "zerobuf_v2_smollm2-1.7b_n900_s123.json"),
        (777, "zerobuf_v2_smollm2-1.7b_n900_s777.json"),
    )
    loaded: dict[int, tuple[str, dict[str, Any]]] = {}
    for seed, fname in seed_files:
        obj = _load_optional_json(results_dir / fname)
        if obj is not None:
            loaded[seed] = (f"results/{fname}", obj)
    if not loaded:
        return {"status": "pending", "expected_files": [f"results/{fn}" for _, fn in seed_files]}

    seeds = sorted(loaded.keys())
    arms_order = (
        "v1_hard_c1",
        "sleep_naive_free",
        "sleep_zerobuf_contrastive",
        "sleep_ortho_zerobuf_contrastive",
        "sleep_prompted_upper",
    )
    prompt_free_arms = arms_order[:4]

    def _ms(vals: list[float], ndigits: int = 3) -> dict[str, Any]:
        return {
            "mean": round(statistics.mean(vals), ndigits) if vals else 0.0,
            "sd": round(statistics.stdev(vals), ndigits) if len(vals) >= 2 else 0.0,
            "per_seed": [round(v, ndigits) for v in vals],
        }

    arms_summary: dict[str, Any] = {}
    n_pf_checkpoints_zero = 0
    n_pf_events_zero = 0
    n_pf_endpoints_zero = 0
    for arm in arms_order:
        cols: dict[str, list[float]] = {
            "new_f1": [],
            "c1_f1": [],
            "c2_f1": [],
            "c3_f1": [],
            "known_f1": [],
            "mmlu_acc": [],
            "wt_ppl": [],
            "wt_kl": [],
            "peak_vram_gb": [],
            "elapsed_sec": [],
        }
        p_bytes: list[int] = []
        aux_bytes: list[int] = []
        for s in seeds:
            tr = loaded[s][1]["trajectories"][arm]
            ep = tr["points"][-1]
            cf = ep["cycle_f1s"]
            cols["new_f1"].append(float(ep["new_f1"]))
            cols["c1_f1"].append(float(cf["cycle1_f1"]))
            cols["c2_f1"].append(float(cf["cycle2_f1"]))
            cols["c3_f1"].append(float(cf["cycle3_f1"]))
            cols["known_f1"].append(float(ep["known_f1"]))
            cols["mmlu_acc"].append(float(ep["mmlu_acc"]))
            cols["wt_ppl"].append(float(ep["wt_ppl"]))
            cols["wt_kl"].append(float(ep["wt_kl"]))
            cols["peak_vram_gb"].append(float(ep["peak_vram_gb"]))
            cols["elapsed_sec"].append(float(ep["elapsed_sec"]))
            p_bytes.append(int(tr["stored_prompt_bytes"]))
            if "total_aux_state_bytes" in tr:
                aux_bytes.append(int(tr["total_aux_state_bytes"]))
            if arm in prompt_free_arms:
                if int(tr["stored_prompt_bytes"]) == 0:
                    n_pf_endpoints_zero += 1
                n_pf_checkpoints_zero += sum(1 for pt in tr["points"] if int(pt.get("stored_prompt_bytes", -1)) == 0)
                n_pf_events_zero += sum(
                    1 for ev in tr.get("sleep_events", []) if int(ev.get("stored_prompt_bytes", -1)) == 0
                )

        arms_summary[arm] = {
            "new_f1": _ms(cols["new_f1"], 3),
            "c1_f1": _ms(cols["c1_f1"], 3),
            "c2_f1": _ms(cols["c2_f1"], 3),
            "c3_f1": _ms(cols["c3_f1"], 3),
            "known_f1": _ms(cols["known_f1"], 3),
            "mmlu_acc": _ms(cols["mmlu_acc"], 3),
            "wt_ppl": _ms(cols["wt_ppl"], 4),
            "wt_kl": _ms(cols["wt_kl"], 7),
            "peak_vram_gb": _ms(cols["peak_vram_gb"], 2),
            "elapsed_sec": _ms(cols["elapsed_sec"], 1),
            "stored_prompt_bytes_per_seed": p_bytes,
            "all_seeds_zero_prompt_bytes": all(b == 0 for b in p_bytes),
            "total_aux_state_bytes_per_seed": aux_bytes if aux_bytes else None,
        }

    # Check Known-150 rank #1 across seeds for sleep_ortho_zerobuf_contrastive
    ortho_known_rank1_seeds = 0
    for idx_s in range(len(seeds)):
        o_k = arms_summary["sleep_ortho_zerobuf_contrastive"]["known_f1"]["per_seed"][idx_s]
        if all(o_k >= arms_summary[a]["known_f1"]["per_seed"][idx_s] for a in arms_order):
            ortho_known_rank1_seeds += 1

    # Pooled Sleep-2 recovery telemetry (Jaccard >= 0.40) across loaded seeds
    def _pool_s2(arm: str) -> tuple[int, int, int, int]:
        ka = na = kk = nk = 0
        for s in seeds:
            rt = loaded[s][1]["trajectories"][arm]["sleep_events"][1]["recovery_telemetry"]
            a = int(rt["n_scored"])
            ka += int(round(float(rt["all_pct_jaccard_ge_040"]) * a / 100.0))
            na += a
            k = int(rt["n_kept"])
            kk += int(round(float(rt["kept_pct_jaccard_ge_040"]) * k / 100.0))
            nk += k
        return ka, na, kk, nk

    na_k, na_n, nk_k, nk_n = _pool_s2("sleep_naive_free")
    ca_k, ca_n, ck_k, ck_n = _pool_s2("sleep_zerobuf_contrastive")
    oa_k, oa_n, ok_k, ok_n = _pool_s2("sleep_ortho_zerobuf_contrastive")

    ortho_proj_by_seed: dict[str, Any] = {}
    for s in seeds:
        evs = loaded[s][1]["trajectories"]["sleep_ortho_zerobuf_contrastive"]["sleep_events"]
        ortho_proj_by_seed[f"s{s}"] = {
            "sleep1_bg_rms": evs[0].get("bg_proj_energy_ratio"),
            "sleep1_mem_rms": evs[0].get("mem_proj_energy_ratio"),
            "sleep2_bg_rms": evs[1].get("bg_proj_energy_ratio"),
            "sleep2_mem_rms": evs[1].get("mem_proj_energy_ratio"),
        }

    # Post-sleep Known-150 paired permutation (n = 6 checkpoints: Cycle 2 & Cycle 3 x 3 seeds)
    ortho_vs_naive_known_6 = [
        float(loaded[s][1]["trajectories"]["sleep_ortho_zerobuf_contrastive"]["points"][idx]["known_f1"])
        - float(loaded[s][1]["trajectories"]["sleep_naive_free"]["points"][idx]["known_f1"])
        for s in seeds
        for idx in (1, 2)
    ]

    o_known_mean = arms_summary["sleep_ortho_zerobuf_contrastive"]["known_f1"]["mean"]
    u_known_mean = arms_summary["sleep_prompted_upper"]["known_f1"]["mean"]
    c_known_mean = arms_summary["sleep_zerobuf_contrastive"]["known_f1"]["mean"]
    o_new_mean = arms_summary["sleep_ortho_zerobuf_contrastive"]["new_f1"]["mean"]
    c_new_mean = arms_summary["sleep_zerobuf_contrastive"]["new_f1"]["mean"]

    return {
        "status": "complete" if set(seeds) == {42, 123, 777} else "partial",
        "is_complete_3seed": set(seeds) == {42, 123, 777},
        "n_seeds": len(seeds),
        "seeds": seeds,
        "sources": [loaded[s][0] for s in seeds],
        "model": loaded[seeds[0]][1].get("model", "HuggingFaceTB/SmolLM2-1.7B-Instruct"),
        "n_total": int(loaded[seeds[0]][1].get("n_total", 900)),
        "sleep_every": int(loaded[seeds[0]][1].get("sleep_every", 300)),
        "raw_capacity_demand_pct": round(100.0 * 900 * 256 / 167112.0, 1),
        "scope": "Three independent stream-permutation seeds (42, 123, 777) sharing a 900-item fact pool and evaluation sets; SDs reflect run variability.",
        "prompt_retention_audit": {
            "prompt_free_checkpoints_0b": n_pf_checkpoints_zero,
            "prompt_free_sleep_events_0b": n_pf_events_zero,
            "prompt_free_endpoints_0b": n_pf_endpoints_zero,
            "prompted_upper_bytes": 198969,
            "ortho_controller_aux_bytes": int(
                loaded[seeds[0]][1]["trajectories"]["sleep_ortho_zerobuf_contrastive"].get("total_aux_state_bytes", 0)
            ),
            "ortho_master_basis_bytes": int(
                loaded[seeds[0]][1]["trajectories"]["sleep_ortho_zerobuf_contrastive"].get("basis_master_fp32_bytes", 0)
            ),
        },
        "arms": arms_summary,
        "ortho_known_rank1_all_5_arms_seeds": f"{ortho_known_rank1_seeds}/{len(seeds)}",
        "ortho_vs_prompted_upper_known_delta_pp": round(o_known_mean - u_known_mean, 3),
        "ortho_vs_contrastive_known_delta_pp": round(o_known_mean - c_known_mean, 3),
        "ortho_vs_contrastive_new_delta_pp": round(o_new_mean - c_new_mean, 3),
        "ortho_projection_rms_by_seed": ortho_proj_by_seed,
        "post_sleep_known_ortho_vs_naive_6ckpt": paired_permutation_and_wilcoxon(
            ortho_vs_naive_known_6, n_perms=10000, seed=142
        ),
        "sleep2_pooled_recovery_j40_reference": {
            "scope": "Row-level Fisher reference pooling Sleep-2 dreams across 3 seeds.",
            "naive_free_all": {"k": na_k, "n": na_n, "pct": round(100.0 * na_k / max(1, na_n), 2)},
            "naive_free_kept": {"k": nk_k, "n": nk_n, "pct": round(100.0 * nk_k / max(1, nk_n), 2)},
            "contrastive_all": {"k": ca_k, "n": ca_n, "pct": round(100.0 * ca_k / max(1, ca_n), 2)},
            "contrastive_kept": {"k": ck_k, "n": ck_n, "pct": round(100.0 * ck_k / max(1, ck_n), 2)},
            "ortho_contrastive_all": {"k": oa_k, "n": oa_n, "pct": round(100.0 * oa_k / max(1, oa_n), 2)},
            "ortho_contrastive_kept": {"k": ok_k, "n": ok_n, "pct": round(100.0 * ok_k / max(1, ok_n), 2)},
            "fisher_all_contrastive_vs_naive": fishers_exact_2x2(ca_k, ca_n - ca_k, na_k, na_n - na_k),
            "fisher_kept_contrastive_vs_naive": fishers_exact_2x2(ck_k, ck_n - ck_k, nk_k, nk_n - nk_k),
            "fisher_all_ortho_vs_naive": fishers_exact_2x2(oa_k, oa_n - oa_k, na_k, na_n - na_k),
            "fisher_kept_ortho_vs_naive": fishers_exact_2x2(ok_k, ok_n - ok_k, nk_k, nk_n - nk_k),
        },
    }


def _summarize_zerobuf_qwen3_n1800(results_dir: Path) -> dict[str, Any]:
    """
    Summarize Wave 5B past-the-wall Qwen3-4B Zero-Buffer (`N = 1,800`, 154.81%
    raw one-use capacity past the 1,162-fact Theorem 4 wall, 6 cycles / 5 Sleeps,
    literal 0 B stored prompts) from `results/zerobuf_v2_upgraded_qwen_qwen3-4b_n1800.json`.
    """
    fname = "zerobuf_v2_upgraded_qwen_qwen3-4b_n1800.json"
    d = _load_optional_json(results_dir / fname)
    if d is None:
        return {"status": "pending", "expected_file": f"results/{fname}"}

    trajs = d["trajectories"]
    arms_order = (
        "v1_hard_c1",
        "sleep_naive_free",
        "sleep_zerobuf_contrastive",
        "sleep_ortho_zerobuf_contrastive",
        "sleep_prompted_upper",
    )
    prompt_free_arms = arms_order[:4]

    arms_summary: dict[str, Any] = {}
    pf_pts_0b = 0
    pf_evs_0b = 0
    pf_end_0b = 0
    for arm in arms_order:
        tr = trajs[arm]
        ep = tr["points"][-1]
        cf = ep["cycle_f1s"]
        if arm in prompt_free_arms:
            if int(tr["stored_prompt_bytes"]) == 0:
                pf_end_0b += 1
            pf_pts_0b += sum(1 for pt in tr["points"] if int(pt.get("stored_prompt_bytes", -1)) == 0)
            pf_evs_0b += sum(1 for ev in tr.get("sleep_events", []) if int(ev.get("stored_prompt_bytes", -1)) == 0)
        arms_summary[arm] = {
            "new_f1": float(ep["new_f1"]),
            "cycle_f1s": {k: float(v) for k, v in cf.items()},
            "known_f1": float(ep["known_f1"]),
            "mmlu_acc": float(ep["mmlu_acc"]),
            "wt_ppl": float(ep["wt_ppl"]),
            "wt_kl": float(ep["wt_kl"]),
            "stored_prompt_bytes": int(tr["stored_prompt_bytes"]),
            "total_aux_state_bytes": int(tr.get("total_aux_state_bytes", 0)),
            "bg_ratio": float(tr.get("bg_ratio", 0.0)),
            "mem_ratio": float(tr.get("mem_ratio", 0.0)),
            "peak_vram_gb": float(ep.get("peak_vram_gb", 0.0)),
            "elapsed_sec": float(ep.get("elapsed_sec", 0.0)),
        }

    def _pool_5sleeps(arm: str) -> tuple[int, int, int, int]:
        ka = na = kk = nk = 0
        for ev in trajs[arm].get("sleep_events", []):
            rt = ev.get("recovery_telemetry") or {}
            a = int(rt["n_scored"])
            ka += int(round(float(rt["all_pct_jaccard_ge_040"]) * a / 100.0))
            na += a
            k = int(rt["n_kept"])
            kk += int(round(float(rt["kept_pct_jaccard_ge_040"]) * k / 100.0))
            nk += k
        return ka, na, kk, nk

    na_k, na_n, nk_k, nk_n = _pool_5sleeps("sleep_naive_free")
    ca_k, ca_n, ck_k, ck_n = _pool_5sleeps("sleep_zerobuf_contrastive")
    oa_k, oa_n, ok_k, ok_n = _pool_5sleeps("sleep_ortho_zerobuf_contrastive")

    kl_ortho = arms_summary["sleep_ortho_zerobuf_contrastive"]["wt_kl"]
    kl_contr = arms_summary["sleep_zerobuf_contrastive"]["wt_kl"]
    kl_naive = arms_summary["sleep_naive_free"]["wt_kl"]
    kl_upper = arms_summary["sleep_prompted_upper"]["wt_kl"]

    # Post-sleep KL differences across all 5 post-sleep checkpoints (t = 600..1,800)
    post_sleep_kl_tests: dict[str, Any] = {}
    for comp_arm in ("sleep_prompted_upper", "sleep_zerobuf_contrastive", "sleep_naive_free"):
        diffs = [
            float(trajs[comp_arm]["points"][i]["wt_kl"])
            - float(trajs["sleep_ortho_zerobuf_contrastive"]["points"][i]["wt_kl"])
            for i in range(1, len(trajs["sleep_ortho_zerobuf_contrastive"]["points"]))
        ]
        post_sleep_kl_tests[comp_arm] = paired_permutation_and_wilcoxon(diffs, n_perms=10000, seed=155)

    n_tot = int(d.get("n_total", 1800))
    top_k = int(d.get("top_k", 256))
    return {
        "status": "complete",
        "source": f"results/{fname}",
        "model": d.get("model", "Qwen/Qwen3-4B"),
        "seed": int(d.get("seed", 42)),
        "n_total": n_tot,
        "sleep_every": int(d.get("sleep_every", 300)),
        "raw_capacity_demand_pct": round(100.0 * n_tot * top_k / 297648.0, 2),
        "scope": "Single-seed (s42) Qwen3-4B stream past the 1,162-fact Theorem 4 wall (6 cycles, 5 Sleeps).",
        "prompt_retention_audit": {
            "prompt_free_checkpoints_0b": pf_pts_0b,
            "prompt_free_sleep_events_0b": pf_evs_0b,
            "prompt_free_endpoints_0b": pf_end_0b,
            "prompted_upper_bytes": arms_summary["sleep_prompted_upper"]["stored_prompt_bytes"],
            "ortho_controller_aux_bytes": arms_summary["sleep_ortho_zerobuf_contrastive"]["total_aux_state_bytes"],
        },
        "arms": arms_summary,
        "comparisons_ortho_zerobuf": {
            "new_f1_delta_vs_hard_c1_pp": round(
                arms_summary["sleep_ortho_zerobuf_contrastive"]["new_f1"] - arms_summary["v1_hard_c1"]["new_f1"], 2
            ),
            "new_f1_ratio_vs_hard_c1": round(
                arms_summary["sleep_ortho_zerobuf_contrastive"]["new_f1"]
                / max(1e-12, arms_summary["v1_hard_c1"]["new_f1"]),
                2,
            ),
            "known_f1_delta_vs_prompted_upper_pp": round(
                arms_summary["sleep_ortho_zerobuf_contrastive"]["known_f1"]
                - arms_summary["sleep_prompted_upper"]["known_f1"],
                2,
            ),
            "kl_ratio_contrastive_over_ortho": round(kl_contr / max(1e-12, kl_ortho), 2),
            "kl_ratio_naive_over_ortho": round(kl_naive / max(1e-12, kl_ortho), 2),
            "kl_ratio_prompted_upper_over_ortho": round(kl_upper / max(1e-12, kl_ortho), 2),
            "non_ortho_contrastive_minus_naive_new_pp": round(
                arms_summary["sleep_zerobuf_contrastive"]["new_f1"] - arms_summary["sleep_naive_free"]["new_f1"], 2
            ),
        },
        "post_sleep_5ckpt_kl_vs_ortho": post_sleep_kl_tests,
        "pooled_5sleep_recovery_j40_reference": {
            "scope": "Row-level Fisher reference pooling S1..S5 dreams on the single Qwen3-4B stream.",
            "naive_free_all": {"k": na_k, "n": na_n, "pct": round(100.0 * na_k / max(1, na_n), 2)},
            "naive_free_kept": {"k": nk_k, "n": nk_n, "pct": round(100.0 * nk_k / max(1, nk_n), 2)},
            "contrastive_all": {"k": ca_k, "n": ca_n, "pct": round(100.0 * ca_k / max(1, ca_n), 2)},
            "contrastive_kept": {"k": ck_k, "n": ck_n, "pct": round(100.0 * ck_k / max(1, ck_n), 2)},
            "ortho_contrastive_all": {"k": oa_k, "n": oa_n, "pct": round(100.0 * oa_k / max(1, oa_n), 2)},
            "ortho_contrastive_kept": {"k": ok_k, "n": ok_n, "pct": round(100.0 * ok_k / max(1, ok_n), 2)},
            "fisher_kept_ortho_vs_naive": fishers_exact_2x2(ok_k, ok_n - ok_k, nk_k, nk_n - nk_k),
            "fisher_all_ortho_vs_naive": fishers_exact_2x2(oa_k, oa_n - oa_k, na_k, na_n - na_k),
            "fisher_kept_contrastive_vs_naive": fishers_exact_2x2(ck_k, ck_n - ck_k, nk_k, nk_n - nk_k),
        },
    }


def _summarize_code_schema_v32(results_dir: Path) -> dict[str, Any]:
    """
    Summarize Hardened Code Schema Sleep v3.2 (`wonm_repo_sleep_v3_2.py`) across
    available model archives (`repo_sleep_v3_2_qwen_qwen3-4b.json` and
    `repo_sleep_v3_2_smollm2-1.7b.json`), with exact paired McNemar, unpaired
    Fisher, and repository-clustered sign-flip permutation tests.
    """
    targets = (
        ("qwen3_4b", "repo_sleep_v3_2_qwen_qwen3-4b.json"),
        ("smollm2_1_7b", "repo_sleep_v3_2_smollm2-1.7b.json"),
    )
    by_model: dict[str, Any] = {}
    for key, fname in targets:
        d = _load_optional_json(results_dir / fname)
        if d is None:
            continue
        by_arm = {r["name"]: r for r in (d.get("runs") or []) if isinstance(r, dict)}
        if not {"schema_sleep_code", "nrem_sleep_code", "wake_only_wonm"}.issubset(by_arm):
            continue

        def _extract_unseen(arm_obj: dict[str, Any]) -> tuple[list[tuple[str, bool]], list[tuple[str, bool]]]:
            p1_rows = [(str(x["repo"]), bool(x["passed"])) for x in arm_obj["phase1_v1"]["v1_unseen_details"]]
            p2_rows = [(str(x["repo"]), bool(x["passed"])) for x in arm_obj["phase2_v2"]["v2_migration_details"]] + [
                (str(x["repo"]), bool(x["passed"])) for x in arm_obj["phase2_v2"]["sibling_details"]
            ]
            return p1_rows, p2_rows

        sc_p1, sc_p2 = _extract_unseen(by_arm["schema_sleep_code"])
        nr_p1, nr_p2 = _extract_unseen(by_arm["nrem_sleep_code"])
        wk_p1, wk_p2 = _extract_unseen(by_arm["wake_only_wonm"])

        def _pair_stats(
            t_rows: list[tuple[str, bool]],
            c_rows: list[tuple[str, bool]],
        ) -> dict[str, Any]:
            k_t = sum(1 for _r, ok in t_rows if ok)
            k_c = sum(1 for _r, ok in c_rows if ok)
            b10 = sum(1 for (_r1, ok1), (_r2, ok2) in zip(t_rows, c_rows) if ok1 and not ok2)
            c01 = sum(1 for (_r1, ok1), (_r2, ok2) in zip(t_rows, c_rows) if ok2 and not ok1)
            n_tot = len(t_rows)
            return {
                "n_tasks": n_tot,
                "k_schema": k_t,
                "k_control": k_c,
                "pct_schema": round(100.0 * k_t / max(1, n_tot), 2),
                "pct_control": round(100.0 * k_c / max(1, n_tot), 2),
                "mcnemar_exact": mcnemar_exact(b10, c01),
                "fisher_exact_reference": fishers_exact_2x2(k_t, n_tot - k_t, k_c, n_tot - k_c),
            }

        sc_all = sc_p1 + sc_p2
        nr_all = nr_p1 + nr_p2
        wk_all = wk_p1 + wk_p2

        # Exact repository-clustered sign-flip permutation keeping both phases together
        repo_deltas: dict[str, int] = {}
        for (repo, ok_s), (_r2, ok_n) in zip(sc_all, nr_all):
            repo_deltas[repo] = repo_deltas.get(repo, 0) + (int(ok_s) - int(ok_n))
        nz_repos = [v for v in repo_deltas.values() if v != 0]
        pos_repos = sum(1 for v in nz_repos if v > 0)
        p_repo_cluster = binomial_exact_two_sided(pos_repos, len(nz_repos), 0.5) if nz_repos else 1.0

        sc_p1_m = by_arm["schema_sleep_code"]["phase1_v1"]
        sc_p2_m = by_arm["schema_sleep_code"]["phase2_v2"]
        nr_p1_m = by_arm["nrem_sleep_code"]["phase1_v1"]
        nr_p2_m = by_arm["nrem_sleep_code"]["phase2_v2"]
        wk_p1_m = by_arm["wake_only_wonm"]["phase1_v1"]
        wk_p2_m = by_arm["wake_only_wonm"]["phase2_v2"]
        k_sc_all = sum(1 for _r, ok in sc_all if ok)
        k_nr_all = sum(1 for _r, ok in nr_all if ok)
        k_wk_all = sum(1 for _r, ok in wk_all if ok)

        by_model[key] = {
            "source": f"results/{fname}",
            "model": d.get("model", key),
            "seed": (d.get("config") or {}).get("seed", 42),
            "unseen_pooled_12": {
                "schema_passed": k_sc_all,
                "nrem_passed": k_nr_all,
                "wake_passed": k_wk_all,
                "total": len(sc_all),
                "schema_pct": round(100.0 * k_sc_all / max(1, len(sc_all)), 2),
                "nrem_pct": round(100.0 * k_nr_all / max(1, len(nr_all)), 2),
                "wake_pct": round(100.0 * k_wk_all / max(1, len(wk_all)), 2),
                "pass_ratio_schema_over_nrem": round(k_sc_all / max(1, k_nr_all), 2) if k_nr_all > 0 else None,
            },
            "schema_vs_nrem": {
                "phase1_6": _pair_stats(sc_p1, nr_p1),
                "phase2_6": _pair_stats(sc_p2, nr_p2),
                "pooled_12": _pair_stats(sc_all, nr_all),
                "repo_clustered_sign_flip": {
                    "n_repos": len(repo_deltas),
                    "repo_pass_deltas_schema_minus_nrem": repo_deltas,
                    "nonzero_repos": len(nz_repos),
                    "repos_favoring_schema": pos_repos,
                    "p_two_sided": p_repo_cluster,
                },
            },
            "schema_vs_wake": {
                "pooled_12": _pair_stats(sc_all, wk_all),
            },
            "phase_metrics": {
                "schema": {
                    "p1_unseen_pct": sc_p1_m["v1_unseen_pct"],
                    "p1_import_recall_pct": sc_p1_m["cross_file_import_recall_pct"],
                    "p1_symbol_recall_pct": sc_p1_m["v1_unseen_symbol_recall_pct"],
                    "p2_migration_pct": sc_p2_m["v2_migration_pct"],
                    "p2_zero_stale_pct": sc_p2_m["v2_zero_stale_pct"],
                    "p2_sibling_pct": sc_p2_m["sibling_ret_pct"],
                    "humaneval_p1_pct": sc_p1_m["humaneval_pct"],
                    "humaneval_p2_pct": sc_p2_m["humaneval_pct"],
                    "mmlu_p1_pct": sc_p1_m["mmlu_285_pct"],
                    "mmlu_p2_pct": sc_p2_m["mmlu_285_pct"],
                    "wt_kl_p1": sc_p1_m["wt_kl"],
                    "wt_kl_p2": sc_p2_m["wt_kl"],
                },
                "nrem": {
                    "p1_unseen_pct": nr_p1_m["v1_unseen_pct"],
                    "p2_migration_pct": nr_p2_m["v2_migration_pct"],
                    "p2_zero_stale_pct": nr_p2_m["v2_zero_stale_pct"],
                    "p2_sibling_pct": nr_p2_m["sibling_ret_pct"],
                    "humaneval_p1_pct": nr_p1_m["humaneval_pct"],
                    "humaneval_p2_pct": nr_p2_m["humaneval_pct"],
                    "wt_kl_p1": nr_p1_m["wt_kl"],
                    "wt_kl_p2": nr_p2_m["wt_kl"],
                },
                "wake": {
                    "p1_unseen_pct": wk_p1_m["v1_unseen_pct"],
                    "p2_migration_pct": wk_p2_m["v2_migration_pct"],
                    "p2_zero_stale_pct": wk_p2_m["v2_zero_stale_pct"],
                    "p2_sibling_pct": wk_p2_m["sibling_ret_pct"],
                    "humaneval_p2_pct": wk_p2_m["humaneval_pct"],
                    "wt_kl_p2": wk_p2_m["wt_kl"],
                },
            },
        }
    return {
        "status": "complete" if "qwen3_4b" in by_model else "pending",
        "by_model": by_model,
    }


def _summarize_qwen3_3hop_thm5(results_dir: Path) -> dict[str, Any]:
    """
    Summarize Wave 5C Qwen3-4B Recursive 3-Hop Blind REM under the Corollary 5.1
    Theorem-5 tight gate (`results/rem_sleep_3hop_qwen_qwen3-4b_thm5_s42.json`),
    with exact paired McNemar tests against step-matched NREM, Wake-only, and LoRA.
    """
    fname = "rem_sleep_3hop_qwen_qwen3-4b_thm5_s42.json"
    d = _load_optional_json(results_dir / fname)
    if d is None:
        return {"status": "pending", "source": f"results/{fname}"}

    arms = d.get("arms") or {}
    req_arms = ("rem_sleep_wonm", "nrem_sleep_only", "v1_wonm_no_sleep", "lora_mb8")
    if not all(a in arms for a in req_arms):
        return {"status": "pending", "source": f"results/{fname}"}

    def _pair_raw(arm_t: str, arm_c: str, field: str, heldout_flag: bool) -> dict[str, Any]:
        t_map = {
            str(r["q1"]): bool(r[field]["exact_match"])
            for r in arms[arm_t]["final"]["raw_generations"]
            if bool(r["heldout"]) == heldout_flag
        }
        c_map = {
            str(r["q1"]): bool(r[field]["exact_match"])
            for r in arms[arm_c]["final"]["raw_generations"]
            if bool(r["heldout"]) == heldout_flag
        }
        keys = sorted(set(t_map) & set(c_map))
        k_t = sum(1 for k in keys if t_map[k])
        k_c = sum(1 for k in keys if c_map[k])
        b10 = sum(1 for k in keys if t_map[k] and not c_map[k])
        c01 = sum(1 for k in keys if c_map[k] and not t_map[k])
        n = len(keys)
        return {
            "n": n,
            "k_rem": k_t,
            "k_ctrl": k_c,
            "pct_rem": round(100.0 * k_t / max(1, n), 2),
            "pct_ctrl": round(100.0 * k_c / max(1, n), 2),
            "wilson_95ci_rem_pct": [round(100.0 * x, 2) for x in wilson_ci(k_t, n)],
            "mcnemar_exact": mcnemar_exact(b10, c01),
            "fisher_exact_reference": fishers_exact_2x2(k_t, n - k_t, k_c, n - k_c),
        }

    arm_summaries: dict[str, Any] = {}
    for arm_name in req_arms:
        ad = arms[arm_name]
        fin = ad["final"]
        splits = fin["em_by_rem_split"]
        arm_summaries[arm_name] = {
            "sec": ad.get("sec"),
            "peak_vram_gb": ad.get("peak_vram_gb"),
            "wake_slots_final": ad.get("wake_slots_final"),
            "cons20_ad_direct_em_pct": splits["rem_consolidated_20"]["ad_direct_em"],
            "cons20_ad_para_em_pct": splits["rem_consolidated_20"]["ad_para_direct_em"],
            "cons20_ac_direct_em_pct": splits["rem_consolidated_20"]["ac_direct_em"],
            "cons20_ac_para_em_pct": splits["rem_consolidated_20"]["ac_para_direct_em"],
            "heldout10_ad_direct_em_pct": splits["rem_heldout_10"]["ad_direct_em"],
            "heldout10_ad_para_em_pct": splits["rem_heldout_10"]["ad_para_direct_em"],
            "all30_ad_direct_em_pct": splits["all_30"]["ad_direct_em"],
            "all30_ad_para_em_pct": splits["all_30"]["ad_para_direct_em"],
            "all30_ac_direct_em_pct": splits["all_30"]["ac_direct_em"],
            "all30_ac_para_em_pct": splits["all_30"]["ac_para_direct_em"],
            "ab_em_pct": fin["ab_em"],
            "bc_em_pct": fin["bc_em"],
            "cd_em_pct": fin["cd_em"],
            "mmlu_285_pct": fin["mmlu_285_pct"],
            "wt_ppl": fin["wt_ppl"],
            "wt_kl": fin["wt_kl"],
        }

    s2_ra = arms["rem_sleep_wonm"]["sleep2_event"]["rem_audit"]
    s3_ra = arms["rem_sleep_wonm"]["sleep3_event"]["rem_audit"]
    pre_s3_cons = arms["rem_sleep_wonm"]["pre_sleep3"]["em_by_rem_split"]["rem_consolidated_20"]
    rem_kl = float(arm_summaries["rem_sleep_wonm"]["wt_kl"])
    nrem_kl = float(arm_summaries["nrem_sleep_only"]["wt_kl"])
    lora_kl = float(arm_summaries["lora_mb8"]["wt_kl"])

    return {
        "status": "complete",
        "source": f"results/{fname}",
        "model": d.get("model", "Qwen/Qwen3-4B"),
        "seed": int((d.get("config") or {}).get("seed", 42)),
        "thresholds_sleep3": s3_ra.get("thresholds"),
        "base": {
            "mmlu_285_pct": d["base"]["mmlu_285_pct"],
            "wt_ppl": d["base"]["wt_ppl"],
            "wt_kl": d["base"]["wt_kl"],
        },
        "pre_sleep3_rem_cons20": {
            "ac_direct_em_pct": pre_s3_cons["ac_direct_em"],
            "ac_para_em_pct": pre_s3_cons["ac_para_direct_em"],
            "ad_direct_em_pct": pre_s3_cons["ad_direct_em"],
            "ad_para_em_pct": pre_s3_cons["ad_para_direct_em"],
        },
        "arms": arm_summaries,
        "sleep2_audit": {
            "n_probed": s2_ra["n_probed"],
            "n_accepted": s2_ra["n_accepted"],
            "n_joint_exact_accepted": s2_ra["n_joint_exact_accepted"],
            "joint_precision_pct": s2_ra["joint_precision_pct"],
            "n_false_chains_accepted": s2_ra["n_false_chains_accepted"],
            "false_chain_rate_pct": s2_ra["false_chain_rate_pct"],
            "code_false_chain_pct": s2_ra["code_false_chain_pct"],
        },
        "sleep3_audit": {
            "n_probed": s3_ra["n_probed"],
            "n_consolidated_probed": s3_ra["n_consolidated_linked_probed"],
            "n_unlinked_probed": s3_ra["n_unlinked_probed"],
            "n_accepted": s3_ra["n_accepted"],
            "n_consolidated_true_accepted": s3_ra["n_consolidated_true_accepted"],
            "n_joint_exact_accepted": s3_ra["n_joint_exact_accepted"],
            "joint_precision_pct": s3_ra["joint_precision_pct"],
            "joint_exact_eligible_recall_pct": round(100.0 * float(s3_ra["joint_exact_eligible_recall"]), 2),
            "n_false_chains_accepted": s3_ra["n_false_chains_accepted"],
            "false_chain_rate_pct": s3_ra["false_chain_rate_pct"],
            "hard_pact_false_chain_pct": s3_ra["hard_pact_false_chain_pct"],
            "hard_city_false_chain_pct": s3_ra["hard_city_false_chain_pct"],
            "code_false_chain_pct": s3_ra["code_false_chain_pct"],
        },
        "kl_comparisons": {
            "rem_wt_kl": rem_kl,
            "nrem_wt_kl": nrem_kl,
            "lora_wt_kl": lora_kl,
            "rem_lower_than_nrem": rem_kl < nrem_kl,
            "kl_ratio_lora_over_rem": round(lora_kl / rem_kl, 2) if rem_kl > 0 else None,
        },
        "paired_mcnemar_cons20": {
            "vs_nrem_sleep_only": {
                "ad_direct": _pair_raw("rem_sleep_wonm", "nrem_sleep_only", "ad_direct", False),
                "ad_paraphrase": _pair_raw("rem_sleep_wonm", "nrem_sleep_only", "ad_paraphrase", False),
                "ac_direct": _pair_raw("rem_sleep_wonm", "nrem_sleep_only", "ac_direct", False),
                "ac_paraphrase": _pair_raw("rem_sleep_wonm", "nrem_sleep_only", "ac_paraphrase", False),
            },
            "vs_v1_wonm_no_sleep": {
                "ad_direct": _pair_raw("rem_sleep_wonm", "v1_wonm_no_sleep", "ad_direct", False),
                "ad_paraphrase": _pair_raw("rem_sleep_wonm", "v1_wonm_no_sleep", "ad_paraphrase", False),
            },
            "vs_lora_mb8": {
                "ad_direct": _pair_raw("rem_sleep_wonm", "lora_mb8", "ad_direct", False),
                "ad_paraphrase": _pair_raw("rem_sleep_wonm", "lora_mb8", "ad_paraphrase", False),
            },
        },
    }


def _summarize_smollm2_n5000_3seed(results_dir: Path) -> dict[str, Any]:
    """
    Summarize Full 3-Seed N = 5,000 SmolLM2-1.7B Ortho-Sleep vs Soft Rollover
    (765.95% raw one-use capacity, 10 cycles x 3 seeds = 30 matched checkpoints:
    `ortho_sleep_smollm2-1.7b_n5000_head2head{,_s123,_s777}.json`).
    """
    seed_files = (
        (42, "ortho_sleep_smollm2-1.7b_n5000_head2head.json"),
        (123, "ortho_sleep_smollm2-1.7b_n5000_head2head_s123.json"),
        (777, "ortho_sleep_smollm2-1.7b_n5000_head2head_s777.json"),
    )
    loaded: list[tuple[int, str, dict[str, Any]]] = []
    for sd, fn in seed_files:
        payload = _load_optional_json(results_dir / fn)
        if payload is not None:
            loaded.append((sd, fn, payload))
    if not loaded:
        return {"status": "pending", "is_complete_3seed": False, "n_seeds": 0, "seeds": []}

    def _ms(vals: list[float], ndigits: int = 2) -> dict[str, Any]:
        return {
            "mean": round(statistics.mean(vals), ndigits),
            "sd": round(statistics.stdev(vals), ndigits) if len(vals) > 1 else None,
            "values": [round(v, ndigits) for v in vals],
        }

    per_seed: dict[str, Any] = {}
    arm_finals: dict[str, list[dict[str, Any]]] = {"v1_soft_rollover": [], "v2_ortho_sleep_kl": []}
    kl_ratios: list[float] = []
    time_ratios: list[float] = []
    vram_deltas: list[float] = []
    max_bg_all = 0.0
    max_mem_all = 0.0
    n_sleep_events_total = 0

    pooled_kl_diffs: list[float] = []
    pooled_ppl_diffs: list[float] = []
    pooled_mmlu_diffs: list[float] = []
    pooled_known_diffs: list[float] = []

    for sd, fn, d in loaded:
        t1 = d["trajectories"]["v1_soft_rollover"]
        t2 = d["trajectories"]["v2_ortho_sleep_kl"]
        p1, p2 = t1["points"], t2["points"]
        f1, f2 = p1[-1], p2[-1]
        evs = t2.get("sleep_events") or []
        n_sleep_events_total += len(evs)
        s_max_bg = max((float(e.get("bg_proj_energy_ratio", 0.0)) for e in evs), default=0.0)
        s_max_mem = max((float(e.get("mem_proj_energy_ratio", 0.0)) for e in evs), default=0.0)
        max_bg_all = max(max_bg_all, s_max_bg)
        max_mem_all = max(max_mem_all, s_max_mem)

        arm_finals["v1_soft_rollover"].append(f1)
        arm_finals["v2_ortho_sleep_kl"].append(f2)
        kr = float(f1["wt_kl"]) / float(f2["wt_kl"])
        tr = float(f2["elapsed_sec"]) / float(f1["elapsed_sec"])
        vd = float(f2["peak_vram_gb"]) - float(f1["peak_vram_gb"])
        kl_ratios.append(kr)
        time_ratios.append(tr)
        vram_deltas.append(vd)

        for a, b in zip(p1, p2):
            pooled_kl_diffs.append(float(a["wt_kl"]) - float(b["wt_kl"]))
            pooled_ppl_diffs.append(float(a["wt_ppl"]) - float(b["wt_ppl"]))
            pooled_mmlu_diffs.append(float(b["mmlu_acc"]) - float(a["mmlu_acc"]))
            pooled_known_diffs.append(float(b["known_f1"]) - float(a["known_f1"]))

        per_seed[f"s{sd}"] = {
            "source": f"results/{fn}",
            "v1_soft_rollover": {
                "new_f1": f1["new_f1"],
                "c1_f1": f1["cycle_f1s"]["cycle1_f1"],
                "c10_f1": f1["cycle_f1s"]["cycle10_f1"],
                "known_f1": f1["known_f1"],
                "mmlu_acc": f1["mmlu_acc"],
                "wt_ppl": f1["wt_ppl"],
                "wt_kl": f1["wt_kl"],
                "peak_vram_gb": f1["peak_vram_gb"],
                "elapsed_sec": f1["elapsed_sec"],
            },
            "v2_ortho_sleep_kl": {
                "new_f1": f2["new_f1"],
                "c1_f1": f2["cycle_f1s"]["cycle1_f1"],
                "c10_f1": f2["cycle_f1s"]["cycle10_f1"],
                "known_f1": f2["known_f1"],
                "mmlu_acc": f2["mmlu_acc"],
                "wt_ppl": f2["wt_ppl"],
                "wt_kl": f2["wt_kl"],
                "peak_vram_gb": f2["peak_vram_gb"],
                "elapsed_sec": f2["elapsed_sec"],
                "max_bg_proj_energy_ratio": round(s_max_bg, 6),
                "max_mem_proj_energy_ratio": round(s_max_mem, 6),
            },
            "deltas_ortho_minus_rollover": {
                "new_f1_pp": round(float(f2["new_f1"]) - float(f1["new_f1"]), 2),
                "known_f1_pp": round(float(f2["known_f1"]) - float(f1["known_f1"]), 2),
                "mmlu_acc_pp": round(float(f2["mmlu_acc"]) - float(f1["mmlu_acc"]), 2),
                "wt_ppl": round(float(f2["wt_ppl"]) - float(f1["wt_ppl"]), 3),
                "kl_ratio_rollover_over_ortho": round(kr, 4),
            },
        }

    arms_agg: dict[str, Any] = {}
    for arm_name, rows in arm_finals.items():
        arms_agg[arm_name] = {
            "new_f1": _ms([float(r["new_f1"]) for r in rows], 2),
            "c1_f1": _ms([float(r["cycle_f1s"]["cycle1_f1"]) for r in rows], 2),
            "c10_f1": _ms([float(r["cycle_f1s"]["cycle10_f1"]) for r in rows], 2),
            "known_f1": _ms([float(r["known_f1"]) for r in rows], 2),
            "mmlu_acc": _ms([float(r["mmlu_acc"]) for r in rows], 2),
            "wt_ppl": _ms([float(r["wt_ppl"]) for r in rows], 3),
            "wt_kl": _ms([float(r["wt_kl"]) for r in rows], 5),
            "peak_vram_gb": _ms([float(r["peak_vram_gb"]) for r in rows], 2),
            "elapsed_sec": _ms([float(r["elapsed_sec"]) for r in rows], 1),
        }

    def _sign_summary(diffs: list[float]) -> dict[str, Any]:
        wins = sum(1 for x in diffs if x > 1e-12)
        losses = sum(1 for x in diffs if x < -1e-12)
        ties = len(diffs) - wins - losses
        nd = wins + losses
        return {
            "n_checkpoints": len(diffs),
            "ortho_wins": wins,
            "ties": ties,
            "ortho_losses": losses,
            "mean_advantage": round(statistics.mean(diffs), 5),
            "p_sign_two_sided": binomial_exact_two_sided(wins, nd, 0.5) if nd > 0 else 1.0,
        }

    v1_kl_mean = statistics.mean(float(r["wt_kl"]) for r in arm_finals["v1_soft_rollover"])
    v2_kl_mean = statistics.mean(float(r["wt_kl"]) for r in arm_finals["v2_ortho_sleep_kl"])
    v1_known_mean = statistics.mean(float(r["known_f1"]) for r in arm_finals["v1_soft_rollover"])
    v2_known_mean = statistics.mean(float(r["known_f1"]) for r in arm_finals["v2_ortho_sleep_kl"])
    v1_mmlu_mean = statistics.mean(float(r["mmlu_acc"]) for r in arm_finals["v1_soft_rollover"])
    v2_mmlu_mean = statistics.mean(float(r["mmlu_acc"]) for r in arm_finals["v2_ortho_sleep_kl"])
    v1_new_mean = statistics.mean(float(r["new_f1"]) for r in arm_finals["v1_soft_rollover"])
    v2_new_mean = statistics.mean(float(r["new_f1"]) for r in arm_finals["v2_ortho_sleep_kl"])
    v1_ppl_mean = statistics.mean(float(r["wt_ppl"]) for r in arm_finals["v1_soft_rollover"])
    v2_ppl_mean = statistics.mean(float(r["wt_ppl"]) for r in arm_finals["v2_ortho_sleep_kl"])

    return {
        "status": "complete" if len(loaded) == 3 else "partial",
        "is_complete_3seed": len(loaded) == 3,
        "model": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
        "n_total": 5000,
        "sleep_every": 500,
        "capacity_demand_pct": 765.95,
        "n_seeds": len(loaded),
        "seeds": [sd for sd, _fn, _d in loaded],
        "sources": [f"results/{fn}" for _sd, fn, _d in loaded],
        "arms": arms_agg,
        "comparisons_ortho_vs_rollover": {
            "mmlu_delta_pp": round(v2_mmlu_mean - v1_mmlu_mean, 2),
            "known_f1_delta_pp": round(v2_known_mean - v1_known_mean, 2),
            "new_f1_delta_pp": round(v2_new_mean - v1_new_mean, 2),
            "wt_ppl_delta": round(v2_ppl_mean - v1_ppl_mean, 3),
            "kl_ratio_of_means": round(v1_kl_mean / v2_kl_mean, 4) if v2_kl_mean > 0 else None,
            "kl_ratio_per_seed": _ms(kl_ratios, 4),
            "time_ratio_mean": round(statistics.mean(time_ratios), 3),
            "vram_delta_gb_mean": round(statistics.mean(vram_deltas), 2),
            "endpoint_seed_wins": {
                "mmlu_acc": sum(
                    1
                    for a, b in zip(arm_finals["v1_soft_rollover"], arm_finals["v2_ortho_sleep_kl"])
                    if float(b["mmlu_acc"]) > float(a["mmlu_acc"])
                ),
                "known_f1": sum(
                    1
                    for a, b in zip(arm_finals["v1_soft_rollover"], arm_finals["v2_ortho_sleep_kl"])
                    if float(b["known_f1"]) > float(a["known_f1"])
                ),
                "wt_kl": sum(
                    1
                    for a, b in zip(arm_finals["v1_soft_rollover"], arm_finals["v2_ortho_sleep_kl"])
                    if float(b["wt_kl"]) < float(a["wt_kl"])
                ),
                "wt_ppl": sum(
                    1
                    for a, b in zip(arm_finals["v1_soft_rollover"], arm_finals["v2_ortho_sleep_kl"])
                    if float(b["wt_ppl"]) < float(a["wt_ppl"])
                ),
                "n_seeds": len(loaded),
            },
            "max_bg_proj_energy_ratio_all_sleeps": round(max_bg_all, 6),
            "max_mem_proj_energy_ratio_all_sleeps": round(max_mem_all, 6),
            "n_sleep_events_total": n_sleep_events_total,
        },
        "pooled_30checkpoint_sequential_sign_tests": {
            "note": "30 sequential checkpoints (10 cycles x 3 seeds); sequential-checkpoint reference.",
            "wt_kl_reduction": _sign_summary(pooled_kl_diffs),
            "wt_ppl_reduction": _sign_summary(pooled_ppl_diffs),
            "mmlu_advantage": _sign_summary(pooled_mmlu_diffs),
            "known_f1_advantage": _sign_summary(pooled_known_diffs),
        },
        "per_seed": per_seed,
    }


def _summarize_mechanistic_qwen3_4b(results_dir: Path) -> dict[str, Any]:
    """
    Summarize Wave 5D Cross-Family Qwen3-4B 36-Layer Mechanistic REM Patching &
    108-Projection Weight Orthogonality (`mechanistic_audit_rem_qwen3-4b.json` +
    `mechanistic_audit_weights_qwen3-4b.json`).
    """
    rem_fn = "mechanistic_audit_rem_qwen3-4b.json"
    wg_fn = "mechanistic_audit_weights_qwen3-4b.json"
    rem_d = _load_optional_json(results_dir / rem_fn)
    wg_d = _load_optional_json(results_dir / wg_fn)
    if rem_d is None and wg_d is None:
        return {"status": "pending", "sources": [f"results/{rem_fn}", f"results/{wg_fn}"]}

    out: dict[str, Any] = {
        "status": "complete" if (rem_d is not None and wg_d is not None) else "partial",
        "model": (rem_d or wg_d or {}).get("model", "Qwen/Qwen3-4B"),
        "seed": int((rem_d or wg_d or {}).get("seed", 42)),
        "dtype": (rem_d or wg_d or {}).get("dtype", "bfloat16"),
        "sources": {"rem": f"results/{rem_fn}", "weights": f"results/{wg_fn}"},
    }

    if rem_d is not None and isinstance(rem_d.get("rem"), dict):
        rem = rem_d["rem"]
        cp = rem["causal_mlp_patching"]
        nm = cp["norm_matching"]
        iv = cp["interventions"]
        probes = rem["probes"]
        cons_idx = [i for i, p in enumerate(probes) if not p.get("held_out_of_rem")]
        reinf_idx = [
            r["probe_index"]
            for r in iv["late"]["per_probe"]
            if r["probe_index"] in cons_idx and r.get("intact_direct_em")
        ]
        late_pp = {r["probe_index"]: bool(r["direct_em"]) for r in iv["late"]["per_probe"]}

        def _pair_iv(ctrl_name: str, idxs: list[int]) -> dict[str, Any]:
            c_pp = {r["probe_index"]: bool(r["direct_em"]) for r in iv[ctrl_name]["per_probe"]}
            b10 = sum(1 for i in idxs if c_pp[i] and not late_pp[i])
            c01 = sum(1 for i in idxs if late_pp[i] and not c_pp[i])
            return {
                "n": len(idxs),
                "ctrl_correct": sum(1 for i in idxs if c_pp[i]),
                "late_correct": sum(1 for i in idxs if late_pp[i]),
                "mcnemar_exact": mcnemar_exact(b10, c01),
            }

        layers_el = rem["layer_summary"]["eligible"]["layers"]
        peak_c = max(layers_el, key=lambda r: float(r["C_logp_gain_vs_nrem"]))
        min_b = min(layers_el, key=lambda r: float(r["B_logp_gain_vs_nrem"]))

        out["rem_causal_patching_36l"] = {
            "all_mlp_replacement_matches_nrem": bool(rem.get("all_mlp_replacement_matches_nrem")),
            "late_layers": iv["late"]["layers"],
            "late_frobenius_norm": round(float(nm["late_frobenius_norm"]), 6),
            "norm_matched_same_width_layers": nm["controls"]["norm_matched_same_width"]["layers"],
            "norm_matched_same_width_frobenius_norm": round(float(nm["controls"]["norm_matched_same_width"]["frobenius_norm"]), 6),
            "norm_matched_same_width_rel_gap": round(float(nm["controls"]["norm_matched_same_width"]["relative_norm_gap"]), 6),
            "norm_matched_nonlate_layers": nm["controls"]["norm_matched_nonlate"]["layers"],
            "norm_matched_nonlate_frobenius_norm": round(float(nm["controls"]["norm_matched_nonlate"]["frobenius_norm"]), 6),
            "norm_matched_nonlate_rel_gap": float(nm["controls"]["norm_matched_nonlate"]["relative_norm_gap"]),
            "interventions_by_split": {
                k: {
                    sp: {
                        "count": int(v["by_split"][sp]["count"]),
                        "intact_em_correct": int(v["by_split"][sp]["intact_em_correct"]),
                        "patched_em_correct": int(v["by_split"][sp]["patched_em_correct"]),
                        "patched_em_pct": round(100.0 * float(v["by_split"][sp]["patched_em_fraction"]), 2),
                        "em_drop_pp": round(100.0 * float(v["by_split"][sp]["em_drop_fraction"]), 2),
                        "mean_C_drop": round(float(v["by_split"][sp]["mean_C_drop"]), 4),
                        "mean_pact_margin_loss": round(float(v["by_split"][sp]["mean_pact_margin_loss"]), 4),
                    }
                    for sp in ("consolidated", "reinforced", "heldout")
                    if sp in v.get("by_split", {})
                }
                for k, v in iv.items()
            },
            "paired_mcnemar_reinforced_16": {
                ctrl: _pair_iv(ctrl, reinf_idx)
                for ctrl in ("norm_matched_same_width", "norm_matched_nonlate", "middle", "early")
                if ctrl in iv
            },
            "paired_mcnemar_consolidated_20": {
                ctrl: _pair_iv(ctrl, cons_idx)
                for ctrl in ("norm_matched_same_width", "norm_matched_nonlate", "middle", "early")
                if ctrl in iv
            },
            "logit_lens_eligible": {
                "peak_c_layer": int(peak_c["layer"]),
                "peak_c_logp_gain_vs_nrem": round(float(peak_c["C_logp_gain_vs_nrem"]), 4),
                "min_b_layer": int(min_b["layer"]),
                "min_b_logp_gain_vs_nrem": round(float(min_b["B_logp_gain_vs_nrem"]), 4),
            },
            "peak_cuda_allocated_gb": round(float(rem.get("memory", {}).get("part_peak_cuda_allocated_bytes", 0)) / (1024**3), 2),
        }

    if wg_d is not None and isinstance(wg_d.get("weight_geometry"), dict):
        wg = wg_d["weight_geometry"]
        o_arm = wg["arms"]["ortho"]
        u_arm = wg["arms"]["unprojected"]
        o_projs = o_arm["projections"]
        u_projs = u_arm["projections"]
        o_ad_ang = [min(p["adapter"]["principal_angles_deg"]) for p in o_projs]
        u_ad_ang = [min(p["adapter"]["principal_angles_deg"]) for p in u_projs]
        o_ad_bg = statistics.mean(p["adapter"]["bg_energy_fraction"] for p in o_projs)
        u_ad_bg = statistics.mean(p["adapter"]["bg_energy_fraction"] for p in u_projs)
        o_st_bg = statistics.mean(p["stored"]["bg_energy_fraction"] for p in o_projs)
        u_st_bg = statistics.mean(p["stored"]["bg_energy_fraction"] for p in u_projs)
        o_l32_max = statistics.mean(max(p["stored"]["leading_principal_cosines"]) for p in o_projs)
        u_l32_max = statistics.mean(max(p["stored"]["leading_principal_cosines"]) for p in u_projs)
        o_l32_mean = statistics.mean(statistics.mean(p["stored"]["leading_principal_cosines"]) for p in o_projs)
        u_l32_mean = statistics.mean(statistics.mean(p["stored"]["leading_principal_cosines"]) for p in u_projs)
        o_l32_ang = statistics.mean(
            math.degrees(math.acos(min(1.0, max(p["stored"]["leading_principal_cosines"]))))
            for p in o_projs
        )
        u_l32_ang = statistics.mean(
            math.degrees(math.acos(min(1.0, max(p["stored"]["leading_principal_cosines"]))))
            for p in u_projs
        )
        o_full_ang = statistics.mean(min(p["stored"]["principal_angles_deg"]) for p in o_projs)
        u_full_ang = statistics.mean(min(p["stored"]["principal_angles_deg"]) for p in u_projs)

        out["weight_geometry_108proj"] = {
            "n_projections": len(o_projs),
            "ortho_adapter_min_angle_mean_deg": round(statistics.mean(o_ad_ang), 4),
            "ortho_adapter_min_angle_worst_deg": round(min(o_ad_ang), 4),
            "ortho_adapter_max_deviation_from_90_deg": round(90.0 - min(o_ad_ang), 4),
            "unproj_adapter_min_angle_mean_deg": round(statistics.mean(u_ad_ang), 4),
            "ortho_adapter_bg_energy_frac": float(f"{o_ad_bg:.4e}"),
            "unproj_adapter_bg_energy_frac": round(u_ad_bg, 6),
            "ortho_stored_bg_energy_frac": round(o_st_bg, 6),
            "unproj_stored_bg_energy_frac": round(u_st_bg, 6),
            "stored_bg_leakage_reduction_ratio": round(u_st_bg / o_st_bg, 4) if o_st_bg > 0 else None,
            "ortho_stored_l32_max_cos": round(o_l32_max, 6),
            "unproj_stored_l32_max_cos": round(u_l32_max, 6),
            "stored_l32_max_cos_reduction_ratio": round(u_l32_max / o_l32_max, 4) if o_l32_max > 0 else None,
            "ortho_stored_l32_mean_cos": round(o_l32_mean, 6),
            "unproj_stored_l32_mean_cos": round(u_l32_mean, 6),
            "stored_l32_mean_cos_reduction_ratio": round(u_l32_mean / o_l32_mean, 4) if o_l32_mean > 0 else None,
            "ortho_stored_l32_angle_deg": round(o_l32_ang, 4),
            "unproj_stored_l32_angle_deg": round(u_l32_ang, 4),
            "ortho_stored_full_angle_deg": round(o_full_ang, 4),
            "unproj_stored_full_angle_deg": round(u_full_ang, 4),
            "ortho_cycle_dw_fro_norm": round(float(o_arm["sleep"]["cycle_dw_fro_norm"]), 5),
            "unproj_cycle_dw_fro_norm": round(float(u_arm["sleep"]["cycle_dw_fro_norm"]), 5),
            "ortho_sleep_bg_proj_energy_ratio": round(float(o_arm["sleep"]["bg_proj_energy_ratio"]), 6),
            "unproj_sleep_bg_proj_energy_ratio": round(float(u_arm["sleep"]["bg_proj_energy_ratio"]), 6),
            "peak_cuda_allocated_gb": round(float(wg.get("memory", {}).get("part_peak_cuda_allocated_bytes", 0)) / (1024**3), 2),
        }

    return out


def _summarize_zerobuf_factorial_wave6d(results_dir: Path) -> dict[str, Any]:
    """Summarize landed Wave 6D Controlled 2x2 Zero-Buffer Factorial Ablation runs."""
    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))
    import analyze_wave6 as aw6

    return aw6.build_wave6d_report(results_dir)["wave6d_zerobuf_factorial"]


def _summarize_one_mquake_8block(
    d_full: dict[str, Any],
    source: str,
    flagged_set: set[str],
    aw6: Any,
) -> dict[str, Any]:
    blocks_map = d_full.get("blocks") or {}
    test_ids = sorted((b for b in blocks_map.keys() if b != "dev"), key=lambda x: int(x) if x.isdigit() else 999)
    if len(test_ids) < 8:
        return {"status": "in_progress", "source": source, "n_blocks": len(test_ids)}
    active_blocks = [blocks_map[b] for b in test_ids]

    arm_order = ("base", "wake_only", "matched_nrem", "rem_sleep_wonm", "replay_lora", "memit_port", "iterative_self_edit")
    arms_summary: dict[str, Any] = {}
    for arm in arm_order:
        if not all(arm in b for b in active_blocks):
            continue
        scs = [b[arm]["score"] for b in active_blocks]
        orows = [r for s in scs for r in (s.get("origins") or [])]
        n_tot = len(orows)
        k_both = sum(1 for r in orows if r.get("both_correct") or r.get("both"))
        t_rows = [r for r in orows if r.get("stratum") == "temporal"]
        c_rows = [r for r in orows if r.get("stratum") == "counterfactual"]
        clean_rows = [r for r in orows if str(r.get("origin", "")) not in flagged_set]
        post_rows = [
            r for r in t_rows
            if len(str(r.get("effective_start") or "")) >= 7 and str(r.get("effective_start"))[:7] > "2021-04"
        ]
        pre_rows = [
            r for r in t_rows
            if len(str(r.get("effective_start") or "")) >= 7 and str(r.get("effective_start"))[:7] <= "2021-04"
        ]
        tel0 = active_blocks[0][arm].get("telemetry") or {}
        foil_rows = [f for s in scs for f in (s.get("foils") or []) if isinstance(f, dict)]
        foil_lost_orig = sum(1 for f in foil_rows if any(f.get("lost_correct") or []))
        foil_lost_q = sum(sum(1 for x in (f.get("lost_correct") or []) if x) for f in foil_rows)
        foil_base_corr_q = sum(sum(1 for x in (f.get("before") or []) if x) for f in foil_rows)
        foil_fc_orig = sum(1 for f in foil_rows if any(f.get("false_change") or []))
        arms_summary[arm] = {
            "n_origins": n_tot,
            "both_para_hits": k_both,
            "both_para_em": round(statistics.mean(float(s["both_para_em"]) for s in scs), 6),
            "mean_para_em": round(statistics.mean(float(s["mean_para_em"]) for s in scs), 6),
            "one_hop_em": round(statistics.mean(float(s["one_hop_em"]) for s in scs), 6),
            "locality_em": round(statistics.mean(float(s["locality_em"]) for s in scs), 6),
            "locality_delta": round(statistics.mean(float(s["locality_delta"]) for s in scs), 6),
            "foil_lost_origins": foil_lost_orig,
            "foil_lost_origin_rate": round(foil_lost_orig / max(1, len(foil_rows)), 6),
            "foil_lost_base_correct_answers": foil_lost_q,
            "foil_base_correct_total": foil_base_corr_q,
            "foil_false_change_origins": foil_fc_orig,
            "foil_false_change_origin_rate": round(foil_fc_orig / max(1, len(foil_rows)), 6),
            "temporal_hits": sum(1 for r in t_rows if r.get("both_correct") or r.get("both")),
            "temporal_n": len(t_rows),
            "temporal_both_para_em": round(sum(1 for r in t_rows if r.get("both_correct") or r.get("both")) / max(1, len(t_rows)), 6),
            "counterfactual_hits": sum(1 for r in c_rows if r.get("both_correct") or r.get("both")),
            "counterfactual_n": len(c_rows),
            "counterfactual_both_para_em": round(sum(1 for r in c_rows if r.get("both_correct") or r.get("both")) / max(1, len(c_rows)), 6),
            "clean_verified_hits": sum(1 for r in clean_rows if r.get("both_correct") or r.get("both")),
            "clean_verified_n": len(clean_rows),
            "clean_verified_both_para_em": round(sum(1 for r in clean_rows if r.get("both_correct") or r.get("both")) / max(1, len(clean_rows)), 6),
            "post_apr2021_hits": sum(1 for r in post_rows if r.get("both_correct") or r.get("both")),
            "post_apr2021_n": len(post_rows),
            "post_apr2021_both_para_em": round(sum(1 for r in post_rows if r.get("both_correct") or r.get("both")) / max(1, len(post_rows)), 6),
            "pre_apr2021_hits": sum(1 for r in pre_rows if r.get("both_correct") or r.get("both")),
            "pre_apr2021_n": len(pre_rows),
            "pre_apr2021_both_para_em": round(sum(1 for r in pre_rows if r.get("both_correct") or r.get("both")) / max(1, len(pre_rows)), 6),
            "contrastive_reference_bytes": tel0.get("contrastive_reference_bytes"),
        }

    champion = (d_full.get("calibration") or {}).get("strongest_editor")
    comparators = ("matched_nrem", "wake_only", "replay_lora", "memit_port", "iterative_self_edit")
    block_tests: dict[str, Any] = {}
    primary_raw_ps: dict[str, float] = {}
    for comp in comparators:
        if comp not in arms_summary:
            continue
        em_d = [float(b["rem_sleep_wonm"]["score"]["both_para_em"]) - float(b[comp]["score"]["both_para_em"]) for b in active_blocks]
        loc_d = [float(b["rem_sleep_wonm"]["score"]["locality_em"]) - float(b[comp]["score"]["locality_em"]) for b in active_blocks]
        tmp_d = [
            float(b["rem_sleep_wonm"]["score"]["strata"]["temporal"]["both_para_em"])
            - float(b[comp]["score"]["strata"]["temporal"]["both_para_em"])
            for b in active_blocks
        ]
        cf_d = [
            float(b["rem_sleep_wonm"]["score"]["strata"]["counterfactual"]["both_para_em"])
            - float(b[comp]["score"]["strata"]["counterfactual"]["both_para_em"])
            for b in active_blocks
        ]
        em_st = aw6.exact_sign_test_two_sided(em_d)
        loc_st = aw6.exact_sign_test_two_sided(loc_d)
        block_tests[comp] = {
            "em_diff_pp": round(100.0 * statistics.mean(em_d), 2),
            "em_sign_test": em_st,
            "em_sign_flip_perm": aw6.exact_sign_flip_perm_two_sided(em_d),
            "temporal_diff_pp": round(100.0 * statistics.mean(tmp_d), 2),
            "counterfactual_diff_pp": round(100.0 * statistics.mean(cf_d), 2),
            "loc_diff_pp": round(100.0 * statistics.mean(loc_d), 2),
            "loc_sign_test": loc_st,
            "loc_sign_flip_perm": aw6.exact_sign_flip_perm_two_sided(loc_d),
        }
        if comp in ("matched_nrem", champion):
            primary_raw_ps[comp] = em_st["p_two_sided"]

    holm_primary = aw6.holm_bonferroni(primary_raw_ps, family_size=2)
    for comp, hp in holm_primary.items():
        block_tests[comp]["holm_p"] = hp

    parity_ok = True
    for b in active_blocks:
        lt = b["rem_sleep_wonm"].get("telemetry") or {}
        rt = b["matched_nrem"].get("telemetry") or {}
        for k in ("total_update_tokens", "total_gradient_steps", "optimizer_steps", "supervised_tokens", "decoded_positions", "public_sha256"):
            if lt.get(k) != rt.get(k):
                parity_ok = False

    rem_ref_b = arms_summary.get("rem_sleep_wonm", {}).get("contrastive_reference_bytes") or 0
    iter_ref_b = arms_summary.get("iterative_self_edit", {}).get("contrastive_reference_bytes") or 0
    ref_ratio = round(iter_ref_b / rem_ref_b, 2) if (rem_ref_b > 0 and iter_ref_b > 0) else None

    return {
        "status": "complete",
        "source": source,
        "model": d_full.get("model", "unknown"),
        "n_blocks": len(test_ids),
        "n_edits": 96,
        "n_paraphrases": 192,
        "champion_editor": champion,
        "matched_nrem_parity": parity_ok,
        "contrastive_state_ratio_iter_over_rem": ref_ratio,
        "arms": arms_summary,
        "block_level_tests_vs_rem": block_tests,
    }


def _summarize_wave6b_mquake(results_dir: Path) -> dict[str, Any]:
    """
    Fast exact summary of Wave 6B MQuAKE-Remastered 8-block sealed test sets
    (`mquake_smollm2_1p7b_8blocks_v11.json` and `mquake_qwen3_4b_8blocks_v11.json`,
    96 distinct edits / 192 paraphrases across 8 shared blocks = 192 model-by-edit
    observations) plus joint 8-block dual-family resampling and dev calibration.
    """
    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))
    import analyze_wave6 as aw6

    fn_full = "mquake_smollm2_1p7b_8blocks_v11.json"
    fn_qfull = "mquake_qwen3_4b_8blocks_v11.json"
    fn_qdev = "mquake_qwen3_4b_dev_v11.json"
    d_full = _load_optional_json(results_dir / fn_full)
    d_qfull = _load_optional_json(results_dir / fn_qfull)
    d_qdev = _load_optional_json(results_dir / fn_qdev)
    if d_full is None:
        return {"status": "pending", "source": f"results/{fn_full}"}

    adj_meta = aw6.load_mquake_adjudication_metadata(aw6.DEFAULT_MQUAKE_BLOCKS_PATH)
    flagged_set = set(adj_meta.get("flagged_origins") or [])

    smol_sum = _summarize_one_mquake_8block(d_full, f"results/{fn_full}", flagged_set, aw6)
    if smol_sum.get("status") != "complete":
        return smol_sum

    qwen_8b_sum: dict[str, Any] | None = None
    dual_joint_meta: dict[str, Any] | None = None
    if d_qfull is not None:
        qwen_8b_sum = _summarize_one_mquake_8block(d_qfull, f"results/{fn_qfull}", flagged_set, aw6)
        if qwen_8b_sum.get("status") == "complete":
            dual_raw = aw6.analyze_wave6b_dual_family_meta(
                {
                    "mquake_smollm2_1p7b_8blocks_v11": (f"results/{fn_full}", d_full),
                    "mquake_qwen3_4b_8blocks_v11": (f"results/{fn_qfull}", d_qfull),
                },
                flagged_origins=flagged_set,
                blocks_path=aw6.DEFAULT_MQUAKE_BLOCKS_PATH,
            )
            if dual_raw.get("status") == "complete":
                dual_joint_meta = {
                    "status": "complete",
                    "analysis_source": "results/wave6b_mquake_dual_8blocks_analysis.json",
                    "design_label": dual_raw["design_label"],
                    "resampling_unit": dual_raw["resampling_unit"],
                    "n_shared_blocks": dual_raw["n_shared_blocks"],
                    "n_distinct_edits": dual_raw["n_distinct_edits"],
                    "n_model_by_edit_observations": dual_raw["n_model_by_edit_observations"],
                    "n_model_by_paraphrase_observations": dual_raw["n_model_by_paraphrase_observations"],
                    "models": dual_raw["models"],
                    "all_matched_nrem_parity_passed": dual_raw["all_matched_nrem_parity_passed"],
                    "joint_8block_paired_tests_5comp_holm": {
                        comp: {
                            "em_mean_pp": round(100.0 * (entry["both_para_em"]["bootstrap_95ci"]["mean"] or 0.0), 2),
                            "em_ci95_pp": [
                                round(100.0 * (entry["both_para_em"]["bootstrap_95ci"]["ci95_lo"] or 0.0), 2),
                                round(100.0 * (entry["both_para_em"]["bootstrap_95ci"]["ci95_hi"] or 0.0), 2),
                            ],
                            "em_sign_test": entry["both_para_em"]["sign_test"],
                            "em_holm_p_5comp": entry["both_para_em"]["holm_p"],
                            "loc_mean_pp": round(100.0 * (entry["locality"]["bootstrap_95ci"]["mean"] or 0.0), 2),
                            "loc_sign_test": entry["locality"]["sign_test"],
                            "loc_holm_p_5comp": entry["locality"]["holm_p"],
                            "temporal_diff_pp": entry["temporal_diff_pp"],
                            "counterfactual_diff_pp": entry["counterfactual_diff_pp"],
                        }
                        for comp, entry in dual_raw["joint_8block_paired_tests_5comp_holm"].items()
                    },
                }

    qwen_dev_summary: dict[str, Any] | None = None
    if d_qdev is not None and isinstance((d_qdev.get("blocks") or {}).get("dev"), dict):
        qb = d_qdev["blocks"]["dev"]
        qwen_dev_summary = {
            "source": f"results/{fn_qdev}",
            "model": d_qdev.get("model", "Qwen/Qwen3-4B"),
            "scope": "Dev calibration baseline (12 edits, NOT confirmatory test blocks)",
            "arms": {
                a: {
                    "both_para_em": round(float(qb[a]["score"]["both_para_em"]), 6),
                    "temporal_both_para_em": round(float(qb[a]["score"]["strata"]["temporal"]["both_para_em"]), 6),
                    "counterfactual_both_para_em": round(float(qb[a]["score"]["strata"]["counterfactual"]["both_para_em"]), 6),
                    "one_hop_em": round(float(qb[a]["score"]["one_hop_em"]), 6),
                    "locality_em": round(float(qb[a]["score"]["locality_em"]), 6),
                    "locality_delta": round(float(qb[a]["score"]["locality_delta"]), 6),
                }
                for a in ("base", "matched_nrem", "rem_sleep_wonm", "replay_lora", "memit_port", "iterative_self_edit")
                if a in qb
            },
        }

    return {
        **smol_sum,
        "analysis_source": (
            "results/wave6b_mquake_dual_8blocks_analysis.json"
            if dual_joint_meta is not None
            else "results/wave6b_mquake_smollm2_8blocks_analysis.json"
        ),
        "qwen3_4b_8blocks_v11": qwen_8b_sum,
        "dual_family_joint_8block_meta": dual_joint_meta,
        "qwen3_4b_dev_v11": qwen_dev_summary,
    }


def _summarize_wave6a_donor_pilots(results_dir: Path) -> dict[str, Any]:
    """
    Fast exact summary of dual-family Wave 6A Cross-Epoch Donor Weight-Swap
    pilots (`cross_epoch_donor_smollm2_1_7b_pilot_v12.json` and
    `cross_epoch_donor_qwen3_4b_pilot_v12.json`).
    """
    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))
    import analyze_wave6 as aw6

    files = (
        ("smollm2_1_7b_pilot_v12", "cross_epoch_donor_smollm2_1_7b_pilot_v12.json"),
        ("qwen3_4b_pilot_v12", "cross_epoch_donor_qwen3_4b_pilot_v12.json"),
    )
    runs: dict[str, Any] = {}
    for key, fn in files:
        d = _load_optional_json(results_dir / fn)
        if d is None:
            continue
        rep = aw6.analyze_wave6a_donor(d, f"results/{fn}")
        c_tbl = rep["paired_8world_causal_table"]["arms"]
        p_tests = rep["paired_world_tests"]
        ds_c2_flips = p_tests["donor_swap_flip_cycle2"]["direct"]
        ds_c5_flips = p_tests["donor_swap_flip_cycle5"]["direct"]
        ds_kl = (c_tbl.get("donor_swap_rem", {}).get("wt_kl_c5") or {}).get("mean")
        rp_kl = (c_tbl.get("replay_lora", {}).get("wt_kl_c5") or {}).get("mean")
        kl_ratio = round(rp_kl / ds_kl, 2) if (ds_kl and rp_kl and ds_kl > 0) else None
        runs[key] = {
            "source": f"results/{fn}",
            "model": rep.get("model"),
            "n_worlds": rep.get("n_completed_worlds"),
            "parity_passed": rep["handoff_and_budget_parity"]["passed"],
            "donor_swap_c2_flip_pp": round(100.0 * (ds_c2_flips["bootstrap_95ci"]["mean"] or 0.0), 2),
            "donor_swap_c5_donor_em_pct": c_tbl["donor_swap_rem"]["cycle5_direct_donor_em_pct"],
            "donor_swap_c5_orig_em_pct": c_tbl["donor_swap_rem"]["cycle5_direct_original_em_pct"],
            "donor_swap_c2_to_c5_same_hit": c_tbl["donor_swap_rem"]["c2_to_c5_same_hit_retention_direct"],
            "donor_swap_c5_fano_bits": c_tbl["donor_swap_rem"]["theorem7_c5_direct"]["fano_mi_bits"],
            "intact_c2_orig_em_pct": c_tbl["intact_rem"]["cycle2_direct_original_em_pct"],
            "intact_c5_orig_em_pct": c_tbl["intact_rem"]["cycle5_direct_original_em_pct"],
            "controls_c5_max_em_pct": max(
                float(c_tbl[a]["cycle5_direct_original_em_pct"] or 0.0)
                for a in ("matched_nrem", "erased_base_rem", "replay_lora")
                if a in c_tbl
            ),
            "donor_swap_c5_wt_kl": ds_kl,
            "replay_lora_c5_wt_kl": rp_kl,
            "kl_ratio_replay_over_donor": kl_ratio,
            "c5_donor_flip_sign_p": ds_c5_flips["sign_test"]["p_two_sided"],
            "erased_passes_thm7_bound": p_tests["erased_channel_null_cycle5_direct"]["passes_prespecified_1_over_k_plus_5pp"],
        }

    return {
        "status": "complete" if len(runs) == 2 else ("partial" if runs else "pending"),
        "n_families": len(runs),
        "runs": runs,
    }


def _summarize_wave6a_donor_8worlds(results_dir: Path) -> dict[str, Any]:
    """
    Auto-pickup summary of confirmatory 8-world Wave 6A v1.3 Cross-Epoch Donor
    Weight-Swap archives (SmolLM2-1.7B now, plus Qwen3-4B once landed).
    """
    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))
    import analyze_wave6 as aw6

    cached = _load_optional_json(results_dir / "wave6e_sleepcode_v4_analysis.json")
    cached_runs = ((cached or {}).get("wave6a_cross_epoch_donor") or {}).get("runs") or {}

    files = (
        ("smollm2_1_7b_8worlds_v13", "cross_epoch_donor_smollm2_1_7b_8worlds_v13.json"),
        ("qwen3_4b_8worlds_v13", "cross_epoch_donor_qwen3_4b_8worlds_v13.json"),
    )
    runs: dict[str, Any] = {}
    for key, fn in files:
        d = _load_optional_json(results_dir / fn)
        if d is None or not d.get("complete"):
            continue
        stem = Path(fn).stem
        rep = cached_runs.get(stem) if isinstance(cached_runs.get(stem), dict) else aw6.analyze_wave6a_donor(d, f"results/{fn}")
        c_tbl = rep["paired_8world_causal_table"]["arms"]
        p_tests = rep["paired_world_tests"]
        ds_c2 = p_tests["donor_swap_flip_cycle2"]["direct"]
        ds_c5 = p_tests["donor_swap_flip_cycle5"]["direct"]
        in_c5 = p_tests["intact_vs_matched_nrem_cycle5"]["direct"]
        ds_kl = (c_tbl.get("donor_swap_rem", {}).get("wt_kl_c5") or {}).get("mean")
        rp_kl = (c_tbl.get("replay_lora", {}).get("wt_kl_c5") or {}).get("mean")
        kl_ratio = round(rp_kl / ds_kl, 2) if (ds_kl and rp_kl and ds_kl > 0) else None
        so = rep.get("paired_same_origin_switches") or {}
        runs[key] = {
            "source": f"results/{fn}",
            "model": rep.get("model"),
            "n_worlds": rep.get("n_completed_worlds"),
            "parity_passed": rep["handoff_and_budget_parity"]["passed"],
            "intact_c2_orig_em_pct": c_tbl["intact_rem"]["cycle2_direct_original_em_pct"],
            "intact_c5_orig_em_pct": c_tbl["intact_rem"]["cycle5_direct_original_em_pct"],
            "intact_c5_para_em_pct": c_tbl["intact_rem"]["cycle5_para_original_em_pct"],
            "intact_c2_to_c5_same_hit": c_tbl["intact_rem"]["c2_to_c5_same_hit_retention_direct"],
            "donor_swap_c2_donor_em_pct": c_tbl["donor_swap_rem"]["cycle2_direct_donor_em_pct"],
            "donor_swap_c5_donor_em_pct": c_tbl["donor_swap_rem"]["cycle5_direct_donor_em_pct"],
            "donor_swap_c5_para_donor_em_pct": c_tbl["donor_swap_rem"]["cycle5_para_donor_em_pct"],
            "donor_swap_c5_orig_em_pct": c_tbl["donor_swap_rem"]["cycle5_direct_original_em_pct"],
            "donor_swap_c2_to_c5_same_hit": c_tbl["donor_swap_rem"]["c2_to_c5_same_hit_retention_direct"],
            "donor_swap_c2_flip_pp": round(100.0 * (ds_c2["bootstrap_95ci"]["mean"] or 0.0), 2),
            "donor_swap_c5_flip_pp": round(100.0 * (ds_c5["bootstrap_95ci"]["mean"] or 0.0), 2),
            "donor_swap_c5_sign_p": ds_c5["sign_test"]["p_two_sided"],
            "intact_vs_nrem_c5_sign_p": in_c5["sign_test"]["p_two_sided"],
            "paired_same_origin_c2_direct": ((so.get("cycle2") or {}).get("direct") or {}).get("total_sham_orig_to_transplant_donor"),
            "paired_same_origin_c5_direct": ((so.get("cycle5") or {}).get("direct") or {}).get("total_sham_orig_to_transplant_donor"),
            "paired_same_origin_c5_para": ((so.get("cycle5") or {}).get("paraphrase") or {}).get("total_sham_orig_to_transplant_donor"),
            "donor_swap_c5_fano_bits": c_tbl["donor_swap_rem"]["theorem7_c5_direct"]["fano_mi_bits"],
            "donor_swap_c5_wt_kl": ds_kl,
            "replay_lora_c5_wt_kl": rp_kl,
            "kl_ratio_replay_over_donor": kl_ratio,
            "erased_passes_thm7_bound": p_tests["erased_channel_null_cycle5_direct"]["passes_prespecified_1_over_k_plus_5pp"],
        }
    return {
        "status": "complete" if len(runs) == 2 else ("partial" if runs else "pending"),
        "n_families": len(runs),
        "runs": runs,
    }


def _summarize_sleep_code_v4(results_dir: Path) -> dict[str, Any]:
    """
    Exact summary of Powered Sleep-Code v4 (24 disjoint repos, 48 frozen tasks,
    Qwen3-4B) including repo-clustered paired tests and token-exposure audit.
    """
    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))
    import analyze_wave6 as aw6

    fn = "sleep_code_v4_qwen3_4b_24repos.json"
    d = _load_optional_json(results_dir / fn)
    if d is None or not isinstance(d.get("arms"), dict):
        return {"status": "pending", "source": f"results/{fn}"}
    cached = _load_optional_json(results_dir / "wave6e_sleepcode_v4_analysis.json")
    cached_sc = (((cached or {}).get("sleep_code_v4") or {}).get("runs") or {}).get(Path(fn).stem)
    rep = cached_sc if isinstance(cached_sc, dict) else aw6.analyze_sleep_code_v4(d, f"results/{fn}")
    arms = rep.get("arms") or {}
    paired = rep.get("paired_repo_clustered_tests_vs_rem") or {}
    vs_nrem = paired.get("matched_nrem_ast_gated") or {}
    vs_wake = paired.get("wake_only") or {}
    rem_a = arms.get("rem_sleep_wonm") or {}
    nrem_a = arms.get("matched_nrem_ast_gated") or {}
    rem_tok = sum(
        int((ev.get("phase_budget") or {}).get("supervised_token_exposures", 0))
        for ev in (d["arms"]["rem_sleep_wonm"].get("sleep_events") or [])
    )
    nrem_tok = sum(
        int((ev.get("phase_budget") or {}).get("supervised_token_exposures", 0))
        for ev in (d["arms"]["matched_nrem_ast_gated"].get("sleep_events") or [])
    )
    tok_excess_pct = round(100.0 * (rem_tok - nrem_tok) / nrem_tok, 2) if nrem_tok > 0 else None
    st_nrem = vs_nrem.get("repo_cluster_sign_test") or {}
    ci_nrem = vs_nrem.get("repo_cluster_bootstrap_95ci") or {}
    st_wake = vs_wake.get("repo_cluster_sign_test") or {}
    return {
        "status": "complete",
        "source": f"results/{fn}",
        "model": rep.get("model"),
        "n_repos": rep.get("n_repos"),
        "n_tasks_total": rep.get("n_frozen_tasks"),
        "nrem_ast_parity_passed": bool((rep.get("matched_nrem_ast_parity") or {}).get("passed", False)),
        "rem_passed_48": rem_a.get("total_passed"),
        "nrem_passed_48": nrem_a.get("total_passed"),
        "wake_passed_48": (arms.get("wake_only") or {}).get("total_passed"),
        "base_passed_48": (arms.get("base") or {}).get("total_passed"),
        "rem_humaneval_p2_pct": rem_a.get("humaneval_p2_pct"),
        "rem_wt_kl_p2": rem_a.get("wt_kl_p2"),
        "nrem_wt_kl_p2": nrem_a.get("wt_kl_p2"),
        "rem_supervised_tokens": rem_tok,
        "nrem_supervised_tokens": nrem_tok,
        "rem_token_excess_pct": tok_excess_pct,
        "vs_nrem_sign_p": st_nrem.get("p_two_sided"),
        "vs_nrem_wtl": f"{st_nrem.get('positive', 0)}W/{st_nrem.get('ties', 0)}T/{st_nrem.get('negative', 0)}L",
        "vs_nrem_ci95_pp": [
            round(100.0 * float(ci_nrem.get("ci95_lo", 0.0)), 2),
            round(100.0 * float(ci_nrem.get("ci95_hi", 0.0)), 2),
        ],
        "vs_wake_sign_p": st_wake.get("p_two_sided"),
        "vs_wake_holm_p": vs_wake.get("holm_p"),
        "statistically_inconclusive_vs_nrem": True,
    }


def _summarize_natural_5schema_qwen3_4b(results_dir: Path) -> dict[str, Any]:
    """
    Summarize Wave 5F Cross-Backbone Qwen3-4B 5-Schema Natural-Language REM
    (`rem_sleep_natural_5schema_qwen_qwen3-4b_s42.json`, uncalibrated default
    sleep_lr = 2e-4).
    """
    fn = "rem_sleep_natural_5schema_qwen_qwen3-4b_s42.json"
    d = _load_optional_json(results_dir / fn)
    if d is None:
        return {"status": "pending", "source": f"results/{fn}"}

    arms_d = d.get("arms") or {}
    if "rem_sleep_wonm" not in arms_d or "nrem_sleep_only" not in arms_d:
        return {"status": "incomplete", "source": f"results/{fn}"}

    rem_ev = arms_d["rem_sleep_wonm"]["eval"]
    nrem_ev = arms_d["nrem_sleep_only"]["eval"]
    rem_raw = {r["chain_id"]: r for r in rem_ev.get("raw_generations", [])}
    nrem_raw = {r["chain_id"]: r for r in nrem_ev.get("raw_generations", [])}

    elig_ids = sorted(c for c, r in rem_raw.items() if r.get("rem_split") == "rem_eligible_20")
    cons_ids = sorted(c for c, r in rem_raw.items() if r.get("rem_split") == "rem_eligible_20" and r.get("synthesized"))
    held_ids = sorted(c for c, r in rem_raw.items() if r.get("rem_split") == "rem_heldout_10")

    def _pair_mc(ids: list[int], mode: str) -> dict[str, Any]:
        r_hits = sum(1 for c in ids if rem_raw[c][mode]["exact_match"])
        n_hits = sum(1 for c in ids if nrem_raw[c][mode]["exact_match"])
        b10 = sum(1 for c in ids if rem_raw[c][mode]["exact_match"] and not nrem_raw[c][mode]["exact_match"])
        c01 = sum(1 for c in ids if nrem_raw[c][mode]["exact_match"] and not rem_raw[c][mode]["exact_match"])
        return {
            "n": len(ids),
            "rem_hits": r_hits,
            "nrem_hits": n_hits,
            "rem_pct": round(100.0 * r_hits / max(1, len(ids)), 2),
            "nrem_pct": round(100.0 * n_hits / max(1, len(ids)), 2),
            "mcnemar_exact": mcnemar_exact(b10, c01),
        }

    s2 = arms_d["rem_sleep_wonm"]["sleep_events"][1]
    ra = s2.get("rem_audit") or {}
    cfg = d.get("config") or {}
    arms_summary = {}
    for arm_name, ad in arms_d.items():
        ev = ad["eval"]
        arms_summary[arm_name] = {
            "hop1_ab_em_pct": ev.get("hop1_ab_em"),
            "hop2_bc_em_pct": ev.get("hop2_bc_em"),
            "direct_ac_eligible_20_pct": (ev.get("direct_ac_em") or {}).get("rem_eligible_20"),
            "direct_ac_consolidated_pct": (ev.get("direct_ac_em") or {}).get("rem_consolidated"),
            "para_ac_eligible_20_pct": (ev.get("unseen_para_ac_em") or {}).get("rem_eligible_20"),
            "para_ac_consolidated_pct": (ev.get("unseen_para_ac_em") or {}).get("rem_consolidated"),
            "direct_ac_heldout_10_pct": (ev.get("direct_ac_em") or {}).get("rem_heldout_10"),
            "para_ac_heldout_10_pct": (ev.get("unseen_para_ac_em") or {}).get("rem_heldout_10"),
            "known_f1": ev.get("known_f1"),
            "mmlu_acc": ev.get("mmlu_acc"),
            "wt_ppl": ev.get("wt_ppl"),
            "wt_kl": ev.get("wt_kl"),
        }

    return {
        "status": "complete",
        "source": f"results/{fn}",
        "model": d.get("model", "Qwen/Qwen3-4B"),
        "seed": int(d.get("seed", 42)),
        "sleep_lr": cfg.get("sleep_lr"),
        "calibration_caveat": (
            "Ran under uncalibrated default sleep_lr=2e-4 (2x the 1e-4 calibrated for Qwen3-4B 2-hop/3-hop REM), "
            "causing Cycle-1 Hop-1 A->B retention to drop to 16.67% across REM, NREM, and LoRA while the blind "
            "Theorem 6 router remained fail-closed at 0.0% FCR (0/50)."
        ),
        "arms": arms_summary,
        "sleep2_router_audit": {
            "n_probed": int(ra.get("n_probed", 70)),
            "n_true_probed": int(ra.get("n_true_probed", 20)),
            "n_distractors_probed": int(ra.get("n_hard_same_schema_probed", 25)) + int(ra.get("n_code_probed", 25)),
            "n_accepted": int(ra.get("n_accepted", 0)),
            "n_true_accepted": int(ra.get("n_true_accepted", 0)),
            "n_true_joint_exact": int(ra.get("n_true_joint_exact", 0)),
            "n_hard_same_schema_false": int(ra.get("n_hard_same_schema_false", 0)),
            "n_code_false": int(ra.get("n_code_false", 0)),
            "false_chain_rate_pct": ra.get("false_chain_rate_pct"),
            "rem_precision_pct": ra.get("rem_precision_pct"),
            "rem_recall_pct": ra.get("rem_recall_pct"),
            "accepted_schema_routing_acc_pct": ra.get("accepted_schema_routing_acc_pct"),
        },
        "paired_mcnemar_vs_nrem": {
            "eligible_20_direct": _pair_mc(elig_ids, "direct"),
            "eligible_20_paraphrase": _pair_mc(elig_ids, "paraphrase"),
            "consolidated_3_direct": _pair_mc(cons_ids, "direct"),
            "consolidated_3_paraphrase": _pair_mc(cons_ids, "paraphrase"),
            "heldout_10_direct": _pair_mc(held_ids, "direct"),
            "heldout_10_paraphrase": _pair_mc(held_ids, "paraphrase"),
        },
    }


def build_master_significance_summary(
    results_dir: Path,
    base_audit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Build the single unified machine-readable `results/master_significance_summary.json`
    aggregating all exact p-values, effect sizes, bootstrap/Wilson 95% CIs, and
    multi-seed Mean +/- SD across all 4 breakthroughs, mechanistic controls, CL
    baselines, and Frontier MoE, with automatic pickup for incoming runs.
    """
    audit = base_audit if base_audit is not None else build_statistical_audit(results_dir)
    roc = _load_optional_json(results_dir / "sensitivity_roc_audit.json")
    thm5 = _load_optional_json(results_dir / "theorem5_depth3_ablation.json")
    nat5 = _load_optional_json(results_dir / "natural_5schema_3seed_audit.json")
    bcl = _load_optional_json(results_dir / "baselines_cl_analysis.json")
    zb_upg = _load_optional_json(results_dir / "zerobuf_v2_upgraded_smollm2-1.7b_n900.json")
    gem_wt = _load_optional_json(results_dir / "wonm_sleep_moe_v2_gemma4-26b-a4b_n500_stress.json")
    gem_ch = _load_optional_json(results_dir / "wonm_sleep_moe_v2_gemma4-26b-a4b_n500_chat_kl.json")
    q30 = _load_optional_json(results_dir / "wonm_sleep_moe_v2_qwen3-30b-a3b_n1000_stress.json")

    n10k_pickup = _auto_pickup_n10k_horizon(results_dir)
    gemma4_ortho_pickup = _auto_pickup_gemma4_ortho(results_dir)
    mech_summary = _summarize_mechanistic_causal(results_dir)
    thm6_replay = _summarize_theorem6_replay(results_dir)
    code_v32_summary = _summarize_code_schema_v32(results_dir)
    zb_3seed_summary = _summarize_zerobuf_3seed(results_dir)
    zb_q1800_summary = _summarize_zerobuf_qwen3_n1800(results_dir)
    qwen3_3hop_summary = _summarize_qwen3_3hop_thm5(results_dir)
    smol5k_3seed_summary = _summarize_smollm2_n5000_3seed(results_dir)
    mech_qwen3_summary = _summarize_mechanistic_qwen3_4b(results_dir)
    w6d_fact_summary = _summarize_zerobuf_factorial_wave6d(results_dir)
    w6b_mquake_summary = _summarize_wave6b_mquake(results_dir)
    w6a_donor_summary = _summarize_wave6a_donor_pilots(results_dir)
    w6a_donor_8w_summary = _summarize_wave6a_donor_8worlds(results_dir)
    sleep_code_v4_summary = _summarize_sleep_code_v4(results_dir)
    nat5_qwen3_summary = _summarize_natural_5schema_qwen3_4b(results_dir)
    if isinstance(mech_summary, dict):
        mech_summary["qwen3_4b_wave5d"] = mech_qwen3_summary

    # Upgraded SmolLM2 ZeroBuf exact Fisher comparison vs earlier recipe (Cycle-2 kept J >= 0.40)
    zb_upg_summary: dict[str, Any] | None = None
    if zb_upg is not None:
        upg_o = zb_upg["trajectories"]["sleep_ortho_zerobuf_contrastive"]
        upg_rt = upg_o["sleep_events"][1]["recovery_telemetry"]
        upg_k = int(round(float(upg_rt["kept_pct_jaccard_ge_040"]) * int(upg_rt["n_kept"]) / 100.0))
        upg_n = int(upg_rt["n_kept"])
        zb_upg_summary = {
            "source": "results/zerobuf_v2_upgraded_smollm2-1.7b_n900.json",
            "stored_prompt_bytes": int(upg_o["stored_prompt_bytes"]),
            "cycle2_kept_j40_k": upg_k,
            "cycle2_kept_j40_n": upg_n,
            "cycle2_kept_j40_pct": round(100.0 * upg_k / max(1, upg_n), 2),
            "wilson_95ci_pct": [round(100.0 * x, 2) for x in wilson_ci(upg_k, upg_n)],
            "fisher_vs_earlier_17_of_105": fishers_exact_2x2(upg_k, upg_n - upg_k, 17, 105 - 17),
            "endpoint": upg_o["points"][-1],
        }

    # Frontier MoE static baselines + auto-pickup Wave 4B Ortho
    moe_summary: dict[str, Any] = {"gemma4_chat_ortho": gemma4_ortho_pickup}
    if gem_wt is not None and gem_ch is not None:
        gw_end = gem_wt["trajectories"]["v2_sleep_moe_kl"]["points"][-1]
        gc_end = gem_ch["trajectories"]["v2_sleep_moe_kl"]["points"][-1]
        moe_summary["gemma4_26b_raw_vs_chat_kl"] = {
            "raw_wt_new_f1": gw_end["new_f1"],
            "chat_kl_new_f1": gc_end["new_f1"],
            "new_f1_delta_pp": round(gc_end["new_f1"] - gw_end["new_f1"], 2),
            "raw_wt_kl_domain_scoped": gw_end["wt_kl"],
            "chat_kl_domain_scoped": gc_end["wt_kl"],
            "cross_domain_kl_directly_comparable": False,
        }
    if q30 is not None:
        q30_sl = q30["trajectories"]["v2_sleep_moe_kl"]["points"][-1]
        q30_ns = q30["trajectories"]["v1_moe_hard_c1"]["points"][-1]
        moe_summary["qwen3_30b_a3b_n1000"] = {
            "sleep_new_f1": q30_sl["new_f1"],
            "hard_c1_new_f1": q30_ns["new_f1"],
            "new_f1_delta_pp": round(q30_sl["new_f1"] - q30_ns["new_f1"], 2),
            "sleep_mmlu_acc": q30_sl["mmlu_acc"],
        }

    # Continual-learning baselines (N=1,000 + N=2,000 + auto-pickup multiseed N=1,000)
    cl_summary: dict[str, Any] = {"status": "pending"}
    if bcl is not None:
        n1k_key = "baselines_cl_head2head_smollm2-1.7b_n1000"
        n2k_key = "baselines_cl_head2head_smollm2-1.7b_n2000"
        cl_summary = {
            "status": "complete",
            "source": "results/baselines_cl_analysis.json",
            "n_runs": int(bcl.get("n_runs", 0)),
            "n1000_5arm": {
                "final_comparison": bcl["runs"][n1k_key]["final_comparison"],
                "pareto_4obj_frontier": bcl["runs"][n1k_key]["pareto_4obj_accuracy_kl"]["pareto_frontier"],
                "ranking_by_ps_harmonic_mean": bcl["runs"][n1k_key]["ranking_by_ps_harmonic_mean"],
            }
            if n1k_key in bcl.get("runs", {})
            else None,
            "n2000_3arm_extreme_horizon": (bcl.get("extreme_horizon_n2000") or {}).get("runs", {}).get(n2k_key),
            "multiseed_n1000_auto_pickup": bcl.get("multiseed_n1000_summary"),
            "multiseed_n2000_auto_pickup": bcl.get("multiseed_n2000_summary"),
        }

    # Build flat headline p-values table across all breakthroughs & controls
    headline_p_values: list[dict[str, Any]] = []
    ba = audit["breakthrough_a_ortho_sleep_30cycles"]
    headline_p_values.append(
        {
            "id": "ortho_sleep_20cyc_vs_unprojected",
            "track": "Breakthrough A (Ortho-Sleep)",
            "comparison": "Ortho-Sleep vs unprojected SVD+KL (20 matched checkpoints)",
            "test": "Wilcoxon signed-rank (independent-checkpoint reference)",
            "n_or_scope": "20 cycles (Qwen3 N=5,000 + SmolLM2 N=3,000)",
            "effect_size": f"mean KL reduction {ba['pooled_20_cycles_vs_unprojected_svd_kl']['mean_diff']:.5f} (2.60x Qwen3 endpoint)",
            "p_value": ba["pooled_20_cycles_vs_unprojected_svd_kl"]["p_wilcoxon_two_sided"],
            "source": "results/statistical_significance_audit.json",
        }
    )
    headline_p_values.append(
        {
            "id": "ortho_sleep_30cyc_vs_soft_rollover",
            "track": "Breakthrough A (Ortho-Sleep)",
            "comparison": "Ortho-Sleep vs v1_soft_rollover (30 matched checkpoints)",
            "test": "Wilcoxon signed-rank (independent-checkpoint reference)",
            "n_or_scope": "30 cycles (Qwen3 N=5,000 + SmolLM2 N=3,000, N=5,000)",
            "effect_size": f"mean KL reduction {ba['pooled_30_cycles_vs_v1_soft_rollover']['mean_diff']:.5f} (+5.97 pp MMLU SmolLM2 N=5,000)",
            "p_value": ba["pooled_30_cycles_vs_v1_soft_rollover"]["p_wilcoxon_two_sided"],
            "source": "results/statistical_significance_audit.json",
        }
    )
    if smol5k_3seed_summary.get("is_complete_3seed"):
        s5_a = smol5k_3seed_summary["arms"]
        s5_o = s5_a["v2_ortho_sleep_kl"]
        s5_r = s5_a["v1_soft_rollover"]
        s5_c = smol5k_3seed_summary["comparisons_ortho_vs_rollover"]
        s5_p30 = smol5k_3seed_summary["pooled_30checkpoint_sequential_sign_tests"]
        headline_p_values.append(
            {
                "id": "ortho_smollm2_n5000_3seed_30cycle_kl",
                "track": "Breakthrough A 3-Seed Horizon (SmolLM2-1.7B N = 5,000, 765.95% Cap, s42/s123/s777)",
                "comparison": "Ortho-Sleep vs v1_soft_rollover across 3 full seeds (30 pooled checkpoints = 10 cycles x 3 seeds)",
                "test": "Exact 2^30 two-sided binomial sign test (30/30 wins on Exact KL and WT PPL; sequential-checkpoint reference)",
                "n_or_scope": (
                    f"30 seed-cycle checkpoints across 3 seeds (3/3 endpoint seed wins on MMLU, Known-150, WT PPL, and Exact KL; "
                    f"max bg_ratio {s5_c['max_bg_proj_energy_ratio_all_sleeps']:.6f} across {s5_c['n_sleep_events_total']} Sleeps)"
                ),
                "effect_size": (
                    f"MMLU {s5_o['mmlu_acc']['mean']:.2f} +/- {s5_o['mmlu_acc']['sd']:.2f}% vs "
                    f"{s5_r['mmlu_acc']['mean']:.2f} +/- {s5_r['mmlu_acc']['sd']:.2f}% (+{s5_c['mmlu_delta_pp']:.2f} pp, 3/3 seeds), "
                    f"Known {s5_o['known_f1']['mean']:.2f} +/- {s5_o['known_f1']['sd']:.2f}% vs "
                    f"{s5_r['known_f1']['mean']:.2f} +/- {s5_r['known_f1']['sd']:.2f}% (+{s5_c['known_f1_delta_pp']:.2f} pp, 3/3 seeds), "
                    f"KL {s5_o['wt_kl']['mean']:.5f} +/- {s5_o['wt_kl']['sd']:.5f} vs "
                    f"{s5_r['wt_kl']['mean']:.5f} +/- {s5_r['wt_kl']['sd']:.5f} ({s5_c['kl_ratio_of_means']:.2f}x lower, 30/30 wins), "
                    f"PPL {s5_o['wt_ppl']['mean']:.3f} vs {s5_r['wt_ppl']['mean']:.3f} (30/30 wins); "
                    f"honest trade-off: {s5_c['new_f1_delta_pp']:+.2f} pp NEW ({s5_o['new_f1']['mean']:.2f} +/- {s5_o['new_f1']['sd']:.2f}% vs "
                    f"{s5_r['new_f1']['mean']:.2f} +/- {s5_r['new_f1']['sd']:.2f}%), {s5_c['time_ratio_mean']:.2f}x runtime, +{s5_c['vram_delta_gb_mean']:.2f} GB VRAM"
                ),
                "p_value": s5_p30["wt_kl_reduction"]["p_sign_two_sided"],
                "source": "results/ortho_sleep_smollm2-1.7b_n5000_head2head.json",
            }
        )
    if zb_upg_summary is not None:
        headline_p_values.append(
            {
                "id": "zerobuf_upgraded_cycle2_j40",
                "track": "Breakthrough B (Ortho-ZeroBuf)",
                "comparison": "Upgraded vs earlier SmolLM2 ZeroBuf Cycle-2 kept J >= 0.40 (0 B prompts)",
                "test": "Exact two-sided Fisher's exact test (row-level reference)",
                "n_or_scope": "110 vs 105 kept dreams (SmolLM2 N=900)",
                "effect_size": "50.00% (55/110) vs 16.19% (17/105)",
                "p_value": zb_upg_summary["fisher_vs_earlier_17_of_105"]["p_two_sided"],
                "source": "results/zerobuf_v2_upgraded_smollm2-1.7b_n900.json",
            }
        )
    if zb_3seed_summary.get("is_complete_3seed"):
        z3_a = zb_3seed_summary["arms"]
        z3_rec = zb_3seed_summary["sleep2_pooled_recovery_j40_reference"]
        z3_o = z3_a["sleep_ortho_zerobuf_contrastive"]
        z3_c = z3_a["sleep_zerobuf_contrastive"]
        z3_h = z3_a["v1_hard_c1"]
        z3_u = z3_a["sleep_prompted_upper"]
        headline_p_values.append(
            {
                "id": "zerobuf_3seed_tuned_s2_ortho_kept_j40",
                "track": "Breakthrough B 3-Seed Tuned (0 B Prompts, s42/s123/s777)",
                "comparison": "Ortho-ZeroBuf Contrastive vs Naive Free Sleep-2 kept J >= 0.40 (3 seeds, SmolLM2 N=900, 137.9% cap)",
                "test": "Exact two-sided Fisher's exact test (3-seed pooled Sleep-2 dreams; post-sleep Known 6/6 wins vs naive p=0.03125)",
                "n_or_scope": (
                    f"{z3_rec['ortho_contrastive_kept']['n']} vs {z3_rec['naive_free_kept']['n']} kept dreams across 3 seeds "
                    f"(all-scored Fisher p={z3_rec['fisher_all_ortho_vs_naive']['p_two_sided']:.2e}; 0 B prompts across 36 checkpoints / 18 Sleeps)"
                ),
                "effect_size": (
                    f"Sleep-2 kept {z3_rec['ortho_contrastive_kept']['k']}/{z3_rec['ortho_contrastive_kept']['n']} "
                    f"({z3_rec['ortho_contrastive_kept']['pct']:.2f}%) vs {z3_rec['naive_free_kept']['k']}/{z3_rec['naive_free_kept']['n']} "
                    f"({z3_rec['naive_free_kept']['pct']:.2f}%); Ortho Known {z3_o['known_f1']['mean']:.2f} +/- {z3_o['known_f1']['sd']:.2f}% "
                    f"(#1 of 5 arms 3/3 seeds, +{z3_o['known_f1']['mean'] - z3_u['known_f1']['mean']:.2f} pp vs upper), "
                    f"KL {z3_o['wt_kl']['mean']:.5f} +/- {z3_o['wt_kl']['sd']:.5f}, "
                    f"C3 {z3_o['c3_f1']['mean']:.2f} +/- {z3_o['c3_f1']['sd']:.2f}% vs {z3_h['c3_f1']['mean']:.2f}% wall; "
                    f"Contrastive NEW {z3_c['new_f1']['mean']:.2f} +/- {z3_c['new_f1']['sd']:.2f}%, MMLU {z3_c['mmlu_acc']['mean']:.2f} +/- {z3_c['mmlu_acc']['sd']:.2f}%"
                ),
                "p_value": z3_rec["fisher_kept_ortho_vs_naive"]["p_two_sided"],
                "source": "results/zerobuf_v2_smollm2-1.7b_n900_s42.json",
            }
        )
    if zb_q1800_summary.get("status") == "complete":
        zq_a = zb_q1800_summary["arms"]
        zq_c = zb_q1800_summary["comparisons_ortho_zerobuf"]
        zq_r = zb_q1800_summary["pooled_5sleep_recovery_j40_reference"]
        zq_o = zq_a["sleep_ortho_zerobuf_contrastive"]
        zq_h = zq_a["v1_hard_c1"]
        zq_u = zq_a["sleep_prompted_upper"]
        zq_nc = zq_a["sleep_zerobuf_contrastive"]
        zq_nf = zq_a["sleep_naive_free"]
        headline_p_values.append(
            {
                "id": "zerobuf_qwen3_n1800_5sleep_ortho_kept_j40",
                "track": "Breakthrough B Wave 5B Past-the-Wall (Qwen3-4B N = 1,800, 154.8% Cap, 0 B Prompts)",
                "comparison": "Qwen3-4B Ortho-ZeroBuf Contrastive vs Naive Free 5-Sleep kept J >= 0.40 (0 B prompts, 6 cycles)",
                "test": "Exact two-sided Fisher's exact test (pooled S1..S5 row-level ref; 5/5 post-sleep KL wins p=0.0625 vs all sleep arms)",
                "n_or_scope": (
                    f"{zq_r['ortho_contrastive_kept']['n']} vs {zq_r['naive_free_kept']['n']} kept dreams across S1..S5 "
                    f"(all-scored Fisher p={zq_r['fisher_all_ortho_vs_naive']['p_two_sided']:.2e}; 0 B prompts across 24 checkpoints / 15 Sleeps)"
                ),
                "effect_size": (
                    f"S1..S5 kept {zq_r['ortho_contrastive_kept']['k']}/{zq_r['ortho_contrastive_kept']['n']} "
                    f"({zq_r['ortho_contrastive_kept']['pct']:.2f}%) vs {zq_r['naive_free_kept']['k']}/{zq_r['naive_free_kept']['n']} "
                    f"({zq_r['naive_free_kept']['pct']:.2f}%); Ortho NEW {zq_o['new_f1']:.2f}% (+{zq_c['new_f1_delta_vs_hard_c1_pp']:.2f} pp / "
                    f"{zq_c['new_f1_ratio_vs_hard_c1']:.2f}x vs v1_hard_c1 {zq_h['new_f1']:.2f}% C6={zq_h['cycle_f1s']['cycle6_f1']:.2f}%), "
                    f"#1 Known {zq_o['known_f1']:.2f}% (+{zq_c['known_f1_delta_vs_prompted_upper_pp']:.2f} pp vs 442 KB upper {zq_u['known_f1']:.2f}%), "
                    f"#1 0 B MMLU {zq_o['mmlu_acc']:.2f}%, lowest Sleep KL {zq_o['wt_kl']:.5f} "
                    f"({zq_c['kl_ratio_contrastive_over_ortho']:.2f}x < non-ortho 0 B, {zq_c['kl_ratio_prompted_upper_over_ortho']:.2f}x < 442 KB upper {zq_u['wt_kl']:.5f}); "
                    f"non-ortho contrastive {zq_nc['new_f1']:.2f}% vs naive {zq_nf['new_f1']:.2f}% before P_perp"
                ),
                "p_value": zq_r["fisher_kept_ortho_vs_naive"]["p_two_sided"],
                "source": zb_q1800_summary["source"],
            }
        )
    w6d_smol = (w6d_fact_summary.get("groups") or {}).get("HuggingFaceTB/SmolLM2-1.7B-Instruct__n900")
    if isinstance(w6d_smol, dict) and w6d_smol.get("status") == "complete":
        m2 = w6d_smol["metrics_2x2"]
        nf2 = m2["new_f1"]
        kn2 = m2["known_f1"]
        fc2 = m2["final_cycle_f1"]
        mm2 = m2["mmlu_acc"]
        kl2 = m2["wt_kl"]
        wl2 = w6d_smol["past_the_wall_and_oracle_comparisons"]
        p_kn_ref = kn2["sequential_checkpoint_sign_flip_ref"]["ortho_main"]["p_two_sided"]
        headline_p_values.append(
            {
                "id": "zerobuf_wave6d_2x2_factorial_smollm2_n900",
                "track": "Breakthrough B Wave 6D (Controlled 2x2 Zero-Buffer Factorial, 0 B Prompts)",
                "comparison": "2x2 Factorial (naive vs contrastive x unprojected vs ortho P_perp) at exact matched K_retain=160, steps=120, eff_lr=2.124e-4 (SmolLM2 N=900)",
                "test": (
                    f"Exact 2x2 factorial contrasts & parity audit (n_replicates={w6d_smol['n_replicates']}, "
                    f"df_error={nf2['anova_2x2']['df_error']}; 3-checkpoint sign-flip ref on Known ortho main)"
                ),
                "n_or_scope": (
                    f"{w6d_smol['n_replicates']} seed(s) {w6d_smol['seeds']}, all_parity_audits_passed={w6d_smol['all_parity_audits_passed']}, "
                    "0 B prompts, identical Sleep-1 shared pool (320 req / 160 kept / 120 steps)"
                ),
                "effect_size": (
                    f"NEW F1 cells naive_unproj={nf2['cells']['naive_unproj']['mean']:.2f}%, naive_ortho={nf2['cells']['naive_ortho']['mean']:.2f}%, "
                    f"contrastive_unproj={nf2['cells']['contrastive_unproj']['mean']:.2f}%, contrastive_ortho={nf2['cells']['contrastive_ortho']['mean']:.2f}% "
                    f"(contrastive main {nf2['contrasts']['contrastive_main_effect']['mean']:+.2f} pp, ortho main {nf2['contrasts']['ortho_main_effect']['mean']:+.2f} pp, "
                    f"interaction {nf2['contrasts']['interaction_effect']['mean']:+.2f} pp); "
                    f"C3 breaks wall {fc2['cells']['contrastive_ortho']['mean']:.2f}% vs {wl2.get('v1_hard_c1_final_cycle_f1', 18.43):.2f}% hard wake "
                    f"(contrastive {fc2['contrasts']['contrastive_main_effect']['mean']:+.2f} pp, ortho {fc2['contrasts']['ortho_main_effect']['mean']:+.2f} pp); "
                    f"Known ortho main {kn2['contrasts']['ortho_main_effect']['mean']:+.2f} pp (naive_ortho #1 {kn2['cells']['naive_ortho']['mean']:.2f}% vs {wl2.get('prompted_upper_known_f1', 72.15):.2f}% upper), "
                    f"contrastive main {kn2['contrasts']['contrastive_main_effect']['mean']:+.2f} pp; "
                    f"MMLU ortho main {mm2['contrasts']['ortho_main_effect']['mean']:+.2f} pp; KL {kl2['cells']['naive_ortho']['mean']:.5f}-{kl2['cells']['contrastive_ortho']['mean']:.5f}"
                ),
                "p_value": kn2["anova_2x2"].get("p_ortho", p_kn_ref),
                "source": "results/wave6d_zerobuf_factorial_analysis.json",
            }
        )
    bc2 = audit["breakthrough_c_2hop_rem"]
    q123_mc = bc2["per_run"][1]["direct_ac_cons20"]["mcnemar"]
    headline_p_values.append(
        {
            "id": "rem_2hop_qwen3_s123_direct",
            "track": "Breakthrough C (Blind 2-Hop REM)",
            "comparison": "Blind REM vs step-matched NREM (Qwen3-4B s123 Direct A->C EM)",
            "test": "Exact two-sided paired McNemar",
            "n_or_scope": "20 consolidated origins (20:0 discordant)",
            "effect_size": "20/20 (100.0%) vs 0/20 (0.0%)",
            "p_value": q123_mc["p_two_sided"],
            "source": "results/statistical_significance_audit.json",
        }
    )
    if thm5 is not None:
        ht5 = thm5["paired_ablation"]["hypothesis_tests"]
        headline_p_values.append(
            {
                "id": "rem_3hop_cor51_s42_fcr_mcnemar",
                "track": "Breakthrough C++ (Recursive 3-Hop + Cor. 5.1)",
                "comparison": "Theorem-5 tight gate (tau_anc=3.0) vs loose (1.0) Sleep-3 FCR (SmolLM2 s42)",
                "test": "Exact two-sided paired McNemar on 75 unlinked distractors",
                "n_or_scope": "75 unlinked distractors (14:0 discordant)",
                "effect_size": "0/75 (0.0%) vs 14/75 (18.67%); 3-seed FCR 2.22% +/- 2.77%",
                "p_value": ht5["sleep3_fcr_paired_mcnemar_75_unlinked"]["p_value"],
                "source": "results/theorem5_depth3_ablation.json",
            }
        )
    if qwen3_3hop_summary.get("status") == "complete":
        q3h_rem = qwen3_3hop_summary["arms"]["rem_sleep_wonm"]
        q3h_nr = qwen3_3hop_summary["arms"]["nrem_sleep_only"]
        q3h_s3 = qwen3_3hop_summary["sleep3_audit"]
        q3h_mc_dir = qwen3_3hop_summary["paired_mcnemar_cons20"]["vs_nrem_sleep_only"]["ad_direct"]
        q3h_mc_para = qwen3_3hop_summary["paired_mcnemar_cons20"]["vs_nrem_sleep_only"]["ad_paraphrase"]
        q3h_kl = qwen3_3hop_summary["kl_comparisons"]
        headline_p_values.append(
            {
                "id": "rem_3hop_qwen3_4b_thm5_s42_ad_direct",
                "track": "Breakthrough C++ Wave 5C (Qwen3-4B Recursive 3-Hop Blind REM, Cor. 5.1 Gate)",
                "comparison": "Qwen3-4B Recursive 3-Hop Blind REM vs step-matched NREM & Wake-only (Consolidated Direct A->D EM, s42)",
                "test": "Exact two-sided paired McNemar (17:0 Direct, 16:0 Unseen Paraphrase p=3.05e-5)",
                "n_or_scope": "20 consolidated origins (17:0 discordant; 0/10 held-out control; 105 Sleep-3 probe rows)",
                "effect_size": (
                    f"17/20 ({q3h_rem['cons20_ad_direct_em_pct']:.1f}%) Direct & 16/20 ({q3h_rem['cons20_ad_para_em_pct']:.1f}%) Unseen Para "
                    f"vs 0/20 (0.0%) matched NREM & Wake-only (LoRA 0.0% Direct / 5.0% Para); "
                    f"Sleep-3 FCR {q3h_s3['n_false_chains_accepted']}/{q3h_s3['n_unlinked_probed']} ({q3h_s3['false_chain_rate_pct']:.2f}%, "
                    f"0/25 hard-pact & code), precision {q3h_s3['n_joint_exact_accepted']}/{q3h_s3['n_accepted']} ({q3h_s3['joint_precision_pct']:.2f}%); "
                    f"KL {q3h_kl['rem_wt_kl']:.5f} < {q3h_kl['nrem_wt_kl']:.5f} NREM ({q3h_kl['kl_ratio_lora_over_rem']:.2f}x < LoRA), "
                    f"PPL {q3h_rem['wt_ppl']:.3f} < {q3h_nr['wt_ppl']:.3f} NREM, MMLU {q3h_rem['mmlu_285_pct']:.2f}% vs {q3h_nr['mmlu_285_pct']:.2f}% NREM"
                ),
                "p_value": q3h_mc_dir["mcnemar_exact"]["p_two_sided"],
                "source": qwen3_3hop_summary["source"],
            }
        )
    if nat5 is not None:
        mc_s123 = nat5["paired_mcnemar"]["per_seed"]["s123"]["nrem_sleep_only"]
        mc_pool_p = nat5["paired_mcnemar"]["pooled_reference"]["nrem_sleep_only"]["paraphrase"]["pooled_all_seeds"]
        headline_p_values.append(
            {
                "id": "rem_5schema_s123_direct_mcnemar",
                "track": "Breakthrough C++ (5-Schema Natural REM)",
                "comparison": "5-Schema Blind REM vs matched NREM (SmolLM2 s123 Direct A->C EM)",
                "test": "Exact two-sided paired McNemar (per-seed)",
                "n_or_scope": "20 eligible origins (8:0 discordant; identical on s777)",
                "effect_size": "3-seed 36.67% +/- 14.43% Direct, 31.67% +/- 10.41% Para, 93.33% +/- 6.67% prec",
                "p_value": mc_s123["direct"]["mcnemar_p_two_sided"],
                "source": "results/natural_5schema_3seed_audit.json",
            }
        )
        headline_p_values.append(
            {
                "id": "rem_5schema_3seed_para_pooled_ref",
                "track": "Breakthrough C++ (5-Schema Natural REM)",
                "comparison": "5-Schema Blind REM vs matched NREM (3-seed pooled Unseen Para reference)",
                "test": "Exact two-sided paired McNemar (pooled shared-graph reference)",
                "n_or_scope": "60 origin-seed evaluations (18:0 discordant)",
                "effect_size": "19/60 (31.67%) vs 1/60 (1.67%)",
                "p_value": mc_pool_p["mcnemar_p_two_sided"],
                "source": "results/natural_5schema_3seed_audit.json",
            }
        )
    if nat5_qwen3_summary.get("status") == "complete":
        nq_ra = nat5_qwen3_summary["sleep2_router_audit"]
        nq_mc_d = nat5_qwen3_summary["paired_mcnemar_vs_nrem"]["eligible_20_direct"]
        nq_mc_p = nat5_qwen3_summary["paired_mcnemar_vs_nrem"]["eligible_20_paraphrase"]
        nq_rem = nat5_qwen3_summary["arms"]["rem_sleep_wonm"]
        nq_nr = nat5_qwen3_summary["arms"]["nrem_sleep_only"]
        headline_p_values.append(
            {
                "id": "rem_5schema_qwen3_4b_wave5f_uncalibrated_s42",
                "track": "Breakthrough C++ Wave 5F (Qwen3-4B 5-Schema Natural REM, Uncalibrated lr=2e-4)",
                "comparison": "Qwen3-4B 5-Schema Blind REM vs matched NREM under uncalibrated default sleep_lr=2e-4 (s42)",
                "test": "Exact two-sided paired McNemar on 20 eligible origins (3:0 Direct p=0.25, 2:0 Para p=0.50)",
                "n_or_scope": "20 eligible origins + 50 distractors (3 accepted, 0/50 FCR, 0/10 held-out; Hop-1 A->B dropped to 16.67% at lr=2e-4)",
                "effect_size": (
                    f"0.0% FCR ({nq_ra['n_hard_same_schema_false'] + nq_ra['n_code_false']}/{nq_ra['n_distractors_probed']}), "
                    f"66.7% (2/3) Direct & Para EM on consolidated chains vs 0.0% (0/20) matched NREM & Wake-only; "
                    f"eligible-20 {nq_mc_d['rem_hits']}/20 ({nq_mc_d['rem_pct']:.1f}%) Direct & {nq_mc_p['rem_hits']}/20 ({nq_mc_p['rem_pct']:.1f}%) Para, "
                    f"KL {nq_rem['wt_kl']:.5f} vs {nq_nr['wt_kl']:.5f} NREM, MMLU {nq_rem['mmlu_acc']:.2f}% tied"
                ),
                "p_value": nq_mc_d["mcnemar_exact"]["p_two_sided"],
                "source": nat5_qwen3_summary["source"],
            }
        )
    if "s123" in thm6_replay["per_seed"]:
        t6_123 = thm6_replay["per_seed"]["s123"]
        headline_p_values.append(
            {
                "id": "theorem6_min_margin_precision_lift_s123",
                "track": "Theorem 6 (Multi-Schema Competitive Routing)",
                "comparison": "With vs without min_margin >= 2.5 gate on fixed 70-origin proposals (s123)",
                "test": "Exact two-sided Fisher's exact test (fixed-proposal reference)",
                "n_or_scope": "70 probes / 350 candidates (s777 lifts 15/54 -> 13/15)",
                "effect_size": f"{t6_123['without_min_margin_joint_exact']}/{t6_123['without_min_margin_accepted']} -> {t6_123['with_min_margin_joint_exact']}/{t6_123['with_min_margin_accepted']} joint precision",
                "p_value": t6_123["fisher_exact_precision_lift_reference"]["p_two_sided"],
                "source": "results/rem_sleep_natural_5schema_smollm2-1.7b_s123.json",
            }
        )
    if w6b_mquake_summary.get("status") == "complete":
        w6b_a = w6b_mquake_summary["arms"]
        w6b_t = w6b_mquake_summary["block_level_tests_vs_rem"]
        rem_a = w6b_a["rem_sleep_wonm"]
        nrem_a = w6b_a["matched_nrem"]
        rp_a = w6b_a["replay_lora"]
        mm_a = w6b_a["memit_port"]
        it_a = w6b_a["iterative_self_edit"]
        qdev_a = (w6b_mquake_summary.get("qwen3_4b_dev_v11") or {}).get("arms") or {}
        qdev_note = (
            f" Qwen3-4B dev v1.1 corroboration (not confirmatory): {100.0 * qdev_a['rem_sleep_wonm']['both_para_em']:.1f}% vs "
            f"{100.0 * qdev_a['matched_nrem']['both_para_em']:.1f}% matched NREM (+{100.0 * (qdev_a['rem_sleep_wonm']['both_para_em'] - qdev_a['matched_nrem']['both_para_em']):.1f} pp / 7.0x), "
            f"Loc {100.0 * qdev_a['rem_sleep_wonm']['locality_em']:.1f}% vs {100.0 * qdev_a['replay_lora']['locality_em']:.1f}% replay/iter."
            if "rem_sleep_wonm" in qdev_a and "matched_nrem" in qdev_a
            else ""
        )
        headline_p_values.append(
            {
                "id": "wave6b_mquake_smollm2_8blocks_rem_vs_nrem",
                "track": "Breakthrough C++ Wave 6B (Real-World MQuAKE-Remastered, Theorem 8 Wake-Delta Blind REM)",
                "comparison": "SmolLM2-1.7B Blind REM vs matched NREM and editing baselines across 8 sealed blocks (96 unseen edits, 192 held-out paraphrases)",
                "test": (
                    f"Exact two-sided 8-block sign test (Holm family-size-2 adjusted p = {w6b_t['matched_nrem']['holm_p']:.6f}; "
                    f"vs replay_lora EM p = {w6b_t['replay_lora']['em_sign_test']['p_two_sided']:.5f}, "
                    f"vs memit_port EM p = {w6b_t['memit_port']['em_sign_test']['p_two_sided']:.6f})"
                ),
                "n_or_scope": (
                    f"8 disjoint sealed test blocks = 96 edits / 192 paraphrases (8W/0T/0L vs matched_nrem & memit_port & wake_only; "
                    f"matched_nrem_parity={w6b_mquake_summary['matched_nrem_parity']}; clean 82/96 & post-Apr-2021 31/48 strata reported)"
                ),
                "effect_size": (
                    f"REM {100.0 * rem_a['both_para_em']:.1f}% ({rem_a['both_para_hits']}/96) Both-Para EM, "
                    f"Temp {100.0 * rem_a['temporal_both_para_em']:.1f}% ({rem_a['temporal_hits']}/48), "
                    f"Post-Apr-2021 {100.0 * rem_a['post_apr2021_both_para_em']:.1f}% ({rem_a['post_apr2021_hits']}/31), "
                    f"CF {100.0 * rem_a['counterfactual_both_para_em']:.1f}% ({rem_a['counterfactual_hits']}/48), "
                    f"Clean {100.0 * rem_a['clean_verified_both_para_em']:.1f}% ({rem_a['clean_verified_hits']}/82), "
                    f"1-Hop {100.0 * rem_a['one_hop_em']:.1f}%, Loc {100.0 * rem_a['locality_em']:.1f}% "
                    f"vs matched_nrem {100.0 * nrem_a['both_para_em']:.1f}% ({w6b_t['matched_nrem']['em_diff_pp']:+.2f} pp, Holm p={w6b_t['matched_nrem']['holm_p']:.4f}), "
                    f"replay_lora {100.0 * rp_a['both_para_em']:.1f}% ({w6b_t['replay_lora']['em_diff_pp']:+.2f} pp EM p={w6b_t['replay_lora']['em_sign_test']['p_two_sided']:.4f}, "
                    f"{w6b_t['replay_lora']['loc_diff_pp']:+.2f} pp Loc p={w6b_t['replay_lora']['loc_sign_test']['p_two_sided']:.4f}), "
                    f"memit_port {100.0 * mm_a['both_para_em']:.1f}% ({w6b_t['memit_port']['em_diff_pp']:+.2f} pp EM & {w6b_t['memit_port']['loc_diff_pp']:+.2f} pp Loc p=0.0078), "
                    f"iterative_self_edit {100.0 * it_a['both_para_em']:.1f}% ({w6b_t['iterative_self_edit']['em_diff_pp']:+.2f} pp EM, "
                    f"{w6b_t['iterative_self_edit']['temporal_diff_pp']:+.2f} pp Temp, {w6b_t['iterative_self_edit']['loc_diff_pp']:+.2f} pp Loc p={w6b_t['iterative_self_edit']['loc_sign_test']['p_two_sided']:.4f} "
                    f"at {w6b_mquake_summary['contrastive_state_ratio_iter_over_rem']:.1f}x smaller 37.8 MB contrastive state).{qdev_note}"
                ),
                "p_value": w6b_t["matched_nrem"]["em_sign_test"]["p_two_sided"],
                "source": w6b_mquake_summary["analysis_source"],
            }
        )
        headline_p_values.append(
            {
                "id": "wave6b_mquake_smollm2_8blocks_locality_vs_editors",
                "track": "Breakthrough C++ Wave 6B (MQuAKE-Remastered Locality Preservation)",
                "comparison": "SmolLM2-1.7B Blind REM vs iterative_self_edit, replay_lora, and memit_port on Locality EM (8 sealed blocks)",
                "test": "Exact two-sided 8-block sign tests on Locality EM",
                "n_or_scope": "8 sealed blocks = 96 locality controls (6W/2T/0L vs iterative_self_edit, 7W/1T/0L vs replay_lora, 8W/0T/0L vs memit_port)",
                "effect_size": (
                    f"REM Loc {100.0 * rem_a['locality_em']:.1f}% vs iterative_self_edit {100.0 * it_a['locality_em']:.1f}% "
                    f"({w6b_t['iterative_self_edit']['loc_diff_pp']:+.2f} pp, p={w6b_t['iterative_self_edit']['loc_sign_test']['p_two_sided']:.5f}), "
                    f"replay_lora {100.0 * rp_a['locality_em']:.1f}% ({w6b_t['replay_lora']['loc_diff_pp']:+.2f} pp, p={w6b_t['replay_lora']['loc_sign_test']['p_two_sided']:.5f}), "
                    f"memit_port {100.0 * mm_a['locality_em']:.1f}% ({w6b_t['memit_port']['loc_diff_pp']:+.2f} pp, p={w6b_t['memit_port']['loc_sign_test']['p_two_sided']:.6f})"
                ),
                "p_value": w6b_t["iterative_self_edit"]["loc_sign_test"]["p_two_sided"],
                "source": w6b_mquake_summary["analysis_source"],
            }
        )
        q8 = w6b_mquake_summary.get("qwen3_4b_8blocks_v11")
        if isinstance(q8, dict) and q8.get("status") == "complete":
            qa = q8["arms"]
            qt = q8["block_level_tests_vs_rem"]
            q_rem = qa["rem_sleep_wonm"]
            q_nrem = qa["matched_nrem"]
            q_rp = qa["replay_lora"]
            q_mm = qa["memit_port"]
            q_it = qa["iterative_self_edit"]
            headline_p_values.append(
                {
                    "id": "wave6b_mquake_qwen3_4b_8blocks_rem_vs_nrem",
                    "track": "Breakthrough C++ Wave 6B (Real-World MQuAKE-Remastered, Qwen3-4B 8-Block)",
                    "comparison": "Qwen3-4B Blind REM vs matched NREM and editing baselines across 8 sealed blocks (96 unseen edits, 192 held-out paraphrases)",
                    "test": (
                        f"Exact two-sided 8-block sign test (Holm family-size-2 adjusted p = {qt['matched_nrem']['holm_p']:.6f}, "
                        f"vs dev-selected champion replay_lora EM p = {qt['replay_lora']['em_sign_test']['p_two_sided']:.5f}, "
                        f"vs memit_port EM p = {qt['memit_port']['em_sign_test']['p_two_sided']:.6f})"
                    ),
                    "n_or_scope": (
                        f"8 disjoint sealed test blocks = 96 edits / 192 paraphrases (8W/0T/0L vs matched_nrem, wake_only, and memit_port, "
                        f"6W/1T/1L vs replay_lora [missed composite gate p=0.125], matched_nrem_parity={q8['matched_nrem_parity']})"
                    ),
                    "effect_size": (
                        f"REM {100.0 * q_rem['both_para_em']:.1f}% ({q_rem['both_para_hits']}/96) Both-Para EM, "
                        f"Temp {100.0 * q_rem['temporal_both_para_em']:.1f}% ({q_rem['temporal_hits']}/48), "
                        f"Post-Apr-2021 {100.0 * q_rem['post_apr2021_both_para_em']:.1f}% ({q_rem['post_apr2021_hits']}/31), "
                        f"CF {100.0 * q_rem['counterfactual_both_para_em']:.1f}% ({q_rem['counterfactual_hits']}/48), "
                        f"Clean {100.0 * q_rem['clean_verified_both_para_em']:.1f}% ({q_rem['clean_verified_hits']}/82), "
                        f"1-Hop {100.0 * q_rem['one_hop_em']:.1f}%, Loc {100.0 * q_rem['locality_em']:.1f}% (42/96) "
                        f"vs matched_nrem {100.0 * q_nrem['both_para_em']:.1f}% ({qt['matched_nrem']['em_diff_pp']:+.2f} pp, Holm p={qt['matched_nrem']['holm_p']:.4f}), "
                        f"replay_lora {100.0 * q_rp['both_para_em']:.1f}% ({qt['replay_lora']['em_diff_pp']:+.2f} pp EM p={qt['replay_lora']['em_sign_test']['p_two_sided']:.4f}, "
                        f"foil lost base-correct {q_rem['foil_lost_base_correct_answers']}/{q_rem['foil_base_correct_total']} vs {q_rp['foil_lost_base_correct_answers']}/{q_rp['foil_base_correct_total']}), "
                        f"memit_port {100.0 * q_mm['both_para_em']:.1f}% ({qt['memit_port']['em_diff_pp']:+.2f} pp EM p=0.0078), "
                        f"iterative_self_edit {100.0 * q_it['both_para_em']:.1f}% ({qt['iterative_self_edit']['loc_diff_pp']:+.2f} pp Loc & "
                        f"{qt['iterative_self_edit']['temporal_diff_pp']:+.2f} pp Temp at {q8['contrastive_state_ratio_iter_over_rem']:.1f}x smaller 45.1 MB contrastive state, "
                        f"trading {qt['iterative_self_edit']['counterfactual_diff_pp']:+.2f} pp CF and {qt['iterative_self_edit']['em_diff_pp']:+.2f} pp overall EM)"
                    ),
                    "p_value": qt["matched_nrem"]["em_sign_test"]["p_two_sided"],
                    "source": w6b_mquake_summary["analysis_source"],
                }
            )
        dj = w6b_mquake_summary.get("dual_family_joint_8block_meta")
        if isinstance(dj, dict) and dj.get("status") == "complete":
            jt = dj["joint_8block_paired_tests_5comp_holm"]
            headline_p_values.append(
                {
                    "id": "wave6b_mquake_dual_family_joint_8blocks",
                    "track": "Breakthrough C++ Wave 6B (Dual-Family Joint 8-Block MQuAKE Meta-Analysis)",
                    "comparison": "SmolLM2-1.7B + Qwen3-4B joint 8-block cluster resampling (96 distinct edits x 2 models = 192 model-by-edit observations)",
                    "test": (
                        f"Joint 8-block cluster exact sign test & paired block bootstrap (5-comparator Holm p = {jt['matched_nrem']['em_holm_p_5comp']:.5f} vs matched_nrem, wake_only, memit_port)"
                    ),
                    "n_or_scope": (
                        f"8 shared sealed blocks resampled jointly across 2 models (16/16 model-by-block wins vs matched_nrem, wake_only, memit_port, "
                        f"all_matched_nrem_parity={dj['all_matched_nrem_parity_passed']})"
                    ),
                    "effect_size": (
                        f"Joint EM vs matched_nrem {jt['matched_nrem']['em_mean_pp']:+.2f} pp {jt['matched_nrem']['em_ci95_pp']} (8W/0T/0L, p=0.0078, 5-comp Holm=0.0391), "
                        f"vs wake_only {jt['wake_only']['em_mean_pp']:+.2f} pp (8W/0T/0L), "
                        f"vs memit_port {jt['memit_port']['em_mean_pp']:+.2f} pp EM & {jt['memit_port']['loc_mean_pp']:+.2f} pp Loc (both 8W/0T/0L), "
                        f"vs replay_lora {jt['replay_lora']['em_mean_pp']:+.2f} pp EM & {jt['replay_lora']['loc_mean_pp']:+.2f} pp Loc (7W/0T/1L, p=0.0703), "
                        f"vs iterative_self_edit {jt['iterative_self_edit']['loc_mean_pp']:+.2f} pp Loc & {jt['iterative_self_edit']['temporal_diff_pp']:+.2f} pp Temp "
                        f"vs {jt['iterative_self_edit']['counterfactual_diff_pp']:+.2f} pp CF and {jt['iterative_self_edit']['em_mean_pp']:+.2f} pp EM (3W/3T/2L, p=1.0)"
                    ),
                    "p_value": jt["matched_nrem"]["em_sign_test"]["p_two_sided"],
                    "source": dj["analysis_source"],
                }
            )
    if w6a_donor_summary.get("status") == "complete":
        w6a_sm = w6a_donor_summary["runs"]["smollm2_1_7b_pilot_v12"]
        w6a_qw = w6a_donor_summary["runs"]["qwen3_4b_pilot_v12"]
        headline_p_values.append(
            {
                "id": "wave6a_cross_epoch_donor_pilots_dual_family",
                "track": "Theorem 7 / Wave 6A (Cross-Epoch Donor Weight-Swap Dual-Family Pilots)",
                "comparison": "Clean-process donor_swap_rem & intact_rem vs matched_nrem, erased_base_rem, and replay_lora (SmolLM2-1.7B & Qwen3-4B v1.2 pilots)",
                "test": "Exact Theorem 7 Fano/Pinsker weight-channel audit & single-world pilot sign reference (n_worlds=1 per family)",
                "n_or_scope": "2 model families x 1 world pilot (12 linked origins/world; parity_passed=True and erased passes Theorem 7 1/K+5pp on both)",
                "effect_size": (
                    f"SmolLM2 pilot: donor_swap_rem C2 flip {w6a_sm['donor_swap_c2_flip_pp']:+.1f} pp (7/12), C5 {w6a_sm['donor_swap_c5_donor_em_pct']:.1f}% donor vs 0.0% orig "
                    f"(intact C2 {w6a_sm['intact_c2_orig_em_pct']:.1f}% -> C5 {w6a_sm['intact_c5_orig_em_pct']:.1f}%, KL {w6a_sm['donor_swap_c5_wt_kl']:.5f} vs {w6a_sm['replay_lora_c5_wt_kl']:.5f} replay); "
                    f"Qwen3-4B pilot: donor_swap_rem C2 flip {w6a_qw['donor_swap_c2_flip_pp']:+.1f} pp (6/12), C5 {w6a_qw['donor_swap_c5_donor_em_pct']:.1f}% (5/12, "
                    f"83.3% [5/6] C2->C5 same-origin retention, Fano {w6a_qw['donor_swap_c5_fano_bits']:.2f} b) with {w6a_qw['kl_ratio_replay_over_donor']:.1f}x lower KL than replay_lora "
                    f"({w6a_qw['donor_swap_c5_wt_kl']:.5f} vs {w6a_qw['replay_lora_c5_wt_kl']:.5f}); 0.0% across all 3 controls (matched_nrem, erased_base_rem, replay_lora) at C5 on both families"
                ),
                "p_value": w6a_qw["c5_donor_flip_sign_p"],
                "source": "results/wave6b_mquake_smollm2_8blocks_analysis.json",
            }
        )
    if w6a_donor_8w_summary.get("runs"):
        sm8 = w6a_donor_8w_summary["runs"].get("smollm2_1_7b_8worlds_v13")
        if sm8 is not None:
            headline_p_values.append(
                {
                    "id": "wave6a_cross_epoch_donor_smollm2_8worlds_v13",
                    "track": "Theorem 7 & 9 / Wave 6A (Confirmatory 8-World Cross-Epoch Donor Weight-Swap, SmolLM2-1.7B)",
                    "comparison": "Clean-process donor_swap_rem & intact_rem vs matched_nrem, erased_base_rem, and replay_lora across 8 fresh unseen worlds (96 chains)",
                    "test": "Exact two-sided 8-world sign & sign-flip permutation test (8/8 worlds positive across all 4 panels)",
                    "n_or_scope": "8 fresh unseen worlds x 12 origins = 96 chains (0 pilot overlap, parity_passed=True, 5/5 pooled gates passed, fixed-schema keyed recall scope)",
                    "effect_size": (
                        f"donor_swap_rem C2 83.3% (80/96) & C5 {sm8['donor_swap_c5_donor_em_pct']:.1f}% (75/96) donor vs 0.0% orig, "
                        f"intact_rem C2 86.5% (83/96) -> C5 {sm8['intact_c5_orig_em_pct']:.1f}% (69/96, 83.1% pooled survival 69/83), "
                        f"donor survival 92.5% (74/80), paired switches 70/96 C2 & 54/96 C5 (0 reverse), controls 0/96 at C5, "
                        f"KL {sm8['donor_swap_c5_wt_kl']:.5f} ({sm8['kl_ratio_replay_over_donor']:.2f}x below replay_lora {sm8['replay_lora_c5_wt_kl']:.5f}), "
                        f"decoy spurious rate 60/96 (62.5%) donor / 49/96 (51.0%) intact"
                    ),
                    "p_value": sm8["donor_swap_c5_sign_p"],
                    "source": sm8["source"],
                }
            )
        qw8 = w6a_donor_8w_summary["runs"].get("qwen3_4b_8worlds_v13")
        if qw8 is not None:
            headline_p_values.append(
                {
                    "id": "wave6a_cross_epoch_donor_qwen3_4b_8worlds_v13",
                    "track": "Theorem 7 & 9 / Wave 6A (Confirmatory 8-World Cross-Epoch Donor Weight-Swap, Qwen3-4B)",
                    "comparison": "Clean-process donor_swap_rem & intact_rem vs matched_nrem, erased_base_rem, and replay_lora across 8 fresh unseen worlds (96 chains)",
                    "test": "Exact two-sided 8-world sign & sign-flip permutation test",
                    "n_or_scope": f"{qw8['n_worlds']} fresh unseen worlds x 12 origins (parity_passed={qw8['parity_passed']}, fixed-schema keyed recall scope)",
                    "effect_size": (
                        f"donor_swap_rem C2 {qw8['donor_swap_c2_donor_em_pct']:.1f}% & C5 {qw8['donor_swap_c5_donor_em_pct']:.1f}% donor vs "
                        f"{qw8['donor_swap_c5_orig_em_pct']:.1f}% orig, intact_rem C2 {qw8['intact_c2_orig_em_pct']:.1f}% -> "
                        f"C5 {qw8['intact_c5_orig_em_pct']:.1f}%, paired switches C2 {qw8['paired_same_origin_c2_direct']}/96 & "
                        f"C5 {qw8['paired_same_origin_c5_direct']}/96, KL {qw8['donor_swap_c5_wt_kl']:.5f}"
                    ),
                    "p_value": qw8["donor_swap_c5_sign_p"],
                    "source": qw8["source"],
                }
            )
    if sleep_code_v4_summary.get("status") == "complete":
        headline_p_values.append(
            {
                "id": "sleep_code_v4_qwen3_4b_24repos",
                "track": "Breakthrough D / Wave 6E (Powered Sleep-Code v4, 24 Disjoint Repos / 48 Tasks)",
                "comparison": "Qwen3-4B rem_sleep_wonm vs matched_nrem_ast_gated, wake_only, and base across 24 disjoint repositories (48 frozen tasks)",
                "test": "Exact two-sided repo-clustered sign test & paired task McNemar (statistically inconclusive vs AST-gated NREM)",
                "n_or_scope": "24 disjoint repos x 2 phases = 48 frozen unseen tasks (row/step/AST-slot parity passed, REM +31.35% supervised token exposures)",
                "effect_size": (
                    f"REM {sleep_code_v4_summary['rem_passed_48']}/48 (8.33%) vs AST-NREM {sleep_code_v4_summary['nrem_passed_48']}/48 (4.17%, "
                    f"{sleep_code_v4_summary['vs_nrem_wtl']}, 95% cluster CI {sleep_code_v4_summary['vs_nrem_ci95_pp']} pp, p=0.6875 inconclusive) "
                    f"and Wake/Base 0/48 (4W/20T/0L, sign p=0.125, Holm p=0.375), HumanEval {sleep_code_v4_summary['rem_humaneval_p2_pct']:.1f}% P2, "
                    f"KL {sleep_code_v4_summary['rem_wt_kl_p2']:.5f}"
                ),
                "p_value": sleep_code_v4_summary["vs_nrem_sign_p"],
                "source": sleep_code_v4_summary["source"],
            }
        )
    bd = audit["breakthrough_d_code_schema_v31"]["pooled_24_tasks"]["schema_vs_nrem"]
    headline_p_values.append(
        {
            "id": "code_schema_v31_pooled_24_unseen",
            "track": "Breakthrough D (Code Schema Sleep v3.1)",
            "comparison": "Schema-Sleep vs compute-matched NREM unseen pytest pass",
            "test": "Exact two-sided paired McNemar",
            "n_or_scope": "24 model-task exposures (6:0 discordant)",
            "effect_size": "6/24 (5/12 Qwen3, 1/12 SmolLM2) vs 0/24 NREM (+17.74 pp symbol recall)",
            "p_value": bd["unseen_pytest_pass"]["mcnemar"]["p_two_sided"],
            "source": "results/statistical_significance_audit.json",
        }
    )
    q32 = (code_v32_summary.get("by_model") or {}).get("qwen3_4b")
    if q32 is not None:
        p12_v32 = q32["schema_vs_nrem"]["pooled_12"]
        rc_v32 = q32["schema_vs_nrem"]["repo_clustered_sign_flip"]
        pm_sc = q32["phase_metrics"]["schema"]
        headline_p_values.append(
            {
                "id": "code_schema_v32_qwen3_4b_unseen",
                "track": "Breakthrough D Wave 5A (Hardened Code Schema Sleep v3.2)",
                "comparison": "Qwen3-4B Schema-Sleep v3.2 vs exact step-matched NREM & Wake-only (12 unseen task-phases, seed 42)",
                "test": "Exact two-sided paired McNemar (pooled 5:0) + repo-clustered sign-flip (p=0.25 over 6 repos)",
                "n_or_scope": f"12 task-phase evals across 6 repos (5:0 discordant; repo-clustered 3/3 nonzero repos p={rc_v32['p_two_sided']:.2f}; zero held-out leakage)",
                "effect_size": (
                    f"6/12 (50.0%) vs 1/12 (8.3%) NREM & Wake (6.0x; P1 4/6 vs 1/6, P2 1/2 mig [100% zero-stale] & 1/4 sib vs 0/6), "
                    f"HumanEval {pm_sc['humaneval_p1_pct']:.1f}%/{pm_sc['humaneval_p2_pct']:.1f}%, KL {pm_sc['wt_kl_p1']:.5f}/{pm_sc['wt_kl_p2']:.5f}"
                ),
                "p_value": p12_v32["mcnemar_exact"]["p_two_sided"],
                "source": q32["source"],
            }
        )
    if mech_summary.get("status") == "complete":
        mc_mech = mech_summary["norm_matched_causal_mlp_patching"]["paired_mcnemar_late_vs_same_width"]
        headline_p_values.append(
            {
                "id": "mechanistic_late_mlp_vs_norm_matched_ctrl",
                "track": "Mechanistic Causal Proof",
                "comparison": "Late MLPs L17-24 vs Frobenius-norm-matched same-width L3-10 (whole-answer EM)",
                "test": "Exact two-sided paired McNemar on 20 consolidated origins",
                "n_or_scope": "20 consolidated origins (14:0 discordant; identical vs 10-layer non-late)",
                "effect_size": "5/20 (25.0%) vs 19/20 (95.0%), 15.0x lost-answer ratio",
                "p_value": mc_mech["p_two_sided"],
                "source": "results/mechanistic_audit_smollm2-1.7b_v2_controls.json",
            }
        )
        ms3 = mech_summary.get("multiseed_3seed") or {}
        if ms3.get("is_complete_3seed"):
            p60 = ms3["pooled_60_rows"]
            cl_sens = p60["origin_cluster_sign_flip_sensitivity"]
            em_ms = p60["em_delta_pp_mean_sd"]
            headline_p_values.append(
                {
                    "id": "mechanistic_late_mlp_3seed_origin_cluster",
                    "track": "Mechanistic Causal Proof (3-Seed s42/s123/s777)",
                    "comparison": "Late MLPs L17-24 vs Frobenius-norm-matched Non-Late & Same-Width controls (3 seeds)",
                    "test": "Origin-cluster exact sign-flip over 29 distinct origins (pooled McNemar ref 40:0 p=1.82e-12, 39:0 p=3.64e-12)",
                    "n_or_scope": f"60 consolidated rows across 3 seeds ({p60['intact_em_correct']}/60 intact, {cl_sens['nonlate_vs_late_favoring_control']}/{cl_sens['nonlate_vs_late_nonzero_origins']} nonzero origins favor controls)",
                    "effect_size": (
                        f"{em_ms['late']['mean']:.1f} +/- {em_ms['late']['sd']:.1f} pp "
                        f"[{p60['late_broken_of_intact']}/{p60['intact_em_correct']}] Late vs "
                        f"{em_ms['norm_matched_nonlate']['mean']:.1f} +/- {em_ms['norm_matched_nonlate']['sd']:.1f} pp "
                        f"[{p60['nonlate_net_lost_of_intact']}/{p60['intact_em_correct']}] Non-Late & "
                        f"{em_ms['norm_matched_same_width']['mean']:.1f} +/- {em_ms['norm_matched_same_width']['sd']:.1f} pp "
                        f"[{p60['same_width_net_lost_of_intact']}/{p60['intact_em_correct']}] Same-Width "
                        f"({p60['causal_concentration_ratio_vs_same_width']:.1f}x causal concentration)"
                    ),
                    "p_value": cl_sens["same_width_vs_late_p_two_sided"],
                    "source": "results/mechanistic_audit_smollm2-1.7b_v2_controls.json",
                }
            )
    if mech_qwen3_summary.get("status") == "complete":
        mq_rem = mech_qwen3_summary["rem_causal_patching_36l"]
        mq_wg = mech_qwen3_summary["weight_geometry_108proj"]
        mq_mc = mq_rem["paired_mcnemar_reinforced_16"]["norm_matched_same_width"]["mcnemar_exact"]
        mq_mc_nl = mq_rem["paired_mcnemar_reinforced_16"]["norm_matched_nonlate"]["mcnemar_exact"]
        headline_p_values.append(
            {
                "id": "mechanistic_qwen3_4b_late_mlp_wave5d",
                "track": "Mechanistic Causal Proof Wave 5D (Cross-Family Qwen3-4B, 36L / 108 Projs)",
                "comparison": "Qwen3-4B Late MLPs L25-36 vs norm-matched same-width non-late (12L), middle, early, and 22L norm-matched non-late",
                "test": "Exact two-sided paired McNemar on 16 reinforced origins (14:0 vs same-width & middle; 14:1 p=9.77e-4 on consolidated 20)",
                "n_or_scope": (
                    f"16 reinforced / 20 consolidated origins (all-36 MLP matches NREM 16->0; 108 projections pre-merge within "
                    f"{mq_wg['ortho_adapter_max_deviation_from_90_deg']:.2f} deg of 90 deg, bg_energy_frac {mq_wg['ortho_adapter_bg_energy_frac']:.2e})"
                ),
                "effect_size": (
                    f"Late L25-36 breaks 14/16 (-87.5%) reinforced & net 13/20 (-65.0 pp) consolidated vs "
                    f"0/16 same-width non-late (rel gap {mq_rem['norm_matched_same_width_rel_gap']:.3f}), 0/16 middle, 1/16 early, "
                    f"and 5/16 (-31.25%, p={mq_mc_nl['p_two_sided']:.4f}) 22L norm-matched non-late; "
                    f"post-BF16 merge {mq_wg['stored_bg_leakage_reduction_ratio']:.2f}x lower bg leakage & "
                    f"{mq_wg['stored_l32_max_cos_reduction_ratio']:.2f}x-{mq_wg['stored_l32_mean_cos_reduction_ratio']:.2f}x lower leading-32 cosine "
                    f"at matched norm {mq_wg['ortho_cycle_dw_fro_norm']:.3f} vs {mq_wg['unproj_cycle_dw_fro_norm']:.3f}"
                ),
                "p_value": mq_mc["p_two_sided"],
                "source": "results/mechanistic_audit_rem_qwen3-4b.json",
            }
        )
    if gemma4_ortho_pickup.get("status") == "complete":
        g_an = gemma4_ortho_pickup.get("analysis") or {}
        g_snap = g_an.get("ortho_snapshot") or {}
        g_ck = (g_an.get("comparisons") or {}).get("vs_chat_kl_unprojected") or {}
        g_dl = g_ck.get("deltas_ortho_minus_comparator") or {}
        g_sq = g_ck.get("shared_qa_mcnemar") or {}
        g_fe = g_sq.get("fisher_exact_reference") or {}
        g_fh = (g_sq.get("frechet_hoeffding_discordant_bounds") or {}).get("mcnemar_p_two_sided_range") or [None, None]
        if g_snap and g_dl and g_fe.get("p_two_sided") is not None:
            kl_rat = g_ck.get("within_domain_kl_ratio")
            headline_p_values.append(
                {
                    "id": "gemma4_26b_chat_ortho_vs_unprojected",
                    "track": "Pillar 5 Frontier MoE (Gemma-4-26B Wave 4B)",
                    "comparison": "Gemma-4-26B Chat-KL + Ortho-Sleep vs unprojected Chat-KL (N=500, 4 cycles, seed 42)",
                    "test": "Exact two-sided Fisher reference & Frechet-Hoeffding paired McNemar bounds (aggregate margins)",
                    "n_or_scope": f"500 QA items (NEW EM {g_sq.get('k_treatment')}/500 vs {g_sq.get('k_control')}/500; McNemar p in [{g_fh[0]:.2e}, {g_fh[1]:.2e}])",
                    "effect_size": (
                        f"+{g_dl['known_f1_delta_pp']:.2f} pp Known F1 ({g_snap['known_f1']:.2f}%), "
                        f"+{g_dl['mmlu_acc_delta_pp']:.2f} pp MMLU ({g_snap['mmlu_acc']:.2f}%), "
                        f"{kl_rat:.2f}x lower Chat-KL ({g_snap['wt_kl']:.5f}), "
                        f"{g_dl['new_f1_delta_pp']:+.2f} pp NEW F1 trade-off ({g_snap['new_f1']:.2f}% vs {g_ck['comparator_snapshot']['new_f1']:.2f}%)"
                    ),
                    "p_value": g_fe["p_two_sided"],
                    "source": gemma4_ortho_pickup["source"],
                }
            )
    if n10k_pickup.get("status") == "complete":
        n10k_an = n10k_pickup.get("analysis") or {}
        n10k_cmp = (n10k_an.get("comparisons_vs_ortho") or {}).get("v1_soft_rollover") or {}
        sh_test = (n10k_cmp.get("late_horizon_plasticity_extinction_gap") or {}).get("second_half_new_f1_paired_test")
        arms10k = n10k_an.get("arms") or {}
        o10k = (arms10k.get("v2_ortho_sleep_kl") or {}).get("final") or {}
        b10k = (arms10k.get("v1_soft_rollover") or {}).get("final") or {}
        kl_eff = n10k_cmp.get("kl_per_unit_new_f1_ratio_baseline_over_ortho")
        if sh_test is not None and o10k and b10k:
            headline_p_values.append(
                {
                    "id": "ortho_n10k_qwen3_2nd_half_plasticity",
                    "track": "Breakthrough A Extreme Horizon (Qwen3-4B N = 10,000)",
                    "comparison": "Ortho-Sleep vs v1_soft_rollover 2nd-half NEW F1 (t = 5,500..10,000, 860.08% raw cap)",
                    "test": f"Exact {sh_test.get('sign_flip_method', '2^10')} two-sided sign-flip permutation (sequential checkpoints)",
                    "n_or_scope": f"{sh_test['n_pairs']} second-half cycles ({sh_test['n_wins']}/{sh_test['n_pairs']} wins, 20/20 PPL wins p = 1.91e-6)",
                    "effect_size": (
                        f"{o10k['new_f1']:.2f}% vs {b10k['new_f1']:.2f}% NEW, "
                        f"{o10k['last_cycle_f1']:.2f}% vs {b10k['last_cycle_f1']:.2f}% C20, "
                        f"+{sh_test['mean_diff']:.2f} pp 2nd-half mean, "
                        f"{kl_eff:.2f}x lower KL/NEW (v1 stalls at c_max=8)"
                    ),
                    "p_value": sh_test["p_sign_flip_two_sided"],
                    "source": "results/n10k_horizon_analysis.json",
                }
            )
    if cl_summary.get("n2000_3arm_extreme_horizon"):
        eh2 = cl_summary["n2000_3arm_extreme_horizon"]
        rp_kl = eh2["paired_per_cycle_vs_ortho"]["replay_lora"]["kl_reduction_per_cycle"]
        headline_p_values.append(
            {
                "id": "cl_baselines_n2000_8cycle_ortho_vs_replay_kl",
                "track": "CL Baselines Extreme Horizon (N = 2,000)",
                "comparison": "Ortho-Sleep vs gold-labeled 200-QA Replay-LoRA (8 cycles, 306.4% raw cap)",
                "test": "Exact 2^8 two-sided sign-flip permutation & exact Wilcoxon",
                "n_or_scope": "8 sequential checkpoints (8/8 wins on KL, NEW F1, Known, PS-HMean)",
                "effect_size": "97.00% vs 85.84% NEW, 2.41x lower KL (26.54x lower vs O-LoRA)",
                "p_value": rp_kl["p_sign_flip_perm_two_sided"],
                "source": "results/baselines_cl_analysis.json",
            }
        )
    ms_cl_smol = (
        (cl_summary.get("multiseed_n1000_auto_pickup") or {})
        .get("by_model", {})
        .get("HuggingFaceTB/SmolLM2-1.7B-Instruct")
    )
    if ms_cl_smol and ms_cl_smol.get("is_complete_3seed"):
        p12 = ms_cl_smol.get("pooled_n1000_per_cycle_vs_ortho") or {}
        rp_ps = (p12.get("replay_lora") or {}).get("ps_hmean_advantage_per_cycle")
        ms_arms = ms_cl_smol.get("arms") or {}
        if rp_ps is not None and "v2_ortho_sleep_kl" in ms_arms:
            o_ms = ms_arms["v2_ortho_sleep_kl"]
            ol_ms = ms_arms["o_lora"]
            rp_ms = ms_arms["replay_lora"]
            headline_p_values.append(
                {
                    "id": "cl_baselines_n1000_3seed_12cycle_ps_hmean",
                    "track": "CL Baselines 3-Seed Showdown (N = 1,000, s42/s123/s777)",
                    "comparison": "Ortho-Sleep vs all 4 CL baselines on PS-HMean (12 pooled cycles across 3 seeds)",
                    "test": f"Exact {rp_ps.get('perm_mode', 'exact_2^12')} two-sided sign-flip permutation & exact Wilcoxon",
                    "n_or_scope": "12 seed-cycle checkpoints (12/12 wins vs EWC, O-LoRA, Replay-LoRA, MEMIT)",
                    "effect_size": (
                        f"{o_ms['ps_harmonic_mean']['mean']:.2f} +/- {o_ms['ps_harmonic_mean']['sd']:.2f} PS-HMean "
                        f"({o_ms['new_f1']['mean']:.2f} +/- {o_ms['new_f1']['sd']:.2f}% NEW, "
                        f"{ol_ms['kl_ratio_vs_ortho']['mean']:.2f}x lower KL vs O-LoRA, "
                        f"{rp_ms['kl_ratio_vs_ortho']['mean']:.2f}x vs Replay-LoRA)"
                    ),
                    "p_value": rp_ps["p_sign_flip_perm_two_sided"],
                    "source": "results/baselines_cl_analysis.json",
                }
            )

    ms_cl_smol_n2k = (
        (cl_summary.get("multiseed_n2000_auto_pickup") or {})
        .get("by_model", {})
        .get("HuggingFaceTB/SmolLM2-1.7B-Instruct")
    )
    if ms_cl_smol_n2k and ms_cl_smol_n2k.get("is_complete_3seed"):
        p24 = ms_cl_smol_n2k.get("pooled_n2000_per_cycle_vs_ortho") or {}
        rp24_kl = (p24.get("replay_lora") or {}).get("kl_reduction_per_cycle")
        ms2_arms = ms_cl_smol_n2k.get("arms") or {}
        if rp24_kl is not None and "v2_ortho_sleep_kl" in ms2_arms:
            o2 = ms2_arms["v2_ortho_sleep_kl"]
            ol2 = ms2_arms["o_lora"]
            rp2 = ms2_arms["replay_lora"]
            headline_p_values.append(
                {
                    "id": "cl_baselines_n2000_3seed_24cycle_sign_test",
                    "track": "CL Baselines 3-Seed Extreme Horizon (N = 2,000, s42/s123/s777)",
                    "comparison": "Ortho-Sleep vs O-LoRA and gold-labeled 200-QA Replay-LoRA (24 pooled cycles = 8 cycles x 3 seeds, 306.4% raw cap)",
                    "test": "Exact 2^24 two-sided binomial sign test (24/24 wins on KL, Known, WT PPL, and PS-HMean vs both baselines)",
                    "n_or_scope": "24 seed-cycle checkpoints across 3 seeds (24/24 KL/Known/PPL/PS-HMean, 23/24 NEW vs O-LoRA, 20/24 NEW vs Replay-LoRA)",
                    "effect_size": (
                        f"{o2['new_f1']['mean']:.2f} +/- {o2['new_f1']['sd']:.2f}% NEW "
                        f"(C1 {o2['cycle1_f1']['mean']:.2f} +/- {o2['cycle1_f1']['sd']:.2f}%, "
                        f"min {o2['min_cycle_f1']['mean']:.2f} +/- {o2['min_cycle_f1']['sd']:.2f}%), "
                        f"{o2['known_f1']['mean']:.2f} +/- {o2['known_f1']['sd']:.2f}% Known, "
                        f"{o2['ps_harmonic_mean']['mean']:.2f} +/- {o2['ps_harmonic_mean']['sd']:.2f} PS-HMean, "
                        f"{o2['wt_ppl']['mean']:.3f} +/- {o2['wt_ppl']['sd']:.3f} PPL, "
                        f"{o2['wt_kl']['mean']:.5f} +/- {o2['wt_kl']['sd']:.5f} KL "
                        f"({ol2['kl_ratio_of_means_vs_ortho']:.2f}x < O-LoRA, {rp2['kl_ratio_of_means_vs_ortho']:.2f}x < Replay-LoRA), "
                        f"MMLU {o2['mmlu_acc']['mean']:.2f} +/- {o2['mmlu_acc']['sd']:.2f}% vs "
                        f"{rp2['mmlu_acc']['mean']:.2f}% Replay / {ol2['mmlu_acc']['mean']:.2f}% O-LoRA"
                    ),
                    "p_value": rp24_kl["p_sign_two_sided"],
                    "source": "results/baselines_cl_analysis.json",
                }
            )

    return {
        "version": "master_significance_summary_v1",
        "model": "wonm_v2_unified_master_statistical_summary",
        "multiplicity_note": "All p-values are exact per-endpoint comparisons without family-wise adjustment; repeated-graph and sequential-checkpoint references are explicitly labeled.",
        "headline_p_values_table": headline_p_values,
        "breakthrough_a_ortho_sleep": {
            "horizon_30cycles": ba,
            "smollm2_n5000_3seed": smol5k_3seed_summary,
            "n10k_qwen3_4b_horizon": n10k_pickup,
        },
        "breakthrough_b_zerobuf": {
            "two_family_audit": audit["breakthrough_b_zerobuf_contrastive"],
            "smollm2_upgraded_n900": zb_upg_summary,
            "smollm2_3seed_tuned_n900": zb_3seed_summary,
            "qwen3_4b_past_wall_n1800": zb_q1800_summary,
            "wave6d_controlled_2x2_factorial": w6d_fact_summary,
        },
        "breakthrough_c_associative_rem": {
            "depth2_5runs": bc2,
            "depth2_roc_400rows": (roc or {}).get("rem_blind_gate_roc_and_plateau", {}).get("pooled_400"),
            "depth3_theorem5_3seed": {
                "paired_ablation_s42": (thm5 or {}).get("paired_ablation"),
                "multiseed_3seed_mean_sd": (thm5 or {}).get("multiseed_theorem5", {}).get("metrics_mean_sd"),
                "multiseed_pooled_counts": (thm5 or {}).get("multiseed_theorem5", {}).get("pooled_counts"),
                "multiseed_grid_shift": (thm5 or {}).get("multiseed_theorem5", {}).get("corollary51_grid_shift"),
            }
            if thm5 is not None
            else {"status": "pending"},
            "depth3_theorem5_qwen3_4b_s42": qwen3_3hop_summary,
            "natural_5schema_3seed": {
                "arms_3seed_summary": (nat5 or {}).get("arms_3seed_summary"),
                "blind_router_3seed_summary": (nat5 or {}).get("blind_router_3seed_summary"),
                "paired_mcnemar": (nat5 or {}).get("paired_mcnemar"),
                "router_roc_140probes": (nat5 or {}).get("blind_router_roc_full_telemetry", {}).get("pooled"),
            }
            if nat5 is not None
            else {"status": "pending"},
            "natural_5schema_qwen3_4b_s42_uncalibrated": nat5_qwen3_summary,
            "theorem6_fixed_proposal_replay": thm6_replay,
            "wave6b_mquake_real_rem": w6b_mquake_summary,
            "wave6a_cross_epoch_donor_pilots": w6a_donor_summary,
            "wave6a_cross_epoch_donor_8worlds": w6a_donor_8w_summary,
        },
        "breakthrough_d_code_schema_v31": audit["breakthrough_d_code_schema_v31"],
        "breakthrough_d_code_schema_v32": code_v32_summary,
        "breakthrough_d_sleep_code_v4": sleep_code_v4_summary,
        "mechanistic_causal_audit": mech_summary,
        "continual_learning_baselines": cl_summary,
        "pillar5_frontier_moe": moe_summary,
        "incoming_auto_pickup_status": {
            "n10k_qwen3_4b_horizon": n10k_pickup["status"],
            "smollm2_n5000_3seed_complete": bool(smol5k_3seed_summary.get("is_complete_3seed", False)),
            "gemma4_chat_ortho": gemma4_ortho_pickup["status"],
            "code_schema_v32_qwen3_4b": code_v32_summary["status"],
            "sleep_code_v4_qwen3_4b_24repos": sleep_code_v4_summary["status"],
            "zerobuf_3seed_complete": bool(zb_3seed_summary.get("is_complete_3seed", False)),
            "zerobuf_qwen3_n1800": zb_q1800_summary["status"],
            "zerobuf_factorial_wave6d": w6d_fact_summary["status"],
            "mquake_real_rem_wave6b_smollm2_8blocks": w6b_mquake_summary["status"],
            "mquake_real_rem_wave6b_qwen3_4b_8blocks": (
                (w6b_mquake_summary.get("qwen3_4b_8blocks_v11") or {}).get("status", "pending")
            ),
            "mquake_real_rem_wave6b_dual_family_joint_8blocks": (
                (w6b_mquake_summary.get("dual_family_joint_8block_meta") or {}).get("status", "pending")
            ),
            "cross_epoch_donor_wave6a_pilots": w6a_donor_summary["status"],
            "cross_epoch_donor_wave6a_8worlds": w6a_donor_8w_summary["status"],
            "rem_3hop_qwen3_4b_thm5": qwen3_3hop_summary["status"],
            "natural_5schema_qwen3_4b_wave5f": nat5_qwen3_summary["status"],
            "mechanistic_qwen3_4b_wave5d": mech_qwen3_summary["status"],
            "mechanistic_3seed_complete": bool(
                (mech_summary.get("multiseed_3seed") or {}).get("is_complete_3seed", False)
            ),
            "multiseed_cl_n1000_complete_3seed": bool(
                (cl_summary.get("multiseed_n1000_auto_pickup") or {})
                .get("by_model", {})
                .get("HuggingFaceTB/SmolLM2-1.7B-Instruct", {})
                .get("is_complete_3seed", False)
            ),
            "multiseed_cl_n2000_complete_3seed": bool(
                (cl_summary.get("multiseed_n2000_auto_pickup") or {})
                .get("by_model", {})
                .get("HuggingFaceTB/SmolLM2-1.7B-Instruct", {})
                .get("is_complete_3seed", False)
            ),
        },
    }


def self_test() -> int:
    print("=== WONM v2 Self-Test: Statistical Significance & Master Summary ===")

    # [1/5] Exact primitives
    mc14 = mcnemar_exact(14, 0)
    assert abs(mc14["p_two_sided"] - (2.0 / (2**14))) < 1e-12
    fe = fishers_exact_2x2(16, 1, 20, 20)
    assert fe["p_two_sided"] < 0.005
    lo, hi = wilson_ci(16, 17)
    assert 0.70 < lo < hi <= 1.0
    bc = bca_bootstrap_ci([1.0, 2.0, 3.0, 4.0, 5.0], n_resamples=500, seed=42)
    assert bc["ci_low"] <= bc["mean"] <= bc["ci_high"]
    print("  [PASS 1/5] Exact McNemar, Fisher, Wilson CI, and BCa bootstrap primitives verified")

    # [2/5] Backward-compatible base audit
    base = build_statistical_audit(DEFAULT_RESULTS_DIR)
    assert base["version"] == "statistical_significance_audit_v2"
    assert base["breakthrough_d_code_schema_v31"]["pooled_24_tasks"]["schema_vs_nrem"]["unseen_pytest_pass"]["k_treatment"] == 6
    print("  [PASS 2/5] Base statistical_significance_audit_v2 schema verified")

    # [3/5] Live master significance summary completeness
    master = build_master_significance_summary(DEFAULT_RESULTS_DIR, base_audit=base)
    assert master["version"] == "master_significance_summary_v1"
    assert len(master["headline_p_values_table"]) >= 10
    p_by_id = {row["id"]: row for row in master["headline_p_values_table"]}
    assert abs(p_by_id["mechanistic_late_mlp_vs_norm_matched_ctrl"]["p_value"] - (2.0 / (2**14))) < 1e-12
    assert abs(p_by_id["mechanistic_late_mlp_3seed_origin_cluster"]["p_value"] - (2.0 / (2**25))) < 1e-12
    assert "gemma4_26b_chat_ortho_vs_unprojected" in p_by_id
    assert abs(p_by_id["code_schema_v32_qwen3_4b_unseen"]["p_value"] - 0.0625) < 1e-12
    assert "zerobuf_3seed_tuned_s2_ortho_kept_j40" in p_by_id
    assert p_by_id["zerobuf_3seed_tuned_s2_ortho_kept_j40"]["p_value"] < 1e-4
    assert "zerobuf_qwen3_n1800_5sleep_ortho_kept_j40" in p_by_id
    assert p_by_id["zerobuf_qwen3_n1800_5sleep_ortho_kept_j40"]["p_value"] < 5e-4
    assert master["incoming_auto_pickup_status"]["gemma4_chat_ortho"] == "complete"
    assert master["incoming_auto_pickup_status"]["code_schema_v32_qwen3_4b"] == "complete"
    assert master["incoming_auto_pickup_status"]["zerobuf_3seed_complete"] is True
    assert master["incoming_auto_pickup_status"]["zerobuf_qwen3_n1800"] == "complete"
    assert master["incoming_auto_pickup_status"]["mechanistic_3seed_complete"] is True
    assert abs(p_by_id["cl_baselines_n2000_8cycle_ortho_vs_replay_kl"]["p_value"] - (2.0 / 256.0)) < 1e-12
    assert abs(p_by_id["cl_baselines_n2000_3seed_24cycle_sign_test"]["p_value"] - (2.0 / (2**24))) < 1e-12
    assert master["incoming_auto_pickup_status"]["multiseed_cl_n2000_complete_3seed"] is True
    assert abs(p_by_id["ortho_smollm2_n5000_3seed_30cycle_kl"]["p_value"] - (2.0 / (2**30))) < 1e-12
    assert master["incoming_auto_pickup_status"]["smollm2_n5000_3seed_complete"] is True
    assert abs(p_by_id["rem_3hop_qwen3_4b_thm5_s42_ad_direct"]["p_value"] - (2.0 / (2**17))) < 1e-12
    assert master["incoming_auto_pickup_status"]["rem_3hop_qwen3_4b_thm5"] == "complete"
    assert abs(p_by_id["mechanistic_qwen3_4b_late_mlp_wave5d"]["p_value"] - (2.0 / (2**14))) < 1e-12
    assert master["incoming_auto_pickup_status"]["mechanistic_qwen3_4b_wave5d"] == "complete"
    assert "zerobuf_wave6d_2x2_factorial_smollm2_n900" in p_by_id
    assert master["incoming_auto_pickup_status"]["zerobuf_factorial_wave6d"] == "complete"
    assert abs(p_by_id["wave6b_mquake_smollm2_8blocks_rem_vs_nrem"]["p_value"] - (2.0 / (2**8))) < 1e-12
    assert abs(p_by_id["wave6b_mquake_smollm2_8blocks_locality_vs_editors"]["p_value"] - (2.0 / (2**6))) < 1e-12
    assert master["incoming_auto_pickup_status"]["mquake_real_rem_wave6b_smollm2_8blocks"] == "complete"
    assert abs(p_by_id["wave6b_mquake_qwen3_4b_8blocks_rem_vs_nrem"]["p_value"] - (2.0 / (2**8))) < 1e-12
    assert abs(p_by_id["wave6b_mquake_dual_family_joint_8blocks"]["p_value"] - (2.0 / (2**8))) < 1e-12
    assert master["incoming_auto_pickup_status"]["mquake_real_rem_wave6b_qwen3_4b_8blocks"] == "complete"
    assert master["incoming_auto_pickup_status"]["mquake_real_rem_wave6b_dual_family_joint_8blocks"] == "complete"
    assert "wave6a_cross_epoch_donor_pilots_dual_family" in p_by_id
    assert master["incoming_auto_pickup_status"]["cross_epoch_donor_wave6a_pilots"] == "complete"
    assert abs(p_by_id["rem_5schema_qwen3_4b_wave5f_uncalibrated_s42"]["p_value"] - 0.25) < 1e-12
    assert master["incoming_auto_pickup_status"]["natural_5schema_qwen3_4b_wave5f"] == "complete"
    t6 = master["breakthrough_c_associative_rem"]["theorem6_fixed_proposal_replay"]["per_seed"]
    assert t6["s123"]["without_min_margin_accepted"] == 57 and t6["s123"]["with_min_margin_joint_exact"] == 14
    assert t6["s777"]["without_min_margin_accepted"] == 54 and t6["s777"]["with_min_margin_joint_exact"] == 13
    print(f"  [PASS 3/5] Live master_significance_summary_v1 verified ({len(master['headline_p_values_table'])} headline tests)")

    # [4/5] Synthetic auto-pickup for N=10,000 and Spark Wave 4B Gemma-4 Chat-Ortho
    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))
    import analyze_gemma4_ortho as ago
    import analyze_n10k_horizon as an10k

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        assert _auto_pickup_n10k_horizon(tdir)["status"] == "pending"
        assert _auto_pickup_gemma4_ortho(tdir)["status"] == "pending"
        (tdir / "wonm_ortho_sleep_v2_qwen_qwen3-4b_n10000_tuned.json").write_text(
            json.dumps(an10k._make_synthetic_n10k_payload()), encoding="utf-8"
        )
        (tdir / "wonm_sleep_moe_v2_gemma4-26b-a4b_n500_chat_ortho.json").write_text(
            json.dumps(ago._make_synthetic_gemma4_ortho()), encoding="utf-8"
        )
        p_n10k = _auto_pickup_n10k_horizon(tdir)
        p_gem = _auto_pickup_gemma4_ortho(tdir)
        assert p_n10k["status"] == "complete" and p_n10k["analysis"]["n_total"] == 10000
        assert p_gem["status"] == "complete" and p_gem["analysis"]["n_total"] == 500
    print("  [PASS 4/5] Automatic pickup for incoming N=10,000 and Gemma-4 Ortho verified")

    # [5/5] Strict JSON round-trip with finite values
    dumped = json.dumps(master, allow_nan=False)
    assert json.loads(dumped)["version"] == "master_significance_summary_v1"
    print("  [PASS 5/5] Strict finite JSON serialization round-trip verified")
    print("=== SELF-TEST PASS (5/5) ===")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Compute exact hypothesis tests, BCa 95%% CIs, and unified master significance summary from archived WONM v2 GPU logs"
    )
    ap.add_argument("--self-test", action="store_true", help="Run fast stdlib self-test (5/5).")
    ap.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    ap.add_argument("--out", default=str(DEFAULT_OUT_PATH))
    ap.add_argument("--master-out", default=str(DEFAULT_MASTER_OUT_PATH))
    ap.add_argument(
        "--master-only",
        action="store_true",
        help="Write only results/master_significance_summary.json without rewriting statistical_significance_audit.json.",
    )
    args = ap.parse_args(argv)

    if args.self_test:
        return self_test()

    results_dir = Path(args.results_dir)
    out_path = Path(args.out)
    master_out_path = Path(args.master_out)
    audit = build_statistical_audit(results_dir)
    if not args.master_only:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    master = build_master_significance_summary(results_dir, base_audit=audit)
    master_out_path.parent.mkdir(parents=True, exist_ok=True)
    master_out_path.write_text(json.dumps(master, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    bc = audit["breakthrough_c_2hop_rem"]
    bc3 = audit["breakthrough_c_plus_3hop_rem"]
    print(f"Wrote {out_path.name} and {master_out_path.name} ({len(master['headline_p_values_table'])} headline tests) from archived GPU logs.")
    print("Paired origin-level REM vs NREM, conditional on independent fair discordance signs within each run and phrasing.")

    def print_pair(label, row):
        mc = row["mcnemar"]
        result = (f"b={mc['b_10']}, c={mc['c_01']}, exact two-sided p={mc['p_two_sided']:.9g}"
                  if mc is not None else "discordances unidentified from archived margins")
        print(f"  {label}: {row['k_treatment']}/{row['n']} vs {row['k_control']}/{row['n']}, {result}")

    for run in bc["per_run"]:
        for phrasing in ("direct", "para"):
            print_pair(f"2-hop {run['model']} s{run['seed']} {phrasing}", run[f"{phrasing}_ac_cons20"])
    for phrasing in ("direct", "para"):
        print_pair(f"3-hop {bc3['model']} s{bc3['seed']} {phrasing}", bc3[f"{phrasing}_ad_cons20_rem_vs_nrem"])
    graph = bc["shared_graph"]
    print(f"Two-hop descriptive totals across {bc['n_runs']} runs on the shared {graph['n_origins']}-item graph "
          f"({graph['distinct_consolidated_origins_across_runs']} distinct consolidated origins):")
    for phrasing in ("direct", "para"):
        row = bc["pooled_descriptive"][f"{phrasing}_ac"]
        print(f"  {phrasing}: {row['k_treatment']}/{row['n']} vs {row['k_control']}/{row['n']} origin-run exposures")
    coding = audit["breakthrough_d_code_schema_v31"]["pooled_24_tasks"]["schema_vs_nrem"]["unseen_pytest_pass"]
    print(f"Code pass counts: {coding['k_treatment']}/{coding['n']} vs {coding['k_control']}/{coding['n']} model-task exposures.")
    recovery = audit["breakthrough_b_zerobuf_contrastive"]["pooled_cycle2_all_j40_contrastive_vs_naive"]
    print(f"Cycle-2 dream recovery: {recovery['rate_treatment']:.1%} vs {recovery['rate_control']:.1%} across two models.")
    ortho = audit["breakthrough_a_ortho_sleep_30cycles"]["pooled_30_cycles_vs_v1_soft_rollover"]
    print(f"Ortho-Sleep: mean KL reduction {ortho['mean_diff']:.5f} across {ortho['n_pairs']} matched checkpoints.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
