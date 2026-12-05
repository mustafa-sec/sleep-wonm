#!/usr/bin/env python3
"""
Wave 6 Statistical Analyzer & Parity Auditor (`analyze_wave6.py`)
=================================================================

Pure-stdlib, deterministic statistical analysis and parity verification for all
three Wave 6 NeurIPS Best-Paper experiments:

  1. Wave 6D (`zerobuf_factorial_ablation.py`):
     - Exact 2x2 factorial main-effect and interaction contrast decomposition
       across (Naive vs Contrastive) x (Unprojected vs Ortho P_perp)
     - Exact 2x2 ANOVA F-tests (for n >= 2 replicated seeds via pure-stdlib
       regularized incomplete beta) and multi-cycle paired sign-flip tests
     - Independent strict parity audit: literal 0 B stored prompts across all
       checkpoints and Sleep events, identical effective Sleep LR, identical
       init_a_scale, identical retained dream count k_retain, identical
       optimizer steps, and identical Sleep-1 candidate pool digests
  2. Wave 6B (`mquake_real_rem.py`):
     - 8-block paired bootstrap 95% CIs (20,000 resamples, seed 20260417),
       exact two-sided paired sign tests, exact 2^B sign-flip permutation
       tests, and Holm-Bonferroni step-down adjusted p-values (family size 2)
     - Temporal vs counterfactual stratum differences, foil harm/false-change
       audits, locality preservation, matched-NREM budget parity, and
       prespecified primary-criteria verdict
  3. Wave 6A (`cross_epoch_donor_rem.py`):
     - 8-world paired donor-flip (donor_em - original_em), Cycle-2 -> Cycle-5
       same-origin survival (with Wilson 95% CIs), intact vs matched-NREM
       paired lift and Known-150 retention checks
     - Theorem 7 information-theoretic weight-channel bounds: exact erased
       null q/K (and forced-choice 1/K), Pinsker Eq. (25) mutual-information
       lower bound, and sharp Fano Eq. (26) mutual-information lower bound
       in both nats and bits, plus clean-process SHA-256 chain & budget parity

Uses Python standard library only (zero torch/numpy/scipy dependencies).

Usage:
  python3 wonm-v2/analyze_wave6.py --self-test
  python3 wonm-v2/analyze_wave6.py --results-dir wonm-v2/results --json
  python3 wonm-v2/analyze_wave6.py --out wonm-v2/results/wave6_analysis.json
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import sys
from typing import Any, Sequence


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_RESULTS_DIR = SCRIPT_DIR / "results"
DEFAULT_MQUAKE_BLOCKS_PATH = SCRIPT_DIR / "data" / "mquake_blocks_v1.json"
FACTORIAL_ARMS: tuple[str, ...] = (
    "naive_unproj",
    "naive_ortho",
    "contrastive_unproj",
    "contrastive_ortho",
)
MQUAKE_PRIMARY_SEED = 20260417


# ---------------------------------------------------------------------------
# Pure-Stdlib Exact Statistical Primitives
# ---------------------------------------------------------------------------
def exact_sign_test_two_sided(values: Sequence[float], tol: float = 1e-12) -> dict[str, Any]:
    """Exact two-sided binomial sign test over nonzero paired differences."""
    pos = sum(1 for x in values if x > tol)
    neg = sum(1 for x in values if x < -tol)
    ties = len(values) - pos - neg
    n_nz = pos + neg
    if n_nz == 0:
        p = 1.0
    else:
        k = min(pos, neg)
        p = min(1.0, 2.0 * sum(math.comb(n_nz, i) for i in range(k + 1)) / (2.0**n_nz))
    return {
        "n_total": len(values),
        "n_nonzero": n_nz,
        "positive": pos,
        "negative": neg,
        "ties": ties,
        "p_two_sided": p,
    }


def exact_sign_flip_perm_two_sided(
    values: Sequence[float],
    *,
    max_exact_n: int = 14,
    n_mc: int = 20000,
    seed: int = MQUAKE_PRIMARY_SEED,
    tol: float = 1e-12,
) -> dict[str, Any]:
    """Exact 2^n two-sided paired sign-flip permutation test (MC fallback for n > max_exact_n)."""
    vals = [float(x) for x in values]
    n = len(vals)
    if n == 0:
        return {"n": 0, "mean_diff": 0.0, "method": "empty", "p_two_sided": 1.0}
    obs = abs(sum(vals))
    if obs <= tol:
        return {"n": n, "mean_diff": 0.0, "method": f"exact_2^{n}" if n <= max_exact_n else f"mc_{n_mc}", "p_two_sided": 1.0}
    if n <= max_exact_n:
        extreme = 0
        total = 1 << n
        for mask in range(total):
            s = 0.0
            for i, v in enumerate(vals):
                s += v if ((mask >> i) & 1) else -v
            if abs(s) >= obs - tol:
                extreme += 1
        return {
            "n": n,
            "mean_diff": round(sum(vals) / n, 6),
            "method": f"exact_2^{n}",
            "extreme_count": extreme,
            "total_flips": total,
            "p_two_sided": extreme / total,
        }
    rng = random.Random(seed)
    extreme = 0
    for _ in range(n_mc):
        s = sum(v if rng.getrandbits(1) else -v for v in vals)
        if abs(s) >= obs - tol:
            extreme += 1
    return {
        "n": n,
        "mean_diff": round(sum(vals) / n, 6),
        "method": f"mc_{n_mc}",
        "p_two_sided": (extreme + 1.0) / (n_mc + 1.0),
    }


def paired_bootstrap_ci(
    values: Sequence[float],
    *,
    n_resamples: int = 20000,
    seed: int = MQUAKE_PRIMARY_SEED,
) -> dict[str, Any]:
    """Deterministic paired percentile 95% bootstrap CI matching Wave 6B seed conventions."""
    vals = [float(x) for x in values]
    n = len(vals)
    if n == 0:
        return {"n": 0, "mean": None, "sd": None, "ci95_lo": None, "ci95_hi": None}
    mean_v = statistics.mean(vals)
    sd_v = statistics.stdev(vals) if n > 1 else 0.0
    if n == 1:
        return {
            "n": 1,
            "mean": round(mean_v, 6),
            "sd": None,
            "ci95_lo": round(mean_v, 6),
            "ci95_hi": round(mean_v, 6),
            "n_resamples": n_resamples,
        }
    min_v = min(vals)
    max_v = max(vals)
    if abs(max_v - min_v) <= 1e-15:
        return {
            "n": n,
            "mean": round(mean_v, 6),
            "sd": 0.0,
            "ci95_lo": round(mean_v, 6),
            "ci95_hi": round(mean_v, 6),
            "min": round(min_v, 6),
            "max": round(max_v, 6),
            "n_resamples": n_resamples,
        }
    rng = random.Random(seed)
    inv_n = 1.0 / n
    draws = sorted(sum(rng.choices(vals, k=n)) * inv_n for _ in range(n_resamples))
    lo_idx = max(0, int(0.025 * n_resamples) - 1)
    hi_idx = min(n_resamples - 1, int(0.975 * n_resamples) - 1)
    return {
        "n": n,
        "mean": round(mean_v, 6),
        "sd": round(sd_v, 6),
        "ci95_lo": round(draws[lo_idx], 6),
        "ci95_hi": round(draws[hi_idx], 6),
        "min": round(min_v, 6),
        "max": round(max_v, 6),
        "n_resamples": n_resamples,
    }


def holm_bonferroni(
    p_values: dict[str, float],
    *,
    family_size: int | None = None,
) -> dict[str, float]:
    """Exact Holm-Bonferroni step-down adjusted p-values (optional fixed family size)."""
    m = max(len(p_values), int(family_size or 0))
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for idx, (key, raw_p) in enumerate(sorted(p_values.items(), key=lambda kv: kv[1])):
        mult = max(1, m - idx)
        adj = min(1.0, float(raw_p) * mult)
        running_max = max(running_max, adj)
        adjusted[key] = running_max
    return adjusted


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for regularized incomplete beta I_x(a, b) (Modified Lentz)."""
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """Pure-stdlib regularized incomplete beta I_x(a, b) for exact F-distribution p-values."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    bt = math.exp(a * math.log(x) + b * math.log(1.0 - x) - lbeta)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def f_test_upper_tail_p(f_stat: float, df1: int, df2: int) -> float:
    """Exact upper-tail p-value P(F_{df1, df2} >= f_stat)."""
    if df1 <= 0 or df2 <= 0:
        return 1.0
    if f_stat <= 0.0:
        return 1.0
    if not math.isfinite(f_stat):
        return 0.0
    x = df2 / (df2 + df1 * f_stat)
    return max(0.0, min(1.0, regularized_incomplete_beta(0.5 * df2, 0.5 * df1, x)))


def _binary_entropy_nats(e: float) -> float:
    if e <= 0.0 or e >= 1.0:
        return 0.0
    return -(e * math.log(e) + (1.0 - e) * math.log(1.0 - e))


def theorem7_bounds(p_hit: float, q_valid: float, k: int) -> dict[str, Any]:
    """
    Compute exact Theorem 7 (THEORY_V2.md Eq. 25 & Eq. 26) information-theoretic
    weight-channel bounds for a K-bridge world:
      - Exact erased-channel baseline: p_erased = q_valid / K (forced-choice 1/K)
      - Pinsker MI lower bound (Eq. 25): I(J; W | X) >= 2 * max(0, p_hit - 1/K)^2 nats
      - Sharp Fano MI lower bound (Eq. 26):
          with completed decoder error e <= min(1 - 1/K, max(0, 1 - p_hit)),
          I(J; W | X) >= log(K) - h_2(e) - e * log(K - 1) nats
    """
    if k < 2:
        raise ValueError(f"Theorem 7 requires K >= 2, got {k}")
    p = max(0.0, min(1.0, float(p_hit)))
    q = max(0.0, min(1.0, float(q_valid)))
    chance_forced = 1.0 / k
    chance_erased_q = q / k
    excess_over_chance = max(0.0, p - chance_forced)
    i_pinsker_nats = 2.0 * (excess_over_chance**2)

    # Completed decoder replaces abstentions/invalid outputs by an independent uniform
    # in-support guess, giving error e_completed <= 1 - p (capped at 1 - 1/K for Fano).
    e_completed = min(1.0 - chance_forced, max(0.0, 1.0 - p))
    if p <= chance_forced:
        i_fano_nats = 0.0
    else:
        i_fano_nats = max(
            0.0,
            math.log(k) - _binary_entropy_nats(e_completed) - e_completed * math.log(k - 1),
        )
    ln2 = math.log(2.0)
    return {
        "k_bridges": k,
        "observed_hit_rate": round(p, 6),
        "valid_endpoint_rate_q": round(q, 6),
        "forced_choice_chance_1_over_k": round(chance_forced, 6),
        "erased_exact_null_q_over_k": round(chance_erased_q, 6),
        "excess_over_1_over_k": round(p - chance_forced, 6),
        "excess_over_q_over_k": round(p - chance_erased_q, 6),
        "pinsker_mi_lower_bound_nats": round(i_pinsker_nats, 6),
        "pinsker_mi_lower_bound_bits": round(i_pinsker_nats / ln2, 6),
        "fano_mi_lower_bound_nats": round(i_fano_nats, 6),
        "fano_mi_lower_bound_bits": round(i_fano_nats / ln2, 6),
        "fano_tighter_than_pinsker": i_fano_nats + 1e-12 >= i_pinsker_nats,
    }


# ---------------------------------------------------------------------------
# Wave 6D: Controlled 2x2 Zero-Buffer Factorial Ablation Analyzer
# ---------------------------------------------------------------------------
def _extract_wave6d_endpoint(traj: dict[str, Any]) -> dict[str, float]:
    pts = traj.get("points") or []
    if not pts:
        return {}
    last = pts[-1]
    cf = last.get("cycle_f1s") or {}
    ordered_cf = [float(v) for _, v in sorted(cf.items())] if cf else []
    evs = traj.get("sleep_events") or []
    bg_vals = [float(e["bg_proj_energy_ratio"]) for e in evs if e.get("bg_proj_energy_ratio") is not None]
    mem_vals = [float(e["mem_proj_energy_ratio"]) for e in evs if e.get("mem_proj_energy_ratio") is not None]
    return {
        "new_f1": float(last.get("new_f1", 0.0)),
        "new_em": float(last.get("new_em", 0.0)),
        "final_cycle_f1": ordered_cf[-1] if ordered_cf else float(last.get("new_f1", 0.0)),
        "min_cycle_f1": min(ordered_cf) if ordered_cf else float(last.get("new_f1", 0.0)),
        "known_f1": float(last.get("known_f1", 0.0)),
        "mmlu_acc": float(last.get("mmlu_acc", 0.0)),
        "wt_ppl": float(last.get("wt_ppl", 0.0)),
        "wt_kl": float(last.get("wt_kl", 0.0)),
        "max_bg_proj_energy_ratio": max(bg_vals) if bg_vals else 0.0,
        "max_mem_proj_energy_ratio": max(mem_vals) if mem_vals else 0.0,
    }


def _independent_parity_audit_wave6d(payload: dict[str, Any]) -> dict[str, Any]:
    """Independently re-audit every 0 B, LR, init_a_scale, k_retain, and step parity invariant."""
    trajs = payload.get("trajectories") or {}
    present = [a for a in FACTORIAL_ARMS if a in trajs]
    violations: list[str] = []

    zero_prompt_ok = True
    for arm in list(FACTORIAL_ARMS) + ["v1_hard_c1"]:
        if arm not in trajs:
            continue
        tr = trajs[arm]
        if int(tr.get("stored_prompt_bytes", -1)) != 0:
            zero_prompt_ok = False
            violations.append(f"{arm}: trajectory stored_prompt_bytes={tr.get('stored_prompt_bytes')}")
        for idx, pt in enumerate(tr.get("points") or []):
            if int(pt.get("stored_prompt_bytes", -1)) != 0:
                zero_prompt_ok = False
                violations.append(f"{arm} point[{idx}]: stored_prompt_bytes={pt.get('stored_prompt_bytes')}")
        for idx, ev in enumerate(tr.get("sleep_events") or []):
            if int(ev.get("stored_prompt_bytes", -1)) != 0:
                zero_prompt_ok = False
                violations.append(f"{arm} sleep[{idx}]: stored_prompt_bytes={ev.get('stored_prompt_bytes')}")

    prompted_nonzero = None
    if "prompted_upper" in trajs:
        prompted_nonzero = int(trajs["prompted_upper"].get("stored_prompt_bytes", 0)) > 0
        if not prompted_nonzero:
            violations.append("prompted_upper recorded 0 stored_prompt_bytes")

    eff_lr_ok = True
    init_a_ok = True
    k_retain_ok = True
    opt_steps_ok = True
    sleep1_pool_ok = True
    n_sleeps = min((len(trajs[a].get("sleep_events") or []) for a in present), default=0)

    if len(present) < 4:
        violations.append(f"Incomplete 2x2 design: present={present}")
    if n_sleeps == 0:
        eff_lr_ok = init_a_ok = k_retain_ok = opt_steps_ok = sleep1_pool_ok = False
        violations.append("No Sleep events present across factorial arms")

    per_cycle: list[dict[str, Any]] = []
    for ci in range(n_sleeps):
        evs = {a: trajs[a]["sleep_events"][ci] for a in present}
        lrs = [
            float(evs[a].get("eff_sleep_lr", trajs[a].get("eff_sleep_lr", 0.0)))
            for a in present
        ]
        if max(lrs) - min(lrs) > 1e-10:
            eff_lr_ok = False
            violations.append(f"Sleep {ci + 1}: eff_sleep_lr mismatch {lrs}")

        inits = [
            float(evs[a]["init_a_scale"])
            for a in present
            if evs[a].get("init_a_scale") is not None
        ]
        if len(inits) == len(present) and (max(inits) - min(inits) > 1e-10):
            init_a_ok = False
            violations.append(f"Sleep {ci + 1}: init_a_scale mismatch {inits}")

        kept = [
            int(
                evs[a].get(
                    "n_kept_dreams",
                    evs[a].get("n_dreams_kept", evs[a].get("n_dreams", -1)),
                )
            )
            for a in present
        ]
        if len(set(kept)) != 1 or kept[0] <= 0:
            k_retain_ok = False
            violations.append(f"Sleep {ci + 1}: retained dream count mismatch {kept}")

        steps = [int(evs[a].get("n_opt_steps", -1)) for a in present]
        if len(set(steps)) != 1 or steps[0] <= 0:
            opt_steps_ok = False
            violations.append(f"Sleep {ci + 1}: n_opt_steps mismatch {steps}")

        pdigs = [evs[a].get("candidate_pool_digest") for a in present]
        if ci == 0 and all(p is not None for p in pdigs):
            if len(set(pdigs)) != 1:
                sleep1_pool_ok = False
                violations.append(f"Sleep 1: candidate_pool_digest mismatch {pdigs}")

        per_cycle.append(
            {
                "cycle": ci + 1,
                "eff_sleep_lr": lrs[0] if lrs else None,
                "n_kept_dreams": kept[0] if len(set(kept)) == 1 else kept,
                "n_opt_steps": steps[0] if len(set(steps)) == 1 else steps,
                "sleep1_pool_shared": (len(set(pdigs)) == 1) if (ci == 0 and all(p is not None for p in pdigs)) else None,
            }
        )

    passed = (
        len(present) == 4
        and zero_prompt_ok
        and eff_lr_ok
        and init_a_ok
        and k_retain_ok
        and opt_steps_ok
        and sleep1_pool_ok
        and len(violations) == 0
    )
    archived_audit = payload.get("parity_audit")
    archived_matches = (
        bool(archived_audit.get("passed")) == passed
        if isinstance(archived_audit, dict) and "passed" in archived_audit
        else None
    )
    return {
        "passed": passed,
        "complete_2x2": len(present) == 4,
        "zero_prompt_bytes_all": zero_prompt_ok,
        "prompted_oracle_nonzero": prompted_nonzero,
        "eff_sleep_lr_identical": eff_lr_ok,
        "init_a_scale_identical": init_a_ok,
        "k_retain_identical": k_retain_ok,
        "opt_steps_identical": opt_steps_ok,
        "sleep1_pool_identical": sleep1_pool_ok,
        "n_sleep_events": n_sleeps,
        "per_cycle": per_cycle,
        "violations": violations,
        "archived_parity_matches_independent": archived_matches,
    }


def analyze_wave6d_factorial(
    payloads: Sequence[dict[str, Any]],
    sources: Sequence[str],
) -> dict[str, Any]:
    """
    Compute exact 2x2 factorial contrasts, 2x2 ANOVA F-tests (for n >= 2 seeds),
    sequential-checkpoint paired sign-flip tests, past-the-wall lift vs v1_hard_c1,
    and independent strict parity audits for Wave 6D Zero-Buffer Factorial Ablations.
    """
    if not payloads:
        return {"status": "pending", "n_runs": 0, "sources": []}

    metric_names = ("new_f1", "new_em", "final_cycle_f1", "min_cycle_f1", "known_f1", "mmlu_acc", "wt_ppl", "wt_kl")
    parity_reports = [_independent_parity_audit_wave6d(p) for p in payloads]
    complete_runs = [
        (src, p, pr)
        for src, p, pr in zip(sources, payloads, parity_reports)
        if pr["complete_2x2"]
    ]
    if not complete_runs:
        return {
            "status": "incomplete",
            "n_runs": len(payloads),
            "sources": list(sources),
            "parity_audits": parity_reports,
        }

    # Collect per-replicate cell arrays for exact 2x2 ANOVA and contrast CIs
    n_rep = len(complete_runs)
    cell_obs: dict[str, dict[str, list[float]]] = {
        m: {a: [] for a in FACTORIAL_ARMS} for m in metric_names
    }
    cycle_contrasts: dict[str, dict[str, list[float]]] = {
        m: {"contrastive_main": [], "ortho_main": [], "interaction": []}
        for m in ("new_f1", "known_f1", "mmlu_acc", "wt_ppl", "wt_kl")
    }
    hard_c1_endpoints: list[dict[str, float]] = []
    upper_endpoints: list[dict[str, float]] = []

    for _src, p, _pr in complete_runs:
        trajs = p["trajectories"]
        eps = {a: _extract_wave6d_endpoint(trajs[a]) for a in FACTORIAL_ARMS}
        for m in metric_names:
            for a in FACTORIAL_ARMS:
                cell_obs[m][a].append(eps[a][m])
        if "v1_hard_c1" in trajs:
            hard_c1_endpoints.append(_extract_wave6d_endpoint(trajs["v1_hard_c1"]))
        if "prompted_upper" in trajs:
            upper_endpoints.append(_extract_wave6d_endpoint(trajs["prompted_upper"]))

        # Per-checkpoint sequential contrasts (for single-seed & multi-seed trajectory checks)
        n_pts = min(len(trajs[a].get("points") or []) for a in FACTORIAL_ARMS)
        for ci in range(n_pts):
            pts_c = {a: trajs[a]["points"][ci] for a in FACTORIAL_ARMS}
            for m in ("new_f1", "known_f1", "mmlu_acc", "wt_ppl", "wt_kl"):
                nu, no = float(pts_c["naive_unproj"][m]), float(pts_c["naive_ortho"][m])
                cu, co = float(pts_c["contrastive_unproj"][m]), float(pts_c["contrastive_ortho"][m])
                cycle_contrasts[m]["contrastive_main"].append(0.5 * ((cu - nu) + (co - no)))
                cycle_contrasts[m]["ortho_main"].append(0.5 * ((no - nu) + (co - cu)))
                cycle_contrasts[m]["interaction"].append((co - cu) - (no - nu))

    metrics_out: dict[str, Any] = {}
    for m in metric_names:
        nd = 6 if m == "wt_kl" else 4
        nu_v = cell_obs[m]["naive_unproj"]
        no_v = cell_obs[m]["naive_ortho"]
        cu_v = cell_obs[m]["contrastive_unproj"]
        co_v = cell_obs[m]["contrastive_ortho"]

        nu_m, no_m = statistics.mean(nu_v), statistics.mean(no_v)
        cu_m, co_m = statistics.mean(cu_v), statistics.mean(co_v)
        c_unproj = [cu - nu for cu, nu in zip(cu_v, nu_v)]
        c_ortho = [co - no for co, no in zip(co_v, no_v)]
        o_naive = [no - nu for no, nu in zip(no_v, nu_v)]
        o_contr = [co - cu for co, cu in zip(co_v, cu_v)]
        c_main = [0.5 * (a + b) for a, b in zip(c_unproj, c_ortho)]
        o_main = [0.5 * (a + b) for a, b in zip(o_naive, o_contr)]
        inter = [(co - cu) - (no - nu) for nu, no, cu, co in zip(nu_v, no_v, cu_v, co_v)]

        # Exact balanced 2x2 ANOVA Sums of Squares (n_rep observations per cell)
        grand = 0.25 * (nu_m + no_m + cu_m + co_m)
        ss_a = n_rep * ((0.5 * (cu_m + co_m) - grand) ** 2 + (0.5 * (nu_m + no_m) - grand) ** 2) * 2.0
        ss_b = n_rep * ((0.5 * (no_m + co_m) - grand) ** 2 + (0.5 * (nu_m + cu_m) - grand) ** 2) * 2.0
        ss_ab = (n_rep / 4.0) * (((co_m - cu_m) - (no_m - nu_m)) ** 2)
        ss_err = sum(
            sum((x - mu) ** 2 for x in arr)
            for arr, mu in ((nu_v, nu_m), (no_v, no_m), (cu_v, cu_m), (co_v, co_m))
        )
        df_err = 4 * (n_rep - 1)
        if df_err > 0:
            ms_err = ss_err / df_err
            f_a = (ss_a / ms_err) if ms_err > 0 else (math.inf if ss_a > 0 else 0.0)
            f_b = (ss_b / ms_err) if ms_err > 0 else (math.inf if ss_b > 0 else 0.0)
            f_ab = (ss_ab / ms_err) if ms_err > 0 else (math.inf if ss_ab > 0 else 0.0)
            anova_block: dict[str, Any] = {
                "df_effect": 1,
                "df_error": df_err,
                "ss_contrastive": round(ss_a, 8),
                "ss_ortho": round(ss_b, 8),
                "ss_interaction": round(ss_ab, 8),
                "ss_error": round(ss_err, 8),
                "f_contrastive": round(f_a, 4) if math.isfinite(f_a) else None,
                "p_contrastive": f_test_upper_tail_p(f_a, 1, df_err),
                "f_ortho": round(f_b, 4) if math.isfinite(f_b) else None,
                "p_ortho": f_test_upper_tail_p(f_b, 1, df_err),
                "f_interaction": round(f_ab, 4) if math.isfinite(f_ab) else None,
                "p_interaction": f_test_upper_tail_p(f_ab, 1, df_err),
            }
        else:
            anova_block = {
                "df_effect": 1,
                "df_error": 0,
                "ss_contrastive": round(ss_a, 8),
                "ss_ortho": round(ss_b, 8),
                "ss_interaction": round(ss_ab, 8),
                "note": "Single replicate (df_error=0), ANOVA F-test requires n >= 2 seeds.",
            }

        def _cell_stat(arr: list[float]) -> dict[str, Any]:
            return {
                "mean": round(statistics.mean(arr), nd),
                "sd": round(statistics.stdev(arr), nd) if len(arr) > 1 else None,
            }

        entry: dict[str, Any] = {
            "cells": {
                "naive_unproj": _cell_stat(nu_v),
                "naive_ortho": _cell_stat(no_v),
                "contrastive_unproj": _cell_stat(cu_v),
                "contrastive_ortho": _cell_stat(co_v),
            },
            "contrasts": {
                "contrastive_at_unproj": _cell_stat(c_unproj),
                "contrastive_at_ortho": _cell_stat(c_ortho),
                "contrastive_main_effect": _cell_stat(c_main),
                "ortho_at_naive": _cell_stat(o_naive),
                "ortho_at_contrastive": _cell_stat(o_contr),
                "ortho_main_effect": _cell_stat(o_main),
                "interaction_effect": _cell_stat(inter),
            },
            "anova_2x2": anova_block,
        }
        if m in cycle_contrasts:
            entry["sequential_checkpoint_sign_flip_ref"] = {
                cname: exact_sign_flip_perm_two_sided(cvals)
                for cname, cvals in cycle_contrasts[m].items()
            }
        metrics_out[m] = entry

    wall_lift: dict[str, Any] = {}
    if hard_c1_endpoints:
        h_new = statistics.mean(x["new_f1"] for x in hard_c1_endpoints)
        h_fc = statistics.mean(x["final_cycle_f1"] for x in hard_c1_endpoints)
        co_new = statistics.mean(cell_obs["new_f1"]["contrastive_ortho"])
        no_new = statistics.mean(cell_obs["new_f1"]["naive_ortho"])
        cu_new = statistics.mean(cell_obs["new_f1"]["contrastive_unproj"])
        nu_new = statistics.mean(cell_obs["new_f1"]["naive_unproj"])
        co_fc = statistics.mean(cell_obs["final_cycle_f1"]["contrastive_ortho"])
        wall_lift = {
            "v1_hard_c1_new_f1": round(h_new, 2),
            "v1_hard_c1_final_cycle_f1": round(h_fc, 2),
            "contrastive_ortho_minus_hard_c1_pp": round(co_new - h_new, 2),
            "contrastive_ortho_final_cycle_minus_hard_c1_pp": round(co_fc - h_fc, 2),
            "naive_ortho_minus_hard_c1_pp": round(no_new - h_new, 2),
            "contrastive_unproj_minus_hard_c1_pp": round(cu_new - h_new, 2),
            "naive_unproj_minus_hard_c1_pp": round(nu_new - h_new, 2),
        }
    if upper_endpoints:
        u_kl = statistics.mean(x["wt_kl"] for x in upper_endpoints)
        u_new = statistics.mean(x["new_f1"] for x in upper_endpoints)
        u_known = statistics.mean(x["known_f1"] for x in upper_endpoints)
        co_kl = statistics.mean(cell_obs["wt_kl"]["contrastive_ortho"])
        no_known = statistics.mean(cell_obs["known_f1"]["naive_ortho"])
        co_known = statistics.mean(cell_obs["known_f1"]["contrastive_ortho"])
        wall_lift["prompted_upper_new_f1"] = round(u_new, 2)
        wall_lift["prompted_upper_known_f1"] = round(u_known, 2)
        wall_lift["naive_ortho_known_minus_upper_pp"] = round(no_known - u_known, 2)
        wall_lift["contrastive_ortho_known_minus_upper_pp"] = round(co_known - u_known, 2)
        wall_lift["prompted_upper_wt_kl"] = round(u_kl, 6)
        wall_lift["kl_ratio_upper_over_contrastive_ortho"] = round(u_kl / co_kl, 4) if co_kl > 0 else None

    first_p = complete_runs[0][1]
    return {
        "status": "complete",
        "model": first_p.get("model", "unknown"),
        "n_total": first_p.get("n_total"),
        "sleep_every": first_p.get("sleep_every"),
        "n_replicates": n_rep,
        "seeds": [int(p.get("seed", 42)) for _s, p, _pr in complete_runs],
        "sources": [s for s, _p, _pr in complete_runs],
        "all_parity_audits_passed": all(pr["passed"] for _s, _p, pr in complete_runs),
        "parity_audits_by_source": {s: pr for s, _p, pr in complete_runs},
        "metrics_2x2": metrics_out,
        "past_the_wall_and_oracle_comparisons": wall_lift,
    }


# ---------------------------------------------------------------------------
# Wave 6B: Official MQuAKE-Remastered 8-Block Paired Inference Analyzer
# ---------------------------------------------------------------------------
def load_mquake_adjudication_metadata(
    blocks_path: Path = DEFAULT_MQUAKE_BLOCKS_PATH,
) -> dict[str, Any]:
    """
    Read adjudication flags (`snapshot_audit.flagged_origins`) and temporal
    effective-start splits (`> 2021-04` vs `<= 2021-04`) directly from sealed
    `wonm-v2/data/mquake_blocks_v1.json`.
    """
    p = Path(blocks_path)
    if not p.is_file():
        return {
            "available": False,
            "path": str(p),
            "flagged_origins": [],
            "dev_flagged_origins": [],
            "test_flagged_origins": [],
        }
    data = json.loads(p.read_text(encoding="utf-8"))
    sa = data.get("snapshot_audit") or {}
    flagged_map = sa.get("flagged_origins") or {}
    flagged_set = set(flagged_map.keys())
    dev_flagged: list[str] = []
    test_flagged: list[str] = []
    n_dev = n_test = 0
    t_dev_post = t_dev_pre = t_test_post = t_test_pre = 0
    for blk in data.get("blocks") or []:
        bid = str(blk.get("block_id", ""))
        edits = (blk.get("sealed_eval") or {}).get("edits") or []
        for e in edits:
            oid = str(e.get("origin_id", ""))
            is_dev = bid == "dev"
            if is_dev:
                n_dev += 1
                if oid in flagged_set:
                    dev_flagged.append(oid)
            else:
                n_test += 1
                if oid in flagged_set:
                    test_flagged.append(oid)
            if e.get("stratum") == "temporal":
                es = str(e.get("documented_effective_start") or "")
                is_post = len(es) >= 7 and es[:7] > "2021-04"
                if is_dev:
                    if is_post:
                        t_dev_post += 1
                    else:
                        t_dev_pre += 1
                else:
                    if is_post:
                        t_test_post += 1
                    else:
                        t_test_pre += 1
    return {
        "available": True,
        "path": str(p),
        "bundle_seal": data.get("seal_sha256"),
        "snapshot_audit_sha256": sa.get("sha256"),
        "flagged_origins": sorted(flagged_set),
        "dev_flagged_origins": sorted(dev_flagged),
        "test_flagged_origins": sorted(test_flagged),
        "n_dev_total": n_dev,
        "n_dev_flagged": len(dev_flagged),
        "n_dev_clean": n_dev - len(dev_flagged),
        "n_test_total": n_test,
        "n_test_flagged": len(test_flagged),
        "n_test_clean": n_test - len(test_flagged),
        "temporal_dev_post_apr2021": t_dev_post,
        "temporal_dev_pre_or_at_apr2021": t_dev_pre,
        "temporal_test_post_apr2021": t_test_post,
        "temporal_test_pre_or_at_apr2021": t_test_pre,
    }


def _summarize_origin_subset(
    active_blocks: list[dict[str, Any]],
    arms_present: list[str],
    primary_comps: list[str],
    row_filter: Any,
    *,
    fallback_timing_key: str | None = None,
) -> dict[str, Any]:
    """
    Compute per-arm exact pooled + block-bootstrap metrics and Holm-corrected
    paired tests (`rem_sleep_wonm` vs primary comparators) on any subset of
    MQuAKE origins across `active_blocks`.
    """
    has_origins = any(
        isinstance((b.get(a) or {}).get("score", {}).get("origins"), list)
        and len((b.get(a) or {}).get("score", {}).get("origins") or []) > 0
        for b in active_blocks
        for a in arms_present
    )

    def _block_metrics(block: dict[str, Any], arm: str) -> dict[str, Any] | None:
        sc = (block.get(arm) or {}).get("score")
        if not isinstance(sc, dict):
            return None
        origins = sc.get("origins")
        if has_origins and isinstance(origins, list) and origins:
            rows = [r for r in origins if row_filter(r)]
            if not rows:
                return None
            t_rows = [r for r in rows if r.get("stratum") == "temporal"]
            c_rows = [r for r in rows if r.get("stratum") == "counterfactual"]
            return {
                "n": len(rows),
                "both_hits": sum(1 for r in rows if r.get("both")),
                "both_para_em": statistics.mean(1.0 if r.get("both") else 0.0 for r in rows),
                "mean_sum": sum(float(r.get("mean", 0.0)) for r in rows),
                "mean_para_em": statistics.mean(float(r.get("mean", 0.0)) for r in rows),
                "one_hop_hits": sum(1 for r in rows if r.get("one_hop")),
                "one_hop_em": statistics.mean(1.0 if r.get("one_hop") else 0.0 for r in rows),
                "n_temporal": len(t_rows),
                "temporal_both_hits": sum(1 for r in t_rows if r.get("both")),
                "n_counterfactual": len(c_rows),
                "counterfactual_both_hits": sum(1 for r in c_rows if r.get("both")),
            }
        if fallback_timing_key is not None:
            tt = (sc.get("temporal_timing") or {}).get(fallback_timing_key)
            if isinstance(tt, dict) and int(tt.get("n") or 0) > 0 and tt.get("both_para_em") is not None:
                n_k = int(tt["n"])
                bp = float(tt["both_para_em"])
                mp = float(tt.get("mean_para_em", bp) or 0.0)
                oh = float(tt.get("one_hop_em", 0.0) or 0.0)
                return {
                    "n": n_k,
                    "both_hits": int(round(bp * n_k)),
                    "both_para_em": bp,
                    "mean_sum": mp * n_k,
                    "mean_para_em": mp,
                    "one_hop_hits": int(round(oh * n_k)),
                    "one_hop_em": oh,
                    "n_temporal": n_k,
                    "temporal_both_hits": int(round(bp * n_k)),
                    "n_counterfactual": 0,
                    "counterfactual_both_hits": 0,
                }
        return None

    arm_stats: dict[str, Any] = {}
    ref_n = 0
    ref_t = 0
    ref_c = 0
    ref_blocks = 0
    for arm in arms_present:
        per_blk = [m for b in active_blocks if (m := _block_metrics(b, arm)) is not None]
        if not per_blk:
            continue
        tot_n = sum(m["n"] for m in per_blk)
        tot_t = sum(m["n_temporal"] for m in per_blk)
        tot_c = sum(m["n_counterfactual"] for m in per_blk)
        if tot_n > ref_n:
            ref_n, ref_t, ref_c, ref_blocks = tot_n, tot_t, tot_c, len(per_blk)
        arm_stats[arm] = {
            "n_origins": tot_n,
            "n_blocks_with_items": len(per_blk),
            "both_para_em_pooled": round(sum(m["both_hits"] for m in per_blk) / max(1, tot_n), 6),
            "both_para_em_block_bootstrap": paired_bootstrap_ci([m["both_para_em"] for m in per_blk]),
            "mean_para_em_pooled": round(sum(m["mean_sum"] for m in per_blk) / max(1, tot_n), 6),
            "mean_para_em_block_bootstrap": paired_bootstrap_ci([m["mean_para_em"] for m in per_blk]),
            "one_hop_em_pooled": round(sum(m["one_hop_hits"] for m in per_blk) / max(1, tot_n), 6),
            "temporal_both_para_em": (
                round(sum(m["temporal_both_hits"] for m in per_blk) / tot_t, 6) if tot_t > 0 else None
            ),
            "counterfactual_both_para_em": (
                round(sum(m["counterfactual_both_hits"] for m in per_blk) / tot_c, 6) if tot_c > 0 else None
            ),
        }

    paired_out: dict[str, Any] = {}
    raw_ps: dict[str, float] = {}
    for comp in primary_comps:
        deltas = []
        for b in active_blocks:
            lm = _block_metrics(b, "rem_sleep_wonm")
            rm = _block_metrics(b, comp)
            if lm is not None and rm is not None:
                deltas.append(lm["both_para_em"] - rm["both_para_em"])
        if not deltas:
            continue
        sign_r = exact_sign_test_two_sided(deltas)
        perm_r = exact_sign_flip_perm_two_sided(deltas)
        boot_r = paired_bootstrap_ci(deltas)
        paired_out[comp] = {
            "n_blocks": len(deltas),
            "paired_block_differences": [round(d, 6) for d in deltas],
            "bootstrap_95ci": boot_r,
            "sign_test": sign_r,
            "sign_flip_perm": perm_r,
        }
        raw_ps[comp] = sign_r["p_two_sided"]
    holm_p = holm_bonferroni(raw_ps, family_size=2)
    for comp, entry in paired_out.items():
        entry["holm_p"] = holm_p[comp]

    return {
        "origins_available": has_origins or (fallback_timing_key is not None and ref_n > 0),
        "n_origins": ref_n,
        "n_temporal": ref_t,
        "n_counterfactual": ref_c,
        "n_blocks_with_items": ref_blocks,
        "arms": arm_stats,
        "paired_tests_holm": paired_out,
    }


def analyze_wave6b_mquake(
    payload: dict[str, Any],
    source: str,
    *,
    flagged_origins: Sequence[str] | set[str] | None = None,
    blocks_path: Path = DEFAULT_MQUAKE_BLOCKS_PATH,
) -> dict[str, Any]:
    """
    Compute 8-block paired bootstrap 95% CIs, exact two-sided sign tests, exact
    2^B sign-flip permutation tests, Holm-Bonferroni adjusted p-values (family
    size 2), matched-NREM parity audits, and three transparent side-by-side
    strata ([A] Full sealed set, [B] Strictly Wikidata-verified clean subset,
    [C] Post-April-2021 vs Pre-April-2021 temporal date split) for Wave 6B.
    """
    blocks_map = payload.get("blocks") or {}
    if not isinstance(blocks_map, dict) or not blocks_map:
        return {"status": "pending", "source": source}

    block_ids = sorted(blocks_map.keys(), key=lambda x: (-1 if x == "dev" else int(x) if x.isdigit() else 999))
    test_ids = [b for b in block_ids if b != "dev"]
    active_ids = test_ids if test_ids else block_ids
    active_blocks = [blocks_map[b] for b in active_ids]
    is_dev_only = len(test_ids) == 0

    # Verify matched Sleep telemetry parity between rem_sleep_wonm and matched_nrem
    parity_keys = (
        "total_update_tokens",
        "total_gradient_steps",
        "wake_steps",
        "wake_supervised_tokens",
        "optimizer_steps",
        "supervised_tokens",
        "decoded_positions",
        "public_sha256",
    )
    parity_violations: list[str] = []
    parity_blocks_checked = 0
    for bid in active_ids:
        b = blocks_map[bid]
        if "rem_sleep_wonm" in b and "matched_nrem" in b:
            parity_blocks_checked += 1
            lt = b["rem_sleep_wonm"].get("telemetry") or {}
            rt = b["matched_nrem"].get("telemetry") or {}
            for k in parity_keys:
                if lt.get(k) != rt.get(k):
                    parity_violations.append(f"block {bid}: {k} mismatch ({lt.get(k)} vs {rt.get(k)})")

    arms_present = sorted({a for b in active_blocks for a in b.keys()})
    arm_aggregates: dict[str, Any] = {}
    for arm in arms_present:
        sc_list = [b[arm]["score"] for b in active_blocks if arm in b and isinstance(b[arm].get("score"), dict)]
        if not sc_list:
            continue

        def _stratum_mean(g_name: str) -> float | None:
            vals = [
                float(v)
                for s in sc_list
                for v in [((s.get("strata") or {}).get(g_name) or {}).get("both_para_em")]
                if v is not None
            ]
            return round(statistics.mean(vals), 6) if vals else None

        loc_em_vals = [float(s["locality_em"]) for s in sc_list if s.get("locality_em") is not None]
        foil_rows = [f for s in sc_list for f in (s.get("foils") or []) if isinstance(f, dict)]
        foil_forensics: dict[str, Any] | None = None
        if foil_rows:
            n_fo = len(foil_rows)
            lost_orig = sum(1 for f in foil_rows if any(f.get("lost_correct") or []))
            lost_q = sum(sum(1 for x in (f.get("lost_correct") or []) if x) for f in foil_rows)
            base_corr_q = sum(sum(1 for x in (f.get("before") or []) if x) for f in foil_rows)
            fc_orig = sum(1 for f in foil_rows if any(f.get("false_change") or []))
            foil_forensics = {
                "n_foil_origins": n_fo,
                "lost_correct_origins": lost_orig,
                "lost_correct_origin_rate": round(lost_orig / max(1, n_fo), 6),
                "lost_base_correct_answers": lost_q,
                "base_correct_foil_answers": base_corr_q,
                "lost_base_correct_rate": round(lost_q / base_corr_q, 6) if base_corr_q > 0 else None,
                "false_change_origins": fc_orig,
                "false_change_origin_rate": round(fc_orig / max(1, n_fo), 6),
            }
        arm_aggregates[arm] = {
            "n_blocks": len(sc_list),
            "both_para_em": paired_bootstrap_ci([float(s["both_para_em"]) for s in sc_list]),
            "mean_para_em": paired_bootstrap_ci([float(s["mean_para_em"]) for s in sc_list]),
            "one_hop_em": paired_bootstrap_ci([float(s["one_hop_em"]) for s in sc_list]),
            "locality_em": paired_bootstrap_ci(loc_em_vals) if len(loc_em_vals) == len(sc_list) else None,
            "locality_delta": paired_bootstrap_ci([float(s["locality_delta"]) for s in sc_list]),
            "foil_lost_correct_rate": paired_bootstrap_ci([float(s["foil_lost_correct_rate"]) for s in sc_list]),
            "foil_false_change_rate": paired_bootstrap_ci([float(s["foil_false_change_rate"]) for s in sc_list]),
            "foil_forensics": foil_forensics,
            "temporal_both_para_em": _stratum_mean("temporal"),
            "counterfactual_both_para_em": _stratum_mean("counterfactual"),
        }

    cal = payload.get("calibration") or {}
    champion = cal.get("strongest_editor")
    primary_comps = list(dict.fromkeys(a for a in ("matched_nrem", champion) if a and a != "rem_sleep_wonm"))
    exploratory_comps = [a for a in arms_present if a not in {"rem_sleep_wonm", *primary_comps}]

    def _compare_vs(arm: str) -> dict[str, Any] | None:
        if not all("rem_sleep_wonm" in b and arm in b for b in active_blocks):
            return None
        deltas = [
            float(b["rem_sleep_wonm"]["score"]["both_para_em"]) - float(b[arm]["score"]["both_para_em"])
            for b in active_blocks
        ]
        st_diffs: dict[str, float | None] = {}
        for g in ("temporal", "counterfactual"):
            g_deltas = []
            for b in active_blocks:
                lv = ((b["rem_sleep_wonm"]["score"].get("strata") or {}).get(g) or {}).get("both_para_em")
                rv = ((b[arm]["score"].get("strata") or {}).get(g) or {}).get("both_para_em")
                if lv is not None and rv is not None:
                    g_deltas.append(float(lv) - float(rv))
            st_diffs[g] = round(statistics.mean(g_deltas), 6) if g_deltas else None
        one_hop_deltas = [
            float(b["rem_sleep_wonm"]["score"]["one_hop_em"]) - float(b[arm]["score"]["one_hop_em"])
            for b in active_blocks
        ]
        loc_deltas = [
            float(b["rem_sleep_wonm"]["score"]["locality_delta"]) - float(b[arm]["score"]["locality_delta"])
            for b in active_blocks
        ]
        sign_res = exact_sign_test_two_sided(deltas)
        perm_res = exact_sign_flip_perm_two_sided(deltas)
        boot_res = paired_bootstrap_ci(deltas)
        loc_sign_res = exact_sign_test_two_sided(loc_deltas)
        loc_perm_res = exact_sign_flip_perm_two_sided(loc_deltas)
        loc_boot_res = paired_bootstrap_ci(loc_deltas)
        return {
            "n_blocks": len(deltas),
            "paired_block_differences": [round(d, 6) for d in deltas],
            "bootstrap_95ci": boot_res,
            "sign_test": sign_res,
            "sign_flip_perm": perm_res,
            "stratum_differences": st_diffs,
            "one_hop_delta_mean": round(statistics.mean(one_hop_deltas), 6),
            "locality_delta_diff_mean": round(statistics.mean(loc_deltas), 6),
            "locality_paired_block_differences": [round(d, 6) for d in loc_deltas],
            "locality_bootstrap_95ci": loc_boot_res,
            "locality_sign_test": loc_sign_res,
            "locality_sign_flip_perm": loc_perm_res,
        }

    primary_results: dict[str, Any] = {}
    raw_primary_ps: dict[str, float] = {}
    for arm in primary_comps:
        res = _compare_vs(arm)
        if res is not None:
            primary_results[arm] = res
            raw_primary_ps[arm] = res["sign_test"]["p_two_sided"]

    holm_adj = holm_bonferroni(raw_primary_ps, family_size=2)
    for arm, res in primary_results.items():
        target = 0.15 if arm == "matched_nrem" else 0.10
        res["holm_p"] = holm_adj[arm]
        res["magnitude_target"] = target
        res["meets_magnitude"] = (res["bootstrap_95ci"]["mean"] or 0.0) + 1e-12 >= target
        st_vals = list(res["stratum_differences"].values())
        res["both_strata_positive"] = all(v is not None and v > 0.0 for v in st_vals) and len(st_vals) == 2

    exploratory_results: dict[str, Any] = {}
    for arm in exploratory_comps:
        res = _compare_vs(arm)
        if res is not None:
            exploratory_results[arm] = res

    rem_one_hop_gap = None
    rem_loc_delta = None
    if "rem_sleep_wonm" in arm_aggregates and len(arm_aggregates) >= 2:
        rem_oh = float(arm_aggregates["rem_sleep_wonm"]["one_hop_em"]["mean"])
        best_other_oh = max(
            float(v["one_hop_em"]["mean"]) for k, v in arm_aggregates.items() if k != "rem_sleep_wonm"
        )
        rem_one_hop_gap = round(rem_oh - best_other_oh, 6)
        rem_loc_delta = float(arm_aggregates["rem_sleep_wonm"]["locality_delta"]["mean"])

    primary_criteria_met = bool(
        (not is_dev_only)
        and len(test_ids) == 8
        and payload.get("complete") is True
        and bool(primary_results)
        and {"matched_nrem", champion} <= set(primary_results.keys())
        and all(
            r["holm_p"] < 0.05 and r["meets_magnitude"] and r["both_strata_positive"]
            for r in primary_results.values()
        )
        and (rem_one_hop_gap is not None and rem_one_hop_gap >= -0.03 - 1e-12)
        and (rem_loc_delta is not None and rem_loc_delta >= -0.02 - 1e-12)
        and len(parity_violations) == 0
    )

    # Build transparent three-stratum breakdown ([A] Full, [B] Wikidata-verified clean, [C] Post/Pre Apr-2021 temporal)
    adj_meta = load_mquake_adjudication_metadata(blocks_path)
    if flagged_origins is not None:
        flagged_set = {str(x) for x in flagged_origins}
    else:
        flagged_set = set(adj_meta.get("flagged_origins") or [])

    observed_origin_ids: list[str] = []
    for b in active_blocks:
        for arm in arms_present:
            orows = (b.get(arm) or {}).get("score", {}).get("origins")
            if isinstance(orows, list) and orows:
                observed_origin_ids.extend(str(r.get("origin", "")) for r in orows)
                break
    excluded_observed = sorted(oid for oid in observed_origin_ids if oid in flagged_set)

    stratum_a_full = _summarize_origin_subset(
        active_blocks,
        arms_present,
        primary_comps,
        lambda _r: True,
    )
    # Enrich Stratum [A] arm records with foil & locality metrics from arm_aggregates
    for arm, agg in arm_aggregates.items():
        loc_em_mean = (agg.get("locality_em") or {}).get("mean") if isinstance(agg.get("locality_em"), dict) else None
        if arm in stratum_a_full["arms"]:
            stratum_a_full["arms"][arm]["foil_lost_correct_rate"] = agg["foil_lost_correct_rate"]["mean"]
            stratum_a_full["arms"][arm]["foil_false_change_rate"] = agg["foil_false_change_rate"]["mean"]
            stratum_a_full["arms"][arm]["locality_em"] = loc_em_mean
            stratum_a_full["arms"][arm]["locality_delta"] = agg["locality_delta"]["mean"]
        else:
            stratum_a_full["arms"][arm] = {
                "n_origins": sum(int((b[arm]["score"].get("n") or 0)) for b in active_blocks if arm in b),
                "n_blocks_with_items": agg["n_blocks"],
                "both_para_em_pooled": agg["both_para_em"]["mean"],
                "both_para_em_block_bootstrap": agg["both_para_em"],
                "mean_para_em_pooled": agg["mean_para_em"]["mean"],
                "mean_para_em_block_bootstrap": agg["mean_para_em"],
                "one_hop_em_pooled": agg["one_hop_em"]["mean"],
                "temporal_both_para_em": agg["temporal_both_para_em"],
                "counterfactual_both_para_em": agg["counterfactual_both_para_em"],
                "foil_lost_correct_rate": agg["foil_lost_correct_rate"]["mean"],
                "foil_false_change_rate": agg["foil_false_change_rate"]["mean"],
                "locality_em": loc_em_mean,
                "locality_delta": agg["locality_delta"]["mean"],
            }
    if not stratum_a_full["paired_tests_holm"] and primary_results:
        stratum_a_full["paired_tests_holm"] = primary_results
    if stratum_a_full["n_origins"] == 0 and arms_present:
        first_arm = arms_present[0]
        stratum_a_full["n_origins"] = sum(
            int((b[first_arm]["score"].get("n") or 0)) for b in active_blocks if first_arm in b
        )
        stratum_a_full["n_blocks_with_items"] = len(active_blocks)

    stratum_b_clean = _summarize_origin_subset(
        active_blocks,
        arms_present,
        primary_comps,
        lambda r: str(r.get("origin", "")) not in flagged_set,
    )
    stratum_b_clean["n_origins_total"] = len(observed_origin_ids) if observed_origin_ids else stratum_a_full["n_origins"]
    stratum_b_clean["n_origins_excluded_flagged"] = len(excluded_observed)
    stratum_b_clean["n_origins_clean"] = stratum_b_clean["n_origins"]
    stratum_b_clean["flagged_origin_ids_excluded"] = excluded_observed

    stratum_c_post = _summarize_origin_subset(
        active_blocks,
        arms_present,
        primary_comps,
        lambda r: r.get("stratum") == "temporal"
        and len(str(r.get("effective_start") or "")) >= 7
        and str(r.get("effective_start"))[:7] > "2021-04",
        fallback_timing_key="between_snapshots",
    )
    stratum_c_pre = _summarize_origin_subset(
        active_blocks,
        arms_present,
        primary_comps,
        lambda r: r.get("stratum") == "temporal"
        and len(str(r.get("effective_start") or "")) >= 7
        and str(r.get("effective_start"))[:7] <= "2021-04",
        fallback_timing_key="predates_old_snapshot",
    )

    transparent_three_strata = {
        "adjudication_source": {
            "blocks_bundle_available": adj_meta.get("available", False),
            "snapshot_audit_sha256": adj_meta.get("snapshot_audit_sha256"),
            "bundle_flagged_test_origins": adj_meta.get("n_test_flagged"),
            "bundle_clean_test_origins": adj_meta.get("n_test_clean"),
            "bundle_temporal_test_post_apr2021": adj_meta.get("temporal_test_post_apr2021"),
            "bundle_temporal_test_pre_or_at_apr2021": adj_meta.get("temporal_test_pre_or_at_apr2021"),
        },
        "A_full_sealed_set": {
            "label": (
                f"Full {stratum_a_full['n_origins']}-edit dev calibration set (NOT confirmatory)"
                if is_dev_only
                else f"Full {stratum_a_full['n_origins']}-edit sealed test set"
            ),
            **stratum_a_full,
        },
        "B_wikidata_verified_clean_subset": {
            "label": (
                f"Strictly Wikidata-verified clean subset "
                f"({stratum_b_clean['n_origins_clean']}/{stratum_b_clean['n_origins_total']}, "
                f"excluding {stratum_b_clean['n_origins_excluded_flagged']} flagged origins)"
            ),
            **stratum_b_clean,
        },
        "C_temporal_date_split_apr2021": {
            "label": (
                f"Temporal effective-start date split: post-April-2021 ({stratum_c_post['n_origins']}) "
                f"vs pre-or-at-April-2021 ({stratum_c_pre['n_origins']})"
            ),
            "cutoff_month": "2021-04",
            "post_apr2021": stratum_c_post,
            "pre_or_at_apr2021": stratum_c_pre,
        },
    }

    all_comp_order = [
        a
        for a in ("matched_nrem", "wake_only", "replay_lora", "memit_port", "iterative_self_edit")
        if a in primary_results or a in exploratory_results
    ] + [
        a
        for a in sorted(set(primary_results) | set(exploratory_results))
        if a not in {"matched_nrem", "wake_only", "replay_lora", "memit_port", "iterative_self_edit", "base"}
    ]
    all_comparator_block_tests = {
        a: (primary_results[a] if a in primary_results else exploratory_results[a])
        for a in all_comp_order
    }

    return {
        "status": "dev_pilot" if is_dev_only else ("complete" if payload.get("complete") else "in_progress"),
        "source": source,
        "model": payload.get("model", "unknown"),
        "adjudication": payload.get("adjudication"),
        "bundle_seal": payload.get("bundle_seal"),
        "evaluated_block_ids": active_ids,
        "n_blocks": len(active_ids),
        "champion_editor": champion,
        "matched_sleep_parity": {
            "blocks_checked": parity_blocks_checked,
            "passed": len(parity_violations) == 0,
            "violations": parity_violations,
        },
        "arm_aggregates": arm_aggregates,
        "primary_paired_tests_holm": primary_results,
        "exploratory_paired_tests": exploratory_results,
        "all_comparator_block_tests": all_comparator_block_tests,
        "transparent_three_strata": transparent_three_strata,
        "rem_one_hop_gap_to_best_other": rem_one_hop_gap,
        "rem_locality_delta": rem_loc_delta,
        "primary_criteria_met": primary_criteria_met,
    }


def format_wave6b_three_strata_table(run_report: dict[str, Any]) -> str:
    """Format all three Wave 6B strata ([A], [B], [C]) side-by-side with zero cherry-picking."""
    t3 = run_report.get("transparent_three_strata")
    if not isinstance(t3, dict):
        return f"Wave 6B ({run_report.get('source')}): status={run_report.get('status')}"
    sa = t3["A_full_sealed_set"]
    sb = t3["B_wikidata_verified_clean_subset"]
    sc = t3["C_temporal_date_split_apr2021"]
    sc_post = sc["post_apr2021"]
    sc_pre = sc["pre_or_at_apr2021"]

    def _pct(val: float | None) -> str:
        return "   n/a" if val is None else f"{100.0 * val:5.1f}%"

    lines = [
        f"=== Wave 6B MQuAKE-Remastered Three-Stratum Report: {run_report.get('model')} ({run_report.get('status')}) ===",
        f"  Source: {run_report.get('source')} | Blocks: {run_report.get('evaluated_block_ids')} | "
        f"Champion: {run_report.get('champion_editor')} | Matched-NREM Parity: {run_report.get('matched_sleep_parity', {}).get('passed')}",
        f"  [A] {sa['label']}",
        f"  [B] {sb['label']}",
        f"  [C] {sc['label']}",
        "  Arm                  | [A] Both / Mean / Temp /  CF  / 1Hop /  Loc  | [B] Clean Both / 1Hop | [C] Post-Apr21 / Pre-Apr21",
        "  ---------------------+-----------------------------------------------+-----------------------+---------------------------",
    ]
    arm_order = [
        a
        for a in ("base", "wake_only", "matched_nrem", "rem_sleep_wonm", "replay_lora", "memit_port", "iterative_self_edit")
        if a in sa["arms"]
    ] + [a for a in sorted(sa["arms"]) if a not in {"base", "wake_only", "matched_nrem", "rem_sleep_wonm", "replay_lora", "memit_port", "iterative_self_edit"}]
    for arm in arm_order:
        ra = sa["arms"].get(arm) or {}
        rb = sb["arms"].get(arm) or {}
        rp = sc_post["arms"].get(arm) or {}
        rq = sc_pre["arms"].get(arm) or {}
        loc_v = ra.get("locality_delta")
        loc_s = "  n/a " if loc_v is None else f"{100.0 * loc_v:+5.1f}%"
        lines.append(
            f"  {arm:20s} | {_pct(ra.get('both_para_em_pooled'))} / {_pct(ra.get('mean_para_em_pooled'))} / "
            f"{_pct(ra.get('temporal_both_para_em'))} / {_pct(ra.get('counterfactual_both_para_em'))} / "
            f"{_pct(ra.get('one_hop_em_pooled'))} / {loc_s} | "
            f"    {_pct(rb.get('both_para_em_pooled'))}   / {_pct(rb.get('one_hop_em_pooled'))} | "
            f"    {_pct(rp.get('both_para_em_pooled'))}     /   {_pct(rq.get('both_para_em_pooled'))}"
        )
    for tag, block in (
        ("[A] Full", sa["paired_tests_holm"]),
        ("[B] Clean", sb["paired_tests_holm"]),
        ("[C-Post]", sc_post["paired_tests_holm"]),
        ("[C-Pre]", sc_pre["paired_tests_holm"]),
    ):
        for comp, pt in block.items():
            ci = pt["bootstrap_95ci"]
            lines.append(
                f"  Paired {tag:9s} rem_sleep_wonm - {comp:12s}: "
                f"diff={100.0 * (ci['mean'] or 0.0):+5.1f} pp "
                f"95%CI [{100.0 * (ci['ci95_lo'] or 0.0):+5.1f}, {100.0 * (ci['ci95_hi'] or 0.0):+5.1f}] pp, "
                f"sign p={pt['sign_test']['p_two_sided']:.4g}, Holm p={pt['holm_p']:.4g}"
            )
    all_comps = run_report.get("all_comparator_block_tests") or {}
    if all_comps:
        lines.append("  All-Comparator Block-Level Sign Tests (rem_sleep_wonm minus comparator):")
        for comp, pt in all_comps.items():
            em_ci = pt["bootstrap_95ci"]
            em_st = pt["sign_test"]
            loc_ci = pt.get("locality_bootstrap_95ci") or {}
            loc_st = pt.get("locality_sign_test") or {}
            holm_txt = f", Holm p={pt['holm_p']:.4g}" if "holm_p" in pt else ""
            em_wtl = f"{em_st.get('positive', 0)}W/{em_st.get('ties', 0)}T/{em_st.get('negative', 0)}L"
            loc_wtl = f"{loc_st.get('positive', 0)}W/{loc_st.get('ties', 0)}T/{loc_st.get('negative', 0)}L"
            lines.append(
                f"    vs {comp:20s} | EM {100.0 * (em_ci.get('mean') or 0.0):+6.2f} pp ({em_wtl}, sign p={em_st.get('p_two_sided', 1.0):.4g}{holm_txt}) "
                f"| Loc {100.0 * (loc_ci.get('mean') or 0.0):+6.2f} pp ({loc_wtl}, sign p={loc_st.get('p_two_sided', 1.0):.4g})"
            )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Wave 6A: 8-World Cross-Epoch Donor Weight-Swap & Theorem 7 Analyzer
# ---------------------------------------------------------------------------
def analyze_wave6a_donor(payload: dict[str, Any], source: str) -> dict[str, Any]:
    """
    Compute 8-world paired donor-flip, Cycle-2 -> Cycle-5 survival, intact vs
    matched-NREM paired lift, Theorem 7 Pinsker/Fano weight-channel MI bounds,
    and clean-process SHA-256 chain & Sleep budget parity audits for Wave 6A.
    """
    worlds = payload.get("worlds") or {}
    if not isinstance(worlds, dict) or not worlds:
        return {"status": "pending", "source": source}

    # Identify completed worlds (those containing all planned arms with cycle 2 & 5 scores)
    planned_arms = set(payload.get("requested_arms") or payload.get("arms") or ())
    completed_wids: list[str] = []
    for wid in sorted(worlds.keys(), key=lambda x: int(x) if str(x).isdigit() else 999):
        w = worlds[wid]
        arms_w = w.get("arms") or {}
        if (
            arms_w
            and (not planned_arms or planned_arms <= set(arms_w.keys()))
            and all(
                isinstance(r, dict) and {"2", "5"} <= set((r.get("scores") or {}).keys())
                for r in arms_w.values()
            )
        ):
            completed_wids.append(wid)

    if not completed_wids:
        return {
            "status": "in_progress" if not payload.get("complete") else "empty",
            "source": source,
            "model": payload.get("model", "unknown"),
            "complete": bool(payload.get("complete", False)),
            "world_ids_planned": payload.get("world_ids") or [],
            "n_completed_worlds": 0,
        }

    arms_present = sorted({a for wid in completed_wids for a in worlds[wid]["arms"].keys()})

    # 1. Clean-process handoff, wake-slot reset, and Sleep budget parity audit
    handoff_violations: list[str] = []
    budget_violations: list[str] = []
    epoch1_start_map = {
        "intact_rem": "original",
        "matched_nrem": "original",
        "donor_swap_rem": "donor",
        "erased_base_rem": "erased",
        "replay_lora": "replay",
    }
    base_sha = payload.get("base_sha256")
    epoch1_recall_summary: dict[str, dict[str, Any]] = {}
    for wid in completed_wids:
        w = worlds[wid]
        arms_w = w["arms"]
        ep1 = w.get("epoch1") or {}
        if isinstance(ep1, dict):
            for st_key, st_ev in ep1.items():
                if isinstance(st_ev, dict) and isinstance(st_ev.get("native_recall"), dict):
                    nr = st_ev["native_recall"]
                    epoch1_recall_summary[f"w{wid}/{st_key}"] = {
                        "exact": nr.get("exact"),
                        "denominator": nr.get("denominator"),
                        "required": nr.get("required"),
                        "passed": nr.get("passed"),
                    }
        for arm, run in arms_w.items():
            phases = run.get("phases") or {}
            start_kind = epoch1_start_map.get(arm)
            prev_sha: str | None = None
            if start_kind == "erased" and base_sha:
                prev_sha = str(base_sha)
            elif start_kind and isinstance(ep1, dict) and isinstance(ep1.get(start_kind), dict):
                prev_sha = ep1[start_kind].get("native_sha256")
            for cyc in ("2", "3", "4", "5"):
                if cyc not in phases:
                    continue
                ev = phases[cyc]
                if ev.get("wake_slots_after") not in (0, None):
                    handoff_violations.append(f"w{wid}/{arm}/c{cyc}: wake_slots_after={ev.get('wake_slots_after')}")
                bnd = ev.get("boundary") or {}
                if prev_sha is not None and bnd.get("input_sha256") != prev_sha:
                    handoff_violations.append(f"w{wid}/{arm}/c{cyc}: broken SHA-256 chain")
                prev_sha = ev.get("native_sha256")
        for cyc in ("2", "3", "4", "5"):
            non_replay = [a for a in arms_w if a != "replay_lora" and cyc in (arms_w[a].get("phases") or {})]
            if len(non_replay) >= 2:
                budgets = {
                    tuple(
                        arms_w[a]["phases"][cyc].get(k)
                        for k in ("decode_queries", "decoded_positions", "supervised_tokens", "optimizer_steps")
                    )
                    for a in non_replay
                }
                if len(budgets) > 1:
                    budget_violations.append(f"w{wid}/c{cyc}: realized Sleep budgets differ across {non_replay}")
            pub_shas = {
                (arms_w[a]["phases"][cyc].get("boundary") or {}).get("public_data_sha256")
                for a in arms_w
                if cyc in (arms_w[a].get("phases") or {})
            }
            if len(pub_shas) > 1:
                budget_violations.append(f"w{wid}/c{cyc}: public_data_sha256 differs across arms")

    # 2. Per-arm, per-cycle, per-form Theorem 7 bounds + pooled counts
    arm_theorem7: dict[str, Any] = {}
    for arm in arms_present:
        arm_theorem7[arm] = {}
        for cyc in ("2", "5"):
            arm_theorem7[arm][f"cycle{cyc}"] = {}
            for form in ("direct", "paraphrase"):
                panels = [
                    worlds[wid]["arms"][arm]["scores"][cyc]["forms"][form]
                    for wid in completed_wids
                    if arm in worlds[wid]["arms"] and form in (worlds[wid]["arms"][arm]["scores"][cyc].get("forms") or {})
                ]
                if not panels:
                    continue
                k_world = int(panels[0]["linked_n"])
                tot_n = sum(int(p["linked_n"]) for p in panels)
                tot_foil_n = sum(int(p["foil_n"]) for p in panels)
                counts = sum((Counter(p["counts"]) for p in panels), Counter())
                orig_hits = int(counts.get("original_hits", 0))
                donor_hits = int(counts.get("donor_hits", 0))
                valid_ep = int(counts.get("linked_valid_endpoints", 0))
                foil_ep = int(counts.get("foil_endpoint_hits", 0))
                linked_ref = int(counts.get("linked_refusals", 0))
                p_orig = orig_hits / max(1, tot_n)
                p_donor = donor_hits / max(1, tot_n)
                q_valid = valid_ep / max(1, tot_n)
                arm_theorem7[arm][f"cycle{cyc}"][form] = {
                    "n_worlds": len(panels),
                    "linked_n": tot_n,
                    "original_hits": orig_hits,
                    "original_em_pct": round(100.0 * p_orig, 2),
                    "donor_hits": donor_hits,
                    "donor_em_pct": round(100.0 * p_donor, 2),
                    "valid_endpoint_rate_q": round(q_valid, 4),
                    "linked_refusal_rate_pct": round(100.0 * linked_ref / max(1, tot_n), 2),
                    "foil_endpoint_hit_pct": round(100.0 * foil_ep / max(1, tot_foil_n), 2),
                    "theorem7_original_key": theorem7_bounds(p_orig, q_valid, k_world),
                    "theorem7_donor_key": theorem7_bounds(p_donor, q_valid, k_world),
                }

    # 3. Paired world-level Donor-Flip, Survival (C2 -> C5), Intact vs NREM, and Erased Control
    paired_tests: dict[str, Any] = {}

    if all("donor_swap_rem" in worlds[wid]["arms"] for wid in completed_wids):
        donor_flip_by_form: dict[str, Any] = {}
        for form in ("direct", "paraphrase"):
            switches = []
            for wid in completed_wids:
                sc5 = worlds[wid]["arms"]["donor_swap_rem"]["scores"]["5"]["forms"][form]
                k_w = float(sc5["linked_n"])
                c5 = sc5["counts"]
                switches.append((c5.get("donor_hits", 0) - c5.get("original_hits", 0)) / k_w)
            donor_flip_by_form[form] = {
                "paired_world_switches": [round(x, 6) for x in switches],
                "bootstrap_95ci": paired_bootstrap_ci(switches),
                "sign_test": exact_sign_test_two_sided(switches),
                "sign_flip_perm": exact_sign_flip_perm_two_sided(switches),
                "worlds_passing_25pp_threshold": sum(1 for x in switches if x >= 0.25 - 1e-12),
                "n_worlds": len(switches),
            }
        paired_tests["donor_swap_flip_cycle5"] = donor_flip_by_form

    if all("intact_rem" in worlds[wid]["arms"] for wid in completed_wids):
        surv_by_form: dict[str, Any] = {}
        for form in ("direct", "paraphrase"):
            c2_tot = 0
            surv_tot = 0
            world_rates: list[float] = []
            pass_cnt = 0
            for wid in completed_wids:
                r2 = worlds[wid]["arms"]["intact_rem"]["scores"]["2"]["forms"][form]["rows"]
                r5 = worlds[wid]["arms"]["intact_rem"]["scores"]["5"]["forms"][form]["rows"]
                h2 = {o for o, row in r2.items() if row.get("original_hit")}
                h5 = {o for o, row in r5.items() if row.get("original_hit")}
                c2_tot += len(h2)
                surv_tot += len(h2 & h5)
                if h2:
                    rate = len(h2 & h5) / len(h2)
                    world_rates.append(rate)
                    if rate >= 0.80 - 1e-12:
                        pass_cnt += 1
            lo, hi = wilson_ci(surv_tot, c2_tot) if c2_tot > 0 else (0.0, 1.0)
            surv_by_form[form] = {
                "pooled_cycle2_hits": c2_tot,
                "pooled_same_origin_survivors": surv_tot,
                "pooled_survival_pct": round(100.0 * surv_tot / max(1, c2_tot), 2) if c2_tot else None,
                "pooled_survival_wilson_95ci_pct": [round(100.0 * lo, 2), round(100.0 * hi, 2)] if c2_tot else None,
                "per_world_rates": [round(r, 4) for r in world_rates],
                "worlds_passing_80pct_threshold": pass_cnt,
                "n_worlds_with_c2_hits": len(world_rates),
            }
        paired_tests["intact_c2_to_c5_survival"] = surv_by_form

    if all({"intact_rem", "matched_nrem"} <= set(worlds[wid]["arms"].keys()) for wid in completed_wids):
        gain_by_form: dict[str, Any] = {}
        for form in ("direct", "paraphrase"):
            gains = []
            for wid in completed_wids:
                si = worlds[wid]["arms"]["intact_rem"]["scores"]["5"]["forms"][form]
                sn = worlds[wid]["arms"]["matched_nrem"]["scores"]["5"]["forms"][form]
                k_w = float(si["linked_n"])
                gains.append((si["counts"].get("original_hits", 0) - sn["counts"].get("original_hits", 0)) / k_w)
            gain_by_form[form] = {
                "paired_world_gains": [round(x, 6) for x in gains],
                "bootstrap_95ci": paired_bootstrap_ci(gains),
                "sign_test": exact_sign_test_two_sided(gains),
                "sign_flip_perm": exact_sign_flip_perm_two_sided(gains),
                "worlds_passing_15pp_threshold": sum(1 for x in gains if x >= 0.15 - 1e-12),
                "n_worlds": len(gains),
            }
        known_deficits = [
            float(worlds[wid]["arms"]["matched_nrem"]["scores"]["5"].get("known_f1", 0.0))
            - float(worlds[wid]["arms"]["intact_rem"]["scores"]["5"].get("known_f1", 0.0))
            for wid in completed_wids
        ]
        paired_tests["intact_vs_matched_nrem_cycle5"] = {
            **gain_by_form,
            "known_f1_deficit_nrem_minus_intact_pp": paired_bootstrap_ci(known_deficits),
            "worlds_passing_known_2pp_deficit": sum(1 for d in known_deficits if d <= 2.0 + 1e-12),
        }

    if all("erased_base_rem" in worlds[wid]["arms"] for wid in completed_wids):
        erased_c5_dir = arm_theorem7["erased_base_rem"]["cycle5"].get("direct")
        if erased_c5_dir:
            t7 = erased_c5_dir["theorem7_original_key"]
            erased_excess_world = [
                (
                    worlds[wid]["arms"]["erased_base_rem"]["scores"]["5"]["forms"]["direct"]["counts"].get("original_hits", 0)
                    / float(worlds[wid]["arms"]["erased_base_rem"]["scores"]["5"]["forms"]["direct"]["linked_n"])
                )
                - t7["forced_choice_chance_1_over_k"]
                for wid in completed_wids
            ]
            paired_tests["erased_channel_null_cycle5_direct"] = {
                "observed_em": t7["observed_hit_rate"],
                "exact_q_over_k_null": t7["erased_exact_null_q_over_k"],
                "forced_choice_1_over_k": t7["forced_choice_chance_1_over_k"],
                "passes_prespecified_1_over_k_plus_5pp": t7["observed_hit_rate"] <= t7["forced_choice_chance_1_over_k"] + 0.05 + 1e-12,
                "pinsker_mi_lower_bound_nats": t7["pinsker_mi_lower_bound_nats"],
                "paired_world_excess_over_1_over_k": [round(x, 6) for x in erased_excess_world],
                "excess_bootstrap_95ci": paired_bootstrap_ci(erased_excess_world),
                "excess_sign_test": exact_sign_test_two_sided(erased_excess_world),
            }

    # Additional exact paired world-level sign tests (donor C2 flip, intact vs erased, intact vs replay)
    if all("donor_swap_rem" in worlds[wid]["arms"] for wid in completed_wids):
        c2_flips: dict[str, Any] = {}
        for form in ("direct", "paraphrase"):
            flips = []
            for wid in completed_wids:
                sc2 = worlds[wid]["arms"]["donor_swap_rem"]["scores"]["2"]["forms"][form]
                k_w = float(sc2["linked_n"])
                c2 = sc2["counts"]
                flips.append((c2.get("donor_hits", 0) - c2.get("original_hits", 0)) / k_w)
            c2_flips[form] = {
                "paired_world_switches": [round(x, 6) for x in flips],
                "bootstrap_95ci": paired_bootstrap_ci(flips),
                "sign_test": exact_sign_test_two_sided(flips),
                "sign_flip_perm": exact_sign_flip_perm_two_sided(flips),
                "n_worlds": len(flips),
            }
        paired_tests["donor_swap_flip_cycle2"] = c2_flips

    for cmp_arm, test_key in (
        ("erased_base_rem", "intact_vs_erased_base_cycle5"),
        ("replay_lora", "intact_vs_replay_lora_cycle5"),
    ):
        if all({"intact_rem", cmp_arm} <= set(worlds[wid]["arms"].keys()) for wid in completed_wids):
            cmp_block: dict[str, Any] = {}
            for form in ("direct", "paraphrase"):
                diffs = []
                for wid in completed_wids:
                    si = worlds[wid]["arms"]["intact_rem"]["scores"]["5"]["forms"][form]
                    sc = worlds[wid]["arms"][cmp_arm]["scores"]["5"]["forms"][form]
                    k_w = float(si["linked_n"])
                    diffs.append((si["counts"].get("original_hits", 0) - sc["counts"].get("original_hits", 0)) / k_w)
                cmp_block[form] = {
                    "paired_world_gains": [round(x, 6) for x in diffs],
                    "bootstrap_95ci": paired_bootstrap_ci(diffs),
                    "sign_test": exact_sign_test_two_sided(diffs),
                    "sign_flip_perm": exact_sign_flip_perm_two_sided(diffs),
                    "n_worlds": len(diffs),
                }
            kn_adv = [
                float(worlds[wid]["arms"]["intact_rem"]["scores"]["5"].get("known_f1", 0.0))
                - float(worlds[wid]["arms"][cmp_arm]["scores"]["5"].get("known_f1", 0.0))
                for wid in completed_wids
            ]
            kl_red = [
                float(worlds[wid]["arms"][cmp_arm]["scores"]["5"].get("wt_kl", 0.0))
                - float(worlds[wid]["arms"]["intact_rem"]["scores"]["5"].get("wt_kl", 0.0))
                for wid in completed_wids
            ]
            cmp_block["known_f1_advantage_intact_minus_cmp_pp"] = {
                "bootstrap_95ci": paired_bootstrap_ci(kn_adv),
                "sign_test": exact_sign_test_two_sided(kn_adv),
            }
            cmp_block["wt_kl_reduction_cmp_minus_intact"] = {
                "bootstrap_95ci": paired_bootstrap_ci(kl_red),
                "sign_test": exact_sign_test_two_sided(kl_red),
            }
            paired_tests[test_key] = cmp_block

    # 4. Unified Paired 8-World Causal Table across all arms (with per-arm same-hit C2->C5 retention & Known/MMLU/KL)
    canonical_order = ["intact_rem", "matched_nrem", "donor_swap_rem", "erased_base_rem", "replay_lora"]
    ordered_arms = [a for a in canonical_order if a in arms_present] + [
        a for a in arms_present if a not in canonical_order
    ]

    def _same_hit_retention(arm: str, form: str) -> dict[str, Any]:
        hit_field = "donor_hit" if arm == "donor_swap_rem" else "original_hit"
        c2_tot = surv_tot = 0
        w_rates: list[float] = []
        for wid in completed_wids:
            if arm not in worlds[wid]["arms"]:
                continue
            r2 = worlds[wid]["arms"][arm]["scores"]["2"]["forms"][form]["rows"]
            r5 = worlds[wid]["arms"][arm]["scores"]["5"]["forms"][form]["rows"]
            h2 = {o for o, row in r2.items() if row.get(hit_field)}
            h5 = {o for o, row in r5.items() if row.get(hit_field)}
            c2_tot += len(h2)
            surv_tot += len(h2 & h5)
            if h2:
                w_rates.append(len(h2 & h5) / len(h2))
        lo, hi = wilson_ci(surv_tot, c2_tot) if c2_tot > 0 else (0.0, 1.0)
        return {
            "key_used": hit_field,
            "cycle2_hits": c2_tot,
            "same_origin_survivors": surv_tot,
            "retention_pct": round(100.0 * surv_tot / max(1, c2_tot), 2) if c2_tot > 0 else None,
            "wilson_95ci_pct": [round(100.0 * lo, 2), round(100.0 * hi, 2)] if c2_tot > 0 else None,
            "per_world_rates": [round(r, 4) for r in w_rates],
        }

    def _metric_across_worlds(arm: str, cyc: str, field: str | tuple[str, ...]) -> dict[str, Any] | None:
        fields = (field,) if isinstance(field, str) else field
        vals: list[float] = []
        for wid in completed_wids:
            if arm not in worlds[wid]["arms"]:
                continue
            sc_map = worlds[wid]["arms"][arm]["scores"].get(cyc, {})
            for f in fields:
                v = sc_map.get(f)
                if v is not None:
                    vals.append(float(v))
                    break
        return paired_bootstrap_ci(vals) if vals else None

    chance_floor = None
    causal_arms_table: dict[str, Any] = {}
    for arm in ordered_arms:
        c2_d = arm_theorem7[arm]["cycle2"].get("direct") or {}
        c5_d = arm_theorem7[arm]["cycle5"].get("direct") or {}
        c2_p = arm_theorem7[arm]["cycle2"].get("paraphrase") or {}
        c5_p = arm_theorem7[arm]["cycle5"].get("paraphrase") or {}
        t7_key = "theorem7_donor_key" if arm == "donor_swap_rem" else "theorem7_original_key"
        t7_d = c5_d.get(t7_key) or {}
        if chance_floor is None and t7_d.get("forced_choice_chance_1_over_k") is not None:
            chance_floor = t7_d["forced_choice_chance_1_over_k"]
        c5_orig_d = float(c5_d.get("original_em_pct", 0.0))
        c5_don_d = float(c5_d.get("donor_em_pct", 0.0))
        c5_orig_p = float(c5_p.get("original_em_pct", 0.0))
        c5_don_p = float(c5_p.get("donor_em_pct", 0.0))
        causal_arms_table[arm] = {
            "cycle2_direct_original_em_pct": c2_d.get("original_em_pct"),
            "cycle2_direct_donor_em_pct": c2_d.get("donor_em_pct"),
            "cycle5_direct_original_em_pct": c5_d.get("original_em_pct"),
            "cycle5_direct_donor_em_pct": c5_d.get("donor_em_pct"),
            "cycle5_direct_donor_minus_original_pp": round(c5_don_d - c5_orig_d, 2),
            "cycle2_para_original_em_pct": c2_p.get("original_em_pct"),
            "cycle5_para_original_em_pct": c5_p.get("original_em_pct"),
            "cycle5_para_donor_em_pct": c5_p.get("donor_em_pct"),
            "cycle5_para_donor_minus_original_pp": round(c5_don_p - c5_orig_p, 2),
            "c2_to_c5_same_hit_retention_direct": _same_hit_retention(arm, "direct"),
            "c2_to_c5_same_hit_retention_para": _same_hit_retention(arm, "paraphrase"),
            "known_f1_c2": _metric_across_worlds(arm, "2", "known_f1"),
            "known_f1_c5": _metric_across_worlds(arm, "5", "known_f1"),
            "mmlu_acc_c2": _metric_across_worlds(arm, "2", ("mmlu", "mmlu_acc")),
            "mmlu_acc_c5": _metric_across_worlds(arm, "5", ("mmlu", "mmlu_acc")),
            "wt_ppl_c5": _metric_across_worlds(arm, "5", "wt_ppl"),
            "wt_kl_c2": _metric_across_worlds(arm, "2", "wt_kl"),
            "wt_kl_c5": _metric_across_worlds(arm, "5", "wt_kl"),
            "theorem7_c5_direct": {
                "key_evaluated": t7_key,
                "observed_hit_rate": t7_d.get("observed_hit_rate"),
                "chance_floor_1_over_k": t7_d.get("forced_choice_chance_1_over_k"),
                "erased_exact_null_q_over_k": t7_d.get("erased_exact_null_q_over_k"),
                "excess_over_1_over_k_pp": (
                    round(100.0 * (float(t7_d["observed_hit_rate"]) - float(t7_d["forced_choice_chance_1_over_k"])), 2)
                    if t7_d.get("observed_hit_rate") is not None and t7_d.get("forced_choice_chance_1_over_k") is not None
                    else None
                ),
                "pinsker_mi_nats": t7_d.get("pinsker_mi_lower_bound_nats"),
                "fano_mi_nats": t7_d.get("fano_mi_lower_bound_nats"),
                "fano_mi_bits": t7_d.get("fano_mi_lower_bound_bits"),
            },
        }

    paired_8world_causal_table = {
        "n_worlds": len(completed_wids),
        "arm_order": ordered_arms,
        "theorem7_chance_floor_1_over_k": chance_floor,
        "arms": causal_arms_table,
        "paired_world_sign_tests": {
            k: paired_tests[k]
            for k in (
                "donor_swap_flip_cycle5",
                "donor_swap_flip_cycle2",
                "intact_vs_matched_nrem_cycle5",
                "intact_vs_erased_base_cycle5",
                "intact_vs_replay_lora_cycle5",
                "erased_channel_null_cycle5_direct",
            )
            if k in paired_tests
        },
    }

    # 5. Paired same-origin sham (intact_rem) vs transplant (donor_swap_rem) switches, reverse flips & per-world C2∩C5
    paired_same_origin_switches: dict[str, Any] = {}
    if all({"intact_rem", "donor_swap_rem"} <= set(worlds[wid]["arms"].keys()) for wid in completed_wids):
        for cyc in ("2", "5"):
            cyc_map: dict[str, Any] = {}
            for form in ("direct", "paraphrase"):
                per_world_rows: list[dict[str, Any]] = []
                fwd_rates: list[float] = []
                rev_rates: list[float] = []
                net_rates: list[float] = []
                tot_fwd = tot_rev = tot_n = 0
                for wid in completed_wids:
                    ir_panel = worlds[wid]["arms"]["intact_rem"]["scores"][cyc]["forms"][form]
                    dr_panel = worlds[wid]["arms"]["donor_swap_rem"]["scores"][cyc]["forms"][form]
                    ir = ir_panel["rows"]
                    dr = dr_panel["rows"]
                    ir_linked = sorted(o for o, r in ir.items() if ("original_hit" in r or "donor_hit" in r))
                    dr_linked = sorted(o for o, r in dr.items() if ("original_hit" in r or "donor_hit" in r))
                    if ir_linked != dr_linked:
                        raise ValueError(
                            f"Wave 6A world {wid} cycle {cyc} {form}: mismatched linked origin sets between "
                            f"intact_rem ({len(ir_linked)}) and donor_swap_rem ({len(dr_linked)})"
                        )
                    linked_oids = ir_linked
                    expected_n = int(ir_panel["linked_n"])
                    if int(dr_panel["linked_n"]) != expected_n or (linked_oids and len(linked_oids) != expected_n):
                        raise ValueError(
                            f"Wave 6A world {wid} cycle {cyc} {form}: linked_n mismatch "
                            f"(intact={expected_n}, donor={dr_panel['linked_n']}, rows={len(linked_oids)})"
                        )
                    n_lnk = len(linked_oids) or expected_n
                    fwd_oids = [o for o in linked_oids if ir[o].get("original_hit") and dr[o].get("donor_hit")]
                    rev_oids = [o for o in linked_oids if ir[o].get("donor_hit") and dr[o].get("original_hit")]
                    n_f, n_r = len(fwd_oids), len(rev_oids)
                    tot_fwd += n_f
                    tot_rev += n_r
                    tot_n += n_lnk
                    f_rate = n_f / float(max(1, n_lnk))
                    r_rate = n_r / float(max(1, n_lnk))
                    fwd_rates.append(f_rate)
                    rev_rates.append(r_rate)
                    net_rates.append(f_rate - r_rate)
                    per_world_rows.append(
                        {
                            "world_id": wid,
                            "linked_n": n_lnk,
                            "sham_orig_to_transplant_donor": n_f,
                            "reverse_flip_sham_donor_to_transplant_orig": n_r,
                            "net_switch_rate": round(f_rate - r_rate, 6),
                        }
                    )
                cyc_map[form] = {
                    "n_worlds": len(completed_wids),
                    "total_linked_origins": tot_n,
                    "total_sham_orig_to_transplant_donor": tot_fwd,
                    "total_reverse_flips": tot_rev,
                    "pooled_forward_switch_rate": round(tot_fwd / float(max(1, tot_n)), 6),
                    "pooled_reverse_flip_rate": round(tot_rev / float(max(1, tot_n)), 6),
                    "per_world": per_world_rows,
                    "world_net_switch_bootstrap_95ci": paired_bootstrap_ci(net_rates),
                    "world_net_switch_sign_test": exact_sign_test_two_sided(net_rates),
                    "world_net_switch_sign_flip_perm": exact_sign_flip_perm_two_sided(net_rates),
                }
            paired_same_origin_switches[f"cycle{cyc}"] = cyc_map

        # Cycle-2 intersect Cycle-5 same-origin survival per world (sham, donor, and paired sham->donor switches)
        c2_int_c5_per_world: dict[str, Any] = {}
        for form in ("direct", "paraphrase"):
            pw_list: list[dict[str, Any]] = []
            sw_c2_tot = sw_surv_tot = 0
            for wid in completed_wids:
                ir2 = worlds[wid]["arms"]["intact_rem"]["scores"]["2"]["forms"][form]["rows"]
                ir5 = worlds[wid]["arms"]["intact_rem"]["scores"]["5"]["forms"][form]["rows"]
                dr2 = worlds[wid]["arms"]["donor_swap_rem"]["scores"]["2"]["forms"][form]["rows"]
                dr5 = worlds[wid]["arms"]["donor_swap_rem"]["scores"]["5"]["forms"][form]["rows"]
                linked_sets = [
                    sorted(o for o, r in rows_d.items() if ("original_hit" in r or "donor_hit" in r))
                    for rows_d in (ir2, ir5, dr2, dr5)
                ]
                if any(ls != linked_sets[0] for ls in linked_sets[1:]):
                    raise ValueError(
                        f"Wave 6A world {wid} {form}: mismatched linked origin sets across Cycle 2/5 sham and donor arms"
                    )
                linked_oids = linked_sets[0]
                sham_c2 = {o for o in linked_oids if ir2[o].get("original_hit")}
                sham_c5 = {o for o in linked_oids if (ir5.get(o) or {}).get("original_hit")}
                don_c2 = {o for o in linked_oids if dr2[o].get("donor_hit")}
                don_c5 = {o for o in linked_oids if (dr5.get(o) or {}).get("donor_hit")}
                sw_c2 = sham_c2 & don_c2
                sw_c5 = sham_c5 & don_c5
                sw_both = sw_c2 & sw_c5
                sw_c2_tot += len(sw_c2)
                sw_surv_tot += len(sw_both)
                pw_list.append(
                    {
                        "world_id": wid,
                        "linked_n": len(linked_oids),
                        "sham_orig_c2": len(sham_c2),
                        "sham_orig_c2_intersect_c5": len(sham_c2 & sham_c5),
                        "donor_c2": len(don_c2),
                        "donor_c2_intersect_c5": len(don_c2 & don_c5),
                        "paired_switch_c2": len(sw_c2),
                        "paired_switch_c2_intersect_c5": len(sw_both),
                    }
                )
            c2_int_c5_per_world[form] = {
                "per_world": pw_list,
                "pooled_paired_switch_c2": sw_c2_tot,
                "pooled_paired_switch_c2_intersect_c5": sw_surv_tot,
                "pooled_paired_switch_survival_pct": round(100.0 * sw_surv_tot / max(1, sw_c2_tot), 2) if sw_c2_tot > 0 else None,
            }
        paired_same_origin_switches["c2_intersect_c5_per_world"] = c2_int_c5_per_world

    return {
        "status": "complete" if payload.get("complete") else "partial",
        "source": source,
        "model": payload.get("model", "unknown"),
        "n_completed_worlds": len(completed_wids),
        "completed_world_ids": completed_wids,
        "arms_evaluated": arms_present,
        "handoff_and_budget_parity": {
            "passed": (len(handoff_violations) == 0) and (len(budget_violations) == 0),
            "protocol_revision": payload.get("protocol_revision"),
            "epoch1_native_recall": epoch1_recall_summary,
            "handoff_violations": handoff_violations,
            "budget_violations": budget_violations,
        },
        "theorem7_by_arm": arm_theorem7,
        "paired_world_tests": paired_tests,
        "paired_same_origin_switches": paired_same_origin_switches,
        "paired_8world_causal_table": paired_8world_causal_table,
    }


def format_wave6a_causal_table(run_report: dict[str, Any]) -> str:
    """Format the Wave 6A paired multi-world causal intervention table."""
    tbl = run_report.get("paired_8world_causal_table")
    if not isinstance(tbl, dict):
        return f"Wave 6A ({run_report.get('source')}): status={run_report.get('status')}"
    chance_pct = 100.0 * float(tbl.get("theorem7_chance_floor_1_over_k") or (1.0 / 12.0))
    lines = [
        f"=== Wave 6A Cross-Epoch Donor Causal Table: {run_report.get('model')} ({tbl['n_worlds']} worlds, {run_report.get('status')}) ===",
        f"  Source: {run_report.get('source')} | Parity: {run_report.get('handoff_and_budget_parity', {}).get('passed')} | "
        f"Theorem 7 Forced-Choice 1/K: {chance_pct:.2f}% (free-answer P(valid)/K, tol 1/K+5pp)",
        "  Arm              | C2 Orig | C5 Orig | C5 Donor | Flip(D-O) | C2->C5 Same    | Known-150 |  MMLU  |  WT KL  | Thm7 Fano",
        "  -----------------+---------+---------+----------+-----------+----------------+-----------+--------+---------+----------",
    ]
    for arm in tbl["arm_order"]:
        r = tbl["arms"][arm]
        ret = r["c2_to_c5_same_hit_retention_direct"]
        ret_s = "     n/a      " if ret.get("retention_pct") is None else f"{ret['retention_pct']:5.1f}% ({ret['same_origin_survivors']}/{ret['cycle2_hits']})"
        kn_s = "   n/a   " if not r.get("known_f1_c5") else f"{r['known_f1_c5']['mean']:6.2f}%  "
        mm_s = "  n/a " if not r.get("mmlu_acc_c5") else f"{r['mmlu_acc_c5']['mean']:5.2f}%"
        kl_s = "   n/a " if not r.get("wt_kl_c5") else f"{r['wt_kl_c5']['mean']:.5f}"
        fano = r["theorem7_c5_direct"].get("fano_mi_bits")
        fano_s = "   n/a  " if fano is None else f"{fano:5.2f} b "
        lines.append(
            f"  {arm:16s} | {r['cycle2_direct_original_em_pct']:6.1f}% | {r['cycle5_direct_original_em_pct']:6.1f}% | "
            f" {r['cycle5_direct_donor_em_pct']:6.1f}% | {r['cycle5_direct_donor_minus_original_pp']:+7.1f}pp | "
            f"{ret_s:14s} | {kn_s:9s} | {mm_s:6s} | {kl_s:7s} | {fano_s}"
        )
    pst = tbl["paired_world_sign_tests"]
    if "donor_swap_flip_cycle5" in pst:
        d5 = pst["donor_swap_flip_cycle5"]["direct"]
        lines.append(
            f"  Within-Arm Donor Flip (C5 Direct):      mean={100.0 * (d5['bootstrap_95ci']['mean'] or 0.0):+.1f} pp, "
            f"sign p={d5['sign_test']['p_two_sided']:.4g}, perm p={d5['sign_flip_perm']['p_two_sided']:.4g}"
        )
    if "intact_vs_matched_nrem_cycle5" in pst:
        in5 = pst["intact_vs_matched_nrem_cycle5"]["direct"]
        lines.append(
            f"  Intact vs Matched NREM (C5 Direct):     mean={100.0 * (in5['bootstrap_95ci']['mean'] or 0.0):+.1f} pp, "
            f"sign p={in5['sign_test']['p_two_sided']:.4g}, perm p={in5['sign_flip_perm']['p_two_sided']:.4g}"
        )
    if "erased_channel_null_cycle5_direct" in pst:
        er = pst["erased_channel_null_cycle5_direct"]
        lines.append(
            f"  Erased Channel vs Thm7 1/K ({100.0 * er['forced_choice_1_over_k']:.2f}%):     "
            f"obs={100.0 * er['observed_em']:.2f}%, P(valid)/K={100.0 * er['exact_q_over_k_null']:.2f}%, "
            f"passes 1/K+5pp={er['passes_prespecified_1_over_k_plus_5pp']}"
        )
    psw = run_report.get("paired_same_origin_switches") or {}
    if "cycle2" in psw and "cycle5" in psw:
        c2d = psw["cycle2"]["direct"]
        c2p = psw["cycle2"]["paraphrase"]
        c5d = psw["cycle5"]["direct"]
        c5p = psw["cycle5"]["paraphrase"]
        c25d = (psw.get("c2_intersect_c5_per_world") or {}).get("direct") or {}
        lines.append(
            f"  Paired Same-Origin (sham->donor):       "
            f"C2 Direct {c2d['total_sham_orig_to_transplant_donor']}/{c2d['total_linked_origins']} (rev {c2d['total_reverse_flips']}), "
            f"C2 Para {c2p['total_sham_orig_to_transplant_donor']}/{c2p['total_linked_origins']} (rev {c2p['total_reverse_flips']}), "
            f"C5 Direct {c5d['total_sham_orig_to_transplant_donor']}/{c5d['total_linked_origins']} (rev {c5d['total_reverse_flips']}), "
            f"C5 Para {c5p['total_sham_orig_to_transplant_donor']}/{c5p['total_linked_origins']} (rev {c5p['total_reverse_flips']}), "
            f"C2&C5 Direct {c25d.get('pooled_paired_switch_c2_intersect_c5', 0)}/{c25d.get('pooled_paired_switch_c2', 0)}"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Final-Wave Dual-Family Meta-Analyzers (6B Joint 8-Block, 6A Worlds) & Sleep-Code v4
# ---------------------------------------------------------------------------
MQUAKE_ALL_COMPARATORS: tuple[str, ...] = (
    "matched_nrem",
    "wake_only",
    "replay_lora",
    "memit_port",
    "iterative_self_edit",
)
MQUAKE_EXPECTED_BLOCK_IDS: tuple[str, ...] = tuple(str(i) for i in range(8))
MQUAKE_EXPECTED_ARMS: tuple[str, ...] = (
    "base",
    "wake_only",
    "matched_nrem",
    "rem_sleep_wonm",
    "replay_lora",
    "memit_port",
    "iterative_self_edit",
)


def _exact_mcnemar_two_sided(b10: int, c01: int) -> dict[str, Any]:
    """Exact two-sided paired McNemar binomial test over discordant pairs."""
    n_disc = int(b10) + int(c01)
    if n_disc == 0:
        p = 1.0
    else:
        k = min(int(b10), int(c01))
        p = min(1.0, 2.0 * sum(math.comb(n_disc, i) for i in range(k + 1)) / (2.0**n_disc))
    return {"b_10": int(b10), "c_01": int(c01), "n_discordant": n_disc, "p_two_sided": p}


def _block_origin_subset_metrics(
    block: dict[str, Any],
    arm: str,
    origin_pred: Any,
    *,
    fallback_timing_key: str | None = None,
) -> dict[str, Any] | None:
    """Compute per-block origin-subset counts and rates for a single (model, block, arm)."""
    sc = (block.get(arm) or {}).get("score")
    if not isinstance(sc, dict):
        return None
    origins = sc.get("origins")
    if isinstance(origins, list) and origins:
        rows = [r for r in origins if origin_pred(r)]
        if not rows:
            return None
        t_rows = [r for r in rows if r.get("stratum") == "temporal"]
        c_rows = [r for r in rows if r.get("stratum") == "counterfactual"]
        return {
            "n": len(rows),
            "origin_ids": [str(r.get("origin", "")) for r in rows],
            "both_hits": sum(1 for r in rows if r.get("both")),
            "both_para_em": statistics.mean(1.0 if r.get("both") else 0.0 for r in rows),
            "mean_sum": sum(float(r.get("mean", 0.0)) for r in rows),
            "mean_para_em": statistics.mean(float(r.get("mean", 0.0)) for r in rows),
            "one_hop_hits": sum(1 for r in rows if r.get("one_hop")),
            "one_hop_em": statistics.mean(1.0 if r.get("one_hop") else 0.0 for r in rows),
            "n_temporal": len(t_rows),
            "temporal_both_hits": sum(1 for r in t_rows if r.get("both")),
            "n_counterfactual": len(c_rows),
            "counterfactual_both_hits": sum(1 for r in c_rows if r.get("both")),
        }
    if fallback_timing_key is not None:
        tt = (sc.get("temporal_timing") or {}).get(fallback_timing_key)
        if isinstance(tt, dict) and int(tt.get("n") or 0) > 0 and tt.get("both_para_em") is not None:
            n_k = int(tt["n"])
            bp = float(tt["both_para_em"])
            mp = float(tt.get("mean_para_em", bp) or 0.0)
            oh = float(tt.get("one_hop_em", 0.0) or 0.0)
            return {
                "n": n_k,
                "origin_ids": [],
                "both_hits": int(round(bp * n_k)),
                "both_para_em": bp,
                "mean_sum": mp * n_k,
                "mean_para_em": mp,
                "one_hop_hits": int(round(oh * n_k)),
                "one_hop_em": oh,
                "n_temporal": n_k,
                "temporal_both_hits": int(round(bp * n_k)),
                "n_counterfactual": 0,
                "counterfactual_both_hits": 0,
            }
    return None


def _joint_wave6b_stratum_5comp(
    blocks_by_model: dict[str, dict[str, dict[str, Any]]],
    landed_models: Sequence[str],
    shared_block_ids: Sequence[str],
    arms_present: Sequence[str],
    comparators: Sequence[str],
    origin_pred: Any,
    *,
    fallback_timing_key: str | None = None,
) -> dict[str, Any]:
    """
    Aggregate one dual-family MQuAKE stratum by resampling the shared sealed
    blocks jointly across models (paired block-cluster bootstrap over shared
    blocks plus per-model sign tests and joint block-mean sign tests with
    5-comparator Holm correction).
    """
    n_models = len(landed_models)
    arm_stats: dict[str, Any] = {}
    ref_distinct = 0
    ref_obs = 0
    ref_blocks = 0

    for arm in arms_present:
        joint_bp: list[float] = []
        joint_mp: list[float] = []
        tot_hits = 0
        tot_mean_sum = 0.0
        tot_oh = 0
        tot_obs = 0
        tot_t = 0
        tot_t_hits = 0
        tot_c = 0
        tot_c_hits = 0
        distinct_ids: set[str] = set()
        fallback_distinct = 0
        per_model_obs_rates: dict[str, float] = {}
        per_model_hits: dict[str, int] = {m: 0 for m in landed_models}
        per_model_n: dict[str, int] = {m: 0 for m in landed_models}

        for bid in shared_block_ids:
            ms: list[dict[str, Any]] = []
            for m in landed_models:
                bm = _block_origin_subset_metrics(
                    blocks_by_model[m][bid],
                    arm,
                    origin_pred,
                    fallback_timing_key=fallback_timing_key,
                )
                if bm is not None:
                    ms.append(bm)
                    per_model_hits[m] += bm["both_hits"]
                    per_model_n[m] += bm["n"]
            if len(ms) == n_models:
                joint_bp.append(statistics.mean(x["both_para_em"] for x in ms))
                joint_mp.append(statistics.mean(x["mean_para_em"] for x in ms))
                tot_hits += sum(x["both_hits"] for x in ms)
                tot_mean_sum += sum(x["mean_sum"] for x in ms)
                tot_oh += sum(x["one_hop_hits"] for x in ms)
                tot_obs += sum(x["n"] for x in ms)
                tot_t += sum(x["n_temporal"] for x in ms)
                tot_t_hits += sum(x["temporal_both_hits"] for x in ms)
                tot_c += sum(x["n_counterfactual"] for x in ms)
                tot_c_hits += sum(x["counterfactual_both_hits"] for x in ms)
                for oid in ms[0]["origin_ids"]:
                    if oid:
                        distinct_ids.add(oid)
                fallback_distinct += ms[0]["n"]
        if not joint_bp:
            continue
        n_dist = len(distinct_ids) if distinct_ids else fallback_distinct
        if tot_obs > ref_obs:
            ref_distinct, ref_obs, ref_blocks = n_dist, tot_obs, len(joint_bp)
        for m in landed_models:
            per_model_obs_rates[m] = round(per_model_hits[m] / max(1, per_model_n[m]), 6)
        arm_stats[arm] = {
            "n_shared_blocks_with_items": len(joint_bp),
            "n_distinct_edits": n_dist,
            "n_model_by_edit_observations": tot_obs,
            "both_para_em_model_by_edit_pooled": round(tot_hits / max(1, tot_obs), 6),
            "both_para_em_joint_block_bootstrap": paired_bootstrap_ci(joint_bp),
            "mean_para_em_model_by_edit_pooled": round(tot_mean_sum / max(1, tot_obs), 6),
            "mean_para_em_joint_block_bootstrap": paired_bootstrap_ci(joint_mp),
            "one_hop_em_model_by_edit_pooled": round(tot_oh / max(1, tot_obs), 6),
            "temporal_both_para_em": round(tot_t_hits / tot_t, 6) if tot_t > 0 else None,
            "counterfactual_both_para_em": round(tot_c_hits / tot_c, 6) if tot_c > 0 else None,
            "per_model_both_para_em": per_model_obs_rates,
        }

    paired_out: dict[str, Any] = {}
    raw_ps: dict[str, float] = {}
    for comp in comparators:
        joint_deltas: list[float] = []
        per_model_deltas: dict[str, list[float]] = {m: [] for m in landed_models}
        for bid in shared_block_ids:
            m_diffs: list[float] = []
            for m in landed_models:
                lm = _block_origin_subset_metrics(
                    blocks_by_model[m][bid],
                    "rem_sleep_wonm",
                    origin_pred,
                    fallback_timing_key=fallback_timing_key,
                )
                rm = _block_origin_subset_metrics(
                    blocks_by_model[m][bid],
                    comp,
                    origin_pred,
                    fallback_timing_key=fallback_timing_key,
                )
                if lm is not None and rm is not None:
                    d_mb = lm["both_para_em"] - rm["both_para_em"]
                    m_diffs.append(d_mb)
                    per_model_deltas[m].append(d_mb)
            if len(m_diffs) == n_models:
                joint_deltas.append(statistics.mean(m_diffs))
        if not joint_deltas:
            continue
        st_j = exact_sign_test_two_sided(joint_deltas)
        raw_ps[comp] = st_j["p_two_sided"]
        paired_out[comp] = {
            "n_shared_blocks": len(joint_deltas),
            "paired_block_cluster_differences": [round(d, 6) for d in joint_deltas],
            "bootstrap_95ci": paired_bootstrap_ci(joint_deltas),
            "sign_test": st_j,
            "sign_flip_perm": exact_sign_flip_perm_two_sided(joint_deltas, max_exact_n=16),
            "per_model_sign_tests": {m: exact_sign_test_two_sided(ds) for m, ds in per_model_deltas.items()},
        }

    if raw_ps:
        holm_all = holm_bonferroni(raw_ps, family_size=len(raw_ps))
        for comp, entry in paired_out.items():
            entry["holm_p"] = holm_all[comp]
            entry["holm_family_size"] = len(raw_ps)

    return {
        "n_shared_blocks": ref_blocks,
        "n_distinct_edits": ref_distinct,
        "n_model_by_edit_observations": ref_obs,
        "n_model_by_paraphrase_observations": 2 * ref_obs,
        "arms": arm_stats,
        "paired_tests_holm": paired_out,
    }


def _load_canonical_mquake_bank_alignment(blocks_path: Path) -> tuple[str, dict[str, list[tuple[str, str]]]]:
    """
    Load and cryptographically verify the canonical sealed MQuAKE bank
    (`data/mquake_blocks_v1.json`), returning `(canonical_seal, per_block_origin_stratum_sig)`.
    """
    p = Path(blocks_path)
    if not p.is_file():
        raise ValueError(f"Canonical MQuAKE bank missing: {p}")
    bundle = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(bundle, dict) or bundle.get("version") != "mquake_blocks_v1":
        raise ValueError(f"Unsupported canonical MQuAKE bank schema in {p}")
    canonical_seal = str(bundle.get("seal_sha256") or "").strip()
    body = {k: v for k, v in bundle.items() if k != "seal_sha256"}
    recomputed = hashlib.sha256(
        json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    if not canonical_seal or canonical_seal != recomputed:
        raise ValueError(
            f"Canonical MQuAKE bank seal verification failed for {p}: "
            f"recorded={canonical_seal[:12]} recomputed={recomputed[:12]}"
        )
    canonical_sigs: dict[str, list[tuple[str, str]]] = {}
    for blk in bundle.get("blocks") or []:
        bid_raw = str(blk.get("block_id") or "")
        if bid_raw == "dev":
            continue
        bid = bid_raw.removeprefix("block_")
        edits = (blk.get("sealed_eval") or {}).get("edits") or []
        canonical_sigs[bid] = [
            (str(e.get("origin_id") or "").strip(), str(e.get("stratum") or "").strip())
            for e in edits
        ]
    if set(canonical_sigs.keys()) != set(MQUAKE_EXPECTED_BLOCK_IDS):
        raise ValueError(
            f"Canonical MQuAKE bank {p} has test blocks {sorted(canonical_sigs.keys())}, "
            f"expected {list(MQUAKE_EXPECTED_BLOCK_IDS)}"
        )
    for bid, sig in canonical_sigs.items():
        if len(sig) != 12 or len({o for o, _ in sig}) != 12:
            raise ValueError(f"Canonical MQuAKE bank {p} block {bid} must have 12 unique origins")
    return canonical_seal, canonical_sigs


def analyze_wave6b_dual_family_meta(
    payloads_by_name: dict[str, tuple[str, dict[str, Any]]],
    *,
    flagged_origins: Sequence[str] | set[str] | None = None,
    blocks_path: Path = DEFAULT_MQUAKE_BLOCKS_PATH,
) -> dict[str, Any]:
    """
    Dual-family joint 8-block MQuAKE-Remastered meta-analysis across
    SmolLM2-1.7B and Qwen3-4B.

    Because both model families evaluate the SAME 8 sealed blocks (96 distinct
    edits evaluated on two models = 192 model-by-edit observations, 384
    model-by-paraphrase observations), this analyzer NEVER treats the two
    models' evaluations as 16 independent blocks. Instead, it reports:
      1. Separate per-family 8-block paired inference (`per_family`), AND
      2. Combined dual-family inference that resamples the 8 shared blocks
         jointly across both models (paired block-cluster bootstrap over
         blocks 0..7, per-model sign tests, and joint block-mean sign tests
         with 5-comparator Holm correction).
    """
    by_model: dict[str, tuple[str, str, dict[str, Any]]] = {}
    for stem, (src, payload) in sorted(payloads_by_name.items()):
        blocks_map = payload.get("blocks") or {}
        if not isinstance(blocks_map, dict):
            continue
        test_ids = sorted((b for b in blocks_map if b != "dev"), key=lambda x: int(x) if x.isdigit() else 999)
        if not test_ids:
            continue
        model_name = str(payload.get("model") or stem)
        # Prefer v11 / newer complete files if multiple exist for the same model
        prev = by_model.get(model_name)
        if prev is None or (payload.get("complete") is True and prev[2].get("complete") is not True) or stem > prev[0]:
            by_model[model_name] = (stem, src, payload)

    landed_models = sorted(by_model.keys())
    if len(by_model) < 2:
        return {
            "status": "pending",
            "n_families_landed": len(by_model),
            "landed_models": landed_models,
            "landed_sources": [by_model[m][1] for m in landed_models],
            "required_families": 2,
            "note": (
                "Dual-family joint 8-block meta-analysis (96 distinct edits x 2 models = "
                "192 model-by-edit observations) activates automatically once both 8-block runs land."
            ),
        }

    # Strict fail-closed alignment: validate EACH family independently against the
    # canonical sealed bank (`data/mquake_blocks_v1.json`) digest AND per-block
    # (origin, stratum) membership, rejecting even two archives sharing a wrong
    # seal or shared substituted origin.
    canonical_seal, canonical_sigs = _load_canonical_mquake_bank_alignment(blocks_path)

    seals_by_model: dict[str, str] = {}
    per_family: dict[str, Any] = {}
    blocks_by_model: dict[str, dict[str, dict[str, Any]]] = {}
    for m_name in landed_models:
        _stem, src, payload = by_model[m_name]
        if payload.get("complete") is not True:
            raise ValueError(
                f"Dual-family MQuAKE alignment error: {src} ({m_name}) is incomplete "
                f"(complete={payload.get('complete')!r}, expected True)"
            )
        seal = str(payload.get("bundle_seal") or "").strip()
        if not seal:
            raise ValueError(
                f"Dual-family MQuAKE alignment error: missing bundle_seal in {src} ({m_name})"
            )
        if seal != canonical_seal:
            raise ValueError(
                f"Dual-family MQuAKE alignment error: {src} ({m_name}) bundle_seal {seal[:12]} "
                f"does not match canonical bank seal {canonical_seal[:12]}"
            )
        seals_by_model[m_name] = seal

        bmap = {b: v for b, v in (payload.get("blocks") or {}).items() if b != "dev"}
        if set(bmap.keys()) != set(MQUAKE_EXPECTED_BLOCK_IDS):
            raise ValueError(
                f"Dual-family MQuAKE alignment error: {src} ({m_name}) has test blocks "
                f"{sorted(bmap.keys())}, expected {list(MQUAKE_EXPECTED_BLOCK_IDS)}"
            )
        for bid in MQUAKE_EXPECTED_BLOCK_IDS:
            missing_arms = sorted(set(MQUAKE_EXPECTED_ARMS) - set(bmap[bid].keys()))
            if missing_arms:
                raise ValueError(
                    f"Dual-family MQuAKE alignment error: {src} ({m_name}) block {bid} "
                    f"missing expected arms {missing_arms}"
                )
        per_family[m_name] = analyze_wave6b_mquake(payload, src, flagged_origins=flagged_origins, blocks_path=blocks_path)
        blocks_by_model[m_name] = bmap

    unique_seals = sorted(set(seals_by_model.values()))
    if len(unique_seals) != 1 or unique_seals[0] != canonical_seal:
        raise ValueError(
            f"Dual-family MQuAKE alignment error: mismatched bundle_seal across families {seals_by_model}"
        )

    shared_block_ids = list(MQUAKE_EXPECTED_BLOCK_IDS)
    seen_global_origins: set[str] = set()
    for bid in shared_block_ids:
        expected_sig = canonical_sigs[bid]
        for m_name in landed_models:
            for arm in MQUAKE_EXPECTED_ARMS:
                sc = (blocks_by_model[m_name][bid][arm] or {}).get("score") or {}
                origins = sc.get("origins")
                if not isinstance(origins, list) or len(origins) != 12:
                    raise ValueError(
                        f"Dual-family MQuAKE alignment error: {m_name} block {bid} arm {arm} "
                        f"must contain 12 origin rows (got {len(origins) if isinstance(origins, list) else type(origins).__name__})"
                    )
                sig = [(str(r.get("origin") or "").strip(), str(r.get("stratum") or "").strip()) for r in origins]
                if any(not o or not st for o, st in sig) or len({o for o, _ in sig}) != 12:
                    raise ValueError(
                        f"Dual-family MQuAKE alignment error: invalid or duplicate origin/stratum rows in "
                        f"{m_name} block {bid} arm {arm}"
                    )
                if sig != expected_sig:
                    raise ValueError(
                        f"Dual-family MQuAKE alignment error: origin/stratum mismatch against canonical bank in "
                        f"block {bid} for {m_name} arm {arm}"
                    )
        block_oids = {o for o, _ in expected_sig}
        if seen_global_origins & block_oids:
            raise ValueError(
                f"Dual-family MQuAKE alignment error: duplicate origins across blocks in block {bid}"
            )
        seen_global_origins |= block_oids

    n_models = len(landed_models)
    arms_present = list(MQUAKE_EXPECTED_ARMS)
    comparators = list(MQUAKE_ALL_COMPARATORS)

    # Joint 8-block arm summaries (resampling shared blocks 0..7 jointly across all models)
    joint_arms: dict[str, Any] = {}
    for arm in arms_present:
        j_bp: list[float] = []
        j_mp: list[float] = []
        j_oh: list[float] = []
        j_loc_em: list[float] = []
        j_loc_d: list[float] = []
        j_tmp: list[float] = []
        j_cf: list[float] = []
        foil_rows: list[dict[str, Any]] = []
        n_obs_arm = 0
        n_dist_arm = 0
        for bid in shared_block_ids:
            scs = [blocks_by_model[m][bid][arm]["score"] for m in landed_models]
            j_bp.append(statistics.mean(float(s["both_para_em"]) for s in scs))
            j_mp.append(statistics.mean(float(s["mean_para_em"]) for s in scs))
            j_oh.append(statistics.mean(float(s["one_hop_em"]) for s in scs))
            j_loc_d.append(statistics.mean(float(s["locality_delta"]) for s in scs))
            if all(s.get("locality_em") is not None for s in scs):
                j_loc_em.append(statistics.mean(float(s["locality_em"]) for s in scs))
            t_b = [
                float(((s.get("strata") or {}).get("temporal") or {}).get("both_para_em"))
                for s in scs
                if ((s.get("strata") or {}).get("temporal") or {}).get("both_para_em") is not None
            ]
            if len(t_b) == n_models:
                j_tmp.append(statistics.mean(t_b))
            c_b = [
                float(((s.get("strata") or {}).get("counterfactual") or {}).get("both_para_em"))
                for s in scs
                if ((s.get("strata") or {}).get("counterfactual") or {}).get("both_para_em") is not None
            ]
            if len(c_b) == n_models:
                j_cf.append(statistics.mean(c_b))
            n_dist_arm += int(scs[0].get("n") or 0)
            n_obs_arm += sum(int(s.get("n") or 0) for s in scs)
            for s in scs:
                foil_rows.extend(f for f in (s.get("foils") or []) if isinstance(f, dict))

        foil_f: dict[str, Any] | None = None
        if foil_rows:
            n_fo = len(foil_rows)
            lost_orig = sum(1 for f in foil_rows if any(f.get("lost_correct") or []))
            lost_q = sum(sum(1 for x in (f.get("lost_correct") or []) if x) for f in foil_rows)
            base_corr_q = sum(sum(1 for x in (f.get("before") or []) if x) for f in foil_rows)
            fc_orig = sum(1 for f in foil_rows if any(f.get("false_change") or []))
            foil_f = {
                "n_model_by_foil_observations": n_fo,
                "lost_correct_observations": lost_orig,
                "lost_correct_observation_rate": round(lost_orig / max(1, n_fo), 6),
                "lost_base_correct_answers": lost_q,
                "base_correct_foil_answers": base_corr_q,
                "lost_base_correct_rate": round(lost_q / base_corr_q, 6) if base_corr_q > 0 else None,
                "false_change_observations": fc_orig,
                "false_change_observation_rate": round(fc_orig / max(1, n_fo), 6),
            }
        joint_arms[arm] = {
            "n_shared_blocks": len(shared_block_ids),
            "n_distinct_edits": n_dist_arm,
            "n_model_by_edit_observations": n_obs_arm,
            "both_para_em": paired_bootstrap_ci(j_bp),
            "mean_para_em": paired_bootstrap_ci(j_mp),
            "one_hop_em": paired_bootstrap_ci(j_oh),
            "locality_em": paired_bootstrap_ci(j_loc_em) if len(j_loc_em) == len(shared_block_ids) else None,
            "locality_delta": paired_bootstrap_ci(j_loc_d),
            "temporal_both_para_em": round(statistics.mean(j_tmp), 6) if j_tmp else None,
            "counterfactual_both_para_em": round(statistics.mean(j_cf), 6) if j_cf else None,
            "per_model_both_para_em": {
                m: round(
                    statistics.mean(float(blocks_by_model[m][bid][arm]["score"]["both_para_em"]) for bid in shared_block_ids),
                    6,
                )
                for m in landed_models
            },
            "foil_forensics": foil_f,
        }

    # Joint 8-block paired EM & Locality tests across ALL 5 comparators with Holm correction
    # (resampling the 8 shared blocks jointly across both models, plus per-model 8-block tests)
    em_raw_ps: dict[str, float] = {}
    loc_raw_ps: dict[str, float] = {}
    joint_5comp: dict[str, Any] = {}
    for comp in comparators:
        per_model_em_d: dict[str, list[float]] = {}
        per_model_loc_d: dict[str, list[float]] = {}
        per_model_tmp_d: dict[str, list[float]] = {}
        per_model_cf_d: dict[str, list[float]] = {}
        for m in landed_models:
            per_model_em_d[m] = [
                float(blocks_by_model[m][bid]["rem_sleep_wonm"]["score"]["both_para_em"])
                - float(blocks_by_model[m][bid][comp]["score"]["both_para_em"])
                for bid in shared_block_ids
            ]
            per_model_loc_d[m] = [
                float(blocks_by_model[m][bid]["rem_sleep_wonm"]["score"]["locality_delta"])
                - float(blocks_by_model[m][bid][comp]["score"]["locality_delta"])
                for bid in shared_block_ids
            ]
            per_model_tmp_d[m] = [
                float(((blocks_by_model[m][bid]["rem_sleep_wonm"]["score"].get("strata") or {}).get("temporal") or {}).get("both_para_em", 0.0))
                - float(((blocks_by_model[m][bid][comp]["score"].get("strata") or {}).get("temporal") or {}).get("both_para_em", 0.0))
                for bid in shared_block_ids
            ]
            per_model_cf_d[m] = [
                float(((blocks_by_model[m][bid]["rem_sleep_wonm"]["score"].get("strata") or {}).get("counterfactual") or {}).get("both_para_em", 0.0))
                - float(((blocks_by_model[m][bid][comp]["score"].get("strata") or {}).get("counterfactual") or {}).get("both_para_em", 0.0))
                for bid in shared_block_ids
            ]

        n_sh = len(shared_block_ids)
        joint_em_d = [statistics.mean(per_model_em_d[m][i] for m in landed_models) for i in range(n_sh)]
        joint_loc_d = [statistics.mean(per_model_loc_d[m][i] for m in landed_models) for i in range(n_sh)]
        joint_tmp_d = [statistics.mean(per_model_tmp_d[m][i] for m in landed_models) for i in range(n_sh)]
        joint_cf_d = [statistics.mean(per_model_cf_d[m][i] for m in landed_models) for i in range(n_sh)]

        em_st = exact_sign_test_two_sided(joint_em_d)
        loc_st = exact_sign_test_two_sided(joint_loc_d)
        em_raw_ps[comp] = em_st["p_two_sided"]
        loc_raw_ps[comp] = loc_st["p_two_sided"]
        joint_5comp[comp] = {
            "n_shared_blocks": n_sh,
            "resampling_unit": "shared_block_joint_across_models",
            "both_para_em": {
                "paired_block_cluster_differences": [round(d, 6) for d in joint_em_d],
                "bootstrap_95ci": paired_bootstrap_ci(joint_em_d),
                "sign_test": em_st,
                "sign_flip_perm": exact_sign_flip_perm_two_sided(joint_em_d, max_exact_n=16),
                "per_model": {
                    m: {
                        "paired_block_differences": [round(d, 6) for d in per_model_em_d[m]],
                        "bootstrap_95ci": paired_bootstrap_ci(per_model_em_d[m]),
                        "sign_test": exact_sign_test_two_sided(per_model_em_d[m]),
                        "sign_flip_perm": exact_sign_flip_perm_two_sided(per_model_em_d[m], max_exact_n=16),
                    }
                    for m in landed_models
                },
            },
            "locality": {
                "paired_block_cluster_differences": [round(d, 6) for d in joint_loc_d],
                "bootstrap_95ci": paired_bootstrap_ci(joint_loc_d),
                "sign_test": loc_st,
                "sign_flip_perm": exact_sign_flip_perm_two_sided(joint_loc_d, max_exact_n=16),
                "per_model": {
                    m: {
                        "paired_block_differences": [round(d, 6) for d in per_model_loc_d[m]],
                        "bootstrap_95ci": paired_bootstrap_ci(per_model_loc_d[m]),
                        "sign_test": exact_sign_test_two_sided(per_model_loc_d[m]),
                        "sign_flip_perm": exact_sign_flip_perm_two_sided(per_model_loc_d[m], max_exact_n=16),
                    }
                    for m in landed_models
                },
            },
            "temporal_diff_pp": round(100.0 * statistics.mean(joint_tmp_d), 2),
            "counterfactual_diff_pp": round(100.0 * statistics.mean(joint_cf_d), 2),
        }

    em_holm = holm_bonferroni(em_raw_ps, family_size=len(em_raw_ps))
    loc_holm = holm_bonferroni(loc_raw_ps, family_size=len(loc_raw_ps))
    for comp, entry in joint_5comp.items():
        entry["both_para_em"]["holm_p"] = em_holm[comp]
        entry["both_para_em"]["holm_family_size"] = len(em_raw_ps)
        entry["locality"]["holm_p"] = loc_holm[comp]
        entry["locality"]["holm_family_size"] = len(loc_raw_ps)

    # Joint 8-block 3-stratum Wikidata transparency (96x2=192, 82x2=164, 31x2=62 vs 17x2=34)
    adj_meta = load_mquake_adjudication_metadata(blocks_path)
    flagged_set = {str(x) for x in flagged_origins} if flagged_origins is not None else set(adj_meta.get("flagged_origins") or [])
    stratum_a = _joint_wave6b_stratum_5comp(
        blocks_by_model, landed_models, shared_block_ids, arms_present, comparators, lambda _r: True
    )
    stratum_b = _joint_wave6b_stratum_5comp(
        blocks_by_model,
        landed_models,
        shared_block_ids,
        arms_present,
        comparators,
        lambda r: str(r.get("origin", "")) not in flagged_set,
    )
    stratum_c_post = _joint_wave6b_stratum_5comp(
        blocks_by_model,
        landed_models,
        shared_block_ids,
        arms_present,
        comparators,
        lambda r: r.get("stratum") == "temporal"
        and len(str(r.get("effective_start") or "")) >= 7
        and str(r.get("effective_start"))[:7] > "2021-04",
        fallback_timing_key="between_snapshots",
    )
    stratum_c_pre = _joint_wave6b_stratum_5comp(
        blocks_by_model,
        landed_models,
        shared_block_ids,
        arms_present,
        comparators,
        lambda r: r.get("stratum") == "temporal"
        and len(str(r.get("effective_start") or "")) >= 7
        and str(r.get("effective_start"))[:7] <= "2021-04",
        fallback_timing_key="predates_old_snapshot",
    )

    n_distinct_edits = sum(int((blocks_by_model[landed_models[0]][bid]["rem_sleep_wonm"]["score"].get("n") or 0)) for bid in shared_block_ids)
    n_obs_total = sum(
        int((blocks_by_model[m][bid]["rem_sleep_wonm"]["score"].get("n") or 0))
        for m in landed_models
        for bid in shared_block_ids
    )
    all_parity = all(bool(r["matched_sleep_parity"]["passed"]) for r in per_family.values())
    design_label = (
        f"{n_distinct_edits} distinct edits in {len(shared_block_ids)} shared blocks, "
        f"evaluated on {n_models} models = {n_obs_total} model-by-edit observations "
        f"({2 * n_obs_total} model-by-paraphrase observations)"
    )
    return {
        "status": "complete",
        "design_label": design_label,
        "resampling_unit": "8_shared_blocks_joint_across_models",
        "n_families": n_models,
        "models": landed_models,
        "sources": {m: by_model[m][1] for m in landed_models},
        "n_shared_blocks": len(shared_block_ids),
        "shared_block_ids": shared_block_ids,
        "n_distinct_edits": n_distinct_edits,
        "n_model_by_edit_observations": n_obs_total,
        "n_model_by_paraphrase_observations": 2 * n_obs_total,
        "all_matched_nrem_parity_passed": all_parity,
        "per_family": per_family,
        "joint_arms": joint_arms,
        "joint_8block_paired_tests_5comp_holm": joint_5comp,
        "joint_three_strata_wikidata": {
            "A_full_joint": {
                "label": (
                    f"Full sealed test set ({stratum_a['n_distinct_edits']} distinct edits x {n_models} models = "
                    f"{stratum_a['n_model_by_edit_observations']} model-by-edit observations across {len(shared_block_ids)} shared blocks)"
                ),
                **stratum_a,
            },
            "B_clean_verified_joint": {
                "label": (
                    f"Strictly Wikidata-verified clean subset ({stratum_b['n_distinct_edits']}/{stratum_a['n_distinct_edits']} distinct edits x {n_models} models = "
                    f"{stratum_b['n_model_by_edit_observations']}/{stratum_a['n_model_by_edit_observations']} model-by-edit observations)"
                ),
                **stratum_b,
            },
            "C_temporal_apr2021_joint": {
                "label": (
                    f"Temporal date split: post-April-2021 ({stratum_c_post['n_distinct_edits']} distinct x {n_models} = "
                    f"{stratum_c_post['n_model_by_edit_observations']} obs) vs pre-or-at-April-2021 "
                    f"({stratum_c_pre['n_distinct_edits']} distinct x {n_models} = {stratum_c_pre['n_model_by_edit_observations']} obs)"
                ),
                "cutoff_month": "2021-04",
                "post_apr2021": stratum_c_post,
                "pre_or_at_apr2021": stratum_c_pre,
            },
        },
    }


def format_wave6b_dual_family_meta_table(meta: dict[str, Any]) -> str:
    """Format the Dual-Family Joint 8-Block MQuAKE Meta-Analysis table."""
    if meta.get("status") != "complete":
        return (
            f"=== Wave 6B Dual-Family Joint 8-Block MQuAKE Meta-Analysis: PENDING "
            f"({meta.get('n_families_landed', 0)}/{meta.get('required_families', 2)} families landed: "
            f"{meta.get('landed_models', [])}) ==="
        )
    lines = [
        f"=== Wave 6B Dual-Family Joint {meta['n_shared_blocks']}-Block MQuAKE Meta-Analysis "
        f"({meta['n_distinct_edits']} Distinct Edits x {meta['n_families']} Models = "
        f"{meta['n_model_by_edit_observations']} Model-by-Edit Observations) ===",
        f"  Design: {meta['design_label']}",
        f"  Models: {', '.join(meta['models'])} | All Matched-NREM Parity: {meta['all_matched_nrem_parity_passed']}",
    ]
    t3 = meta["joint_three_strata_wikidata"]
    lines.append(f"  [A] {t3['A_full_joint']['label']}")
    lines.append(f"  [B] {t3['B_clean_verified_joint']['label']}")
    lines.append(f"  [C] {t3['C_temporal_apr2021_joint']['label']}")
    lines.append("  Joint 8-Block Cluster Paired Tests (rem_sleep_wonm minus comparator, resampled jointly across models, 5-comparator Holm):")
    for comp, entry in meta["joint_8block_paired_tests_5comp_holm"].items():
        em = entry["both_para_em"]
        loc = entry["locality"]
        em_st = em["sign_test"]
        loc_st = loc["sign_test"]
        pm_summary = ", ".join(
            f"{m.split('/')[-1]}:{pm['sign_test']['positive']}W/{pm['sign_test']['negative']}L(p={pm['sign_test']['p_two_sided']:.4g})"
            for m, pm in em["per_model"].items()
        )
        lines.append(
            f"    vs {comp:20s} | Joint EM {100.0 * (em['bootstrap_95ci']['mean'] or 0.0):+6.2f} pp "
            f"[{100.0 * (em['bootstrap_95ci']['ci95_lo'] or 0.0):+6.2f}, {100.0 * (em['bootstrap_95ci']['ci95_hi'] or 0.0):+6.2f}] "
            f"({em_st['positive']}W/{em_st['ties']}T/{em_st['negative']}L, p={em_st['p_two_sided']:.4g}, Holm={em['holm_p']:.4g}) "
            f"| Loc {100.0 * (loc['bootstrap_95ci']['mean'] or 0.0):+6.2f} pp "
            f"({loc_st['positive']}W/{loc_st['ties']}T/{loc_st['negative']}L, p={loc_st['p_two_sided']:.4g}, Holm={loc['holm_p']:.4g}) "
            f"| Per-Model: {pm_summary}"
        )
    return "\n".join(lines)


def analyze_sleep_code_v4(payload: dict[str, Any], source: str) -> dict[str, Any]:
    """
    Analyze Powered 24-Repo (48-task) Sleep-Code v4 results
    (`sleep_code_v4_qwen3_4b_24repos.json`), verifying all 4 arms, per-repo
    pass rates, exact repo-clustered sign tests and Holm p-values, bootstrap
    95% CIs, AST-valid rates, parity, and HumanEval-40 retention.
    """
    arms_raw = payload.get("arms") or {}
    if not isinstance(arms_raw, dict) or not arms_raw:
        return {"status": "pending", "source": source}

    alias_map = {
        "base": ("base_unedited", "base"),
        "wake_only": ("wake_only",),
        "matched_nrem_ast_gated": ("matched_nrem_ast_gated",),
        "rem_sleep_wonm": ("rem_sleep_wonm", "rem_sleep_wonm_v4"),
    }
    resolved: dict[str, str] = {}
    for canon, cands in alias_map.items():
        for cand in cands:
            if cand in arms_raw and isinstance(arms_raw[cand], dict):
                resolved[canon] = cand
                break

    all_4_arms_present = set(alias_map.keys()) <= set(resolved.keys())
    arm_summaries: dict[str, Any] = {}
    per_repo_rates: dict[str, dict[str, float]] = {}
    per_task_flags: dict[str, dict[str, bool]] = {}

    for canon, raw_key in resolved.items():
        rec = arms_raw[raw_key]
        p1 = rec.get("phase1") or {}
        p2 = rec.get("phase2") or {}
        p1_pr = p1.get("per_repo") or {}
        p2_pr = p2.get("per_repo") or {}
        repo_ids = sorted(set(p1_pr.keys()) | set(p2_pr.keys()))

        repo_scores: dict[str, float] = {}
        task_map: dict[str, bool] = {}
        p1_pass = p2_pass = p2_mig_pass = p2_mig_tot = p2_sib_pass = p2_sib_tot = 0
        for rid in repo_ids:
            ok1 = bool((p1_pr.get(rid) or {}).get("passed", False))
            r2 = p2_pr.get(rid) or {}
            ok2 = bool(r2.get("passed", False))
            task_map[f"{rid}::p1"] = ok1
            task_map[f"{rid}::p2"] = ok2
            repo_scores[rid] = 0.5 * (int(ok1) + int(ok2))
            p1_pass += int(ok1)
            p2_pass += int(ok2)
            if "stale_symbols" in r2 or r2.get("phase2_role") == "v2_migration":
                p2_mig_tot += 1
                p2_mig_pass += int(ok2)
            elif r2:
                p2_sib_tot += 1
                p2_sib_pass += int(ok2)

        per_repo_rates[canon] = repo_scores
        per_task_flags[canon] = task_map
        n_repos = len(repo_ids)
        n_tasks = 2 * n_repos
        tot_pass = p1_pass + p2_pass

        evs = rec.get("sleep_events") or []
        ast_att = sum(int(ev.get("n_slots_attempted", 0)) for ev in evs)
        ast_kept = sum(int(ev.get("n_slots_ast_kept", 0)) for ev in evs)
        ast_valid_rate = round(ast_kept / ast_att, 6) if ast_att > 0 else None

        gen1 = p1.get("general") or {}
        gen2 = p2.get("general") or {}
        p2_sum = p2.get("summary") or {}
        arm_summaries[canon] = {
            "raw_arm_name": raw_key,
            "n_repos": n_repos,
            "n_tasks": n_tasks,
            "total_passed": tot_pass,
            "total_pass_pct": round(100.0 * tot_pass / max(1, n_tasks), 2),
            "phase1_passed": p1_pass,
            "phase1_pass_pct": round(100.0 * p1_pass / max(1, n_repos), 2),
            "phase2_passed": p2_pass,
            "phase2_pass_pct": round(100.0 * p2_pass / max(1, n_repos), 2),
            "v2_migration_passed": p2_mig_pass,
            "v2_migration_total": p2_mig_tot,
            "v1_sibling_passed": p2_sib_pass,
            "v1_sibling_total": p2_sib_tot,
            "v2_zero_stale_pct": p2_sum.get("v2_zero_stale_pct"),
            "ast_slots_kept": ast_kept if evs else None,
            "ast_slots_attempted": ast_att if evs else None,
            "ast_valid_rate": ast_valid_rate,
            "humaneval_p1_pct": gen1.get("humaneval_pct"),
            "humaneval_p2_pct": gen2.get("humaneval_pct"),
            "humaneval_ret_p1_pct": gen1.get("humaneval_ret_pct"),
            "humaneval_ret_p2_pct": gen2.get("humaneval_ret_pct"),
            "mmlu_p2_pct": gen2.get("mmlu_285_pct"),
            "wt_kl_p2": gen2.get("wt_kl"),
            "per_repo_pass_rate": repo_scores,
        }

    # Verify REM vs matched_nrem_ast_gated Sleep parity
    parity_violations: list[str] = []
    if "rem_sleep_wonm" in resolved and "matched_nrem_ast_gated" in resolved:
        re_evs = arms_raw[resolved["rem_sleep_wonm"]].get("sleep_events") or []
        nr_evs = arms_raw[resolved["matched_nrem_ast_gated"]].get("sleep_events") or []
        if len(re_evs) != len(nr_evs) or not re_evs:
            parity_violations.append(f"sleep_events count mismatch ({len(re_evs)} vs {len(nr_evs)})")
        else:
            for ci, (re_ev, nr_ev) in enumerate(zip(re_evs, nr_evs), 1):
                for k in ("ast_gate_enabled", "ortho_sleep", "n_slots_attempted", "total_dream_items", "n_opt_steps"):
                    if re_ev.get(k) != nr_ev.get(k):
                        parity_violations.append(f"sleep {ci}: {k} mismatch ({re_ev.get(k)} vs {nr_ev.get(k)})")

    paired_vs_rem: dict[str, Any] = {}
    raw_repo_ps: dict[str, float] = {}
    if "rem_sleep_wonm" in per_repo_rates:
        rem_rr = per_repo_rates["rem_sleep_wonm"]
        rem_tk = per_task_flags["rem_sleep_wonm"]
        for comp in ("matched_nrem_ast_gated", "wake_only", "base"):
            if comp not in per_repo_rates:
                continue
            cmp_rr = per_repo_rates[comp]
            cmp_tk = per_task_flags[comp]
            shared_repos = sorted(set(rem_rr.keys()) & set(cmp_rr.keys()))
            diffs = [rem_rr[r] - cmp_rr[r] for r in shared_repos]
            st = exact_sign_test_two_sided(diffs)
            raw_repo_ps[comp] = st["p_two_sided"]
            shared_tasks = sorted(set(rem_tk.keys()) & set(cmp_tk.keys()))
            b10 = sum(1 for k in shared_tasks if rem_tk[k] and not cmp_tk[k])
            c01 = sum(1 for k in shared_tasks if not rem_tk[k] and cmp_tk[k])
            paired_vs_rem[comp] = {
                "n_repos": len(shared_repos),
                "n_tasks": len(shared_tasks),
                "repo_diffs": [round(d, 4) for d in diffs],
                "repo_cluster_bootstrap_95ci": paired_bootstrap_ci(diffs),
                "repo_cluster_sign_test": st,
                "repo_cluster_sign_flip_perm": exact_sign_flip_perm_two_sided(diffs),
                "task_mcnemar_exact": _exact_mcnemar_two_sided(b10, c01),
            }
        holm_repo = holm_bonferroni(raw_repo_ps, family_size=len(raw_repo_ps))
        for comp, entry in paired_vs_rem.items():
            entry["holm_p"] = holm_repo[comp]
            entry["holm_family_size"] = len(raw_repo_ps)

    n_repos_cfg = int((payload.get("config") or {}).get("n_repos") or max((a["n_repos"] for a in arm_summaries.values()), default=0))
    return {
        "status": "complete" if (all_4_arms_present and n_repos_cfg > 0) else "partial",
        "source": source,
        "model": payload.get("model", "unknown"),
        "n_repos": n_repos_cfg,
        "n_frozen_tasks": 2 * n_repos_cfg,
        "all_4_arms_present": all_4_arms_present,
        "matched_nrem_ast_parity": {
            "passed": len(parity_violations) == 0 and ("rem_sleep_wonm" in resolved and "matched_nrem_ast_gated" in resolved),
            "violations": parity_violations,
        },
        "arms": arm_summaries,
        "paired_repo_clustered_tests_vs_rem": paired_vs_rem,
    }


def format_sleep_code_v4_table(run_report: dict[str, Any]) -> str:
    """Format Powered 24-Repo Sleep-Code v4 summary table."""
    if run_report.get("status") == "pending":
        return f"=== Powered 24-Repo Sleep-Code v4: PENDING ({run_report.get('source', 'not yet landed')}) ==="
    lines = [
        f"=== Powered Sleep-Code v4 Report: {run_report.get('model')} "
        f"({run_report.get('n_repos')} Repos / {run_report.get('n_frozen_tasks')} Tasks, {run_report.get('status')}) ===",
        f"  Source: {run_report.get('source')} | All 4 Arms: {run_report.get('all_4_arms_present')} | "
        f"NREM-AST Parity: {run_report.get('matched_nrem_ast_parity', {}).get('passed')}",
        "  Arm                     | Total (48)   | Phase1 | Phase2 | AST-Valid | HE-40 (Ret)     | WT KL",
        "  ------------------------+--------------+--------+--------+-----------+-----------------+--------",
    ]
    for arm in ("base", "wake_only", "matched_nrem_ast_gated", "rem_sleep_wonm"):
        a = (run_report.get("arms") or {}).get(arm)
        if not a:
            continue
        ast_s = "   n/a   " if a["ast_valid_rate"] is None else f" {100.0 * a['ast_valid_rate']:6.1f}% "
        he_s = (
            "      n/a      "
            if a["humaneval_p2_pct"] is None
            else f"{a['humaneval_p2_pct']:5.1f}% ({a['humaneval_ret_p2_pct'] if a['humaneval_ret_p2_pct'] is not None else 'n/a'}%)"
        )
        kl_s = "  n/a " if a["wt_kl_p2"] is None else f"{a['wt_kl_p2']:.5f}"
        lines.append(
            f"  {arm:23s} | {a['total_passed']:2d}/{a['n_tasks']:2d} ({a['total_pass_pct']:5.1f}%) | "
            f"{a['phase1_pass_pct']:5.1f}% | {a['phase2_pass_pct']:5.1f}% | {ast_s} | {he_s:15s} | {kl_s}"
        )
    for comp, pt in (run_report.get("paired_repo_clustered_tests_vs_rem") or {}).items():
        st = pt["repo_cluster_sign_test"]
        ci = pt["repo_cluster_bootstrap_95ci"]
        mc = pt["task_mcnemar_exact"]
        lines.append(
            f"  Repo-Clustered vs {comp:22s}: diff={100.0 * (ci['mean'] or 0.0):+5.1f} pp "
            f"95%CI [{100.0 * (ci['ci95_lo'] or 0.0):+5.1f}, {100.0 * (ci['ci95_hi'] or 0.0):+5.1f}] pp, "
            f"{st['positive']}W/{st['ties']}T/{st['negative']}L sign p={st['p_two_sided']:.4g}, "
            f"Holm p={pt['holm_p']:.4g} | Task McNemar {mc['b_10']}:{mc['c_01']} p={mc['p_two_sided']:.4g}"
        )
    return "\n".join(lines)


def analyze_wave6a_dual_family_meta(
    payloads_by_name: dict[str, tuple[str, dict[str, Any]]],
) -> dict[str, Any]:
    """
    Dual-family pooled Cross-Epoch Donor-Swap meta-analysis:
      - Automatically activates in `full_dual_family_16worlds` mode once two
        distinct model families have >= 8 completed worlds (e.g., v1.3 sweeps).
      - Gracefully falls back to `dual_family_pilot_fallback` using live v1.2
        dual-family pilots when 8-world runs have not yet landed.
    """
    candidates_by_model: dict[str, list[tuple[int, str, str, dict[str, Any]]]] = {}
    for stem, (src, payload) in sorted(payloads_by_name.items()):
        worlds = payload.get("worlds") or {}
        if not isinstance(worlds, dict) or not worlds:
            continue
        n_comp = sum(
            1
            for w in worlds.values()
            if isinstance(w, dict)
            and isinstance(w.get("arms"), dict)
            and bool(w.get("arms"))
            and all(
                isinstance(r, dict) and {"2", "5"} <= set((r.get("scores") or {}).keys())
                for r in w["arms"].values()
            )
        )
        if n_comp == 0:
            continue
        m_name = str(payload.get("model") or stem)
        candidates_by_model.setdefault(m_name, []).append((n_comp, stem, src, payload))

    if len(candidates_by_model) < 2:
        return {
            "status": "pending",
            "mode": "pending",
            "n_families_landed": len(candidates_by_model),
            "landed_models": sorted(candidates_by_model.keys()),
        }

    # Prefer highest completed world count (then latest stem, e.g., v13 over v12) per model
    chosen: dict[str, tuple[int, str, str, dict[str, Any]]] = {}
    for m_name, cands in sorted(candidates_by_model.items()):
        cands.sort(key=lambda x: (x[0], x[1]))
        chosen[m_name] = cands[-1]

    models = sorted(chosen.keys())
    all_8w = all(chosen[m][0] >= 8 for m in models)
    mode = "full_dual_family_16worlds" if all_8w else "dual_family_pilot_fallback"
    status = "complete" if all_8w else "pilot_fallback"

    per_family: dict[str, Any] = {}
    pooled_worlds: list[tuple[str, dict[str, Any]]] = []
    for m_name in models:
        _nc, stem, src, payload = chosen[m_name]
        rep = analyze_wave6a_donor(payload, src)
        per_family[m_name] = rep
        for wid in rep["completed_world_ids"]:
            pooled_worlds.append((f"{stem}:w{wid}", payload["worlds"][wid]))

    # Group worlds by bank digest (world_sha256) so repeated bank digests across
    # families are clustered jointly rather than treated as independent worlds!
    clusters_by_key: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for lbl, w in pooled_worlds:
        digest_key = str(w.get("world_sha256") or "").strip() or lbl
        clusters_by_key.setdefault(digest_key, []).append((lbl, w))
    cluster_keys = list(clusters_by_key.keys())
    shared_digests = [k for k, members in clusters_by_key.items() if len(members) > 1]

    # Compute world-cluster-level contrasts across unique world bank clusters
    def _world_contrast(fn_diff: Any) -> dict[str, Any]:
        cluster_vals = [
            statistics.mean(float(fn_diff(w)) for _lbl, w in clusters_by_key[ck])
            for ck in cluster_keys
        ]
        return {
            "n_worlds": len(cluster_vals),
            "n_model_by_world_observations": len(pooled_worlds),
            "clustered_by_world_digest": len(shared_digests) > 0,
            "paired_world_values": [round(v, 6) for v in cluster_vals],
            "bootstrap_95ci": paired_bootstrap_ci(cluster_vals),
            "sign_test": exact_sign_test_two_sided(cluster_vals),
            "sign_flip_perm": exact_sign_flip_perm_two_sided(cluster_vals, max_exact_n=16),
        }

    pooled_contrasts: dict[str, Any] = {}
    if all("donor_swap_rem" in w["arms"] for _, w in pooled_worlds):
        pooled_contrasts["donor_swap_flip_cycle5_direct"] = _world_contrast(
            lambda w: (
                w["arms"]["donor_swap_rem"]["scores"]["5"]["forms"]["direct"]["counts"].get("donor_hits", 0)
                - w["arms"]["donor_swap_rem"]["scores"]["5"]["forms"]["direct"]["counts"].get("original_hits", 0)
            )
            / float(w["arms"]["donor_swap_rem"]["scores"]["5"]["forms"]["direct"]["linked_n"])
        )
        pooled_contrasts["donor_swap_flip_cycle2_direct"] = _world_contrast(
            lambda w: (
                w["arms"]["donor_swap_rem"]["scores"]["2"]["forms"]["direct"]["counts"].get("donor_hits", 0)
                - w["arms"]["donor_swap_rem"]["scores"]["2"]["forms"]["direct"]["counts"].get("original_hits", 0)
            )
            / float(w["arms"]["donor_swap_rem"]["scores"]["2"]["forms"]["direct"]["linked_n"])
        )
    for cmp_arm, cname in (
        ("matched_nrem", "intact_vs_matched_nrem_cycle5_direct"),
        ("erased_base_rem", "intact_vs_erased_base_cycle5_direct"),
        ("replay_lora", "intact_vs_replay_lora_cycle5_direct"),
    ):
        if all({"intact_rem", cmp_arm} <= set(w["arms"].keys()) for _, w in pooled_worlds):
            pooled_contrasts[cname] = _world_contrast(
                lambda w, ca=cmp_arm: (
                    w["arms"]["intact_rem"]["scores"]["5"]["forms"]["direct"]["counts"].get("original_hits", 0)
                    - w["arms"][ca]["scores"]["5"]["forms"]["direct"]["counts"].get("original_hits", 0)
                )
                / float(w["arms"]["intact_rem"]["scores"]["5"]["forms"]["direct"]["linked_n"])
            )

    raw_ps = {k: v["sign_test"]["p_two_sided"] for k, v in pooled_contrasts.items()}
    holm_p = holm_bonferroni(raw_ps, family_size=len(raw_ps)) if raw_ps else {}
    for k, entry in pooled_contrasts.items():
        entry["holm_p"] = holm_p[k]
        entry["holm_family_size"] = len(raw_ps)

    # Pooled C2->C5 same-origin retention & Theorem 7 pooled bounds
    pooled_arms_summary: dict[str, Any] = {}
    all_arms = sorted({a for _, w in pooled_worlds for a in w["arms"].keys()})
    for arm in all_arms:
        hit_field = "donor_hit" if arm == "donor_swap_rem" else "original_hit"
        c2_tot = surv_tot = c5_hits = c5_n = c5_valid = 0
        kls: list[float] = []
        for _, w in pooled_worlds:
            if arm not in w["arms"]:
                continue
            r2 = w["arms"][arm]["scores"]["2"]["forms"]["direct"]["rows"]
            sc5 = w["arms"][arm]["scores"]["5"]["forms"]["direct"]
            r5 = sc5["rows"]
            h2 = {o for o, row in r2.items() if row.get(hit_field)}
            h5 = {o for o, row in r5.items() if row.get(hit_field)}
            c2_tot += len(h2)
            surv_tot += len(h2 & h5)
            c5_hits += len(h5)
            c5_n += int(sc5["linked_n"])
            counts5 = sc5.get("counts") or {}
            if counts5.get("linked_valid_endpoints") is not None:
                c5_valid += int(counts5["linked_valid_endpoints"])
            elif counts5.get("valid_in_bank") is not None:
                c5_valid += int(counts5["valid_in_bank"])
            elif any("valid_endpoint" in row for row in r5.values()):
                c5_valid += sum(1 for row in r5.values() if row.get("valid_endpoint"))
            else:
                c5_valid += len(h5)
            kl_v = w["arms"][arm]["scores"]["5"].get("wt_kl")
            if kl_v is not None:
                kls.append(float(kl_v))
        lo, hi = wilson_ci(surv_tot, c2_tot) if c2_tot > 0 else (0.0, 1.0)
        k_bank = int(pooled_worlds[0][1]["arms"][arm]["scores"]["5"]["forms"]["direct"]["linked_n"]) if pooled_worlds and arm in pooled_worlds[0][1]["arms"] else 12
        t7_pool = theorem7_bounds(c5_hits / float(c5_n), c5_valid / float(c5_n), k_bank) if c5_n > 0 else None
        pooled_arms_summary[arm] = {
            "c5_direct_key_hits": c5_hits,
            "c5_direct_valid_endpoints": c5_valid,
            "c5_direct_n": c5_n,
            "c5_direct_em_pct": round(100.0 * c5_hits / max(1, c5_n), 2),
            "c2_to_c5_same_origin_hits": surv_tot,
            "c2_hits": c2_tot,
            "c2_to_c5_retention_pct": round(100.0 * surv_tot / max(1, c2_tot), 2) if c2_tot > 0 else None,
            "c2_to_c5_wilson_95ci_pct": [round(100.0 * lo, 2), round(100.0 * hi, 2)] if c2_tot > 0 else None,
            "wt_kl_c5_mean": round(statistics.mean(kls), 6) if kls else None,
            "theorem7_pooled_c5_direct": t7_pool,
        }

    ds_kl = (pooled_arms_summary.get("donor_swap_rem") or {}).get("wt_kl_c5_mean")
    rp_kl = (pooled_arms_summary.get("replay_lora") or {}).get("wt_kl_c5_mean")
    erased_t7 = (pooled_arms_summary.get("erased_base_rem") or {}).get("theorem7_pooled_c5_direct") or {}
    return {
        "status": status,
        "mode": mode,
        "n_families": len(models),
        "models": models,
        "sources": {m: chosen[m][2] for m in models},
        "n_worlds_pooled": len(pooled_worlds),
        "n_world_clusters": len(cluster_keys),
        "shared_world_digests": shared_digests,
        "world_labels": [lbl for lbl, _ in pooled_worlds],
        "all_parity_passed": all(bool(r["handoff_and_budget_parity"]["passed"]) for r in per_family.values()),
        "per_family": per_family,
        "pooled_arms": pooled_arms_summary,
        "pooled_paired_world_tests_holm": pooled_contrasts,
        "pooled_kl_ratio_replay_over_donor": round(rp_kl / ds_kl, 2) if (ds_kl and rp_kl and ds_kl > 0) else None,
        "pooled_erased_passes_thm7": (
            bool(erased_t7.get("observed_hit_rate", 1.0) <= erased_t7.get("forced_choice_chance_1_over_k", 0.0) + 0.05 + 1e-12)
            if erased_t7
            else None
        ),
    }


def format_wave6a_dual_family_meta_table(meta: dict[str, Any]) -> str:
    """Format the Dual-Family Cross-Epoch Donor-Swap pooled meta-analysis table."""
    if meta.get("status") == "pending":
        return f"=== Wave 6A Dual-Family Donor-Swap Meta-Analysis: PENDING ({meta.get('n_families_landed', 0)} families) ==="
    lines = [
        f"=== Wave 6A Dual-Family Cross-Epoch Donor Meta-Analysis ({meta['n_worlds_pooled']} Worlds, mode={meta['mode']}) ===",
        f"  Models: {', '.join(meta['models'])} | All Parity Passed: {meta['all_parity_passed']} | "
        f"Erased Passes Thm7: {meta['pooled_erased_passes_thm7']} | KL Ratio (Replay/Donor): {meta['pooled_kl_ratio_replay_over_donor']}x",
    ]
    for cname, pt in (meta.get("pooled_paired_world_tests_holm") or {}).items():
        st = pt["sign_test"]
        ci = pt["bootstrap_95ci"]
        lines.append(
            f"    {cname:36s}: mean={100.0 * (ci['mean'] or 0.0):+6.2f} pp "
            f"({st['positive']}W/{st['ties']}T/{st['negative']}L, sign p={st['p_two_sided']:.4g}, Holm={pt['holm_p']:.4g})"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Workspace Auto-Discovery Driver
# ---------------------------------------------------------------------------
def analyze_wave6_workspace(results_dir: Path = DEFAULT_RESULTS_DIR) -> dict[str, Any]:
    """Discover and analyze all landed Wave 6D, 6B, 6A, Dual-Family Meta, and Sleep-Code v4 JSONs."""
    rdir = Path(results_dir)
    fact_files = sorted(rdir.glob("zerobuf_factorial*.json")) if rdir.is_dir() else []
    mquake_files = (
        sorted(p for p in rdir.glob("mquake*.json") if not p.name.startswith("mquake_blocks"))
        if rdir.is_dir()
        else []
    )
    donor_files = sorted(rdir.glob("cross_epoch_donor*.json")) if rdir.is_dir() else []
    v4_files = (
        sorted(
            set(rdir.glob("sleep_code_v4*.json")) | set(rdir.glob("repo_sleep_v4*.json")),
            key=lambda p: p.name,
        )
        if rdir.is_dir()
        else []
    )

    # Group Wave 6D by (model, n_total) so multi-seed runs auto-aggregate into 2x2 ANOVA!
    w6d_groups: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for fp in fact_files:
        data = json.loads(fp.read_text(encoding="utf-8"))
        grp = f"{data.get('model', 'unknown')}__n{data.get('n_total', 'x')}"
        w6d_groups.setdefault(grp, []).append((f"results/{fp.name}", data))

    wave6d_runs = {
        grp: analyze_wave6d_factorial([d for _, d in items], [s for s, _ in items])
        for grp, items in w6d_groups.items()
    }
    mquake_payloads = {
        fp.stem: (f"results/{fp.name}", json.loads(fp.read_text(encoding="utf-8")))
        for fp in mquake_files
    }
    donor_payloads = {
        fp.stem: (f"results/{fp.name}", json.loads(fp.read_text(encoding="utf-8")))
        for fp in donor_files
    }
    wave6b_runs = {
        stem: analyze_wave6b_mquake(data, src)
        for stem, (src, data) in mquake_payloads.items()
    }
    wave6a_runs = {
        stem: analyze_wave6a_donor(data, src)
        for stem, (src, data) in donor_payloads.items()
    }
    sleep_code_v4_runs = {
        fp.stem: analyze_sleep_code_v4(json.loads(fp.read_text(encoding="utf-8")), f"results/{fp.name}")
        for fp in v4_files
    }
    wave6b_dual_meta = analyze_wave6b_dual_family_meta(mquake_payloads)
    wave6a_dual_meta = analyze_wave6a_dual_family_meta(donor_payloads)

    return {
        "version": "wave6_analysis_v1",
        "model": "wonm_v2_wave6_unified_statistical_analysis",
        "wave6d_zerobuf_factorial": {
            "status": "complete" if any(v.get("status") == "complete" for v in wave6d_runs.values()) else "pending",
            "groups": wave6d_runs,
        },
        "wave6b_mquake_real_rem": {
            "status": (
                "complete"
                if any(v.get("status") == "complete" for v in wave6b_runs.values())
                else ("dev_pilot" if wave6b_runs else "pending")
            ),
            "runs": wave6b_runs,
        },
        "wave6b_dual_family_meta": wave6b_dual_meta,
        "wave6a_cross_epoch_donor": {
            "status": (
                "complete"
                if any(v.get("status") == "complete" for v in wave6a_runs.values())
                else ("in_progress" if wave6a_runs else "pending")
            ),
            "runs": wave6a_runs,
        },
        "wave6a_dual_family_meta": wave6a_dual_meta,
        "sleep_code_v4": {
            "status": (
                "complete"
                if any(v.get("status") == "complete" for v in sleep_code_v4_runs.values())
                else ("partial" if sleep_code_v4_runs else "pending")
            ),
            "runs": sleep_code_v4_runs,
        },
    }


# ---------------------------------------------------------------------------
# Fast CPU Self-Test (--self-test, 5/5)
# ---------------------------------------------------------------------------
def _make_synthetic_wave6d(seed: int, noise: float) -> dict[str, Any]:
    # Strong ortho main effect (+12 pp NEW, -0.012 KL) + positive synergy interaction (+6 pp NEW)
    base_cells = {
        "naive_unproj": (48.0, 74.0, 44.0, 15.1, 0.0240),
        "naive_ortho": (54.0, 82.0, 45.0, 14.9, 0.0140),
        "contrastive_unproj": (50.0, 75.0, 44.5, 15.05, 0.0235),
        "contrastive_ortho": (64.0, 85.0, 46.5, 14.8, 0.0125),
    }
    trajs: dict[str, Any] = {}
    for arm, (nf, kf, mm, ppl, kl) in base_cells.items():
        trajs[arm] = {
            "stored_prompt_bytes": 0,
            "eff_sleep_lr": 0.00015,
            "points": [
                {
                    "n_seen": 300,
                    "stored_prompt_bytes": 0,
                    "new_f1": nf + noise * 0.5,
                    "new_em": nf - 2.0 + noise * 0.5,
                    "cycle_f1s": {"cycle1_f1": nf + noise * 0.5},
                    "known_f1": kf + noise * 0.3,
                    "mmlu_acc": mm + noise * 0.2,
                    "wt_ppl": ppl,
                    "wt_kl": kl * 0.6,
                },
                {
                    "n_seen": 600,
                    "stored_prompt_bytes": 0,
                    "new_f1": nf + noise,
                    "new_em": nf - 2.0 + noise,
                    "cycle_f1s": {"cycle1_f1": nf - 4.0 + noise, "cycle2_f1": nf + 4.0 + noise},
                    "known_f1": kf + noise * 0.5,
                    "mmlu_acc": mm + noise * 0.4,
                    "wt_ppl": ppl + noise * 0.01,
                    "wt_kl": kl + noise * 0.0002,
                },
            ],
            "sleep_events": [
                {
                    "stored_prompt_bytes": 0,
                    "eff_sleep_lr": 0.00015,
                    "init_a_scale": 0.025,
                    "n_kept_dreams": 160,
                    "n_opt_steps": 200,
                    "candidate_pool_digest": f"pool_s{seed}_c1",
                    "bg_proj_energy_ratio": 0.0007 if "ortho" in arm else 0.45,
                    "mem_proj_energy_ratio": 0.0012 if "ortho" in arm else 0.30,
                }
            ],
        }
    trajs["v1_hard_c1"] = {
        "stored_prompt_bytes": 0,
        "points": [{"n_seen": 600, "stored_prompt_bytes": 0, "new_f1": 28.0, "new_em": 26.0, "known_f1": 70.0, "mmlu_acc": 43.0, "wt_ppl": 15.2, "wt_kl": 0.005}],
        "sleep_events": [],
    }
    trajs["prompted_upper"] = {
        "stored_prompt_bytes": 200000,
        "points": [{"n_seen": 600, "stored_prompt_bytes": 200000, "new_f1": 86.0, "new_em": 84.0, "known_f1": 72.0, "mmlu_acc": 46.0, "wt_ppl": 14.9, "wt_kl": 0.0300}],
        "sleep_events": [],
    }
    return {
        "version": "zerobuf_factorial_2x2_v1",
        "model": "Qwen/Qwen3-4B",
        "n_total": 1800,
        "sleep_every": 300,
        "seed": seed,
        "parity_audit": {"passed": True},
        "trajectories": trajs,
    }


def _make_synthetic_wave6b(blocks_path: Path = DEFAULT_MQUAKE_BLOCKS_PATH) -> dict[str, Any]:
    canonical_seal = "synthetic_seal_v1"
    canonical_sigs: dict[str, list[tuple[str, str]]] = {}
    if Path(blocks_path).is_file():
        canonical_seal, canonical_sigs = _load_canonical_mquake_bank_alignment(blocks_path)
    blocks: dict[str, Any] = {}
    for bi in range(8):
        bid = str(bi)
        telem_match = {
            "total_update_tokens": 1200,
            "total_gradient_steps": 60,
            "wake_steps": 24,
            "wake_supervised_tokens": 400,
            "optimizer_steps": 36,
            "supervised_tokens": 800,
            "decoded_positions": 576,
            "public_sha256": f"pub_{bi}",
        }
        blk_sig = canonical_sigs.get(bid) or [
            (f"b{bi}_e{j:02d}", "temporal" if j < 6 else "counterfactual") for j in range(12)
        ]

        def _sc(both: float, one_hop: float, loc: float, foil: float) -> dict[str, Any]:
            n_hits = int(round(12 * both))
            origins = [
                {
                    "origin": oid,
                    "stratum": st,
                    "effective_start": "2022-01" if (st == "temporal" and j < 4) else ("2020-06" if st == "temporal" else None),
                    "both": j < n_hits,
                    "mean": 1.0 if j < n_hits else 0.0,
                    "one_hop": j < int(round(12 * one_hop)),
                }
                for j, (oid, st) in enumerate(blk_sig)
            ]
            return {
                "n": 12,
                "both_para_em": both,
                "mean_para_em": min(1.0, both + 0.05),
                "one_hop_em": one_hop,
                "locality_delta": loc,
                "foil_lost_correct_rate": foil,
                "foil_false_change_rate": foil * 0.5,
                "origins": origins,
                "strata": {
                    "temporal": {"both_para_em": min(1.0, both + 0.04)},
                    "counterfactual": {"both_para_em": max(0.0, both - 0.04)},
                },
            }

        blocks[bid] = {
            "base": {"score": _sc(0.0, 0.10, 0.0, 0.0), "telemetry": telem_match},
            "wake_only": {"score": _sc(0.08, 0.78, -0.01, 0.04), "telemetry": telem_match},
            "matched_nrem": {"score": _sc(0.08 + 0.01 * (bi % 2), 0.78, -0.01, 0.04), "telemetry": telem_match},
            "rem_sleep_wonm": {"score": _sc(0.58 + 0.02 * (bi % 3), 0.77, -0.005, 0.02), "telemetry": telem_match},
            "replay_lora": {"score": _sc(0.25 + 0.01 * (bi % 2), 0.76, -0.02, 0.06), "telemetry": telem_match},
            "memit_port": {"score": _sc(0.0, 0.75, -0.03, 0.08), "telemetry": telem_match},
            "iterative_self_edit": {"score": _sc(0.33, 0.77, -0.02, 0.05), "telemetry": telem_match},
        }
    return {
        "model": "Qwen/Qwen3-4B",
        "bundle_seal": canonical_seal,
        "adjudication": "externally reviewed",
        "complete": True,
        "calibration": {"strongest_editor": "replay_lora", "complete_editor_field": True},
        "blocks": blocks,
    }


def _make_synthetic_wave6a() -> dict[str, Any]:
    k = 12
    worlds: dict[str, Any] = {}
    for wi in range(8):
        def _panel(orig_h: int, donor_h: int, valid_n: int, foil_h: int) -> dict[str, Any]:
            rows = {}
            for oi in range(k):
                rows[f"org_{oi}"] = {"original_hit": oi < orig_h, "donor_hit": oi < donor_h}
            return {
                "linked_n": k,
                "foil_n": k,
                "counts": {
                    "original_hits": orig_h,
                    "donor_hits": donor_h,
                    "linked_valid_endpoints": valid_n,
                    "linked_refusals": k - valid_n,
                    "foil_endpoint_hits": foil_h,
                },
                "rows": rows,
            }

        def _arm_run(c2_o: int, c5_o: int, c5_d: int, valid_n: int, known: float) -> dict[str, Any]:
            phases = {}
            prev = f"start_{wi}"
            for cyc in ("2", "3", "4", "5"):
                nxt = f"sha_{wi}_{cyc}"
                phases[cyc] = {
                    "wake_slots_after": 0,
                    "decode_queries": 24,
                    "decoded_positions": 288,
                    "supervised_tokens": 512,
                    "optimizer_steps": 32,
                    "native_sha256": nxt,
                    "boundary": {"input_sha256": prev, "public_data_sha256": f"pub_{wi}_{cyc}"},
                }
                prev = nxt
            return {
                "phases": phases,
                "scores": {
                    "2": {"known_f1": known, "forms": {"direct": _panel(c2_o, c5_d, valid_n, 0), "paraphrase": _panel(c2_o, c5_d, valid_n, 0)}},
                    "5": {"known_f1": known, "forms": {"direct": _panel(c5_o, c5_d, valid_n, 0), "paraphrase": _panel(c5_o, c5_d, valid_n, 0)}},
                },
            }

        worlds[str(wi)] = {
            "arms": {
                "intact_rem": _arm_run(10, 9, 0, 12, 84.5),
                "matched_nrem": _arm_run(1, 1, 0, 10, 85.0),
                "donor_swap_rem": _arm_run(0, 0, 9, 12, 84.0),
                "erased_base_rem": _arm_run(1, 1, 1, 12, 85.0),
            }
        }
    return {
        "version": "cross_epoch_donor_rem_v1",
        "model": "Qwen/Qwen3-4B",
        "arms": ["intact_rem", "matched_nrem", "donor_swap_rem", "erased_base_rem"],
        "world_ids": list(range(8)),
        "complete": True,
        "worlds": worlds,
    }


def self_test() -> int:
    print("=== WONM v2 Self-Test: Wave 6 Statistical Analyzer (6D / 6B / 6A) ===")

    # [1/5] Pure-stdlib statistical primitives & Theorem 7 Pinsker/Fano bounds
    st8 = exact_sign_test_two_sided([0.2] * 8)
    assert abs(st8["p_two_sided"] - (2.0 / 256.0)) < 1e-12
    pf8 = exact_sign_flip_perm_two_sided([0.2] * 8)
    assert abs(pf8["p_two_sided"] - (2.0 / 256.0)) < 1e-12
    hb = holm_bonferroni({"a": 0.0078125, "b": 0.03}, family_size=2)
    assert abs(hb["a"] - 0.015625) < 1e-12 and abs(hb["b"] - 0.03) < 1e-12
    assert abs(f_test_upper_tail_p(0.0, 1, 8) - 1.0) < 1e-12
    assert 0.049 < f_test_upper_tail_p(5.317655, 1, 8) < 0.051  # Exact F_{1,8}(0.95) = 5.317655
    t7_hi = theorem7_bounds(p_hit=0.75, q_valid=1.0, k=12)
    assert t7_hi["fano_tighter_than_pinsker"] is True
    assert t7_hi["fano_mi_lower_bound_nats"] > t7_hi["pinsker_mi_lower_bound_nats"] > 0.8
    t7_er = theorem7_bounds(p_hit=1.0 / 12.0, q_valid=1.0, k=12)
    assert t7_er["pinsker_mi_lower_bound_nats"] == 0.0 and t7_er["fano_mi_lower_bound_nats"] == 0.0
    print("  [PASS 1/5] Exact sign, 2^n sign-flip, Holm-Bonferroni, F-test Beta CDF, and Theorem 7 bounds verified")

    # [2/5] Wave 6D: 2x2 factorial contrasts, 3-seed ANOVA, and strict parity violation detection
    p1 = _make_synthetic_wave6d(42, 0.0)
    p2 = _make_synthetic_wave6d(123, 0.4)
    p3 = _make_synthetic_wave6d(777, -0.4)
    w6d = analyze_wave6d_factorial([p1, p2, p3], ["s42.json", "s123.json", "s777.json"])
    assert w6d["status"] == "complete" and w6d["all_parity_audits_passed"] is True
    nf_c = w6d["metrics_2x2"]["new_f1"]["contrasts"]
    assert abs(nf_c["contrastive_main_effect"]["mean"] - 6.0) < 1e-6
    assert abs(nf_c["ortho_main_effect"]["mean"] - 10.0) < 1e-6
    assert abs(nf_c["interaction_effect"]["mean"] - 8.0) < 1e-6
    assert w6d["metrics_2x2"]["new_f1"]["anova_2x2"]["df_error"] == 8
    assert w6d["metrics_2x2"]["new_f1"]["anova_2x2"]["p_ortho"] < 1e-5
    assert w6d["metrics_2x2"]["new_f1"]["anova_2x2"]["p_interaction"] < 1e-4
    # Intentional parity violation (nonzero prompt bytes) MUST fail loudly
    p_bad = _make_synthetic_wave6d(99, 0.0)
    p_bad["trajectories"]["contrastive_ortho"]["sleep_events"][0]["stored_prompt_bytes"] = 128
    bad_audit = _independent_parity_audit_wave6d(p_bad)
    assert bad_audit["passed"] is False and bad_audit["zero_prompt_bytes_all"] is False
    print("  [PASS 2/5] Wave 6D 2x2 ANOVA/interaction decomposition and fail-closed 0 B parity audit verified")

    # [3/5] Wave 6B: 8-block paired bootstrap + Holm-corrected sign tests + matched NREM parity
    w6b = analyze_wave6b_mquake(_make_synthetic_wave6b(), "synthetic_mquake_8block.json")
    assert w6b["status"] == "complete" and w6b["n_blocks"] == 8
    assert w6b["matched_sleep_parity"]["passed"] is True
    assert w6b["primary_criteria_met"] is True
    assert abs(w6b["primary_paired_tests_holm"]["matched_nrem"]["holm_p"] - 0.015625) < 1e-12
    assert abs(w6b["primary_paired_tests_holm"]["replay_lora"]["holm_p"] - 0.015625) < 1e-12
    assert "A_full_sealed_set" in w6b["transparent_three_strata"]
    assert "B_wikidata_verified_clean_subset" in w6b["transparent_three_strata"]
    assert "C_temporal_date_split_apr2021" in w6b["transparent_three_strata"]
    print("  [PASS 3/5] Wave 6B 8-block paired bootstrap, 3-stratum report, Holm sign tests, and NREM parity verified")

    # [4/5] Wave 6A: 8-world paired donor flip, C2->C5 survival, Theorem 7 MI bounds, and SHA-256 chain audit
    w6a = analyze_wave6a_donor(_make_synthetic_wave6a(), "synthetic_donor_8world.json")
    assert w6a["status"] == "complete" and w6a["n_completed_worlds"] == 8
    assert w6a["handoff_and_budget_parity"]["passed"] is True
    df_dir = w6a["paired_world_tests"]["donor_swap_flip_cycle5"]["direct"]
    assert df_dir["worlds_passing_25pp_threshold"] == 8
    assert abs(df_dir["sign_test"]["p_two_sided"] - (2.0 / 256.0)) < 1e-12
    surv_dir = w6a["paired_world_tests"]["intact_c2_to_c5_survival"]["direct"]
    assert surv_dir["pooled_survival_pct"] == 90.0 and surv_dir["worlds_passing_80pct_threshold"] == 8
    assert w6a["paired_world_tests"]["erased_channel_null_cycle5_direct"]["passes_prespecified_1_over_k_plus_5pp"] is True
    assert w6a["theorem7_by_arm"]["donor_swap_rem"]["cycle5"]["direct"]["theorem7_donor_key"]["fano_mi_lower_bound_bits"] > 1.5
    ct6a = w6a["paired_8world_causal_table"]
    assert ct6a["arms"]["donor_swap_rem"]["cycle5_direct_donor_minus_original_pp"] == 75.0
    assert ct6a["arms"]["intact_rem"]["c2_to_c5_same_hit_retention_direct"]["retention_pct"] == 90.0
    assert abs(ct6a["theorem7_chance_floor_1_over_k"] - (1.0 / 12.0)) < 1e-6
    psw6a = w6a["paired_same_origin_switches"]
    assert psw6a["cycle2"]["direct"]["n_worlds"] == 8 and psw6a["cycle2"]["direct"]["total_reverse_flips"] == 0
    assert psw6a["cycle5"]["direct"]["total_sham_orig_to_transplant_donor"] > 0
    assert psw6a["c2_intersect_c5_per_world"]["direct"]["pooled_paired_switch_c2_intersect_c5"] > 0
    print("  [PASS 4/5] Wave 6A 8-world causal table, paired same-origin switches, C2&C5 survival, Theorem 7 MI bounds, and SHA-256 verified")

    # [5/5] Dual-family joint 8-block / world meta + 24-repo Sleep-Code v4 + live workspace scan
    w6b_p1 = _make_synthetic_wave6b()
    w6b_p2 = _make_synthetic_wave6b()
    w6b_p2["model"] = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
    meta6b = analyze_wave6b_dual_family_meta(
        {
            "mquake_qwen3_4b_8blocks_v11": ("results/mquake_qwen3_4b_8blocks_v11.json", w6b_p1),
            "mquake_smollm2_1p7b_8blocks_v11": ("results/mquake_smollm2_1p7b_8blocks_v11.json", w6b_p2),
        }
    )
    assert meta6b["status"] == "complete"
    assert meta6b["n_shared_blocks"] == 8
    assert meta6b["n_distinct_edits"] == 96
    assert meta6b["n_model_by_edit_observations"] == 192
    assert meta6b["n_model_by_paraphrase_observations"] == 384
    j_nrem = meta6b["joint_8block_paired_tests_5comp_holm"]["matched_nrem"]["both_para_em"]
    assert len(j_nrem["paired_block_cluster_differences"]) == 8
    assert abs(j_nrem["sign_test"]["p_two_sided"] - (2.0 / 256.0)) < 1e-12
    assert set(j_nrem["per_model"].keys()) == {"HuggingFaceTB/SmolLM2-1.7B-Instruct", "Qwen/Qwen3-4B"}

    w6a_p1 = _make_synthetic_wave6a()
    w6a_p2 = _make_synthetic_wave6a()
    w6a_p2["model"] = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
    meta6a = analyze_wave6a_dual_family_meta(
        {
            "cross_epoch_donor_qwen3_4b_v13": ("results/cross_epoch_donor_qwen3_4b_v13.json", w6a_p1),
            "cross_epoch_donor_smollm2_1_7b_v13": ("results/cross_epoch_donor_smollm2_1_7b_v13.json", w6a_p2),
        }
    )
    assert meta6a["status"] == "complete" and meta6a["mode"] == "full_dual_family_16worlds" and meta6a["n_worlds_pooled"] == 16
    assert abs(meta6a["pooled_paired_world_tests_holm"]["donor_swap_flip_cycle5_direct"]["sign_test"]["p_two_sided"] - (2.0 / 65536.0)) < 1e-12

    live = analyze_wave6_workspace(DEFAULT_RESULTS_DIR)
    assert live["version"] == "wave6_analysis_v1"
    assert "wave6b_dual_family_meta" in live and "wave6a_dual_family_meta" in live and "sleep_code_v4" in live
    dumped = json.dumps(live, allow_nan=False)
    assert json.loads(dumped)["version"] == "wave6_analysis_v1"
    print("  [PASS 5/5] Dual-family joint 8-block / world meta, Sleep-Code v4, live auto-discovery, and JSON round-trip verified")
    print("=== SELF-TEST PASS (5/5) ===")
    return 0


def build_wave6d_report(results_dir: Path = DEFAULT_RESULTS_DIR) -> dict[str, Any]:
    """Build a standalone Wave 6D 2x2 zero-buffer factorial analysis report."""
    full = analyze_wave6_workspace(results_dir)
    w6d = full["wave6d_zerobuf_factorial"]
    models = sorted({g.get("model", "unknown") for g in w6d.get("groups", {}).values()})
    return {
        "version": "wave6d_zerobuf_factorial_analysis_v1",
        "model": models[0] if len(models) == 1 else "multi_model",
        "wave6d_zerobuf_factorial": w6d,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Wave 6 Statistical Analyzer & Parity Auditor (6D / 6B / 6A / Meta / Sleep-Code v4)")
    ap.add_argument("--self-test", action="store_true", help="Run fast stdlib CPU self-test (5/5).")
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR, help="Directory with archived results/*.json.")
    ap.add_argument(
        "--only",
        choices=("all", "wave6d", "wave6b", "wave6b_meta", "wave6a", "wave6a_meta", "sleep_code_v4", "final_meta"),
        default="all",
        help="Emit either the unified Wave 6 report, a single pillar, dual-family meta-analysis, or Sleep-Code v4.",
    )
    ap.add_argument("--out", type=Path, default=None, help="Optional output path to write analysis JSON.")
    ap.add_argument("--json", action="store_true", help="Print machine-readable JSON report to stdout.")
    args = ap.parse_args(argv)

    if args.self_test:
        return self_test()

    if args.only == "wave6d":
        report = build_wave6d_report(args.results_dir)
    else:
        full = analyze_wave6_workspace(args.results_dir)
        if args.only == "wave6b":
            report = {
                "version": "wave6b_mquake_analysis_v1",
                "wave6b_mquake_real_rem": full["wave6b_mquake_real_rem"],
                "wave6b_dual_family_meta": full["wave6b_dual_family_meta"],
            }
        elif args.only == "wave6b_meta":
            report = {"version": "wave6b_dual_family_meta_v1", "wave6b_dual_family_meta": full["wave6b_dual_family_meta"]}
        elif args.only == "wave6a":
            report = {
                "version": "wave6a_donor_analysis_v1",
                "wave6a_cross_epoch_donor": full["wave6a_cross_epoch_donor"],
                "wave6a_dual_family_meta": full["wave6a_dual_family_meta"],
            }
        elif args.only == "wave6a_meta":
            report = {"version": "wave6a_dual_family_meta_v1", "wave6a_dual_family_meta": full["wave6a_dual_family_meta"]}
        elif args.only == "sleep_code_v4":
            report = {"version": "sleep_code_v4_analysis_v1", "sleep_code_v4": full["sleep_code_v4"]}
        elif args.only == "final_meta":
            report = {
                "version": "wave6_final_meta_v1",
                "wave6b_dual_family_meta": full["wave6b_dual_family_meta"],
                "wave6a_dual_family_meta": full["wave6a_dual_family_meta"],
                "sleep_code_v4": full["sleep_code_v4"],
            }
        else:
            report = full
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    elif args.only == "wave6d":
        w6d = report["wave6d_zerobuf_factorial"]
        print(f"Wave 6D status: {w6d['status']} ({len(w6d['groups'])} groups)")
    elif args.only == "wave6b":
        runs = report["wave6b_mquake_real_rem"]["runs"]
        if not runs:
            print("Wave 6B status: pending (0 runs)")
        for run in runs.values():
            print(format_wave6b_three_strata_table(run))
        print(format_wave6b_dual_family_meta_table(report["wave6b_dual_family_meta"]))
    elif args.only == "wave6b_meta":
        print(format_wave6b_dual_family_meta_table(report["wave6b_dual_family_meta"]))
    elif args.only == "wave6a":
        runs = report["wave6a_cross_epoch_donor"]["runs"]
        if not runs:
            print("Wave 6A status: pending (0 runs)")
        for run in runs.values():
            print(format_wave6a_causal_table(run))
        print(format_wave6a_dual_family_meta_table(report["wave6a_dual_family_meta"]))
    elif args.only == "wave6a_meta":
        print(format_wave6a_dual_family_meta_table(report["wave6a_dual_family_meta"]))
    elif args.only == "sleep_code_v4":
        runs = report["sleep_code_v4"]["runs"]
        if not runs:
            print(format_sleep_code_v4_table({"status": "pending", "source": "results/sleep_code_v4_qwen3_4b_24repos.json"}))
        for run in runs.values():
            print(format_sleep_code_v4_table(run))
    elif args.only == "final_meta":
        print(format_wave6b_dual_family_meta_table(report["wave6b_dual_family_meta"]))
        print(format_wave6a_dual_family_meta_table(report["wave6a_dual_family_meta"]))
        runs_v4 = report["sleep_code_v4"]["runs"]
        if not runs_v4:
            print(format_sleep_code_v4_table({"status": "pending", "source": "results/sleep_code_v4_qwen3_4b_24repos.json"}))
        for run in runs_v4.values():
            print(format_sleep_code_v4_table(run))
    elif args.only == "all":
        print(
            f"Wave 6 status: 6D={report['wave6d_zerobuf_factorial']['status']} "
            f"({len(report['wave6d_zerobuf_factorial']['groups'])} groups), "
            f"6B={report['wave6b_mquake_real_rem']['status']} "
            f"({len(report['wave6b_mquake_real_rem']['runs'])} runs, meta={report['wave6b_dual_family_meta']['status']}), "
            f"6A={report['wave6a_cross_epoch_donor']['status']} "
            f"({len(report['wave6a_cross_epoch_donor']['runs'])} runs, meta={report['wave6a_dual_family_meta']['status']}), "
            f"v4={report['sleep_code_v4']['status']} ({len(report['sleep_code_v4']['runs'])} runs)"
        )
        for run in report["wave6b_mquake_real_rem"]["runs"].values():
            print(format_wave6b_three_strata_table(run))
        print(format_wave6b_dual_family_meta_table(report["wave6b_dual_family_meta"]))
        for run in report["wave6a_cross_epoch_donor"]["runs"].values():
            if run.get("paired_8world_causal_table"):
                print(format_wave6a_causal_table(run))
        print(format_wave6a_dual_family_meta_table(report["wave6a_dual_family_meta"]))
        for run in report["sleep_code_v4"]["runs"].values():
            print(format_sleep_code_v4_table(run))
    else:
        print(f"Wave 6 ({args.only}) wrote report cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
