#!/usr/bin/env python3
"""
Wave 6 Publication Figure Builders (WONM v2).

Clean, JSON-driven publication-grade figure generators matching the visual style
and typography of `plot_v2_figures.py`:
  1. `fig_cross_epoch_donor_swap.{png,pdf}` — Wave 6A: Cross-epoch lifelong loop
     with donor-weight causal swap (8 worlds x 12 origins, Cycles 2 -> 5,
     Theorem 7 1/K chance floor, >= 80% Cycle-2 -> Cycle-5 same-hit survival,
     and >= +25 pp donor-keyed vs. original-keyed causal switch).
  2. `fig_mquake_real_rem.{png,pdf}` — Wave 6B: Blind propagation of real-world
     factual edits on MQuAKE-Remastered (8 disjoint blocks x 12 edits: 6 temporal
     + 6 counterfactual, all-origin both-paraphrase EM, >= +15 pp vs. matched
     NREM, >= +10 pp vs. strongest eligible weight editor, 1-hop efficacy,
     unrelated locality <= 2 pp drop from base, block-resampled 95% CI, and
     Holm-adjusted exact sign tests).

  3. `fig_sleepcode_v4.{png,pdf}` — Powered Sleep-Code v4: 24 disjoint multi-file
     repositories / 48 frozen unseen pytest tasks comparing Base, Wake-Only,
     equal-budget AST-gated Matched NREM, and Ortho REM-WONM v4 with
     repo-clustered paired sign tests, 95% bootstrap CIs, HumanEval-40
     retention, and WikiText KL stability.

Usage:
  # Fast self-test rendering single- & dual-family mock figures to /tmp/wave6_fig_selftest
  python3 plot_wave6_figures.py --self-test

  # Single-family 8-block MQuAKE centerpiece
  python3 plot_wave6_figures.py \
      --mquake results/mquake_smollm2_1p7b_8blocks_v11.json \
      --out-dir figures

  # Powered Sleep-Code v4 (24 repos / 48 frozen tasks)
  python3 plot_wave6_figures.py \
      --sleep-code-v4 results/repo_sleep_v4_qwen3_4b_24repos.json \
      --out-dir figures

  # Dual-family MQuAKE (SmolLM2-1.7B + Qwen3-4B: 96 distinct edits in 8 shared blocks = 192 model-by-edit obs.) + Cross-Epoch
  python3 plot_wave6_figures.py \
      --mquake results/mquake_smollm2_1p7b_8blocks_v11.json \
      --qwen-json results/mquake_qwen3_4b_8blocks_v11.json \
      --cross-epoch results/cross_epoch_donor_smollm2_1_7b_8worlds.json \
      --cross-epoch-qwen results/cross_epoch_donor_qwen3_4b_8worlds.json \
      --out-dir figures
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any, Optional, Sequence


# ---------------------------------------------------------------------------
# Global publication typography & palette (matched to plot_v2_figures.py)
# ---------------------------------------------------------------------------
_WAVE6_RC_PARAMS: dict[str, Any] = {
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.labelweight": "bold",
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "figure.titlesize": 12.2,
    "figure.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.16,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}

_PLT_CACHE: Any = None
_NP_CACHE: Any = None


def _require_np() -> Any:
    """Lazily import numpy so bare-wheel module import needs zero optional deps."""
    global _NP_CACHE
    if _NP_CACHE is not None:
        return _NP_CACHE
    try:
        import numpy as np_mod  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "numpy is required to render Wave 6 figures. "
            "Install it with `pip install numpy` or `pip install -e '.[dev]'`."
        ) from exc
    _NP_CACHE = np_mod
    return _NP_CACHE


def _require_plt() -> Any:
    """Lazily import matplotlib with Agg backend and publication rcParams."""
    global _PLT_CACHE
    if _PLT_CACHE is not None:
        return _PLT_CACHE
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt_mod
    except ImportError as exc:
        raise ImportError(
            "matplotlib is required to render Wave 6 figures. "
            "Install it with `pip install matplotlib` or `pip install -e '.[dev]'`."
        ) from exc
    plt_mod.rcParams.update(_WAVE6_RC_PARAMS)
    _PLT_CACHE = plt_mod
    return _PLT_CACHE

WAVE6_COLORS: dict[str, str] = {
    "intact_rem": "#0f766e",       # Primary teal
    "matched_nrem": "#d97706",     # Amber
    "donor_swap": "#7c3aed",       # Royal violet
    "donor_orig": "#dc2626",       # Crimson (original-keyed contrast)
    "erased_base": "#64748b",      # Neutral slate
    "replay_lora": "#2563eb",      # Cobalt blue
    "memit": "#0284c7",            # Sky blue
    "chainedit": "#7c3aed",        # Violet
    "wake_only": "#475569",        # Dark slate
    "base": "#94a3b8",             # Light slate
    "temporal": "#0f766e",         # Deep teal
    "counterfactual": "#14b8a6",   # Bright teal
    "efficacy": "#2563eb",         # Cobalt
    "locality": "#16a34a",         # Emerald
    "threshold_green": "#15803d",
    "threshold_red": "#b91c1c",
    "threshold_purple": "#6d28d9",
    "grid": "#e2e8f0",
}


# ---------------------------------------------------------------------------
# Statistical & File Helpers
# ---------------------------------------------------------------------------
def save_fig(fig: Any, out_dir: Path, stem: str) -> tuple[Path, Path]:
    plt = _require_plt()
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    pdf_path = out_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"  [saved] {png_path} + {pdf_path.name}")
    return png_path, pdf_path


def mean_sd(vals: Sequence[float]) -> tuple[float, float]:
    xs = [float(v) for v in vals]
    n = len(xs)
    if n == 0:
        return 0.0, 0.0
    m = sum(xs) / float(n)
    if n == 1:
        return m, 0.0
    var = sum((v - m) ** 2 for v in xs) / float(n - 1)
    return m, math.sqrt(max(0.0, var))


def exact_two_sided_sign_test_p(diffs: Sequence[float], tol: float = 1e-12) -> tuple[int, int, float]:
    """Exact two-sided binomial sign test over non-zero paired differences."""
    xs = [float(v) for v in diffs]
    pos = sum(1 for v in xs if v > tol)
    neg = sum(1 for v in xs if v < -tol)
    n_nz = pos + neg
    if n_nz == 0:
        return 0, 0, 1.0
    k = min(pos, neg)
    tail = sum(math.comb(n_nz, i) for i in range(k + 1)) / float(2 ** n_nz)
    return pos, n_nz, min(1.0, 2.0 * tail)


def holm_bonferroni(p_vals: list[float]) -> list[float]:
    m = len(p_vals)
    order = sorted(range(m), key=lambda i: p_vals[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p_vals[idx] * float(m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def block_bootstrap_ci(
    diffs: Sequence[float],
    n_boot: int = 5000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Nonparametric whole-block/world bootstrap mean and (1 - alpha) percentile CI."""
    xs = [float(v) for v in diffs]
    n = len(xs)
    if n == 0:
        return 0.0, 0.0, 0.0
    mean_val = sum(xs) / float(n)
    if n == 1:
        return mean_val, mean_val, mean_val
    try:
        np = _require_np()
        arr = np.asarray(xs, dtype=float)
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
        boot_means = arr[idx].mean(axis=1)
        lo = float(np.quantile(boot_means, alpha / 2.0))
        hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
        return mean_val, lo, hi
    except ImportError:
        rng_py = random.Random(seed)
        boot = sorted(sum(xs[rng_py.randrange(n)] for _ in range(n)) / float(n) for _ in range(n_boot))
        lo = boot[int((alpha / 2.0) * (n_boot - 1))]
        hi = boot[int((1.0 - alpha / 2.0) * (n_boot - 1))]
        return mean_val, lo, hi


def _first_present(d: dict[str, Any], keys: tuple[str, ...], default: Any = None) -> Any:
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def _fmt_p(p: float) -> str:
    if p < 1e-4:
        return f"{p:.1e}"
    return f"{p:.4f}"


def _short_model_name(model: str) -> str:
    """Compact display label for figure titles and dual-family panel headers."""
    name = str(model).split("/")[-1]
    if name.endswith("-Instruct"):
        name = name[: -len("-Instruct")]
    return name


def _overlay_dots(
    ax: Any,
    x_center: float,
    vals: list[float],
    color: str = "#0f172a",
    spread: float = 0.08,
    size: float = 16.0,
    alpha: float = 0.72,
) -> None:
    if not vals:
        return
    np = _require_np()
    n = len(vals)
    offsets = np.linspace(-spread, spread, n) if n > 1 else np.array([0.0])
    # Deterministic interleaved jitter so sorted points don't form a slanted line
    perm = [(i * 3) % n for i in range(n)]
    xs = [x_center + float(offsets[p]) for p in perm]
    ax.scatter(xs, vals, s=size, color=color, edgecolors="white", linewidths=0.5, alpha=alpha, zorder=5)


# ---------------------------------------------------------------------------
# Wave 6A: Cross-Epoch Donor-Weight Swap Schema Normalizer & Plotter
# ---------------------------------------------------------------------------
def _compute_same_origin_survival(arm_blob: dict[str, Any], hit_key: str, form: str = "direct") -> tuple[Optional[float], int, int]:
    """Compute exact C2 -> C5 same-origin hit survival (%) and counts (surv_n, c2_n).
    Requires complete paired linked origin sets across Cycle 2 and Cycle 5; returns None when unavailable, incomplete, or 0/0."""
    scores = arm_blob.get("scores") or {}
    c2_rows = ((scores.get("2") or {}).get("forms") or {}).get(form, {}).get("rows") or {}
    c5_rows = ((scores.get("5") or {}).get("forms") or {}).get(form, {}).get("rows") or {}
    if not isinstance(c2_rows, dict) or not isinstance(c5_rows, dict) or not c2_rows or not c5_rows:
        return None, 0, 0
    c2_linked = {orig for orig, r in c2_rows.items() if isinstance(r, dict) and hit_key in r}
    c5_linked = {orig for orig, r in c5_rows.items() if isinstance(r, dict) and hit_key in r}
    if not c2_linked or not c5_linked or c2_linked != c5_linked:
        return None, 0, 0
    c2_hits = {orig for orig in c2_linked if c2_rows[orig].get(hit_key)}
    if not c2_hits:
        return None, 0, 0
    c5_hits = {orig for orig in c5_linked if c5_rows[orig].get(hit_key)}
    surv = len(c2_hits & c5_hits)
    return 100.0 * surv / float(len(c2_hits)), surv, len(c2_hits)


def _extract_form_pcts(form_blob: Any, default_k: int) -> tuple[float, float, float, float, int]:
    """Extract (original_em_pct, donor_em_pct, foil_endpoint_pct, valid_endpoint_pct, linked_n) with NaN for absent forms/metrics."""
    nan = float("nan")
    if not isinstance(form_blob, dict) or not form_blob:
        return nan, nan, nan, nan, 0
    rows = form_blob.get("rows") if isinstance(form_blob.get("rows"), dict) else {}
    linked_rows = [r for r in rows.values() if isinstance(r, dict) and "original_hit" in r]
    foil_rows = [r for r in rows.values() if isinstance(r, dict) and "foil_endpoint_hit" in r]
    k_n = int(form_blob.get("linked_n") or len(linked_rows) or (default_k if any(k in form_blob for k in ("original_em_pct", "donor_em_pct")) else 0))
    f_n = int(form_blob.get("foil_n") or len(foil_rows) or (k_n if "foil_endpoint_pct" in form_blob else 0))

    orig_pct = form_blob.get("original_em_pct")
    if orig_pct is None and linked_rows and k_n > 0:
        orig_pct = 100.0 * sum(1 for r in linked_rows if r.get("original_hit")) / float(k_n)

    donor_pct = form_blob.get("donor_em_pct")
    if donor_pct is None and linked_rows and k_n > 0:
        donor_pct = 100.0 * sum(1 for r in linked_rows if r.get("donor_hit")) / float(k_n)

    foil_pct = form_blob.get("foil_endpoint_pct")
    if foil_pct is None and foil_rows and f_n > 0:
        foil_pct = 100.0 * sum(1 for r in foil_rows if r.get("foil_endpoint_hit")) / float(f_n)

    valid_pct = nan
    if linked_rows and k_n > 0:
        valid_pct = 100.0 * sum(1 for r in linked_rows if r.get("valid_endpoint")) / float(k_n)
    elif form_blob.get("linked_valid_endpoints") is not None and k_n > 0:
        valid_pct = 100.0 * float(form_blob["linked_valid_endpoints"]) / float(k_n)
    elif form_blob.get("erased_null_expected_hits_given_predictions") is not None:
        valid_pct = 100.0 * float(form_blob["erased_null_expected_hits_given_predictions"])

    return (
        float(orig_pct) if orig_pct is not None else nan,
        float(donor_pct) if donor_pct is not None else nan,
        float(foil_pct) if foil_pct is not None else nan,
        float(valid_pct),
        k_n,
    )


def normalize_cross_epoch_data(raw: dict[str, Any]) -> dict[str, Any]:
    """
    Normalize Wave 6A JSON into a uniform dict with `worlds` list and metadata.
    Supports BOTH:
      - Exact serialized schema of `cross_epoch_donor_rem.py` v1.2/v1.3 (`worlds[wid]["arms"][arm]["scores"]["2"/"5"]["forms"]["direct"/"paraphrase"]`
        with 24-row `rows` dict carrying `original_hit`, `donor_hit`, `valid_endpoint`, `foil_endpoint_hit`,
        plus `known_f1`, `mmlu`, `wt_kl`, `wt_ppl`, and `criteria`).
      - Flat per-world list schema (legacy mock/summary format).
    """
    model = str(raw.get("model", "Qwen/Qwen3-4B")).split("/")[-1]
    k_origins = int(_first_present(raw, ("k_origins", "n_origins", "K"), 12))
    worlds_raw = _first_present(raw, ("worlds", "per_world"), None)
    if not worlds_raw:
        raise ValueError("Wave 6A JSON must contain a non-empty 'worlds' (or 'per_world') container.")

    if isinstance(worlds_raw, dict):
        world_items = sorted(worlds_raw.items(), key=lambda kv: int(kv[0]) if str(kv[0]).isdigit() else str(kv[0]))
    elif isinstance(worlds_raw, list):
        world_items = [(str(_first_present(w, ("world_id", "id", "name"), wi)), w) for wi, w in enumerate(worlds_raw)]
    else:
        raise ValueError("Unsupported 'worlds' container type in Wave 6A JSON.")

    arm_aliases = {
        "intact_rem": ("intact_rem", "rem_intact", "intact"),
        "matched_nrem": ("matched_nrem", "nrem", "nrem_matched"),
        "donor_swap": ("donor_swap_rem", "donor_swap", "rem_donor_swap", "donor"),
        "erased_base": ("erased_base_rem", "erased_base", "rem_erased", "erased"),
        "replay_lora": ("replay_lora", "lora_replay"),
    }

    present_arms: set[str] = set()
    worlds: list[dict[str, Any]] = []
    for wi, (wid_key, w) in enumerate(world_items):
        arms_src = _first_present(w, ("arms", "methods", "results"), w)
        norm_arms: dict[str, dict[str, float]] = {}
        for canon, aliases in arm_aliases.items():
            a_raw = _first_present(arms_src, aliases, None)
            if not isinstance(a_raw, dict) or not a_raw:
                norm_arms[canon] = {
                    "arm_available": 0.0,
                    "c2_direct_em": float("nan"),
                    "c2_para_em": float("nan"),
                    "c5_direct_em": float("nan"),
                    "c5_para_em": float("nan"),
                    "c2_donor_em": float("nan"),
                    "c2_orig_em": float("nan"),
                    "c5_donor_em": float("nan"),
                    "c5_orig_em": float("nan"),
                    "c5_valid_endpoint_pct": float("nan"),
                    "survival_pct": float("nan"),
                    "survival_valid": 0.0,
                    "survival_num": 0.0,
                    "survival_den": 0.0,
                    "known_150_f1": float("nan"),
                    "mmlu": float("nan"),
                    "wt_kl": float("nan"),
                    "foil_false_accept": float("nan"),
                }
                continue
            present_arms.add(canon)
            if "scores" in a_raw and isinstance(a_raw["scores"], dict):
                # Exact live serialized schema from cross_epoch_donor_rem.py v1.2/v1.3
                sc2 = a_raw["scores"].get("2")
                sc5 = a_raw["scores"].get("5")
                has_c2 = isinstance(sc2, dict) and bool(sc2)
                has_c5 = isinstance(sc5, dict) and bool(sc5)
                sc2_d = sc2 if has_c2 else {}
                sc5_d = sc5 if has_c5 else {}
                f2d = (sc2_d.get("forms") or {}).get("direct") or {}
                f2p = (sc2_d.get("forms") or {}).get("paraphrase") or {}
                f5d = (sc5_d.get("forms") or {}).get("direct") or {}
                f5p = (sc5_d.get("forms") or {}).get("paraphrase") or {}

                c2d_o, c2d_d, _c2d_f, _c2d_v, k2 = _extract_form_pcts(f2d, k_origins) if (has_c2 and f2d) else (float("nan"), float("nan"), float("nan"), float("nan"), 0)
                c2p_o, c2p_d, _c2p_f, _c2p_v, _ = _extract_form_pcts(f2p, k2 or k_origins) if (has_c2 and f2p) else (float("nan"), float("nan"), float("nan"), float("nan"), 0)
                c5d_o, c5d_d, c5d_f, c5d_v, k5 = _extract_form_pcts(f5d, k2 or k_origins) if (has_c5 and f5d) else (float("nan"), float("nan"), float("nan"), float("nan"), 0)
                c5p_o, c5p_d, _c5p_f, _c5p_v, _ = _extract_form_pcts(f5p, k5 or k2 or k_origins) if (has_c5 and f5p) else (float("nan"), float("nan"), float("nan"), float("nan"), 0)
                if k5 > 0:
                    k_origins = k5
                elif k2 > 0:
                    k_origins = k2

                is_donor = canon == "donor_swap"
                hit_key = "donor_hit" if is_donor else "original_hit"
                surv_pct_opt, surv_n, c2_n = _compute_same_origin_survival(a_raw, hit_key, form="direct")
                surv_valid = surv_pct_opt is not None and c2_n > 0
                c5_kn = sc5_d.get("known_f1") if has_c5 else None
                c5_mm = sc5_d.get("mmlu") if has_c5 else None
                c5_kl = sc5_d.get("wt_kl") if has_c5 else None
                norm_arms[canon] = {
                    "arm_available": 1.0,
                    "c2_direct_em": c2d_d if is_donor else c2d_o,
                    "c2_para_em": c2p_d if is_donor else c2p_o,
                    "c5_direct_em": c5d_d if is_donor else c5d_o,
                    "c5_para_em": c5p_d if is_donor else c5p_o,
                    "c2_donor_em": c2d_d,
                    "c2_orig_em": c2d_o,
                    "c5_donor_em": c5d_d,
                    "c5_orig_em": c5d_o,
                    "c5_valid_endpoint_pct": c5d_v,
                    "survival_pct": float(surv_pct_opt) if surv_valid else float("nan"),
                    "survival_valid": 1.0 if surv_valid else 0.0,
                    "survival_num": float(surv_n),
                    "survival_den": float(c2_n),
                    "known_150_f1": float(c5_kn) if c5_kn is not None else float("nan"),
                    "mmlu": float(c5_mm) if c5_mm is not None else float("nan"),
                    "wt_kl": float(c5_kl) if c5_kl is not None else float("nan"),
                    "foil_false_accept": c5d_f,
                }
            else:
                surv_raw = _first_present(a_raw, ("survival_pct", "same_hit_survival_pct", "c2_to_c5_survival_pct"), None)
                surv_den_raw = _first_present(a_raw, ("survival_den",), None)
                surv_valid = (surv_raw is not None) and (surv_den_raw is None or float(surv_den_raw) > 0.0)
                norm_arms[canon] = {
                    "arm_available": 1.0,
                    "c2_direct_em": float(_first_present(a_raw, ("c2_direct_em", "cycle2_direct_em", "c2_em"), 0.0)),
                    "c2_para_em": float(_first_present(a_raw, ("c2_para_em", "cycle2_paraphrase_em"), 0.0)),
                    "c5_direct_em": float(_first_present(a_raw, ("c5_direct_em", "cycle5_direct_em", "c5_em"), 0.0)),
                    "c5_para_em": float(_first_present(a_raw, ("c5_para_em", "cycle5_paraphrase_em"), 0.0)),
                    "c2_donor_em": float(_first_present(a_raw, ("c2_donor_em", "c2_donor_keyed_em"), 0.0)),
                    "c2_orig_em": float(_first_present(a_raw, ("c2_orig_em", "c2_original_keyed_em"), 0.0)),
                    "c5_donor_em": float(_first_present(a_raw, ("c5_donor_em", "c5_donor_keyed_em"), 0.0)),
                    "c5_orig_em": float(_first_present(a_raw, ("c5_orig_em", "c5_original_keyed_em"), 0.0)),
                    "c5_valid_endpoint_pct": float(_first_present(a_raw, ("c5_valid_endpoint_pct",), 0.0)),
                    "survival_pct": float(surv_raw) if surv_valid else float("nan"),
                    "survival_valid": 1.0 if surv_valid else 0.0,
                    "survival_num": float(_first_present(a_raw, ("survival_num",), 0.0)),
                    "survival_den": float(surv_den_raw or 0.0),
                    "known_150_f1": float(_first_present(a_raw, ("known_150_f1", "c5_known_f1", "known_f1"), 0.0)),
                    "mmlu": float(_first_present(a_raw, ("mmlu", "c5_mmlu"), 0.0)),
                    "wt_kl": float(_first_present(a_raw, ("wt_kl", "c5_wt_kl"), 0.0)),
                    "foil_false_accept": float(_first_present(a_raw, ("foil_false_accept", "foil_fa_pct"), 0.0)),
                }
        # Compute paired arm-switch (intact original hit -> donor swap donor hit) at C2 and C5
        paired_flip_c2 = None
        paired_flip_c5 = None
        intact_raw = _first_present(arms_src, arm_aliases["intact_rem"], None)
        donor_raw = _first_present(arms_src, arm_aliases["donor_swap"], None)
        if isinstance(intact_raw, dict) and isinstance(donor_raw, dict):
            for cyc_k, target_var in (("2", "c2"), ("5", "c5")):
                ir_r = (((intact_raw.get("scores") or {}).get(cyc_k) or {}).get("forms") or {}).get("direct", {}).get("rows")
                dr_r = (((donor_raw.get("scores") or {}).get(cyc_k) or {}).get("forms") or {}).get("direct", {}).get("rows")
                if isinstance(ir_r, dict) and isinstance(dr_r, dict) and ir_r and dr_r:
                    ir_linked = {k for k, v in ir_r.items() if isinstance(v, dict) and "original_hit" in v}
                    dr_linked = {k for k, v in dr_r.items() if isinstance(v, dict) and "donor_hit" in v}
                    if ir_linked and dr_linked and ir_linked == dr_linked:
                        cnt = sum(1 for k in ir_linked if ir_r[k].get("original_hit") and dr_r[k].get("donor_hit"))
                        if target_var == "c2":
                            paired_flip_c2 = cnt
                        else:
                            paired_flip_c5 = cnt
        lbl = f"W{int(wid_key)}" if str(wid_key).isdigit() else str(wid_key)
        worlds.append({
            "world_id": lbl,
            "paired_flip_c2_direct": paired_flip_c2,
            "paired_flip_c5_direct": paired_flip_c5,
            "arms": norm_arms,
        })

    return {
        "model": model,
        "k_origins": k_origins,
        "chance_floor_pct": 100.0 / float(max(1, k_origins)),
        "present_arms": sorted(present_arms),
        "is_mock": bool(raw.get("is_mock", False)),
        "worlds": worlds,
    }


def plot_cross_epoch_donor_swap(raw_data: dict[str, Any], out_dir: Path, stem: str = "fig_cross_epoch_donor_swap") -> tuple[Path, Path]:
    """Render 4-panel publication figure for Wave 6A Cross-Epoch Donor-Weight Swap (1-world pilot or 8-world confirmatory)."""
    data = normalize_cross_epoch_data(raw_data)
    worlds = data["worlds"]
    n_w = len(worlds)
    k_orig = data["k_origins"]
    chance = data["chance_floor_pct"]
    erased_ceiling = chance + 5.0
    present = set(data["present_arms"])
    mock_suffix = " [MOCK SELF-TEST]" if data["is_mock"] else ""

    def _vals(arm: str, key: str) -> list[float]:
        return [w["arms"][arm][key] for w in worlds if math.isfinite(w["arms"][arm][key])]

    def _surv_stats(arm: str) -> tuple[Optional[float], float, list[float], int, int]:
        """Per-world survival values, returning None when denominator is 0/0 or unavailable."""
        valid = [w["arms"][arm]["survival_pct"] for w in worlds if w["arms"][arm].get("survival_valid", 0.0) > 0.5 and math.isfinite(w["arms"][arm]["survival_pct"])]
        tot_num = int(round(sum(w["arms"][arm]["survival_num"] for w in worlds if w["arms"][arm].get("survival_valid", 0.0) > 0.5)))
        tot_den = int(round(sum(w["arms"][arm]["survival_den"] for w in worlds if w["arms"][arm].get("survival_valid", 0.0) > 0.5)))
        if valid:
            m, s = mean_sd(valid)
            return m, s, valid, tot_num, tot_den
        return None, 0.0, [], 0, 0

    np = _require_np()
    plt = _require_plt()
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.0))
    fig.subplots_adjust(wspace=0.25, hspace=0.38, top=0.90)
    world_phrase = f"{n_w} World{'s' if n_w != 1 else ''} x {k_orig} Origins"
    if n_w == 1:
        world_phrase += " [Pilot]"
    fig.suptitle(
        f"Cross-Epoch Lifelong Loop & Donor-Weight Causal Swap ({data['model']}, "
        f"{world_phrase}, Cycles 2 -> 5){mock_suffix}",
        y=0.97,
    )

    # ------------------------------------------------------------------
    # Panel A: Cycle 2 Direct, Cycle 5 Direct, Cycle 5 Paraphrase EM
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    full_arm_order = [
        ("intact_rem", "Intact\nREM", "c2_direct_em", "c5_direct_em", "c5_para_em", WAVE6_COLORS["intact_rem"]),
        ("donor_swap", "Donor Swap\n(Donor-Keyed)", "c2_donor_em", "c5_donor_em", "c5_para_em", WAVE6_COLORS["donor_swap"]),
        ("matched_nrem", "Matched\nNREM", "c2_direct_em", "c5_direct_em", "c5_para_em", WAVE6_COLORS["matched_nrem"]),
        ("replay_lora", "Replay-\nLoRA", "c2_direct_em", "c5_direct_em", "c5_para_em", WAVE6_COLORS["replay_lora"]),
        ("erased_base", "Erased\nBase", "c2_direct_em", "c5_direct_em", "c5_para_em", WAVE6_COLORS["erased_base"]),
    ]
    arm_order = [c for c in full_arm_order if c[0] in present] or full_arm_order
    x = np.arange(len(arm_order))
    w_bar = 0.25

    c2_means, c2_sds, c2_lists = [], [], []
    c5_means, c5_sds, c5_lists = [], [], []
    p5_means, p5_sds, p5_lists = [], [], []
    for key, _lbl, k_c2, k_c5, k_p5, _col in arm_order:
        v2 = _vals(key, k_c2)
        v5 = _vals(key, k_c5)
        vp = _vals(key, k_p5)
        m2, s2 = mean_sd(v2)
        m5, s5 = mean_sd(v5)
        mp, sp = mean_sd(vp)
        c2_means.append(m2); c2_sds.append(s2); c2_lists.append(v2)
        c5_means.append(m5); c5_sds.append(s5); c5_lists.append(v5)
        p5_means.append(mp); p5_sds.append(sp); p5_lists.append(vp)

    lbl_pill = {"boxstyle": "round,pad=0.06", "facecolor": "white", "edgecolor": "none", "alpha": 0.88}
    sub_styles = (
        (-w_bar, c2_means, c2_sds, c2_lists, 0.45, "#1e293b", 0.7, None, "Cycle 2 Direct EM", "#334155", 1.0),
        (0.0, c5_means, c5_sds, c5_lists, 0.95, "#0f172a", 0.9, None, "Cycle 5 Direct EM (+750 writes)", "#0f172a", 1.1),
        (w_bar, p5_means, p5_sds, p5_lists, 0.70, "#0f172a", 0.7, "///", "Cycle 5 Paraphrase EM", "#334155", 1.0),
    )
    for i, (_key, _lbl, _kc2, _kc5, _kp5, col) in enumerate(arm_order):
        for off_x, ms, sds, lsts, alp, ec, lw, ht, leg, err_c, err_lw in sub_styles:
            leg_i = leg if i == 0 else None
            if not lsts[i]:
                ax.bar(x[i] + off_x, 10.0, w_bar, color="#f1f5f9", edgecolor="#94a3b8", linewidth=0.8, linestyle="--", label=leg_i, zorder=3)
            else:
                ax.bar(
                    x[i] + off_x, ms[i], w_bar, yerr=sds[i] if len(lsts[i]) > 1 else None, capsize=3,
                    color=col, alpha=alp, edgecolor=ec, linewidth=lw, hatch=ht, label=leg_i, zorder=3,
                    error_kw={"elinewidth": err_lw, "ecolor": err_c},
                )
        if len(c5_lists[i]) > 1:
            _overlay_dots(ax, float(x[i]), c5_lists[i], color="#0f172a", spread=0.06, size=14.0)
        avail = [bool(c2_lists[i]), bool(c5_lists[i]), bool(p5_lists[i])]
        bar_tops = [
            c2_means[i] + (c2_sds[i] if len(c2_lists[i]) > 1 else 0.0) if avail[0] else 10.0,
            max(c5_means[i] + (c5_sds[i] if len(c5_lists[i]) > 1 else 0.0), max(c5_lists[i]) if len(c5_lists[i]) > 1 else 0.0) if avail[1] else 10.0,
            p5_means[i] + (p5_sds[i] if len(p5_lists[i]) > 1 else 0.0) if avail[2] else 10.0,
        ]
        bar_vals = [c2_means[i], c5_means[i], p5_means[i]]
        if not any(avail):
            ax.text(x[i], 12.0, "N/A", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#64748b", zorder=6, bbox=lbl_pill)
        elif not all(avail):
            xs_tri = (x[i] - w_bar, x[i], x[i] + w_bar)
            for bi_sub, (xb, vb, tb, av) in enumerate(zip(xs_tri, bar_vals, bar_tops, avail)):
                txt = f"{vb:.0f}" if av else "N/A"
                ly = (max(tb + 1.8, chance + 1.8) if (av and chance - 3.5 < tb < chance + 1.5 and vb >= 4.0) else tb + 1.8)
                ax.text(xb, ly, txt, ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=("#0f172a" if av else "#64748b"), zorder=6, bbox=lbl_pill)
        elif max(bar_vals) < 0.05:
            ax.text(x[i], 1.6, "0.0%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#0f172a", zorder=6, bbox=lbl_pill)
        elif max(abs(bar_vals[0] - bar_vals[1]), abs(bar_vals[2] - bar_vals[1])) > 7.0:
            xs_tri = (x[i] - w_bar, x[i], x[i] + w_bar)
            for bi_sub, (xb, vb, tb) in enumerate(zip(xs_tri, bar_vals, bar_tops)):
                ly = max(tb + 1.8, chance + 1.8) if (chance - 3.5 < tb < chance + 1.5 and vb >= 4.0) else tb + 1.8
                ax.text(
                    xb, ly, f"{vb:.0f}", ha="center", va="bottom",
                    fontsize=6.9 if bi_sub != 1 else 7.3,
                    fontweight="bold", color="#0f172a" if bi_sub == 1 else "#334155",
                    zorder=6, bbox=lbl_pill,
                )
        else:
            top_y = max(bar_tops)
            lbl_y = max(top_y + 2.4, chance + 2.0) if (chance - 3.5 < top_y < chance + 1.5 and c5_means[i] >= 4.0) else top_y + 2.4
            ax.text(x[i], lbl_y, f"{c5_means[i]:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0f172a", zorder=6, bbox=lbl_pill)

    ax.axhline(
        chance, color=WAVE6_COLORS["threshold_red"], linestyle="--", linewidth=1.15, zorder=2,
        label=f"Forced-choice 1/{k_orig} ({chance:.1f}%)",
    )

    rem_c5_m, _ = mean_sd(_vals("intact_rem", "c5_direct_em"))
    nrem_c5_m, _ = mean_sd(_vals("matched_nrem", "c5_direct_em"))
    rem_nrem_delta = rem_c5_m - nrem_c5_m
    ax.text(
        0.98, 0.96,
        f"Intact vs NREM (C5): {rem_nrem_delta:+.1f} pp\n(Criterion: >= +15.0 pp)",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.8, fontweight="bold",
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "#f0fdfa", "edgecolor": WAVE6_COLORS["intact_rem"], "alpha": 0.95},
    )
    ax.set_xticks(x)
    ax.set_xticklabels([c[1] for c in arm_order], fontsize=8.0)
    ax.set_ylabel("Whole-Answer Exact Match (%)")
    ax.set_ylim(0, 128)
    panel_a_stat = f"{n_w}-World Mean +/- SD" if n_w > 1 else "1-World Pilot"
    ax.set_title(f"A. Cycle-2 -> Cycle-5 All-Origin EM ({panel_a_stat})")
    ax.grid(axis="y", color=WAVE6_COLORS["grid"], linewidth=0.7, zorder=0)
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.1)

    # ------------------------------------------------------------------
    # Panel B: Causal Channel Switch (Donor vs Original) & Erased Bound
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    b_groups = [
        ("Donor Swap\nC2", _vals("donor_swap", "c2_donor_em"), WAVE6_COLORS["donor_swap"], "Donor-Keyed EM"),
        ("Donor Swap\nC2 (Orig)", _vals("donor_swap", "c2_orig_em"), WAVE6_COLORS["donor_orig"], "Original-Keyed EM"),
        ("Donor Swap\nC5", _vals("donor_swap", "c5_donor_em"), WAVE6_COLORS["donor_swap"], None),
        ("Donor Swap\nC5 (Orig)", _vals("donor_swap", "c5_orig_em"), WAVE6_COLORS["donor_orig"], None),
        ("Erased\nC2", _vals("erased_base", "c2_direct_em"), WAVE6_COLORS["erased_base"], "Erased Base (No E1)"),
        ("Erased\nC5", _vals("erased_base", "c5_direct_em"), WAVE6_COLORS["erased_base"], None),
    ]
    bx = np.array([0.0, 0.72, 1.80, 2.52, 3.65, 4.37])
    for i, (_lbl, vals, col, leg) in enumerate(b_groups):
        if not vals:
            ax.bar(
                bx[i], 10.0, width=0.58, color="#f1f5f9", edgecolor="#94a3b8",
                linewidth=0.9, linestyle="--", label=leg, zorder=3,
            )
            ax.text(
                bx[i], 12.2, "N/A", ha="center", va="bottom", fontsize=7.0, fontweight="bold",
                color="#64748b", zorder=6, bbox={"boxstyle": "round,pad=0.08", "facecolor": "white", "edgecolor": "none", "alpha": 0.90},
            )
            continue
        m, s = mean_sd(vals)
        ax.bar(
            bx[i], m, width=0.58, yerr=s if len(vals) > 1 else None, capsize=3.5, color=col, alpha=0.90,
            edgecolor="#0f172a", linewidth=0.85, label=leg, zorder=3,
            error_kw={"elinewidth": 1.1, "ecolor": "#0f172a"},
        )
        if len(vals) > 1:
            _overlay_dots(ax, float(bx[i]), vals, color="#0f172a", spread=0.14, size=15.0)
        top_y = max(m + (s if len(vals) > 1 else 0.0), max(vals) if vals else 0.0)
        if m < 4.0 and top_y < chance - 2.0:
            lbl_y = top_y + 1.4
        elif top_y < erased_ceiling + 3.0 and m < erased_ceiling + 2.0:
            lbl_y = max(top_y + 2.0, erased_ceiling + 1.8)
        else:
            lbl_y = top_y + 2.2
        ax.text(
            bx[i], lbl_y, f"{m:.1f}%", ha="center", va="bottom", fontsize=7.7, fontweight="bold", zorder=6,
            bbox={"boxstyle": "round,pad=0.08", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
        )

    ax.axhline(chance, color="#334155", linestyle="--", linewidth=1.1, zorder=2, label=f"Forced-choice 1/{k_orig} ({chance:.1f}%)")
    ax.axhline(erased_ceiling, color=WAVE6_COLORS["threshold_red"], linestyle=":", linewidth=1.25, zorder=2, label=f"Protocol tol. ({erased_ceiling:.1f}%)")
    ax.axvline(3.10, color="#cbd5e1", linestyle="-", linewidth=1.0, zorder=1)

    c5_sw_diffs = [w["arms"]["donor_swap"]["c5_donor_em"] - w["arms"]["donor_swap"]["c5_orig_em"] for w in worlds]
    sw_m, sw_sd = mean_sd(c5_sw_diffs)
    er5_m, _ = mean_sd(_vals("erased_base", "c5_direct_em"))
    sw_str = f"{sw_m:+.1f} +/- {sw_sd:.1f} pp" if n_w > 1 else f"{sw_m:+.1f} pp"
    flips_c2 = [w.get("paired_flip_c2_direct") for w in worlds if w.get("paired_flip_c2_direct") is not None]
    flip_tag = f" | Paired flip: {sum(flips_c2)}/{len(flips_c2) * k_orig}" if flips_c2 else ""
    ax.text(
        0.98, 0.97,
        f"Within-arm C5: {sw_str}{flip_tag}\n"
        f"Erased free EM: {er5_m:.1f}%",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.1, fontweight="bold",
        bbox={"boxstyle": "round,pad=0.30", "facecolor": "#f5f3ff", "edgecolor": WAVE6_COLORS["donor_swap"], "alpha": 0.96},
    )
    ax.set_xticks([0.36, 2.16, 4.01])
    ax.set_xticklabels(["Donor Swap\n(Cycle 2)", "Donor Swap\n(Cycle 5)", "Erased Base\n(C2 vs C5)"], fontsize=8.4)
    ax.set_ylabel("Exact Match Under Target Keying (%)")
    ax.set_ylim(0, 144)
    ax.set_title("B. Donor-Weight Causal Switch & Theorem 7 Erased Control")
    ax.grid(axis="y", color=WAVE6_COLORS["grid"], linewidth=0.7, zorder=0)
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.9, ncol=1)

    # ------------------------------------------------------------------
    # Panel C: Same-Hit C2->C5 Survival (>= 80%) & Known-150 Preservation
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    surv_arms = [
        ("Intact\nREM", *_surv_stats("intact_rem"), WAVE6_COLORS["intact_rem"]),
        ("Donor\nSwap", *_surv_stats("donor_swap"), WAVE6_COLORS["donor_swap"]),
        ("Replay-\nLoRA", *_surv_stats("replay_lora"), WAVE6_COLORS["replay_lora"]),
    ]
    known_arms = [
        ("Intact\nREM", _vals("intact_rem", "known_150_f1"), WAVE6_COLORS["intact_rem"]),
        ("Matched\nNREM", _vals("matched_nrem", "known_150_f1"), WAVE6_COLORS["matched_nrem"]),
        ("Replay-\nLoRA", _vals("replay_lora", "known_150_f1"), WAVE6_COLORS["replay_lora"]),
    ]
    cx_surv = np.array([0.0, 0.78, 1.56])
    cx_known = np.array([2.90, 3.68, 4.46])

    for i, (_lbl, m, s, vals, s_num, s_den, col) in enumerate(surv_arms):
        if m is None or not vals:
            ax.bar(
                cx_surv[i], 10.0, width=0.58, color="#f1f5f9", edgecolor="#94a3b8",
                linewidth=0.9, linestyle="--", zorder=3,
            )
            ax.text(
                cx_surv[i], 12.5, "N/A\n(0/0)", ha="center", va="bottom", fontsize=7.1, fontweight="bold",
                color="#64748b", zorder=6, bbox={"boxstyle": "round,pad=0.10", "facecolor": "white", "edgecolor": "none", "alpha": 0.90},
            )
            continue
        ax.bar(
            cx_surv[i], m, width=0.58, yerr=s if len(vals) > 1 else None, capsize=3.5, color=col, alpha=0.92,
            edgecolor="#0f172a", linewidth=0.85, zorder=3, error_kw={"elinewidth": 1.1, "ecolor": "#0f172a"},
        )
        if len(vals) > 1:
            _overlay_dots(ax, float(cx_surv[i]), vals, color="#0f172a", spread=0.14, size=14.0)
        top_y = max(m + (s if len(vals) > 1 else 0.0), max(vals) if vals else 0.0)
        cnt_lbl = f"{m:.1f}%\n({s_num}/{s_den})" if s_den > 0 else f"{m:.1f}%"
        ax.text(
            cx_surv[i], top_y + 2.2, cnt_lbl, ha="center", va="bottom", fontsize=7.3, fontweight="bold",
            zorder=6, bbox={"boxstyle": "round,pad=0.10", "facecolor": "white", "edgecolor": "none", "alpha": 0.90},
        )

    for i, (_lbl, vals, col) in enumerate(known_arms):
        if not vals:
            ax.bar(
                cx_known[i], 10.0, width=0.58, color="#f1f5f9", edgecolor="#94a3b8",
                linewidth=0.9, linestyle="--", zorder=3,
            )
            ax.text(
                cx_known[i], 12.5, "N/A", ha="center", va="bottom", fontsize=7.1, fontweight="bold",
                color="#64748b", zorder=6, bbox={"boxstyle": "round,pad=0.10", "facecolor": "white", "edgecolor": "none", "alpha": 0.90},
            )
            continue
        m, s = mean_sd(vals)
        ax.bar(
            cx_known[i], m, width=0.58, yerr=s if len(vals) > 1 else None, capsize=3.5, color=col, alpha=0.68, hatch="..",
            edgecolor="#0f172a", linewidth=0.85, zorder=3, error_kw={"elinewidth": 1.1, "ecolor": "#0f172a"},
        )
        if len(vals) > 1:
            _overlay_dots(ax, float(cx_known[i]), vals, color="#0f172a", spread=0.14, size=14.0)
        top_y = max(m + (s if len(vals) > 1 else 0.0), max(vals) if vals else 0.0)
        ax.text(
            cx_known[i], top_y + 2.2, f"{m:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold",
            zorder=6, bbox={"boxstyle": "round,pad=0.10", "facecolor": "white", "edgecolor": "none", "alpha": 0.90},
        )

    ax.axvline(2.23, color="#cbd5e1", linestyle="-", linewidth=1.1, zorder=1)
    ax.plot(
        [-0.42, 2.02], [80.0, 80.0], color=WAVE6_COLORS["threshold_green"],
        linestyle="--", linewidth=1.35, zorder=4, label="80% C2->C5 survival criterion",
    )

    kn_rem_m, _ = mean_sd(_vals("intact_rem", "known_150_f1"))
    kn_nrem_m, _ = mean_sd(_vals("matched_nrem", "known_150_f1"))
    foil_rem_m, _ = mean_sd(_vals("intact_rem", "foil_false_accept"))
    ax.plot(
        [2.48, 4.88], [kn_nrem_m - 2.0, kn_nrem_m - 2.0], color=WAVE6_COLORS["matched_nrem"],
        linestyle=":", linewidth=1.35, zorder=4, label="Known-150 limit (NREM - 2pp)",
    )
    ax.text(
        0.98, 0.96,
        f"Known Delta (REM-NREM): {kn_rem_m - kn_nrem_m:+.1f} pp (>= -2 pp)\n"
        f"Intact REM Foil False-Accept: {foil_rem_m:.1f}%",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.2, fontweight="bold",
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1", "alpha": 0.96},
    )
    ax.set_xticks(np.concatenate([cx_surv, cx_known]))
    ax.set_xticklabels([a[0] for a in surv_arms] + [a[0] for a in known_arms], fontsize=7.8)
    ax.text(0.78, 111.5, "C2 -> C5 Same-Hit Survival", ha="center", va="bottom", fontsize=8.1, fontweight="bold", color="#0f172a")
    ax.text(3.68, 111.5, "C5 Known-150 Retention", ha="center", va="bottom", fontsize=8.1, fontweight="bold", color="#0f172a")
    ax.set_ylabel("Retention / Survival (%)")
    ax.set_ylim(0, 140)
    ax.set_title("C. Lifelong Survival (+750 Writes) & Pretrained Stability")
    ax.grid(axis="y", color=WAVE6_COLORS["grid"], linewidth=0.7, zorder=0)
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.9)

    # ------------------------------------------------------------------
    # Panel D: Paired Per-World Gains Across All Independent Worlds
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    w_labels = [w["world_id"] for w in worlds]
    rem_vs_nrem = [w["arms"]["intact_rem"]["c5_direct_em"] - w["arms"]["matched_nrem"]["c5_direct_em"] for w in worlds]
    donor_switch = [w["arms"]["donor_swap"]["c5_donor_em"] - w["arms"]["donor_swap"]["c5_orig_em"] for w in worlds]

    wx = np.arange(n_w)
    bw = 0.28 if n_w == 1 else 0.36
    ax.bar(wx - bw / 2, rem_vs_nrem, bw, color=WAVE6_COLORS["intact_rem"], alpha=0.90, edgecolor="#0f172a", linewidth=0.7, label="REM - NREM", zorder=3)
    ax.bar(wx + bw / 2, donor_switch, bw, color=WAVE6_COLORS["donor_swap"], alpha=0.88, edgecolor="#0f172a", linewidth=0.7, label="Donor - Orig", zorder=3)

    if n_w <= 4:
        for i in range(n_w):
            for x_pos, val in ((wx[i] - bw / 2, rem_vs_nrem[i]), (wx[i] + bw / 2, donor_switch[i])):
                va = "bottom" if val >= 0 else "top"
                off = 1.8 if val >= 0 else -1.8
                ax.text(x_pos, val + off, f"{val:+.1f}", ha="center", va=va, fontsize=7.5, fontweight="bold", zorder=6)

    ax.axhline(0.0, color="#0f172a", linewidth=0.8, zorder=2)
    ax.axhline(15.0, color=WAVE6_COLORS["intact_rem"], linestyle="--", linewidth=1.0, alpha=0.8, zorder=2)
    ax.axhline(25.0, color=WAVE6_COLORS["donor_swap"], linestyle=":", linewidth=1.1, alpha=0.85, zorder=2)

    pos_rn, n_rn, p_rn = exact_two_sided_sign_test_p(rem_vs_nrem)
    pos_ds, n_ds, p_ds = exact_two_sided_sign_test_p(donor_switch)
    rn_m, rn_lo, rn_hi = block_bootstrap_ci(rem_vs_nrem)
    ds_m, ds_lo, ds_hi = block_bootstrap_ci(donor_switch)
    ax.text(
        0.98, 0.96,
        f"REM-NREM: {rn_m:+.1f} pp, CI [{rn_lo:+.1f}, {rn_hi:+.1f}] (p={_fmt_p(p_rn)})\n"
        f"Switch: {ds_m:+.1f} pp, CI [{ds_lo:+.1f}, {ds_hi:+.1f}] (p={_fmt_p(p_ds)})",
        transform=ax.transAxes, ha="right", va="top", fontsize=6.8, fontweight="bold",
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#f8fafc", "edgecolor": "#94a3b8", "alpha": 0.96},
    )
    ax.set_xticks(wx)
    ax.set_xticklabels(w_labels, fontsize=8.2)
    if n_w == 1:
        ax.set_xlim(-0.85, 0.85)
    ax.set_ylabel("Paired Gain (percentage points)")
    ymax_d = max(max(rem_vs_nrem + donor_switch) + 32.0, 68.0)
    ymin_d = min(min(rem_vs_nrem + donor_switch) - 10.0, -5.0)
    ax.set_ylim(ymin_d, ymax_d)
    panel_d_title = f"D. Paired Cycle-5 Gains Across All {n_w} Independent Worlds" if n_w > 1 else "D. Paired Cycle-5 Gains (1-World Pilot)"
    ax.set_title(panel_d_title)
    ax.grid(axis="y", color=WAVE6_COLORS["grid"], linewidth=0.7, zorder=0)
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.8)

    return save_fig(fig, out_dir, stem)


def plot_cross_epoch_donor_swap_dual(
    raw_primary: dict[str, Any],
    raw_secondary: dict[str, Any],
    out_dir: Path,
    stem: str = "fig_cross_epoch_donor_swap_dual",
) -> tuple[Path, Path]:
    """
    Render a museum-grade 2x3 dual-family Cross-Epoch Donor-Weight Transplant
    comparison (Row 1: primary backbone e.g. SmolLM2-1.7B, Row 2: secondary
    backbone e.g. Qwen3-4B), seamlessly supporting 1-world pilots or 8-world
    confirmatory runs.
    """
    d1 = normalize_cross_epoch_data(raw_primary)
    d2 = normalize_cross_epoch_data(raw_secondary)
    m1 = _short_model_name(d1["model"])
    m2 = _short_model_name(d2["model"])
    n1, n2 = len(d1["worlds"]), len(d2["worlds"])
    k1, k2 = d1["k_origins"], d2["k_origins"]
    total_origins = n1 * k1 + n2 * k2
    is_mock = d1["is_mock"] or d2["is_mock"]
    mock_suffix = " [MOCK SELF-TEST]" if is_mock else ""

    if n1 == 1 and n2 == 1 and k1 == k2:
        scope_str = f"1 Shared Dev World ({k1} Unique Origins, {2 * k1} Model-Origin Obs., Clean -E -B Boundary)"
    elif n1 == n2 and k1 == k2:
        scope_str = f"{n1} Worlds x {k1} Origins ({n1 * k1} Unique Origins/Model, {total_origins} Model-Origin Obs., Clean -E -B)"
    else:
        scope_str = f"{n1}+{n2} Worlds ({total_origins} Model-Origin Obs., Clean -E -B Boundary)"

    np = _require_np()
    plt = _require_plt()
    fig, axes = plt.subplots(2, 3, figsize=(16.8, 9.2))
    fig.subplots_adjust(wspace=0.24, hspace=0.40, top=0.89)
    fig.suptitle(
        f"Dual-Family Cross-Epoch Donor-Weight Causal Transplant ({m1} + {m2}, {scope_str}, Cycles 2 -> 5){mock_suffix}",
        y=0.965,
        fontsize=12.4,
    )

    row_specs = [
        (0, d1, m1, ("A", "B", "C")),
        (1, d2, m2, ("D", "E", "F")),
    ]
    lbl_pill = {"boxstyle": "round,pad=0.06", "facecolor": "white", "edgecolor": "none", "alpha": 0.90}

    for r_idx, data, m_short, (p_a, p_b, p_c) in row_specs:
        worlds = data["worlds"]
        n_w = len(worlds)
        k_orig = data["k_origins"]
        chance = data["chance_floor_pct"]
        erased_ceiling = chance + 5.0
        present = set(data["present_arms"])

        def _vals(arm: str, key: str, _worlds: list[dict[str, Any]] = worlds) -> list[float]:
            return [w["arms"][arm][key] for w in _worlds if math.isfinite(w["arms"][arm][key])]

        def _surv_stats(arm: str, _worlds: list[dict[str, Any]] = worlds) -> tuple[Optional[float], float, list[float], int, int]:
            valid = [w["arms"][arm]["survival_pct"] for w in _worlds if w["arms"][arm].get("survival_valid", 0.0) > 0.5 and math.isfinite(w["arms"][arm]["survival_pct"])]
            tot_num = int(round(sum(w["arms"][arm]["survival_num"] for w in _worlds if w["arms"][arm].get("survival_valid", 0.0) > 0.5)))
            tot_den = int(round(sum(w["arms"][arm]["survival_den"] for w in _worlds if w["arms"][arm].get("survival_valid", 0.0) > 0.5)))
            if valid:
                mv, sv = mean_sd(valid)
                return mv, sv, valid, tot_num, tot_den
            return None, 0.0, [], 0, 0

        # ---- Col 0: Cycle-2 -> Cycle-5 All-Origin EM ----
        ax = axes[r_idx, 0]
        full_arm_order = [
            ("intact_rem", "Intact\nREM", "c2_direct_em", "c5_direct_em", "c5_para_em", WAVE6_COLORS["intact_rem"]),
            ("donor_swap", "Donor\nSwap", "c2_donor_em", "c5_donor_em", "c5_para_em", WAVE6_COLORS["donor_swap"]),
            ("matched_nrem", "Matched\nNREM", "c2_direct_em", "c5_direct_em", "c5_para_em", WAVE6_COLORS["matched_nrem"]),
            ("replay_lora", "Replay-\nLoRA", "c2_direct_em", "c5_direct_em", "c5_para_em", WAVE6_COLORS["replay_lora"]),
            ("erased_base", "Erased\nBase", "c2_direct_em", "c5_direct_em", "c5_para_em", WAVE6_COLORS["erased_base"]),
        ]
        arm_order = [c for c in full_arm_order if c[0] in present] or full_arm_order
        x = np.arange(len(arm_order))
        w_bar = 0.25

        c2_m, c2_s, c2_l = [], [], []
        c5_m, c5_s, c5_l = [], [], []
        p5_m, p5_s, p5_l = [], [], []
        for key, _lbl, k_c2, k_c5, k_p5, _col in arm_order:
            v2, v5, vp = _vals(key, k_c2), _vals(key, k_c5), _vals(key, k_p5)
            m2v, s2v = mean_sd(v2); m5v, s5v = mean_sd(v5); mpv, spv = mean_sd(vp)
            c2_m.append(m2v); c2_s.append(s2v); c2_l.append(v2)
            c5_m.append(m5v); c5_s.append(s5v); c5_l.append(v5)
            p5_m.append(mpv); p5_s.append(spv); p5_l.append(vp)

        sub_styles_d = (
            (-w_bar, c2_m, c2_s, c2_l, 0.45, "#1e293b", 0.7, None, "C2 Direct EM", "#334155", 0.95),
            (0.0, c5_m, c5_s, c5_l, 0.95, "#0f172a", 0.85, None, "C5 Direct (+750w)", "#0f172a", 1.05),
            (w_bar, p5_m, p5_s, p5_l, 0.70, "#0f172a", 0.7, "///", "C5 Para EM", "#334155", 0.95),
        )
        for i, (_key, _lbl, _kc2, _kc5, _kp5, col) in enumerate(arm_order):
            for off_x, ms, sds, lsts, alp, ec, lw, ht, leg, err_c, err_lw in sub_styles_d:
                leg_i = leg if i == 0 else None
                if not lsts[i]:
                    ax.bar(x[i] + off_x, 10.0, w_bar, color="#f1f5f9", edgecolor="#94a3b8", linewidth=0.8, linestyle="--", label=leg_i, zorder=3)
                else:
                    ax.bar(
                        x[i] + off_x, ms[i], w_bar, yerr=sds[i] if len(lsts[i]) > 1 else None, capsize=2.8,
                        color=col, alpha=alp, edgecolor=ec, linewidth=lw, hatch=ht, label=leg_i, zorder=3,
                        error_kw={"elinewidth": err_lw, "ecolor": err_c},
                    )
            if len(c5_l[i]) > 1:
                _overlay_dots(ax, float(x[i]), c5_l[i], color="#0f172a", spread=0.06, size=12.5)
            avail = [bool(c2_l[i]), bool(c5_l[i]), bool(p5_l[i])]
            bar_tops = [
                c2_m[i] + (c2_s[i] if len(c2_l[i]) > 1 else 0.0) if avail[0] else 10.0,
                max(c5_m[i] + (c5_s[i] if len(c5_l[i]) > 1 else 0.0), max(c5_l[i]) if len(c5_l[i]) > 1 else 0.0) if avail[1] else 10.0,
                p5_m[i] + (p5_s[i] if len(p5_l[i]) > 1 else 0.0) if avail[2] else 10.0,
            ]
            bar_vals = [c2_m[i], c5_m[i], p5_m[i]]
            if not any(avail):
                ax.text(x[i], 12.0, "N/A", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#64748b", zorder=6, bbox=lbl_pill)
            elif not all(avail):
                xs_tri = (x[i] - w_bar, x[i], x[i] + w_bar)
                for bi_sub, (xb, vb, tb, av) in enumerate(zip(xs_tri, bar_vals, bar_tops, avail)):
                    txt = f"{vb:.0f}" if av else "N/A"
                    ly = (max(tb + 1.8, chance + 1.8) if (av and chance - 3.5 < tb < chance + 1.5 and vb >= 4.0) else tb + 1.8)
                    ax.text(xb, ly, txt, ha="center", va="bottom", fontsize=6.2, fontweight="bold", color=("#0f172a" if av else "#64748b"), zorder=6, bbox=lbl_pill)
            elif max(bar_vals) < 0.05:
                ax.text(x[i], 1.6, "0%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#0f172a", zorder=6, bbox=lbl_pill)
            elif max(abs(bar_vals[0] - bar_vals[1]), abs(bar_vals[2] - bar_vals[1])) > 7.0:
                xs_tri = (x[i] - w_bar, x[i], x[i] + w_bar)
                for bi_sub, (xb, vb, tb) in enumerate(zip(xs_tri, bar_vals, bar_tops)):
                    ly = max(tb + 1.8, chance + 1.8) if (chance - 3.5 < tb < chance + 1.5 and vb >= 4.0) else tb + 1.8
                    ax.text(
                        xb, ly, f"{vb:.0f}", ha="center", va="bottom",
                        fontsize=6.5 if bi_sub != 1 else 7.0,
                        fontweight="bold", color="#0f172a" if bi_sub == 1 else "#334155",
                        zorder=6, bbox=lbl_pill,
                    )
            else:
                top_y = max(bar_tops)
                lbl_y = max(top_y + 2.2, chance + 2.0) if (chance - 3.5 < top_y < chance + 1.5 and c5_m[i] >= 4.0) else top_y + 2.2
                ax.text(x[i], lbl_y, f"{c5_m[i]:.1f}%", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#0f172a", zorder=6, bbox=lbl_pill)

        ax.axhline(chance, color=WAVE6_COLORS["threshold_red"], linestyle="--", linewidth=1.1, zorder=2, label=f"Forced-choice 1/{k_orig} ({chance:.1f}%)")
        rem_c5_v = _vals("intact_rem", "c5_direct_em")
        nrem_c5_v = _vals("matched_nrem", "c5_direct_em")
        rem_nrem_diffs = [a - b for a, b in zip(rem_c5_v, nrem_c5_v)]
        rn_m, rn_lo, rn_hi = block_bootstrap_ci(rem_nrem_diffs, seed=42 + r_idx)
        _, _, p_rn = exact_two_sided_sign_test_p(rem_nrem_diffs)
        callout_a = (
            f"Intact-NREM (C5): {rn_m:+.1f} pp\nCI [{rn_lo:+.1f}, {rn_hi:+.1f}] (p={_fmt_p(p_rn)})"
            if n_w > 1
            else f"Intact-NREM (C5): {rn_m:+.1f} pp\n(Pilot: 1 World x {k_orig})"
        )
        ax.text(
            0.98, 0.97, callout_a, transform=ax.transAxes, ha="right", va="top", fontsize=6.9, fontweight="bold",
            bbox={"boxstyle": "round,pad=0.26", "facecolor": "#f0fdfa", "edgecolor": WAVE6_COLORS["intact_rem"], "alpha": 0.96},
        )
        ax.set_xticks(x)
        ax.set_xticklabels([c[1] for c in arm_order], fontsize=7.6)
        ax.set_ylabel("Whole-Answer EM (%)", fontsize=8.8)
        ax.set_ylim(0, 134)
        stat_tag = f"{n_w}W Mean+/-SD" if n_w > 1 else "1W Pilot"
        ax.set_title(f"{p_a}. [{m_short}] C2->C5 All-Origin EM ({stat_tag})", fontsize=9.6)
        ax.grid(axis="y", color=WAVE6_COLORS["grid"], linewidth=0.7, zorder=0)
        ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.5)

        # ---- Col 1: Causal Donor Switch & Theorem 7 Erased Control ----
        ax = axes[r_idx, 1]
        b_groups = [
            ("Swap\nC2", _vals("donor_swap", "c2_donor_em"), WAVE6_COLORS["donor_swap"], "Donor-Keyed"),
            ("Swap\nC2(O)", _vals("donor_swap", "c2_orig_em"), WAVE6_COLORS["donor_orig"], "Orig-Keyed"),
            ("Swap\nC5", _vals("donor_swap", "c5_donor_em"), WAVE6_COLORS["donor_swap"], None),
            ("Swap\nC5(O)", _vals("donor_swap", "c5_orig_em"), WAVE6_COLORS["donor_orig"], None),
            ("Erased\nC2", _vals("erased_base", "c2_direct_em"), WAVE6_COLORS["erased_base"], "Erased Base"),
            ("Erased\nC5", _vals("erased_base", "c5_direct_em"), WAVE6_COLORS["erased_base"], None),
        ]
        bx = np.array([0.0, 0.72, 1.80, 2.52, 3.65, 4.37])
        for i, (_lbl, vals, col, leg) in enumerate(b_groups):
            if not vals:
                ax.bar(
                    bx[i], 10.0, width=0.58, color="#f1f5f9", edgecolor="#94a3b8",
                    linewidth=0.9, linestyle="--", label=leg, zorder=3,
                )
                ax.text(
                    bx[i], 12.2, "N/A", ha="center", va="bottom", fontsize=6.8, fontweight="bold",
                    color="#64748b", zorder=6, bbox=lbl_pill,
                )
                continue
            mv, sv = mean_sd(vals)
            ax.bar(
                bx[i], mv, width=0.58, yerr=sv if len(vals) > 1 else None, capsize=3.0, color=col, alpha=0.90,
                edgecolor="#0f172a", linewidth=0.8, label=leg, zorder=3,
                error_kw={"elinewidth": 1.0, "ecolor": "#0f172a"},
            )
            if len(vals) > 1:
                _overlay_dots(ax, float(bx[i]), vals, color="#0f172a", spread=0.14, size=13.0)
            top_y = max(mv + (sv if len(vals) > 1 else 0.0), max(vals) if vals else 0.0)
            if mv < 4.0 and top_y < chance - 2.0:
                lbl_y = top_y + 1.4
            elif top_y < erased_ceiling + 3.0 and mv < erased_ceiling + 2.0:
                lbl_y = max(top_y + 2.0, erased_ceiling + 2.0)
            else:
                lbl_y = top_y + 2.2
            ax.text(bx[i], lbl_y, f"{mv:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", zorder=6, bbox=lbl_pill)

        ax.axhline(chance, color="#334155", linestyle="--", linewidth=1.05, zorder=2, label=f"1/{k_orig} forced ({chance:.1f}%)")
        ax.axhline(erased_ceiling, color=WAVE6_COLORS["threshold_red"], linestyle=":", linewidth=1.2, zorder=2, label=f"Tol. ({erased_ceiling:.1f}%)")
        ax.axvline(3.10, color="#cbd5e1", linestyle="-", linewidth=1.0, zorder=1)

        c5_sw_diffs = [w["arms"]["donor_swap"]["c5_donor_em"] - w["arms"]["donor_swap"]["c5_orig_em"] for w in worlds]
        sw_m, sw_lo, sw_hi = block_bootstrap_ci(c5_sw_diffs, seed=52 + r_idx)
        _, _, p_sw = exact_two_sided_sign_test_p(c5_sw_diffs)
        c2_sw_m, _ = mean_sd([w["arms"]["donor_swap"]["c2_donor_em"] - w["arms"]["donor_swap"]["c2_orig_em"] for w in worlds])
        er5_m, _ = mean_sd(_vals("erased_base", "c5_direct_em"))
        flips_c2 = [w.get("paired_flip_c2_direct") for w in worlds if w.get("paired_flip_c2_direct") is not None]
        flips_c5 = [w.get("paired_flip_c5_direct") for w in worlds if w.get("paired_flip_c5_direct") is not None]
        if flips_c2 and flips_c5:
            flip_nl = f"\nPaired flip C2/C5: {sum(flips_c2)}/{sum(flips_c5)} of {len(flips_c2) * k_orig}"
        elif flips_c2:
            flip_nl = f"\nPaired flip (C2): {sum(flips_c2)}/{len(flips_c2) * k_orig}"
        else:
            flip_nl = ""
        callout_b = (
            f"Within-arm C5: {sw_m:+.1f} pp\nCI [{sw_lo:+.1f}, {sw_hi:+.1f}] (p={_fmt_p(p_sw)})\nErased free EM: {er5_m:.1f}%{flip_nl}"
            if n_w > 1
            else f"Within-arm: C2 {c2_sw_m:+.1f}, C5 {sw_m:+.1f} pp\nErased free EM: {er5_m:.1f}%{flip_nl}"
        )
        ax.text(
            0.98, 0.97, callout_b, transform=ax.transAxes, ha="right", va="top", fontsize=6.2, fontweight="bold",
            bbox={"boxstyle": "round,pad=0.24", "facecolor": "#f5f3ff", "edgecolor": WAVE6_COLORS["donor_swap"], "alpha": 0.96},
        )
        ax.set_xticks([0.36, 2.16, 4.01])
        ax.set_xticklabels(["Donor Swap\n(Cycle 2)", "Donor Swap\n(Cycle 5)", "Erased Base\n(C2 vs C5)"], fontsize=7.9)
        ax.set_ylabel("Target-Keyed EM (%)", fontsize=8.8)
        ax.set_ylim(0, 152)
        ax.set_title(f"{p_b}. [{m_short}] Donor Switch & Thm. 7 Erased Control", fontsize=9.6)
        ax.grid(axis="y", color=WAVE6_COLORS["grid"], linewidth=0.7, zorder=0)
        ax.legend(
            loc="upper left", frameon=True, framealpha=0.94, fontsize=6.0, ncol=1,
            borderpad=0.28, handlelength=1.5, handletextpad=0.45,
        )

        # ---- Col 2: C2->C5 Survival & Known-150 Stability ----
        ax = axes[r_idx, 2]
        surv_arms = [
            ("Intact\nREM", *_surv_stats("intact_rem"), WAVE6_COLORS["intact_rem"]),
            ("Donor\nSwap", *_surv_stats("donor_swap"), WAVE6_COLORS["donor_swap"]),
            ("Replay-\nLoRA", *_surv_stats("replay_lora"), WAVE6_COLORS["replay_lora"]),
        ]
        known_arms = [
            ("Intact\nREM", _vals("intact_rem", "known_150_f1"), WAVE6_COLORS["intact_rem"]),
            ("Matched\nNREM", _vals("matched_nrem", "known_150_f1"), WAVE6_COLORS["matched_nrem"]),
            ("Replay-\nLoRA", _vals("replay_lora", "known_150_f1"), WAVE6_COLORS["replay_lora"]),
        ]
        cx_surv = np.array([0.0, 0.78, 1.56])
        cx_known = np.array([2.90, 3.68, 4.46])

        for i, (_lbl, mv, sv, vals, s_num, s_den, col) in enumerate(surv_arms):
            if mv is None or not vals:
                ax.bar(
                    cx_surv[i], 10.0, width=0.58, color="#f1f5f9", edgecolor="#94a3b8",
                    linewidth=0.9, linestyle="--", zorder=3,
                )
                ax.text(
                    cx_surv[i], 12.5, "N/A\n(0/0)", ha="center", va="bottom", fontsize=6.7, fontweight="bold",
                    color="#64748b", zorder=6, bbox=lbl_pill,
                )
                continue
            ax.bar(
                cx_surv[i], mv, width=0.58, yerr=sv if len(vals) > 1 else None, capsize=3.0, color=col, alpha=0.92,
                edgecolor="#0f172a", linewidth=0.8, zorder=3, error_kw={"elinewidth": 1.0, "ecolor": "#0f172a"},
            )
            if len(vals) > 1:
                _overlay_dots(ax, float(cx_surv[i]), vals, color="#0f172a", spread=0.14, size=12.5)
            top_y = max(mv + (sv if len(vals) > 1 else 0.0), max(vals) if vals else 0.0)
            pooled_pct = (100.0 * s_num / s_den) if s_den > 0 else mv
            cnt_lbl = f"{pooled_pct:.1f}%\n({s_num}/{s_den})" if s_den > 0 else f"{mv:.1f}%"
            ax.text(cx_surv[i], top_y + 2.2, cnt_lbl, ha="center", va="bottom", fontsize=6.8, fontweight="bold", zorder=6, bbox=lbl_pill)

        for i, (_lbl, vals, col) in enumerate(known_arms):
            if not vals:
                ax.bar(
                    cx_known[i], 10.0, width=0.58, color="#f1f5f9", edgecolor="#94a3b8",
                    linewidth=0.9, linestyle="--", zorder=3,
                )
                ax.text(
                    cx_known[i], 12.5, "N/A", ha="center", va="bottom", fontsize=6.8, fontweight="bold",
                    color="#64748b", zorder=6, bbox=lbl_pill,
                )
                continue
            mv, sv = mean_sd(vals)
            ax.bar(
                cx_known[i], mv, width=0.58, yerr=sv if len(vals) > 1 else None, capsize=3.0, color=col, alpha=0.68, hatch="..",
                edgecolor="#0f172a", linewidth=0.8, zorder=3, error_kw={"elinewidth": 1.0, "ecolor": "#0f172a"},
            )
            if len(vals) > 1:
                _overlay_dots(ax, float(cx_known[i]), vals, color="#0f172a", spread=0.14, size=12.5)
            top_y = max(mv + (sv if len(vals) > 1 else 0.0), max(vals) if vals else 0.0)
            ax.text(cx_known[i], top_y + 2.2, f"{mv:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", zorder=6, bbox=lbl_pill)

        ax.axvline(2.23, color="#cbd5e1", linestyle="-", linewidth=1.05, zorder=1)
        ax.plot([-0.42, 2.02], [80.0, 80.0], color=WAVE6_COLORS["threshold_green"], linestyle="--", linewidth=1.3, zorder=4, label="80% survival target")
        kn_rem_m, _ = mean_sd(_vals("intact_rem", "known_150_f1"))
        kn_nrem_m, _ = mean_sd(_vals("matched_nrem", "known_150_f1"))
        foil_rem_m, _ = mean_sd(_vals("intact_rem", "foil_false_accept"))
        foil_donor_m, _ = mean_sd(_vals("donor_swap", "foil_false_accept"))
        ax.plot([2.48, 4.88], [kn_nrem_m - 2.0, kn_nrem_m - 2.0], color=WAVE6_COLORS["matched_nrem"], linestyle=":", linewidth=1.3, zorder=4, label="Known limit (NREM-2pp)")
        ax.text(
            0.98, 0.97,
            f"Known (REM-NREM): {kn_rem_m - kn_nrem_m:+.1f} pp\nDecoy FA (Intact/Donor): {foil_rem_m:.1f}/{foil_donor_m:.1f}%",
            transform=ax.transAxes, ha="right", va="top", fontsize=6.3, fontweight="bold",
            bbox={"boxstyle": "round,pad=0.24", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1", "alpha": 0.96},
        )
        ax.set_xticks(np.concatenate([cx_surv, cx_known]))
        ax.set_xticklabels([a[0] for a in surv_arms] + [a[0] for a in known_arms], fontsize=7.3)
        ax.text(0.78, 121.0, "C2->C5 Survival", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#0f172a")
        ax.text(3.68, 121.0, "C5 Known-150", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#0f172a")
        ax.set_ylabel("Survival / Retention (%)", fontsize=8.8)
        ax.set_ylim(0, 158)
        ax.set_title(f"{p_c}. [{m_short}] Lifelong Survival & Stability", fontsize=9.6)
        ax.grid(axis="y", color=WAVE6_COLORS["grid"], linewidth=0.7, zorder=0)
        ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.4)

    return save_fig(fig, out_dir, stem)


# ---------------------------------------------------------------------------
# Wave 6B: MQuAKE-Remastered Real-World Blind Propagation Normalizer & Plotter
# ---------------------------------------------------------------------------
MQUAKE_ARM_ORDER: tuple[tuple[str, str, str], ...] = (
    ("base", "Base", WAVE6_COLORS["base"]),
    ("wake_only", "Wake-\nOnly", WAVE6_COLORS["wake_only"]),
    ("matched_nrem", "Matched\nNREM", WAVE6_COLORS["matched_nrem"]),
    ("memit", "MEMIT", WAVE6_COLORS["memit"]),
    ("chainedit", "Iter.\nSelf-Edit", WAVE6_COLORS["chainedit"]),
    ("replay_lora", "Replay-\nLoRA", WAVE6_COLORS["replay_lora"]),
    ("intact_rem", "REM-\nWONM", WAVE6_COLORS["intact_rem"]),
)


def _to_pct_mquake(val: Any) -> float:
    if val is None:
        return 0.0
    v = float(val)
    return 100.0 * v if 0.0 <= v <= 1.0 else v


def _extract_mquake_score_metrics(
    sc: dict[str, Any],
    tel: Optional[dict[str, Any]] = None,
) -> tuple[dict[str, float], Optional[int]]:
    """Extract 0..100% metrics & telemetry state bytes from a live `mquake_real_rem.py` score dict."""
    origins = sc.get("origins") if isinstance(sc.get("origins"), list) else []
    foils = sc.get("foils") if isinstance(sc.get("foils"), list) else []
    locality_rows = sc.get("locality") if isinstance(sc.get("locality"), list) else []
    strata = sc.get("strata") if isinstance(sc.get("strata"), dict) else {}

    n_val = int(sc["n"]) if sc.get("n") else (len(origins) if origins else None)
    n_eff = int(n_val or len(foils) or 12)

    def _mean_origin(field: str, stratum: Optional[str] = None) -> float:
        sub = [o for o in origins if stratum is None or o.get("stratum") == stratum]
        if not sub:
            return 0.0
        return sum(float(o.get(field, 0.0)) for o in sub) / float(len(sub))

    both_raw = sc.get("both_para_em")
    if both_raw is None and origins:
        both_raw = _mean_origin("both")

    one_hop_raw = sc.get("one_hop_em")
    if one_hop_raw is None and origins:
        one_hop_raw = _mean_origin("one_hop")

    temp_raw = (strata.get("temporal") or {}).get("both_para_em")
    if temp_raw is None and origins:
        temp_raw = _mean_origin("both", "temporal")

    cf_raw = (strata.get("counterfactual") or {}).get("both_para_em")
    if cf_raw is None and origins:
        cf_raw = _mean_origin("both", "counterfactual")

    loc_raw = sc.get("locality_em")
    if loc_raw is None and locality_rows:
        loc_raw = sum(float(bool(r.get("post"))) for r in locality_rows) / float(len(locality_rows))

    foil_fc_raw = _first_present(sc, ("foil_false_change_rate", "foil_answer_change_rate"), None)
    if foil_fc_raw is None and foils:
        foil_fc_raw = sum(float(any(f.get("false_change") or ())) for f in foils) / float(len(foils))

    foil_lc_raw = sc.get("foil_lost_correct_rate")
    has_lc = foil_lc_raw is not None
    if not has_lc and foils and any("lost_correct" in f for f in foils if isinstance(f, dict)):
        foil_lc_raw = sum(float(any(f.get("lost_correct") or ())) for f in foils) / float(len(foils))
        has_lc = True

    foil_lc_pct = _to_pct_mquake(foil_lc_raw) if has_lc else 0.0
    if has_lc and foils and any("lost_correct" in f for f in foils if isinstance(f, dict)):
        foil_lc_count = float(sum(1 for f in foils if any(f.get("lost_correct") or ())))
    elif has_lc:
        foil_lc_count = float(round(foil_lc_pct * float(n_eff) / 100.0))
    else:
        foil_lc_count = 0.0

    ref_bytes = 0.0
    if isinstance(tel, dict) and tel.get("contrastive_reference_bytes") is not None:
        ref_bytes = float(tel["contrastive_reference_bytes"])

    return (
        {
            "both_para_em": _to_pct_mquake(both_raw),
            "temporal_em": _to_pct_mquake(temp_raw),
            "counterfactual_em": _to_pct_mquake(cf_raw),
            "one_hop_efficacy": _to_pct_mquake(one_hop_raw),
            "locality": _to_pct_mquake(loc_raw),
            "foil_false_accept": _to_pct_mquake(foil_fc_raw if foil_fc_raw is not None else foil_lc_raw),
            "foil_lost_correct_pct": foil_lc_pct,
            "foil_lost_correct_count": foil_lc_count,
            "has_foil_lost_correct": 1.0 if has_lc else 0.0,
            "contrastive_reference_bytes": ref_bytes,
        },
        n_val,
    )


def normalize_mquake_data(raw: dict[str, Any]) -> dict[str, Any]:
    """
    Normalize Wave 6B MQuAKE-Remastered JSON into a uniform dict with `blocks`
    list and per-arm metrics (0..100%) for all evaluated arms.
    Supports BOTH:
      - Exact serialized schema of `mquake_real_rem.py` (`blocks[bid][arm]` ->
        `{score, generations, telemetry}` with `score.origins[{stratum, hits, both,
        mean, one_hop, pre_components}]`, `strata`, `foils`, `locality`, and [0, 1] fractions).
      - Flat per-block list schema (legacy mock/summary format).
    """
    model = str(raw.get("model", "Qwen/Qwen3-4B")).split("/")[-1]
    blocks_raw = _first_present(raw, ("blocks", "per_block"), None)
    if not blocks_raw:
        raise ValueError("Wave 6B JSON must contain a non-empty 'blocks' (or 'per_block') container.")

    if isinstance(blocks_raw, dict):
        keys = list(blocks_raw.keys())
        numbered = [k for k in keys if str(k).isdigit()]
        # If numbered test blocks exist alongside 'dev', plot the test blocks only
        chosen_keys = sorted(numbered, key=int) if numbered else sorted(keys)
        block_items = [(k, blocks_raw[k]) for k in chosen_keys]
    elif isinstance(blocks_raw, list):
        block_items = [(str(_first_present(b, ("block_id", "id", "name"), bi)), b) for bi, b in enumerate(blocks_raw)]
    else:
        raise ValueError("Unsupported 'blocks' container type in Wave 6B JSON.")

    arm_aliases = {
        "base": ("base", "unchanged_base"),
        "wake_only": ("wake_only", "wake", "wake_only_wonm"),
        "matched_nrem": ("matched_nrem", "nrem", "nrem_matched"),
        "memit": ("memit_port", "memit"),
        "chainedit": ("iterative_self_edit", "chainedit", "chain_edit"),
        "replay_lora": ("replay_lora", "lora_replay"),
        "intact_rem": ("rem_sleep_wonm", "intact_rem", "rem", "rem_intact"),
    }
    canon_from_raw = {alias: canon for canon, aliases in arm_aliases.items() for alias in aliases}

    edits_per_block = int(raw.get("edits_per_block", 12))
    present_arms: set[str] = set()
    blocks: list[dict[str, Any]] = []
    for bi, (bid_key, b) in enumerate(block_items):
        arms_src = _first_present(b, ("arms", "methods", "results"), b)
        norm_arms: dict[str, dict[str, float]] = {}
        blk_n_edits = edits_per_block
        blk_origins: tuple[str, ...] = ()
        for canon, aliases in arm_aliases.items():
            a_raw = _first_present(arms_src, aliases, None)
            if not isinstance(a_raw, dict):
                norm_arms[canon] = {
                    "both_para_em": 0.0,
                    "temporal_em": 0.0,
                    "counterfactual_em": 0.0,
                    "one_hop_efficacy": 0.0,
                    "locality": 0.0,
                    "foil_false_accept": 0.0,
                    "foil_lost_correct_pct": 0.0,
                    "foil_lost_correct_count": 0.0,
                    "has_foil_lost_correct": 0.0,
                    "contrastive_reference_bytes": 0.0,
                }
                continue
            present_arms.add(canon)
            if "score" in a_raw and isinstance(a_raw["score"], dict):
                metrics_dict, n_sc = _extract_mquake_score_metrics(a_raw["score"], a_raw.get("telemetry"))
                if n_sc:
                    edits_per_block = n_sc
                    blk_n_edits = n_sc
                if not blk_origins and isinstance(a_raw["score"].get("origins"), list):
                    blk_origins = tuple(sorted(
                        str(o.get("origin")) for o in a_raw["score"]["origins"]
                        if isinstance(o, dict) and o.get("origin")
                    ))
                norm_arms[canon] = metrics_dict
            else:
                lc_raw = a_raw.get("foil_lost_correct_rate")
                has_lc = lc_raw is not None
                lc_pct = _to_pct_mquake(lc_raw) if has_lc else 0.0
                norm_arms[canon] = {
                    "both_para_em": float(_first_present(a_raw, ("both_para_em", "both_paraphrase_em", "all_origin_both_para_em", "em"), 0.0)),
                    "temporal_em": float(_first_present(a_raw, ("temporal_em", "temporal_both_para_em"), 0.0)),
                    "counterfactual_em": float(_first_present(a_raw, ("counterfactual_em", "counterfactual_both_para_em"), 0.0)),
                    "one_hop_efficacy": float(_first_present(a_raw, ("one_hop_efficacy", "efficacy_1hop", "one_hop_em"), 0.0)),
                    "locality": float(_first_present(a_raw, ("locality", "unrelated_locality", "locality_em"), 0.0)),
                    "foil_false_accept": float(_first_present(a_raw, ("foil_false_accept", "foil_fa_pct", "foil_false_change_rate"), 0.0)),
                    "foil_lost_correct_pct": lc_pct,
                    "foil_lost_correct_count": float(round(lc_pct * float(blk_n_edits) / 100.0)) if has_lc else 0.0,
                    "has_foil_lost_correct": 1.0 if has_lc else 0.0,
                    "contrastive_reference_bytes": float(a_raw.get("contrastive_reference_bytes", 0.0) or 0.0),
                }
        lbl = f"B{int(bid_key)}" if str(bid_key).isdigit() else str(bid_key).upper()
        blocks.append({
            "block_id": lbl,
            "n_edits": int(blk_n_edits),
            "origin_ids": blk_origins,
            "arms": norm_arms,
        })

    cal_best = ((raw.get("calibration") or {}).get("strongest_editor")) or raw.get("strongest_eligible_editor") or ""
    if not cal_best and isinstance(raw.get("paired_tests"), dict):
        # 8-block test JSONs from mquake_real_rem.py store dev-selected champion as the non-NREM key in paired_tests
        for rk in raw["paired_tests"]:
            ck = canon_from_raw.get(str(rk), "")
            if ck in ("memit", "chainedit", "replay_lora"):
                cal_best = str(rk)
                break
    strongest_editor = canon_from_raw.get(str(cal_best), "")
    if strongest_editor not in ("memit", "chainedit", "replay_lora") or strongest_editor not in present_arms:
        candidates = [c for c in ("memit", "chainedit", "replay_lora") if c in present_arms] or ["replay_lora"]
        strongest_editor = max(
            candidates,
            key=lambda a: sum(bl["arms"][a]["both_para_em"] for bl in blocks) / float(max(1, len(blocks))),
        )

    paired_norm: dict[str, dict[str, Any]] = {}
    if isinstance(raw.get("paired_tests"), dict):
        for rk, rv in raw["paired_tests"].items():
            ck = canon_from_raw.get(str(rk), str(rk))
            if isinstance(rv, dict) and "mean" in rv and "percentile_95" in rv:
                lo_raw, hi_raw = rv["percentile_95"]
                paired_norm[ck] = {
                    "mean_pp": 100.0 * float(rv["mean"]),
                    "ci_lo_pp": 100.0 * float(lo_raw),
                    "ci_hi_pp": 100.0 * float(hi_raw),
                    "holm_p": float(rv.get("holm_p", rv.get("sign_p", 1.0))),
                    "positive": int(rv.get("positive", 0)),
                }

    return {
        "model": model,
        "edits_per_block": edits_per_block,
        "strongest_editor": strongest_editor,
        "present_arms": sorted(present_arms),
        "paired_tests": paired_norm,
        "primary_criteria_met": raw.get("primary_criteria_met"),
        "bundle_seal": str(raw.get("bundle_seal") or ""),
        "is_mock": bool(raw.get("is_mock", False)),
        "blocks": blocks,
    }


def _mquake_summary_stats(data: dict[str, Any], seed_offset: int = 0) -> dict[str, Any]:
    """Compute paired block tests, contrastive state ratio, and exact foil lost-correct counts."""
    blocks = data["blocks"]
    n_b = len(blocks)
    best_ed = data["strongest_editor"]
    d_nrem = [b["arms"]["intact_rem"]["both_para_em"] - b["arms"]["matched_nrem"]["both_para_em"] for b in blocks]
    d_ed = [b["arms"]["intact_rem"]["both_para_em"] - b["arms"][best_ed]["both_para_em"] for b in blocks]
    pos_rn_calc, _, p_rn_raw = exact_two_sided_sign_test_p(d_nrem)
    pos_ed_calc, _, p_ed_raw = exact_two_sided_sign_test_p(d_ed)
    p_rn_h_calc, p_ed_h_calc = holm_bonferroni([p_rn_raw, p_ed_raw])

    pt_live = data.get("paired_tests") or {}
    if "matched_nrem" in pt_live:
        m_rn = pt_live["matched_nrem"]["mean_pp"]
        lo_rn = pt_live["matched_nrem"]["ci_lo_pp"]
        hi_rn = pt_live["matched_nrem"]["ci_hi_pp"]
        p_rn_h = pt_live["matched_nrem"]["holm_p"]
        pos_rn = int(pt_live["matched_nrem"].get("positive") or pos_rn_calc)
    else:
        m_rn, lo_rn, hi_rn = block_bootstrap_ci(d_nrem, seed=42 + seed_offset)
        p_rn_h = p_rn_h_calc
        pos_rn = pos_rn_calc

    if best_ed in pt_live:
        m_ed = pt_live[best_ed]["mean_pp"]
        lo_ed = pt_live[best_ed]["ci_lo_pp"]
        hi_ed = pt_live[best_ed]["ci_hi_pp"]
        p_ed_h = pt_live[best_ed]["holm_p"]
        pos_ed = int(pt_live[best_ed].get("positive") or pos_ed_calc)
    else:
        m_ed, lo_ed, hi_ed = block_bootstrap_ci(d_ed, seed=43 + seed_offset)
        p_ed_h = p_ed_h_calc
        pos_ed = pos_ed_calc

    rem_ref_vals = [b["arms"]["intact_rem"]["contrastive_reference_bytes"] for b in blocks if b["arms"]["intact_rem"]["contrastive_reference_bytes"] > 0]
    ref_arm = "chainedit" if ("chainedit" in data.get("present_arms", []) and any(b["arms"]["chainedit"]["contrastive_reference_bytes"] > 0 for b in blocks)) else best_ed
    ed_ref_vals = [b["arms"][ref_arm]["contrastive_reference_bytes"] for b in blocks if b["arms"][ref_arm]["contrastive_reference_bytes"] > 0]
    state_ratio = 0.0
    if rem_ref_vals and ed_ref_vals:
        rem_b = sum(rem_ref_vals) / float(len(rem_ref_vals))
        ed_b = sum(ed_ref_vals) / float(len(ed_ref_vals))
        if rem_b > 0:
            state_ratio = ed_b / rem_b

    n_total = sum(int(b.get("n_edits", data["edits_per_block"])) for b in blocks)
    has_lc = all(b["arms"]["intact_rem"]["has_foil_lost_correct"] > 0.5 for b in blocks) and all(
        b["arms"]["matched_nrem"]["has_foil_lost_correct"] > 0.5 for b in blocks
    )
    lc_rem_n = int(round(sum(b["arms"]["intact_rem"]["foil_lost_correct_count"] for b in blocks)))
    lc_nrem_n = int(round(sum(b["arms"]["matched_nrem"]["foil_lost_correct_count"] for b in blocks)))
    lc_rem_pct = 100.0 * lc_rem_n / float(max(1, n_total)) if has_lc else 0.0
    lc_nrem_pct = 100.0 * lc_nrem_n / float(max(1, n_total)) if has_lc else 0.0

    rem_loc_m, _ = mean_sd([b["arms"]["intact_rem"]["locality"] for b in blocks])
    ed_loc_m, _ = mean_sd([b["arms"][best_ed]["locality"] for b in blocks])

    return {
        "d_nrem": d_nrem,
        "d_ed": d_ed,
        "m_rn": m_rn,
        "lo_rn": lo_rn,
        "hi_rn": hi_rn,
        "p_rn_h": p_rn_h,
        "pos_rn": pos_rn,
        "m_ed": m_ed,
        "lo_ed": lo_ed,
        "hi_ed": hi_ed,
        "p_ed_h": p_ed_h,
        "pos_ed": pos_ed,
        "loc_diff_ed": rem_loc_m - ed_loc_m,
        "state_ratio": state_ratio,
        "n_total": n_total,
        "has_lc": has_lc,
        "lc_rem_n": lc_rem_n,
        "lc_nrem_n": lc_nrem_n,
        "lc_rem_pct": lc_rem_pct,
        "lc_nrem_pct": lc_nrem_pct,
        "n_b": n_b,
    }


def plot_mquake_real_rem(raw_data: dict[str, Any], out_dir: Path, stem: str = "fig_mquake_real_rem") -> tuple[Path, Path]:
    """Render 4-panel publication figure for Wave 6B MQuAKE-Remastered Blind Propagation."""
    data = normalize_mquake_data(raw_data)
    blocks = data["blocks"]
    n_b = len(blocks)
    best_ed = data["strongest_editor"]
    best_ed_label = {"memit": "MEMIT", "chainedit": "Iter. Self-Edit", "replay_lora": "Replay-LoRA"}[best_ed]
    mock_suffix = " [MOCK SELF-TEST]" if data["is_mock"] else ""

    def _vals(arm: str, key: str) -> list[float]:
        return [b["arms"][arm][key] for b in blocks]

    np = _require_np()
    plt = _require_plt()
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.0))
    fig.subplots_adjust(wspace=0.25, hspace=0.38, top=0.90)
    is_dev_only = n_b == 1 and blocks[0]["block_id"].upper() == "DEV"
    blk_phrase = (
        f"Dev Calibration Block x {data['edits_per_block']} Edits"
        if is_dev_only
        else f"{n_b} Disjoint Block{'s' if n_b != 1 else ''} x {data['edits_per_block']} Edits"
    )
    fig.suptitle(
        f"Blind Propagation of Real Factual Edits on MQuAKE-Remastered ({data['model']}, "
        f"{blk_phrase}){mock_suffix}",
        y=0.97,
    )

    # ------------------------------------------------------------------
    # Panel A: All-Origin Both-Paraphrase EM Across Evaluated Arms
    # ------------------------------------------------------------------
    present = set(data["present_arms"])
    active_a = [c for c in MQUAKE_ARM_ORDER if c[0] in present] or list(MQUAKE_ARM_ORDER)
    ax = axes[0, 0]
    ax_x = np.arange(len(active_a))
    means_a, sds_a = [], []
    for i, (key, _lbl, col) in enumerate(active_a):
        vals = _vals(key, "both_para_em")
        m, s = mean_sd(vals)
        means_a.append(m)
        sds_a.append(s)
        lw = 1.6 if key == "intact_rem" else 0.8
        ax.bar(
            ax_x[i], m, width=0.62, yerr=s if n_b > 1 else None, capsize=3.2, color=col,
            alpha=0.96 if key == "intact_rem" else 0.85,
            edgecolor="#0f172a", linewidth=lw, zorder=3,
            error_kw={"elinewidth": 1.05, "ecolor": "#0f172a"},
        )
        if n_b > 1:
            _overlay_dots(ax, float(ax_x[i]), vals, color="#0f172a", spread=0.14, size=14.0)
        top_y = max(m + (s if n_b > 1 else 0.0), max(vals) if vals else 0.0)
        ax.text(ax_x[i], top_y + 2.2, f"{m:.1f}%", ha="center", va="bottom", fontsize=7.7, fontweight="bold")

    stats = _mquake_summary_stats(data, seed_offset=0)
    m_rn, lo_rn, hi_rn, p_rn_h, pos_rn = (
        stats["m_rn"], stats["lo_rn"], stats["hi_rn"], stats["p_rn_h"], stats["pos_rn"]
    )
    m_ed, lo_ed, hi_ed, p_ed_h = stats["m_ed"], stats["lo_ed"], stats["hi_ed"], stats["p_ed_h"]
    state_tag = f" ({stats['state_ratio']:.2f}x less contrastive ref bytes)" if stats["state_ratio"] >= 2.0 else ""
    gate_met = data.get("primary_criteria_met")
    gate_tag = " [primary gate missed]" if (gate_met is False or (gate_met is None and n_b > 1 and (m_ed < 10.0 or p_ed_h >= 0.05))) else ""
    if n_b > 1:
        callout_a = (
            f"REM vs NREM: {m_rn:+.1f} pp ({pos_rn}/{n_b} blks, p_Holm={_fmt_p(p_rn_h)})\n"
            f"vs {best_ed_label}: {m_ed:+.1f} pp EM{gate_tag}\n"
            f"Loc vs {best_ed_label}: {stats['loc_diff_ed']:+.1f} pp{state_tag}"
        )
    else:
        callout_a = (
            f"REM vs NREM: {m_rn:+.1f} pp ({stats['n_total']} edits)\n"
            f"vs {best_ed_label}: {m_ed:+.1f} pp EM, {stats['loc_diff_ed']:+.1f} pp Loc{state_tag}"
        )
    ax.text(
        0.02, 0.96,
        callout_a,
        transform=ax.transAxes, ha="left", va="top", fontsize=6.7, fontweight="bold",
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#f0fdfa", "edgecolor": WAVE6_COLORS["intact_rem"], "alpha": 0.96},
    )
    ax.set_xticks(ax_x)
    ax.set_xticklabels([c[1] for c in active_a], fontsize=8.0)
    ax.set_ylabel("All-Origin Both-Paraphrase EM (%)")
    top_a = max(max(_vals(k, "both_para_em")) for k, _, _ in active_a)
    ax.set_ylim(0, min(128.0, max(top_a, max(m + (s if n_b > 1 else 0.0) for m, s in zip(means_a, sds_a))) + 32.0))
    panel_a_stat = "Single Dev Block" if is_dev_only else (f"{n_b}-Block Mean +/- SD" if n_b > 1 else "1 Block")
    ax.set_title(f"A. All-Origin Both-Paraphrase EM ({panel_a_stat})")
    ax.grid(axis="y", color=WAVE6_COLORS["grid"], linewidth=0.7, zorder=0)

    # ------------------------------------------------------------------
    # Panel B: Temporal vs. Counterfactual Strata Breakdown
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    strata_arms = [
        x for x in (
            ("matched_nrem", "Matched\nNREM"),
            ("memit", "MEMIT"),
            ("chainedit", "Iter.\nSelf-Edit"),
            ("replay_lora", "Replay-\nLoRA"),
            ("intact_rem", "REM-\nWONM"),
        )
        if x[0] in present
    ]
    bx = np.arange(len(strata_arms))
    bw = 0.34
    t_means, t_sds, t_lists = [], [], []
    cf_means, cf_sds, cf_lists = [], [], []
    for key, _lbl in strata_arms:
        vt = _vals(key, "temporal_em")
        vc = _vals(key, "counterfactual_em")
        mt, st = mean_sd(vt)
        mc, sc = mean_sd(vc)
        t_means.append(mt); t_sds.append(st); t_lists.append(vt)
        cf_means.append(mc); cf_sds.append(sc); cf_lists.append(vc)

    ax.bar(
        bx - bw / 2, t_means, bw, yerr=t_sds if n_b > 1 else None, capsize=3, color=WAVE6_COLORS["temporal"], alpha=0.92,
        edgecolor="#0f172a", linewidth=0.8, label="Temporal (6/blk)", zorder=3,
        error_kw={"elinewidth": 1.0, "ecolor": "#0f172a"},
    )
    ax.bar(
        bx + bw / 2, cf_means, bw, yerr=cf_sds if n_b > 1 else None, capsize=3, color=WAVE6_COLORS["counterfactual"], alpha=0.82,
        hatch="///", edgecolor="#0f172a", linewidth=0.8, label="Counterfactual (6/blk)", zorder=3,
        error_kw={"elinewidth": 1.0, "ecolor": "#0f172a"},
    )
    max_b_top = 0.0
    for i in range(len(strata_arms)):
        if n_b > 1:
            _overlay_dots(ax, float(bx[i] - bw / 2), t_lists[i], color="#0f172a", spread=0.06, size=13.0)
            _overlay_dots(ax, float(bx[i] + bw / 2), cf_lists[i], color="#0f172a", spread=0.06, size=13.0)
        ty = max(t_means[i] + (t_sds[i] if n_b > 1 else 0.0), max(t_lists[i]) if t_lists[i] else 0.0)
        cy = max(cf_means[i] + (cf_sds[i] if n_b > 1 else 0.0), max(cf_lists[i]) if cf_lists[i] else 0.0)
        max_b_top = max(max_b_top, ty, cy)
        ax.text(bx[i] - bw / 2, ty + 2.0, f"{t_means[i]:.0f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
        ax.text(bx[i] + bw / 2, cy + 2.0, f"{cf_means[i]:.0f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold")

    ax.text(
        0.02, 0.96,
        f"REM vs NREM Gains:\nTemp {t_means[-1] - t_means[0]:+.1f} pp | CF {cf_means[-1] - cf_means[0]:+.1f} pp",
        transform=ax.transAxes, ha="left", va="top", fontsize=7.3, fontweight="bold",
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#f8fafc", "edgecolor": WAVE6_COLORS["temporal"], "alpha": 0.96},
    )
    ax.set_xticks(bx)
    ax.set_xticklabels([c[1] for c in strata_arms], fontsize=8.2)
    ax.set_ylabel("Both-Paraphrase EM by Stratum (%)")
    ax.set_ylim(0, min(130.0, max_b_top + 32.0))
    ax.set_title(f"B. Temporal vs. Counterfactual Strata ({n_b * (data['edits_per_block'] // 2)} Edits Each)")
    ax.grid(axis="y", color=WAVE6_COLORS["grid"], linewidth=0.7, zorder=0)
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=7.1)

    # ------------------------------------------------------------------
    # Panel C: 1-Hop Efficacy vs. Unrelated Locality & Foil Safety
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    loc_arms = [
        x for x in (
            ("base", "Base"),
            ("matched_nrem", "Matched\nNREM"),
            ("memit", "MEMIT"),
            ("chainedit", "Iter.\nSelf-Edit"),
            ("replay_lora", "Replay-\nLoRA"),
            ("intact_rem", "REM-\nWONM"),
        )
        if x[0] in present
    ]
    cx = np.arange(len(loc_arms))
    bw_c = 0.34
    eff_m, eff_s, eff_l = [], [], []
    loc_m, loc_s, loc_l = [], [], []
    for key, _lbl in loc_arms:
        ve = _vals(key, "one_hop_efficacy")
        vl = _vals(key, "locality")
        me, se = mean_sd(ve)
        ml, sl = mean_sd(vl)
        eff_m.append(me); eff_s.append(se); eff_l.append(ve)
        loc_m.append(ml); loc_s.append(sl); loc_l.append(vl)

    ax.bar(
        cx - bw_c / 2, eff_m, bw_c, yerr=eff_s if n_b > 1 else None, capsize=3, color=WAVE6_COLORS["efficacy"], alpha=0.88,
        edgecolor="#0f172a", linewidth=0.8, label="1-Hop Efficacy", zorder=3,
        error_kw={"elinewidth": 1.0, "ecolor": "#0f172a"},
    )
    ax.bar(
        cx + bw_c / 2, loc_m, bw_c, yerr=loc_s if n_b > 1 else None, capsize=3, color=WAVE6_COLORS["locality"], alpha=0.88,
        edgecolor="#0f172a", linewidth=0.8, label="Unrelated Locality", zorder=3,
        error_kw={"elinewidth": 1.0, "ecolor": "#0f172a"},
    )
    base_loc = loc_m[0]
    loc_floor = base_loc - 2.0
    ax.axhline(loc_floor, color=WAVE6_COLORS["threshold_green"], linestyle="--", linewidth=1.2, zorder=4, label=f"Locality floor ({loc_floor:.1f}%)")
    lbl_bbox = {"boxstyle": "round,pad=0.06", "facecolor": "white", "edgecolor": "none", "alpha": 0.90}
    for i in range(len(loc_arms)):
        ey = eff_m[i] + (eff_s[i] if n_b > 1 else 0.0) + 1.6
        ly = loc_m[i] + (loc_s[i] if n_b > 1 else 0.0) + 1.6
        if loc_floor - 5.5 < ey < loc_floor + 2.0 and eff_m[i] >= loc_floor - 7.5:
            ey = loc_floor + 2.4
        if loc_floor - 5.5 < ly < loc_floor + 2.0 and loc_m[i] >= loc_floor - 7.5:
            ly = loc_floor + 2.4
        ax.text(cx[i] - bw_c / 2, ey, f"{eff_m[i]:.0f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", zorder=6, bbox=lbl_bbox)
        ax.text(cx[i] + bw_c / 2, ly, f"{loc_m[i]:.0f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", zorder=6, bbox=lbl_bbox)

    other_1hop = [mean_sd(_vals(k, "one_hop_efficacy"))[0] for k in present if k not in ("base", "intact_rem")]
    best_other_1hop = max(other_1hop) if other_1hop else eff_m[0]
    rem_1hop_gap = eff_m[-1] - best_other_1hop
    rem_loc_drop = loc_m[-1] - base_loc
    foil_rem, _ = mean_sd(_vals("intact_rem", "foil_false_accept"))
    foil_nrem, _ = mean_sd(_vals("matched_nrem", "foil_false_accept"))
    if stats["has_lc"]:
        foil_line = (
            f"Foil Lost-Correct: REM {stats['lc_rem_pct']:.1f}% ({stats['lc_rem_n']}/{stats['n_total']}) "
            f"vs NREM {stats['lc_nrem_pct']:.1f}% ({stats['lc_nrem_n']}/{stats['n_total']})"
        )
    else:
        foil_line = f"Foil False-Change: REM {foil_rem:.1f}% vs NREM {foil_nrem:.1f}%"

    if "chainedit" in present:
        iter_loc, _ = mean_sd(_vals("chainedit", "locality"))
        nrem_loc, _ = mean_sd(_vals("matched_nrem", "locality"))
        callout_c = (
            f"Loc: REM {loc_m[-1]:.1f}% vs NREM {nrem_loc:.1f}% / Iter.SE {iter_loc:.1f}% ({loc_m[-1] - iter_loc:+.1f} pp)\n"
            f"1-Hop vs Best: {rem_1hop_gap:+.1f} pp | Loc vs Base: {rem_loc_drop:+.1f} pp\n"
            f"{foil_line}"
        )
    else:
        callout_c = (
            f"1-Hop vs Best: {rem_1hop_gap:+.1f} pp (>=-3 pp) | Loc: {rem_loc_drop:+.1f} pp (>=-2 pp)\n"
            f"{foil_line}"
        )
    ax.text(
        0.98, 0.97,
        callout_c,
        transform=ax.transAxes, ha="right", va="top", fontsize=6.4, fontweight="bold",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1", "alpha": 0.96},
    )
    ax.set_xticks(cx)
    ax.set_xticklabels([c[1] for c in loc_arms], fontsize=8.0)
    ax.set_ylabel("Accuracy / Exact Match (%)")
    ax.set_ylim(0, 144)
    ax.set_title("C. 1-Hop Efficacy, Unrelated Locality & Foil Safety")
    ax.grid(axis="y", color=WAVE6_COLORS["grid"], linewidth=0.7, zorder=0)
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.9, ncol=1)

    # ------------------------------------------------------------------
    # Panel D: Paired Per-Block Gains + 95% Block Bootstrap CI & Holm Sign Tests
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    b_labels = [b["block_id"] for b in blocks]
    d_nrem = stats["d_nrem"]
    d_ed = stats["d_ed"]

    dx = np.arange(n_b)
    bw_d = 0.28 if n_b == 1 else 0.36
    ax.bar(dx - bw_d / 2, d_nrem, bw_d, color=WAVE6_COLORS["intact_rem"], alpha=0.92, edgecolor="#0f172a", linewidth=0.7, label="REM - NREM", zorder=3)
    ax.bar(dx + bw_d / 2, d_ed, bw_d, color=WAVE6_COLORS["chainedit"], alpha=0.86, edgecolor="#0f172a", linewidth=0.7, label=f"REM - {best_ed_label}", zorder=3)

    if n_b <= 4:
        for i in range(n_b):
            for x_pos, val in ((dx[i] - bw_d / 2, d_nrem[i]), (dx[i] + bw_d / 2, d_ed[i])):
                va = "bottom" if val >= 0 else "top"
                off = 1.6 if val >= 0 else -1.6
                ax.text(x_pos, val + off, f"{val:+.1f}", ha="center", va=va, fontsize=7.4, fontweight="bold", zorder=6)

    ax.axhline(0.0, color="#0f172a", linewidth=0.8, zorder=2)
    ax.axhline(15.0, color=WAVE6_COLORS["intact_rem"], linestyle="--", linewidth=1.05, alpha=0.85, zorder=2)
    ax.axhline(10.0, color=WAVE6_COLORS["chainedit"], linestyle=":", linewidth=1.15, alpha=0.85, zorder=2)

    gate_note = "\nPrimary >=10 pp gate missed (exploratory)" if gate_tag else ""
    ax.text(
        0.98, 0.97,
        f"vs NREM: {m_rn:+.1f} pp, CI [{lo_rn:+.1f}, {hi_rn:+.1f}] (p_H={_fmt_p(p_rn_h)})\n"
        f"vs {best_ed_label}: {m_ed:+.1f} pp, CI [{lo_ed:+.1f}, {hi_ed:+.1f}] (p_H={_fmt_p(p_ed_h)}){gate_note}",
        transform=ax.transAxes, ha="right", va="top", fontsize=6.1, fontweight="bold",
        bbox={"boxstyle": "round,pad=0.24", "facecolor": "#f8fafc", "edgecolor": "#94a3b8", "alpha": 0.96},
    )
    ax.set_xticks(dx)
    ax.set_xticklabels(b_labels, fontsize=8.2)
    if n_b == 1:
        ax.set_xlim(-0.85, 0.85)
    ax.set_ylabel("Paired Both-Paraphrase EM Gain (pp)")
    ymax_d = max(max(d_nrem + d_ed) + 38.0, 56.0)
    ymin_d = min(min(d_nrem + d_ed) - 10.0, -5.0)
    ax.set_ylim(ymin_d, ymax_d)
    ax.set_title("D. Paired Per-Block Gains (95% Block Bootstrap CI + Holm Sign Test)")
    ax.grid(axis="y", color=WAVE6_COLORS["grid"], linewidth=0.7, zorder=0)
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.4)

    return save_fig(fig, out_dir, stem)


def plot_mquake_real_rem_dual(
    raw_primary: dict[str, Any],
    raw_secondary: dict[str, Any],
    out_dir: Path,
    stem: str = "fig_mquake_real_rem_dual",
) -> tuple[Path, Path]:
    """
    Render a museum-grade 2x3 dual-family MQuAKE-Remastered side-by-side figure
    (Row 1: primary backbone e.g. SmolLM2-1.7B, Row 2: secondary backbone e.g.
    Qwen3-4B; 96 distinct edits in 8 shared blocks evaluated on two models =
    192 model-by-edit observations once bank seals, block IDs, and origin sets match).
    """
    d1 = normalize_mquake_data(raw_primary)
    d2 = normalize_mquake_data(raw_secondary)
    m1 = _short_model_name(d1["model"])
    m2 = _short_model_name(d2["model"])
    n1, n2 = len(d1["blocks"]), len(d2["blocks"])
    e1, e2 = sum(b["n_edits"] for b in d1["blocks"]), sum(b["n_edits"] for b in d2["blocks"])
    is_mock = d1["is_mock"] or d2["is_mock"]
    mock_suffix = " [MOCK SELF-TEST]" if is_mock else ""

    is_dev_1 = n1 == 1 and d1["blocks"][0]["block_id"].upper() == "DEV"
    is_dev_2 = n2 == 1 and d2["blocks"][0]["block_id"].upper() == "DEV"
    same_blocks = [b["block_id"] for b in d1["blocks"]] == [b["block_id"] for b in d2["blocks"]]
    seal1, seal2 = d1.get("bundle_seal", ""), d2.get("bundle_seal", "")
    orig1 = [b.get("origin_ids", ()) for b in d1["blocks"]]
    orig2 = [b.get("origin_ids", ()) for b in d2["blocks"]]
    has_live_seals = bool(seal1 or seal2)
    has_live_origins = any(orig1) or any(orig2)
    seals_match = (seal1 == seal2 and bool(seal1)) if (has_live_seals or not is_mock) else True
    origins_match = (orig1 == orig2 and all(orig1)) if (has_live_origins or not is_mock) else True
    verified_shared = same_blocks and e1 == e2 and seals_match and origins_match

    _num_words = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten", 12: "twelve"}
    n1_word = _num_words.get(n1, str(n1))
    b_ids = [str(b["block_id"]) for b in d1["blocks"]]
    if len(b_ids) > 1 and all(bid.upper().startswith("B") and bid[1:].isdigit() for bid in b_ids):
        blk_span = f" (Blocks {b_ids[0][1:]}-{b_ids[-1][1:]})"
    else:
        blk_span = ""

    if verified_shared and is_dev_1 and is_dev_2:
        scope_line = f"{e1} distinct dev edits, evaluated on two models ({e1 + e2} model-by-edit observations)"
    elif verified_shared:
        scope_line = f"{e1} distinct edits in {n1_word} shared blocks{blk_span}, evaluated on two models ({e1 + e2} model-by-edit observations)"
    else:
        scope_line = f"{n1}+{n2} blocks ({e1}+{e2} model-by-edit observations)"

    np = _require_np()
    plt = _require_plt()
    fig, axes = plt.subplots(2, 3, figsize=(16.8, 9.4))
    fig.subplots_adjust(wspace=0.24, hspace=0.40, top=0.875)
    fig.suptitle(
        f"Dual-Family Blind Propagation on MQuAKE-Remastered ({m1} + {m2}){mock_suffix}\n{scope_line}",
        y=0.968,
        fontsize=11.8,
        linespacing=1.28,
    )

    row_specs = [
        (0, d1, m1, ("A", "B", "C")),
        (1, d2, m2, ("D", "E", "F")),
    ]
    lbl_bbox = {"boxstyle": "round,pad=0.06", "facecolor": "white", "edgecolor": "none", "alpha": 0.90}

    for r_idx, data, m_short, (p_a, p_b, p_c) in row_specs:
        blocks = data["blocks"]
        n_b = len(blocks)
        best_ed = data["strongest_editor"]
        best_ed_label = {"memit": "MEMIT", "chainedit": "Iter.SE", "replay_lora": "Replay-LoRA"}[best_ed]
        present = set(data["present_arms"])
        is_dev_only = n_b == 1 and blocks[0]["block_id"].upper() == "DEV"

        def _vals(arm: str, key: str, _blocks: list[dict[str, Any]] = blocks) -> list[float]:
            return [b["arms"][arm][key] for b in _blocks]

        # Paired inference, contrastive state ratio & exact foil lost-correct stats
        stats = _mquake_summary_stats(data, seed_offset=r_idx)
        m_rn, p_rn_h, pos_rn = stats["m_rn"], stats["p_rn_h"], stats["pos_rn"]
        m_ed = stats["m_ed"]

        # ---- Col 0: All-Origin Both-Paraphrase EM (All 7 Arms) ----
        ax = axes[r_idx, 0]
        active_a = [c for c in MQUAKE_ARM_ORDER if c[0] in present] or list(MQUAKE_ARM_ORDER)
        ax_x = np.arange(len(active_a))
        means_a, sds_a = [], []
        for i, (key, _lbl, col) in enumerate(active_a):
            vals = _vals(key, "both_para_em")
            mv, sv = mean_sd(vals)
            means_a.append(mv)
            sds_a.append(sv)
            ax.bar(
                ax_x[i], mv, width=0.62, yerr=sv if n_b > 1 else None, capsize=2.8, color=col,
                alpha=0.96 if key == "intact_rem" else 0.85,
                edgecolor="#0f172a", linewidth=1.5 if key == "intact_rem" else 0.75, zorder=3,
                error_kw={"elinewidth": 1.0, "ecolor": "#0f172a"},
            )
            if n_b > 1:
                _overlay_dots(ax, float(ax_x[i]), vals, color="#0f172a", spread=0.14, size=12.5)
            top_y = max(mv + (sv if n_b > 1 else 0.0), max(vals) if vals else 0.0)
            ax.text(ax_x[i], top_y + 2.0, f"{mv:.1f}%", ha="center", va="bottom", fontsize=7.1, fontweight="bold", zorder=6)

        state_nl = f"\nContrastive ref vs Iter.SE: {stats['state_ratio']:.2f}x smaller" if stats["state_ratio"] >= 2.0 else ""
        gate_met = data.get("primary_criteria_met")
        gate_missed = gate_met is False or (gate_met is None and n_b > 1 and (m_ed < 10.0 or stats["p_ed_h"] >= 0.05))
        if n_b > 1:
            gate_tag = f" (p_H={_fmt_p(stats['p_ed_h'])}, gate missed)" if gate_missed else f" (p_H={_fmt_p(stats['p_ed_h'])})"
            callout_a = (
                f"REM vs NREM: {m_rn:+.1f} pp ({pos_rn}/{n_b} blk, p_H={_fmt_p(p_rn_h)})\n"
                f"vs {best_ed_label}: {m_ed:+.1f} pp{gate_tag}, {stats['loc_diff_ed']:+.1f} pp Loc{state_nl}"
            )
        else:
            callout_a = (
                f"REM vs NREM: {m_rn:+.1f} pp ({stats['n_total']} edits)\n"
                f"vs {best_ed_label}: {m_ed:+.1f} pp EM, {stats['loc_diff_ed']:+.1f} pp Loc{state_nl}"
            )
        ax.text(
            0.02, 0.97, callout_a, transform=ax.transAxes, ha="left", va="top", fontsize=6.1, fontweight="bold",
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#f0fdfa", "edgecolor": WAVE6_COLORS["intact_rem"], "alpha": 0.96},
        )
        ax.set_xticks(ax_x)
        ax.set_xticklabels([c[1] for c in active_a], fontsize=7.3)
        ax.set_ylabel("All-Origin Both-Para EM (%)", fontsize=8.8)
        top_a = max(max(_vals(k, "both_para_em")) for k, _, _ in active_a)
        ax.set_ylim(0, min(132.0, max(top_a, max(m + (s if n_b > 1 else 0.0) for m, s in zip(means_a, sds_a))) + 38.0))
        stat_tag = "Dev" if is_dev_only else (f"{n_b}B Mean+/-SD" if n_b > 1 else "1B")
        ax.set_title(f"{p_a}. [{m_short}] Both-Para EM ({stat_tag})", fontsize=9.6)
        ax.grid(axis="y", color=WAVE6_COLORS["grid"], linewidth=0.7, zorder=0)

        # ---- Col 1: Temporal vs. Counterfactual Strata ----
        ax = axes[r_idx, 1]
        strata_arms = [
            x_item for x_item in (
                ("matched_nrem", "Matched\nNREM"),
                ("memit", "MEMIT"),
                ("chainedit", "Iter.\nSelf-Edit"),
                ("replay_lora", "Replay-\nLoRA"),
                ("intact_rem", "REM-\nWONM"),
            )
            if x_item[0] in present
        ]
        bx = np.arange(len(strata_arms))
        bw = 0.34
        t_m, t_s, t_l = [], [], []
        cf_m, cf_s, cf_l = [], [], []
        for key, _lbl in strata_arms:
            vt, vc = _vals(key, "temporal_em"), _vals(key, "counterfactual_em")
            mt, st = mean_sd(vt); mc, sc = mean_sd(vc)
            t_m.append(mt); t_s.append(st); t_l.append(vt)
            cf_m.append(mc); cf_s.append(sc); cf_l.append(vc)

        ax.bar(
            bx - bw / 2, t_m, bw, yerr=t_s if n_b > 1 else None, capsize=2.8, color=WAVE6_COLORS["temporal"], alpha=0.92,
            edgecolor="#0f172a", linewidth=0.75, label="Temporal", zorder=3,
            error_kw={"elinewidth": 0.95, "ecolor": "#0f172a"},
        )
        ax.bar(
            bx + bw / 2, cf_m, bw, yerr=cf_s if n_b > 1 else None, capsize=2.8, color=WAVE6_COLORS["counterfactual"], alpha=0.82,
            hatch="///", edgecolor="#0f172a", linewidth=0.75, label="Counterfactual", zorder=3,
            error_kw={"elinewidth": 0.95, "ecolor": "#0f172a"},
        )
        max_b_top = 0.0
        for i in range(len(strata_arms)):
            if n_b > 1:
                _overlay_dots(ax, float(bx[i] - bw / 2), t_l[i], color="#0f172a", spread=0.06, size=11.5)
                _overlay_dots(ax, float(bx[i] + bw / 2), cf_l[i], color="#0f172a", spread=0.06, size=11.5)
            ty = max(t_m[i] + (t_s[i] if n_b > 1 else 0.0), max(t_l[i]) if t_l[i] else 0.0)
            cy = max(cf_m[i] + (cf_s[i] if n_b > 1 else 0.0), max(cf_l[i]) if cf_l[i] else 0.0)
            max_b_top = max(max_b_top, ty, cy)
            ax.text(bx[i] - bw / 2, ty + 1.8, f"{t_m[i]:.0f}%", ha="center", va="bottom", fontsize=6.9, fontweight="bold")
            ax.text(bx[i] + bw / 2, cy + 1.8, f"{cf_m[i]:.0f}%", ha="center", va="bottom", fontsize=6.9, fontweight="bold")

        ax.text(
            0.02, 0.97,
            f"REM vs NREM Gains:\nTemp {t_m[-1] - t_m[0]:+.1f} pp | CF {cf_m[-1] - cf_m[0]:+.1f} pp",
            transform=ax.transAxes, ha="left", va="top", fontsize=6.9, fontweight="bold",
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#f8fafc", "edgecolor": WAVE6_COLORS["temporal"], "alpha": 0.96},
        )
        ax.set_xticks(bx)
        ax.set_xticklabels([c[1] for c in strata_arms], fontsize=7.6)
        ax.set_ylabel("Stratum Both-Para EM (%)", fontsize=8.8)
        ax.set_ylim(0, min(136.0, max_b_top + 38.0))
        ax.set_title(f"{p_b}. [{m_short}] Temporal vs. CF ({n_b * (data['edits_per_block'] // 2)}/Stratum)", fontsize=9.6)
        ax.grid(axis="y", color=WAVE6_COLORS["grid"], linewidth=0.7, zorder=0)
        ax.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=6.8)

        # ---- Col 2: 1-Hop Efficacy, Unrelated Locality & Foil Safety ----
        ax = axes[r_idx, 2]
        loc_arms = [
            x_item for x_item in (
                ("base", "Base"),
                ("matched_nrem", "Matched\nNREM"),
                ("memit", "MEMIT"),
                ("chainedit", "Iter.\nSelf-Edit"),
                ("replay_lora", "Replay-\nLoRA"),
                ("intact_rem", "REM-\nWONM"),
            )
            if x_item[0] in present
        ]
        cx = np.arange(len(loc_arms))
        bw_c = 0.34
        eff_m, eff_s = [], []
        loc_m, loc_s = [], []
        for key, _lbl in loc_arms:
            me, se = mean_sd(_vals(key, "one_hop_efficacy"))
            ml, sl = mean_sd(_vals(key, "locality"))
            eff_m.append(me); eff_s.append(se)
            loc_m.append(ml); loc_s.append(sl)

        ax.bar(
            cx - bw_c / 2, eff_m, bw_c, yerr=eff_s if n_b > 1 else None, capsize=2.8, color=WAVE6_COLORS["efficacy"], alpha=0.88,
            edgecolor="#0f172a", linewidth=0.75, label="1-Hop", zorder=3,
            error_kw={"elinewidth": 0.95, "ecolor": "#0f172a"},
        )
        ax.bar(
            cx + bw_c / 2, loc_m, bw_c, yerr=loc_s if n_b > 1 else None, capsize=2.8, color=WAVE6_COLORS["locality"], alpha=0.88,
            edgecolor="#0f172a", linewidth=0.75, label="Locality", zorder=3,
            error_kw={"elinewidth": 0.95, "ecolor": "#0f172a"},
        )
        base_loc = loc_m[0]
        loc_floor = base_loc - 2.0
        ax.axhline(loc_floor, color=WAVE6_COLORS["threshold_green"], linestyle="--", linewidth=1.15, zorder=4, label=f"Floor ({loc_floor:.0f}%)")
        for i in range(len(loc_arms)):
            ey = eff_m[i] + (eff_s[i] if n_b > 1 else 0.0) + 1.6
            ly = loc_m[i] + (loc_s[i] if n_b > 1 else 0.0) + 1.6
            if loc_floor - 5.5 < ey < loc_floor + 2.0 and eff_m[i] >= loc_floor - 7.5:
                ey = loc_floor + 2.4
            if loc_floor - 5.5 < ly < loc_floor + 2.0 and loc_m[i] >= loc_floor - 7.5:
                ly = loc_floor + 2.4
            ax.text(cx[i] - bw_c / 2, ey, f"{eff_m[i]:.0f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold", zorder=6, bbox=lbl_bbox)
            ax.text(cx[i] + bw_c / 2, ly, f"{loc_m[i]:.0f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold", zorder=6, bbox=lbl_bbox)

        other_1hop = [mean_sd(_vals(k, "one_hop_efficacy"))[0] for k in present if k not in ("base", "intact_rem")]
        best_other_1hop = max(other_1hop) if other_1hop else eff_m[0]
        rem_1hop_gap = eff_m[-1] - best_other_1hop
        rem_loc_drop = loc_m[-1] - base_loc
        foil_rem, _ = mean_sd(_vals("intact_rem", "foil_false_accept"))
        foil_nrem, _ = mean_sd(_vals("matched_nrem", "foil_false_accept"))
        if stats["has_lc"]:
            foil_line_d = (
                f"Foil Lost-Correct: REM {stats['lc_rem_pct']:.1f}% ({stats['lc_rem_n']}/{stats['n_total']}) "
                f"vs NREM {stats['lc_nrem_pct']:.1f}% ({stats['lc_nrem_n']}/{stats['n_total']})"
            )
        else:
            foil_line_d = f"Foil False-Change: REM {foil_rem:.1f}% vs NREM {foil_nrem:.1f}%"

        if "chainedit" in present:
            iter_loc, _ = mean_sd(_vals("chainedit", "locality"))
            callout_c = (
                f"Loc: REM {loc_m[-1]:.1f}% vs Iter.SE {iter_loc:.1f}% ({loc_m[-1] - iter_loc:+.1f} pp)\n"
                f"vs Base {rem_loc_drop:+.1f} pp | 1-Hop {rem_1hop_gap:+.1f} pp\n"
                f"{foil_line_d}"
            )
        else:
            callout_c = (
                f"1-Hop vs Best: {rem_1hop_gap:+.1f} pp | Loc: {rem_loc_drop:+.1f} pp\n"
                f"{foil_line_d}"
            )
        ax.text(
            0.98, 0.97, callout_c, transform=ax.transAxes, ha="right", va="top", fontsize=5.9, fontweight="bold",
            bbox={"boxstyle": "round,pad=0.23", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1", "alpha": 0.96},
        )
        ax.set_xticks(cx)
        ax.set_xticklabels([c[1] for c in loc_arms], fontsize=7.4)
        ax.set_ylabel("Accuracy / EM (%)", fontsize=8.8)
        ax.set_ylim(0, 152)
        ax.set_title(f"{p_c}. [{m_short}] 1-Hop, Locality & Foil Safety", fontsize=9.6)
        ax.grid(axis="y", color=WAVE6_COLORS["grid"], linewidth=0.7, zorder=0)
        ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.4, ncol=1)

    return save_fig(fig, out_dir, stem)


# ---------------------------------------------------------------------------
# Controlled 2x2 Zero-Buffer Factorial Interaction & Frontier Plotter
# ---------------------------------------------------------------------------
def plot_zerobuf_factorial(
    raw_data: dict[str, Any],
    out_dir: Path,
    stem: str = "fig_zerobuf_factorial",
) -> tuple[Path, Path]:
    """Render 3-panel 2x2 factorial interaction & Theorem 1 frontier figure from live JSON."""
    trajs = raw_data["trajectories"]
    fe = raw_data["factorial_2x2_effects"]["metrics"]
    pa = raw_data["parity_audit"]
    model_short = str(raw_data.get("model", "SmolLM2-1.7B-Instruct")).split("/")[-1]
    k_ret = int(raw_data.get("k_retain", 160))
    n_steps = int(raw_data.get("expected_opt_steps_per_sleep", 120))
    eff_lr = float(pa["per_cycle"][0]["eff_sleep_lr"])

    def _pt(arm: str) -> dict[str, Any]:
        return trajs[arm]["points"][-1]

    nu, no = _pt("naive_unproj"), _pt("naive_ortho")
    cu, co = _pt("contrastive_unproj"), _pt("contrastive_ortho")
    v1, pu = _pt("v1_hard_c1"), _pt("prompted_upper")

    np = _require_np()
    plt = _require_plt()
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.95))
    fig.subplots_adjust(wspace=0.28, top=0.82, bottom=0.14)
    n_viol = len(pa.get("violations") or [])
    fact_arms = pa.get("present_factorial_arms") or ["naive_unproj", "naive_ortho", "contrastive_unproj", "contrastive_ortho"]
    fact_prompt_b = max(int((trajs.get(a) or {}).get("stored_prompt_bytes", 0) or 0) for a in fact_arms)
    oracle_prompt_b = int((trajs.get("prompted_upper") or {}).get("stored_prompt_bytes", 0) or 0)
    seed_val = raw_data.get("seed", 42)
    fig.suptitle(
        f"Controlled 2x2 Zero-Buffer Factorial ({model_short}, N={raw_data['n_total']}, Seed {seed_val}, "
        f"4 Cells at {fact_prompt_b} B Prompts, K={k_ret}, {n_steps} St./Sleep, eff_lr={eff_lr:.4e})",
        y=0.96, fontsize=10.6,
    )

    xs = np.array([0.0, 1.0])
    x_lbls = ["Naive\nSelection", "Contrastive\nSelection"]

    # ---- Panel A: Novel-Fact Plasticity (NEW F1 & Oldest-Cycle C1) ----
    ax = axes[0]
    unproj_new = [float(nu["new_f1"]), float(cu["new_f1"])]
    ortho_new = [float(no["new_f1"]), float(co["new_f1"])]
    unproj_c1 = [float(nu["cycle_f1s"]["cycle1_f1"]), float(cu["cycle_f1s"]["cycle1_f1"])]
    ortho_c1 = [float(no["cycle_f1s"]["cycle1_f1"]), float(co["cycle_f1s"]["cycle1_f1"])]

    ax.plot(xs, unproj_new, "o-", color=WAVE6_COLORS["matched_nrem"], lw=2.4, ms=7.5, label="Unprojected NEW F1", zorder=4)
    ax.plot(xs, ortho_new, "s-", color=WAVE6_COLORS["intact_rem"], lw=2.4, ms=7.2, label=r"Ortho ($P_\perp$) NEW F1", zorder=4)
    ax.plot(xs, unproj_c1, "o--", color=WAVE6_COLORS["matched_nrem"], lw=1.8, ms=6.2, alpha=0.80, label="Unprojected C1 F1", zorder=3)
    ax.plot(xs, ortho_c1, "s--", color=WAVE6_COLORS["intact_rem"], lw=1.8, ms=6.0, alpha=0.80, label=r"Ortho ($P_\perp$) C1 F1", zorder=3)
    ax.axhline(float(v1["new_f1"]), color="#64748b", ls=":", lw=1.25, zorder=2, label=f"v1_hard_c1 NEW ({v1['new_f1']:.1f}%, C3 wall)")

    ax.annotate(f"{unproj_new[0]:.2f}%", (0.0, unproj_new[0]), xytext=(-6, 7), textcoords="offset points", ha="right", fontsize=7.6, fontweight="bold", color="#92400e")
    ax.annotate(f"{unproj_new[1]:.2f}%", (1.0, unproj_new[1]), xytext=(6, 7), textcoords="offset points", ha="left", fontsize=7.6, fontweight="bold", color="#92400e")
    ax.annotate(f"{ortho_new[0]:.2f}%", (0.0, ortho_new[0]), xytext=(-6, -12), textcoords="offset points", ha="right", fontsize=7.6, fontweight="bold", color="#065f46")
    ax.annotate(f"{ortho_new[1]:.2f}%", (1.0, ortho_new[1]), xytext=(6, -12), textcoords="offset points", ha="left", fontsize=7.6, fontweight="bold", color="#065f46")

    ax.annotate(f"{unproj_c1[0]:.2f}%", (0.0, unproj_c1[0]), xytext=(-6, 5), textcoords="offset points", ha="right", fontsize=7.2, fontweight="bold", color="#b45309")
    ax.annotate(f"{unproj_c1[1]:.2f}%", (1.0, unproj_c1[1]), xytext=(6, 5), textcoords="offset points", ha="left", fontsize=7.2, fontweight="bold", color="#b45309")
    ax.annotate(f"{ortho_c1[0]:.2f}%", (0.0, ortho_c1[0]), xytext=(-6, -11), textcoords="offset points", ha="right", fontsize=7.2, fontweight="bold", color="#0f766e")
    ax.annotate(f"{ortho_c1[1]:.2f}%", (1.0, ortho_c1[1]), xytext=(6, -11), textcoords="offset points", ha="left", fontsize=7.2, fontweight="bold", color="#0f766e")

    ax.text(
        0.50, 0.97,
        f"Unproj Contrastive Lift:\nNEW {fe['new_f1']['contrastive_effect_unproj']:+.2f} pp | C1 {fe['min_cycle_f1']['contrastive_effect_unproj']:+.2f} pp\nNEW Interaction: {fe['new_f1']['interaction_effect']:+.2f} pp",
        transform=ax.transAxes, ha="center", va="top", fontsize=7.2, fontweight="bold", color="#92400e",
        bbox={"boxstyle": "round,pad=0.26", "fc": "#fffbeb", "ec": WAVE6_COLORS["matched_nrem"], "lw": 0.9},
    )
    ax.set_xticks(xs)
    ax.set_xticklabels(x_lbls, fontsize=8.4)
    ax.set_xlim(-0.38, 1.40)
    ax.set_ylim(38.0, 81.5)
    ax.set_ylabel("F1 Score (%)")
    ax.set_title("A. 2x2 Plasticity: NEW F1 & C1 Retention")
    ax.grid(True, axis="y", color=WAVE6_COLORS["grid"], ls="--", lw=0.7)
    ax.legend(loc="center", bbox_to_anchor=(0.50, 0.43), fontsize=6.6, frameon=True, framealpha=0.96, ncol=2)

    # ---- Panel B: Pretrained Stability (Known-150 F1 Parallel Ortho Lift) ----
    ax = axes[1]
    unproj_kn = [float(nu["known_f1"]), float(cu["known_f1"])]
    ortho_kn = [float(no["known_f1"]), float(co["known_f1"])]

    ax.plot(xs, unproj_kn, "o-", color=WAVE6_COLORS["matched_nrem"], lw=2.4, ms=7.5, label="Unprojected Known-150", zorder=4)
    ax.plot(xs, ortho_kn, "s-", color=WAVE6_COLORS["intact_rem"], lw=2.6, ms=7.6, label=r"Ortho ($P_\perp$) Known-150", zorder=4)
    ax.axhline(float(v1["known_f1"]), color="#64748b", ls=":", lw=1.2, zorder=2, label=f"v1_hard_c1 ({v1['known_f1']:.2f}%)")
    ax.axhline(float(pu["known_f1"]), color=WAVE6_COLORS["replay_lora"], ls="--", lw=1.25, zorder=2, label=f"199 KB Oracle ({pu['known_f1']:.2f}%)")

    # Vertical gain arrows showing parallel ortho lift in BOTH rows
    for xi, (uk, ok) in enumerate(zip(unproj_kn, ortho_kn)):
        ax.annotate(
            "", xy=(xi + 0.06, ok - 0.15), xytext=(xi + 0.06, uk + 0.15),
            arrowprops={"arrowstyle": "->", "color": WAVE6_COLORS["intact_rem"], "lw": 1.6},
            zorder=5,
        )
        if xi == 0:
            ax.text(
                0.095, 0.5 * (uk + ok) - 0.72, f"+{ok - uk:.2f} pp",
                ha="left", va="center", fontsize=7.0, fontweight="bold", color="#065f46",
                zorder=6, bbox={"boxstyle": "round,pad=0.05", "fc": "white", "ec": "none", "alpha": 0.80},
            )
        else:
            ax.text(
                xi + 0.11, 0.5 * (uk + ok), f"+{ok - uk:.2f}\npp",
                ha="left", va="center", fontsize=7.2, fontweight="bold", color="#065f46",
                zorder=6, bbox={"boxstyle": "round,pad=0.06", "fc": "white", "ec": "none", "alpha": 0.85},
            )

    ax.annotate(f"{ortho_kn[0]:.2f}% (#1)", (0.0, ortho_kn[0]), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=7.6, fontweight="bold", color="#065f46")
    ax.annotate(f"{unproj_kn[0]:.2f}%", (0.0, unproj_kn[0]), xytext=(-8, -12), textcoords="offset points", ha="right", fontsize=7.5, fontweight="bold", color="#92400e")
    ax.annotate(f"{ortho_kn[1]:.2f}%", (1.0, ortho_kn[1]), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=7.6, fontweight="bold", color="#065f46")
    ax.annotate(f"{unproj_kn[1]:.2f}%", (1.0, unproj_kn[1]), xytext=(-8, -12), textcoords="offset points", ha="right", fontsize=7.5, fontweight="bold", color="#92400e")

    ax.text(
        0.97, 0.97,
        f"Ortho Main Effect: +{fe['known_f1']['ortho_main_effect']:.2f} pp\n"
        f"naive_ortho: {no['known_f1']:.2f}% (#1 all 6 arms)\n"
        f"+{no['known_f1'] - pu['known_f1']:.2f} pp above 199 KB oracle",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.1, fontweight="bold", color="#065f46",
        bbox={"boxstyle": "round,pad=0.26", "fc": "#ecfdf5", "ec": WAVE6_COLORS["intact_rem"], "lw": 0.9},
    )
    ax.set_xticks(xs)
    ax.set_xticklabels(x_lbls, fontsize=8.4)
    ax.set_xlim(-0.34, 1.42)
    ax.set_ylim(68.5, 93.8)
    ax.set_ylabel("Pretrained Known-150 F1 (%)")
    ax.set_title(r"B. 2x2 Stability: Parallel $P_\perp$ Known-150 Lift")
    ax.grid(True, axis="y", color=WAVE6_COLORS["grid"], ls="--", lw=0.7)
    ax.legend(loc="lower left", fontsize=6.7, frameon=True, framealpha=0.95)

    # ---- Panel C: Theorem 1 Stability-Plasticity Frontier (All 6 Arms) ----
    ax = axes[2]
    pts_spec = [
        ("naive_unproj", nu, "o", WAVE6_COLORS["matched_nrem"], "Naive Unproj\n(0 B)", (-10, 2), "right", False),
        ("naive_ortho", no, "s", WAVE6_COLORS["intact_rem"], "Naive Ortho (0 B)\n#1 Known 86.1%", (8, 5), "left", False),
        ("contrastive_unproj", cu, "^", "#ea580c", "Contr. Unproj (0 B)\n#1 0B NEW 66.3%", (10, -6), "left", False),
        ("contrastive_ortho", co, "D", "#0284c7", "Contr. Ortho\n(0 B)", (-10, 4), "right", False),
        ("v1_hard_c1", v1, "X", "#64748b", "v1_hard_c1\n(C3 wall 18.4%)", (18, -4), "left", True),
        ("prompted_upper", pu, "*", WAVE6_COLORS["replay_lora"], "199 KB Oracle\n(95.6% / 72.2%)", (-6, 10), "right", False),
    ]
    for _k, p, mk, col, lbl, xyoff, ha, use_arr in pts_spec:
        sz = 120 if mk == "*" else 72
        ax.scatter(float(p["new_f1"]), float(p["known_f1"]), s=sz, marker=mk, color=col, edgecolor="#0f172a", lw=0.9, zorder=5)
        ann_kw: dict[str, Any] = {
            "xytext": xyoff,
            "textcoords": "offset points",
            "ha": ha,
            "va": "center",
            "fontsize": 6.7,
            "fontweight": "bold",
            "color": "#0f172a",
            "bbox": {"boxstyle": "round,pad=0.14", "fc": "white", "ec": "none", "alpha": 0.85},
            "zorder": 6,
        }
        if use_arr:
            ann_kw["arrowprops"] = {"arrowstyle": "-", "color": "#64748b", "lw": 0.9}
        ax.annotate(lbl, (float(p["new_f1"]), float(p["known_f1"])), **ann_kw)

    # Directed factor arrows: Contrastive (nu -> cu) and Ortho (nu -> no, cu -> co)
    ax.annotate("", xy=(float(cu["new_f1"]), float(cu["known_f1"])), xytext=(float(nu["new_f1"]), float(nu["known_f1"])),
                arrowprops={"arrowstyle": "->", "color": "#ea580c", "lw": 1.6, "ls": "--"}, zorder=4)
    ax.annotate("", xy=(float(no["new_f1"]), float(no["known_f1"])), xytext=(float(nu["new_f1"]), float(nu["known_f1"])),
                arrowprops={"arrowstyle": "->", "color": WAVE6_COLORS["intact_rem"], "lw": 1.8}, zorder=4)
    ax.annotate("", xy=(float(co["new_f1"]), float(co["known_f1"])), xytext=(float(cu["new_f1"]), float(cu["known_f1"])),
                arrowprops={"arrowstyle": "->", "color": WAVE6_COLORS["intact_rem"], "lw": 1.8}, zorder=4)

    ax.text(
        0.97, 0.97,
        f"Parity Audit (4 Cells): {fact_prompt_b} B | {n_viol} viol.\n"
        f"Prompted ref: {oracle_prompt_b:,} B (1-seed, 0 resid. df)\n"
        r"Solid teal: +$P_\perp$ (stability)" + "\nDashed orange: +Contr. (plasticity)",
        transform=ax.transAxes, ha="right", va="top", fontsize=6.4, fontweight="bold", color="#334155",
        bbox={"boxstyle": "round,pad=0.24", "fc": "#f8fafc", "ec": "#94a3b8", "lw": 0.85},
    )
    ax.set_xlabel("Cumulative NEW Fact F1 (%)")
    ax.set_ylabel("Pretrained Known-150 F1 (%)")
    ax.set_xlim(48.0, 100.5)
    ax.set_ylim(69.5, 91.8)
    ax.set_title("C. Theorem 1 Stability-Plasticity Frontier (All 6 Arms)")
    ax.grid(True, color=WAVE6_COLORS["grid"], ls="--", lw=0.7)

    return save_fig(fig, out_dir, stem)


# ---------------------------------------------------------------------------
# Powered Sleep-Code v4 (24 Disjoint Repos / 48 Frozen Pytest Tasks) Plotter
# ---------------------------------------------------------------------------
SLEEPCODE_V4_ARM_ORDER: tuple[tuple[str, str, str], ...] = (
    ("base", "Base\n(Unedited)", WAVE6_COLORS["base"]),
    ("wake_only", "Wake-\nOnly", WAVE6_COLORS["wake_only"]),
    ("matched_nrem", "Matched NREM\n(AST-Gated)", WAVE6_COLORS["matched_nrem"]),
    ("rem_v4", "REM-WONM\nv4 (Ortho)", WAVE6_COLORS["intact_rem"]),
)

_INVALID_AST_REASONS: frozenset[str] = frozenset({
    "syntax_err",
    "empty_code",
    "think_truncated",
    "thinking_tag_leak",
    "unclosed_code_fence",
    "generation_length_limit",
    "truncated_at_max_tokens",
    "truncated",
})


def _exact_mcnemar_two_sided(a_only: int, b_only: int) -> float:
    n = a_only + b_only
    if n == 0:
        return 1.0
    k = min(a_only, b_only)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / float(2 ** n)
    return min(1.0, 2.0 * tail)


def normalize_sleepcode_v4_data(raw: dict[str, Any]) -> dict[str, Any]:
    """
    Normalize `wonm_repo_sleep_v4.py` output JSON into a uniform dict for plotting.
    Supports exact `repo_sleep_v4_powered` schema as well as compact summary JSONs.
    """
    model = str(raw.get("model", "Qwen/Qwen3-4B")).split("/")[-1]
    arms_raw = raw.get("arms")
    if not isinstance(arms_raw, dict) or not arms_raw:
        raise ValueError("Sleep-Code v4 JSON must contain a non-empty 'arms' dict.")

    arm_aliases: dict[str, tuple[str, ...]] = {
        "base": ("base_unedited", "base", "unedited_base"),
        "wake_only": ("wake_only", "wake", "wake_only_wonm"),
        "matched_nrem": ("matched_nrem_ast_gated", "matched_nrem", "nrem_ast_gated"),
        "rem_v4": ("rem_sleep_wonm", "rem_sleep_wonm_v4", "rem_wonm_v4", "rem"),
    }
    raw_name_for: dict[str, str] = {}
    paired_stats = raw.get("paired_statistics") if isinstance(raw.get("paired_statistics"), dict) else {}
    per_arm_stats = paired_stats.get("per_arm_summary") if isinstance(paired_stats.get("per_arm_summary"), dict) else {}

    repo_ids: list[str] = []
    repo_roles: dict[str, str] = {}
    for _canon, aliases in arm_aliases.items():
        for al in aliases:
            if al in arms_raw and isinstance(arms_raw[al], dict):
                p1_pr = (arms_raw[al].get("phase1") or {}).get("per_repo") or {}
                p2_pr = (arms_raw[al].get("phase2") or {}).get("per_repo") or {}
                if isinstance(p1_pr, dict) and p1_pr:
                    for rid, rinfo in p1_pr.items():
                        if rid not in repo_roles:
                            repo_ids.append(rid)
                            repo_roles[rid] = str((rinfo or {}).get("phase2_role", "v2_migration"))
                    break
                if isinstance(p2_pr, dict) and p2_pr:
                    for rid, rinfo in p2_pr.items():
                        if rid not in repo_roles:
                            repo_ids.append(rid)
                            repo_roles[rid] = str((rinfo or {}).get("phase2_role", "v2_migration"))
                    break
        if repo_ids:
            break

    n_repos = int((raw.get("config") or {}).get("n_repos") or paired_stats.get("n_repos") or len(repo_ids) or 24)
    n_tasks = int((raw.get("config") or {}).get("n_frozen_tasks") or paired_stats.get("n_tasks") or 2 * n_repos)
    n_humaneval = int((raw.get("config") or {}).get("n_humaneval") or 40)

    present_arms: list[str] = []
    norm_arms: dict[str, dict[str, Any]] = {}
    for canon, aliases in arm_aliases.items():
        raw_key = next((al for al in aliases if al in arms_raw and isinstance(arms_raw[al], dict)), None)
        if raw_key is None:
            continue
        raw_name_for[canon] = raw_key
        present_arms.append(canon)
        a_blob = arms_raw[raw_key]
        p1 = a_blob.get("phase1") or {}
        p2 = a_blob.get("phase2") or {}
        p1_pr = p1.get("per_repo") if isinstance(p1.get("per_repo"), dict) else {}
        p2_pr = p2.get("per_repo") if isinstance(p2.get("per_repo"), dict) else {}
        p1_sum = p1.get("summary") or {}
        p2_sum = p2.get("summary") or {}
        gen = p2.get("general") or p1.get("general") or {}
        ps_arm = per_arm_stats.get(raw_key) or {}

        # Per-repo pass counts and AST-valid count across all evaluated tasks
        per_repo_counts: dict[str, int] = {}
        ast_valid_n = 0
        ast_total_n = 0
        for rid in (repo_ids or sorted(set(p1_pr) | set(p2_pr))):
            r1 = p1_pr.get(rid) or {}
            r2 = p2_pr.get(rid) or {}
            c_pass = int(bool(r1.get("passed", False))) + int(bool(r2.get("passed", False)))
            per_repo_counts[rid] = c_pass
            for row in (r1, r2):
                if row:
                    ast_total_n += 1
                    if isinstance(row.get("ast_valid"), bool):
                        ast_valid_n += int(row["ast_valid"])
                    else:
                        rsn = str(row.get("reason", "pass")).strip().lower()
                        ast_valid_n += int(rsn not in _INVALID_AST_REASONS)

        if not per_repo_counts and isinstance(ps_arm.get("per_repo_pass_counts"), dict):
            per_repo_counts = {str(k): int(v) for k, v in ps_arm["per_repo_pass_counts"].items()}

        tot_passed = int(
            ps_arm.get("total_passed")
            if ps_arm.get("total_passed") is not None
            else (int(p1_sum.get("passed", 0)) + int(p2_sum.get("passed", 0)))
        )
        tot_tasks = int(ps_arm.get("total_tasks") or n_tasks)
        tot_pct = float(
            ps_arm.get("total_pass_pct")
            if ps_arm.get("total_pass_pct") is not None
            else (100.0 * tot_passed / float(max(1, tot_tasks)))
        )

        if a_blob.get("ast_valid_pct") is not None:
            ast_pct = float(a_blob["ast_valid_pct"])
        elif ast_total_n > 0:
            ast_pct = 100.0 * ast_valid_n / float(ast_total_n)
        else:
            ast_pct = 100.0

        he_pct = float(gen.get("humaneval_pct", 0.0) or 0.0)
        he_ret = gen.get("humaneval_ret_pct")
        if he_ret is None:
            he_ret = 100.0 if canon == "base" else he_pct
        he_ret = float(he_ret)
        mmlu_pct = float(gen.get("mmlu_285_pct", 0.0) or 0.0)
        wt_kl = float(gen.get("wt_kl", 0.0) or 0.0)
        wt_ppl = float(gen.get("wt_ppl", 0.0) or 0.0)

        sleep_evs = a_blob.get("sleep_events") if isinstance(a_blob.get("sleep_events"), list) else []
        opt_steps = sum(int(ev.get("n_opt_steps", 0) or 0) for ev in sleep_evs if isinstance(ev, dict))
        dream_items = sum(int(ev.get("total_dream_items", 0) or 0) for ev in sleep_evs if isinstance(ev, dict))
        ast_kept = sum(int(ev.get("n_slots_ast_kept", 0) or 0) for ev in sleep_evs if isinstance(ev, dict))
        ast_att = sum(int(ev.get("n_slots_attempted", 0) or 0) for ev in sleep_evs if isinstance(ev, dict))

        norm_arms[canon] = {
            "raw_name": raw_key,
            "total_passed": tot_passed,
            "total_tasks": tot_tasks,
            "total_pass_pct": tot_pct,
            "phase1_pct": float(ps_arm.get("phase1_v1_pct", p1_sum.get("pass_pct", 0.0)) or 0.0),
            "phase2_pct": float(ps_arm.get("phase2_total_pct", p2_sum.get("pass_pct", 0.0)) or 0.0),
            "v2_mig_pct": float(ps_arm.get("phase2_v2_migration_pct", 0.0) or 0.0),
            "sib_pct": float(ps_arm.get("phase2_sibling_unseen_pct", 0.0) or 0.0),
            "ast_valid_pct": ast_pct,
            "ast_valid_count": ast_valid_n,
            "ast_total_count": ast_total_n,
            "humaneval_pct": he_pct,
            "humaneval_ret_pct": he_ret,
            "humaneval_denom": int(gen.get("humaneval_ret_denominator", 0) or 0),
            "mmlu_285_pct": mmlu_pct,
            "wt_kl": wt_kl,
            "wt_ppl": wt_ppl,
            "n_opt_steps": opt_steps,
            "total_dream_items": dream_items,
            "dream_ast_kept": ast_kept,
            "dream_ast_attempted": ast_att,
            "per_repo_pass_counts": per_repo_counts,
        }

    # Paired REM vs AST-gated NREM comparison
    rem_raw = raw_name_for.get("rem_v4", "rem_sleep_wonm")
    nrem_raw = raw_name_for.get("matched_nrem", "matched_nrem_ast_gated")
    paired_cmps = paired_stats.get("paired_comparisons") if isinstance(paired_stats.get("paired_comparisons"), dict) else {}
    cmp_blob = paired_cmps.get(f"{rem_raw}_vs_{nrem_raw}") or next(
        (v for k, v in paired_cmps.items() if "matched_nrem" in k and isinstance(v, dict)),
        None,
    )

    per_repo_diffs: list[dict[str, Any]] = []
    if isinstance(cmp_blob, dict) and isinstance(cmp_blob.get("per_repo"), dict) and cmp_blob["per_repo"]:
        r_order = repo_ids if repo_ids else sorted(cmp_blob["per_repo"].keys())
        for idx, rid in enumerate(r_order, 1):
            info = cmp_blob["per_repo"].get(rid) or {}
            per_repo_diffs.append({
                "idx": idx,
                "repo_id": rid,
                "label": f"R{idx:02d}",
                "role": str(info.get("phase2_role", repo_roles.get(rid, "v2_migration"))),
                "ref_passed": int(info.get("ref_passed", 0)),
                "cmp_passed": int(info.get("cmp_passed", 0)),
                "diff_tasks": int(info.get("diff_tasks", 0)),
                "diff_pp": float(info.get("diff_pp", 0.0)),
            })
    elif "rem_v4" in norm_arms and "matched_nrem" in norm_arms:
        rc_ref = norm_arms["rem_v4"]["per_repo_pass_counts"]
        rc_cmp = norm_arms["matched_nrem"]["per_repo_pass_counts"]
        r_order = repo_ids if repo_ids else sorted(set(rc_ref) | set(rc_cmp))
        for idx, rid in enumerate(r_order, 1):
            rp = int(rc_ref.get(rid, 0))
            cp = int(rc_cmp.get(rid, 0))
            dt = rp - cp
            per_repo_diffs.append({
                "idx": idx,
                "repo_id": rid,
                "label": f"R{idx:02d}",
                "role": str(repo_roles.get(rid, "v2_migration")),
                "ref_passed": rp,
                "cmp_passed": cp,
                "diff_tasks": dt,
                "diff_pp": 50.0 * float(dt),
            })

    diff_pp_list = [r["diff_pp"] for r in per_repo_diffs]
    wins_calc = sum(1 for r in per_repo_diffs if r["diff_tasks"] > 0)
    losses_calc = sum(1 for r in per_repo_diffs if r["diff_tasks"] < 0)
    ties_calc = sum(1 for r in per_repo_diffs if r["diff_tasks"] == 0)
    _, _, p_sign_calc = exact_two_sided_sign_test_p(diff_pp_list)
    mean_ci_calc, lo_ci_calc, hi_ci_calc = block_bootstrap_ci(diff_pp_list, n_boot=5000, seed=42)

    if isinstance(cmp_blob, dict):
        rs = cmp_blob.get("repo_clustered_sign_test") or {}
        bci = cmp_blob.get("repo_cluster_bootstrap_95ci_pp") or {}
        mc = cmp_blob.get("task_level_mcnemar_all") or {}
        paired_summary = {
            "wins": int(rs.get("repos_favor_ref", wins_calc)),
            "losses": int(rs.get("repos_favor_cmp", losses_calc)),
            "ties": int(rs.get("repos_tied", ties_calc)),
            "p_sign": float(rs.get("p_two_sided", p_sign_calc)),
            "ci_mean_pp": float(bci.get("mean", mean_ci_calc)),
            "ci_lo_pp": float(bci.get("ci95_low", lo_ci_calc)),
            "ci_hi_pp": float(bci.get("ci95_high", hi_ci_calc)),
            "mc_a": int(mc.get("a_only", 0)),
            "mc_b": int(mc.get("b_only", 0)),
            "mc_p": float(mc.get("p_two_sided", 1.0)),
        }
    else:
        a_only = sum(max(0, r["diff_tasks"]) for r in per_repo_diffs)
        b_only = sum(max(0, -r["diff_tasks"]) for r in per_repo_diffs)
        paired_summary = {
            "wins": wins_calc,
            "losses": losses_calc,
            "ties": ties_calc,
            "p_sign": p_sign_calc,
            "ci_mean_pp": mean_ci_calc,
            "ci_lo_pp": lo_ci_calc,
            "ci_hi_pp": hi_ci_calc,
            "mc_a": a_only,
            "mc_b": b_only,
            "mc_p": _exact_mcnemar_two_sided(a_only, b_only),
        }

    parity_blob = raw.get("parity_audit") if isinstance(raw.get("parity_audit"), dict) else {}
    return {
        "model": model,
        "n_repos": n_repos,
        "n_tasks": n_tasks,
        "n_humaneval": n_humaneval,
        "ortho_sleep": bool((raw.get("config") or {}).get("ortho_sleep", True)),
        "parity_passed": bool(parity_blob.get("passed", False)),
        "present_arms": present_arms,
        "arms": norm_arms,
        "per_repo_diffs": per_repo_diffs,
        "paired": paired_summary,
        "is_mock": bool(raw.get("is_mock", False)),
    }


def plot_sleepcode_v4(
    raw_data: dict[str, Any],
    out_dir: Path,
    stem: str = "fig_sleepcode_v4",
) -> tuple[Path, Path]:
    """
    Render museum-grade 3-panel Sleep-Code v4 publication figure (24 disjoint
    repos / 48 frozen unseen pytest tasks):
      Panel A: 4-arm unseen pytest pass@1 & AST-valid rate across 24 repos / 48 tasks.
      Panel B: Paired per-repo REM vs. equal-budget AST-gated NREM wins/ties/losses
               across all 24 repos with repo-clustered sign test p & 95% bootstrap CI.
      Panel C: HumanEval-40 retention + Pass@1 and exact WikiText KL stability.
    """
    data = normalize_sleepcode_v4_data(raw_data)
    np = _require_np()
    plt = _require_plt()

    present = set(data["present_arms"])
    active = [c for c in SLEEPCODE_V4_ARM_ORDER if c[0] in present]
    arms = data["arms"]
    n_repos = data["n_repos"]
    n_tasks = data["n_tasks"]
    n_he = data["n_humaneval"]
    m_short = _short_model_name(data["model"])
    mock_suffix = " [MOCK SELF-TEST]" if data["is_mock"] else ""

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.45))
    fig.subplots_adjust(wspace=0.30, top=0.82, bottom=0.17)
    fig.suptitle(
        f"Powered Continual Multi-File Coding Sleep-Code v4 ({m_short}, "
        f"{n_repos} Disjoint Repos / {n_tasks} Frozen Pytest Tasks){mock_suffix}",
        y=0.965,
        fontsize=12.0,
    )

    lbl_pill = {"boxstyle": "round,pad=0.07", "facecolor": "white", "edgecolor": "none", "alpha": 0.90}

    # ------------------------------------------------------------------
    # Panel A: 4-Arm Unseen Pytest Pass@1 & AST-Valid Rate
    # ------------------------------------------------------------------
    ax = axes[0]
    x = np.arange(len(active))
    bw = 0.36
    pass_vals = [arms[k]["total_pass_pct"] for k, _, _ in active]
    pass_cnts = [arms[k]["total_passed"] for k, _, _ in active]
    ast_vals = [arms[k]["ast_valid_pct"] for k, _, _ in active]

    for i, (key, _lbl, col) in enumerate(active):
        lw_p = 1.6 if key == "rem_v4" else 0.85
        ax.bar(
            x[i] - bw / 2, pass_vals[i], bw, color=col,
            alpha=0.96 if key == "rem_v4" else 0.86,
            edgecolor="#0f172a", linewidth=lw_p, zorder=3,
            label="Pytest Pass@1" if i == len(active) - 1 else None,
        )
        ax.bar(
            x[i] + bw / 2, ast_vals[i], bw, color="#cbd5e1",
            alpha=0.88, hatch="///", edgecolor="#334155", linewidth=0.75, zorder=3,
            label="AST-Valid (%)" if i == 0 else None,
        )
        ax.text(
            x[i] - bw / 2, pass_vals[i] + 1.8,
            f"{pass_vals[i]:.1f}%\n({pass_cnts[i]}/{n_tasks})",
            ha="center", va="bottom", fontsize=6.9, fontweight="bold",
            color="#065f46" if key == "rem_v4" else "#0f172a", zorder=6, bbox=lbl_pill,
        )
        ax.text(
            x[i] + bw / 2, ast_vals[i] + 1.8,
            f"{ast_vals[i]:.0f}%",
            ha="center", va="bottom", fontsize=7.0, fontweight="bold",
            color="#334155", zorder=6, bbox=lbl_pill,
        )

    if "rem_v4" in arms and "matched_nrem" in arms:
        r_arm, n_arm = arms["rem_v4"], arms["matched_nrem"]
        delta_pp = r_arm["total_pass_pct"] - n_arm["total_pass_pct"]
        lines_a = [
            f"REM vs NREM: {delta_pp:+.1f} pp ({r_arm['total_passed']} vs {n_arm['total_passed']}/{n_tasks})",
            f"P1: {r_arm['phase1_pct']:.1f}% | Mig: {r_arm['v2_mig_pct']:.1f}% | Sib: {r_arm['sib_pct']:.1f}%",
        ]
        if data["parity_passed"] and r_arm["n_opt_steps"] > 0:
            lines_a.append(
                f"Parity: {r_arm['n_opt_steps']} steps, {r_arm['total_dream_items']} dreams"
            )
        ax.text(
            0.02, 0.97, "\n".join(lines_a),
            transform=ax.transAxes, ha="left", va="top", fontsize=6.1, fontweight="bold", color="#065f46",
            bbox={"boxstyle": "round,pad=0.24", "facecolor": "#f0fdfa", "edgecolor": WAVE6_COLORS["intact_rem"], "alpha": 0.96},
        )

    ax.set_xticks(x)
    ax.set_xticklabels([c[1] for c in active], fontsize=7.8)
    ax.set_ylabel("Task Pass@1 / AST-Valid Rate (%)")
    ax.set_ylim(0, 148)
    ax.set_title(f"A. Unseen Pytest Pass@1 & AST-Valid ({n_tasks} Tasks)")
    ax.grid(axis="y", color=WAVE6_COLORS["grid"], linewidth=0.7, zorder=0)
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=6.3)

    # ------------------------------------------------------------------
    # Panel B: Paired Per-Repo REM vs. AST-Gated NREM (All 24 Repos)
    # ------------------------------------------------------------------
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    ax = axes[1]
    rows_b = sorted(
        data["per_repo_diffs"],
        key=lambda r: (-r["diff_tasks"], r["idx"]),
    )
    ps = data["paired"]
    bx = np.arange(len(rows_b))
    diff_vals = [r["diff_pp"] for r in rows_b]
    bar_cols = [
        WAVE6_COLORS["intact_rem"] if d > 0 else (WAVE6_COLORS["donor_orig"] if d < 0 else "#cbd5e1")
        for d in diff_vals
    ]
    ax.bar(
        bx, diff_vals, width=0.72, color=bar_cols, alpha=0.92,
        edgecolor="#0f172a", linewidth=0.55, zorder=3,
    )
    tie_xs = [bx[i] for i, d in enumerate(diff_vals) if abs(d) < 1e-9]
    if tie_xs:
        ax.scatter(
            tie_xs, [0.0] * len(tie_xs), marker="D", s=22, color="#64748b",
            edgecolors="white", linewidths=0.5, zorder=5,
        )
    handles_b: list[Any] = [
        Patch(facecolor=WAVE6_COLORS["intact_rem"], edgecolor="#0f172a", linewidth=0.6, label=f"REM Win ({ps['wins']})"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="#64748b", markeredgecolor="white", markersize=5.5, label=f"Tie ({ps['ties']})"),
    ]
    if ps["losses"] > 0:
        handles_b.append(
            Patch(facecolor=WAVE6_COLORS["donor_orig"], edgecolor="#0f172a", linewidth=0.6, label=f"NREM Win ({ps['losses']})")
        )

    ax.axhline(0.0, color="#0f172a", linewidth=0.85, zorder=2)
    ax.axhline(50.0, color="#94a3b8", linestyle=":", linewidth=0.8, zorder=1)
    ax.axhline(-50.0, color="#94a3b8", linestyle=":", linewidth=0.8, zorder=1)
    ax.axhline(ps["ci_mean_pp"], color=WAVE6_COLORS["intact_rem"], linestyle="--", linewidth=1.15, alpha=0.85, zorder=4)

    ax.text(
        0.98, 0.97,
        f"Paired Repos: {ps['wins']}W / {ps['ties']}T / {ps['losses']}L (N={len(rows_b)})\n"
        f"Cluster Sign p={_fmt_p(ps['p_sign'])} | Mean {ps['ci_mean_pp']:+.1f} pp\n"
        f"95% Boot CI [{ps['ci_lo_pp']:+.1f}, {ps['ci_hi_pp']:+.1f}] pp | McNemar {ps['mc_a']}:{ps['mc_b']}",
        transform=ax.transAxes, ha="right", va="top", fontsize=6.4, fontweight="bold", color="#0f172a",
        bbox={"boxstyle": "round,pad=0.26", "facecolor": "#f8fafc", "edgecolor": "#94a3b8", "alpha": 0.96},
    )
    ax.set_xticks(bx)
    ax.set_xticklabels([r["label"] for r in rows_b], fontsize=5.8, rotation=60, ha="right")
    ax.set_yticks([-100, -50, 0, 50, 100])
    ax.set_yticklabels(["-100\n(-2t)", "-50\n(-1t)", "0", "+50\n(+1t)", "+100\n(+2t)"], fontsize=7.2)
    ax.set_ylabel("Per-Repo Pass Delta: REM - NREM (pp)")
    ymin_b = -112.0 if min(diff_vals or [0.0]) <= -55.0 else (-72.0 if min(diff_vals or [0.0]) < 0.0 else -24.0)
    ax.set_ylim(ymin_b, 162.0)
    ax.set_title("B. Per-Repo REM vs. AST-NREM (Clustered Sign Test)")
    ax.grid(axis="y", color=WAVE6_COLORS["grid"], linewidth=0.6, zorder=0)
    ax.legend(handles=handles_b, loc="lower left", frameon=True, framealpha=0.95, fontsize=6.4, ncol=len(handles_b))

    # ------------------------------------------------------------------
    # Panel C: HumanEval-40 Retention & WikiText KL Stability
    # ------------------------------------------------------------------
    ax = axes[2]
    cx = np.arange(len(active))
    bw_c = 0.34
    he_ret_vals = [arms[k]["humaneval_ret_pct"] for k, _, _ in active]
    he_raw_vals = [arms[k]["humaneval_pct"] for k, _, _ in active]
    kl_vals = [arms[k]["wt_kl"] for k, _, _ in active]

    for i, (key, _lbl, col) in enumerate(active):
        ax.bar(
            cx[i] - bw_c / 2, he_ret_vals[i], bw_c, color=col,
            alpha=0.92 if key == "rem_v4" else 0.80,
            edgecolor="#0f172a", linewidth=1.4 if key == "rem_v4" else 0.8, zorder=3,
            label=f"HE-{n_he} Ret." if i == len(active) - 1 else None,
        )
        ax.bar(
            cx[i] + bw_c / 2, he_raw_vals[i], bw_c, color=WAVE6_COLORS["replay_lora"],
            alpha=0.45, hatch="..", edgecolor="#1e3a8a", linewidth=0.75, zorder=3,
            label=f"HE-{n_he} Pass@1" if i == 0 else None,
        )
        ax.text(
            cx[i] - bw_c / 2, he_ret_vals[i] + 1.8, f"{he_ret_vals[i]:.1f}%",
            ha="center", va="bottom", fontsize=6.9, fontweight="bold",
            color="#065f46" if key == "rem_v4" else "#0f172a", zorder=6, bbox=lbl_pill,
        )
        ax.text(
            cx[i] + bw_c / 2, he_raw_vals[i] + 1.8, f"{he_raw_vals[i]:.1f}%",
            ha="center", va="bottom", fontsize=6.8, fontweight="bold",
            color="#1e3a8a", zorder=6, bbox=lbl_pill,
        )

    ax.axhline(95.0, color=WAVE6_COLORS["threshold_green"], linestyle="--", linewidth=1.0, alpha=0.75, zorder=2)
    ax.set_xticks(cx)
    ax.set_xticklabels([c[1] for c in active], fontsize=7.8)
    ax.set_ylabel(f"HumanEval-{n_he} Retention / Pass@1 (%)")
    ax.set_ylim(0, 148)
    ax.set_title(f"C. HumanEval-{n_he} Retention & WikiText KL Stability")
    ax.grid(axis="y", color=WAVE6_COLORS["grid"], linewidth=0.7, zorder=0)

    # Twin axis for Exact WikiText KL (plotted cleanly with pill labels)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color(WAVE6_COLORS["donor_swap"])
    ax2.plot(
        cx, kl_vals, "D--", color=WAVE6_COLORS["donor_swap"], linewidth=1.8, markersize=6.4,
        markeredgecolor="white", markeredgewidth=0.9, zorder=7, label="WikiText KL",
    )
    max_kl = max(kl_vals) if kl_vals else 0.01
    kl_ymax = max(0.022, max_kl * 2.55)
    ax2.set_ylim(-0.001, kl_ymax)
    ax2.axhline(0.010, color=WAVE6_COLORS["donor_swap"], linestyle=":", linewidth=1.0, alpha=0.65, zorder=2)
    ax2.set_ylabel("Exact WikiText KL (Lower Better)", color=WAVE6_COLORS["donor_swap"], fontsize=8.8)
    ax2.tick_params(axis="y", colors=WAVE6_COLORS["donor_swap"], labelsize=8.0)

    for i, kv in enumerate(kl_vals):
        y_off = kl_ymax * 0.055 if i > 0 else kl_ymax * 0.04
        ax2.text(
            cx[i], kv + y_off, f"KL {kv:.4f}",
            ha="center", va="bottom", fontsize=6.4, fontweight="bold",
            color=WAVE6_COLORS["donor_swap"], zorder=8,
            bbox={"boxstyle": "round,pad=0.10", "facecolor": "#faf5ff", "edgecolor": WAVE6_COLORS["donor_swap"], "linewidth": 0.5, "alpha": 0.94},
        )

    if "rem_v4" in arms:
        r_arm = arms["rem_v4"]
        nrem_kl_s = f" vs NREM {arms['matched_nrem']['wt_kl']:.4f}" if "matched_nrem" in arms else ""
        ax.text(
            0.98, 0.97,
            f"REM HE-{n_he} Ret: {r_arm['humaneval_ret_pct']:.1f}% | MMLU {r_arm['mmlu_285_pct']:.1f}%\n"
            f"REM KL: {r_arm['wt_kl']:.5f}{nrem_kl_s}",
            transform=ax.transAxes, ha="right", va="top", fontsize=6.1, fontweight="bold", color="#3b0764",
            bbox={"boxstyle": "round,pad=0.23", "facecolor": "#faf5ff", "edgecolor": WAVE6_COLORS["donor_swap"], "alpha": 0.96},
        )

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, framealpha=0.95, fontsize=6.1)

    return save_fig(fig, out_dir, stem)


# ---------------------------------------------------------------------------
# Realistic Synthetic Mock Generators (Exact Live Schemas) for `--self-test`
# ---------------------------------------------------------------------------
def make_mock_cross_epoch_data(
    model: str = "Qwen/Qwen3-4B",
    seed: int = 601,
    rem_shift: float = 0.0,
) -> dict[str, Any]:
    """Deterministic mock Wave 6A dataset in the EXACT serialized schema of `cross_epoch_donor_rem.py`."""
    np = _require_np()
    rng = np.random.default_rng(seed)
    k = 12

    def _make_rows(orig_hits: int, donor_hits: int, foil_hits: int, hit_order: list[int]) -> dict[str, dict[str, bool]]:
        rows: dict[str, dict[str, bool]] = {}
        for i in range(k):
            o_hit = i in hit_order[:orig_hits]
            d_hit = i in hit_order[:donor_hits]
            rows[f"Org{i:02d}"] = {
                "original_hit": o_hit,
                "donor_hit": d_hit,
                "valid_endpoint": o_hit or d_hit,
            }
        for i in range(k):
            rows[f"Dec{i:02d}"] = {
                "foil_endpoint_hit": i < foil_hits,
            }
        return rows

    worlds: dict[str, Any] = {}
    for wi in range(8):
        order = list(range(k))
        rem_c2_n = int(np.clip(round(9.0 + rem_shift + rng.normal(0, 0.9)), 6, 11))
        rem_c5_n = max(1, int(round(rem_c2_n * float(np.clip(0.90 + rng.normal(0, 0.04), 0.82, 0.98)))))
        rem_p5_pct = round(max(33.3, 100.0 * rem_c5_n / k - float(rng.uniform(3.0, 8.0))), 2)

        nrem_c2_n = int(np.clip(round(2.0 + rng.normal(0, 0.7)), 1, 3))
        nrem_c5_n = int(np.clip(round(1.8 + rng.normal(0, 0.6)), 1, 3))
        nrem_p5_pct = round(max(0.0, 100.0 * nrem_c5_n / k - 2.0), 2)

        don_c2_n = int(np.clip(round(8.8 + rem_shift + rng.normal(0, 0.9)), 6, 11))
        don_c5_n = max(1, int(round(don_c2_n * float(np.clip(0.88 + rng.normal(0, 0.04), 0.80, 0.96)))))
        don_p5_pct = round(max(33.3, 100.0 * don_c5_n / k - float(rng.uniform(4.0, 9.0))), 2)
        don_orig_c2_n = int(np.clip(round(1.0 + rng.normal(0, 0.5)), 0, 2))
        don_orig_c5_n = int(np.clip(round(0.9 + rng.normal(0, 0.5)), 0, 2))

        er_c2_n = int(np.clip(round(1.0 + rng.normal(0, 0.4)), 0, 2))
        er_c5_n = int(np.clip(round(0.9 + rng.normal(0, 0.4)), 0, 2))

        lora_c2_n = int(np.clip(round(3.0 + rng.normal(0, 0.7)), 2, 4))
        lora_c5_n = max(1, int(round(lora_c2_n * float(np.clip(0.62 + rng.normal(0, 0.08), 0.45, 0.78)))))

        kn_nrem = round(float(np.clip(86.2 + rng.normal(0, 1.3), 83.0, 89.0)), 2)
        kn_rem = round(float(np.clip(kn_nrem - 0.5 + rng.normal(0, 0.7), 82.0, 89.5)), 2)
        kn_lora = round(float(np.clip(78.5 + rng.normal(0, 2.2), 73.0, 83.0)), 2)

        def _arm_blob(c2_o: int, c5_o: int, p5_o: float, kn: float, foil: float, c2_d: int = 0, c5_d: int = 0, p5_d: float = 0.0) -> dict[str, Any]:
            foil_n = max(0, min(k, int(round(foil * k / 100.0))))
            p5_o_n = max(0, min(k, int(round(p5_o * k / 100.0))))
            p5_d_n = max(0, min(k, int(round(p5_d * k / 100.0))))
            return {
                "scores": {
                    "2": {
                        "known_f1": kn,
                        "mmlu": 73.68,
                        "wt_kl": 0.0082,
                        "wt_ppl": 19.85,
                        "forms": {
                            "direct": {
                                "linked_n": k,
                                "foil_n": k,
                                "original_em_pct": round(100.0 * c2_o / k, 2),
                                "donor_em_pct": round(100.0 * c2_d / k, 2),
                                "foil_endpoint_pct": foil,
                                "rows": _make_rows(c2_o, c2_d, foil_n, order),
                            },
                            "paraphrase": {
                                "linked_n": k,
                                "foil_n": k,
                                "original_em_pct": round(max(0.0, 100.0 * c2_o / k - 3.0), 2),
                                "donor_em_pct": round(max(0.0, 100.0 * c2_d / k - 3.0), 2),
                                "foil_endpoint_pct": foil,
                                "rows": _make_rows(max(0, c2_o - 1), max(0, c2_d - 1), foil_n, order),
                            },
                        },
                    },
                    "5": {
                        "known_f1": kn,
                        "mmlu": 73.33,
                        "wt_kl": 0.0142,
                        "wt_ppl": 19.91,
                        "forms": {
                            "direct": {
                                "linked_n": k,
                                "foil_n": k,
                                "original_em_pct": round(100.0 * c5_o / k, 2),
                                "donor_em_pct": round(100.0 * c5_d / k, 2),
                                "foil_endpoint_pct": foil,
                                "rows": _make_rows(c5_o, c5_d, foil_n, order),
                            },
                            "paraphrase": {
                                "linked_n": k,
                                "foil_n": k,
                                "original_em_pct": p5_o,
                                "donor_em_pct": p5_d,
                                "foil_endpoint_pct": foil,
                                "rows": _make_rows(p5_o_n, p5_d_n, foil_n, order),
                            },
                        },
                    },
                }
            }

        worlds[str(wi)] = {
            "arms": {
                "intact_rem": _arm_blob(rem_c2_n, rem_c5_n, rem_p5_pct, kn_rem, round(float(np.clip(3.2 + rng.normal(0, 1.5), 0.0, 8.3)), 2)),
                "matched_nrem": _arm_blob(nrem_c2_n, nrem_c5_n, nrem_p5_pct, kn_nrem, round(float(np.clip(4.5 + rng.normal(0, 1.8), 0.0, 8.3)), 2)),
                "donor_swap_rem": _arm_blob(don_orig_c2_n, don_orig_c5_n, round(max(0.0, 100.0 * don_orig_c5_n / k - 1.0), 2), round(kn_rem - 0.3, 2), 3.5, c2_d=don_c2_n, c5_d=don_c5_n, p5_d=don_p5_pct),
                "erased_base_rem": _arm_blob(er_c2_n, er_c5_n, round(max(0.0, 100.0 * er_c5_n / k - 1.0), 2), round(kn_nrem + 0.4, 2), 2.0),
                "replay_lora": _arm_blob(lora_c2_n, lora_c5_n, round(max(0.0, 100.0 * lora_c5_n / k - 3.0), 2), kn_lora, 7.5),
            },
            "criteria": {
                "cycle2_intact": rem_c2_n,
                "same_origin_survivors": min(rem_c2_n, rem_c5_n),
            },
        }
    return {
        "version": "cross_epoch_donor_rem_v1",
        "model": model,
        "world_ids": list(range(8)),
        "arms": ["intact_rem", "matched_nrem", "donor_swap_rem", "erased_base_rem", "replay_lora"],
        "is_mock": True,
        "complete": True,
        "worlds": worlds,
    }


def make_mock_mquake_data(
    model: str = "Qwen/Qwen3-4B",
    seed: int = 602,
    rem_boost: float = 0.0,
) -> dict[str, Any]:
    """Deterministic mock Wave 6B dataset in the EXACT serialized schema of `mquake_real_rem.py`."""
    np = _require_np()
    rng = np.random.default_rng(seed)
    blocks: dict[str, Any] = {}

    def _sc(
        both: float,
        temp: float,
        cf: float,
        one_hop: float,
        loc: float,
        foil_fc: float,
        foil_lc_n: int = 0,
        ref_bytes: int = 0,
    ) -> dict[str, Any]:
        return {
            "score": {
                "n": 12,
                "both_para_em": round(both / 100.0, 4),
                "one_hop_em": round(one_hop / 100.0, 4),
                "locality_em": round(loc / 100.0, 4),
                "foil_false_change_rate": round(foil_fc / 100.0, 4),
                "foil_lost_correct_rate": round(foil_lc_n / 12.0, 4),
                "strata": {
                    "temporal": {"n": 6, "both_para_em": round(temp / 100.0, 4)},
                    "counterfactual": {"n": 6, "both_para_em": round(cf / 100.0, 4)},
                },
            },
            "telemetry": {
                "contrastive_reference_bytes": ref_bytes,
            },
        }

    is_qwen = "qwen" in model.lower()
    rem_ref_b = 47_259_648 if is_qwen else 37_822_464
    ise_ref_b = 5_379_194_880 if is_qwen else 2_415_919_104

    for bi in range(8):
        base_loc = float(np.clip(88.5 + rng.normal(0, 2.0), 83.3, 94.0))
        rem_t = float(np.clip(61.0 + rem_boost + rng.normal(0, 7.5), 45.0, 88.0))
        rem_c = float(np.clip(55.0 + rem_boost + rng.normal(0, 7.0), 40.0, 82.0))
        ch_t = float(np.clip(39.0 + rng.normal(0, 7.0), 25.0, 54.0))
        ch_c = float(np.clip(35.0 + rng.normal(0, 6.5), 22.0, 50.0))
        mem_t = float(np.clip(27.0 + rng.normal(0, 6.0), 16.7, 41.7))
        mem_c = float(np.clip(23.0 + rng.normal(0, 6.0), 12.0, 36.0))
        lora_t = float(np.clip(31.0 + rng.normal(0, 6.5), 16.7, 45.0))
        lora_c = float(np.clip(28.0 + rng.normal(0, 6.0), 16.7, 41.7))
        nrem_t = float(np.clip(22.0 + rng.normal(0, 5.5), 12.0, 33.3))
        nrem_c = float(np.clip(18.0 + rng.normal(0, 5.5), 8.3, 30.0))
        wake_all = float(np.clip(14.0 + rng.normal(0, 4.5), 8.3, 25.0))
        base_all = float(np.clip(4.2 + rng.normal(0, 2.5), 0.0, 8.3))

        blocks[str(bi)] = {
            "base": _sc(base_all, base_all, max(0.0, base_all - 1.0), 4.2, base_loc, 0.0, 0, 0),
            "wake_only": _sc(wake_all, wake_all + 1.5, max(0.0, wake_all - 1.5), float(np.clip(89.0 + rng.normal(0, 3.0), 83.3, 95.0)), base_loc - 0.8, 3.5, 1 if bi in (1, 4, 7) else 0, 0),
            "matched_nrem": _sc(0.5 * (nrem_t + nrem_c), nrem_t, nrem_c, float(np.clip(90.5 + rng.normal(0, 2.8), 83.3, 96.0)), base_loc - 0.6, float(np.clip(5.2 + rng.normal(0, 1.5), 2.0, 9.0)), 1 if bi in (1, 3, 6) else 0, rem_ref_b),
            "memit_port": _sc(0.5 * (mem_t + mem_c), mem_t, mem_c, float(np.clip(91.5 + rng.normal(0, 2.5), 85.0, 96.5)), base_loc - 3.4, 7.8, 1 if bi < 5 else 0, 0),
            "iterative_self_edit": _sc(0.5 * (ch_t + ch_c), ch_t, ch_c, float(np.clip(92.0 + rng.normal(0, 2.4), 86.0, 97.0)), base_loc - 2.9, 6.4, 1 if bi in (0, 3, 5) else 0, ise_ref_b),
            "replay_lora": _sc(0.5 * (lora_t + lora_c), lora_t, lora_c, float(np.clip(91.0 + rng.normal(0, 2.6), 84.0, 96.5)), base_loc - 4.1, 8.1, 1 if bi in (1, 2, 5, 7) else 0, 0),
            "rem_sleep_wonm": _sc(0.5 * (rem_t + rem_c), rem_t, rem_c, float(np.clip(91.4 + rng.normal(0, 2.2), 86.0, 96.8)), base_loc - 0.7, float(np.clip(3.4 + rng.normal(0, 1.3), 1.0, 6.5)), 1 if bi in (2, 6) else 0, rem_ref_b),
        }
    return {
        "model": model,
        "evaluated_arms": ["base", "wake_only", "matched_nrem", "rem_sleep_wonm", "replay_lora", "memit_port", "iterative_self_edit"],
        "calibration": {"strongest_editor": "iterative_self_edit"},
        "is_mock": True,
        "complete": True,
        "blocks": blocks,
    }


def make_mock_sleepcode_v4_data(
    model: str = "Qwen/Qwen3-4B",
    seed: int = 604,
) -> dict[str, Any]:
    """Deterministic mock Sleep-Code v4 JSON in the EXACT schema of `wonm_repo_sleep_v4.py` (24 repos / 48 tasks)."""
    rng = random.Random(seed)
    n_repos = 24
    repo_specs = [
        (f"repo_{i + 1:02d}", f"domain_{i + 1:02d}", "v2_migration" if i % 2 == 0 else "v1_sibling_unseen")
        for i in range(n_repos)
    ]

    # Deterministic realistic outcomes: Base 0/48, Wake 4/48, AST-NREM 12/48, Ortho REM-v4 31/48
    rem_t1 = {i for i in range(n_repos) if i in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14, 16, 18, 20)}
    rem_t2 = {i for i in range(n_repos) if i in (0, 1, 2, 4, 5, 6, 8, 9, 11, 13, 15, 17, 19, 21)}
    nrem_t1 = {i for i in range(n_repos) if i in (0, 3, 6, 10, 14, 19, 22)}
    nrem_t2 = {i for i in range(n_repos) if i in (0, 5, 11, 16, 22)}
    wake_t1 = {1, 7, 15}
    wake_t2 = {7}

    arm_outcomes: dict[str, dict[str, tuple[bool, bool, str, str]]] = {
        "base_unedited": {},
        "wake_only": {},
        "matched_nrem_ast_gated": {},
        "rem_sleep_wonm": {},
    }
    for i, (rid, _dom, _role) in enumerate(repo_specs):
        arm_outcomes["base_unedited"][rid] = (
            False, False,
            "import_err" if i % 4 != 0 else "syntax_err",
            "import_err" if i % 5 != 0 else "empty_code",
        )
        arm_outcomes["wake_only"][rid] = (
            i in wake_t1, i in wake_t2,
            "pass" if i in wake_t1 else ("attr_err" if i % 6 != 0 else "syntax_err"),
            "pass" if i in wake_t2 else ("import_err" if i % 7 != 0 else "syntax_err"),
        )
        arm_outcomes["matched_nrem_ast_gated"][rid] = (
            i in nrem_t1, i in nrem_t2,
            "pass" if i in nrem_t1 else ("assert_fail" if i % 10 != 0 else "syntax_err"),
            "pass" if i in nrem_t2 else "attr_err",
        )
        arm_outcomes["rem_sleep_wonm"][rid] = (
            i in rem_t1, i in rem_t2,
            "pass" if i in rem_t1 else "assert_fail",
            "pass" if i in rem_t2 else ("assert_fail" if rng.random() > 0.08 else "type_err"),
        )

    gen_map = {
        "base_unedited": {"humaneval_pct": 75.0, "humaneval_ret_pct": 100.0, "humaneval_ret_denominator": 30, "mmlu_285_pct": 73.68, "wt_kl": 0.0, "wt_ppl": 19.82},
        "wake_only": {"humaneval_pct": 72.5, "humaneval_ret_pct": 96.67, "humaneval_ret_denominator": 30, "mmlu_285_pct": 73.33, "wt_kl": 0.0028, "wt_ppl": 19.89},
        "matched_nrem_ast_gated": {"humaneval_pct": 72.5, "humaneval_ret_pct": 96.67, "humaneval_ret_denominator": 30, "mmlu_285_pct": 72.98, "wt_kl": 0.0061, "wt_ppl": 19.95},
        "rem_sleep_wonm": {"humaneval_pct": 75.0, "humaneval_ret_pct": 100.0, "humaneval_ret_denominator": 30, "mmlu_285_pct": 73.68, "wt_kl": 0.0049, "wt_ppl": 19.91},
    }

    arms_blob: dict[str, Any] = {}
    per_arm_summary: dict[str, Any] = {}
    for arm_name, out_map in arm_outcomes.items():
        p1_pr, p2_pr = {}, {}
        p1_ok = p2_ok = mig_ok = sib_ok = 0
        per_repo_counts: dict[str, int] = {}
        for rid, dom, role in repo_specs:
            t1, t2, r1, r2 = out_map[rid]
            p1_pr[rid] = {"repo": rid, "domain": dom, "phase2_role": role, "passed": t1, "reason": r1}
            p2_pr[rid] = {"repo": rid, "domain": dom, "phase2_role": role, "passed": t2, "reason": r2}
            p1_ok += int(t1)
            p2_ok += int(t2)
            if role == "v2_migration":
                mig_ok += int(t2)
            else:
                sib_ok += int(t2)
            per_repo_counts[rid] = int(t1) + int(t2)

        sleep_evs = []
        if arm_name in ("matched_nrem_ast_gated", "rem_sleep_wonm"):
            sleep_evs = [
                {"cycle": 1, "mode": arm_name, "ast_gate_enabled": True, "ortho_sleep": True, "n_slots_attempted": 96, "n_slots_ast_kept": 84, "total_dream_items": 192, "n_opt_steps": 144},
                {"cycle": 2, "mode": arm_name, "ast_gate_enabled": True, "ortho_sleep": True, "n_slots_attempted": 72, "n_slots_ast_kept": 65, "total_dream_items": 156, "n_opt_steps": 117},
            ]
        arms_blob[arm_name] = {
            "name": arm_name,
            "sleep_events": sleep_evs,
            "phase1": {
                "summary": {"passed": p1_ok, "total": n_repos, "pass_pct": round(100.0 * p1_ok / n_repos, 2)},
                "per_repo": p1_pr,
                "general": gen_map[arm_name],
            },
            "phase2": {
                "summary": {"passed": p2_ok, "total": n_repos, "pass_pct": round(100.0 * p2_ok / n_repos, 2)},
                "per_repo": p2_pr,
                "general": gen_map[arm_name],
            },
        }
        tot_ok = p1_ok + p2_ok
        per_arm_summary[arm_name] = {
            "total_passed": tot_ok,
            "total_tasks": 2 * n_repos,
            "total_pass_pct": round(100.0 * tot_ok / (2 * n_repos), 2),
            "phase1_v1_passed": p1_ok,
            "phase1_v1_total": n_repos,
            "phase1_v1_pct": round(100.0 * p1_ok / n_repos, 2),
            "phase2_total_passed": p2_ok,
            "phase2_total_tasks": n_repos,
            "phase2_total_pct": round(100.0 * p2_ok / n_repos, 2),
            "phase2_v2_migration_passed": mig_ok,
            "phase2_v2_migration_total": n_repos // 2,
            "phase2_v2_migration_pct": round(100.0 * mig_ok / (n_repos // 2), 2),
            "phase2_sibling_unseen_passed": sib_ok,
            "phase2_sibling_unseen_total": n_repos // 2,
            "phase2_sibling_unseen_pct": round(100.0 * sib_ok / (n_repos // 2), 2),
            "per_repo_pass_counts": per_repo_counts,
        }

    # Exact paired REM vs matched_nrem_ast_gated statistics
    per_repo_cmp: dict[str, dict[str, Any]] = {}
    diffs_pp: list[float] = []
    wins = losses = ties = mc_a = mc_b = 0
    for rid, _dom, role in repo_specs:
        rt1, rt2, _, _ = arm_outcomes["rem_sleep_wonm"][rid]
        nt1, nt2, _, _ = arm_outcomes["matched_nrem_ast_gated"][rid]
        rp, cp = int(rt1) + int(rt2), int(nt1) + int(nt2)
        dt = rp - cp
        dpp = 50.0 * float(dt)
        diffs_pp.append(dpp)
        if dt > 0:
            wins += 1
        elif dt < 0:
            losses += 1
        else:
            ties += 1
        for a_f, b_f in ((rt1, nt1), (rt2, nt2)):
            if a_f and not b_f:
                mc_a += 1
            elif b_f and not a_f:
                mc_b += 1
        per_repo_cmp[rid] = {"phase2_role": role, "ref_passed": rp, "cmp_passed": cp, "diff_tasks": dt, "diff_pp": dpp}

    _, _, p_sign = exact_two_sided_sign_test_p(diffs_pp)
    ci_m, ci_lo, ci_hi = block_bootstrap_ci(diffs_pp, n_boot=5000, seed=seed)

    return {
        "version": "repo_sleep_v4_powered",
        "model": model,
        "config": {"n_repos": n_repos, "n_frozen_tasks": 2 * n_repos, "n_humaneval": 40, "ortho_sleep": True},
        "arms": arms_blob,
        "parity_audit": {"passed": True, "phases": []},
        "paired_statistics": {
            "n_repos": n_repos,
            "n_tasks": 2 * n_repos,
            "reference_arm": "rem_sleep_wonm",
            "per_arm_summary": per_arm_summary,
            "paired_comparisons": {
                "rem_sleep_wonm_vs_matched_nrem_ast_gated": {
                    "reference_arm": "rem_sleep_wonm",
                    "comparator_arm": "matched_nrem_ast_gated",
                    "n_repos": n_repos,
                    "n_tasks": 2 * n_repos,
                    "repo_clustered_sign_test": {
                        "repos_favor_ref": wins,
                        "repos_favor_cmp": losses,
                        "repos_tied": ties,
                        "n_discordant_repos": wins + losses,
                        "p_two_sided": p_sign,
                    },
                    "repo_cluster_bootstrap_95ci_pp": {
                        "n_repos": n_repos,
                        "mean": round(ci_m, 4),
                        "ci95_low": round(ci_lo, 4),
                        "ci95_high": round(ci_hi, 4),
                        "n_boot": 5000,
                    },
                    "task_level_mcnemar_all": {
                        "a_only": mc_a,
                        "b_only": mc_b,
                        "p_two_sided": _exact_mcnemar_two_sided(mc_a, mc_b),
                    },
                    "per_repo": per_repo_cmp,
                }
            },
        },
        "is_mock": True,
        "complete": True,
    }


def run_self_test(out_dir: Path) -> int:
    print(f"=== Wave 6 Figure Builders Self-Test -> {out_dir} ===")
    out_dir.mkdir(parents=True, exist_ok=True)

    mock_6a_smol = make_mock_cross_epoch_data(model="HuggingFaceTB/SmolLM2-1.7B-Instruct", seed=611, rem_shift=-0.8)
    mock_6a_qwen = make_mock_cross_epoch_data(model="Qwen/Qwen3-4B", seed=601, rem_shift=0.0)
    mock_6b_smol = make_mock_mquake_data(model="HuggingFaceTB/SmolLM2-1.7B-Instruct", seed=612, rem_boost=-4.0)
    mock_6b_qwen = make_mock_mquake_data(model="Qwen/Qwen3-4B", seed=602, rem_boost=3.0)
    mock_sc_v4 = make_mock_sleepcode_v4_data(model="Qwen/Qwen3-4B", seed=604)
    (out_dir / "mock_cross_epoch_donor_swap.json").write_text(json.dumps(mock_6a_qwen, indent=2))
    (out_dir / "mock_mquake_real_rem.json").write_text(json.dumps(mock_6b_qwen, indent=2))
    (out_dir / "mock_sleepcode_v4.json").write_text(json.dumps(mock_sc_v4, indent=2))

    png_a, pdf_a = plot_cross_epoch_donor_swap(mock_6a_qwen, out_dir)
    png_b, pdf_b = plot_mquake_real_rem(mock_6b_smol, out_dir)
    png_ad, pdf_ad = plot_cross_epoch_donor_swap_dual(mock_6a_smol, mock_6a_qwen, out_dir)
    png_bd, pdf_bd = plot_mquake_real_rem_dual(mock_6b_smol, mock_6b_qwen, out_dir)
    png_sc, pdf_sc = plot_sleepcode_v4(mock_sc_v4, out_dir)
    outputs = [png_a, pdf_a, png_b, pdf_b, png_ad, pdf_ad, png_bd, pdf_bd, png_sc, pdf_sc]

    live_zbf = Path(__file__).resolve().parent / "results" / "zerobuf_factorial_smollm2-1.7b_n900_s42.json"
    if live_zbf.exists():
        png_f, pdf_f = plot_zerobuf_factorial(json.loads(live_zbf.read_text()), out_dir)
        outputs.extend([png_f, pdf_f])

    for path in outputs:
        assert path.exists() and path.stat().st_size > 10_000, f"Output missing or empty: {path}"
    print(f"=== WAVE 6 FIGURE SELF-TEST PASS ({len(outputs)} files rendered cleanly) ===")
    return 0


def _discover_latest(results_dir: Path, patterns: tuple[str, ...], require_complete: bool = False) -> Optional[Path]:
    for pat in patterns:
        matches = sorted(results_dir.glob(pat), key=lambda p: p.stat().st_mtime, reverse=True)
        for p in matches:
            if not require_complete:
                return p
            try:
                blob = json.loads(p.read_text())
                if blob.get("complete") is True:
                    return p
            except Exception:
                continue
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave 6 Publication Figure Builders (6A Donor Swap + 6B MQuAKE + 6D ZeroBuf 2x2 + Sleep-Code v4)")
    ap.add_argument("--self-test", action="store_true", help="Render single- & dual-family mock 6A/6B + Sleep-Code v4 + live 6D figures to /tmp for validation")
    ap.add_argument("--cross-epoch", default="", help="Path to primary Wave 6A cross-epoch donor swap JSON (e.g. SmolLM2-1.7B)")
    ap.add_argument("--cross-epoch-qwen", default="", help="Optional secondary Wave 6A cross-epoch JSON (e.g. Qwen3-4B) to render dual-family side-by-side comparison")
    ap.add_argument("--mquake", default="", help="Path to primary Wave 6B MQuAKE-Remastered JSON (e.g. SmolLM2-1.7B)")
    ap.add_argument("--qwen-json", default="", help="Optional secondary Wave 6B MQuAKE-Remastered JSON (e.g. Qwen3-4B) for dual-family comparison (96 distinct edits x 2 models = 192 model-by-edit obs.)")
    ap.add_argument("--sleep-code-v4", default="", help="Path to Powered Sleep-Code v4 JSON (24 repos / 48 frozen pytest tasks)")
    ap.add_argument("--sleep-code-v4-stem", default="fig_sleepcode_v4", help="Output filename stem for Sleep-Code v4 figure (default: fig_sleepcode_v4)")
    ap.add_argument("--dual-only", action="store_true", help="When both primary and secondary JSONs are provided, render only the dual-family figure(s)")
    ap.add_argument("--cross-epoch-stem", default="", help="Optional output filename stem override for dual-family Wave 6A (e.g. fig_cross_epoch_donor_swap)")
    ap.add_argument("--mquake-stem", default="", help="Optional output filename stem override for dual-family Wave 6B (e.g. fig_mquake_real_rem)")
    ap.add_argument("--zerobuf-factorial", default="", help="Path to Wave 6D controlled 2x2 Zero-Buffer factorial JSON")
    ap.add_argument("--results-dir", default=str(Path(__file__).resolve().parent / "results"))
    ap.add_argument("--out-dir", default="", help="Output directory for figures (defaults to /tmp/wave6_fig_selftest in --self-test else figures/)")
    args = ap.parse_args()

    if args.self_test:
        out_dir = Path(args.out_dir) if args.out_dir else Path("/tmp/wave6_fig_selftest")
        return run_self_test(out_dir)

    res_dir = Path(args.results_dir)
    out_dir = Path(args.out_dir) if args.out_dir else (Path(__file__).resolve().parent / "figures")
    rendered = 0
    explicit_mode = bool(
        args.cross_epoch or args.cross_epoch_qwen or args.mquake or args.qwen_json
        or args.zerobuf_factorial or args.sleep_code_v4
    )

    ce_path = Path(args.cross_epoch) if args.cross_epoch else (
        None if explicit_mode and not args.cross_epoch_qwen else _discover_latest(
            res_dir,
            ("cross_epoch_donor_smollm2*8worlds*.json", "cross_epoch_donor_smollm2*.json", "cross_epoch_donor_*.json", "*donor_swap*.json"),
            require_complete=True,
        )
    )
    ce_qwen_path = Path(args.cross_epoch_qwen) if args.cross_epoch_qwen else (
        None if explicit_mode and not args.cross_epoch else _discover_latest(
            res_dir,
            ("cross_epoch_donor_qwen3*8worlds*.json", "cross_epoch_donor_qwen3*.json"),
            require_complete=True,
        )
    )
    if ce_path and ce_path.exists() and ce_qwen_path and ce_qwen_path.exists():
        if not args.dual_only:
            print(f"Rendering single-family Wave 6A from {ce_path}...")
            plot_cross_epoch_donor_swap(json.loads(ce_path.read_text()), out_dir)
            rendered += 1
        ce_dual_stem = args.cross_epoch_stem or ("fig_cross_epoch_donor_swap" if args.dual_only else "fig_cross_epoch_donor_swap_dual")
        print(f"Rendering DUAL-FAMILY Wave 6A from {ce_path} + {ce_qwen_path} -> {ce_dual_stem}...")
        plot_cross_epoch_donor_swap_dual(json.loads(ce_path.read_text()), json.loads(ce_qwen_path.read_text()), out_dir, stem=ce_dual_stem)
        rendered += 1
    elif ce_path and ce_path.exists():
        print(f"Rendering Wave 6A from {ce_path}...")
        plot_cross_epoch_donor_swap(json.loads(ce_path.read_text()), out_dir)
        rendered += 1
    elif ce_qwen_path and ce_qwen_path.exists():
        print(f"Rendering Wave 6A from {ce_qwen_path}...")
        plot_cross_epoch_donor_swap(json.loads(ce_qwen_path.read_text()), out_dir)
        rendered += 1

    mq_path = Path(args.mquake) if args.mquake else (
        None if explicit_mode and not args.qwen_json else _discover_latest(
            res_dir, ("mquake_smollm2*8blocks*.json", "mquake_real_rem*.json", "mquake_smollm2*.json", "mquake_*.json"), require_complete=True
        )
    )
    mq_qwen_path = Path(args.qwen_json) if args.qwen_json else (
        None if explicit_mode and not args.mquake else _discover_latest(
            res_dir, ("mquake_qwen3*8blocks*.json", "mquake_qwen3*.json"), require_complete=True
        )
    )
    if mq_path and mq_path.exists() and mq_qwen_path and mq_qwen_path.exists():
        if not args.dual_only:
            print(f"Rendering single-family Wave 6B from {mq_path}...")
            plot_mquake_real_rem(json.loads(mq_path.read_text()), out_dir)
            rendered += 1
        mq_dual_stem = args.mquake_stem or ("fig_mquake_real_rem" if args.dual_only else "fig_mquake_real_rem_dual")
        print(f"Rendering DUAL-FAMILY Wave 6B from {mq_path} + {mq_qwen_path} -> {mq_dual_stem}...")
        plot_mquake_real_rem_dual(json.loads(mq_path.read_text()), json.loads(mq_qwen_path.read_text()), out_dir, stem=mq_dual_stem)
        rendered += 1
    elif mq_path and mq_path.exists():
        print(f"Rendering Wave 6B from {mq_path}...")
        plot_mquake_real_rem(json.loads(mq_path.read_text()), out_dir)
        rendered += 1
    elif mq_qwen_path and mq_qwen_path.exists():
        print(f"Rendering Wave 6B from {mq_qwen_path}...")
        plot_mquake_real_rem(json.loads(mq_qwen_path.read_text()), out_dir)
        rendered += 1

    sc_path = Path(args.sleep_code_v4) if args.sleep_code_v4 else (
        None if explicit_mode else _discover_latest(res_dir, ("sleep_code_v4*.json", "repo_sleep_v4*.json"))
    )
    if sc_path and sc_path.exists():
        print(f"Rendering Powered Sleep-Code v4 from {sc_path} -> {args.sleep_code_v4_stem}...")
        plot_sleepcode_v4(json.loads(sc_path.read_text()), out_dir, stem=args.sleep_code_v4_stem)
        rendered += 1

    zbf_path = Path(args.zerobuf_factorial) if args.zerobuf_factorial else (
        None if explicit_mode else _discover_latest(res_dir, ("zerobuf_factorial_*.json",))
    )
    if zbf_path and zbf_path.exists():
        print(f"Rendering Wave 6D 2x2 Zero-Buffer Factorial from {zbf_path}...")
        plot_zerobuf_factorial(json.loads(zbf_path.read_text()), out_dir)
        rendered += 1

    if rendered == 0:
        print("No completed Wave 6 JSON archives found yet. Pass --self-test or specify --cross-epoch / --mquake / --qwen-json / --sleep-code-v4 / --zerobuf-factorial.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
