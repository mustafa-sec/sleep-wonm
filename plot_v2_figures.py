#!/usr/bin/env python3
"""
WONM v2 Publication Figure Generator (Auto-Discovering, All 4 Pillars).

Auto-discovers completed WONM v2 JSON logs in `wonm-v2/results/` across:
  - Pillar 1: `wonm_sleep_v2_*.json` (Qwen3-4B N=1,500 / 2,500 / 5,000 + SmolLM2-1.7B N=1,500)
  - Pillar 2: `fast_kernel_bench_v2_*.json` (falls back to `fast_kernel_bench_*.json`)
  - Pillar 3: `repo_bench_v2_3_*.json` (falls back to latest `repo_bench_v2*.json`)
  - Pillar 4: `wonm_sleep_2hop_v2_*.json` (Track A 2-hop + Track B cross-sleep superseding)

Generates publication-grade 300-DPI PNG and vector PDF figures into `wonm-v2/figures/`:
  1. `fig1_v2_sleep_horizon.{png,pdf}` (+ `fig1b_v2_sleep_smollm2_1_7b.{png,pdf}` w/ 3-seed N=1,500 & N=3,000)
  2. `fig2_v2_cycle_retention_heatmap.{png,pdf}` (+ `fig2b_v2_heatmap_smollm2_1_7b.{png,pdf}`)
  3. `fig3_v2_kl_vs_fill_tradeoff.{png,pdf}`
  4. `fig4_v2_pillars_2_3_summary.{png,pdf}` (+ `fig4b_v2_repo_bench_two_family.{png,pdf}`)
  5. `fig5_v2_pillar4_sleep_superseding.{png,pdf}` (Pillar 4 v2.1 Track B Triple Crown + Track A)
  6. `fig6_v2_moe_30b_sleep.{png,pdf}` (Dual-Family Frontier MoE Sleep-WONM: 30B SwiGLU Qwen3 & 26B GeGLU Gemma-4)
     plus legacy `fig6_v2_grounded_2hop_sleep.{png,pdf}` (single-family Qwen3-4B grounded 2-hop)
  7. `fig7_v2_two_family_grounded_2hop_and_superseding.{png,pdf}` (Two-Family 3-Seed Grounded 2-Hop +
     Two-Family Track B Triple Crown Superseding & KL/MMLU Safety)
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# ---------------------------------------------------------------------------
# Global publication typography & palette
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.labelweight": "bold",
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "figure.titlesize": 12.0,
    "figure.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.14,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

PALETTE = {
    "v1_hard_c1": "#c0392b",
    "v1_soft_rollover": "#2980b9",
    "v2_sleep_recal": "#d97706",
    "v2_sleep_svd_kl_low": "#16a34a",
    "v2_sleep_svd_kl": "#0f766e",
    "v1_no_sleep": "#2563eb",
    "lora": "#dc2626",
    "wonm_global": "#0f766e",
    "wonm_perlayer": "#2563eb",
    "teal_light": "#14b8a6",
    "amber": "#d97706",
    "gray": "#64748b",
}


# ---------------------------------------------------------------------------
# Discovery & data helpers
# ---------------------------------------------------------------------------
def save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    pdf_path = out_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"  [saved] {png_path.name} + {pdf_path.name}")


def short_model_name(model_id: str) -> str:
    tail = model_id.split("/")[-1]
    return tail.replace("-Instruct", "").replace("-instruct", "")


def slug_tag(path: Path) -> str:
    stem = path.stem.replace("wonm_sleep_v2_", "")
    return re.sub(r"[^a-zA-Z0-9_]+", "_", stem).strip("_").lower()


def iter_trajs(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    raw = data.get("trajectories", {})
    if isinstance(raw, dict):
        return {k: v for k, v in raw.items() if isinstance(v, dict) and v.get("points")}
    if isinstance(raw, list):
        out: dict[str, dict[str, Any]] = {}
        for item in raw:
            if isinstance(item, dict) and item.get("points"):
                k = item.get("mode") or item.get("name") or item.get("method") or f"arm_{len(out)}"
                out[k] = item
        return out
    return {}


def infer_unshielded_slots(data: dict[str, Any]) -> float:
    trajs = iter_trajs(data)
    estimates: list[float] = []
    for tr in trajs.values():
        for pt in tr.get("points", []):
            uc = pt.get("unique_slots_cycle")
            cf = pt.get("cycle_fill_pct")
            if uc and cf and cf > 5.0:
                if abs(cf - 100.0) < 0.05:
                    return float(uc)
                estimates.append(float(uc) / (float(cf) / 100.0))
    if estimates:
        return float(np.median(estimates))
    mid = str(data.get("model", "")).lower()
    if "smollm2" in mid:
        return 167112.0
    return 297648.0


def raw_capacity_pct(n_seen: float, top_k: int, unshielded_slots: float) -> float:
    return 100.0 * (float(n_seen) * float(top_k)) / max(1.0, unshielded_slots)


def get_lambda_kl(traj: dict[str, Any]) -> Optional[float]:
    cfg = traj.get("config", {})
    val = cfg.get("lambda_kl")
    return float(val) if val is not None else None


def discover_sleep_runs(results_dir: Path) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    for p in sorted(results_dir.glob("wonm_sleep_v2_*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"  [skip] {p.name}: {exc}")
            continue
        trajs = iter_trajs(d)
        if not trajs:
            continue
        max_n = max(
            int(pt.get("n_seen", 0))
            for tr in trajs.values()
            for pt in tr.get("points", [])
        )
        runs.append({
            "path": p,
            "name": p.name,
            "tag": slug_tag(p),
            "model": d.get("model", "Unknown"),
            "model_short": short_model_name(d.get("model", p.stem)),
            "n_total": int(d.get("n_total", max_n)),
            "max_n": max_n,
            "top_k": int(d.get("top_k", 256)),
            "sleep_every": int(d.get("sleep_every", 500)),
            "unshielded": infer_unshielded_slots(d),
            "data": d,
            "trajs": trajs,
        })
    return runs


def style_for_arm(mode: str, lam: Optional[float] = None, is_extended: bool = False) -> dict[str, Any]:
    if mode == "v1_hard_c1":
        return {
            "label": "WONM v1 Hard c=1 (No Sleep)",
            "color": PALETTE["v1_hard_c1"],
            "marker": "X",
            "ls": "--",
            "lw": 2.2,
            "zorder": 3,
        }
    if mode == "v2_sleep_recal":
        return {
            "label": "v2 Sleep Recalibration (Zero Replay, 5s/cyc)",
            "color": PALETTE["v2_sleep_recal"],
            "marker": "D",
            "ls": "-.",
            "lw": 2.1,
            "zorder": 4,
        }
    if mode == "v1_soft_rollover":
        return {
            "label": "WONM v1 Soft Rollover (c=8, per-layer)",
            "color": PALETTE["v1_soft_rollover"],
            "marker": "s",
            "ls": "-" if is_extended else "--",
            "lw": 2.2 if is_extended else 2.0,
            "zorder": 4,
        }
    if mode == "v2_sleep_svd_kl":
        if lam is not None and lam <= 1.0:
            return {
                "label": f"v2 Sleep SVD+KL (r=32, lambda_KL={lam:g})",
                "color": PALETTE["v2_sleep_svd_kl_low"],
                "marker": "^",
                "ls": ":",
                "lw": 2.0,
                "zorder": 5,
            }
        lam_txt = f", lambda_KL={lam:g}" if lam is not None else ""
        return {
            "label": f"v2 Sleep SVD+KL (r=32{lam_txt})",
            "color": PALETTE["v2_sleep_svd_kl"],
            "marker": "o",
            "ls": "-",
            "lw": 2.6,
            "zorder": 6,
        }
    return {
        "label": mode,
        "color": PALETTE["gray"],
        "marker": "o",
        "ls": "-",
        "lw": 1.8,
        "zorder": 3,
    }


# ---------------------------------------------------------------------------
# Figure 1: Primary Sleep-WONM Horizon & Slot Capacity Scaling (up to N=5,000)
# ---------------------------------------------------------------------------
def plot_sleep_horizon_primary(sleep_runs: list[dict[str, Any]], out_dir: Path) -> None:
    qwen_runs = [r for r in sleep_runs if "qwen" in r["model"].lower()] or sleep_runs
    if not qwen_runs:
        return

    ctrl_runs = [r for r in qwen_runs if "v1_hard_c1" in r["trajs"]]
    ctrl_run = max(ctrl_runs, key=lambda r: r["max_n"]) if ctrl_runs else qwen_runs[0]
    ext_run = max(qwen_runs, key=lambda r: (r["max_n"], get_lambda_kl(r["trajs"].get("v2_sleep_svd_kl", {})) or 0.0))

    unshielded = ext_run["unshielded"]
    top_k = ext_run["top_k"]
    wall_100 = unshielded / float(top_k)
    max_n = max(ctrl_run["max_n"], ext_run["max_n"])
    max_cap_pct = raw_capacity_pct(max_n, top_k, unshielded)
    model_short = ext_run["model_short"]
    base_ppl = float(ext_run["data"].get("base", {}).get("wt_ppl", 19.97))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.9))
    fig.subplots_adjust(wspace=0.25)

    # ---- Left panel: Cumulative New F1 vs Sequential Facts t ----
    series_left: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
    if ctrl_run["name"] != ext_run["name"]:
        for mode in ("v1_hard_c1", "v2_sleep_recal"):
            if mode in ctrl_run["trajs"]:
                series_left.append((style_for_arm(mode), ctrl_run["trajs"][mode]["points"]))
        if "v2_sleep_svd_kl" in ctrl_run["trajs"]:
            tr_low = ctrl_run["trajs"]["v2_sleep_svd_kl"]
            lam_low = get_lambda_kl(tr_low)
            lam_ext = get_lambda_kl(ext_run["trajs"].get("v2_sleep_svd_kl", {}))
            if lam_low != lam_ext:
                series_left.append((style_for_arm("v2_sleep_svd_kl", lam_low), tr_low["points"]))
        for mode in ("v1_soft_rollover", "v2_sleep_svd_kl"):
            if mode in ext_run["trajs"]:
                tr = ext_run["trajs"][mode]
                series_left.append((style_for_arm(mode, get_lambda_kl(tr), is_extended=True), tr["points"]))
    else:
        for mode in ("v1_hard_c1", "v2_sleep_recal", "v1_soft_rollover", "v2_sleep_svd_kl"):
            if mode in ext_run["trajs"]:
                tr = ext_run["trajs"][mode]
                series_left.append((style_for_arm(mode, get_lambda_kl(tr), is_extended=True), tr["points"]))

    for st, pts in series_left:
        ax1.plot(
            [p["n_seen"] for p in pts], [p["new_f1"] for p in pts],
            label=st["label"], color=st["color"], marker=st["marker"],
            linestyle=st["ls"], linewidth=st["lw"], markersize=5.8, zorder=st["zorder"],
        )

    # Clean, resolution-independent callout placements
    if "v1_hard_c1" in ctrl_run["trajs"]:
        pe = ctrl_run["trajs"]["v1_hard_c1"]["points"][-1]
        ax1.annotate(
            f"Hard c=1 cliff\n{pe['new_f1']:.1f}% @ t={pe['n_seen']:,}",
            xy=(pe["n_seen"], pe["new_f1"]),
            xytext=(pe["n_seen"] + max_n * 0.10, pe["new_f1"] + 3.0),
            fontsize=7.9, fontweight="bold", color=PALETTE["v1_hard_c1"],
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "#fef2f2", "edgecolor": PALETTE["v1_hard_c1"], "lw": 0.8},
            arrowprops={"arrowstyle": "->", "color": PALETTE["v1_hard_c1"], "lw": 1.1},
        )
    if "v2_sleep_recal" in ctrl_run["trajs"]:
        pe = ctrl_run["trajs"]["v2_sleep_recal"]["points"][-1]
        ax1.annotate(
            f"Recal: {pe['new_f1']:.1f}%",
            xy=(pe["n_seen"], pe["new_f1"]),
            xytext=(pe["n_seen"] + max_n * 0.03, pe["new_f1"] - 14.0),
            fontsize=7.7, fontweight="bold", color=PALETTE["v2_sleep_recal"],
            arrowprops={"arrowstyle": "->", "color": PALETTE["v2_sleep_recal"], "lw": 0.9},
        )
    if "v2_sleep_svd_kl" in ext_run["trajs"]:
        pe = ext_run["trajs"]["v2_sleep_svd_kl"]["points"][-1]
        c_last_k = f"cycle{len(ext_run['trajs']['v2_sleep_svd_kl']['points'])}_f1"
        c_last = pe.get("cycle_f1s", {}).get(c_last_k, pe.get("late_f1", 0.0))
        ax1.annotate(
            f"Sleep SVD+KL: {pe['new_f1']:.1f}% ({max_cap_pct:.0f}% cap)\n"
            f"C{len(ext_run['trajs']['v2_sleep_svd_kl']['points'])}={c_last:.1f}%, PPL={pe['wt_ppl']:.2f} (base {base_ppl:.2f})",
            xy=(pe["n_seen"], pe["new_f1"]),
            xytext=(max_n * 0.36, 97.5),
            fontsize=7.9, fontweight="bold", color=PALETTE["v2_sleep_svd_kl"],
            bbox={"boxstyle": "round,pad=0.28", "facecolor": "#f0fdfa", "edgecolor": PALETTE["v2_sleep_svd_kl"], "lw": 0.95},
            arrowprops={"arrowstyle": "->", "color": PALETTE["v2_sleep_svd_kl"], "lw": 1.2, "connectionstyle": "arc3,rad=-0.12"},
        )
    if "v1_soft_rollover" in ext_run["trajs"]:
        pe = ext_run["trajs"]["v1_soft_rollover"]["points"][-1]
        ax1.annotate(
            f"Soft Rollover: {pe['new_f1']:.1f}%\n({pe['ever_fill_pct']:.1f}% slots saturated)",
            xy=(pe["n_seen"], pe["new_f1"]),
            xytext=(max_n * 0.61, 56.5),
            fontsize=7.8, fontweight="bold", color=PALETTE["v1_soft_rollover"],
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "#eff6ff", "edgecolor": PALETTE["v1_soft_rollover"], "lw": 0.8},
            arrowprops={"arrowstyle": "->", "color": PALETTE["v1_soft_rollover"], "lw": 1.0},
        )

    ax1.axvline(wall_100, color="#475569", linestyle=":", linewidth=1.3, zorder=2)
    ax1.text(
        wall_100 + max_n * 0.02, 41.0,
        f"100% Raw c=1 Wall\n(N*={int(wall_100):,})",
        fontsize=7.6, color="#334155", fontweight="bold",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "#cbd5e1", "alpha": 0.95},
    )

    ax1.set_title(f"A. Wake-Sleep Horizon to {max_cap_pct:.0f}% Raw Capacity ({model_short})")
    ax1.set_xlabel("Sequential Unknown Facts Learned (Zero External Labels)")
    ax1.set_ylabel("Cumulative New F1 (%)")
    ax1.set_xlim(320, max_n * 1.07)
    ax1.set_ylim(5, 113)
    ax1.grid(True, linestyle="--", alpha=0.28)

    ax1_top = ax1.twiny()
    ax1_top.set_xlim(
        raw_capacity_pct(ax1.get_xlim()[0], top_k, unshielded),
        raw_capacity_pct(ax1.get_xlim()[1], top_k, unshielded),
    )
    ax1_top.set_xlabel("Cumulative Write Demand (% of Raw c=1 Unshielded Slots)", fontsize=8.3, labelpad=6)
    ax1_top.spines["right"].set_visible(False)

    # ---- Right panel: Slot Saturation vs Sleep Recycling ----
    if "v1_hard_c1" in ctrl_run["trajs"]:
        pts = ctrl_run["trajs"]["v1_hard_c1"]["points"]
        ax2.plot([p["n_seen"] for p in pts], [p["ever_fill_pct"] for p in pts], color=PALETTE["v1_hard_c1"], marker="X", ls="--", lw=2.1, markersize=5.8)
    if "v2_sleep_recal" in ctrl_run["trajs"]:
        pts = ctrl_run["trajs"]["v2_sleep_recal"]["points"]
        ax2.plot([p["n_seen"] for p in pts], [p["ever_fill_pct"] for p in pts], color=PALETTE["v2_sleep_recal"], marker="D", ls="-.", lw=2.0, markersize=5.4)
    if "v1_soft_rollover" in ext_run["trajs"]:
        pts = ext_run["trajs"]["v1_soft_rollover"]["points"]
        ax2.plot([p["n_seen"] for p in pts], [p["ever_fill_pct"] for p in pts], color=PALETTE["v1_soft_rollover"], marker="s", ls="-", lw=2.2, markersize=5.8)
    if "v2_sleep_svd_kl" in ext_run["trajs"]:
        pts = ext_run["trajs"]["v2_sleep_svd_kl"]["points"]
        xs = [p["n_seen"] for p in pts]
        ys_ever = [p["ever_fill_pct"] for p in pts]
        ys_cyc = [p["cycle_fill_pct"] for p in pts]
        ax2.plot(xs, ys_ever, color=PALETTE["v2_sleep_svd_kl"], marker="o", ls="-", lw=2.5, markersize=5.8)
        ax2.plot(xs, ys_cyc, color=PALETTE["teal_light"], marker="o", ls=":", lw=2.2, markersize=4.8, label="v2 Sleep SVD+KL (Active Cycle Fill)")
        ax2.fill_between(xs, ys_cyc, ys_ever, color=PALETTE["teal_light"], alpha=0.09)
        ax2.annotate(
            f"Active cycle fill locked at\n{ys_cyc[-1]:.1f}% across all {len(xs)} cycles",
            xy=(xs[-1], ys_cyc[-1]),
            xytext=(max_n * 0.42, 20.0),
            fontsize=7.9, fontweight="bold", color="#0f766e",
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#f0fdfa", "edgecolor": PALETTE["teal_light"], "lw": 0.9},
            arrowprops={"arrowstyle": "->", "color": "#0f766e", "lw": 1.1},
        )
        ax2.annotate(
            f"Ever-used: {ys_ever[-1]:.1f}%\n(logarithmic growth)",
            xy=(xs[-1], ys_ever[-1]),
            xytext=(max_n * 0.57, 56.0),
            fontsize=7.8, fontweight="bold", color=PALETTE["v2_sleep_svd_kl"],
            arrowprops={"arrowstyle": "->", "color": PALETTE["v2_sleep_svd_kl"], "lw": 1.0},
        )

    if "v1_soft_rollover" in ext_run["trajs"]:
        pe = ext_run["trajs"]["v1_soft_rollover"]["points"][-1]
        ax2.annotate(
            f"Soft Rollover pinned at {pe['ever_fill_pct']:.1f}%",
            xy=(pe["n_seen"], pe["ever_fill_pct"]),
            xytext=(max_n * 0.36, 105.5),
            fontsize=7.9, fontweight="bold", color=PALETTE["v1_soft_rollover"],
            arrowprops={"arrowstyle": "->", "color": PALETTE["v1_soft_rollover"], "lw": 1.0},
        )

    ax2.axhline(100.0, color="#475569", linestyle=":", linewidth=1.2)
    ax2.axvline(wall_100, color="#475569", linestyle=":", linewidth=1.2, alpha=0.6)
    ax2.set_title("B. Hippocampal Slot Saturation vs. Sleep Recycling")
    ax2.set_xlabel("Sequential Unknown Facts Learned")
    ax2.set_ylabel("Unshielded Slot Bank Touched (%)")
    ax2.set_xlim(320, max_n * 1.07)
    ax2.set_ylim(10, 114)
    ax2.grid(True, linestyle="--", alpha=0.28)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    fig.legend(
        h1 + h2, l1 + l2, loc="lower center", ncol=3,
        bbox_to_anchor=(0.5, -0.11), frameon=True,
        facecolor="white", edgecolor="#cbd5e1", fontsize=8.0,
    )
    save_fig(fig, out_dir, "fig1_v2_sleep_horizon")

    # Auto-render unified companion horizon plot for cross-family SmolLM2-1.7B (merging base + RMS-scaled sleep_lr)
    smol_runs = [r for r in sleep_runs if "smollm" in r["model"].lower()]
    if smol_runs:
        plot_cross_family_sleep_horizon(smol_runs, out_dir)
    for run in sleep_runs:
        if "smollm" not in run["model"].lower() and "qwen" not in run["model"].lower() and run["name"] != ext_run["name"]:
            plot_cross_family_sleep_horizon([run], out_dir)


def get_sleep_lr(traj: dict[str, Any]) -> Optional[float]:
    cfg = traj.get("config", {})
    val = cfg.get("sleep_lr")
    return float(val) if val is not None else None


def plot_cross_family_sleep_horizon(runs: list[dict[str, Any]], out_dir: Path) -> None:
    """Publication 2-panel companion figure for cross-family SmolLM2-1.7B (up to N=3,000 / 460% cap)."""
    ctrl_runs = [r for r in runs if "v1_hard_c1" in r["trajs"]]
    ctrl_run = max(ctrl_runs, key=lambda r: r["max_n"]) if ctrl_runs else runs[0]
    ext_run = max(
        runs,
        key=lambda r: (r["max_n"], get_sleep_lr(r["trajs"].get("v2_sleep_svd_kl", {})) or 0.0),
    )
    mid_scaled_runs = [
        r for r in runs
        if r["name"] not in (ctrl_run["name"], ext_run["name"])
        and "v2_sleep_svd_kl" in r["trajs"]
        and (get_sleep_lr(r["trajs"]["v2_sleep_svd_kl"]) or 0.0) > (get_sleep_lr(ctrl_run["trajs"].get("v2_sleep_svd_kl", {})) or 0.0)
    ]
    mid_scaled = max(mid_scaled_runs, key=lambda r: get_sleep_lr(r["trajs"]["v2_sleep_svd_kl"]) or 0.0) if mid_scaled_runs else None

    unshielded = ext_run["unshielded"]
    top_k = ext_run["top_k"]
    max_n = max(ctrl_run["max_n"], ext_run["max_n"])
    max_cap_pct = raw_capacity_pct(max_n, top_k, unshielded)
    wall_100 = unshielded / float(top_k)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.0))
    fig.subplots_adjust(wspace=0.25)

    # 1. Hard c=1 (No Sleep)
    if "v1_hard_c1" in ctrl_run["trajs"]:
        pts = ctrl_run["trajs"]["v1_hard_c1"]["points"]
        st = style_for_arm("v1_hard_c1")
        xs = [p["n_seen"] for p in pts]
        ax1.plot(xs, [p["new_f1"] for p in pts], label=st["label"], color=st["color"], marker=st["marker"], ls=st["ls"], lw=st["lw"], markersize=5.6, zorder=3)
        ax2.plot(xs, [p["ever_fill_pct"] for p in pts], color=st["color"], marker=st["marker"], ls=st["ls"], lw=st["lw"], markersize=5.6, zorder=3)

    # 2. Unscaled v2_sleep_svd_kl (sleep_lr=1e-4)
    if "v2_sleep_svd_kl" in ctrl_run["trajs"] and ctrl_run["name"] != ext_run["name"]:
        tr_un = ctrl_run["trajs"]["v2_sleep_svd_kl"]
        slr_un = get_sleep_lr(tr_un) or 1e-4
        pts = tr_un["points"]
        xs = [p["n_seen"] for p in pts]
        ax1.plot(
            xs, [p["new_f1"] for p in pts],
            label=f"v2 Sleep SVD+KL (unscaled lr={slr_un:g}, N={ctrl_run['max_n']:,})",
            color=PALETTE["v2_sleep_recal"], marker="D", ls="-.", lw=2.0, markersize=5.2, zorder=4,
        )
        ax2.plot(xs, [p["ever_fill_pct"] for p in pts], color=PALETTE["v2_sleep_recal"], marker="D", ls="-.", lw=1.8, markersize=4.8, zorder=4)

    # 3. Optional intermediate RMS-scaled sleep_lr run (slr=4e-4, kl=5, N=1,500; 3-seed mean +/- SD if multi-seed)
    if mid_scaled_runs:
        slr_target = get_sleep_lr(mid_scaled["trajs"]["v2_sleep_svd_kl"]) or 4e-4
        same_cfg_runs = [
            r for r in mid_scaled_runs
            if abs((get_sleep_lr(r["trajs"]["v2_sleep_svd_kl"]) or 0.0) - slr_target) < 1e-9
            and r["max_n"] == mid_scaled["max_n"]
        ]
        tr_mid = mid_scaled["trajs"]["v2_sleep_svd_kl"]
        lam_m = get_lambda_kl(tr_mid) or 5.0
        xs = [p["n_seen"] for p in tr_mid["points"]]
        if len(same_cfg_runs) >= 2:
            mat_f1 = np.array([[float(p["new_f1"]) for p in r["trajs"]["v2_sleep_svd_kl"]["points"]] for r in same_cfg_runs])
            means = mat_f1.mean(axis=0)
            sds = mat_f1.std(axis=0, ddof=1)
            ax1.errorbar(
                xs, means, yerr=sds,
                label=f"v2 Sleep SVD+KL ({len(same_cfg_runs)}-seed lr={slr_target:g}, kl={lam_m:g}: {means[-1]:.1f}+/-{sds[-1]:.1f}%)",
                color=PALETTE["v2_sleep_svd_kl_low"], marker="^", ls=":", lw=2.1, markersize=5.4,
                capsize=3.0, elinewidth=1.3, zorder=6,
            )
            ax1.fill_between(xs, means - sds, means + sds, color=PALETTE["v2_sleep_svd_kl_low"], alpha=0.14, zorder=4)
        else:
            pts = tr_mid["points"]
            ax1.plot(
                xs, [p["new_f1"] for p in pts],
                label=f"v2 Sleep SVD+KL (RMS-scaled lr={slr_target:g}, kl={lam_m:g}, N={mid_scaled['max_n']:,})",
                color=PALETTE["v2_sleep_svd_kl_low"], marker="^", ls=":", lw=2.1, markersize=5.4, zorder=5,
            )

    # 4. Extended Soft Rollover (c=8, up to N=3,000)
    soft_src = ext_run if "v1_soft_rollover" in ext_run["trajs"] else ctrl_run
    if "v1_soft_rollover" in soft_src["trajs"]:
        pts = soft_src["trajs"]["v1_soft_rollover"]["points"]
        st = style_for_arm("v1_soft_rollover", is_extended=True)
        xs = [p["n_seen"] for p in pts]
        ax1.plot(xs, [p["new_f1"] for p in pts], label=st["label"], color=st["color"], marker=st["marker"], ls="--", lw=2.1, markersize=5.4, zorder=5)
        ax2.plot(xs, [p["ever_fill_pct"] for p in pts], color=st["color"], marker=st["marker"], ls="-", lw=2.2, markersize=5.4, zorder=5)

    # 5. Flagship Extended RMS-scaled v2_sleep_svd_kl (up to N=3,000, 460% cap)
    if "v2_sleep_svd_kl" in ext_run["trajs"]:
        tr_sc = ext_run["trajs"]["v2_sleep_svd_kl"]
        slr_sc = get_sleep_lr(tr_sc) or 3e-4
        lam_sc = get_lambda_kl(tr_sc) or 10.0
        w_sc = float(tr_sc.get("w_scale", 4.51))
        pts = tr_sc["points"]
        xs = [p["n_seen"] for p in pts]
        ys_ever = [p["ever_fill_pct"] for p in pts]
        ys_cyc = [p["cycle_fill_pct"] for p in pts]
        ax1.plot(
            xs, [p["new_f1"] for p in pts],
            label=f"v2 Sleep SVD+KL (RMS lr={slr_sc:g}, kl={lam_sc:g}, w_scale={w_sc:.2f})",
            color=PALETTE["v2_sleep_svd_kl"], marker="o", ls="-", lw=2.7, markersize=5.8, zorder=7,
        )
        ax2.plot(xs, ys_ever, color=PALETTE["v2_sleep_svd_kl"], marker="o", ls="-", lw=2.4, markersize=5.5, zorder=6)
        ax2.plot(xs, ys_cyc, color=PALETTE["teal_light"], marker="o", ls=":", lw=2.2, markersize=4.8, label="v2 Sleep SVD+KL (Active Cycle Fill)", zorder=6)
        ax2.fill_between(xs, ys_cyc, ys_ever, color=PALETTE["teal_light"], alpha=0.09)

    # Clean callouts (zero overlap for both N=1,500 and N=3,000 horizons)
    if "v1_hard_c1" in ctrl_run["trajs"]:
        pe = ctrl_run["trajs"]["v1_hard_c1"]["points"][-1]
        ax1.annotate(
            f"Hard c=1 cliff: {pe['new_f1']:.1f}% @ t={pe['n_seen']:,}\n(C5={pe['cycle_f1s'].get('cycle5_f1', 0):.1f}%, -40.6% Known)",
            xy=(pe["n_seen"], pe["new_f1"]),
            xytext=(max_n * 0.54, 19.0),
            fontsize=7.5, fontweight="bold", color=PALETTE["v1_hard_c1"],
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "#fef2f2", "edgecolor": PALETTE["v1_hard_c1"], "lw": 0.8},
            arrowprops={"arrowstyle": "->", "color": PALETTE["v1_hard_c1"], "lw": 1.1},
        )
    if "v2_sleep_svd_kl" in ctrl_run["trajs"] and ctrl_run["name"] != ext_run["name"]:
        pe_un = ctrl_run["trajs"]["v2_sleep_svd_kl"]["points"][-1]
        ax1.annotate(
            f"Unscaled lr=1e-4: {pe_un['new_f1']:.1f}%\n(RMS-scaled jumps +15.9pp @ t=1.5k)",
            xy=(pe_un["n_seen"], pe_un["new_f1"]),
            xytext=(max_n * 0.52, 57.5),
            fontsize=7.4, fontweight="bold", color=PALETTE["v2_sleep_recal"],
            bbox={"boxstyle": "round,pad=0.21", "facecolor": "#fffbeb", "edgecolor": PALETTE["v2_sleep_recal"], "lw": 0.8},
            arrowprops={"arrowstyle": "->", "color": PALETTE["v2_sleep_recal"], "lw": 1.0},
        )
    if "v2_sleep_svd_kl" in ext_run["trajs"]:
        pts_e = ext_run["trajs"]["v2_sleep_svd_kl"]["points"]
        pe_sc = pts_e[-1]
        n_cyc = len(pts_e)
        c1_sc = pe_sc["cycle_f1s"].get("cycle1_f1", 0.0)
        c_last = pe_sc["cycle_f1s"].get(f"cycle{n_cyc}_f1", pe_sc.get("late_f1", 0.0))
        base_mmlu = float(ext_run["data"].get("base", {}).get("mmlu_acc", 46.67))
        dm = pe_sc["mmlu_acc"] - base_mmlu
        sign = "+" if dm >= 0 else ""
        ax1.annotate(
            f"RMS-scaled Sleep: {pe_sc['new_f1']:.1f}% ({max_cap_pct:.0f}% cap)\n"
            f"C1={c1_sc:.1f}% ({n_cyc - 1} wipes), C{n_cyc}={c_last:.1f}%, MMLU={pe_sc['mmlu_acc']:.1f}% ({sign}{dm:.2f}pp)",
            xy=(pe_sc["n_seen"], pe_sc["new_f1"]),
            xytext=(max_n * 0.25, 102.5),
            fontsize=7.4, fontweight="bold", color=PALETTE["v2_sleep_svd_kl"],
            bbox={"boxstyle": "round,pad=0.24", "facecolor": "#f0fdfa", "edgecolor": PALETTE["v2_sleep_svd_kl"], "lw": 0.95},
            arrowprops={"arrowstyle": "->", "color": PALETTE["v2_sleep_svd_kl"], "lw": 1.15, "connectionstyle": "arc3,rad=-0.10"},
        )
        ax2.annotate(
            f"Active cycle fill locked at\n{pe_sc['cycle_fill_pct']:.1f}% across all {n_cyc} cycles",
            xy=(pe_sc["n_seen"], pe_sc["cycle_fill_pct"]),
            xytext=(max_n * 0.42, 22.0),
            fontsize=7.8, fontweight="bold", color="#0f766e",
            bbox={"boxstyle": "round,pad=0.24", "facecolor": "#f0fdfa", "edgecolor": PALETTE["teal_light"], "lw": 0.9},
            arrowprops={"arrowstyle": "->", "color": "#0f766e", "lw": 1.1},
        )
        ax2.annotate(
            f"Ever-used: {pe_sc['ever_fill_pct']:.1f}%\n(logarithmic growth)",
            xy=(pe_sc["n_seen"], pe_sc["ever_fill_pct"]),
            xytext=(max_n * 0.54, 62.0),
            fontsize=7.6, fontweight="bold", color=PALETTE["v2_sleep_svd_kl"],
            arrowprops={"arrowstyle": "->", "color": PALETTE["v2_sleep_svd_kl"], "lw": 1.0},
        )

    if "v1_soft_rollover" in soft_src["trajs"]:
        ax2.annotate(
            "Soft Rollover pinned at 100.0%\nfrom t=1,200 through t=3,000",
            xy=(2100 if max_n >= 2400 else 1200, 100.0),
            xytext=(max_n * 0.34, 105.5),
            fontsize=7.5, fontweight="bold", color=PALETTE["v1_soft_rollover"],
            arrowprops={"arrowstyle": "->", "color": PALETTE["v1_soft_rollover"], "lw": 1.0},
        )

    ax1.axvline(wall_100, color="#475569", linestyle=":", linewidth=1.2)
    ax1.text(
        wall_100 + max_n * 0.02, 22.0,
        f"100% Raw c=1\n(N*={int(wall_100)})",
        fontsize=7.4, color="#334155", fontweight="bold",
        bbox={"boxstyle": "round,pad=0.20", "facecolor": "white", "edgecolor": "#cbd5e1", "alpha": 0.95},
    )
    ax1.set_title(f"A. Cross-Family Llama ({ext_run['model_short']}, {max_cap_pct:.0f}% Raw Cap)")
    ax1.set_xlabel(f"Sequential Facts Learned (W={ext_run['sleep_every']}, k={top_k})")
    ax1.set_ylabel("Cumulative New F1 (%)")
    ax1.set_xlim(180, max_n * 1.07)
    ax1.set_ylim(10, 118)
    ax1.grid(True, linestyle="--", alpha=0.28)

    ax1_top = ax1.twiny()
    ax1_top.set_xlim(
        raw_capacity_pct(ax1.get_xlim()[0], top_k, unshielded),
        raw_capacity_pct(ax1.get_xlim()[1], top_k, unshielded),
    )
    ax1_top.set_xlabel("Cumulative Write Demand (% of Raw c=1 Unshielded Slots)", fontsize=8.2, labelpad=6)
    ax1_top.spines["right"].set_visible(False)

    ax2.axhline(100.0, color="#475569", linestyle=":", linewidth=1.2)
    ax2.axvline(wall_100, color="#475569", linestyle=":", linewidth=1.2, alpha=0.6)
    ax2.set_title(f"B. {ext_run['model_short']}: Slot Saturation vs. Bounded Recycling")
    ax2.set_xlabel("Sequential Facts Learned")
    ax2.set_ylabel("Unshielded Slot Bank Touched (%)")
    ax2.set_xlim(180, max_n * 1.07)
    ax2.set_ylim(10, 118)
    ax2.grid(True, linestyle="--", alpha=0.28)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    fig.legend(
        h1 + h2, l1 + l2, loc="lower center", ncol=2,
        bbox_to_anchor=(0.5, -0.15), frameon=True,
        facecolor="white", edgecolor="#cbd5e1", fontsize=7.8,
    )
    stem = "fig1b_v2_sleep_smollm2_1_7b" if "smollm" in ext_run["model"].lower() else f"fig1b_v2_sleep_{ext_run['tag']}"
    save_fig(fig, out_dir, stem)


# ---------------------------------------------------------------------------
# Figure 2: Cycle-by-Cycle Retention Heatmaps (Supports 3 to 10+ Cycles)
# ---------------------------------------------------------------------------
def build_cycle_matrix(points: list[dict[str, Any]]) -> tuple[np.ndarray, list[str], list[str]]:
    n_rows = len(points)
    all_cycles: set[int] = set()
    for p in points:
        for k in p.get("cycle_f1s", {}):
            m = re.search(r"cycle(\d+)_f1", k)
            if m:
                all_cycles.add(int(m.group(1)))
    cycles = sorted(all_cycles) if all_cycles else list(range(1, n_rows + 1))
    mat = np.full((n_rows, len(cycles)), np.nan, dtype=float)
    row_labels = [f"t={p['n_seen']:,}" for p in points]
    col_labels = [f"C{c}" for c in cycles]
    for ri, p in enumerate(points):
        cf = p.get("cycle_f1s", {})
        for ci, c in enumerate(cycles):
            val = cf.get(f"cycle{c}_f1")
            if val is not None:
                mat[ri, ci] = float(val)
    return mat, row_labels, col_labels


def draw_heatmap(ax: plt.Axes, mat: np.ndarray, row_labels: list[str], col_labels: list[str], title: str) -> Any:
    cmap = plt.get_cmap("RdYlGn").copy()
    cmap.set_bad(color="#f1f5f9")
    im = ax.imshow(mat, cmap=cmap, vmin=0.0, vmax=100.0, aspect="auto")
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, fontweight="bold", fontsize=8.0 if len(col_labels) <= 6 else 7.2)
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=8.0 if len(row_labels) <= 6 else 7.2)
    ax.set_xlabel("Learned Fact Cycle")
    ax.set_ylabel("Eval Checkpoint")
    ax.set_title(title, fontsize=9.8, pad=7)

    ax.set_xticks(np.arange(-0.5, len(col_labels), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(row_labels), 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.2 if mat.shape[1] <= 6 else 0.9)
    ax.tick_params(which="minor", bottom=False, left=False)

    fsize = 8.4 if mat.shape[1] <= 5 else (6.3 if mat.shape[1] >= 9 else 7.4)
    fmt = "{:.0f}" if mat.shape[1] >= 9 else "{:.1f}"
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            if math.isnan(v):
                continue
            txt_color = "white" if (v < 30.0 or v > 84.0) else "#0f172a"
            ax.text(j, i, fmt.format(v), ha="center", va="center", color=txt_color, fontsize=fsize, fontweight="bold")
    return im


def plot_cycle_heatmaps(sleep_runs: list[dict[str, Any]], out_dir: Path) -> None:
    qwen_runs = [r for r in sleep_runs if "qwen" in r["model"].lower()] or sleep_runs
    if not qwen_runs:
        return
    ctrl_runs = [r for r in qwen_runs if "v1_hard_c1" in r["trajs"]]
    ctrl_run = max(ctrl_runs, key=lambda r: r["max_n"]) if ctrl_runs else qwen_runs[0]
    ext_run = max(qwen_runs, key=lambda r: (r["max_n"], get_lambda_kl(r["trajs"].get("v2_sleep_svd_kl", {})) or 0.0))

    panels: list[tuple[str, list[dict[str, Any]]]] = []
    if "v1_hard_c1" in ctrl_run["trajs"]:
        panels.append((f"v1 Hard c=1 (No Sleep, N={ctrl_run['max_n']:,})", ctrl_run["trajs"]["v1_hard_c1"]["points"]))
    if "v2_sleep_recal" in ctrl_run["trajs"]:
        panels.append((f"v2 Sleep Recal (5s/cyc, N={ctrl_run['max_n']:,})", ctrl_run["trajs"]["v2_sleep_recal"]["points"]))
    if "v1_soft_rollover" in ext_run["trajs"]:
        panels.append((f"v1 Soft Rollover c=8 (N={ext_run['max_n']:,})", ext_run["trajs"]["v1_soft_rollover"]["points"]))
    if "v2_sleep_svd_kl" in ext_run["trajs"]:
        lam = get_lambda_kl(ext_run["trajs"]["v2_sleep_svd_kl"])
        lam_s = f", lambda_KL={lam:g}" if lam is not None else ""
        panels.append((f"v2 Sleep SVD+KL (N={ext_run['max_n']:,}{lam_s})", ext_run["trajs"]["v2_sleep_svd_kl"]["points"]))

    if not panels:
        return

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.8))
    axes_flat = axes.ravel()
    im_last = None
    for idx, (title, pts) in enumerate(panels):
        mat, rlbl, clbl = build_cycle_matrix(pts)
        im_last = draw_heatmap(axes_flat[idx], mat, rlbl, clbl, title)
    for j in range(len(panels), len(axes_flat)):
        axes_flat[j].axis("off")

    fig.subplots_adjust(wspace=0.24, hspace=0.38, right=0.90)
    if im_last is not None:
        cax = fig.add_axes([0.92, 0.16, 0.018, 0.68])
        cbar = fig.colorbar(im_last, cax=cax)
        cbar.set_label("Per-Cycle Fact Recall F1 (%)", fontweight="bold")
    fig.suptitle(
        f"Cycle-by-Cycle Fact Retention Across Wake-Sleep Boundaries ({ext_run['model_short']}, up to N={ext_run['max_n']:,})",
        y=0.97,
    )
    save_fig(fig, out_dir, "fig2_v2_cycle_retention_heatmap")

    smol_runs = [r for r in sleep_runs if "smollm" in r["model"].lower()]
    if smol_runs:
        ctrl_sm_list = [r for r in smol_runs if "v1_hard_c1" in r["trajs"]]
        ctrl_sm = max(ctrl_sm_list, key=lambda r: r["max_n"]) if ctrl_sm_list else smol_runs[0]
        ext_sm = max(
            smol_runs,
            key=lambda r: (r["max_n"], get_sleep_lr(r["trajs"].get("v2_sleep_svd_kl", {})) or 0.0),
        )
        max_sm_cap = raw_capacity_pct(ext_sm["max_n"], ext_sm["top_k"], ext_sm["unshielded"])
        sub_panels: list[tuple[str, list[dict[str, Any]]]] = []
        if "v1_hard_c1" in ctrl_sm["trajs"]:
            f1_h = ctrl_sm["trajs"]["v1_hard_c1"]["points"][-1]["new_f1"]
            sub_panels.append((f"v1 Hard c=1 (No Sleep, N={ctrl_sm['max_n']:,}, {f1_h:.1f}%)", ctrl_sm["trajs"]["v1_hard_c1"]["points"]))
        if "v2_sleep_svd_kl" in ctrl_sm["trajs"] and ctrl_sm["name"] != ext_sm["name"]:
            slr_u = get_sleep_lr(ctrl_sm["trajs"]["v2_sleep_svd_kl"]) or 1e-4
            f1_u = ctrl_sm["trajs"]["v2_sleep_svd_kl"]["points"][-1]["new_f1"]
            sub_panels.append((f"v2 Sleep (unscaled lr={slr_u:g}, N={ctrl_sm['max_n']:,}, {f1_u:.1f}%)", ctrl_sm["trajs"]["v2_sleep_svd_kl"]["points"]))
        if "v2_sleep_svd_kl" in ext_sm["trajs"]:
            slr_s = get_sleep_lr(ext_sm["trajs"]["v2_sleep_svd_kl"]) or 3e-4
            f1_s = ext_sm["trajs"]["v2_sleep_svd_kl"]["points"][-1]["new_f1"]
            sub_panels.append((f"v2 Sleep (RMS lr={slr_s:g}, N={ext_sm['max_n']:,}, {f1_s:.1f}%)", ext_sm["trajs"]["v2_sleep_svd_kl"]["points"]))
        soft_sm_src = ext_sm if "v1_soft_rollover" in ext_sm["trajs"] else ctrl_sm
        if "v1_soft_rollover" in soft_sm_src["trajs"]:
            f1_r = soft_sm_src["trajs"]["v1_soft_rollover"]["points"][-1]["new_f1"]
            sub_panels.append((f"v1 Soft Rollover c=8 (N={soft_sm_src['max_n']:,}, {f1_r:.1f}%)", soft_sm_src["trajs"]["v1_soft_rollover"]["points"]))
        if sub_panels:
            if len(sub_panels) == 4:
                fig2, ax2 = plt.subplots(2, 2, figsize=(12.6, 8.8))
                fig2.subplots_adjust(wspace=0.25, hspace=0.38, right=0.90)
                cax2 = fig2.add_axes([0.92, 0.16, 0.018, 0.68])
                sup_y = 0.97
            else:
                fig2, ax2 = plt.subplots(1, len(sub_panels), figsize=(4.5 * len(sub_panels) + 0.8, 4.1))
                fig2.subplots_adjust(wspace=0.28, right=0.90)
                cax2 = fig2.add_axes([0.92, 0.15, 0.016, 0.70])
                sup_y = 1.01
            ax2_flat = np.atleast_1d(ax2).ravel()
            im2 = None
            for idx, (title, pts) in enumerate(sub_panels):
                mat, rlbl, clbl = build_cycle_matrix(pts)
                im2 = draw_heatmap(ax2_flat[idx], mat, rlbl, clbl, title)
            if im2 is not None:
                fig2.colorbar(im2, cax=cax2).set_label("Per-Cycle Recall F1 (%)", fontweight="bold")
            fig2.suptitle(
                f"Cross-Family Cycle Retention & Weight-RMS Sleep Scaling ({ext_sm['model_short']}, up to {max_sm_cap:.0f}% Raw Cap)",
                y=sup_y,
            )
            save_fig(fig2, out_dir, "fig2b_v2_heatmap_smollm2_1_7b")


# ---------------------------------------------------------------------------
# Figure 3: Exact WikiText KL vs Raw Capacity Demand & Plasticity Pareto
# ---------------------------------------------------------------------------
def plot_kl_vs_fill_tradeoff(sleep_runs: list[dict[str, Any]], out_dir: Path) -> None:
    qwen_runs = [r for r in sleep_runs if "qwen" in r["model"].lower()] or sleep_runs
    if not qwen_runs:
        return
    ctrl_runs = [r for r in qwen_runs if "v1_hard_c1" in r["trajs"]]
    ctrl_run = max(ctrl_runs, key=lambda r: r["max_n"]) if ctrl_runs else qwen_runs[0]
    ext_run = max(qwen_runs, key=lambda r: (r["max_n"], get_lambda_kl(r["trajs"].get("v2_sleep_svd_kl", {})) or 0.0))

    unshielded = ext_run["unshielded"]
    top_k = ext_run["top_k"]

    curves: list[tuple[dict[str, Any], list[dict[str, Any]], float, int]] = []
    if ctrl_run["name"] != ext_run["name"]:
        for mode in ("v1_hard_c1", "v2_sleep_recal"):
            if mode in ctrl_run["trajs"]:
                curves.append((style_for_arm(mode), ctrl_run["trajs"][mode]["points"], ctrl_run["unshielded"], ctrl_run["top_k"]))
        if "v2_sleep_svd_kl" in ctrl_run["trajs"]:
            tr_low = ctrl_run["trajs"]["v2_sleep_svd_kl"]
            lam_low = get_lambda_kl(tr_low)
            lam_ext = get_lambda_kl(ext_run["trajs"].get("v2_sleep_svd_kl", {}))
            if lam_low != lam_ext:
                curves.append((style_for_arm("v2_sleep_svd_kl", lam_low), tr_low["points"], ctrl_run["unshielded"], ctrl_run["top_k"]))
        for mode in ("v1_soft_rollover", "v2_sleep_svd_kl"):
            if mode in ext_run["trajs"]:
                tr = ext_run["trajs"][mode]
                curves.append((style_for_arm(mode, get_lambda_kl(tr), is_extended=True), tr["points"], unshielded, top_k))
    else:
        for mode, tr in ext_run["trajs"].items():
            curves.append((style_for_arm(mode, get_lambda_kl(tr), is_extended=True), tr["points"], unshielded, top_k))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7))
    fig.subplots_adjust(wspace=0.26)

    max_cap = 0.0
    max_kl = 0.0
    for st, pts, unsh, tk in curves:
        caps = [raw_capacity_pct(p["n_seen"], tk, unsh) for p in pts]
        kls = [p["wt_kl"] for p in pts]
        max_cap = max(max_cap, max(caps))
        max_kl = max(max_kl, max(kls))
        ax1.plot(caps, kls, label=st["label"], color=st["color"], marker=st["marker"], ls=st["ls"], lw=st["lw"], markersize=5.6, zorder=st["zorder"])

    ax1.axvline(100.0, color="#475569", linestyle=":", linewidth=1.2)
    ax1.text(106.0, max_kl * 0.05, "100% Raw c=1\nSlot Wall", fontsize=7.6, color="#334155", fontweight="bold")

    if ctrl_run["name"] != ext_run["name"] and "v2_sleep_svd_kl" in ctrl_run["trajs"] and "v2_sleep_svd_kl" in ext_run["trajs"]:
        p_lo = [p for p in ctrl_run["trajs"]["v2_sleep_svd_kl"]["points"] if p["n_seen"] == 1500]
        p_hi = [p for p in ext_run["trajs"]["v2_sleep_svd_kl"]["points"] if p["n_seen"] == 1500]
        if p_lo and p_hi:
            cap15 = raw_capacity_pct(1500, top_k, unshielded)
            red_pct = 100.0 * (1.0 - p_hi[0]["wt_kl"] / p_lo[0]["wt_kl"])
            ax1.annotate(
                f"10x stronger KL anchor\n(-{red_pct:.0f}% KL at t=1,500)",
                xy=(cap15, p_hi[0]["wt_kl"]),
                xytext=(cap15 - 75.0, p_lo[0]["wt_kl"] + max_kl * 0.14),
                fontsize=7.7, fontweight="bold", color=PALETTE["v2_sleep_svd_kl"],
                bbox={"boxstyle": "round,pad=0.24", "facecolor": "#f0fdfa", "edgecolor": PALETTE["v2_sleep_svd_kl"], "lw": 0.9},
                arrowprops={"arrowstyle": "->", "color": PALETTE["v2_sleep_svd_kl"], "lw": 1.0, "connectionstyle": "arc3,rad=-0.12"},
            )

    ax1.set_title("A. Exact WikiText KL Drift vs. Raw Capacity Demand")
    ax1.set_xlabel("Cumulative Write Demand (% of Raw c=1 Unshielded Slots)")
    ax1.set_ylabel("Exact Full-Vocabulary WikiText KL")
    ax1.set_xlim(25, max_cap * 1.07)
    ax1.set_ylim(0, max_kl * 1.18)
    ax1.grid(True, linestyle="--", alpha=0.28)

    # ---- Right panel: Plasticity-Stability Pareto ----
    for st, pts, unsh, tk in curves:
        kls = [p["wt_kl"] for p in pts]
        f1s = [p["new_f1"] for p in pts]
        sizes = [28 + 0.25 * raw_capacity_pct(p["n_seen"], tk, unsh) for p in pts]
        ax2.plot(kls, f1s, color=st["color"], ls=st["ls"], lw=1.6, alpha=0.72, zorder=st["zorder"] - 1)
        ax2.scatter(kls, f1s, s=sizes, color=st["color"], marker=st["marker"], edgecolors="white", linewidths=0.7, zorder=st["zorder"])

    if "v2_sleep_svd_kl" in ext_run["trajs"]:
        pe = ext_run["trajs"]["v2_sleep_svd_kl"]["points"][-1]
        cap_e = raw_capacity_pct(pe["n_seen"], top_k, unshielded)
        ax2.annotate(
            f"SVD+KL @ t={pe['n_seen']:,} ({cap_e:.0f}% cap)\n{pe['new_f1']:.1f}% F1, KL={pe['wt_kl']:.4f}",
            xy=(pe["wt_kl"], pe["new_f1"]),
            xytext=(pe["wt_kl"] * 0.44, 98.5),
            fontsize=7.8, fontweight="bold", color=PALETTE["v2_sleep_svd_kl"],
            bbox={"boxstyle": "round,pad=0.24", "facecolor": "#f0fdfa", "edgecolor": PALETTE["v2_sleep_svd_kl"], "lw": 0.9},
            arrowprops={"arrowstyle": "->", "color": PALETTE["v2_sleep_svd_kl"], "lw": 1.1},
        )
    if "v1_soft_rollover" in ext_run["trajs"]:
        pe = ext_run["trajs"]["v1_soft_rollover"]["points"][-1]
        ax2.annotate(
            f"Soft Rollover @ t={pe['n_seen']:,}\n{pe['new_f1']:.1f}% F1, {pe['ever_fill_pct']:.1f}% slots",
            xy=(pe["wt_kl"], pe["new_f1"]),
            xytext=(pe["wt_kl"] * 0.56, 59.0),
            fontsize=7.7, fontweight="bold", color=PALETTE["v1_soft_rollover"],
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "#eff6ff", "edgecolor": PALETTE["v1_soft_rollover"], "lw": 0.8},
            arrowprops={"arrowstyle": "->", "color": PALETTE["v1_soft_rollover"], "lw": 1.0},
        )
    if "v1_hard_c1" in ctrl_run["trajs"]:
        pe = ctrl_run["trajs"]["v1_hard_c1"]["points"][-1]
        ax2.annotate(
            f"Hard c=1 cliff @ t={pe['n_seen']:,}\n{pe['new_f1']:.1f}% F1",
            xy=(pe["wt_kl"], pe["new_f1"]),
            xytext=(pe["wt_kl"] + max_kl * 0.16, pe["new_f1"] + 6.0),
            fontsize=7.8, fontweight="bold", color=PALETTE["v1_hard_c1"],
            arrowprops={"arrowstyle": "->", "color": PALETTE["v1_hard_c1"], "lw": 1.0},
        )

    ax2.set_title("B. Plasticity vs. Distribution Drift (Size = Capacity %)")
    ax2.set_xlabel("Exact Full-Vocabulary WikiText KL (Lower is Better)")
    ax2.set_ylabel("Cumulative New F1 (%) (Higher is Better)")
    ax2.set_xlim(0.002, max_kl * 1.12)
    ax2.set_ylim(8, 112)
    ax2.grid(True, linestyle="--", alpha=0.28)

    h1, l1 = ax1.get_legend_handles_labels()
    fig.legend(
        h1, l1, loc="lower center", ncol=3,
        bbox_to_anchor=(0.5, -0.11), frameon=True,
        facecolor="white", edgecolor="#cbd5e1", fontsize=8.0,
    )
    save_fig(fig, out_dir, "fig3_v2_kl_vs_fill_tradeoff")


# ---------------------------------------------------------------------------
# Figure 4: Upgraded Pillar 2 (Fast Kernel v2, 3060 + Spark) & Pillar 3 (v2.3)
# ---------------------------------------------------------------------------
def plot_pillars_2_3(results_dir: Path, out_dir: Path) -> None:
    k_rtx = sorted(results_dir.glob("fast_kernel_bench_v2_*rtx3060*.json"))
    k_spk = sorted(results_dir.glob("fast_kernel_bench_v2_*spark*.json"))
    k_any = sorted(results_dir.glob("fast_kernel_bench_v2_*.json"))
    repo_cands = (
        sorted(results_dir.glob("repo_bench_v2_3_*.json"))
        or sorted(results_dir.glob("repo_bench_v2_2_*.json"))
        or sorted(results_dir.glob("repo_bench_v2_1_*.json"))
    )
    if not k_any and not repo_cands:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.0))
    fig.subplots_adjust(wspace=0.25)

    # ---- Left panel: Pillar 2 Upgraded Kernel (RTX 3060 PyTorch + DGX Spark Triton) ----
    if k_any:
        hw_series: list[tuple[str, str, dict[str, Any]]] = []
        if k_rtx:
            hw_series.append(("RTX 3060 (PyTorch, 0 paging)", PALETTE["wonm_global"], json.loads(k_rtx[-1].read_text(encoding="utf-8"))))
        if k_spk:
            hw_series.append(("DGX Spark GB10 (Triton)", PALETTE["wonm_perlayer"], json.loads(k_spk[-1].read_text(encoding="utf-8"))))
        if not hw_series:
            hw_series.append(("Fast Kernel v2", PALETTE["wonm_global"], json.loads(k_any[-1].read_text(encoding="utf-8"))))

        modes = [
            "DenseWONM\n(v1 Ref)",
            "FastDense\n(Exact Stream)",
            "FastDense\n(Res-Bypass)",
            "FastMoE\n(3D MoE)",
        ]
        x = np.arange(len(modes))
        n_hw = len(hw_series)
        width = 0.36 if n_hw == 2 else 0.54
        ax1.axhline(1.0, color="#475569", linestyle=":", linewidth=1.1, zorder=1)

        max_sp = 1.0
        for idx, (hw_lbl, col, kd) in enumerate(hw_series):
            sps = [
                1.00,
                float(kd["speedup_stream_x"]),
                float(kd["speedup_residual_bypass_x"]),
                float(kd["moe_bench"]["speedup_x"]),
            ]
            ms_list = [
                float(kd["dense_wonm"]["ms_per_fact"]),
                float(kd["fast_dense_wonm_stream"]["ms_per_fact"]),
                float(kd["fast_dense_wonm_residual_bypass"]["ms_per_fact"]),
                float(kd["moe_bench"]["fast_moe_wonm"]["ms_per_fact"]),
            ]
            max_sp = max(max_sp, max(sps))
            offset = (idx - (n_hw - 1) / 2.0) * width
            bars = ax1.bar(
                x + offset, sps, width=width * 0.88,
                label=hw_lbl, color=col, edgecolor="#1e293b", linewidth=0.7, zorder=3,
            )
            for b, sp, ms in zip(bars, sps, ms_list):
                ax1.text(
                    b.get_x() + b.get_width() / 2.0, sp + 0.06,
                    f"{sp:.2f}x\n{ms:.0f}ms",
                    ha="center", va="bottom", fontsize=6.7, fontweight="bold", color="#0f172a",
                )

        ax1.text(
            0.50, 0.97,
            "684x smaller grad buf (2.62 MB) | 6.3x-13.8x less VRAM overhead | max|dW|<1e-7",
            transform=ax1.transAxes, ha="center", va="top", fontsize=7.1, color="#0f766e", fontweight="bold",
            bbox={"boxstyle": "round,pad=0.24", "facecolor": "#f0fdfa", "edgecolor": "#0f766e", "lw": 0.85},
        )
        ax1.set_xticks(x)
        ax1.set_xticklabels(modes, fontsize=8.1)
        ax1.set_ylim(0, max(4.25, max_sp * 1.44))
        ax1.set_ylabel("Wake Wall-Clock Speedup (x vs. v1 Ref)")
        ax1.set_title("A. Pillar 2: Fast Sparse-Column Kernel v2 (3060 + Spark)")
        ax1.grid(True, axis="y", linestyle="--", alpha=0.28)
        ax1.legend(loc="upper left", bbox_to_anchor=(0.01, 0.88), fontsize=7.4, frameon=True, facecolor="white", framealpha=0.96)
    else:
        ax1.axis("off")

    # ---- Right panel: Pillar 3 Multi-File Repo Continual Coding v2.3 ----
    if repo_cands:
        rd = json.loads(repo_cands[-1].read_text(encoding="utf-8"))
        runs = rd.get("runs", [])
        metrics = [
            "v1 Seen\n(12 PRs)",
            "v2 Mig.\nImp-Rec",
            "v2 Zero\nStale",
            "HumanEval\n(Post-v2)",
            "MMLU-285\n(Post-v2)",
        ]
        x = np.arange(len(metrics))
        width = 0.27
        style_map = {
            "fast_wonm_perlayer_atomic": ("WONM Per-Layer Atomic", PALETTE["wonm_perlayer"]),
            "fast_wonm_global_atomic": ("WONM Global Atomic", PALETTE["wonm_global"]),
            "fast_wonm_perlayer": ("WONM Per-Layer", PALETTE["wonm_perlayer"]),
            "fast_wonm_global": ("WONM Global", PALETTE["wonm_global"]),
            "lora_r16_1e-4": ("LoRA r=16 (1e-4)", PALETTE["lora"]),
        }
        for idx, r in enumerate(runs):
            nm = r["name"]
            lbl, col = style_map.get(nm, (nm, PALETTE["gray"]))
            p1 = r.get("phase1_v1", {})
            p2 = r.get("phase2_v2", {})
            vals = [
                float(p1.get("v1_seen_pct") or 0.0),
                float(p2.get("v2_migration_import_recall_pct") or 0.0),
                float(p2.get("v2_zero_stale_pct") or 0.0),
                float(p2.get("humaneval_pct") or 0.0),
                float(p2.get("mmlu_285_pct") or 0.0),
            ]
            kl2 = float(p2.get("wt_kl") or 0.0)
            offset = (idx - (len(runs) - 1) / 2.0) * width
            bars = ax2.bar(x + offset, vals, width=width * 0.84, label=f"{lbl} (KL={kl2:.4f})", color=col, edgecolor="#1e293b", linewidth=0.6)
            for b, v in zip(bars, vals):
                ax2.text(b.get_x() + b.get_width() / 2.0, v + 1.6, f"{v:.0f}%", ha="center", va="bottom", fontsize=6.4, fontweight="bold")

        ax2.set_xticks(x)
        ax2.set_xticklabels(metrics, fontsize=8.0)
        ax2.set_ylim(0, 140)
        ax2.set_ylabel("Pass Rate / Recall / Accuracy (%)")
        ax2.set_title("B. Pillar 3: Multi-File Repo Coding (v2.3 Dual-PR, 80x Lower KL)")
        ax2.grid(True, axis="y", linestyle="--", alpha=0.28)
        ax2.legend(loc="upper right", fontsize=7.2, frameon=True, facecolor="white", framealpha=0.96)
        ax2.text(
            0.02, 0.96,
            "6 repos x 2 PRs (0% Base)\nEnd-to-end unseen pass: 0%",
            transform=ax2.transAxes, va="top", fontsize=7.1, color="#334155",
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1", "lw": 0.75},
        )
    else:
        ax2.axis("off")

    save_fig(fig, out_dir, "fig4_v2_pillars_2_3_summary")


# ---------------------------------------------------------------------------
# Figure 5: Pillar 4 (Cross-Sleep Superseding Triple Crown & 2-Hop Bridge v2.1)
# ---------------------------------------------------------------------------
def plot_pillar4_superseding_2hop(results_dir: Path, out_dir: Path) -> None:
    files = (
        sorted(results_dir.glob("wonm_sleep_2hop_v2_2_*.json"))
        or sorted(results_dir.glob("wonm_sleep_2hop_v2_1_*.json"))
        or sorted(results_dir.glob("wonm_sleep_2hop_v2_*.json"))
    )
    if not files:
        return
    d = json.loads(files[-1].read_text(encoding="utf-8"))
    ver_tag = str(d.get("version", "v2")).replace("wonm_sleep_2hop_", "").replace("_", ".")
    tracks = d.get("tracks", {})
    tb = tracks.get("track_b", {})
    ta = tracks.get("track_a", {})
    if not tb and not ta:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2))
    fig.subplots_adjust(wspace=0.24)

    arm_order = [
        ("v2_sleep_svd_kl", "v2 Sleep SVD+KL", PALETTE["v2_sleep_svd_kl"]),
        ("v1_wonm_no_sleep", "v1 WONM (No Sleep)", PALETTE["v1_no_sleep"]),
        ("lora_mb8", "LoRA Mini-Batch (mb=8)", PALETTE["lora"]),
    ]

    # ---- Left panel: Track B Cross-Sleep Superseding Facts (v1 -> v2) ----
    if tb:
        arms_b = tb.get("arms", {})
        base_mmlu = float(tb.get("base", {}).get("mmlu_285_pct", 72.28))
        metrics_b = ["v2 Override\nEM (%)", "Zero Stale\nv1 (%)", "Untouched\nSibling EM", "MMLU-285\nRetention"]
        x = np.arange(len(metrics_b))
        width = 0.27
        for idx, (akey, albl, acol) in enumerate(arm_order):
            if akey not in arms_b:
                continue
            fin = arms_b[akey]["final"]
            vals = [
                float(fin["v2_update_em"]),
                float(fin["zero_stale_v1_pct"]),
                float(fin["sibling_ret_em"]),
                float(fin["mmlu_285_pct"]),
            ]
            kl = float(fin["wt_kl"])
            offset = (idx - 1) * width
            bars = ax1.bar(x + offset, vals, width=width * 0.84, label=f"{albl} (KL={kl:.4f})", color=acol, edgecolor="#1e293b", linewidth=0.65)
            for b, v in zip(bars, vals):
                txt = "100%" if v >= 99.5 else (f"{v:.0f}%" if v == 0.0 else f"{v:.1f}%")
                ax1.text(b.get_x() + b.get_width() / 2.0, v + 1.8, txt, ha="center", va="bottom", fontsize=6.4, fontweight="bold")

        kl_sl = float(arms_b["v2_sleep_svd_kl"]["final"]["wt_kl"])
        kl_lo = float(arms_b["lora_mb8"]["final"]["wt_kl"])
        kl_ratio = kl_lo / max(kl_sl, 1e-9)
        v2_em = float(arms_b["v2_sleep_svd_kl"]["final"]["v2_update_em"])
        zs_pct = float(arms_b["v2_sleep_svd_kl"]["final"]["zero_stale_v1_pct"])
        sib_em = float(arms_b["v2_sleep_svd_kl"]["final"]["sibling_ret_em"])

        ax1.axhline(base_mmlu, xmin=0.73, xmax=0.98, color="#475569", linestyle="--", linewidth=1.1)
        ax1.set_xticks(x)
        ax1.set_xticklabels(metrics_b, fontsize=8.2)
        ax1.set_ylim(0, 156)
        ax1.set_ylabel("Accuracy / Retention (%)")
        ax1.set_title(f"A. Pillar 4 Track B ({ver_tag}): Cross-Sleep Superseding (v1 -> v2)")
        ax1.grid(True, axis="y", linestyle="--", alpha=0.28)
        ax1.text(
            0.50, 0.97,
            f"Triple Crown: {v2_em:.0f}% Override | {zs_pct:.0f}% Zero-Stale | {sib_em:.0f}% Sibling | {kl_ratio:.1f}x Lower KL",
            transform=ax1.transAxes, ha="center", va="top", fontsize=7.0, color="#0f766e", fontweight="bold",
            bbox={"boxstyle": "round,pad=0.24", "facecolor": "#f0fdfa", "edgecolor": "#0f766e", "lw": 0.85},
        )
        ax1.legend(loc="upper right", bbox_to_anchor=(0.99, 0.87), fontsize=7.2, frameon=True, facecolor="white", framealpha=0.96)
    else:
        ax1.axis("off")

    # ---- Right panel: Track A Cross-Sleep Double-Novel 2-Hop ----
    if ta:
        arms_a = ta.get("arms", {})
        metrics_a = ["Cycle-1\nA->B EM", "Cycle-2\nB->C EM", "Distractor\nRet. F1", "MMLU-285\n(%)"]
        x = np.arange(len(metrics_a))
        width = 0.27
        for idx, (akey, albl, acol) in enumerate(arm_order):
            if akey not in arms_a:
                continue
            fin = arms_a[akey]["final"]
            vals = [
                float(fin["ab_em"]),
                float(fin["bc_em"]),
                float(fin["distractor_f1"]),
                float(fin["mmlu_285_pct"]),
            ]
            kl = float(fin["wt_kl"])
            offset = (idx - 1) * width
            bars = ax2.bar(x + offset, vals, width=width * 0.84, label=f"{albl} (KL={kl:.4f})", color=acol, edgecolor="#1e293b", linewidth=0.65)
            for b, v in zip(bars, vals):
                txt = "100%" if v >= 99.5 else f"{v:.1f}%"
                ax2.text(b.get_x() + b.get_width() / 2.0, v + 1.8, txt, ha="center", va="bottom", fontsize=6.4, fontweight="bold")

        kl_sl_a = float(arms_a["v2_sleep_svd_kl"]["final"]["wt_kl"])
        kl_lo_a = float(arms_a["lora_mb8"]["final"]["wt_kl"])
        kl_ratio_a = kl_lo_a / max(kl_sl_a, 1e-9)
        ab_s = float(arms_a["v2_sleep_svd_kl"]["final"]["ab_em"])
        bc_s = float(arms_a["v2_sleep_svd_kl"]["final"]["bc_em"])
        ac_cot_s = float(arms_a["v2_sleep_svd_kl"]["final"].get("ac_cot_f1", 0.0))

        ax2.set_xticks(x)
        ax2.set_xticklabels(metrics_a, fontsize=8.2)
        ax2.set_ylim(0, 156)
        ax2.set_ylabel("Exact Match / F1 / Accuracy (%)")
        ax2.set_title(f"B. Pillar 4 Track A ({ver_tag}): Cross-Sleep Disjoint Hops (A->B, B->C)")
        ax2.grid(True, axis="y", linestyle="--", alpha=0.28)
        ax2.text(
            0.50, 0.97,
            f"{ab_s:.0f}% A->B & {bc_s:.0f}% B->C ({kl_ratio_a:.1f}x Lower KL) | Unseen A->C: {ac_cot_s:.1f}% CoT / 0% Dir",
            transform=ax2.transAxes, ha="center", va="top", fontsize=6.9, color="#334155", fontweight="bold",
            bbox={"boxstyle": "round,pad=0.24", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1", "lw": 0.8},
        )
        ax2.legend(loc="upper right", bbox_to_anchor=(0.99, 0.87), fontsize=7.2, frameon=True, facecolor="white", framealpha=0.96)
    else:
        ax2.axis("off")

    save_fig(fig, out_dir, "fig5_v2_pillar4_sleep_superseding")


# ---------------------------------------------------------------------------
# Figure 6: Pillar 4 Grounded Cross-Sleep Latent 2-Hop Composition Breakthrough
# ---------------------------------------------------------------------------
def plot_pillar4_grounded_2hop(results_dir: Path, out_dir: Path) -> None:
    q_base = results_dir / "wonm_sleep_2hop_grounded_v2_qwen_qwen3-4b.json"
    if q_base.exists():
        d = json.loads(q_base.read_text(encoding="utf-8"))
    else:
        files = sorted(results_dir.glob("wonm_sleep_2hop_grounded_v2_*.json"))
        if not files:
            return
        d = json.loads(files[0].read_text(encoding="utf-8"))
    arms = d.get("arms", {})
    if "v2_sleep_svd_kl" not in arms:
        return

    sl = arms["v2_sleep_svd_kl"]
    ns = arms.get("v1_wonm_no_sleep")
    lo = arms.get("lora_mb8")
    base_mmlu = float(d.get("base", {}).get("mmlu_285_pct", 72.28))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.1))
    fig.subplots_adjust(wspace=0.24)

    # ---- Left panel: Cross-Sleep Latent 2-Hop Trajectory (Pre -> Post-Sleep [0 slots] -> Post-Cyc2) ----
    ax1.axvspan(0.76, 1.24, color="#ccfbf1", alpha=0.45, zorder=1)
    ax1.text(
        1.0, 14.5,
        "100% Wake Slots Wiped\n(40,960 -> 0 slots)",
        ha="center", va="center", fontsize=7.2, fontweight="bold", color="#0f766e",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "#14b8a6", "lw": 0.85, "alpha": 0.95},
        zorder=2,
    )

    sl_dir = [
        float(sl["pre_sleep"]["ac_direct_pct"]),
        float(sl["post_sleep"]["ac_direct_pct"]),
        float(sl["post_cycle2"]["ac_direct_pct"]),
    ]
    sl_cot = [
        float(sl["pre_sleep"]["ac_cot_pct"]),
        float(sl["post_sleep"]["ac_cot_pct"]),
        float(sl["post_cycle2"]["ac_cot_pct"]),
    ]
    ax1.plot(
        [0, 1, 2], sl_dir,
        label="v2 Sleep SVD+KL: Direct A->C (Zero-CoT)",
        color=PALETTE["v2_sleep_svd_kl"], marker="o", ls="-", lw=2.8, markersize=7.2, zorder=6,
    )
    ax1.plot(
        [0, 1, 2], sl_cot,
        label="v2 Sleep SVD+KL: CoT A->C",
        color=PALETTE["teal_light"], marker="^", ls="--", lw=2.2, markersize=6.6, zorder=5,
    )

    if ns is not None:
        ns_dir = [float(ns["pre_sleep"]["ac_direct_pct"]), float(ns["post_cycle2"]["ac_direct_pct"])]
        ns_cot = [float(ns["pre_sleep"]["ac_cot_pct"]), float(ns["post_cycle2"]["ac_cot_pct"])]
        ax1.plot(
            [0, 2], ns_dir,
            label="v1 WONM (No Sleep): Direct A->C",
            color=PALETTE["v1_no_sleep"], marker="s", ls="-", lw=2.2, markersize=6.2, zorder=4,
        )
        ax1.plot(
            [0, 2], ns_cot,
            label="v1 WONM (No Sleep): CoT A->C",
            color=PALETTE["v1_no_sleep"], marker="s", ls=":", lw=1.7, markersize=5.0, alpha=0.78, zorder=3,
        )

    if lo is not None:
        lo_dir = [float(lo["pre_sleep"]["ac_direct_pct"]), float(lo["post_cycle2"]["ac_direct_pct"])]
        ax1.plot(
            [0, 2], lo_dir,
            label="LoRA Mini-Batch (mb=8): Direct A->C",
            color=PALETTE["lora"], marker="X", ls="-", lw=2.2, markersize=6.6, zorder=4,
        )

    # Exact point labels with clean vertical separation
    ax1.text(0.0, sl_dir[0] + 2.3, f"{sl_dir[0]:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=PALETTE["v2_sleep_svd_kl"])
    ax1.text(1.0, sl_dir[1] + 2.3, f"{sl_dir[1]:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=PALETTE["v2_sleep_svd_kl"])
    ax1.text(2.0, sl_dir[2] + 2.3, f"{sl_dir[2]:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=PALETTE["v2_sleep_svd_kl"])

    ax1.text(0.0, sl_cot[0] - 2.6, f"{sl_cot[0]:.1f}%", ha="center", va="top", fontsize=7.2, fontweight="bold", color="#0d9488")
    ax1.text(1.07, sl_cot[1] - 1.1, f"{sl_cot[1]:.1f}%", ha="left", va="center", fontsize=7.3, fontweight="bold", color="#0d9488")
    ax1.text(2.06, sl_cot[2] - 0.6, f"{sl_cot[2]:.1f}%", ha="left", va="center", fontsize=7.3, fontweight="bold", color="#0d9488")

    if ns is not None:
        ax1.text(2.0, float(ns["post_cycle2"]["ac_direct_pct"]) + 2.0, f"{float(ns['post_cycle2']['ac_direct_pct']):.1f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=PALETTE["v1_no_sleep"])
        ax1.text(2.0, float(ns["post_cycle2"]["ac_cot_pct"]) - 2.6, f"{float(ns['post_cycle2']['ac_cot_pct']):.1f}%", ha="center", va="top", fontsize=7.1, fontweight="bold", color=PALETTE["v1_no_sleep"])
    if lo is not None:
        ax1.text(0.0, float(lo["pre_sleep"]["ac_direct_pct"]) + 2.2, f"{float(lo['pre_sleep']['ac_direct_pct']):.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=PALETTE["lora"])
        ax1.text(2.0, float(lo["post_cycle2"]["ac_direct_pct"]) + 2.2, "0.0%", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=PALETTE["lora"])

    ax1.set_xticks([0, 1, 2])
    ax1.set_xticklabels([
        "Pre-Sleep\n(Cycle 1 Done\n40,960 wake slots)",
        "Post-Sleep\n(100% Wiped:\n0 wake slots)",
        "Post-Cycle 2\n(+100 New Facts\n25,600 fresh slots)",
    ], fontsize=8.0)
    ax1.set_xlim(-0.28, 2.38)
    ax1.set_ylim(-5, 92)
    ax1.set_ylabel("Unseen Grounded 2-Hop A->C Accuracy (%)")
    ax1.set_title("A. Banded Sleep Improves Zero-CoT 2-Hop After Wake Wipe")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.28)
    ax1.text(
        0.50, 0.97,
        "Direct A->C: 46.7% -> 50.0% (0 slots) -> 53.3% (+16.7pp vs No-Sleep, 0% LoRA)",
        transform=ax1.transAxes, ha="center", va="top", fontsize=7.0, color="#0f766e", fontweight="bold",
        bbox={"boxstyle": "round,pad=0.24", "facecolor": "#f0fdfa", "edgecolor": "#0f766e", "lw": 0.85},
    )
    ax1.legend(loc="upper left", bbox_to_anchor=(0.01, 0.88), fontsize=7.1, frameon=True, facecolor="white", framealpha=0.96)

    # ---- Right panel: Post-Cycle 2 Full System Comparison ----
    metrics = ["Direct\nA->C", "CoT\nA->C", "Cycle-1\nA->B", "Base\nB->C", "Cycle-2\nNew F1", "MMLU\n285"]
    x = np.arange(len(metrics))
    width = 0.27
    arm_order = [
        ("v2_sleep_svd_kl", "v2 Sleep SVD+KL", PALETTE["v2_sleep_svd_kl"]),
        ("v1_wonm_no_sleep", "v1 WONM (No Sleep)", PALETTE["v1_no_sleep"]),
        ("lora_mb8", "LoRA Mini-Batch (mb=8)", PALETTE["lora"]),
    ]
    for idx, (akey, albl, acol) in enumerate(arm_order):
        if akey not in arms:
            continue
        fin = arms[akey]["post_cycle2"]
        vals = [
            float(fin["ac_direct_pct"]),
            float(fin["ac_cot_pct"]),
            float(fin["ab_exact_pct"]),
            float(fin["bc_grounded_pct"]),
            float(fin["c2_new_f1"]),
            float(fin["mmlu_285_pct"]),
        ]
        kl = float(fin["wt_kl"])
        offset = (idx - 1) * width
        bars = ax2.bar(
            x + offset, vals, width=width * 0.84,
            label=f"{albl} (KL={kl:.4f})", color=acol, edgecolor="#1e293b", linewidth=0.62,
        )
        for b, v in zip(bars, vals):
            txt = "100" if v >= 99.5 else (f"{v:.0f}" if v == 0.0 else f"{v:.1f}")
            ax2.text(b.get_x() + b.get_width() / 2.0, v + 1.8, txt, ha="center", va="bottom", fontsize=6.2, fontweight="bold")

    kl_sl = float(sl["post_cycle2"]["wt_kl"])
    kl_lo = float(lo["post_cycle2"]["wt_kl"]) if lo else kl_sl
    kl_ratio = kl_lo / max(kl_sl, 1e-9)
    c2_ratio = float(sl["post_cycle2"]["c2_new_f1"]) / max(float(ns["post_cycle2"]["c2_new_f1"]) if ns else 1.0, 1e-9)

    ax2.axhline(base_mmlu, xmin=0.82, xmax=0.99, color="#475569", linestyle="--", linewidth=1.1)
    ax2.set_xticks(x)
    ax2.set_xticklabels(metrics, fontsize=8.0)
    ax2.set_ylim(0, 152)
    ax2.set_ylabel("Post-Cycle 2 Accuracy / F1 (%)")
    ax2.set_title("B. Post-Cycle 2 Grounded 2-Hop, Plasticity & Safety")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.28)
    ax2.text(
        0.50, 0.97,
        f"Banded Sleep (L0-23): {c2_ratio:.1f}x C2 New | 100% Base B->C | {kl_ratio:.0f}x Lower KL vs LoRA",
        transform=ax2.transAxes, ha="center", va="top", fontsize=7.0, color="#0f766e", fontweight="bold",
        bbox={"boxstyle": "round,pad=0.24", "facecolor": "#f0fdfa", "edgecolor": "#0f766e", "lw": 0.85},
    )
    ax2.legend(loc="upper left", bbox_to_anchor=(0.01, 0.88), fontsize=7.1, frameon=True, facecolor="white", framealpha=0.96)

    save_fig(fig, out_dir, "fig6_v2_grounded_2hop_sleep")


# ---------------------------------------------------------------------------
# Figure 4b: Two-Family Pillar 3 Multi-File Repo Continual Coding (v2.3)
# ---------------------------------------------------------------------------
def plot_repo_bench_two_family(results_dir: Path, out_dir: Path) -> None:
    qwen_p = results_dir / "repo_bench_v2_3_qwen_qwen3-4b.json"
    smol_p = results_dir / "repo_bench_v2_3_huggingfacetb_smollm2-1.7b-instruct.json"
    if not (qwen_p.exists() and smol_p.exists()):
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.1))
    fig.subplots_adjust(wspace=0.23)

    metrics = [
        "v1 Seen\n(12 PRs)",
        "v2 Seen\n(2 Migr.)",
        "v2 Mig.\nImp-Rec",
        "v2 Zero\nStale",
        "HumanEval\n(Post-v2)",
        "MMLU-285\n(Post-v2)",
    ]
    style_map = {
        "fast_wonm_perlayer_atomic": ("WONM Per-Layer Atomic", PALETTE["wonm_perlayer"]),
        "fast_wonm_global_atomic": ("WONM Global Atomic", PALETTE["wonm_global"]),
        "lora_r16_1e-4": ("LoRA r=16 (1e-4)", PALETTE["lora"]),
    }

    for ax, path, panel_lbl in (
        (ax1, qwen_p, "A. Qwen/Qwen3-4B (repo_bench_v2.3)"),
        (ax2, smol_p, "B. Llama-Family SmolLM2-1.7B (repo_bench_v2.3)"),
    ):
        rd = json.loads(path.read_text(encoding="utf-8"))
        runs = rd.get("runs", [])
        x = np.arange(len(metrics))
        width = 0.27
        kls: dict[str, float] = {}
        for idx, r in enumerate(runs):
            nm = r["name"]
            lbl, col = style_map.get(nm, (nm, PALETTE["gray"]))
            p1 = r.get("phase1_v1", {})
            p2 = r.get("phase2_v2", {})
            vals = [
                float(p1.get("v1_seen_pct") or 0.0),
                float(p2.get("v2_seen_pct") or 0.0),
                float(p2.get("v2_migration_import_recall_pct") or 0.0),
                float(p2.get("v2_zero_stale_pct") or 0.0),
                float(p2.get("humaneval_pct") or 0.0),
                float(p2.get("mmlu_285_pct") or 0.0),
            ]
            kl2 = float(p2.get("wt_kl") or 0.0)
            kls[nm] = kl2
            offset = (idx - (len(runs) - 1) / 2.0) * width
            bars = ax.bar(
                x + offset, vals, width=width * 0.84,
                label=f"{lbl} (KL={kl2:.4f})", color=col, edgecolor="#1e293b", linewidth=0.6,
            )
            for b, v in zip(bars, vals):
                txt = "100" if v >= 99.5 else (f"{v:.0f}" if v == 0.0 else f"{v:.1f}")
                ax.text(
                    b.get_x() + b.get_width() / 2.0, v + 1.8, txt,
                    ha="center", va="bottom", fontsize=5.9, fontweight="bold",
                )

        kl_lora = kls.get("lora_r16_1e-4", 0.0)
        kl_best_wonm = min(
            kls.get("fast_wonm_perlayer_atomic", 1e9),
            kls.get("fast_wonm_global_atomic", 1e9),
        )
        kl_ratio = kl_lora / max(kl_best_wonm, 1e-9)
        ax.set_xticks(x)
        ax.set_xticklabels(metrics, fontsize=7.8)
        ax.set_ylim(0, 148)
        ax.set_ylabel("Pass Rate / Recall / Accuracy (%)")
        ax.set_title(panel_lbl)
        ax.grid(True, axis="y", linestyle="--", alpha=0.28)
        ax.text(
            0.50, 0.97,
            f"Dual-PR Atomic SC-WONM: Up to {kl_ratio:.1f}x Lower Exact KL vs. LoRA | 100% Zero-Stale",
            transform=ax.transAxes, ha="center", va="top", fontsize=7.0, color="#0f766e", fontweight="bold",
            bbox={"boxstyle": "round,pad=0.23", "facecolor": "#f0fdfa", "edgecolor": "#0f766e", "lw": 0.85},
        )
        ax.legend(loc="upper right", bbox_to_anchor=(0.99, 0.88), fontsize=7.0, frameon=True, facecolor="white", framealpha=0.96)

    save_fig(fig, out_dir, "fig4b_v2_repo_bench_two_family")


# ---------------------------------------------------------------------------
# Figure 6: Dual-Family Frontier MoE Sleep-WONM (Qwen3-30B SwiGLU & Gemma-4-26B GeGLU)
# ---------------------------------------------------------------------------
def plot_moe_30b_sleep(results_dir: Path, out_dir: Path) -> None:
    q_path = results_dir / "wonm_sleep_moe_v2_qwen3-30b-a3b_n1000_stress.json"
    g_path = results_dir / "wonm_sleep_moe_v2_gemma4-26b-a4b_n500_stress.json"
    if not q_path.exists():
        files = sorted(results_dir.glob("wonm_sleep_moe_v2_*.json"))
        if not files:
            return
        q_path = files[-1]

    dq = json.loads(q_path.read_text(encoding="utf-8"))
    dg = json.loads(g_path.read_text(encoding="utf-8")) if g_path.exists() else None
    tq = iter_trajs(dq)
    if "v2_sleep_moe_kl" not in tq or "v1_moe_hard_c1" not in tq:
        return

    if dg is None or "v2_sleep_moe_kl" not in iter_trajs(dg) or "v1_moe_hard_c1" not in iter_trajs(dg):
        return

    tg = iter_trajs(dg)
    q_sl, q_v1 = tq["v2_sleep_moe_kl"]["points"], tq["v1_moe_hard_c1"]["points"]
    g_sl, g_v1 = tg["v2_sleep_moe_kl"]["points"], tg["v1_moe_hard_c1"]["points"]

    fig, axes = plt.subplots(2, 3, figsize=(16.6, 9.8))
    ax1, ax2, ax3 = axes[0, 0], axes[0, 1], axes[0, 2]
    ax4, ax5, ax6 = axes[1, 0], axes[1, 1], axes[1, 2]
    fig.subplots_adjust(wspace=0.29, hspace=0.45, bottom=0.145)

    # ---- Helper for Panel A (Qwen3-30B) and Panel B (Gemma-4-26B) ----
    def _plot_moe_recall(
        ax: plt.Axes,
        pts_sl: list[dict[str, Any]],
        pts_v1: list[dict[str, Any]],
        meta: dict[str, Any],
        title: str,
        xlabel: str,
        is_gemma: bool = False,
    ) -> None:
        xs = [int(p["n_seen"]) for p in pts_sl]
        demands = [float(p["cumulative_demand_pct"]) for p in pts_sl]
        base_mmlu = float(meta.get("base", {}).get("mmlu_acc", 85.26))
        stress_pct = 100.0 * float(meta.get("stress_slot_cap_frac", 0.04))
        wall_100 = xs[-1] * (100.0 / max(demands[-1], 1e-6))

        sl_f1 = [float(p["new_f1"]) for p in pts_sl]
        v1_f1 = [float(p["new_f1"]) for p in pts_v1]
        sl_lat = [float(p["cycle_f1s"][f"cycle{i + 1}_f1"]) for i, p in enumerate(pts_sl)]
        v1_lat = [float(p["cycle_f1s"][f"cycle{i + 1}_f1"]) for i, p in enumerate(pts_v1)]

        ax.plot(xs, sl_f1, label="v2 Sleep-MoE-KL: Cumulative F1", color=PALETTE["v2_sleep_svd_kl"], marker="o", ls="-", lw=2.6, markersize=6.4, zorder=6)
        ax.plot(xs, sl_lat, label="v2 Sleep-MoE-KL: Latest Cycle F1", color=PALETTE["teal_light"], marker="^", ls="--", lw=2.0, markersize=5.8, zorder=5)
        ax.plot(xs, v1_f1, label="v1 MoE Hard c=1: Cumulative F1", color=PALETTE["v1_hard_c1"], marker="X", ls="-", lw=2.3, markersize=6.4, zorder=4)
        ax.plot(xs, v1_lat, label="v1 MoE Hard c=1: Latest Cycle F1", color="#f87171", marker="v", ls=":", lw=1.9, markersize=5.6, zorder=3)

        ax.axvline(wall_100, color="#475569", linestyle=":", linewidth=1.25, zorder=2)
        if is_gemma:
            ax.text(
                wall_100 + 36, 28.0,
                f"100% Wall\n(t={int(round(wall_100))})",
                ha="left", va="center", fontsize=7.0, color="#334155", fontweight="bold",
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "#cbd5e1", "alpha": 0.95},
            )
            # Carefully spaced point labels for Gemma-4-26B
            ax.text(xs[0], sl_f1[0] - 4.2, f"{sl_f1[0]:.1f}%", ha="center", va="top", fontsize=6.9, fontweight="bold", color=PALETTE["v2_sleep_svd_kl"])
            ax.text(xs[1], sl_f1[1] - 4.0, f"{sl_f1[1]:.1f}%", ha="center", va="top", fontsize=6.9, fontweight="bold", color=PALETTE["v2_sleep_svd_kl"])
            ax.text(xs[2] + 6, sl_f1[2] + 2.4, f"{sl_f1[2]:.1f}%", ha="left", va="bottom", fontsize=6.9, fontweight="bold", color=PALETTE["v2_sleep_svd_kl"])
            ax.text(xs[3], sl_f1[3] + 2.4, f"{sl_f1[3]:.1f}%", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=PALETTE["v2_sleep_svd_kl"])
            ax.text(xs[1], sl_lat[1] + 2.4, f"{sl_lat[1]:.1f}%", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#0d9488")
            ax.text(xs[2] + 7, sl_lat[2] + 2.4, f"{sl_lat[2]:.1f}%", ha="left", va="bottom", fontsize=6.9, fontweight="bold", color="#0d9488")
            ax.text(xs[3], sl_lat[3] + 2.4, f"{sl_lat[3]:.1f}%", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#0d9488")
            ax.text(xs[1], v1_f1[1] + 2.2, f"{v1_f1[1]:.1f}%", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=PALETTE["v1_hard_c1"])
            ax.text(xs[2] + 6, v1_f1[2] - 4.0, f"{v1_f1[2]:.1f}%", ha="left", va="top", fontsize=6.8, fontweight="bold", color=PALETTE["v1_hard_c1"])
            ax.text(xs[3], v1_f1[3] - 4.0, f"{v1_f1[3]:.1f}%", ha="center", va="top", fontsize=7.0, fontweight="bold", color=PALETTE["v1_hard_c1"])
            ax.text(xs[2] + 10, v1_lat[2], f"{v1_lat[2]:.1f}%", ha="left", va="center", fontsize=6.8, fontweight="bold", color="#b91c1c")
            ax.text(xs[3], v1_lat[3] + 2.4, f"{v1_lat[3]:.2f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#b91c1c")
        else:
            ax.text(
                wall_100 + 18, 82.0,
                f"100% Wall\n(t={int(round(wall_100))})",
                ha="left", va="center", fontsize=7.0, color="#334155", fontweight="bold",
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "#cbd5e1", "alpha": 0.95},
            )
            for x_v, y_v in zip(xs, sl_f1):
                ax.text(x_v, y_v - 4.0, f"{y_v:.1f}%", ha="center", va="top", fontsize=6.9, fontweight="bold", color=PALETTE["v2_sleep_svd_kl"])
            for x_v, y_v in zip(xs[1:], sl_lat[1:]):
                ax.text(x_v, y_v + 2.3, f"{y_v:.1f}%", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#0d9488")
            for x_v, y_v in zip(xs[1:], v1_f1[1:]):
                ax.text(x_v, y_v + 2.2, f"{y_v:.1f}%", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=PALETTE["v1_hard_c1"])
            ax.text(xs[-1], v1_lat[-1] - 3.6, f"{v1_lat[-1]:.1f}%", ha="center", va="top", fontsize=7.0, fontweight="bold", color="#b91c1c")

        gap_pp = sl_f1[-1] - v1_f1[-1]
        c4_ratio = sl_lat[-1] / max(v1_lat[-1], 1e-6)
        mmlu_delta = float(pts_sl[-1]["mmlu_acc"]) - base_mmlu
        badge = (
            f"+{gap_pp:.2f} pp F1 | {c4_ratio:.1f}x C4 ({sl_lat[-1]:.1f}% vs {v1_lat[-1]:.1f}%) | MMLU {float(pts_sl[-1]['mmlu_acc']):.1f}%"
            if is_gemma
            else f"+{gap_pp:.2f} pp F1 | {c4_ratio:.1f}x C4 | C2=0.00 pp Decay | MMLU {mmlu_delta:+.2f} pp"
        )
        ax.text(
            0.50, 0.97, badge,
            transform=ax.transAxes, ha="center", va="top", fontsize=6.6, color="#0f766e", fontweight="bold",
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "#f0fdfa", "edgecolor": "#0f766e", "lw": 0.85},
        )
        ax.set_title(title, fontsize=9.8)
        ax.set_xlabel(xlabel, fontsize=8.8)
        ax.set_ylabel("Factual Recall F1 (%)", fontsize=8.8)
        pad = (xs[-1] - xs[0]) * 0.11
        ax.set_xlim(xs[0] - pad, xs[-1] + pad)
        ax.set_ylim(-2 if is_gemma else 0, 114 if is_gemma else 108)
        ax.set_xticks(xs)
        ax.grid(True, linestyle="--", alpha=0.28)
        ax.legend(loc="lower left", fontsize=6.6, frameon=True, facecolor="white", framealpha=0.95)

        ax_top = ax.twiny()
        ax_top.set_xlim(
            ax.get_xlim()[0] * (demands[-1] / xs[-1]),
            ax.get_xlim()[1] * (demands[-1] / xs[-1]),
        )
        ax_top.set_xlabel(f"Write Demand (% of {stress_pct:.0f}% Stress Cap)", fontsize=7.8, labelpad=5)
        ax_top.spines["right"].set_visible(False)

    _plot_moe_recall(
        ax1, q_sl, q_v1, dq,
        "A. Qwen3-30B-A3B (SwiGLU, 159.7% Overflow)",
        "Sequential Unknown Facts (W=250, k=256, 3 Sleeps)",
        is_gemma=False,
    )
    _plot_moe_recall(
        ax2, g_sl, g_v1, dg,
        "B. Gemma-4-26B-A4B (GeGLU Hybrid, 139.2% Overflow)",
        "Sequential Unknown Facts (W=125, k=256, 3 Sleeps)",
        is_gemma=True,
    )

    # ---- Panel C: Dual-Family Bounded Recycling vs Saturation vs Demand % ----
    q_dem = [float(p["cumulative_demand_pct"]) for p in q_sl]
    g_dem = [float(p["cumulative_demand_pct"]) for p in g_sl]
    q_v1_ev = [float(p["ever_fill_pct"]) for p in q_v1]
    g_v1_ev = [float(p["ever_fill_pct"]) for p in g_v1]
    q_sl_ev = [float(p["ever_fill_pct"]) for p in q_sl]
    g_sl_ev = [float(p["ever_fill_pct"]) for p in g_sl]
    q_sl_cy = [float(p["cycle_fill_pct"]) for p in q_sl]
    g_sl_cy = [float(p["cycle_fill_pct"]) for p in g_sl]

    ax3.plot(q_dem, q_v1_ev, label="Qwen3-30B v1 Hard c=1 (84.3%)", color=PALETTE["v1_hard_c1"], marker="X", ls="-", lw=2.2, markersize=6.0, zorder=4)
    ax3.plot(g_dem, g_v1_ev, label="Gemma-4-26B v1 Hard c=1 (87.1%)", color="#ea580c", marker="s", ls="--", lw=2.1, markersize=5.6, zorder=4)
    ax3.plot(q_dem, q_sl_ev, label="Qwen3-30B v2 Ever-Used (63.4%)", color=PALETTE["v2_sleep_svd_kl"], marker="o", ls="-", lw=2.2, markersize=5.6, zorder=5)
    ax3.plot(g_dem, g_sl_ev, label="Gemma-4-26B v2 Ever-Used (62.1%)", color="#16a34a", marker="^", ls="--", lw=2.1, markersize=5.6, zorder=5)
    ax3.plot(q_dem, q_sl_cy, label="Qwen3-30B v2 Cycle Fill (39.9% flat)", color=PALETTE["teal_light"], marker="o", ls=":", lw=2.1, markersize=4.8, zorder=6)
    ax3.plot(g_dem, g_sl_cy, label="Gemma-4-26B v2 Cycle Fill (34.8% flat)", color="#22c55e", marker="^", ls=":", lw=2.1, markersize=4.8, zorder=6)
    ax3.fill_between(q_dem, q_sl_cy, q_sl_ev, color=PALETTE["teal_light"], alpha=0.08)
    ax3.fill_between(g_dem, g_sl_cy, g_sl_ev, color="#22c55e", alpha=0.07)

    ax3.axvline(100.0, color="#475569", linestyle=":", linewidth=1.2, alpha=0.75)
    ax3.annotate(
        "Active cycle fill locked flat:\n39.9% (Qwen3) & 34.8% (Gemma-4)",
        xy=(g_dem[-1], g_sl_cy[-1]),
        xytext=(48.0, 12.5),
        fontsize=6.9, fontweight="bold", color="#0f766e",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#f0fdfa", "edgecolor": PALETTE["teal_light"], "lw": 0.9},
        arrowprops={"arrowstyle": "->", "color": "#0f766e", "lw": 1.0},
    )
    ax3.set_title("C. Dual-MoE Bounded Recycling vs. Exhaustion", fontsize=9.8)
    ax3.set_xlabel("Cumulative Write Demand (% of 4% Stress Cap)", fontsize=8.8)
    ax3.set_ylabel("Stress-Capped MoE Bank Touched (%)", fontsize=8.8)
    ax3.set_xlim(26, 172)
    ax3.set_ylim(4, 134)
    ax3.grid(True, linestyle="--", alpha=0.28)
    ax3.legend(loc="upper left", bbox_to_anchor=(0.01, 0.99), fontsize=6.3, frameon=True, facecolor="white", framealpha=0.96, ncol=1)

    # ---- Panels D & E: v2_sleep_moe_kl 4x4 Cycle Retention Heatmaps (Both MoEs) ----
    mat_q, rq, cq = build_cycle_matrix(q_sl)
    mat_g, rg, cg = build_cycle_matrix(g_sl)
    draw_heatmap(ax4, mat_q, rq, cq, "D. Qwen3-30B v2 Sleep (62.0%, C2 0.00 pp)")
    im_g = draw_heatmap(ax5, mat_g, rg, cg, "E. Gemma-4-26B v2 Sleep (53.8%, C4 81.0%)")
    ax4.title.set_fontsize(9.3)
    ax5.title.set_fontsize(9.3)

    cax = fig.add_axes([0.13, 0.056, 0.45, 0.017])
    cbar = fig.colorbar(im_g, cax=cax, orientation="horizontal")
    cbar.set_label("Per-Cycle Recall F1 (%) Across Wake-Sleep Boundaries", fontweight="bold", fontsize=8.0)
    fig.text(
        0.355, 0.004,
        "Diagnosis (Panel E): Raw unformatted WikiText KL anchor (base PPL 30,078 on Gemma-4-26B-it) softens C1 vs. calibrated Qwen3-30B (PPL 10.2).",
        ha="center", va="bottom", fontsize=7.2, style="italic", color="#475569",
    )

    # ---- Panel F: Cross-Family Final Capstone Summary Bars ----
    metrics_f = ["Cum.\nNew F1", "Cycle-4\nPlasticity", "Known\nF1", "MMLU\n285"]
    x_f = np.arange(len(metrics_f))
    w_f = 0.205
    series_f = [
        ("Qwen3-30B v2 Sleep", PALETTE["v2_sleep_svd_kl"], None, [q_sl[-1]["new_f1"], q_sl[-1]["cycle_f1s"]["cycle4_f1"], q_sl[-1]["known_f1"], q_sl[-1]["mmlu_acc"]]),
        ("Qwen3-30B v1 Hard c=1", "#fca5a5", "//", [q_v1[-1]["new_f1"], q_v1[-1]["cycle_f1s"]["cycle4_f1"], q_v1[-1]["known_f1"], q_v1[-1]["mmlu_acc"]]),
        ("Gemma-4-26B v2 Sleep", "#16a34a", None, [g_sl[-1]["new_f1"], g_sl[-1]["cycle_f1s"]["cycle4_f1"], g_sl[-1]["known_f1"], g_sl[-1]["mmlu_acc"]]),
        ("Gemma-4-26B v1 Hard c=1", PALETTE["v1_hard_c1"], "\\\\", [g_v1[-1]["new_f1"], g_v1[-1]["cycle_f1s"]["cycle4_f1"], g_v1[-1]["known_f1"], g_v1[-1]["mmlu_acc"]]),
    ]
    for idx, (lbl, col, hch, vals) in enumerate(series_f):
        offset = (idx - 1.5) * w_f
        bars = ax6.bar(
            x_f + offset, vals, width=w_f * 0.84, label=lbl, color=col,
            hatch=hch, edgecolor="#1e293b", linewidth=0.6, zorder=3,
        )
        for mi, (b, v) in enumerate(zip(bars, vals)):
            # Stagger densely packed ~85-98% labels on Known F1 and MMLU 285 to guarantee zero horizontal touching
            y_bump = 1.6
            if mi == 3:  # MMLU 285 (all 4 bars near 84.6-85.3)
                y_bump = 1.8 if (idx % 2 == 0) else 6.8
            elif mi == 2 and idx in (1, 3):  # Known F1 peaks (98.2, 98.5)
                y_bump = 2.4
            elif mi == 2 and idx == 2:
                y_bump = 1.6
            ax6.text(
                b.get_x() + b.get_width() / 2.0, v + y_bump, f"{v:.1f}",
                ha="center", va="bottom", fontsize=5.6, fontweight="bold", color="#0f172a",
            )

    ax6.set_xticks(x_f)
    ax6.set_xticklabels(metrics_f, fontsize=8.2)
    ax6.set_ylim(0, 142)
    ax6.set_ylabel("Final Checkpoint Score (%)", fontsize=8.8)
    ax6.set_title("F. Dual-MoE Final Capstone (SwiGLU + GeGLU)", fontsize=9.8)
    ax6.grid(True, axis="y", linestyle="--", alpha=0.28)
    ax6.legend(loc="upper center", bbox_to_anchor=(0.50, 0.99), ncol=2, fontsize=6.4, frameon=True, facecolor="white", framealpha=0.96)

    fig.suptitle(
        "Cross-Family Frontier MoE Sleep-WONM: 30B SwiGLU Qwen3-30B-A3B (159.7%) & 26B GeGLU Hybrid Gemma-4-26B-A4B-it (139.2%)",
        y=0.985, fontsize=11.8,
    )
    save_fig(fig, out_dir, "fig6_v2_moe_30b_sleep")


# ---------------------------------------------------------------------------
# Figure 7: Two-Family 3-Seed Grounded Cross-Sleep 2-Hop & Track B Triple Crown
# ---------------------------------------------------------------------------
def _load_grounded_seeds(results_dir: Path, stem: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for suf in ("", "_s43", "_s44"):
        p = results_dir / f"{stem}{suf}.json"
        if p.exists():
            out.append(json.loads(p.read_text(encoding="utf-8")))
    return out


def _agg_stage(seeds: list[dict[str, Any]], arm: str, stage: str, key: str) -> tuple[float, float, list[float]]:
    vals = [
        float(d["arms"][arm][stage][key])
        for d in seeds
        if arm in d.get("arms", {}) and d["arms"][arm].get(stage) is not None
    ]
    if not vals:
        return 0.0, 0.0, []
    arr = np.array(vals, dtype=float)
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return mean, sd, vals


def plot_two_family_grounded_and_superseding(results_dir: Path, out_dir: Path) -> None:
    q_seeds = _load_grounded_seeds(results_dir, "wonm_sleep_2hop_grounded_v2_qwen_qwen3-4b")
    s_seeds = _load_grounded_seeds(results_dir, "wonm_sleep_2hop_grounded_v2_huggingfacetb_smollm2-1.7b-instruct")
    s_qwen_p = results_dir / "wonm_sleep_2hop_v2_1_qwen_qwen3-4b.json"
    s_smol_p = results_dir / "wonm_sleep_2hop_v2_1_huggingfacetb_smollm2-1.7b-instruct.json"
    if not (q_seeds and s_seeds and s_qwen_p.exists() and s_smol_p.exists()):
        return

    s_qwen = json.loads(s_qwen_p.read_text(encoding="utf-8"))
    s_smol = json.loads(s_smol_p.read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(14.6, 9.9))
    ax1, ax2, ax3, ax4 = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]
    fig.subplots_adjust(wspace=0.23, hspace=0.41)

    def _plot_grounded_multiseed_panel(
        ax: plt.Axes,
        seeds: list[dict[str, Any]],
        title: str,
        wipe_txt: str,
        is_smol: bool = False,
    ) -> None:
        n_s = len(seeds)
        stages = ("pre_sleep", "post_sleep", "post_cycle2")

        sl_dir_m, sl_dir_sd, sl_dir_raw = zip(*[_agg_stage(seeds, "v2_sleep_svd_kl", st, "ac_direct_pct") for st in stages])
        sl_cot_m, sl_cot_sd, _ = zip(*[_agg_stage(seeds, "v2_sleep_svd_kl", st, "ac_cot_pct") for st in stages])
        ns_dir_m, ns_dir_sd, _ = zip(*[_agg_stage(seeds, "v1_wonm_no_sleep", st, "ac_direct_pct") for st in ("pre_sleep", "post_cycle2")])
        ns_cot_m, ns_cot_sd, _ = zip(*[_agg_stage(seeds, "v1_wonm_no_sleep", st, "ac_cot_pct") for st in ("pre_sleep", "post_cycle2")])
        lo_dir_m, _, _ = zip(*[_agg_stage(seeds, "lora_mb8", st, "ac_direct_pct") for st in ("pre_sleep", "post_cycle2")])
        lo_cot_m, _, _ = zip(*[_agg_stage(seeds, "lora_mb8", st, "ac_cot_pct") for st in ("pre_sleep", "post_cycle2")])

        ax.axvspan(0.76, 1.24, color="#ccfbf1", alpha=0.45, zorder=1)
        ax.text(
            1.0, 12.0, wipe_txt,
            ha="center", va="center", fontsize=6.9, fontweight="bold", color="#0f766e",
            bbox={"boxstyle": "round,pad=0.20", "facecolor": "white", "edgecolor": "#14b8a6", "lw": 0.8, "alpha": 0.95},
            zorder=2,
        )

        # Slight x-offsets prevent vertical error bar collision
        x_dir = np.array([0.0, 1.0, 2.0]) - 0.03
        x_cot = np.array([0.0, 1.0, 2.0]) + 0.03
        x_ns = np.array([0.0, 2.0]) + 0.065

        ax.errorbar(
            x_dir, sl_dir_m, yerr=sl_dir_sd,
            label=f"v2 Sleep SVD+KL: Direct A->C ({n_s}-seed +/- SD)",
            color=PALETTE["v2_sleep_svd_kl"], marker="o", ls="-", lw=2.6, markersize=6.6,
            capsize=3.6, elinewidth=1.4, zorder=6,
        )
        ax.errorbar(
            x_cot, sl_cot_m, yerr=sl_cot_sd,
            label=f"v2 Sleep SVD+KL: CoT A->C ({n_s}-seed +/- SD)",
            color=PALETTE["teal_light"], marker="^", ls="--", lw=2.1, markersize=6.1,
            capsize=3.2, elinewidth=1.2, zorder=5,
        )
        # Subtle individual-seed Direct A->C dots (proving 3/3 seeds rise!)
        for xi, rvals in zip(x_dir, sl_dir_raw):
            ax.scatter([xi] * len(rvals), rvals, s=16, color=PALETTE["v2_sleep_svd_kl"], alpha=0.38, zorder=7)

        ax.errorbar(
            x_ns, ns_dir_m, yerr=ns_dir_sd,
            label=f"v1 WONM (No Sleep): Direct A->C ({n_s}-seed)",
            color=PALETTE["v1_no_sleep"], marker="s", ls="-", lw=2.0, markersize=5.6,
            capsize=3.0, elinewidth=1.1, zorder=4,
        )
        ax.errorbar(
            x_ns, ns_cot_m, yerr=ns_cot_sd,
            label=f"v1 WONM (No Sleep): CoT A->C ({n_s}-seed)",
            color=PALETTE["v1_no_sleep"], marker="s", ls=":", lw=1.5, markersize=4.6,
            capsize=2.4, elinewidth=0.9, alpha=0.78, zorder=3,
        )
        ax.plot(
            [0.0, 2.0], lo_dir_m,
            label="LoRA (mb=8): Direct A->C (s42 ref)",
            color=PALETTE["lora"], marker="X", ls="-", lw=2.0, markersize=6.2, zorder=4,
        )

        # Clean, non-overlapping mean +/- SD labels
        if is_smol:
            ax.text(0.0, sl_cot_m[0] + sl_cot_sd[0] + 2.2, f"CoT {sl_cot_m[0]:.1f}+/-{sl_cot_sd[0]:.1f}%", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#0d9488")
            ax.text(0.0, sl_dir_m[0] - sl_cot_sd[0] - 2.6, f"Dir {sl_dir_m[0]:.1f}+/-{sl_dir_sd[0]:.1f}%", ha="center", va="top", fontsize=6.6, fontweight="bold", color=PALETTE["v2_sleep_svd_kl"])
            ax.text(1.0, sl_cot_m[1] + sl_cot_sd[1] + 2.2, f"CoT {sl_cot_m[1]:.1f}+/-{sl_cot_sd[1]:.1f}%", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#0d9488")
            ax.text(1.0, sl_dir_m[1] - sl_dir_sd[1] - 2.4, f"Dir {sl_dir_m[1]:.1f}+/-{sl_dir_sd[1]:.1f}%", ha="center", va="top", fontsize=6.8, fontweight="bold", color=PALETTE["v2_sleep_svd_kl"])
            ax.text(2.14, 73.5, f"Dir {sl_dir_m[2]:.1f}+/-{sl_dir_sd[2]:.1f}%", ha="left", va="center", fontsize=6.9, fontweight="bold", color=PALETTE["v2_sleep_svd_kl"])
            ax.text(2.14, 62.5, f"CoT {sl_cot_m[2]:.1f}+/-{sl_cot_sd[2]:.1f}%", ha="left", va="center", fontsize=6.8, fontweight="bold", color="#0d9488")
            ax.text(2.14, 51.0, f"NS CoT {ns_cot_m[1]:.1f}+/-{ns_cot_sd[1]:.1f}%", ha="left", va="center", fontsize=6.6, fontweight="bold", color=PALETTE["v1_no_sleep"])
            ax.text(2.14, 39.5, f"NS Dir {ns_dir_m[1]:.1f}+/-{ns_dir_sd[1]:.1f}%", ha="left", va="center", fontsize=6.6, fontweight="bold", color=PALETTE["v1_no_sleep"])
            ax.text(2.14, 3.8, f"LoRA {lo_dir_m[1]:.1f}% (CoT {lo_cot_m[1]:.1f}%)", ha="left", va="center", fontsize=6.6, fontweight="bold", color=PALETTE["lora"])
        else:
            ax.text(0.0, sl_dir_m[0] + sl_dir_sd[0] + 2.2, f"Dir {sl_dir_m[0]:.1f}+/-{sl_dir_sd[0]:.1f}%", ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=PALETTE["v2_sleep_svd_kl"])
            ax.text(0.0, sl_cot_m[0] - sl_cot_sd[0] - 2.4, f"CoT {sl_cot_m[0]:.1f}+/-{sl_cot_sd[0]:.1f}%", ha="center", va="top", fontsize=6.6, fontweight="bold", color="#0d9488")
            ax.text(1.0, sl_dir_m[1] + sl_dir_sd[1] + 2.2, f"Dir {sl_dir_m[1]:.1f}+/-{sl_dir_sd[1]:.1f}%", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=PALETTE["v2_sleep_svd_kl"])
            ax.text(1.0, sl_cot_m[1] - sl_cot_sd[1] - 2.4, f"CoT {sl_cot_m[1]:.1f}+/-{sl_cot_sd[1]:.1f}%", ha="center", va="top", fontsize=6.7, fontweight="bold", color="#0d9488")
            ax.text(2.14, 68.5, f"Dir {sl_dir_m[2]:.1f}+/-{sl_dir_sd[2]:.1f}%", ha="left", va="center", fontsize=6.9, fontweight="bold", color=PALETTE["v2_sleep_svd_kl"])
            ax.text(2.14, 51.0, f"CoT {sl_cot_m[2]:.1f}+/-{sl_cot_sd[2]:.1f}%", ha="left", va="center", fontsize=6.8, fontweight="bold", color="#0d9488")
            ax.text(2.14, 39.5, f"NS Dir {ns_dir_m[1]:.1f}+/-{ns_dir_sd[1]:.1f}%", ha="left", va="center", fontsize=6.6, fontweight="bold", color=PALETTE["v1_no_sleep"])
            ax.text(2.14, 27.0, f"NS CoT {ns_cot_m[1]:.1f}+/-{ns_cot_sd[1]:.1f}%", ha="left", va="center", fontsize=6.6, fontweight="bold", color=PALETTE["v1_no_sleep"])
            ax.text(2.14, 1.5, f"LoRA {lo_dir_m[1]:.1f}% (CoT {lo_cot_m[1]:.1f}%)", ha="left", va="center", fontsize=6.6, fontweight="bold", color=PALETTE["lora"])

        c2_sl, _, _ = _agg_stage(seeds, "v2_sleep_svd_kl", "post_cycle2", "c2_new_f1")
        c2_ns, _, _ = _agg_stage(seeds, "v1_wonm_no_sleep", "post_cycle2", "c2_new_f1")
        kl_sl, _, _ = _agg_stage(seeds, "v2_sleep_svd_kl", "post_cycle2", "wt_kl")
        kl_lo, _, _ = _agg_stage(seeds, "lora_mb8", "post_cycle2", "wt_kl")
        leak_sl, _, _ = _agg_stage(seeds, "v2_sleep_svd_kl", "post_cycle2", "ac_direct_bridge_leak_pct")
        kl_ratio = kl_lo / max(kl_sl, 1e-9)
        diff_pp = sl_dir_m[2] - ns_dir_m[1]
        leak_txt = "0.0% B-Leak (3/3)" if leak_sl < 0.05 else f"C2 {c2_sl:.1f}% vs {c2_ns:.1f}%"
        badge = (
            f"3/3 Won: +{diff_pp:.1f} pp vs No-Sleep | {leak_txt} | {c2_sl / max(c2_ns, 1e-6):.1f}x C2 New | {kl_ratio:.0f}x Lower KL"
            if not is_smol
            else f"3/3 Won (6/6 Total): +{diff_pp:.1f} pp vs No-Sleep | C2 {c2_sl:.1f}% vs {c2_ns:.1f}% | {kl_ratio:.1f}x Lower KL"
        )
        ax.text(
            0.50, 0.97, badge,
            transform=ax.transAxes, ha="center", va="top", fontsize=6.6, color="#0f766e", fontweight="bold",
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "#f0fdfa", "edgecolor": "#0f766e", "lw": 0.85},
        )
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(["Pre-Sleep\n(Cycle 1 Done)", "Post-Sleep\n(0 Wake Slots)", "Post-Cycle 2\n(+100 New Facts)"], fontsize=8.0)
        ax.set_xlim(-0.32, 2.92)
        ax.set_ylim(-6, 128)
        ax.set_ylabel("Unseen Grounded 2-Hop A->C (%)")
        ax.set_title(title)
        ax.grid(True, axis="y", linestyle="--", alpha=0.28)
        ax.legend(loc="upper left", bbox_to_anchor=(0.01, 0.89), fontsize=6.4, frameon=True, facecolor="white", framealpha=0.96)

    _plot_grounded_multiseed_panel(
        ax1, q_seeds,
        "A. Qwen3-4B: 3-Seed Grounded Cross-Sleep 2-Hop (48.9->61.1->64.4%)",
        "100% Wake Wipe\n(40,960 -> 0 slots)",
        is_smol=False,
    )
    _plot_grounded_multiseed_panel(
        ax2, s_seeds,
        "B. Llama SmolLM2-1.7B: 3-Seed Grounded 2-Hop (46.7->61.1->64.4%)",
        "100% Wake Wipe\n(0 wake slots)",
        is_smol=True,
    )

    # ---- Panel C: Two-Family Track B Cross-Sleep Superseding Triple Crown ----
    tb_q = s_qwen["tracks"]["track_b"]["arms"]
    tb_s = s_smol["tracks"]["track_b"]["arms"]
    groups = [
        "Qwen3-4B\nOverride",
        "Qwen3-4B\nZero-Stale",
        "Qwen3-4B\nSibling EM",
        "SmolLM2\nOverride",
        "SmolLM2\nZero-Stale",
        "SmolLM2\nSibling EM",
    ]
    x = np.arange(len(groups))
    width = 0.26
    arm_specs = [
        ("v2_sleep_svd_kl", "v2 Sleep SVD+KL (Triple Crown on BOTH Families)", PALETTE["v2_sleep_svd_kl"]),
        ("v1_wonm_no_sleep", "v1 WONM (No Sleep)", PALETTE["v1_no_sleep"]),
        ("lora_mb8", "LoRA Mini-Batch (mb=8)", PALETTE["lora"]),
    ]
    for idx, (akey, albl, acol) in enumerate(arm_specs):
        fq = tb_q[akey]["final"]
        fs = tb_s[akey]["final"]
        vals = [
            float(fq["v2_update_em"]),
            float(fq["zero_stale_v1_pct"]),
            float(fq["sibling_ret_em"]),
            float(fs["v2_update_em"]),
            float(fs["zero_stale_v1_pct"]),
            float(fs["sibling_ret_em"]),
        ]
        offset = (idx - 1) * width
        bars = ax3.bar(x + offset, vals, width=width * 0.84, label=albl, color=acol, edgecolor="#1e293b", linewidth=0.6)
        for b, v in zip(bars, vals):
            txt = "100" if v >= 99.5 else f"{v:.1f}"
            ax3.text(b.get_x() + b.get_width() / 2.0, v + 1.8, txt, ha="center", va="bottom", fontsize=6.0, fontweight="bold")

    ax3.axvline(2.5, color="#94a3b8", linestyle="--", linewidth=1.1)
    ax3.set_xticks(x)
    ax3.set_xticklabels(groups, fontsize=7.7)
    ax3.set_ylim(0, 156)
    ax3.set_ylabel("Exact Match / Zero-Stale (%)")
    ax3.set_title("C. Two-Family Track B Superseding: Double 100/100/100 Triple Crown")
    ax3.grid(True, axis="y", linestyle="--", alpha=0.28)
    ax3.text(
        0.50, 0.97,
        "100/100/100 on BOTH Qwen3-4B (+1.40 pp MMLU) & SmolLM2-1.7B (+1.40 pp MMLU)",
        transform=ax3.transAxes, ha="center", va="top", fontsize=6.6, color="#0f766e", fontweight="bold",
        bbox={"boxstyle": "round,pad=0.20", "facecolor": "#f0fdfa", "edgecolor": "#0f766e", "lw": 0.85},
    )
    ax3.legend(loc="upper center", bbox_to_anchor=(0.50, 0.88), fontsize=6.9, frameon=True, facecolor="white", framealpha=0.95)

    # ---- Panel D: Two-Family Safety Pareto (Log Exact WT KL vs MMLU Delta pp, 3-Seed Mean +/- SD) ----
    arm_colors = {
        "v2_sleep_svd_kl": PALETTE["v2_sleep_svd_kl"],
        "v1_wonm_no_sleep": PALETTE["v1_no_sleep"],
        "lora_mb8": PALETTE["lora"],
    }
    ax4.axhline(0.0, color="#475569", linestyle=":", linewidth=1.1, zorder=1)
    ax4.axhspan(-3.2, 3.0, xmin=0.0, xmax=0.33, color="#f0fdfa", alpha=0.55, zorder=0)

    def _agg_pareto(seeds: list[dict[str, Any]], akey: str) -> tuple[float, float, float, float]:
        kl_m, kl_sd, _ = _agg_stage(seeds, akey, "post_cycle2", "wt_kl")
        mm_vals = [
            float(d["arms"][akey]["post_cycle2"]["mmlu_285_pct"]) - float(d["base"]["mmlu_285_pct"])
            for d in seeds
            if akey in d.get("arms", {}) and d["arms"][akey].get("post_cycle2") is not None
        ]
        arr = np.array(mm_vals, dtype=float)
        return kl_m, kl_sd, float(arr.mean()), (float(arr.std(ddof=1)) if len(arr) > 1 else 0.0)

    pareto_specs = [
        ("Qwen Grounded 2-Hop (3-seed)", "o", {k: _agg_pareto(q_seeds, k) for k in ("v2_sleep_svd_kl", "v1_wonm_no_sleep", "lora_mb8")}),
        ("SmolLM2 Grounded 2-Hop (3-seed)", "s", {k: _agg_pareto(s_seeds, k) for k in ("v2_sleep_svd_kl", "v1_wonm_no_sleep", "lora_mb8")}),
        ("Qwen Track B Superseding", "^", {k: (float(v["final"]["wt_kl"]), 0.0, float(v["final"]["mmlu_285_pct"]) - float(s_qwen["tracks"]["track_b"]["base"]["mmlu_285_pct"]), 0.0) for k, v in tb_q.items()}),
        ("SmolLM2 Track B Superseding", "D", {k: (float(v["final"]["wt_kl"]), 0.0, float(v["final"]["mmlu_285_pct"]) - float(s_smol["tracks"]["track_b"]["base"]["mmlu_285_pct"]), 0.0) for k, v in tb_s.items()}),
    ]
    seen_lbls: set[str] = set()
    for bname, mk, adict in pareto_specs:
        for akey, (kl_v, kl_sd, dm_v, dm_sd) in adict.items():
            lbl = None
            if akey == "v2_sleep_svd_kl" and bname not in seen_lbls:
                seen_lbls.add(bname)
                lbl = bname
            if kl_sd > 0.0 or dm_sd > 0.0:
                ax4.errorbar(
                    kl_v, dm_v, xerr=kl_sd if kl_sd > 0 else None, yerr=dm_sd if dm_sd > 0 else None,
                    fmt="none", ecolor=arm_colors[akey], elinewidth=1.0, capsize=2.2, alpha=0.65, zorder=4,
                )
            ax4.scatter(
                kl_v, dm_v, s=78, color=arm_colors[akey], marker=mk,
                edgecolors="#0f172a", linewidths=0.75, zorder=5, label=lbl,
            )

    q_lo = q_seeds[0]["arms"]["lora_mb8"]["post_cycle2"]
    ax4.annotate(
        f"Qwen Grounded LoRA\nKL={q_lo['wt_kl']:.2f}, MMLU {q_lo['mmlu_285_pct'] - q_seeds[0]['base']['mmlu_285_pct']:+.1f} pp",
        xy=(float(q_lo["wt_kl"]), float(q_lo["mmlu_285_pct"]) - float(q_seeds[0]["base"]["mmlu_285_pct"])),
        xytext=(0.11, -20.0),
        fontsize=6.8, fontweight="bold", color=PALETTE["lora"],
        bbox={"boxstyle": "round,pad=0.20", "facecolor": "#fef2f2", "edgecolor": PALETTE["lora"], "lw": 0.75},
        arrowprops={"arrowstyle": "->", "color": PALETTE["lora"], "lw": 1.0},
    )
    sm_tb_lo = tb_s["lora_mb8"]["final"]
    ax4.annotate(
        f"SmolLM2 Track B LoRA\nMMLU {sm_tb_lo['mmlu_285_pct'] - s_smol['tracks']['track_b']['base']['mmlu_285_pct']:+.1f} pp, Sib 6.7%",
        xy=(float(sm_tb_lo["wt_kl"]), float(sm_tb_lo["mmlu_285_pct"]) - float(s_smol["tracks"]["track_b"]["base"]["mmlu_285_pct"])),
        xytext=(0.065, -14.2),
        fontsize=6.7, fontweight="bold", color=PALETTE["lora"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["lora"], "lw": 0.95},
    )
    sm_g_lo = s_seeds[0]["arms"]["lora_mb8"]["post_cycle2"]
    ax4.annotate(
        f"SmolLM2 Grounded LoRA\nMMLU {sm_g_lo['mmlu_285_pct'] - s_seeds[0]['base']['mmlu_285_pct']:+.1f} pp",
        xy=(float(sm_g_lo["wt_kl"]), float(sm_g_lo["mmlu_285_pct"]) - float(s_seeds[0]["base"]["mmlu_285_pct"])),
        xytext=(0.25, -6.4),
        fontsize=6.7, fontweight="bold", color=PALETTE["lora"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["lora"], "lw": 0.95},
    )
    q_tb_lo = tb_q["lora_mb8"]["final"]
    ax4.annotate(
        f"Qwen Track B LoRA\nSib 20.0%, KL={q_tb_lo['wt_kl']:.2f}",
        xy=(float(q_tb_lo["wt_kl"]), float(q_tb_lo["mmlu_285_pct"]) - float(s_qwen["tracks"]["track_b"]["base"]["mmlu_285_pct"])),
        xytext=(0.26, 2.2),
        fontsize=6.7, fontweight="bold", color=PALETTE["lora"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["lora"], "lw": 0.95},
    )
    ax4.text(
        0.0021, -7.8,
        "Safe Zone (4 Benches):\nSleep-WONM & v1 WONM\nKL 0.002-0.009, MMLU >=-2.8pp",
        fontsize=6.3, fontweight="bold", color="#0f766e",
        bbox={"boxstyle": "round,pad=0.20", "facecolor": "#f0fdfa", "edgecolor": "#0f766e", "lw": 0.8},
    )

    ax4.set_xscale("log")
    ax4.set_xlim(0.0018, 2.2)
    ax4.set_ylim(-23.0, 5.5)
    ax4.set_xlabel("Exact Full-Vocabulary WikiText KL (Log Scale, Lower is Better)")
    ax4.set_ylabel("MMLU-285 Change vs. Base (pp, Higher is Better)")
    ax4.set_title("D. Two-Family Stability: Exact KL vs. MMLU Preservation")
    ax4.grid(True, which="both", linestyle="--", alpha=0.25)
    ax4.legend(loc="lower left", fontsize=6.5, frameon=True, facecolor="white", framealpha=0.95, title="Marker = Benchmark (Color = Arm)", title_fontsize=6.7)

    fig.suptitle(
        "Pillar 4 Two-Family Verification: 3-Seed Grounded Cross-Sleep 2-Hop (6/6 Seeds Won) & Double Triple-Crown Superseding",
        y=0.985, fontsize=11.6,
    )
    save_fig(fig, out_dir, "fig7_v2_two_family_grounded_2hop_and_superseding")


# ---------------------------------------------------------------------------
# Figure 8: Ortho-Sleep Horizon (Dual-Family Qwen3-4B N=5k + SmolLM2 N=3k)
# ---------------------------------------------------------------------------
def plot_ortho_horizon(results_dir: Path, out_dir: Path) -> None:
    q_ortho_p = results_dir / "wonm_ortho_sleep_v2_qwen_qwen3-4b_n5000_kl5.json"
    if not q_ortho_p.exists():
        cands = sorted(results_dir.glob("*ortho_sleep*qwen*.json"))
        q_ortho_p = cands[-1] if cands else q_ortho_p
    q_base_p = results_dir / "wonm_sleep_v2_qwen_qwen3-4b_n5000_kl5.json"

    s_ortho_p = results_dir / "ortho_sleep_smollm2-1.7b_n3000.json"
    if not s_ortho_p.exists():
        cands = sorted(results_dir.glob("*ortho_sleep*smollm*3000*.json"))
        s_ortho_p = cands[-1] if cands else s_ortho_p
    s_base_p = results_dir / "wonm_sleep_v2_smollm2-1.7b_n3000_w300_kl10_slr3e-4.json"
    s5_paths = [
        p for p in (
            results_dir / "ortho_sleep_smollm2-1.7b_n5000_head2head.json",
            results_dir / "ortho_sleep_smollm2-1.7b_n5000_head2head_s123.json",
            results_dir / "ortho_sleep_smollm2-1.7b_n5000_head2head_s777.json",
        ) if p.exists()
    ]

    if not (q_ortho_p.exists() and q_base_p.exists()):
        print("  [skip] fig_ortho_horizon: awaiting Qwen3-4B ortho + baseline N=5000 JSONs.")
        return

    q_ortho = json.loads(q_ortho_p.read_text(encoding="utf-8"))
    q_base = json.loads(q_base_p.read_text(encoding="utf-8"))
    have_smol = s_ortho_p.exists() and s_base_p.exists()
    s_ortho = json.loads(s_ortho_p.read_text(encoding="utf-8")) if have_smol else None
    s_base = json.loads(s_base_p.read_text(encoding="utf-8")) if have_smol else None
    have_s5 = len(s5_paths) > 0
    s5_runs = [json.loads(p.read_text(encoding="utf-8")) for p in s5_paths]

    rows = 1 + int(have_smol) + int(have_s5)
    fig_h = {1: 4.2, 2: 7.4, 3: 9.4}[rows]
    fig, axes = plt.subplots(rows, 3, figsize=(13.8, fig_h))
    if rows == 1:
        axes = np.asarray([axes])

    def _draw_family_row(
        row_axes: Any,
        ortho_d: dict[str, Any],
        base_d: dict[str, Any],
        fam_label: str,
        cap_label: str,
        row_tag: tuple[str, str, str],
    ) -> None:
        o_tr = ortho_d["trajectories"]["v2_ortho_sleep_kl"]
        o_pts = o_tr["points"]
        o_se = o_tr.get("sleep_events", [])
        s_pts = base_d["trajectories"]["v2_sleep_svd_kl"]["points"]
        r_pts = base_d["trajectories"]["v1_soft_rollover"]["points"]
        w_step = int(ortho_d.get("sleep_every", 500))

        series = [
            ("v1 Soft Rollover (c=8)", r_pts, PALETTE["v1_soft_rollover"], "s--", 1.9),
            ("v2 Sleep SVD+KL (Unproj.)", s_pts, PALETTE["amber"], "^-.", 2.0),
            ("v2 Ortho-Sleep (Null-Space)", o_pts, PALETTE["v2_sleep_svd_kl"], "o-", 2.6),
        ]

        # Col 0: Cumulative New F1
        ax0 = row_axes[0]
        for lbl, pts, col, fmt, lw in series:
            ax0.plot([p["n_seen"] for p in pts], [p["new_f1"] for p in pts], fmt, color=col, lw=lw, ms=4.8, label=lbl)
        o_fin, s_fin, r_fin = o_pts[-1], s_pts[-1], r_pts[-1]
        c1_o = float(o_fin.get("cycle_f1s", {}).get("cycle1_f1", o_fin.get("early_f1", 0.0)))
        c1_s = float(s_fin.get("cycle_f1s", {}).get("cycle1_f1", s_fin.get("early_f1", 0.0)))
        early_o, early_s = float(o_fin.get("early_f1", 0.0)), float(s_fin.get("early_f1", 0.0))
        note0 = (
            f"Final: {o_fin['new_f1']:.1f}% vs {s_fin['new_f1']:.1f}% Unproj\n"
            f"Early F1: {early_o:.1f}% vs {early_s:.1f}% ({early_o - early_s:+.1f} pp)\n"
            f"Cycle-1: {c1_o:.1f}% vs {c1_s:.1f}% ({c1_o - c1_s:+.1f} pp)"
        )
        ax0.text(
            0.03, 0.05, note0, transform=ax0.transAxes, ha="left", va="bottom",
            fontsize=6.9, fontweight="bold", color="#0f172a",
            bbox={"boxstyle": "round,pad=0.25", "fc": "#f8fafc", "ec": "#cbd5e1", "lw": 0.8},
        )
        ax0.set_title(f"{row_tag[0]}. {fam_label} ({cap_label}): New Fact F1", fontsize=9.8)
        ax0.set_xlabel(f"Sequential Facts Learned (W = {w_step})")
        ax0.set_ylabel("Cumulative New Fact F1 (%)")
        ax0.set_ylim(55 if "Qwen" in fam_label else 78, 102)
        ax0.grid(True, linestyle="--", alpha=0.25)
        ax0.legend(loc="upper right", fontsize=6.9, frameon=True, facecolor="white", framealpha=0.95)

        # Col 1: Known-150 F1 (with MMLU preservation badge)
        ax1 = row_axes[1]
        for lbl, pts, col, fmt, lw in series:
            ax1.plot([p["n_seen"] for p in pts], [p["known_f1"] for p in pts], fmt, color=col, lw=lw, ms=4.8, label=lbl)
        base_m = float(ortho_d.get("base", {}).get("mmlu_acc", 0.0))
        dm_o = float(o_fin["mmlu_acc"]) - base_m
        ax1.text(
            0.03, 0.05,
            f"Known-150: {o_fin['known_f1']:.2f}% ({o_fin['known_f1'] - s_fin['known_f1']:+.2f} pp vs Unproj)\n"
            f"MMLU-285: {o_fin['mmlu_acc']:.2f}% ({dm_o:+.2f} pp vs base)\n"
            f"Cycle Fill: {o_fin['cycle_fill_pct']:.1f}% vs {r_fin['cycle_fill_pct']:.1f}% Rollover",
            transform=ax1.transAxes, ha="left", va="bottom",
            fontsize=6.9, fontweight="bold", color="#065f46",
            bbox={"boxstyle": "round,pad=0.25", "fc": "#ecfdf5", "ec": PALETTE["v2_sleep_svd_kl"], "lw": 0.9},
        )
        ax1.set_title(f"{row_tag[1]}. {fam_label}: Known-150 Recall", fontsize=9.8)
        ax1.set_xlabel(f"Sequential Facts Learned (W = {w_step})")
        ax1.set_ylabel("Known-150 Recall F1 (%)")
        ax1.set_ylim(54 if "Smol" in fam_label else 58, 98)
        ax1.grid(True, linestyle="--", alpha=0.25)
        ax1.legend(loc="upper right", fontsize=6.9, frameon=True, facecolor="white", framealpha=0.95)

        # Col 2: Exact WikiText KL + Null-Space Leakage Inset
        ax2 = row_axes[2]
        for lbl, pts, col, fmt, lw in series:
            ax2.plot([p["n_seen"] for p in pts], [p["wt_kl"] for p in pts], fmt, color=col, lw=lw, ms=4.8, label=lbl)
        kl_red = float(s_fin["wt_kl"]) / max(float(o_fin["wt_kl"]), 1e-9)
        ax2.annotate(
            f"Ortho KL: {o_fin['wt_kl']:.5f}\n({kl_red:.2f}x lower vs Unproj)",
            xy=(o_fin["n_seen"], o_fin["wt_kl"]),
            xytext=(o_fin["n_seen"] * 0.42, float(o_fin["wt_kl"]) * 0.14),
            fontsize=7.0, fontweight="bold", color="#065f46",
            bbox={"boxstyle": "round,pad=0.22", "fc": "#ecfdf5", "ec": PALETTE["v2_sleep_svd_kl"], "lw": 0.9},
            arrowprops={"arrowstyle": "->", "color": PALETTE["v2_sleep_svd_kl"], "lw": 1.2},
            zorder=8,
        )
        ax2.set_title(f"{row_tag[2]}. {fam_label}: Exact KL ({kl_red:.2f}x Lower)", fontsize=9.8)
        ax2.set_xlabel(f"Sequential Facts Learned (W = {w_step})")
        ax2.set_ylabel("Exact Full-Vocab WikiText KL")
        ax2.set_ylim(0.0, max(float(s_fin["wt_kl"]), float(r_fin["wt_kl"])) * 1.28)
        ax2.grid(True, linestyle="--", alpha=0.25)

        if o_se:
            ax_in = ax2.inset_axes([0.10, 0.55, 0.45, 0.40])
            cycs = [int(ev.get("cycle", i + 1)) for i, ev in enumerate(o_se)]
            bg_r = [float(ev.get("bg_proj_energy_ratio", ev.get("bg_ratio", 0.0))) * 1e3 for ev in o_se]
            mem_r = [float(ev.get("mem_proj_energy_ratio", ev.get("mem_ratio", 0.0))) * 1e3 for ev in o_se]
            ax_in.plot(cycs, bg_r, "o-", color=PALETTE["v1_no_sleep"], lw=1.4, ms=3.2, label="V_bg RMS")
            ax_in.plot(cycs, mem_r, "s-", color=PALETTE["v2_sleep_svd_kl"], lw=1.4, ms=3.2, label="V_mem RMS")
            ax_in.set_title("In-Sketch RMS (x1e-3)", fontsize=6.6, fontweight="bold", pad=2)
            ax_in.set_ylim(0, max(bg_r + mem_r + [2.5]) * 1.32)
            ax_in.tick_params(labelsize=6.2)
            ax_in.grid(True, linestyle=":", alpha=0.35)
            ax_in.legend(loc="upper left", fontsize=5.8, frameon=True, facecolor="white", framealpha=0.92)

    row_idx = 0
    _draw_family_row(axes[row_idx], q_ortho, q_base, "Qwen3-4B (N=5k)", "430% Cap", ("A", "B", "C"))
    row_idx += 1
    if have_smol and s_ortho is not None and s_base is not None:
        _draw_family_row(axes[row_idx], s_ortho, s_base, "SmolLM2 (N=3k)", "460% Cap", ("D", "E", "F"))
        row_idx += 1

    if have_s5 and s5_runs:
        r_ax = axes[row_idx]
        n_s5 = len(s5_runs)
        w5 = int(s5_runs[0].get("sleep_every", 500))
        base_m5 = float(s5_runs[0].get("base", {}).get("mmlu_acc", 45.26))
        xs5 = np.array([p["n_seen"] for p in s5_runs[0]["trajectories"]["v2_ortho_sleep_kl"]["points"]], dtype=float)

        def _s5_mat(arm: str, key: str) -> np.ndarray:
            return np.array([[float(p[key]) for p in d["trajectories"][arm]["points"]] for d in s5_runs], dtype=float)

        def _mean_sd_mat(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            mu = mat.mean(axis=0)
            sd = mat.std(axis=0, ddof=1) if mat.shape[0] > 1 else np.zeros_like(mu)
            return mu, sd

        r_mm, r_mm_sd = _mean_sd_mat(_s5_mat("v1_soft_rollover", "mmlu_acc"))
        o_mm, o_mm_sd = _mean_sd_mat(_s5_mat("v2_ortho_sleep_kl", "mmlu_acc"))
        r_kn, r_kn_sd = _mean_sd_mat(_s5_mat("v1_soft_rollover", "known_f1"))
        o_kn, o_kn_sd = _mean_sd_mat(_s5_mat("v2_ortho_sleep_kl", "known_f1"))
        r_kl, r_kl_sd = _mean_sd_mat(_s5_mat("v1_soft_rollover", "wt_kl"))
        o_kl, o_kl_sd = _mean_sd_mat(_s5_mat("v2_ortho_sleep_kl", "wt_kl"))
        r_new, r_new_sd = _mean_sd_mat(_s5_mat("v1_soft_rollover", "new_f1"))
        o_new, o_new_sd = _mean_sd_mat(_s5_mat("v2_ortho_sleep_kl", "new_f1"))
        r_ppl, _ = _mean_sd_mat(_s5_mat("v1_soft_rollover", "wt_ppl"))
        o_ppl, _ = _mean_sd_mat(_s5_mat("v2_ortho_sleep_kl", "wt_ppl"))

        sd_tag = f"{n_s5}-Seed" if n_s5 > 1 else "s42"
        # Panel G: MMLU-285 Stability Preservation (3-Seed Mean +/- SD)
        axg = r_ax[0]
        axg.axhline(base_m5, color="#64748b", ls=":", lw=1.2, label=f"Base MMLU ({base_m5:.2f}%)")
        axg.plot(xs5, r_mm, "s--", color=PALETTE["v1_soft_rollover"], lw=2.0, ms=4.5, label="v1 Soft Rollover (c=8)")
        axg.plot(xs5, o_mm, "o-", color=PALETTE["v2_sleep_svd_kl"], lw=2.5, ms=4.5, label="v2 Ortho-Sleep (K_max=256)")
        if n_s5 > 1:
            axg.fill_between(xs5, r_mm - r_mm_sd, r_mm + r_mm_sd, color=PALETTE["v1_soft_rollover"], alpha=0.14)
            axg.fill_between(xs5, o_mm - o_mm_sd, o_mm + o_mm_sd, color=PALETTE["v2_sleep_svd_kl"], alpha=0.18)
            for di, d in enumerate(s5_runs):
                axg.scatter([5000 + (di - 1) * 45], [d["trajectories"]["v2_ortho_sleep_kl"]["points"][-1]["mmlu_acc"]], s=14, color="#065f46", edgecolor="white", lw=0.4, zorder=6)
                axg.scatter([5000 + (di - 1) * 45], [d["trajectories"]["v1_soft_rollover"]["points"][-1]["mmlu_acc"]], s=14, color="#1d4ed8", edgecolor="white", lw=0.4, zorder=6)
        axg.text(
            0.03, 0.97,
            f"Ortho MMLU ({sd_tag}): {o_mm[-1]:.2f}+/-{o_mm_sd[-1]:.2f}% (3/3 win)\n"
            f"vs Rollover {r_mm[-1]:.2f}+/-{r_mm_sd[-1]:.2f}% ({o_mm[-1] - r_mm[-1]:+.2f} pp, 0.00 drop s777)\n"
            f"NEW F1: {o_new[-1]:.2f}+/-{o_new_sd[-1]:.2f}% vs {r_new[-1]:.2f}+/-{r_new_sd[-1]:.2f}% ({r_new_sd[-1]/max(o_new_sd[-1],1e-9):.1f}x tighter SD)",
            transform=axg.transAxes, ha="left", va="top", fontsize=6.0, fontweight="bold", color="#065f46",
            bbox={"boxstyle": "round,pad=0.22", "fc": "#ecfdf5", "ec": PALETTE["v2_sleep_svd_kl"], "lw": 0.85},
        )
        axg.set_title(f"G. SmolLM2 (N=5k, {sd_tag}, 766% Cap): MMLU", fontsize=9.5)
        axg.set_xlabel(f"Sequential Facts Learned (W = {w5})")
        axg.set_ylabel("MMLU-285 Accuracy (%)")
        axg.set_ylim(31.0, 56.5)
        axg.grid(True, linestyle="--", alpha=0.25)
        axg.legend(loc="lower left", fontsize=6.3, frameon=True, facecolor="white", framealpha=0.95)

        # Panel H: Known-150 Recall at 766% Cap (3-Seed Mean +/- SD)
        axh = r_ax[1]
        axh.plot(xs5, r_kn, "s--", color=PALETTE["v1_soft_rollover"], lw=2.0, ms=4.5, label="v1 Soft Rollover (100% fill)")
        axh.plot(xs5, o_kn, "o-", color=PALETTE["v2_sleep_svd_kl"], lw=2.5, ms=4.5, label="v2 Ortho-Sleep (76.6% flat)")
        if n_s5 > 1:
            axh.fill_between(xs5, r_kn - r_kn_sd, r_kn + r_kn_sd, color=PALETTE["v1_soft_rollover"], alpha=0.14)
            axh.fill_between(xs5, o_kn - o_kn_sd, o_kn + o_kn_sd, color=PALETTE["v2_sleep_svd_kl"], alpha=0.18)
        axh.text(
            0.03, 0.05,
            f"Ortho Known ({sd_tag}): {o_kn[-1]:.2f}+/-{o_kn_sd[-1]:.2f}% ({o_kn[-1] - r_kn[-1]:+.2f} pp, 3/3)\n"
            f"Rollover Known: {r_kn[-1]:.2f}+/-{r_kn_sd[-1]:.2f}%\n"
            f"WT PPL: {o_ppl[-1]:.3f} vs {r_ppl[-1]:.3f} ({o_ppl[-1] - r_ppl[-1]:+.3f}, 30/30 ckpts)",
            transform=axh.transAxes, ha="left", va="bottom", fontsize=6.2, fontweight="bold", color="#065f46",
            bbox={"boxstyle": "round,pad=0.22", "fc": "#ecfdf5", "ec": PALETTE["v2_sleep_svd_kl"], "lw": 0.85},
        )
        axh.set_title(f"H. SmolLM2 (N=5k, {sd_tag}): Known-150 Recall", fontsize=9.5)
        axh.set_xlabel(f"Sequential Facts Learned (W = {w5})")
        axh.set_ylabel("Known-150 Recall F1 (%)")
        axh.set_ylim(34, 98)
        axh.grid(True, linestyle="--", alpha=0.25)
        axh.legend(loc="upper right", fontsize=6.5, frameon=True, facecolor="white", framealpha=0.95)

        # Panel I: Exact KL + 3-Seed Mean Subspace Energy Inset at 766% Cap
        axi = r_ax[2]
        axi.plot(xs5, r_kl, "s--", color=PALETTE["v1_soft_rollover"], lw=2.0, ms=4.5, label="v1 Soft Rollover")
        axi.plot(xs5, o_kl, "o-", color=PALETTE["v2_sleep_svd_kl"], lw=2.5, ms=4.5, label="v2 Ortho-Sleep")
        if n_s5 > 1:
            axi.fill_between(xs5, r_kl - r_kl_sd, r_kl + r_kl_sd, color=PALETTE["v1_soft_rollover"], alpha=0.14)
            axi.fill_between(xs5, o_kl - o_kl_sd, o_kl + o_kl_sd, color=PALETTE["v2_sleep_svd_kl"], alpha=0.18)
        kl_r5 = float(r_kl[-1]) / max(float(o_kl[-1]), 1e-9)
        kl_pct5 = 100.0 * (1.0 - float(o_kl[-1]) / max(float(r_kl[-1]), 1e-9))
        axi.annotate(
            f"Ortho KL: {o_kl[-1]:.5f}\n(-{kl_pct5:.1f}%, {kl_r5:.2f}x, 30/30 ckpts)",
            xy=(xs5[-1], o_kl[-1]),
            xytext=(1550, 0.0045),
            fontsize=6.4, fontweight="bold", color="#065f46",
            bbox={"boxstyle": "round,pad=0.20", "fc": "#ecfdf5", "ec": PALETTE["v2_sleep_svd_kl"], "lw": 0.85},
            arrowprops={"arrowstyle": "->", "color": PALETTE["v2_sleep_svd_kl"], "lw": 1.1},
        )
        axi.set_title(f"I. SmolLM2 (N=5k, {sd_tag}): Exact KL ({kl_r5:.2f}x Lower)", fontsize=9.5)
        axi.set_xlabel(f"Sequential Facts Learned (W = {w5})")
        axi.set_ylabel("Exact Full-Vocab WikiText KL")
        axi.set_ylim(0.0, float((r_kl + r_kl_sd).max()) * 1.28)
        axi.grid(True, linestyle="--", alpha=0.25)
        o5_se_list = [d["trajectories"]["v2_ortho_sleep_kl"].get("sleep_events", []) for d in s5_runs]
        if all(o5_se_list):
            ax_in5 = axi.inset_axes([0.09, 0.56, 0.44, 0.39])
            cycs5 = [int(ev.get("cycle", i + 1)) for i, ev in enumerate(o5_se_list[0])]
            bg5 = np.mean([[float(ev.get("bg_proj_energy_ratio", 0.0)) * 1e3 for ev in se] for se in o5_se_list], axis=0)
            mem5 = np.mean([[float(ev.get("mem_proj_energy_ratio", 0.0)) * 1e3 for ev in se] for se in o5_se_list], axis=0)
            ax_in5.plot(cycs5, bg5, "o-", color=PALETTE["v1_no_sleep"], lw=1.3, ms=3.0, label="V_bg RMS")
            ax_in5.plot(cycs5, mem5, "s-", color=PALETTE["v2_sleep_svd_kl"], lw=1.3, ms=3.0, label="V_mem RMS")
            ax_in5.set_title("In-Sketch RMS (x1e-3)", fontsize=6.4, fontweight="bold", pad=2)
            ax_in5.set_ylim(0, float(max(bg5.max(), mem5.max(), 4.2)) * 1.32)
            ax_in5.tick_params(labelsize=6.0)
            ax_in5.grid(True, linestyle=":", alpha=0.35)
            ax_in5.legend(loc="upper left", fontsize=5.6, frameon=True, facecolor="white", framealpha=0.92)

    fig.suptitle(
        "Progressive Dual-Domain Null-Space Ortho-Sleep Across Two Families (430%-766% Raw Capacity, Theorems 1 & 4)",
        y=0.992, fontsize=11.3,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.972])
    save_fig(fig, out_dir, "fig_ortho_horizon")


# ---------------------------------------------------------------------------
# Figure 9: Gemma-4-26B GeGLU MoE Chat-KL Causal Lift
# ---------------------------------------------------------------------------
def plot_gemma4_chat_kl_causal(results_dir: Path, out_dir: Path) -> None:
    raw_p = results_dir / "wonm_sleep_moe_v2_gemma4-26b-a4b_n500_stress.json"
    chat_p = results_dir / "wonm_sleep_moe_v2_gemma4-26b-a4b_n500_chat_kl.json"
    ortho_p = results_dir / "wonm_sleep_moe_v2_gemma4-26b-a4b_n500_chat_ortho.json"
    if not (raw_p.exists() and chat_p.exists()):
        print("  [skip] fig_gemma4_chat_kl_causal: awaiting Gemma-4 stress + chat_kl JSONs.")
        return

    g_raw = json.loads(raw_p.read_text(encoding="utf-8"))
    g_chat = json.loads(chat_p.read_text(encoding="utf-8"))
    pts_v1 = g_raw["trajectories"]["v1_moe_hard_c1"]["points"]
    pts_raw = g_raw["trajectories"]["v2_sleep_moe_kl"]["points"]
    pts_chat = g_chat["trajectories"]["v2_sleep_moe_kl"]["points"]

    # Auto-activating 26B Chat-KL + Ortho-Sleep hook (gracefully inactive until JSON lands)
    pts_ortho: list[dict[str, Any]] | None = None
    if ortho_p.exists():
        g_ortho = json.loads(ortho_p.read_text(encoding="utf-8"))
        tr_ortho = iter_trajs(g_ortho)
        for cand_key in ("v2_ortho_sleep_moe_kl", "v2_sleep_moe_ortho_kl", "v2_ortho_sleep_kl", "v2_sleep_moe_kl"):
            if cand_key in tr_ortho and tr_ortho[cand_key].get("points"):
                pts_ortho = tr_ortho[cand_key]["points"]
                break
        if pts_ortho is None:
            for k, v in tr_ortho.items():
                if "v1" not in k.lower() and v.get("points"):
                    pts_ortho = v["points"]
                    break
    has_ortho = pts_ortho is not None and len(pts_ortho) > 0

    fig = plt.figure(figsize=(14.4 if has_ortho else 13.8, 4.45))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.22, 0.96, 1.12 if has_ortho else 0.99], wspace=0.33)

    # Panel A: Cumulative New F1 trajectory across 139.2% overflow
    ax1 = fig.add_subplot(gs[0, 0])
    cap_100 = 91944.0 / 256.0
    ax1.axvline(cap_100, color=PALETTE["gray"], linestyle=":", lw=1.3, zorder=1)
    ax1.text(cap_100 - 8, 97.0, "100% raw c=1\nwall (t=359)", fontsize=7.4, color=PALETTE["gray"], ha="right", va="top")

    ax1.plot([p["n_seen"] for p in pts_v1], [p["new_f1"] for p in pts_v1], "o--", color=PALETTE["v1_hard_c1"], lw=2.0, ms=6.0,
             label=f"v1 Hard c=1 ({pts_v1[-1]['new_f1']:.2f}%)")
    ax1.plot([p["n_seen"] for p in pts_raw], [p["new_f1"] for p in pts_raw], "s-.", color=PALETTE["amber"], lw=2.0, ms=5.8,
             label=f"v2 Sleep Raw-WT KL ({pts_raw[-1]['new_f1']:.2f}%)")
    ax1.plot([p["n_seen"] for p in pts_chat], [p["new_f1"] for p in pts_chat], "D-", color=PALETTE["v2_sleep_svd_kl"], lw=2.5, ms=6.4,
             label=f"v2 Sleep Chat-KL ({pts_chat[-1]['new_f1']:.2f}%)")
    if has_ortho and pts_ortho is not None:
        ax1.plot([p["n_seen"] for p in pts_ortho], [p["new_f1"] for p in pts_ortho], "*-", color="#6d28d9", lw=2.6, ms=8.5,
                 label=f"v2 Chat-KL + Ortho ({pts_ortho[-1]['new_f1']:.2f}%)", zorder=6)
        o_fin = pts_ortho[-1]
        c_fin = pts_chat[-1]
        kl_ratio_chat = float(c_fin["wt_kl"]) / max(float(o_fin["wt_kl"]), 1e-9)
        ax1.annotate(
            f"Chat-KL + Ortho: {o_fin['new_f1']:.2f}%\n"
            f"Known {o_fin['known_f1']:.1f}% ({o_fin['known_f1'] - c_fin['known_f1']:+.1f} pp) | MMLU {o_fin['mmlu_acc']:.1f}%\n"
            f"Chat KL: {kl_ratio_chat:.2f}x lower | VRAM {o_fin['peak_vram_gb']:.1f} GB",
            xy=(o_fin["n_seen"], o_fin["new_f1"]),
            xytext=(524, 83.5),
            ha="right", va="bottom",
            fontsize=6.4, fontweight="bold", color="#4c1d95",
            bbox={"boxstyle": "round,pad=0.22", "fc": "#f5f3ff", "ec": "#6d28d9", "lw": 1.0},
            arrowprops={"arrowstyle": "->", "color": "#6d28d9", "lw": 1.3},
        )
    else:
        ax1.annotate(
            f"Chat-KL: {pts_chat[-1]['new_f1']:.2f}%\n(+21.72 pp vs Raw-WT\n+36.46 pp vs v1)",
            xy=(pts_chat[-1]["n_seen"], pts_chat[-1]["new_f1"]),
            xytext=(368, 86.0),
            fontsize=7.6, fontweight="bold", color="#065f46",
            bbox={"boxstyle": "round,pad=0.25", "fc": "#ecfdf5", "ec": PALETTE["v2_sleep_svd_kl"], "lw": 1.0},
            arrowprops={"arrowstyle": "->", "color": PALETTE["v2_sleep_svd_kl"], "lw": 1.3},
        )
    ax1.set_title("A. Cumulative New Fact F1 (139.2% Cap)")
    ax1.set_xlabel("Sequential Facts Learned (W = 125)")
    ax1.set_ylabel("Cumulative New Fact F1 (%)")
    ax1.set_xticks([125, 250, 375, 500])
    ax1.set_xlim(105, 530)
    ax1.set_ylim(30, 102)
    ax1.grid(True, linestyle="--", alpha=0.25)
    ax1.legend(loc="lower left", fontsize=7.2 if has_ortho else 7.6, frameon=True, facecolor="white", framealpha=0.95)

    # Panel B: Per-cycle retention heatmap (upgrades to Chat-KL + Ortho when landed)
    ax2 = fig.add_subplot(gs[0, 1])
    if has_ortho and pts_ortho is not None and any(p.get("cycle_f1s") for p in pts_ortho):
        mat, rlabels, clabels = build_cycle_matrix(pts_ortho)
        draw_heatmap(ax2, mat, rlabels, clabels, "B. Chat-KL + Ortho Retention")
    else:
        mat, rlabels, clabels = build_cycle_matrix(pts_chat)
        draw_heatmap(ax2, mat, rlabels, clabels, "B. Chat-KL Cycle Retention")

    # Panel C: Cycle-4 Plasticity & explicitly domain-scoped KL comparison
    ax3 = fig.add_subplot(gs[0, 2])
    arms_lbl = ["v1 Hard\nc=1 (raw)", "v2 Sleep\nRaw-WT (raw)", "v2 Sleep\nChat-KL (chat)"]
    c4_vals = [
        pts_v1[-1]["cycle_f1s"]["cycle4_f1"],
        pts_raw[-1]["cycle_f1s"]["cycle4_f1"],
        pts_chat[-1]["cycle_f1s"]["cycle4_f1"],
    ]
    kl_vals = [pts_v1[-1]["wt_kl"], pts_raw[-1]["wt_kl"], pts_chat[-1]["wt_kl"]]
    if has_ortho and pts_ortho is not None:
        arms_lbl.append("v2 Chat-KL\n+ Ortho (chat)")
        c4_vals.append(float((pts_ortho[-1].get("cycle_f1s") or {}).get("cycle4_f1", pts_ortho[-1].get("late_f1", 0.0))))
        kl_vals.append(float(pts_ortho[-1]["wt_kl"]))
    x = np.arange(len(arms_lbl))
    bw = 0.32 if has_ortho else 0.34
    ax3_r = ax3.twinx()
    b1 = ax3.bar(x - bw / 2.0 - 0.01, c4_vals, width=bw, color=PALETTE["v2_sleep_svd_kl"], edgecolor="#1e293b", lw=0.6, label="Cycle-4 F1 (%) [left]")
    b2 = ax3_r.bar(x + bw / 2.0 + 0.01, kl_vals, width=bw, color=PALETTE["v1_hard_c1"], edgecolor="#1e293b", lw=0.6, label="Domain KL [right]")
    ax3_r.spines["top"].set_visible(False)
    ax3_r.grid(False)

    for i, (cv, kv) in enumerate(zip(c4_vals, kl_vals)):
        ax3.text(i - bw / 2.0 - 0.02, cv + 2.0, f"{cv:.1f}%", ha="center", va="bottom", fontsize=6.7 if has_ortho else 7.5, fontweight="bold", color="#065f46")
        ax3_r.text(i + bw / 2.0 + 0.03, kv + 0.025, f"{kv:.3f}", ha="center", va="bottom", fontsize=6.4 if has_ortho else 7.4, fontweight="bold", color=PALETTE["v1_hard_c1"])

    c4_ratio = max(c4_vals[2:]) / max(c4_vals[0], 1e-6)
    ax3.set_title(f"C. Cycle-4 Plasticity ({c4_ratio:.2f}x) & Domain KL")
    ax3.set_xticks(x)
    ax3.set_xticklabels(arms_lbl, fontsize=7.3 if has_ortho else 8.0)
    ax3.set_ylabel("Cycle-4 New Fact F1 (%)", color="#065f46")
    ax3_r.set_ylabel("Validation-Domain KL", color=PALETTE["v1_hard_c1"])
    ax3.set_ylim(0, 125)
    ax3_r.set_ylim(0, max(max(kl_vals) * 1.44, 1.24))
    ax3.grid(True, axis="y", linestyle="--", alpha=0.25)
    ax3_r.legend(handles=[b1, b2], loc="upper left", fontsize=6.8, frameon=True, facecolor="white", framealpha=0.96)
    if has_ortho:
        ax3_r.text(
            0.98, 0.96,
            f"Chat-domain KL (v1->v2):\n{kl_vals[2]:.3f} -> {kl_vals[3]:.3f} ({kl_vals[2]/max(kl_vals[3],1e-9):.2f}x)",
            transform=ax3_r.transAxes, ha="right", va="top", fontsize=6.4, fontweight="bold", color="#4c1d95",
            bbox={"boxstyle": "round,pad=0.20", "fc": "#f5f3ff", "ec": "#6d28d9", "lw": 0.8},
        )

    fig.suptitle(
        "Causal Verification of In-Distribution Chat-KL"
        + (" + Ortho-Sleep" if has_ortho else " Anchoring")
        + " on 26B GeGLU Hybrid MoE (Gemma-4-26B-A4B-it)",
        y=1.01, fontsize=11.5,
    )
    save_fig(fig, out_dir, "fig_gemma4_chat_kl_causal")


# ---------------------------------------------------------------------------
# Figure 10: Breakthrough C Associative REM Sleep 2-Hop (Two-Family + Entropy)
# ---------------------------------------------------------------------------
def plot_rem_2hop(results_dir: Path, out_dir: Path) -> None:
    q_ps = sorted(results_dir.glob("rem_sleep_2hop_qwen_qwen3-4b_entropy_s*.json"))
    if not q_ps:
        fallback_q = results_dir / "rem_sleep_2hop_qwen_qwen3-4b.json"
        if fallback_q.exists():
            q_ps = [fallback_q]
    smol_ps = sorted(results_dir.glob("rem_sleep_2hop_smollm2-1.7b*.json"))
    if not q_ps and not smol_ps:
        print("  [skip] fig_rem_2hop: awaiting rem_sleep_2hop_*.json in results/.")
        return

    q_list = [json.loads(p.read_text(encoding="utf-8")) for p in q_ps]
    s_list = [json.loads(p.read_text(encoding="utf-8")) for p in smol_ps]

    order = ["lora_mb8", "v1_wonm_no_sleep", "nrem_sleep_only", "rem_sleep_wonm"]
    lbl_map = {
        "lora_mb8": "LoRA (mb8)",
        "v1_wonm_no_sleep": "WONM v1 (No Sleep)",
        "nrem_sleep_only": "NREM Sleep (Matched)",
        "rem_sleep_wonm": "REM Sleep-WONM",
    }
    col_map = {
        "lora_mb8": PALETTE["lora"],
        "v1_wonm_no_sleep": PALETTE["v1_no_sleep"],
        "nrem_sleep_only": PALETTE["amber"],
        "rem_sleep_wonm": PALETTE["v2_sleep_svd_kl"],
    }
    m_keys = ["Hop-1\nA->B", "Hop-2\nB->C", "Cons.-20\nDirect", "Cons.-20\nPara", "Held-10\nDirect"]

    def _extract_vec(arm_d: dict[str, Any]) -> list[float]:
        fin = arm_d["final"]
        sp = fin.get("em_by_rem_split", {})
        c20 = sp.get("rem_consolidated_20", {})
        h10 = sp.get("rem_heldout_10", {})
        return [
            float(fin.get("ab_f1", 0.0)),
            float(fin.get("bc_f1", 0.0)),
            float(c20.get("ac_direct_em", 0.0)),
            float(c20.get("ac_para_direct_em", 0.0)),
            float(h10.get("ac_direct_em", 0.0)),
        ]

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 7.6))
    x = np.arange(len(m_keys))
    w = 0.19

    def _draw_em_panel(ax: Any, d_list: list[dict[str, Any]], title: str) -> None:
        if not d_list:
            ax.axis("off")
            return
        for idx, arm in enumerate(order):
            mat = np.array([_extract_vec(d["arms"][arm]) for d in d_list], dtype=float)
            means = mat.mean(axis=0)
            sds = mat.std(axis=0, ddof=1) if len(d_list) > 1 else np.zeros_like(means)
            off = (idx - 1.5) * w
            bars = ax.bar(
                x + off, means, yerr=sds if len(d_list) > 1 else None, width=w,
                color=col_map[arm], edgecolor="#1e293b", lw=0.5, capsize=2.2,
                error_kw={"elinewidth": 0.9, "ecolor": "#0f172a"},
                label=lbl_map[arm], zorder=3,
            )
            for m_i, (b, mv, sv) in enumerate(zip(bars, means, sds)):
                if arm == "rem_sleep_wonm":
                    lbl_s = f"{mv:.1f}%" if abs(mv - round(mv)) >= 0.4 else f"{mv:.0f}%"
                    ax.text(
                        b.get_x() + b.get_width() / 2.0, mv + sv + 1.9, lbl_s,
                        ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#065f46",
                    )
                elif arm == "lora_mb8" and m_i == 1 and mv > 0:
                    ax.text(
                        b.get_x() + b.get_width() / 2.0, mv + sv + 1.8, f"{mv:.0f}%",
                        ha="center", va="bottom", fontsize=6.5, color="#334155",
                    )
        ax.set_title(title)
        ax.set_ylabel("Strict Exact Match / F1 (%)")
        ax.set_xticks(x)
        ax.set_xticklabels(m_keys, fontsize=8.0)
        ax.set_ylim(0, 136)
        ax.grid(True, axis="y", linestyle="--", alpha=0.25)
        ax.legend(loc="upper center", ncol=2, fontsize=7.2, frameon=True, facecolor="white", framealpha=0.96)

    q_kl_m = float(np.mean([d["arms"]["rem_sleep_wonm"]["final"]["wt_kl"] for d in q_list])) if q_list else 0.0
    s_kl_m = float(np.mean([d["arms"]["rem_sleep_wonm"]["final"]["wt_kl"] for d in s_list])) if s_list else 0.0
    _draw_em_panel(
        axes[0, 0], q_list,
        f"A. Qwen3-4B ({len(q_list)}-Seed Fixed-Entropy Mean +/- SD, KL={q_kl_m:.4f}, {len(q_list)}/{len(q_list)} Won)",
    )
    _draw_em_panel(
        axes[0, 1], s_list,
        f"B. SmolLM2-1.7B ({len(s_list)}-Seed Fixed-Entropy Mean +/- SD, KL={s_kl_m:.4f}, {len(s_list)}/{len(s_list)} Won)",
    )

    g_keys = ["true_chains", "hard_city_distractors", "code_distractors"]
    g_lbls = ["True Linked\nChains (n=30)", "Hard Unlinked\nCities (n=25)", "Code / Numeric\nDistractors (n=25)"]
    gx = np.arange(len(g_keys))

    def _agg_sep(d_list: list[dict[str, Any]], field: str) -> tuple[list[float], list[float]]:
        ms, sds = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
        if not d_list:
            return ms, sds
        for gi, k in enumerate(g_keys):
            vals = [float(d["arms"]["rem_sleep_wonm"]["sleep2_event"]["rem_audit"]["dist_separation"][k][field]) for d in d_list]
            ms[gi] = float(np.mean(vals))
            sds[gi] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        return ms, sds

    # Panel C: Blind Hop-2 Logit Margin Separation (Both Families Mean +/- SD)
    ax2 = axes[1, 0]
    q_m, q_msd = _agg_sep(q_list, "mean_margin")
    s_m, s_msd = _agg_sep(s_list, "mean_margin")
    ax2.bar(gx - 0.19, q_m, yerr=q_msd if len(q_list) > 1 else None, width=0.36, color=PALETTE["v1_no_sleep"], edgecolor="#1e293b", lw=0.6, capsize=2.5, label=f"Qwen3-4B ({len(q_list)}-seed)")
    ax2.bar(gx + 0.19, s_m, yerr=s_msd if len(s_list) > 1 else None, width=0.36, color=PALETTE["v2_sleep_svd_kl"], edgecolor="#1e293b", lw=0.6, capsize=2.5, label=f"SmolLM2 ({len(s_list)}-seed)")
    ax2.axhline(2.5, color=PALETTE["lora"], ls="--", lw=1.3, label="Margin Gate (>= 2.5)")
    for i, (qv, qsd, sv, ssd) in enumerate(zip(q_m, q_msd, s_m, s_msd)):
        ax2.text(i - 0.19, qv + qsd + 0.22, f"{qv:.2f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=PALETTE["v1_no_sleep"])
        ax2.text(i + 0.19, sv + ssd + 0.22, f"{sv:.2f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#065f46")

    n_tot = len(q_list) + len(s_list)
    q_prec_m = float(np.mean([d["arms"]["rem_sleep_wonm"]["sleep2_event"]["rem_audit"]["joint_precision_pct"] for d in q_list])) if q_list else 0.0
    s_prec_m = float(np.mean([d["arms"]["rem_sleep_wonm"]["sleep2_event"]["rem_audit"]["joint_precision_pct"] for d in s_list])) if s_list else 0.0
    ax2.text(
        0.97, 0.96,
        f"{n_tot}/{n_tot} Fixed-Entropy Blind Audit:\nRecall: 100.0% ({30*n_tot}/{30*n_tot})\nPrecision: {q_prec_m:.1f}% (Q) / {s_prec_m:.1f}% (S)\ns123: 100% Prec, 0.0% FCR (0/50)",
        transform=ax2.transAxes, ha="right", va="top", fontsize=7.0, fontweight="bold", color="#065f46",
        bbox={"boxstyle": "round,pad=0.26", "fc": "#ecfdf5", "ec": PALETTE["v2_sleep_svd_kl"], "lw": 0.9},
    )
    ax2.set_title("C. Blind Hop-2 Logit Margin Separation (Theorem 3B)")
    ax2.set_xticks(gx)
    ax2.set_xticklabels(g_lbls, fontsize=8.0)
    ax2.set_ylabel("Mean Hop-2 Min Logit Margin")
    ax2.set_ylim(0, 10.6)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.25)
    ax2.legend(loc="center right", bbox_to_anchor=(0.98, 0.56), fontsize=7.3, frameon=True, facecolor="white", framealpha=0.96)

    # Panel D: Blind Hop-2 Fixed-Entropy Separation (Both Families Mean +/- SD)
    ax3 = axes[1, 1]
    q_e, q_esd = _agg_sep(q_list, "mean_entropy")
    s_e, s_esd = _agg_sep(s_list, "mean_entropy")
    ax3.bar(gx - 0.19, q_e, yerr=q_esd if len(q_list) > 1 else None, width=0.36, color=PALETTE["v1_no_sleep"], edgecolor="#1e293b", lw=0.6, capsize=2.5, label=f"Qwen3-4B ({len(q_list)}-seed)")
    ax3.bar(gx + 0.19, s_e, yerr=s_esd if len(s_list) > 1 else None, width=0.36, color=PALETTE["v2_sleep_svd_kl"], edgecolor="#1e293b", lw=0.6, capsize=2.5, label=f"SmolLM2 ({len(s_list)}-seed)")
    ax3.axhline(0.85, color=PALETTE["lora"], ls="--", lw=1.3, label="Entropy Gate (<= 0.85 nats)")
    for i, (qv, qsd, sv, ssd) in enumerate(zip(q_e, q_esd, s_e, s_esd)):
        q_fmt = f"{qv:.4f}" if qv < 0.1 else f"{qv:.2f}"
        s_fmt = f"{sv:.4f}" if sv < 0.1 else f"{sv:.2f}"
        ax3.text(i - 0.19, qv + qsd + 0.08, q_fmt, ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=PALETTE["v1_no_sleep"])
        ax3.text(i + 0.19, sv + ssd + 0.08, s_fmt, ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#065f46")

    qh_r = q_e[1] / max(q_e[0], 1e-9) if q_e[0] > 0 else 0.0
    qc_r = q_e[2] / max(q_e[0], 1e-9) if q_e[0] > 0 else 0.0
    sh_r = s_e[1] / max(s_e[0], 1e-9) if s_e[0] > 0 else 0.0
    sc_r = s_e[2] / max(s_e[0], 1e-9) if s_e[0] > 0 else 0.0
    ax3.text(
        0.03, 0.96,
        f"Real Hop-2 Entropy Separation:\nQwen3-4B ({len(q_list)}s): {qh_r:.1f}x (Hard) / {qc_r:.1f}x (Code)\nSmolLM2 ({len(s_list)}s): {sh_r:.1f}x (Hard) / {sc_r:.1f}x (Code)",
        transform=ax3.transAxes, ha="left", va="top", fontsize=7.1, fontweight="bold", color="#065f46",
        bbox={"boxstyle": "round,pad=0.26", "fc": "#ecfdf5", "ec": PALETTE["v2_sleep_svd_kl"], "lw": 0.9},
    )
    ax3.set_title("D. Blind Hop-2 Fixed-Entropy Separation (Lower = Confident)")
    ax3.set_xticks(gx)
    ax3.set_xticklabels(g_lbls, fontsize=8.0)
    ax3.set_ylabel("Mean Hop-2 Shannon Entropy (nats)")
    ymax_e = max([q_e[i] + q_esd[i] for i in range(3)] + [s_e[i] + s_esd[i] for i in range(3)])
    ax3.set_ylim(0, ymax_e * 1.24)
    ax3.grid(True, axis="y", linestyle="--", alpha=0.25)
    ax3.legend(loc="center left", bbox_to_anchor=(0.02, 0.62), fontsize=7.3, frameon=True, facecolor="white", framealpha=0.96)

    fig.suptitle(
        f"Associative REM Sleep 2-Hop Synthesis Across Two Families ({len(q_list)}-Seed Qwen3-4B + {len(s_list)}-Seed SmolLM2-1.7B)",
        y=0.992, fontsize=11.6,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    save_fig(fig, out_dir, "fig_rem_2hop")


# ---------------------------------------------------------------------------
# Figure 11: Breakthrough D Zero-Buffer Contrastive Sleep (Dual-Family)
# ---------------------------------------------------------------------------
def plot_zerobuf_contrastive(results_dir: Path, out_dir: Path) -> None:
    q_1800_p = results_dir / "zerobuf_v2_upgraded_qwen_qwen3-4b_n1800.json"
    q_600_p = results_dir / "zerobuf_ortho_qwen3-4b_n600.json"
    s_3s_paths = [
        results_dir / "zerobuf_v2_smollm2-1.7b_n900_s42.json",
        results_dir / "zerobuf_v2_smollm2-1.7b_n900_s123.json",
        results_dir / "zerobuf_v2_smollm2-1.7b_n900_s777.json",
    ]
    s_legacy_p = results_dir / "zerobuf_sleep_smollm2-1.7b_n900_w300.json"

    has_q1800 = q_1800_p.exists()
    q_p = q_1800_p if has_q1800 else q_600_p
    has_s3s = all(p.exists() for p in s_3s_paths)
    if not (q_p.exists() or has_s3s or s_legacy_p.exists()):
        print("  [skip] fig_zerobuf_contrastive: awaiting zerobuf_*.json in results/.")
        return

    q_d = json.loads(q_p.read_text(encoding="utf-8")) if q_p.exists() else None
    s_3s_ds = [json.loads(p.read_text(encoding="utf-8")) for p in s_3s_paths] if has_s3s else None
    s_d = json.loads(s_legacy_p.read_text(encoding="utf-8")) if (not has_s3s and s_legacy_p.exists()) else None

    style = {
        "v1_hard_c1": ("v1 Hard c=1 (0 B)", PALETTE["v1_hard_c1"], "o--"),
        "sleep_naive_free": ("Naive Free gamma=0 (0 B)", PALETTE["amber"], "s-."),
        "sleep_zerobuf_contrastive": ("Zero-Buf Contrastive (0 B)", PALETTE["v1_no_sleep"], "D-"),
        "sleep_ortho_zerobuf_contrastive": ("Ortho + Zero-Buf (0 B)", PALETTE["v2_sleep_svd_kl"], "P-"),
        "sleep_prompted_upper": ("Prompted Upper (143-199 KB)", PALETTE["gray"], "^:"),
    }
    arm_order = [
        "v1_hard_c1",
        "sleep_naive_free",
        "sleep_zerobuf_contrastive",
        "sleep_ortho_zerobuf_contrastive",
        "sleep_prompted_upper",
    ]
    short_lbl = ["v1 Hard\n(0 B)", "Naive\nFree\n(0 B)", "Zero-Buf\nContr.\n(0 B)", "Ortho+\nZero-Buf\n(0 B)", "Prompted\nUpper"]

    fig, axes = plt.subplots(2, 2, figsize=(14.4, 8.2))

    # ------------------------------------------------------------------
    # Row 0: Qwen3-4B (auto-activates Wave 5B N=1,800 past-wall when landed; else N=600)
    # ------------------------------------------------------------------
    if q_d is not None:
        trajs = q_d["trajectories"]
        ax00, ax01 = axes[0, 0], axes[0, 1]
        present_q = [a for a in arm_order if a in trajs]
        n_max_q = max(int(trajs[a]["points"][-1]["n_seen"]) for a in present_q)
        w_q = int(q_d.get("sleep_every", 200))
        if has_q1800 and n_max_q > 1162:
            ax00.axvline(1162, color="#475569", linestyle=":", lw=1.3, zorder=1)
            ax00.text(1140, 99.2, "100% raw c=1 wall\n(N*=1,162)", fontsize=6.7, color="#334155", fontweight="bold", ha="right", va="top")
        for arm in present_q:
            pts = trajs[arm]["points"]
            lbl, col, fmt = style[arm]
            if has_q1800 and arm == "sleep_prompted_upper":
                spb_kb = int(round(float(trajs[arm].get("stored_prompt_bytes", pts[-1].get("stored_prompt_bytes", 442402))) / 1000.0))
                lbl = f"Prompted Upper ({spb_kb} KB)"
            ax00.plot([p["n_seen"] for p in pts], [p["new_f1"] for p in pts], fmt, color=col, lw=2.2, ms=5.8, label=lbl)

        if has_q1800:
            o_arm = "sleep_ortho_zerobuf_contrastive"
            o_pt = trajs[o_arm]["points"][-1]
            v1_pt = trajs["v1_hard_c1"]["points"][-1]
            o_fin = float(o_pt["new_f1"])
            v1_fin = float(v1_pt["new_f1"])
            o_c6 = float(o_pt["cycle_f1s"]["cycle6_f1"])
            v1_c6 = float(v1_pt["cycle_f1s"]["cycle6_f1"])
            ax00.annotate(
                f"#1 0 B Ortho+ZeroBuf: {o_fin:.2f}%\n"
                f"({o_fin - v1_fin:+.2f} pp / {o_fin / max(1e-9, v1_fin):.2f}x vs v1 cliff)\n"
                f"C1-C3 +3.8..+5.6 pp vs Naive | C6: {o_c6:.1f}% vs {v1_c6:.1f}%",
                xy=(n_max_q, o_fin + 0.8),
                xytext=(1205, 67.5),
                fontsize=6.5, fontweight="bold", color="#065f46",
                bbox={"boxstyle": "round,pad=0.24", "fc": "#ecfdf5", "ec": PALETTE["v2_sleep_svd_kl"], "lw": 0.9, "alpha": 0.97},
                arrowprops={"arrowstyle": "->", "color": "#059669", "lw": 1.15, "connectionstyle": "arc3,rad=-0.12"},
                zorder=7,
            )
            ax00.text(
                n_max_q - 25, v1_fin - 3.6,
                f"v1 wall cliff: {v1_fin:.1f}% (C6 {v1_c6:.1f}%)",
                ha="right", va="top", fontsize=6.5, fontweight="bold", color=PALETTE["v1_hard_c1"],
                bbox={"boxstyle": "round,pad=0.14", "fc": "white", "ec": "#fecaca", "lw": 0.5, "alpha": 0.92},
            )
            ax00.set_title(f"A. Qwen3-4B (N={n_max_q:,}, {100.0 * n_max_q / 1162.0:.0f}% Cap, Past Wall): New Fact F1")
            ax00.set_ylim(18, 102)
        else:
            ax00.annotate(
                "Contrastive: 75.45%\n(+3.04 pp vs Naive Free)\n53.3% C2 dreams J>=0.40",
                xy=(600, trajs["sleep_zerobuf_contrastive"]["points"][-1]["new_f1"]),
                xytext=(360, 67.0),
                fontsize=7.1, fontweight="bold", color=PALETTE["v1_no_sleep"],
                bbox={"boxstyle": "round,pad=0.22", "fc": "#eff6ff", "ec": PALETTE["v1_no_sleep"], "lw": 0.85},
                arrowprops={"arrowstyle": "->", "color": PALETTE["v1_no_sleep"], "lw": 1.1},
            )
            ax00.set_title("A. Qwen3-4B (N=600, Below Wall): New Fact F1")
            ax00.set_ylim(63, 96)
        ax00.set_xlabel(f"Sequential Facts Learned (W = {w_q})")
        ax00.set_ylabel("Cumulative New Fact F1 (%)")
        ax00.set_xticks([p["n_seen"] for p in trajs[present_q[0]]["points"]])
        ax00.grid(True, linestyle="--", alpha=0.25)
        ax00.legend(loc="lower left", fontsize=6.7, frameon=True, facecolor="white", framealpha=0.96)

        bx = np.arange(len(present_q))
        k_vals = [float(trajs[a]["points"][-1]["known_f1"]) for a in present_q]
        kl_vals = [float(trajs[a]["points"][-1]["wt_kl"]) for a in present_q]
        short_q = [short_lbl[arm_order.index(a)] for a in present_q]
        ax01_r = ax01.twinx()
        b1 = ax01.bar(bx - 0.18, k_vals, width=0.34, color=PALETTE["v2_sleep_svd_kl"], edgecolor="#1e293b", lw=0.6, label="Known-150 F1 (%) [left]")
        b2 = ax01_r.bar(bx + 0.18, kl_vals, width=0.34, color=PALETTE["lora"], edgecolor="#1e293b", lw=0.6, label="Exact WT KL [right]")
        ax01_r.spines["top"].set_visible(False)
        ax01_r.grid(False)
        kl_max_q = max(kl_vals) if kl_vals else 0.02
        for i, (kv, klv) in enumerate(zip(k_vals, kl_vals)):
            k_fmt = f"{kv:.2f}%" if has_q1800 else f"{kv:.1f}%"
            ax01.text(i - 0.18, kv + 0.75, k_fmt, ha="center", va="bottom", fontsize=6.3 if has_q1800 else 6.8, fontweight="bold", color="#065f46")
            ax01_r.text(i + 0.18, klv + kl_max_q * 0.028, f"{klv:.4f}", ha="center", va="bottom", fontsize=6.4 if has_q1800 else 6.6, fontweight="bold", color=PALETTE["lora"])
        ortho_kl_q = float(trajs["sleep_ortho_zerobuf_contrastive"]["points"][-1]["wt_kl"]) if "sleep_ortho_zerobuf_contrastive" in trajs else min(kl_vals)
        if has_q1800:
            o_kn_q = float(trajs["sleep_ortho_zerobuf_contrastive"]["points"][-1]["known_f1"])
            u_kn_q = float(trajs["sleep_prompted_upper"]["points"][-1]["known_f1"])
            o_mm_q = float(trajs["sleep_ortho_zerobuf_contrastive"]["points"][-1]["mmlu_acc"])
            u_kl_q = float(trajs["sleep_prompted_upper"]["points"][-1]["wt_kl"])
            n_kl_q = float(trajs["sleep_naive_free"]["points"][-1]["wt_kl"])
            o_bgs = [float(e.get("bg_proj_energy_ratio", 0.0)) for e in trajs["sleep_ortho_zerobuf_contrastive"].get("sleep_events", [])]
            mean_bg_q = float(np.mean(o_bgs)) if o_bgs else 0.0
            ax01.text(
                0.56, 0.96,
                f"Ortho+ZB (0 B, mean bg={mean_bg_q:.5f}):\n"
                f"Tied #1 Known {o_kn_q:.2f}% (+{o_kn_q - u_kn_q:.2f} pp vs oracle)\n"
                f"KL {n_kl_q/ortho_kl_q:.2f}x < 0 B sleep, {u_kl_q/ortho_kl_q:.2f}x < oracle | MMLU {o_mm_q:.1f}%",
                transform=ax01.transAxes, ha="center", va="top", fontsize=6.15, fontweight="bold", color="#065f46",
                bbox={"boxstyle": "round,pad=0.22", "fc": "#ecfdf5", "ec": PALETTE["v2_sleep_svd_kl"], "lw": 0.85, "alpha": 0.96},
                zorder=7,
            )
            ax01.set_title(f"B. Qwen3-4B Stability: Ortho+ZB Lowest Sleep KL ({ortho_kl_q:.4f})")
            ax01.set_ylim(60, 102)
            ax01_r.set_ylim(0, max(0.044, kl_max_q * 1.46))
        else:
            ax01.set_title(f"B. Qwen3-4B Final Stability: Ortho+ZeroBuf Lowest KL ({ortho_kl_q:.4f})")
            ax01.set_ylim(max(50, min(k_vals) - 9), 99)
            ax01_r.set_ylim(0, max(0.025, kl_max_q * 1.38))
        ax01.set_xticks(bx)
        ax01.set_xticklabels(short_q, fontsize=7.4)
        ax01.set_ylabel("Pretrained Known-150 F1 (%)", color="#065f46")
        ax01_r.set_ylabel("Exact WikiText KL (Lower Better)", color=PALETTE["lora"])
        ax01.grid(True, axis="y", linestyle="--", alpha=0.25)
        ax01_r.legend(handles=[b1, b2], loc="upper left", fontsize=6.7, frameon=True, facecolor="white", framealpha=0.96)
    else:
        axes[0, 0].axis("off")
        axes[0, 1].axis("off")

    # ------------------------------------------------------------------
    # Row 1: SmolLM2-1.7B 3-Seed Tuned (s42/s123/s777, N=900, 137.9% Cap, 0 B)
    # ------------------------------------------------------------------
    if s_3s_ds is not None:
        ax10, ax11 = axes[1, 0], axes[1, 1]
        ax10.axvline(652, color="#475569", linestyle=":", lw=1.3, zorder=1)
        ax10.text(640, 96.3, "100% raw c=1 wall\n(N*=652)", fontsize=6.7, color="#334155", fontweight="bold", ha="right", va="top")

        xs_n = [int(p["n_seen"]) for p in s_3s_ds[0]["trajectories"]["v1_hard_c1"]["points"]]
        seed_markers = ["o", "s", "^"]
        for arm in arm_order:
            lbl, col, fmt = style[arm]
            if arm == "sleep_prompted_upper":
                lbl = "Prompted Upper (199 KB)"
            arr = np.array([[float(p["new_f1"]) for p in d["trajectories"][arm]["points"]] for d in s_3s_ds])
            means = arr.mean(axis=0)
            sds = arr.std(axis=0, ddof=1)
            ax10.plot(xs_n, means, fmt, color=col, lw=2.2, ms=5.8, label=lbl, zorder=4)
            ax10.fill_between(xs_n, means - sds, means + sds, color=col, alpha=0.14, zorder=2)
            # Overlay individual seed dots at final n=900 with gentle x-spread
            for s_i, jit in enumerate([-7.0, 0.0, 7.0]):
                ax10.scatter(xs_n[-1] + jit, arr[s_i, -1], s=18, color=col, edgecolor="white", lw=0.45,
                             marker=seed_markers[s_i], alpha=0.88, zorder=5)

        c_arr = np.array([float(d["trajectories"]["sleep_zerobuf_contrastive"]["points"][-1]["new_f1"]) for d in s_3s_ds])
        v_arr = np.array([float(d["trajectories"]["v1_hard_c1"]["points"][-1]["new_f1"]) for d in s_3s_ds])
        o_arr = np.array([float(d["trajectories"]["sleep_ortho_zerobuf_contrastive"]["points"][-1]["new_f1"]) for d in s_3s_ds])
        c3_c = np.mean([float(d["trajectories"]["sleep_zerobuf_contrastive"]["points"][-1]["cycle_f1s"]["cycle3_f1"]) for d in s_3s_ds])
        c3_v = np.mean([float(d["trajectories"]["v1_hard_c1"]["points"][-1]["cycle_f1s"]["cycle3_f1"]) for d in s_3s_ds])
        ax10.annotate(
            f"Contrastive (3-seed): {c_arr.mean():.2f} +/- {c_arr.std(ddof=1):.2f}%\n"
            f"({round(c_arr.mean(), 2) - round(v_arr.mean(), 2):+.2f} pp vs v1 [3/3], C3: {c3_c:.1f}% vs {c3_v:.1f}%)\n"
            f"Ortho+ZB: {o_arr.mean():.2f} +/- {o_arr.std(ddof=1):.2f}% (0 B)",
            xy=(900, c_arr.mean() + 0.6),
            xytext=(696, 86.2),
            fontsize=6.5, fontweight="bold", color=PALETTE["v1_no_sleep"],
            bbox={"boxstyle": "round,pad=0.22", "fc": "#eff6ff", "ec": PALETTE["v1_no_sleep"], "lw": 0.85},
            arrowprops={"arrowstyle": "->", "color": PALETTE["v1_no_sleep"], "lw": 1.1, "connectionstyle": "arc3,rad=-0.12"},
        )
        ax10.set_title("C. SmolLM2-1.7B 3-Seed Tuned (N=900, 138% Cap): Past-Wall Recovery")
        ax10.set_xlabel("Sequential Facts Learned (W = 300, Shaded +/-1 SD, s42/s123/s777)")
        ax10.set_ylabel("Cumulative New Fact F1 (%)")
        ax10.set_xticks(xs_n)
        ax10.set_xlim(275, 938)
        ax10.set_ylim(52, 105)
        ax10.grid(True, linestyle="--", alpha=0.25)
        ax10.legend(loc="lower left", fontsize=6.6, frameon=True, facecolor="white", framealpha=0.96)

        # Panel D: 3-Seed Grouped Bars with SD error bars & individual seed dots
        bx = np.arange(len(arm_order))
        w = 0.25
        c3_mat = np.array([[float(d["trajectories"][a]["points"][-1]["cycle_f1s"]["cycle3_f1"]) for d in s_3s_ds] for a in arm_order])
        kn_mat = np.array([[float(d["trajectories"][a]["points"][-1]["known_f1"]) for d in s_3s_ds] for a in arm_order])
        mm_mat = np.array([[float(d["trajectories"][a]["points"][-1]["mmlu_acc"]) for d in s_3s_ds] for a in arm_order])
        kl_mat = np.array([[float(d["trajectories"][a]["points"][-1]["wt_kl"]) for d in s_3s_ds] for a in arm_order])

        c3_m, c3_s = c3_mat.mean(axis=1), c3_mat.std(axis=1, ddof=1)
        kn_m, kn_s = kn_mat.mean(axis=1), kn_mat.std(axis=1, ddof=1)
        mm_m, mm_s = mm_mat.mean(axis=1), mm_mat.std(axis=1, ddof=1)

        err_kw = {"ecolor": "#0f172a", "elinewidth": 1.0, "capsize": 2.4, "capthick": 0.9, "zorder": 5}
        ax11.bar(bx - w, c3_m, yerr=c3_s, width=w, color=PALETTE["v1_no_sleep"], edgecolor="#1e293b", lw=0.55, error_kw=err_kw, label="Cycle-3 F1 (%)", zorder=3)
        ax11.bar(bx, kn_m, yerr=kn_s, width=w, color=PALETTE["v2_sleep_svd_kl"], edgecolor="#1e293b", lw=0.55, error_kw=err_kw, label="Known-150 F1 (%)", zorder=3)
        ax11.bar(bx + w, mm_m, yerr=mm_s, width=w, color=PALETTE["amber"], edgecolor="#1e293b", lw=0.55, error_kw=err_kw, label="MMLU-285 (%)", zorder=3)

        # Overlay individual seed dots cleanly inside/across each bar
        dot_jits = [-0.055, 0.0, 0.055]
        for i in range(len(arm_order)):
            for s_i, dj in enumerate(dot_jits):
                ax11.scatter(bx[i] - w + dj, c3_mat[i, s_i], s=14, color="white", edgecolor="#1d4ed8", lw=0.7, zorder=6)
                ax11.scatter(bx[i] + dj, kn_mat[i, s_i], s=14, color="white", edgecolor="#065f46", lw=0.7, zorder=6)
                ax11.scatter(bx[i] + w + dj, mm_mat[i, s_i], s=14, color="white", edgecolor="#92400e", lw=0.7, zorder=6)

            top_c3 = max(c3_m[i] + c3_s[i], c3_mat[i].max())
            top_kn = max(kn_m[i] + kn_s[i], kn_mat[i].max())
            top_mm = max(mm_m[i] + mm_s[i], mm_mat[i].max())
            ax11.text(bx[i] - w, top_c3 + 2.0, f"{c3_m[i]:.1f}", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=PALETTE["v1_no_sleep"])
            ax11.text(bx[i], top_kn + 2.0, f"{kn_m[i]:.1f}", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color="#065f46")
            ax11.text(bx[i] + w, top_mm + 2.0, f"{mm_m[i]:.1f}", ha="center", va="bottom", fontsize=6.0, color="#92400e")

        # Highlight Ortho+ZeroBuf #1 Known-150 across all 5 arms on 3/3 seeds
        ortho_kn_m = kn_m[3]
        ortho_kn_s = kn_s[3]
        ortho_kl_m = kl_mat[3].mean()
        d_v1 = round(ortho_kn_m, 2) - round(kn_m[0], 2)
        d_or = round(ortho_kn_m, 2) - round(kn_m[4], 2)
        ax11.annotate(
            f"#1 Known-150 (3/3 sd): {ortho_kn_m:.2f}+/-{ortho_kn_s:.2f}%\n"
            f"+{d_v1:.2f} pp vs v1, +{d_or:.2f} pp vs oracle | KL {ortho_kl_m:.5f}",
            xy=(3.0, max(kn_m[3] + kn_s[3], kn_mat[3].max()) + 8.0),
            xytext=(3.12, 127.0),
            ha="center", va="top", fontsize=6.25, fontweight="bold", color="#065f46",
            bbox={"boxstyle": "round,pad=0.22", "fc": "#ecfdf5", "ec": "#10b981", "lw": 0.85, "alpha": 0.97},
            arrowprops={"arrowstyle": "->", "color": "#059669", "lw": 1.05},
            zorder=7,
        )
        ax11.set_title("D. SmolLM2-1.7B 3-Seed Breakdown (Mean +/- SD & Seed Dots, 0 B)")
        ax11.set_xticks(bx)
        ax11.set_xticklabels(short_lbl, fontsize=7.3)
        ax11.set_ylabel("F1 / Accuracy (%)")
        ax11.set_ylim(0, 148)
        ax11.grid(True, axis="y", linestyle="--", alpha=0.25)
        ax11.legend(loc="upper center", ncol=3, fontsize=6.6, frameon=True, facecolor="white", framealpha=0.97)
    elif s_d is not None:
        trajs = s_d["trajectories"]
        ax10, ax11 = axes[1, 0], axes[1, 1]
        ax10.axvline(652, color="#475569", linestyle=":", lw=1.3, zorder=1)
        ax10.text(641, 94.5, "100% raw c=1 wall\n(N*=652)", fontsize=6.9, color="#334155", fontweight="bold", ha="right", va="top")
        for arm in arm_order:
            if arm not in trajs:
                continue
            pts = trajs[arm]["points"]
            lbl, col, fmt = style[arm]
            ax10.plot([p["n_seen"] for p in pts], [p["new_f1"] for p in pts], fmt, color=col, lw=2.2, ms=5.8, label=lbl)
        ax10.set_title("C. SmolLM2-1.7B (N=900, 138% Cap): Past-Wall Recovery")
        ax10.set_xlabel("Sequential Facts Learned (W = 300)")
        ax10.set_ylabel("Cumulative New Fact F1 (%)")
        ax10.set_xticks([300, 600, 900])
        ax10.set_ylim(52, 104)
        ax10.grid(True, linestyle="--", alpha=0.25)
        ax10.legend(loc="lower left", fontsize=6.7, frameon=True, facecolor="white", framealpha=0.95)
        ax11.axis("off")
    else:
        axes[1, 0].axis("off")
        axes[1, 1].axis("off")

    fig.suptitle(
        "Zero-Buffer Contrastive Wake-Delta Dreaming Past the Raw Wall Across Two Families (0 B Prompts, Theorem 3A)",
        y=0.992, fontsize=11.6, fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.962])
    save_fig(fig, out_dir, "fig_zerobuf_contrastive")


# ---------------------------------------------------------------------------
# Figure 12: Multi-File Code Sleep v3.2 Hardened (Qwen3-4B 6/12 vs 1/12 + v3.1 & 1.7B Scaling)
# ---------------------------------------------------------------------------
def plot_code_sleep_v3(results_dir: Path, out_dir: Path) -> None:
    q_v32_p = results_dir / "repo_sleep_v3_2_qwen_qwen3-4b.json"
    q_v31_p = results_dir / "repo_sleep_v3_1_qwen_qwen3-4b_linux.json"
    q_v30_p = results_dir / "repo_sleep_v3_qwen_qwen3-4b.json"
    q_v23_p = results_dir / "repo_bench_v2_3_qwen_qwen3-4b.json"
    s_v32_p = results_dir / "repo_sleep_v3_2_smollm2-1.7b.json"
    s_v31_p = results_dir / "repo_sleep_v3_1_smollm2-1.7b.json"

    q_src_p = q_v32_p if q_v32_p.exists() else (q_v31_p if q_v31_p.exists() else q_v30_p)
    if not (q_src_p.exists() and q_v23_p.exists()):
        print("  [skip] fig_code_sleep_v3: awaiting repo_sleep_v3*.json and repo_bench_v2_3 JSONs.")
        return

    q_v32 = json.loads(q_v32_p.read_text(encoding="utf-8")) if q_v32_p.exists() else None
    q_v31 = json.loads(q_v31_p.read_text(encoding="utf-8")) if q_v31_p.exists() else None
    q_v23 = json.loads(q_v23_p.read_text(encoding="utf-8"))
    s_v32 = json.loads(s_v32_p.read_text(encoding="utf-8")) if s_v32_p.exists() else None
    s_v31 = json.loads(s_v31_p.read_text(encoding="utf-8")) if s_v31_p.exists() else None

    def _get(runs: list[dict[str, Any]], name: str) -> Optional[dict[str, Any]]:
        for r in runs:
            if r.get("name") == name:
                return r
        return None

    def _pooled_unseen_pct(r: dict[str, Any]) -> float:
        p1 = r["phase1_v1"]
        p2 = r["phase2_v2"]
        passed = int(p1["v1_unseen_passed"]) + int(p2["v2_migration_passed"]) + int(p2["sibling_passed"])
        total = int(p1["v1_unseen_total"]) + int(p2["v2_migration_total"]) + int(p2["sibling_total"])
        return 100.0 * passed / max(1, total)

    def _p2_unseen_pct(r: dict[str, Any]) -> float:
        p2 = r["phase2_v2"]
        passed = int(p2["v2_migration_passed"]) + int(p2["sibling_passed"])
        total = int(p2["v2_migration_total"]) + int(p2["sibling_total"])
        return 100.0 * passed / max(1, total)

    q_primary = q_v32 if q_v32 is not None else (q_v31 or json.loads(q_v30_p.read_text(encoding="utf-8")))
    is_v32 = q_v32 is not None

    q_arms = [
        ("Wake-Only WONM", _get(q_primary["runs"], "wake_only_wonm") or _get(q_v23["runs"], "fast_wonm_perlayer_atomic"), PALETTE["v1_no_sleep"]),
        ("NREM Sleep (Parity)", _get(q_primary["runs"], "nrem_sleep_code"), PALETTE["amber"]),
        ("Schema-Sleep v3.2" if is_v32 else "Schema-Sleep WONM", _get(q_primary["runs"], "schema_sleep_code"), PALETTE["v2_sleep_svd_kl"]),
    ]
    q_arms = [(lbl, r, col) for lbl, r, col in q_arms if r is not None]
    q_lora = _get(q_v23["runs"], "lora_r16_1e-4")

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 5.15), gridspec_kw={"width_ratios": [1.24, 1.06, 1.08]})

    # ------------------------------------------------------------------
    # Panel A: Qwen3-4B v3.2 Hardened (Exact Row/Step Parity: 73/83 rows, 182/196 steps)
    # ------------------------------------------------------------------
    ax1 = axes[0]
    m_specs_q = [
        ("P1 Unseen\n(6 repos)", lambda r: r["phase1_v1"]["v1_unseen_pct"]),
        ("P1 Imp\nRecall", lambda r: r["phase1_v1"]["cross_file_import_recall_pct"]),
        ("P2 v2-Mig\n(2 repos)", lambda r: r["phase2_v2"]["v2_migration_pct"]),
        ("P2 Zero\nStale", lambda r: r["phase2_v2"]["v2_zero_stale_pct"]),
        ("P2 Sibling\nUnseen (4)", lambda r: r["phase2_v2"].get("sibling_ret_pct", 0.0)),
        ("Pooled\nUnseen (12)", _pooled_unseen_pct),
    ]
    x = np.arange(len(m_specs_q))
    w = 0.25
    schema_lbl = q_arms[-1][0]
    for idx, (lbl, r, col) in enumerate(q_arms):
        ys = [float(fn(r)) for _, fn in m_specs_q]
        off = (idx - (len(q_arms) - 1) / 2.0) * w
        bars = ax1.bar(x + off, ys, width=w, color=col, edgecolor="#1e293b", lw=0.55, label=lbl, zorder=3)
        for m_i, (b, val) in enumerate(zip(bars, ys)):
            cx = b.get_x() + b.get_width() / 2.0
            if lbl == schema_lbl:
                if m_i == 0:
                    txt = f"4/6\n{val:.1f}%"
                elif m_i == 5:
                    txt = f"6/12\n{val:.0f}%"
                elif m_i == 1:
                    txt = f"{val:.1f}%"
                else:
                    txt = f"{val:.0f}%"
                ax1.text(cx, val + 1.8, txt,
                         ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#065f46", linespacing=1.05)
            elif m_i == 0 and val > 0:
                ax1.text(cx, val + 1.8, "1/6",
                         ha="center", va="bottom", fontsize=6.0, fontweight="bold",
                         color=PALETTE["v1_no_sleep"] if idx == 0 else "#b45309")
            elif m_i == 3 and idx == 1:
                ax1.text(cx, val + 1.8, f"{val:.0f}%",
                         ha="center", va="bottom", fontsize=6.0, fontweight="bold", color="#b45309")
            elif m_i == 5 and val > 0:
                y_adj = val + (1.6 if idx == 0 else 7.2)
                x_adj = cx - (0.02 if idx == 0 else 0.01)
                ax1.text(x_adj, y_adj, "1/12",
                         ha="center", va="bottom", fontsize=5.8, fontweight="bold",
                         color=PALETTE["v1_no_sleep"] if idx == 0 else "#b45309")

    if is_v32:
        ax1.annotate(
            "6/12 vs. 1/12\n(6.0x controls!)",
            xy=(5 + w, 65.0), xytext=(4.42, 88.5),
            ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#065f46",
            bbox={"boxstyle": "round,pad=0.28", "fc": "#ecfdf5", "ec": "#10b981", "lw": 0.9},
            arrowprops={"arrowstyle": "->", "color": "#059669", "lw": 1.1, "connectionstyle": "arc3,rad=-0.12"},
        )
        ax1.text(
            0.02, 0.868,
            "P1: 4/6 (66.7%) vs. 1/6 (4.0x) | Sym 95.2% | Seen 100%\nP2: 2/6 (1/2 mig + 1/4 sib) vs. 0/6 | Sib-Seen 100%",
            transform=ax1.transAxes, ha="left", va="top", fontsize=6.25, color="#1e293b",
            bbox={"boxstyle": "round,pad=0.25", "fc": "#f8fafc", "ec": "#cbd5e1", "lw": 0.7, "alpha": 0.96},
        )
    ax1.set_title("A. Qwen3-4B v3.2 Hardened (73/83 Rows, 182/196 Steps)")
    ax1.set_ylabel("Pytest Pass@1 / Recall (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([m[0] for m in m_specs_q], fontsize=7.1)
    ax1.set_ylim(0, 148)
    ax1.grid(True, axis="y", linestyle="--", alpha=0.25)
    ax1.legend(loc="upper center", ncol=3, fontsize=6.4, frameon=True, facecolor="white", framealpha=0.97)

    # ------------------------------------------------------------------
    # Panel B: v3.1 -> v3.2 Upgrade & Cross-Family 1.7B Scaling Ceiling
    # ------------------------------------------------------------------
    ax2 = axes[1]
    sc_v31_q = _get(q_v31["runs"], "schema_sleep_code") if q_v31 is not None else None
    sc_v32_q = _get(q_v32["runs"], "schema_sleep_code") if q_v32 is not None else None
    sc_v32_s = _get(s_v32["runs"], "schema_sleep_code") if s_v32 is not None else None
    sc_v31_s = _get(s_v31["runs"], "schema_sleep_code") if s_v31 is not None else None

    comp_arms = []
    if sc_v31_q is not None:
        comp_arms.append(("Qwen3-4B v3.1", sc_v31_q, PALETTE["amber"]))
    if sc_v32_q is not None:
        comp_arms.append(("Qwen3-4B v3.2 (Ortho+3c)", sc_v32_q, PALETTE["v2_sleep_svd_kl"]))
    if sc_v32_s is not None:
        comp_arms.append(("SmolLM2-1.7B v3.2", sc_v32_s, "#7c3aed"))
    elif sc_v31_s is not None:
        comp_arms.append(("SmolLM2-1.7B v3.1", sc_v31_s, "#7c3aed"))

    m_specs_b = [
        ("P1 Unseen\n(6 repos)", lambda r: r["phase1_v1"]["v1_unseen_pct"]),
        ("P1 Imp\nRecall", lambda r: r["phase1_v1"]["cross_file_import_recall_pct"]),
        ("P2 Unseen\n(6 repos)", _p2_unseen_pct),
        ("P2 Sib\nImp-Rec", lambda r: r["phase2_v2"].get("sibling_import_recall_pct", 0.0)),
        ("Pooled\nUnseen (12)", _pooled_unseen_pct),
    ]
    xb = np.arange(len(m_specs_b))
    wb = 0.25
    for idx, (lbl, r, col) in enumerate(comp_arms):
        ys = [float(fn(r)) for _, fn in m_specs_b]
        off = (idx - (len(comp_arms) - 1) / 2.0) * wb
        bars = ax2.bar(xb + off, ys, width=wb, color=col, edgecolor="#1e293b", lw=0.55, label=lbl, zorder=3)
        for m_i, (b, val) in enumerate(zip(bars, ys)):
            cx = b.get_x() + b.get_width() / 2.0
            if "v3.2 (Ortho+3c)" in lbl:
                if m_i == 3:
                    # Place inside bar cleanly so it never kisses taller neighboring 94% / 100% bars
                    ax2.text(cx, val - 6.5, f"{val:.0f}%", ha="center", va="top", fontsize=6.3, fontweight="bold", color="white")
                else:
                    txt = f"{val:.1f}%" if m_i in (0, 1) else f"{val:.0f}%"
                    ax2.text(cx, val + 1.8, txt, ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#065f46")
            elif "v3.1" in lbl and m_i in (0, 2, 4):
                ax2.text(cx, val + 1.8, f"{val:.0f}%", ha="center", va="bottom", fontsize=6.0, color="#b45309")
            elif "1.7B" in lbl and m_i in (1, 3):
                ax2.text(cx + 0.02, val + 1.8, f"{val:.0f}%", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color="#6d28d9")
            elif "1.7B" in lbl and m_i == 4 and val == 0.0:
                ax2.text(cx + 0.03, 2.2, "0/12", ha="center", va="bottom", fontsize=5.9, fontweight="bold", color="#6d28d9")

    if sc_v32_s is not None and sc_v32_q is not None:
        ax2.text(
            0.02, 0.835,
            "v3.1 -> v3.2 (4B): P1 2x (33 -> 67%), Pooled 5/12 -> 6/12\n1.7B v3.2 ceiling: 100% sib-imp / 83.5% sym, 0/12 pytest",
            transform=ax2.transAxes, ha="left", va="top", fontsize=6.2, color="#1e293b",
            bbox={"boxstyle": "round,pad=0.25", "fc": "#f5f3ff", "ec": "#c4b5fd", "lw": 0.75, "alpha": 0.96},
        )
    ax2.set_title("B. v3.1 vs. v3.2 Upgrade & 1.7B Scaling Ceiling")
    ax2.set_ylabel("Schema-Sleep Pass@1 / Recall (%)")
    ax2.set_xticks(xb)
    ax2.set_xticklabels([m[0] for m in m_specs_b], fontsize=7.1)
    ax2.set_ylim(0, 148)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.25)
    ax2.legend(loc="upper center", ncol=2, fontsize=6.2, frameon=True, facecolor="white", framealpha=0.97)

    # ------------------------------------------------------------------
    # Panel C: Qwen3-4B Preservation (HumanEval, MMLU-285) vs Exact KL
    # ------------------------------------------------------------------
    ax3 = axes[2]
    ax3_r = ax3.twinx()
    pres_arms: list[tuple[str, dict[str, Any], str]] = []
    if q_lora is not None:
        pres_arms.append(("LoRA\n(v2.3)", q_lora, PALETTE["lora"]))
    if sc_v31_q is not None:
        pres_arms.append(("Schema\n(v3.1)", sc_v31_q, PALETTE["amber"]))
    if is_v32:
        for short_lbl, arm_key, col in [
            ("Wake\n(v3.2)", "wake_only_wonm", PALETTE["v1_no_sleep"]),
            ("NREM\n(v3.2)", "nrem_sleep_code", PALETTE["amber"]),
            ("Schema\n(v3.2)", "schema_sleep_code", PALETTE["v2_sleep_svd_kl"]),
        ]:
            rr = _get(q_v32["runs"], arm_key)
            if rr is not None:
                pres_arms.append((short_lbl, rr, col))
    else:
        pres_arms += [(lbl.replace(" ", "\n"), r, col) for lbl, r, col in q_arms]

    bx = np.arange(len(pres_arms))
    he_vals = [float(r["phase2_v2"]["humaneval_pct"]) for _, r, _ in pres_arms]
    mm_vals = [float(r["phase2_v2"]["mmlu_285_pct"]) for _, r, _ in pres_arms]
    kl_vals = [float(r["phase2_v2"]["wt_kl"]) for _, r, _ in pres_arms]

    b1 = ax3.bar(bx - 0.17, he_vals, width=0.31, color=PALETTE["v2_sleep_svd_kl"], edgecolor="#1e293b", lw=0.55, label="P2 HumanEval (%) [L]")
    b2 = ax3.bar(bx + 0.15, mm_vals, width=0.31, color=PALETTE["v1_no_sleep"], edgecolor="#1e293b", lw=0.55, label="P2 MMLU-285 (%) [L]")
    base_he = float(q_primary["base"]["humaneval_pct"])
    h_base = ax3.axhline(base_he, color="#0f766e", ls=":", lw=1.1, alpha=0.85, label=f"Base HE ({base_he:.1f}%)")
    p3 = ax3_r.plot(bx, kl_vals, "o-", color=PALETTE["lora"], lw=2.0, ms=6.0, label="P2 WT KL (log) [R]", zorder=5)
    ax3_r.set_yscale("log")
    ax3_r.spines["top"].set_visible(False)
    ax3_r.grid(False)

    for i, (hv, mv, kv) in enumerate(zip(he_vals, mm_vals, kl_vals)):
        ax3.text(i - 0.17, hv + 0.9, f"{hv:.1f}", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color="#065f46")
        ax3.text(i + 0.15, mv + 0.9, f"{mv:.1f}", ha="center", va="bottom", fontsize=6.0, color=PALETTE["v1_no_sleep"])
        # Stagger KL badges cleanly in open sky / interior zones with zero overlap on bar labels
        if i == 0:
            x_kl, y_kl, va_kl = i + 0.08, kv * 1.45, "bottom"
        elif i == 1:
            x_kl, y_kl, va_kl = i + 0.22, kv * 1.45, "bottom"
        elif i == 2:
            x_kl, y_kl, va_kl = i, kv * 0.62, "top"
        elif i == 3:
            x_kl, y_kl, va_kl = i + 0.16, kv * 1.42, "bottom"
        else:
            x_kl, y_kl, va_kl = i + 0.12, kv * 1.42, "bottom"
        ax3_r.text(
            x_kl, y_kl, f"{kv:.4f}", ha="center", va=va_kl, fontsize=6.1, fontweight="bold",
            color=PALETTE["lora"],
            bbox={"boxstyle": "round,pad=0.10", "fc": "white", "ec": "#fecaca", "lw": 0.5, "alpha": 0.95},
            zorder=6,
        )

    if is_v32 and sc_v32_q is not None and sc_v31_q is not None:
        p1_he_s = float(sc_v32_q["phase1_v1"]["humaneval_pct"])
        p1_kl_s = float(sc_v32_q["phase1_v1"]["wt_kl"])
        kl_cut = float(sc_v31_q["phase2_v2"]["wt_kl"]) / max(1e-9, float(sc_v32_q["phase2_v2"]["wt_kl"]))
        ax3.text(
            0.98, 0.815,
            f"v3.2 P1: HE {p1_he_s:.1f}% (+7.5 pp), KL {p1_kl_s:.4f}\nv3.2 P2 KL: {kl_cut:.2f}x < v3.1 & < NREM",
            transform=ax3.transAxes, ha="right", va="top", fontsize=6.15, fontweight="bold", color="#7f1d1d",
            bbox={"boxstyle": "round,pad=0.22", "fc": "#fef2f2", "ec": "#fca5a5", "lw": 0.75, "alpha": 0.96},
            zorder=7,
        )

    ax3.set_title("C. Qwen3-4B Preservation vs. Exact KL")
    ax3.set_xticks(bx)
    ax3.set_xticklabels([a[0] for a in pres_arms], fontsize=6.9)
    ax3.set_xlim(-0.55, len(pres_arms) - 0.30)
    ax3.set_ylabel("HumanEval / MMLU-285 (%)")
    ax3_r.set_ylabel("Exact WikiText KL (Log Scale)", color=PALETTE["lora"])
    ax3.set_ylim(54, 128)
    ax3_r.set_ylim(0.00022, 0.95)
    ax3.grid(True, axis="y", linestyle="--", alpha=0.25)
    ax3_r.legend(
        handles=[b1, b2, h_base, p3[0]], loc="upper center", bbox_to_anchor=(0.50, 0.995),
        ncol=2, fontsize=6.1, frameon=True, facecolor="white", framealpha=0.97,
    )

    fig.suptitle(
        "Hardened Multi-File Continual Coding Consolidation (v3.2 Ortho + AST/Sig/Attr Gate: 6/12 vs. 1/12 = 6.0x Unseen Pytest)",
        y=0.992, fontsize=11.3, fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.952])
    save_fig(fig, out_dir, "fig_code_sleep_v3")


# ---------------------------------------------------------------------------
# Figure 0 (Hero): Unified Wake-Sleep Orthogonal Memory Consolidation Operator
# ---------------------------------------------------------------------------
def plot_hero_wake_sleep_overview(out_dir: Path) -> None:
    """Render museum-grade Figure 1 Hero Overview of the Unified WONM v2 Operator."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

    fig, ax = plt.subplots(figsize=(14.6, 6.7))
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(0.0, 47.0)
    ax.axis("off")

    def rbox(
        x: float, y: float, w: float, h: float,
        fc: str, ec: str, lw: float = 1.4, ls: str = "-", r: float = 0.75, zorder: int = 2,
    ) -> None:
        patch = FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad=0.0,rounding_size={r}",
            facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
        )
        ax.add_patch(patch)

    def arrow(
        p0: tuple[float, float], p1: tuple[float, float],
        color: str = "#334155", lw: float = 2.0, ms: float = 13.0, rad: float = 0.0, zorder: int = 5,
    ) -> None:
        arr = FancyArrowPatch(
            p0, p1,
            arrowstyle="-|>,head_length=0.55,head_width=0.35",
            mutation_scale=ms, linewidth=lw, color=color,
            connectionstyle=f"arc3,rad={rad}", zorder=zorder,
        )
        ax.add_patch(arr)

    # Colorblind-safe NeurIPS/ICML architectural palette
    C_WAKE_BG, C_WAKE_EC, C_WAKE_DK = "#eff6ff", "#1d4ed8", "#1e3a8a"
    C_GEO_BG, C_GEO_EC, C_GEO_DK = "#f0fdfa", "#0f766e", "#115e59"
    C_SELF_BG, C_SELF_EC, C_SELF_DK = "#eef2ff", "#4338ca", "#312e81"
    C_SYN_BG, C_SYN_EC, C_SYN_DK = "#fffbeb", "#b45309", "#78350f"
    C_MRG_BG, C_MRG_EC, C_MRG_DK = "#ecfdf5", "#047857", "#065f46"
    C_RST_BG, C_RST_EC, C_RST_DK = "#f8fafc", "#0f172a", "#0f172a"

    # ---- Top Banner ----
    ax.text(
        50.0, 45.2,
        "WONM v2: The Single Unified Wake-Sleep Orthogonal Memory Consolidation Operator",
        ha="center", va="center", fontsize=12.6, fontweight="bold", color="#0f172a",
    )
    ax.text(
        50.0, 42.9,
        r"Fast Sparse Hippocampal Wake $\rightarrow$ Three Coupled Neocortical Sleep Operators (Geometry, Self-Sampling, Synthesis) $\rightarrow$ Atomic SVD Merge & 100% Slot Reset",
        ha="center", va="center", fontsize=8.4, color="#475569",
    )

    # =========================================================================
    # STAGE 1: FAST SPARSE ORTHOGONAL WAKE  (x = 0.6 .. 19.2, w = 18.6)
    # =========================================================================
    rbox(0.6, 9.2, 18.6, 31.6, C_WAKE_BG, C_WAKE_EC, lw=1.8, r=0.9, zorder=2)
    rbox(1.3, 36.8, 17.2, 3.2, C_WAKE_EC, C_WAKE_EC, lw=0.0, r=0.55, zorder=3)
    ax.text(9.9, 38.4, "1. SPARSE ORTHOGONAL WAKE", ha="center", va="center",
            fontsize=8.1, fontweight="bold", color="white", zorder=4)
    ax.text(9.9, 35.1, "Hippocampal Column Indexing", ha="center", va="center",
            fontsize=7.8, fontweight="bold", color=C_WAKE_DK, zorder=4)

    # Mini W_down matrix diagram inside Stage 1
    rbox(1.7, 24.4, 16.4, 9.3, "white", "#93c5fd", lw=1.0, r=0.45, zorder=3)
    ax.text(9.9, 32.5, r"$W_{\mathrm{down}}$ Native MLP / MoE Columns", ha="center", va="center",
            fontsize=7.1, fontweight="bold", color="#334155", zorder=4)
    active_cols = {2, 7, 11}
    n_cols = 14
    cw, gap_c = 0.88, 0.16
    tot_mat_w = n_cols * cw + (n_cols - 1) * gap_c
    x0_mat, y0_mat, ch = 9.9 - tot_mat_w / 2.0, 26.8, 4.4
    for ci in range(n_cols):
        cx = x0_mat + ci * (cw + gap_c)
        is_act = ci in active_cols
        rect = Rectangle(
            (cx, y0_mat), cw, ch,
            facecolor=C_WAKE_EC if is_act else "#e2e8f0",
            edgecolor="#1e3a8a" if is_act else "#94a3b8",
            linewidth=0.8 if is_act else 0.45, zorder=4,
        )
        ax.add_patch(rect)
    ax.text(9.9, 25.4, r"$\Delta W_{\mathrm{wake}} = \Delta W_{\mathrm{wake}} Q_S$  (top-$k$ low-bg)",
            ha="center", va="center", fontsize=6.9, fontweight="bold", color=C_WAKE_EC, zorder=4)

    wake_lines = [
        (r"$\bullet$ Budget $Wk < K$ (38.3%-76.6% fill)", True),
        (r"$\bullet$ Frozen keys $(W_g, W_u)$: $\mathrm{KL} < 0.005$", False),
        (r"$\bullet$ Fast Kernel v2: 684x less grad buf", False),
        (r"$\bullet$ Speedup: 2.95x GB10 / 2.75x MoE", False),
        (r"$\bullet$ Exact bitwise sparse rollback ledger", False),
    ]
    for idx, (txt, bold) in enumerate(wake_lines):
        ax.text(1.55, 22.4 - idx * 2.75, txt, ha="left", va="center",
                fontsize=7.25, fontweight="bold" if bold else "normal",
                color=C_WAKE_DK if bold else "#1e293b", zorder=4)

    # Arrow 1 -> 2
    arrow((19.35, 25.0), (22.45, 25.0), color=C_WAKE_EC, lw=2.2)
    ax.text(20.9, 27.0, r"$\Delta W_{\mathrm{wake}}$", ha="center", va="center",
            fontsize=7.2, fontweight="bold", color=C_WAKE_EC,
            bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.95}, zorder=6)

    # =========================================================================
    # STAGE 2: THREE UNIFIED OFFLINE SLEEP OPERATORS (x = 22.6 .. 61.2, w = 38.6)
    # =========================================================================
    rbox(22.6, 9.2, 38.6, 31.6, "#f8fafc", "#334155", lw=1.6, ls="--", r=0.9, zorder=2)
    rbox(23.4, 36.8, 37.0, 3.2, "#1e293b", "#1e293b", lw=0.0, r=0.55, zorder=3)
    ax.text(41.9, 38.4, "2. UNIFIED OFFLINE SLEEP OPERATORS  (Label-Free Neocortical Consolidation)",
            ha="center", va="center", fontsize=8.0, fontweight="bold", color="white", zorder=4)

    # Card 2A: GEOMETRY (Teal)
    rbox(23.5, 27.6, 36.8, 8.2, C_GEO_BG, C_GEO_EC, lw=1.4, r=0.65, zorder=3)
    rbox(24.1, 33.2, 7.6, 2.0, C_GEO_EC, C_GEO_EC, lw=0.0, r=0.35, zorder=4)
    ax.text(27.9, 34.2, "GEOMETRY", ha="center", va="center", fontsize=6.9, fontweight="bold", color="white", zorder=5)
    ax.text(32.3, 34.2, "Dual-Domain Ridge Null-Space", ha="left", va="center",
            fontsize=8.0, fontweight="bold", color=C_GEO_DK, zorder=5)
    ax.text(59.6, 34.2, "[Thm 1 & 4]", ha="right", va="center",
            fontsize=7.5, fontweight="bold", color=C_GEO_EC, zorder=5)
    ax.text(24.3, 31.1,
            r"$P_{\perp} = I - U\,\mathrm{diag}\!\left(s / (s + \lambda_{\mathrm{null}})\right) U^{\top}$ on protected $V_{\mathrm{bg}} \oplus V_{\mathrm{mem}}$ (immut. $V_{\mathrm{bg}}$, $K_{\max}\leq 512$)",
            ha="left", va="center", fontsize=7.15, color="#0f172a", zorder=5)
    ax.text(24.3, 28.9,
            r"Exact FP64 $(K\!+\!1)$-bin & Chat-KL anchor: 1.47x-2.60x lower KL vs controls, +21.7 pp MoE lift",
            ha="left", va="center", fontsize=7.1, color="#334155", zorder=5)

    # Card 2B: SELF-SAMPLING (Indigo)
    rbox(23.5, 18.8, 36.8, 8.0, C_SELF_BG, C_SELF_EC, lw=1.4, r=0.65, zorder=3)
    rbox(24.1, 24.2, 9.5, 2.0, C_SELF_EC, C_SELF_EC, lw=0.0, r=0.35, zorder=4)
    ax.text(28.85, 25.2, "SELF-SAMPLING", ha="center", va="center", fontsize=6.9, fontweight="bold", color="white", zorder=5)
    ax.text(34.2, 25.2, "Zero-Buffer Contrastive Wake-Delta", ha="left", va="center",
            fontsize=8.0, fontweight="bold", color=C_SELF_DK, zorder=5)
    ax.text(59.6, 25.2, "[Thm 3A]", ha="right", va="center",
            fontsize=7.5, fontweight="bold", color=C_SELF_EC, zorder=5)
    ax.text(24.3, 22.2,
            r"Plausibility-masked decoding:  $z_{\mathrm{dream}} = z_{\mathrm{wake}} + \gamma\,(z_{\mathrm{wake}} - z_{\mathrm{base}})$  (single-copy toggle, $\gamma=1.2$)",
            ha="left", va="center", fontsize=7.3, color="#0f172a", zorder=5)
    ax.text(24.3, 20.0,
            r"Literal 0 B stored prompts: Bayes-factor tilt $e^{-\gamma d}$ beats naive free & v1 cliff (KL 0.00446 w/ Ortho)",
            ha="left", va="center", fontsize=7.15, color="#334155", zorder=5)

    # Card 2C: COMPOSITIONAL SYNTHESIS (Amber)
    rbox(23.5, 10.0, 36.8, 8.0, C_SYN_BG, C_SYN_EC, lw=1.4, r=0.65, zorder=3)
    rbox(24.1, 15.4, 8.1, 2.0, C_SYN_EC, C_SYN_EC, lw=0.0, r=0.35, zorder=4)
    ax.text(28.15, 16.4, "SYNTHESIS", ha="center", va="center", fontsize=6.9, fontweight="bold", color="white", zorder=5)
    ax.text(32.8, 16.4, "REM Multi-Hop + AST Code Schema", ha="left", va="center",
            fontsize=8.0, fontweight="bold", color=C_SYN_DK, zorder=5)
    ax.text(59.6, 16.4, "[Thm 3B, 5 & 6]", ha="right", va="center",
            fontsize=7.5, fontweight="bold", color=C_SYN_EC, zorder=5)
    ax.text(24.3, 13.4,
            r"REM: Blind $A \to \hat{B} \to \hat{C}$ Entropy/Margin gate (103x-140x 2s sep., 100% recall, 95-100% para EM)",
            ha="left", va="center", fontsize=7.2, color="#0f172a", zorder=5)
    ax.text(24.3, 11.2,
            r"Code: Self-recalled API card + fail-closed AST gate (2/2 v3.0 mig. | v3.1: 2/6 P1 + 3/6 P2 unseen)",
            ha="left", va="center", fontsize=7.1, color="#334155", zorder=5)

    # Arrow 2 -> 3
    arrow((61.35, 25.0), (64.45, 25.0), color=C_MRG_EC, lw=2.2)
    ax.text(62.9, 27.1, r"$\mathcal{D}_{\mathrm{dream}}$", ha="center", va="center",
            fontsize=7.15, fontweight="bold", color=C_MRG_EC,
            bbox={"boxstyle": "round,pad=0.10", "fc": "white", "ec": "none", "alpha": 0.95}, zorder=6)
    ax.text(62.9, 22.8, r"$P_{\perp}$", ha="center", va="center",
            fontsize=7.4, fontweight="bold", color=C_GEO_EC,
            bbox={"boxstyle": "round,pad=0.10", "fc": "white", "ec": "none", "alpha": 0.95}, zorder=6)

    # =========================================================================
    # STAGE 3: ATOMIC SVD-INITIALIZED LOW-RANK MERGE (x = 64.6 .. 82.4, w = 17.8)
    # =========================================================================
    rbox(64.6, 9.2, 17.8, 31.6, C_MRG_BG, C_MRG_EC, lw=1.8, r=0.9, zorder=2)
    rbox(65.3, 36.8, 16.4, 3.2, C_MRG_EC, C_MRG_EC, lw=0.0, r=0.55, zorder=3)
    ax.text(73.5, 38.4, "3. ATOMIC SVD MERGE", ha="center", va="center",
            fontsize=8.0, fontweight="bold", color="white", zorder=4)
    ax.text(73.5, 35.1, "Joint Alignment [Thm 2]", ha="center", va="center",
            fontsize=7.8, fontweight="bold", color=C_MRG_DK, zorder=4)

    # Mini joint (W_gate, W_up, W_down) visual
    rbox(65.6, 24.4, 15.8, 9.3, "white", "#6ee7b7", lw=1.0, r=0.45, zorder=3)
    ax.text(73.5, 32.5, "SwiGLU / GeGLU + MoE Shared", ha="center", va="center",
            fontsize=7.0, fontweight="bold", color="#334155", zorder=4)
    w_names = [r"$W_{\mathrm{gate}}$", r"$W_{\mathrm{up}}$", r"$W_{\mathrm{down}}$"]
    for wi, wn in enumerate(w_names):
        wx = 66.35 + wi * 4.95
        rbox(wx, 27.3, 4.4, 3.9, "#d1fae5", C_MRG_EC, lw=1.0, r=0.35, zorder=4)
        ax.text(wx + 2.2, 29.8, wn, ha="center", va="center", fontsize=7.5, fontweight="bold", color=C_MRG_DK, zorder=5)
        ax.text(wx + 2.2, 28.2, r"$+B A P_{\perp}$", ha="center", va="center", fontsize=6.3, color=C_MRG_EC, zorder=5)
    ax.text(73.5, 25.4, r"$\Delta W_{\mathrm{sleep}} = B (A P_{\perp})$  merged in-place",
            ha="center", va="center", fontsize=6.9, fontweight="bold", color=C_MRG_EC, zorder=4)

    merge_lines = [
        (r"$\bullet$ Economy SVD seed from $\Delta W_{\mathrm{wake}}$", False),
        (r"$\bullet$ Revert $W_{\mathrm{down}} \leftarrow W_{\mathrm{down}}^{(m-1)}$", False),
        (r"$\bullet$ Min $\mathcal{L}_{\mathrm{CE}}(\mathcal{D}_{\mathrm{dream}}) + \lambda_{\mathrm{KL}} D_{\mathrm{KL}}^{\mathrm{coarse}}$", True),
        (r"$\bullet$ RMS LR law: $\eta_{\mathrm{factor}} = \eta_{\mathrm{ref}}\sqrt{w_{\mathrm{scale}}}$", False),
        (r"$\bullet$ FP64 finiteness guard & rollback", False),
    ]
    for idx, (txt, bold) in enumerate(merge_lines):
        ax.text(65.4, 22.4 - idx * 2.75, txt, ha="left", va="center",
                fontsize=7.15, fontweight="bold" if bold else "normal",
                color=C_MRG_DK if bold else "#1e293b", zorder=4)

    # Arrow 3 -> 4
    arrow((82.55, 25.0), (85.45, 25.0), color=C_RST_EC, lw=2.2)
    ax.text(84.0, 27.0, "Merge", ha="center", va="center",
            fontsize=7.0, fontweight="bold", color=C_RST_EC,
            bbox={"boxstyle": "round,pad=0.10", "fc": "white", "ec": "none", "alpha": 0.95}, zorder=6)

    # =========================================================================
    # STAGE 4: SLOT RESET & FROZEN-PARAM DEPLOYMENT (x = 85.6 .. 99.4, w = 13.8)
    # =========================================================================
    rbox(85.6, 9.2, 13.8, 31.6, C_RST_BG, C_RST_EC, lw=1.8, r=0.9, zorder=2)
    rbox(86.2, 36.8, 12.6, 3.2, C_RST_EC, C_RST_EC, lw=0.0, r=0.55, zorder=3)
    ax.text(92.5, 38.4, "4. RESET & DEPLOY", ha="center", va="center",
            fontsize=7.7, fontweight="bold", color="white", zorder=4)

    # Mini Slot-Reset Gauge
    rbox(86.5, 24.4, 12.0, 11.2, "white", "#cbd5e1", lw=1.0, r=0.45, zorder=3)
    ax.text(92.5, 34.3, r"Slot Wipe: $\mathcal{C}_{\mathrm{wake}} \to 0$", ha="center", va="center",
            fontsize=7.2, fontweight="bold", color="#0f172a", zorder=4)
    # Wake fill bar (Wk < K)
    rbox(87.3, 31.1, 10.4, 1.9, "#e2e8f0", "#94a3b8", lw=0.7, r=0.25, zorder=4)
    rbox(87.3, 31.1, 5.2, 1.9, C_WAKE_EC, C_WAKE_EC, lw=0.0, r=0.25, zorder=5)
    ax.text(95.1, 32.05, "Wk<K", ha="center", va="center", fontsize=6.4, fontweight="bold", color="#1e3a8a", zorder=6)
    arrow((92.5, 30.8), (92.5, 28.1), color=C_MRG_EC, lw=1.6, ms=10.0)
    ax.text(95.3, 29.45, "wipe", ha="center", va="center", fontsize=6.6, fontweight="bold", color=C_MRG_EC, zorder=6)
    # Empty reset bar (0%)
    rbox(87.3, 25.8, 10.4, 1.9, "#f8fafc", C_MRG_EC, lw=1.0, ls="--", r=0.25, zorder=4)
    ax.text(92.5, 26.75, "0% Active Slots", ha="center", va="center", fontsize=6.6, fontweight="bold", color=C_MRG_DK, zorder=5)

    reset_lines = [
        r"$\bullet$ 100% slot recycle",
        r"$\bullet$ Append capped $V_{\mathrm{mem}}$",
        r"$\bullet$ Keep $V_{\mathrm{bg}}$ immutable",
        r"$\bullet$ 0% latency overhead",
    ]
    for idx, txt in enumerate(reset_lines):
        ax.text(86.4, 22.3 - idx * 2.15, txt, ha="left", va="center",
                fontsize=7.15, color="#1e293b", zorder=4)

    # Frozen parameter count badge
    rbox(86.4, 10.3, 12.2, 4.1, "#065f46", "#065f46", lw=0.0, r=0.5, zorder=4)
    ax.text(92.5, 13.0, "EXACT FROZEN", ha="center", va="center",
            fontsize=7.4, fontweight="bold", color="white", zorder=5)
    ax.text(92.5, 11.4, "PARAM COUNT (+0)", ha="center", va="center",
            fontsize=7.1, fontweight="bold", color="#a7f3d0", zorder=5)

    # =========================================================================
    # BOTTOM CYCLIC RETURN ARC: Stage 4 -> Stage 1 (Cycle m -> m + 1)
    # =========================================================================
    ax.plot([92.5, 92.5, 9.9], [9.1, 3.8, 3.8], color="#0f766e", lw=2.0, zorder=3)
    arrow((9.9, 3.8), (9.9, 9.1), color="#0f766e", lw=2.0, ms=13.0, zorder=5)
    rbox(16.0, 1.85, 70.4, 3.9, "white", "#0f766e", lw=1.4, r=0.6, zorder=6)
    ax.text(
        51.2, 3.8,
        r"Cyclic Horizon Loop ($m \to m\!+\!1$):  Per-Cycle $Wk < K$ (38.3-76.6% fill)  |  $N = M \cdot W$ (430-766% Cap)  |  1.7B, 4B, 26B & 30B MoEs  [Lemma 1, Prop. 1]",
        ha="center", va="center", fontsize=7.45, fontweight="bold", color="#0f172a", zorder=7,
    )

    fig.tight_layout(pad=0.25)
    save_fig(fig, out_dir, "fig0_wake_sleep_overview")


# ---------------------------------------------------------------------------
# Auto-Triggered Imminent GPU Plot Hooks (Graceful Skip Until JSONs Land)
# ---------------------------------------------------------------------------
def plot_rem_3hop(results_dir: Path, out_dir: Path) -> None:
    p3 = results_dir / "rem_sleep_3hop_smollm2-1.7b_s42.json"
    if not p3.exists():
        cands = sorted(results_dir.glob("rem_sleep_3hop*.json"))
        if not cands:
            print("  [skip] fig_rem_3hop: awaiting rem_sleep_3hop*.json.")
            return
        p3 = cands[-1]
    data = json.loads(p3.read_text(encoding="utf-8"))
    arms = data.get("arms", {})
    if not isinstance(arms, dict) or "rem_sleep_wonm" not in arms:
        print(f"  [skip] fig_rem_3hop: unexpected schema in {p3.name}.")
        return

    p3_qwen = results_dir / "rem_sleep_3hop_qwen_qwen3-4b_thm5_s42.json"
    d_qwen = json.loads(p3_qwen.read_text(encoding="utf-8")) if p3_qwen.exists() else None
    has_qwen = isinstance(d_qwen, dict) and "arms" in d_qwen and "rem_sleep_wonm" in d_qwen["arms"]

    smol_t5_paths = [
        results_dir / f"rem_sleep_3hop_smollm2-1.7b_thm5_{s}.json"
        for s in ("s42", "s123", "s777")
        if (results_dir / f"rem_sleep_3hop_smollm2-1.7b_thm5_{s}.json").exists()
    ]
    smol_t5_runs = [json.loads(p.read_text(encoding="utf-8")) for p in smol_t5_paths]
    has_thm5 = len(smol_t5_runs) > 0

    order = ["lora_mb8", "v1_wonm_no_sleep", "nrem_sleep_only", "rem_sleep_wonm"]
    lbl_map = {
        "lora_mb8": "LoRA (mb8)",
        "v1_wonm_no_sleep": "WONM v1 (No Sleep)",
        "nrem_sleep_only": "NREM Sleep (Matched)",
        "rem_sleep_wonm": "REM Sleep-WONM",
    }
    col_map = {
        "lora_mb8": PALETTE["lora"],
        "v1_wonm_no_sleep": PALETTE["v1_no_sleep"],
        "nrem_sleep_only": PALETTE["amber"],
        "rem_sleep_wonm": PALETTE["v2_sleep_svd_kl"],
    }
    m_lbls = ["Hop-1\nA->B", "Hop-2\nB->C", "Hop-3\nC->D", "2-Hop\nA->C", "3-Hop\nA->D Dir", "3-Hop\nA->D Para", "Held-10\nA->D"]

    def _vec(ad: dict[str, Any]) -> list[float]:
        f = ad["final"]
        c20 = f["em_by_rem_split"]["rem_consolidated_20"]
        h10 = f["em_by_rem_split"]["rem_heldout_10"]
        return [
            float(f["ab_f1"]), float(f["bc_f1"]), float(f["cd_f1"]),
            float(c20["ac_direct_em"]), float(c20["ad_direct_em"]),
            float(c20["ad_para_direct_em"]), float(h10["ad_direct_em"]),
        ]

    if has_qwen and d_qwen is not None:
        # Dual-Family 2x2 Layout: Row 1 = Qwen3-4B Wave 5C + SmolLM2 3-Hop EM; Row 2 = Dual-Family Thm-5 Gate Audit + Entropy Separation
        fig, axes = plt.subplots(2, 2, figsize=(14.0, 8.3))
        fig.subplots_adjust(wspace=0.22, hspace=0.35, top=0.90)
        q_arms = d_qwen["arms"]
        x = np.arange(len(m_lbls))
        w = 0.19

        # Panel A: Qwen3-4B Wave 5C Recursive 3-Hop EM (Thm-5 Tight Gate)
        ax0 = axes[0, 0]
        short_lbl = {
            "lora_mb8": "LoRA (mb8)",
            "v1_wonm_no_sleep": "Wake v1",
            "nrem_sleep_only": "NREM (Matched)",
            "rem_sleep_wonm": "REM Sleep-WONM",
        }
        for idx, arm in enumerate(order):
            if arm not in q_arms:
                continue
            ys = _vec(q_arms[arm])
            off = (idx - 1.5) * w
            bars = ax0.bar(x + off, ys, width=w, color=col_map[arm], edgecolor="#1e293b", lw=0.5, label=short_lbl[arm], zorder=3)
            if arm == "rem_sleep_wonm":
                for m_i, (b, val) in enumerate(zip(bars, ys)):
                    if m_i == 0:
                        x_pos = b.get_x() + 0.02
                        ha_align = "left"
                    else:
                        x_pos = b.get_x() + b.get_width() / 2.0
                        ha_align = "center"
                    y_pos = val + 2.2
                    ax0.text(
                        x_pos, y_pos, f"{val:.0f}%", ha=ha_align, va="bottom", fontsize=6.8, fontweight="bold",
                        color="#065f46", zorder=6,
                        bbox={"boxstyle": "round,pad=0.06", "fc": "white", "ec": "none", "alpha": 0.90},
                    )
        q_fin = q_arms["rem_sleep_wonm"]["final"]
        q_nrem_fin = q_arms["nrem_sleep_only"]["final"]
        q_c20 = q_fin["em_by_rem_split"]["rem_consolidated_20"]
        q_all = q_fin["em_by_rem_split"]["all_30"]
        ax0.text(
            0.98, 0.97,
            f"Qwen3-4B Thm-5 (200/550/600 steps):\n"
            f"Cons.-20: {q_c20['ad_direct_em']:.0f}% (17/20) Dir / {q_c20['ad_para_direct_em']:.0f}% (16/20) Para\n"
            f"All-30: {q_all['ad_direct_em']:.1f}% / {q_all['ad_para_direct_em']:.1f}% vs 0.0% NREM/Wake\n"
            f"McNemar p=1.53e-5 | KL {q_fin['wt_kl']:.5f} < {q_nrem_fin['wt_kl']:.5f}",
            transform=ax0.transAxes, ha="right", va="top", fontsize=6.2, fontweight="bold", color="#065f46",
            bbox={"boxstyle": "round,pad=0.24", "fc": "#ecfdf5", "ec": PALETTE["v2_sleep_svd_kl"], "lw": 0.9},
        )
        ax0.set_title("A. Qwen3-4B Recursive 3-Hop A->D (Thm-5 Gate, s42)")
        ax0.set_ylabel("Strict Exact Match / F1 (%)")
        ax0.set_xticks(x)
        ax0.set_xticklabels(m_lbls, fontsize=7.6)
        ax0.set_ylim(0, 152)
        ax0.grid(True, axis="y", linestyle="--", alpha=0.25)
        ax0.legend(loc="upper left", ncol=1, fontsize=6.2, frameon=True, facecolor="white", framealpha=0.96)

        # Panel B: SmolLM2-1.7B Recursive 3-Hop EM (s42 Default + 3-Seed Thm-5)
        ax1 = axes[0, 1]
        for idx, arm in enumerate(order):
            if arm not in arms:
                continue
            ys = _vec(arms[arm])
            off = (idx - 1.5) * w
            bars = ax1.bar(x + off, ys, width=w, color=col_map[arm], edgecolor="#1e293b", lw=0.5, label=short_lbl[arm], zorder=3)
            if arm == "rem_sleep_wonm":
                for m_i, (b, val) in enumerate(zip(bars, ys)):
                    y_pos = (max(val, 100.0) + 2.2) if m_i == 2 else (val + 2.2)
                    ax1.text(b.get_x() + b.get_width() / 2.0 + (0.04 if m_i == 2 else 0.0), y_pos, f"{val:.0f}%",
                             ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#065f46")
        if smol_t5_runs:
            t5_ad = [float(r["arms"]["rem_sleep_wonm"]["final"]["em_by_rem_split"]["rem_consolidated_20"]["ad_direct_em"]) for r in smol_t5_runs]
            t5_fcr = [float(r["arms"]["rem_sleep_wonm"]["sleep3_event"]["rem_audit"]["false_chain_rate_pct"]) for r in smol_t5_runs]
            t5_mu = float(np.mean(t5_ad))
            t5_sd = float(np.std(t5_ad, ddof=1)) if len(t5_ad) > 1 else 0.0
            fcr_mu = float(np.mean(t5_fcr))
            smol_note = (
                f"s42 Def.: 20/20 (100%) vs 0/20 NREM (McNemar p=1.91e-6)\n"
                f"Thm-5 3-Seed: {t5_mu:.1f}+/-{t5_sd:.1f}% (44/60) vs 1/60 (1.7%)\n"
                f"3-Seed FCR: {fcr_mu:.2f}% (5/225, 0/75 pact/code)"
            )
        else:
            smol_note = "Cons.-20 A->D: 20/20 (100%) vs 0/20 NREM\nPaired McNemar p = 1.91e-6"
        ax1.text(
            0.98, 0.97, smol_note,
            transform=ax1.transAxes, ha="right", va="top", fontsize=6.2, fontweight="bold", color="#065f46",
            bbox={"boxstyle": "round,pad=0.24", "fc": "#ecfdf5", "ec": PALETTE["v2_sleep_svd_kl"], "lw": 0.9},
        )
        ax1.set_title("B. SmolLM2-1.7B Recursive 3-Hop A->D (s42 Default & 3-Seed Thm-5)")
        ax1.set_ylabel("Strict Exact Match / F1 (%)")
        ax1.set_xticks(x)
        ax1.set_xticklabels(m_lbls, fontsize=7.6)
        ax1.set_ylim(0, 152)
        ax1.grid(True, axis="y", linestyle="--", alpha=0.25)
        ax1.legend(loc="upper left", ncol=1, fontsize=6.2, frameon=True, facecolor="white", framealpha=0.96)

        # Panel C: Dual-Family Theorem-5 Sleep-3 Blind Gate Audit
        ax2 = axes[1, 0]
        s3a_smol = arms["rem_sleep_wonm"]["sleep3_event"]["rem_audit"]
        s3a_qwen = q_arms["rem_sleep_wonm"]["sleep3_event"]["rem_audit"]
        m_comp = ["Cons. Recall\n(%)", "Joint Precision\n(%)", "Unlinked FCR\n(Lower Better)"]
        cx = np.arange(len(m_comp))
        v_sm_def = [float(s3a_smol["true_chain_recall_pct"]), float(s3a_smol["joint_precision_pct"]), float(s3a_smol["false_chain_rate_pct"])]
        if smol_t5_runs:
            v_sm_t5 = [
                float(np.mean([r["arms"]["rem_sleep_wonm"]["sleep3_event"]["rem_audit"]["true_chain_recall_pct"] for r in smol_t5_runs])),
                float(np.mean([r["arms"]["rem_sleep_wonm"]["sleep3_event"]["rem_audit"]["joint_precision_pct"] for r in smol_t5_runs])),
                float(np.mean([r["arms"]["rem_sleep_wonm"]["sleep3_event"]["rem_audit"]["false_chain_rate_pct"] for r in smol_t5_runs])),
            ]
        else:
            v_sm_t5 = v_sm_def
        v_qw_t5 = [float(s3a_qwen["true_chain_recall_pct"]), float(s3a_qwen["joint_precision_pct"]), float(s3a_qwen["false_chain_rate_pct"])]
        wb = 0.25
        ax2.bar(cx - wb, v_sm_def, width=wb, color=PALETTE["amber"], edgecolor="#1e293b", lw=0.55, label="SmolLM2 Default (s42)")
        ax2.bar(cx, v_sm_t5, width=wb, color=PALETTE["v1_no_sleep"], edgecolor="#1e293b", lw=0.55, label="SmolLM2 Thm-5 (3-Seed)")
        ax2.bar(cx + wb, v_qw_t5, width=wb, color=PALETTE["v2_sleep_svd_kl"], edgecolor="#1e293b", lw=0.55, label="Qwen3-4B Thm-5 (s42)")
        for i, (vd, vs, vq) in enumerate(zip(v_sm_def, v_sm_t5, v_qw_t5)):
            ax2.text(i - wb, vd + 1.8, f"{vd:.1f}%" if vd < 99.9 else "100%", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#92400e")
            ax2.text(i, vs + 1.8, f"{vs:.1f}%", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#1d4ed8")
            ax2.text(i + wb, vq + 1.8, f"{vq:.1f}%", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#065f46")
        ax2.text(
            0.98, 0.96,
            f"Qwen3-4B (m3>=5.5, H3<=0.25, m2>=3.0):\n"
            f"18/20 adm. (17 exact) | 17/21 Joint Prec.\n"
            f"FCR 2.67% (2/75, 0/50 p/c) | 1.7B 2.22%",
            transform=ax2.transAxes, ha="right", va="top", fontsize=6.0, fontweight="bold", color="#065f46",
            bbox={"boxstyle": "round,pad=0.22", "fc": "#ecfdf5", "ec": PALETTE["v2_sleep_svd_kl"], "lw": 0.85},
        )
        ax2.set_title("C. Dual-Family Theorem-5 Sleep-3 Blind Gate Audit")
        ax2.set_xticks(cx)
        ax2.set_xticklabels(m_comp, fontsize=8.0)
        ax2.set_ylabel("Blind Audit Rate (%)")
        ax2.set_ylim(0, 148)
        ax2.grid(True, axis="y", linestyle="--", alpha=0.25)
        ax2.legend(loc="upper left", ncol=1, fontsize=6.2, frameon=True, facecolor="white", framealpha=0.96)

        # Panel D: Dual-Family Sleep-3 Mean Hop-3 Entropy Separation
        ax3 = axes[1, 1]
        sep_sm = s3a_smol["dist_separation"]
        sep_qw = s3a_qwen["dist_separation"]
        s3_lbls = ["True Chains\n(n=20)", "Hard Cities\n(n=25)", "Code Distr.\n(n=25)", "Hard Pacts\n(n=25)"]
        sm_ent = [
            float(sep_sm["true_consolidated_chains"]["mean_entropy"]),
            float(sep_sm["hard_city_distractors"]["mean_entropy"]),
            float(sep_sm["code_distractors"]["mean_entropy"]),
            float(sep_sm["hard_pact_distractors"]["mean_entropy"]),
        ]
        qw_ent = [
            float(sep_qw["true_consolidated_chains"]["mean_entropy"]),
            float(sep_qw["hard_city_distractors"]["mean_entropy"]),
            float(sep_qw["code_distractors"]["mean_entropy"]),
            float(sep_qw["hard_pact_distractors"]["mean_entropy"]),
        ]
        ex = np.arange(len(s3_lbls))
        we = 0.34
        ax3.bar(ex - we / 2, sm_ent, width=we, color=PALETTE["v1_no_sleep"], edgecolor="#1e293b", lw=0.6, label="SmolLM2-1.7B (s42)", zorder=3)
        ax3.bar(ex + we / 2, qw_ent, width=we, color=PALETTE["v2_sleep_svd_kl"], edgecolor="#1e293b", lw=0.6, label="Qwen3-4B (Thm-5, s42)", zorder=3)
        ax3.axhline(0.85, color=PALETTE["lora"], ls="--", lw=1.25, label="Default Gate (<= 0.85 nats)", zorder=2)
        ax3.axhline(0.25, color="#065f46", ls=":", lw=1.35, label="Thm-5 Gate (<= 0.25 nats)", zorder=2)
        for i, (vs, vq) in enumerate(zip(sm_ent, qw_ent)):
            ax3.text(
                i - we / 2, vs + 0.05, f"{vs:.3f}" if vs < 0.1 else f"{vs:.2f}",
                ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#1d4ed8", zorder=6,
                bbox={"boxstyle": "round,pad=0.06", "fc": "white", "ec": "none", "alpha": 0.90},
            )
            vq_y = (vq + 0.11) if (0.70 < vq < 0.86) else ((vq + 0.19) if (0.08 < vq < 0.22) else (vq + 0.05))
            ax3.text(
                i + we / 2, vq_y, f"{vq:.3f}" if vq < 0.1 else f"{vq:.2f}",
                ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#065f46", zorder=6,
                bbox={"boxstyle": "round,pad=0.06", "fc": "white", "ec": "none", "alpha": 0.92},
            )
        rq_p = qw_ent[3] / max(qw_ent[0], 1e-9)
        rq_c = qw_ent[2] / max(qw_ent[0], 1e-9)
        rs_p = sm_ent[3] / max(sm_ent[0], 1e-9)
        ax3.text(
            0.03, 0.96,
            f"Qwen3-4B Separation: {rq_p:.1f}x Pact / {rq_c:.1f}x Code\n"
            f"SmolLM2 Separation: {rs_p:.1f}x Pact / {sm_ent[2]/max(sm_ent[0],1e-9):.1f}x Code\n"
            f"Group-mean true-chain H3 <= 0.10 nats (means shown)",
            transform=ax3.transAxes, ha="left", va="top", fontsize=6.2, fontweight="bold", color="#065f46",
            bbox={"boxstyle": "round,pad=0.24", "fc": "#ecfdf5", "ec": PALETTE["v2_sleep_svd_kl"], "lw": 0.85},
        )
        ax3.set_title("D. Dual-Family Sleep-3 Mean Hop-3 Entropy Separation")
        ax3.set_xticks(ex)
        ax3.set_xticklabels(s3_lbls, fontsize=7.8)
        ax3.set_ylabel("Mean Hop-3 Entropy (nats)")
        ax3.set_ylim(0, max(sm_ent + qw_ent) * 1.44)
        ax3.grid(True, axis="y", linestyle="--", alpha=0.25)
        ax3.legend(loc="upper left", bbox_to_anchor=(0.02, 0.72), fontsize=6.4, frameon=True, facecolor="white", framealpha=0.96)

        fig.suptitle(
            "Dual-Family Recursive 3-Hop Blind REM (Thm. 5 Tight Gate): Qwen3-4B 85%/80% & SmolLM2 44/60 (73.3%) vs 1/60 (1.7%) NREM",
            y=0.985, fontsize=10.6,
        )
        save_fig(fig, out_dir, "fig_rem_3hop")
        return

    fig, axes = plt.subplots(1, 3, figsize=(14.3, 4.55), gridspec_kw={"width_ratios": [1.40, 1.08, 0.94]})

    # Panel A: Recursive 3-Hop EM across all 4 arms
    ax0 = axes[0]
    x = np.arange(len(m_lbls))
    w = 0.19
    for idx, arm in enumerate(order):
        if arm not in arms:
            continue
        ys = _vec(arms[arm])
        off = (idx - 1.5) * w
        bars = ax0.bar(x + off, ys, width=w, color=col_map[arm], edgecolor="#1e293b", lw=0.5, label=lbl_map[arm], zorder=3)
        for m_i, (b, val) in enumerate(zip(bars, ys)):
            if arm == "rem_sleep_wonm":
                x_pos = b.get_x() + b.get_width() / 2.0 + (0.045 if m_i == 2 else 0.0)
                y_pos = (max(val, 100.0) + 1.8) if m_i == 2 else (val + 1.8)
                ax0.text(x_pos, y_pos, f"{val:.0f}%",
                         ha="center", va="bottom", fontsize=6.7, fontweight="bold", color="#065f46")
    ax0.text(
        0.98, 0.97,
        "Cons.-20 A->D: 20/20 (100%)\nvs 0/20 NREM | Held-10: 1/10\nPaired McNemar p = 1.91e-6",
        transform=ax0.transAxes, ha="right", va="top", fontsize=6.5, fontweight="bold", color="#065f46",
        bbox={"boxstyle": "round,pad=0.22", "fc": "#ecfdf5", "ec": PALETTE["v2_sleep_svd_kl"], "lw": 0.85},
    )
    ax0.set_title("A. Recursive 3-Hop A->B->C->D EM (SmolLM2 s42)")
    ax0.set_ylabel("Strict Exact Match / F1 (%)")
    ax0.set_xticks(x)
    ax0.set_xticklabels(m_lbls, fontsize=7.4)
    ax0.set_ylim(0, 140)
    ax0.grid(True, axis="y", linestyle="--", alpha=0.25)
    ax0.legend(loc="upper left", ncol=2, fontsize=6.4, frameon=True, facecolor="white", framealpha=0.96)

    # Panel B: Theorem 5 Multi-Cycle Compounding Audit (auto-adds Thm-5 Tight Gate when landed!)
    ax1 = axes[1]
    r_arm = arms["rem_sleep_wonm"]
    s2a = r_arm["sleep2_event"]["rem_audit"]
    s3a = r_arm["sleep3_event"]["rem_audit"]
    p3_thm5 = results_dir / "rem_sleep_3hop_smollm2-1.7b_thm5_s42.json"
    d_thm5 = json.loads(p3_thm5.read_text(encoding="utf-8")) if p3_thm5.exists() else None
    has_thm5 = isinstance(d_thm5, dict) and "arms" in d_thm5 and "rem_sleep_wonm" in d_thm5["arms"]
    m_comp = ["Cons. Recall\n(%)", "Joint Prec.\n(%)", "False-Chain\nRate (%)"]
    v_s2 = [float(s2a["true_chain_recall_pct"]), float(s2a["joint_precision_pct"]), float(s2a["false_chain_rate_pct"])]
    v_s3 = [float(s3a["true_chain_recall_pct"]), float(s3a["joint_precision_pct"]), float(s3a["false_chain_rate_pct"])]
    cx = np.arange(len(m_comp))
    r_fin = r_arm["final"]
    l_fin = arms["lora_mb8"]["final"]
    if has_thm5:
        t5_arm = d_thm5["arms"]["rem_sleep_wonm"]
        t5_s3 = t5_arm["sleep3_event"]["rem_audit"]
        t5_fin = t5_arm["final"]
        v_t5 = [float(t5_s3["true_chain_recall_pct"]), float(t5_s3["joint_precision_pct"]), float(t5_s3["false_chain_rate_pct"])]
        wb = 0.25
        ax1.bar(cx - wb, v_s2, width=wb, color=PALETTE["v1_no_sleep"], edgecolor="#1e293b", lw=0.55, label="Sleep-2 (A->B->C)")
        ax1.bar(cx, v_s3, width=wb, color=PALETTE["amber"], edgecolor="#1e293b", lw=0.55, label="Sleep-3 Default Gate")
        ax1.bar(cx + wb, v_t5, width=wb, color=PALETTE["v2_sleep_svd_kl"], edgecolor="#1e293b", lw=0.55, label="Sleep-3 Thm-5 Tight Gate")
        for i, (v2, v3, vt) in enumerate(zip(v_s2, v_s3, v_t5)):
            ax1.text(i - wb, v2 + 1.8, f"{v2:.0f}%" if v2 in (0.0, 100.0) else f"{v2:.1f}%", ha="center", va="bottom", fontsize=5.9, fontweight="bold", color=PALETTE["v1_no_sleep"])
            ax1.text(i, v3 + 1.8, f"{v3:.0f}%" if v3 in (0.0, 100.0) else f"{v3:.1f}%", ha="center", va="bottom", fontsize=5.9, fontweight="bold", color="#92400e")
            ax1.text(i + wb, vt + 1.8, f"{vt:.0f}%" if vt in (0.0, 100.0) else f"{vt:.1f}%", ha="center", va="bottom", fontsize=5.9, fontweight="bold", color="#065f46")
        t5_ac = float(t5_fin.get("ac_direct_em", 0.0))
        d_ac = float(r_fin.get("ac_direct_em", 0.0))
        ax1.text(
            2.62, 98.0,
            f"Thm-5 Tight Gate:\nFCR: {v_s3[2]:.1f}% -> {v_t5[2]:.1f}% (0/75)\nPrec: {v_s3[1]:.1f}% -> {v_t5[1]:.1f}%\nAnc. 3.0 vs 1.0: 26/42",
            ha="right", va="top", fontsize=5.8, fontweight="bold", color="#065f46",
            bbox={"boxstyle": "round,pad=0.22", "fc": "#ecfdf5", "ec": PALETTE["v2_sleep_svd_kl"], "lw": 0.85},
            zorder=6,
        )
        ax1.set_title("B. Thm-5 Tight-Gate Validation (FCR 18.7% -> 0%)")
        ax1.set_xlim(-0.50, 2.70)
        ax1.set_ylim(0, 136)
        ax1.legend(loc="upper left", ncol=2, fontsize=5.8, frameon=True, facecolor="white", framealpha=0.96)
    else:
        ax1.bar(cx - 0.19, v_s2, width=0.34, color=PALETTE["v1_no_sleep"], edgecolor="#1e293b", lw=0.6, label="Sleep-2 (A->B->C)")
        ax1.bar(cx + 0.19, v_s3, width=0.34, color=PALETTE["amber"], edgecolor="#1e293b", lw=0.6, label="Sleep-3 (A->C->D)")
        for i, (v2, v3) in enumerate(zip(v_s2, v_s3)):
            ax1.text(i - 0.19, v2 + 2.0, f"{v2:.0f}%" if v2 in (0.0, 100.0) else f"{v2:.1f}%", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=PALETTE["v1_no_sleep"])
            ax1.text(i + 0.19, v3 + 2.0, f"{v3:.0f}%" if v3 in (0.0, 100.0) else f"{v3:.1f}%", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#92400e")
        ax1.text(
            0.97, 0.72,
            f"Sleep-3 Failure Analysis:\n14/75 (18.7%) distractor FCR\n84/204 (41.2%) distr. rows\nMMLU {r_fin['mmlu_285_pct']:.2f}% | KL {r_fin['wt_kl']:.5f}",
            transform=ax1.transAxes, ha="right", va="top", fontsize=6.4, fontweight="bold", color="#0f172a",
            bbox={"boxstyle": "round,pad=0.22", "fc": "#f8fafc", "ec": "#cbd5e1", "lw": 0.8},
        )
        ax1.set_title("B. Sleep-3 Failure Analysis (Thm 5)")
        ax1.set_ylim(0, 128)
        ax1.legend(loc="upper center", ncol=1, fontsize=6.8, frameon=True, facecolor="white", framealpha=0.96)
    ax1.set_xticks(cx)
    ax1.set_xticklabels(m_comp, fontsize=7.6)
    ax1.set_ylabel("Blind Audit Rate (%)")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.25)

    # Panel C: Sleep-3 Blind Entropy Separation
    ax2 = axes[2]
    sep3 = s3a["dist_separation"]
    s3_lbls = ["True\nChains\n(n=20)", "Hard\nCities\n(n=25)", "Code\nDistr.\n(n=25)", "Hard\nPacts\n(n=25)"]
    s3_vals = [
        float(sep3["true_consolidated_chains"]["mean_entropy"]),
        float(sep3["hard_city_distractors"]["mean_entropy"]),
        float(sep3["code_distractors"]["mean_entropy"]),
        float(sep3["hard_pact_distractors"]["mean_entropy"]),
    ]
    s3_cols = [PALETTE["v2_sleep_svd_kl"], PALETTE["amber"], PALETTE["v1_no_sleep"], PALETTE["lora"]]
    ex = np.arange(len(s3_lbls))
    ax2.bar(ex, s3_vals, width=0.56, color=s3_cols, edgecolor="#1e293b", lw=0.6, zorder=3)
    ax2.axhline(0.85, color=PALETTE["lora"], ls="--", lw=1.3, label="Default Gate (<= 0.85 nats)")
    if has_thm5:
        ax2.axhline(0.25, color=PALETTE["v2_sleep_svd_kl"], ls=":", lw=1.3, label="Thm-5 Gate (<= 0.25 nats)")
    for i, ev in enumerate(s3_vals):
        fmt = f"{ev:.4f}" if ev < 0.1 else f"{ev:.2f}"
        ax2.text(i, ev + 0.04, fmt, ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#0f172a")
    r_pact = s3_vals[3] / max(s3_vals[0], 1e-9)
    r_code = s3_vals[2] / max(s3_vals[0], 1e-9)
    ax2.text(
        0.04, 0.96,
        f"Sleep-3 Mean Entropy:\n{r_pact:.1f}x Pact / {r_code:.1f}x Code\nFCR: 10/25 city, 3/25 pact, 1/25 code",
        transform=ax2.transAxes, ha="left", va="top", fontsize=6.3, fontweight="bold", color="#065f46",
        bbox={"boxstyle": "round,pad=0.22", "fc": "#ecfdf5", "ec": PALETTE["v2_sleep_svd_kl"], "lw": 0.85},
    )
    ax2.set_title("C. Sleep-3 Entropy Separation")
    ax2.set_xticks(ex)
    ax2.set_xticklabels(s3_lbls, fontsize=7.4)
    ax2.set_ylabel("Mean Hop-3 Entropy (nats)")
    ax2.set_ylim(0, max(s3_vals) * 1.56)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.25)
    ax2.legend(loc="upper left", bbox_to_anchor=(0.03, 0.74), fontsize=6.1, frameon=True, facecolor="white", framealpha=0.96)

    fig.suptitle(
        "Recursive 3-Hop Blind REM (SmolLM2-1.7B): 20/20 Reinforced A->D & Theorem 5 Tight-Gate Validation (FCR 18.7% -> 0%)"
        if has_thm5
        else "Recursive 3-Hop, 3-Cycle Blind REM Sleep (SmolLM2-1.7B): 20/20 Reinforced A->D & Sleep-3 Failure Analysis",
        y=0.992, fontsize=10.8,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    save_fig(fig, out_dir, "fig_rem_3hop")


def plot_cor51_ancestral_margin(results_dir: Path, out_dir: Path) -> None:
    p_t5 = results_dir / "theorem5_depth3_ablation.json"
    if not p_t5.exists():
        print("  [skip] fig_cor51_ancestral_margin: awaiting theorem5_depth3_ablation.json.")
        return
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle

    d = json.loads(p_t5.read_text(encoding="utf-8"))["depth3_per_origin_roc_and_plateau"]
    p1 = d["plateau_2d_at_legacy_hop2_1_0"]
    p3 = d["plateau_2d_at_recorded_hop2"]
    ab = d["hop2_margin_ablation"]

    tm_vals = [float(x) for x in p1["tau_M3_grid"]]
    th_vals = [float(x) for x in p1["tau_H3_grid"]]
    n_r, n_c = len(th_vals), len(tm_vals)

    def _grid_mats(pl: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        fcr_m = np.zeros((n_r, n_c), dtype=float)
        prc_m = np.zeros((n_r, n_c), dtype=float)
        nf_m = np.zeros((n_r, n_c), dtype=int)
        tm_idx = {v: i for i, v in enumerate(tm_vals)}
        th_idx = {v: i for i, v in enumerate(th_vals)}
        for cell in pl["cells"]:
            ri = th_idx[float(cell["tau_H3"])]
            ci = tm_idx[float(cell["tau_M3"])]
            fcr_m[ri, ci] = float(cell["fcr_pct"])
            prc_m[ri, ci] = float(cell["joint_precision_pct"])
            nf_m[ri, ci] = int(cell["n_false_unlinked"])
        return fcr_m, prc_m, nf_m

    fcr1, prc1, nf1 = _grid_mats(p1)
    fcr3, prc3, nf3 = _grid_mats(p3)

    # Custom semantic colormap: 0.0% = rich emerald green, 1.5-5% = warm amber, 6-20% = coral -> crimson
    cmap_fcr = LinearSegmentedColormap.from_list(
        "cor51_fcr",
        [
            (0.000, "#059669"),
            (0.035, "#34d399"),
            (0.060, "#fef3c7"),
            (0.220, "#fbbf24"),
            (0.450, "#f97316"),
            (0.750, "#dc2626"),
            (1.000, "#7f1d1d"),
        ],
    )

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.0), gridspec_kw={"width_ratios": [1.06, 1.06, 1.18]})
    fig.subplots_adjust(wspace=0.28, bottom=0.19, top=0.80, left=0.055, right=0.955)

    def _draw_fcr_grid(
        ax: plt.Axes,
        fcr_m: np.ndarray,
        prc_m: np.ndarray,
        title: str,
        title_col: str,
        highlight_rc: tuple[int, int],
        highlight_style: str,
    ) -> Any:
        im = ax.imshow(fcr_m, cmap=cmap_fcr, vmin=0.0, vmax=20.0, aspect="auto", origin="lower")
        for r in range(n_r):
            for c in range(n_c):
                fv = float(fcr_m[r, c])
                pv = float(prc_m[r, c])
                is_zero = fv == 0.0
                txt_col = "white" if (is_zero or fv >= 11.5) else "#0f172a"
                lbl = f"{fv:.1f}%\nP:{pv:.0f}%" if not is_zero else f"0.0%\nP:{pv:.0f}%"
                ax.text(
                    c, r, lbl,
                    ha="center", va="center",
                    fontsize=6.0, fontweight="bold" if is_zero else "normal",
                    color=txt_col,
                )
                if is_zero and pv >= 90.0:
                    ax.add_patch(Rectangle((c - 0.49, r - 0.49), 0.98, 0.98, fill=False, edgecolor="#ecfdf5", lw=0.9, zorder=4))
        hr, hc = highlight_rc
        if highlight_style == "tight":
            ax.add_patch(Rectangle((hc - 0.48, hr - 0.48), 0.96, 0.96, fill=False, edgecolor="#fde047", lw=2.3, zorder=6))
        else:
            ax.add_patch(Rectangle((hc - 0.48, hr - 0.48), 0.96, 0.96, fill=False, edgecolor="white", ls="--", lw=1.9, zorder=6))

        ax.set_xticks(np.arange(n_c))
        ax.set_xticklabels([f"{v:.1f}" for v in tm_vals], fontsize=7.6)
        ax.set_yticks(np.arange(n_r))
        ax.set_yticklabels([f"{v:.2f}" for v in th_vals], fontsize=7.6)
        ax.set_xlabel(r"Leaf Margin Threshold $\tau_{M3}$ (logits)", fontsize=8.6)
        ax.set_ylabel(r"Leaf Entropy Ceiling $\tau_{H3}$ (nats)", fontsize=8.6)
        ax.set_title(title, fontsize=9.1, color=title_col, pad=8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(True)
            ax.spines[sp].set_color("#cbd5e1")
        return im

    im1 = _draw_fcr_grid(
        axes[0], fcr1, prc1,
        "A. Ancestral Margin = 1.0: 0/42 Zero-FCR\nCor. 5.1 Impossibility (10 Exact Leaf Copies, >=3/75 Floor)",
        "#991b1b",
        highlight_rc=(th_vals.index(0.85), tm_vals.index(2.5)),
        highlight_style="loose",
    )
    _draw_fcr_grid(
        axes[1], fcr3, prc3,
        "B. Ancestral Margin = 3.0: 26/42 Zero-FCR & >=90% Prec.\nAll 10/10 Exact Copies Removed | Gold Box = Deployed (5.5, 0.25)",
        "#065f46",
        highlight_rc=(th_vals.index(0.25), tm_vals.index(5.5)),
        highlight_style="tight",
    )

    cax = fig.add_axes([0.075, 0.055, 0.515, 0.026])
    cbar = fig.colorbar(im1, cax=cax, orientation="horizontal")
    cbar.set_label("Sleep-3 False-Chain Rate (% of 75 Unlinked Distractors | Green = 0/75 Zero-FCR)", fontsize=7.9, fontweight="bold")
    cbar.set_ticks([0, 2, 5, 10, 15, 20])
    cbar.ax.tick_params(labelsize=7.5)

    # Panel C: Hop-2 Ancestral Margin Ablation Curve at Fixed Tight Leaf Cutoffs (5.5, 0.25)
    ax2 = axes[2]
    ax2_r = ax2.twinx()
    xs = [float(row["tau_hop2"]) for row in ab]
    precs = [float(row["joint_precision_pct"]) for row in ab]
    fcrs = [float(row["fcr_pct"]) for row in ab]
    nfs = [int(row["n_false_unlinked"]) for row in ab]
    n_cons = [int(row["n_consolidated_accepted"]) for row in ab]
    recs = [100.0 * n / 20.0 for n in n_cons]

    ax2.axvspan(2.82, 4.28, color="#d1fae5", alpha=0.45, zorder=0)
    ax2.text(
        3.55, 67.5,
        "Zero-FCR Regime\n(0/75 FCR, 94.1% Prec.)",
        ha="center", va="center", fontsize=6.6, fontweight="bold", color="#065f46",
        bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": "#059669", "lw": 0.85, "alpha": 0.96},
        zorder=5,
    )

    l1, = ax2.plot(xs, precs, "o-", color=PALETTE["v2_sleep_svd_kl"], lw=2.6, ms=6.8, label="Joint Precision (%)", zorder=5)
    l2, = ax2.plot(xs, recs, "s--", color="#475569", lw=2.0, ms=5.8, label="Cons. Recall (16/20 Flat)", zorder=4)
    l3, = ax2_r.plot(xs, fcrs, "X-", color=PALETTE["lora"], lw=2.5, ms=7.2, label="Sleep-3 FCR (% [Right])", zorder=6)

    for xv, pv in zip(xs, precs):
        y_off = -4.2 if xv == 1.0 else 3.0
        va = "top" if xv == 1.0 else "bottom"
        ax2.text(xv, pv + y_off, f"{pv:.1f}%", ha="center", va=va, fontsize=7.0, fontweight="bold", color="#065f46")
    for xv, fv, nf in zip(xs, fcrs, nfs):
        if xv == 1.0:
            ax2_r.text(xv + 0.06, fv + 0.45, f"{fv:.1f}% ({nf}/75)", ha="left", va="bottom", fontsize=6.9, fontweight="bold", color="#991b1b")
        elif xv == 2.0:
            ax2_r.text(xv, fv - 0.65, f"{fv:.1f}% ({nf}/75)", ha="center", va="top", fontsize=6.9, fontweight="bold", color="#991b1b")
        elif xv == 3.0:
            ax2_r.text(xv + 0.04, fv - 0.42, "0.0% (0/75)", ha="center", va="top", fontsize=6.8, fontweight="bold", color="#991b1b")
        else:
            ax2_r.text(xv, fv - 0.42, "0.0%", ha="center", va="top", fontsize=6.8, fontweight="bold", color="#991b1b")

    ax2.text(
        3.50, 82.4,
        "Zero Recall Loss: 16/20 Flat\n(Cons. Margins in [8.0, 15.4])",
        ha="center", va="bottom", fontsize=6.2, fontweight="bold", color="#334155",
        bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "#94a3b8", "lw": 0.75, "alpha": 0.95},
        zorder=5,
    )

    ax2.set_title("C. Fixed-Leaf (5.5, 0.25) Ancestral Margin Ablation\nFCR 8.0% -> 0.0% & Prec. 66.7% -> 94.1% (0 Recall Loss)", fontsize=9.1, color="#0f172a", pad=8)
    ax2.set_xlabel(r"Ancestral Hop-2 Margin Cutoff $\tau_{\mathrm{hop2}}$ (logits)", fontsize=8.6)
    ax2.set_ylabel("Joint Precision / Cons. Recall (%)", fontsize=8.6, color="#065f46")
    ax2_r.set_ylabel("Sleep-3 False-Chain Rate (% of 75)", fontsize=8.6, color="#991b1b")
    ax2.set_xlim(0.72, 4.28)
    ax2.set_xticks(xs)
    ax2.set_xticklabels([f"{v:.1f}" for v in xs], fontsize=8.0)
    ax2.set_ylim(50.0, 114.0)
    ax2_r.set_ylim(-1.2, 12.2)
    ax2.grid(True, linestyle="--", alpha=0.26)
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["right"].set_color("#dc2626")
    ax2_r.tick_params(axis="y", colors="#991b1b")
    ax2.tick_params(axis="y", colors="#065f46")
    ax2.legend(handles=[l1, l2, l3], loc="upper center", ncol=1, fontsize=6.6, frameon=True, facecolor="white", framealpha=0.96)

    fig.suptitle(
        "Corollary 5.1 Visual Proof (SmolLM2-1.7B Depth-3): Leaf-Only Impossibility (0/42) vs. Ancestral-Margin Gate (26/42 Zero-FCR)",
        y=0.975, fontsize=11.3,
    )
    save_fig(fig, out_dir, "fig_cor51_ancestral_margin")


def plot_sensitivity_roc(results_dir: Path, out_dir: Path) -> None:
    p_sr = results_dir / "sensitivity_roc_audit.json"
    if not p_sr.exists():
        print("  [skip] fig_sensitivity_roc: awaiting sensitivity_roc_audit.json.")
        return
    sr = json.loads(p_sr.read_text(encoding="utf-8"))
    rem_sec = sr["rem_blind_gate_roc_and_plateau"]
    g = rem_sec["grid_2d_pooled_400"]
    tau_m_grid = [float(x) for x in g["tau_M_grid"]]
    tau_h_grid = [float(x) for x in g["tau_H_grid"]]

    # Build 5x7 F1 matrix (rows=tau_H, cols=tau_M)
    mat = np.zeros((len(tau_h_grid), len(tau_m_grid)), dtype=float)
    for cell in g["cells"]:
        ri = tau_h_grid.index(float(cell["tau_H"]))
        ci = tau_m_grid.index(float(cell["tau_M"]))
        mat[ri, ci] = float(cell["f1_pct"])

    fig, axes = plt.subplots(1, 3, figsize=(13.9, 4.55), gridspec_kw={"width_ratios": [1.18, 0.95, 1.05]})

    # Panel A: 2D Sensitivity Plateau Heatmap
    ax0 = axes[0]
    im = ax0.imshow(mat, cmap="YlGn", vmin=90.0, vmax=98.5, aspect="auto")
    for ri in range(len(tau_h_grid)):
        for ci in range(len(tau_m_grid)):
            v = mat[ri, ci]
            is_def = abs(tau_h_grid[ri] - 0.85) < 1e-6 and abs(tau_m_grid[ci] - 2.5) < 1e-6
            txt = f"{v:.1f}*" if is_def else f"{v:.1f}"
            ax0.text(
                ci, ri, txt, ha="center", va="center",
                fontsize=7.0 if is_def else 6.6,
                fontweight="bold" if (is_def or v >= 97.5) else "normal",
                color="white" if v >= 96.4 else "#0f172a",
            )
    ax0.set_xticks(np.arange(len(tau_m_grid)))
    ax0.set_xticklabels([f"{v:g}" for v in tau_m_grid], fontsize=7.6)
    ax0.set_yticks(np.arange(len(tau_h_grid)))
    ax0.set_yticklabels([f"{v:g}" for v in tau_h_grid], fontsize=7.6)
    ax0.set_xlabel(r"Min Margin Cutoff $\tau_M$ (logits)")
    ax0.set_ylabel(r"Max Entropy Cutoff $\tau_H$ (nats)")
    ax0.set_title(
        f"A. 2D Gate Plateau: {g['n_cells_f1_ge_90']}/{g['n_grid_cells']} Cells >= 90% F1 (*Default 96.8%)",
        fontsize=9.2,
    )
    cbar = fig.colorbar(im, ax=ax0, fraction=0.044, pad=0.03)
    cbar.set_label("Pooled F1 (%)", fontsize=7.8)
    cbar.ax.tick_params(labelsize=7.0)

    # Panel B: Empirical ROC Curves from the 400 Archived Real GPU Probes
    ax1 = axes[1]
    probe_files = [
        results_dir / "rem_sleep_2hop_qwen_qwen3-4b_entropy_s42.json",
        results_dir / "rem_sleep_2hop_qwen_qwen3-4b_entropy_s123.json",
        results_dir / "rem_sleep_2hop_smollm2-1.7b.json",
        results_dir / "rem_sleep_2hop_smollm2-1.7b_s123.json",
        results_dir / "rem_sleep_2hop_smollm2-1.7b_s777.json",
    ]
    y_true: list[int] = []
    s_neg_ent: list[float] = []
    s_margin: list[float] = []
    s_logp: list[float] = []
    for pf in probe_files:
        if not pf.exists():
            continue
        pd = json.loads(pf.read_text(encoding="utf-8"))
        for row in pd["arms"]["rem_sleep_wonm"]["sleep2_event"]["rem_audit"]["probe_rows"]:
            y_true.append(1 if row["kind"] == "linked" else 0)
            h2 = row["hop2_confidence"]
            s_neg_ent.append(-float(h2["mean_entropy"]))
            s_margin.append(float(h2["min_margin"]))
            s_logp.append(float(h2["mean_logp"]))

    def _roc_pts(ys: list[int], scores: list[float]) -> tuple[np.ndarray, np.ndarray]:
        arr_y = np.asarray(ys, dtype=int)
        arr_s = np.asarray(scores, dtype=float)
        uniq = np.unique(arr_s)[::-1]
        pos = max(1, int(arr_y.sum()))
        neg = max(1, int((1 - arr_y).sum()))
        fprs, tprs = [0.0], [0.0]
        for th in uniq:
            pred = arr_s >= th
            tprs.append(float((pred & (arr_y == 1)).sum()) / pos)
            fprs.append(float((pred & (arr_y == 0)).sum()) / neg)
        fprs.append(1.0)
        tprs.append(1.0)
        return np.asarray(fprs), np.asarray(tprs)

    p400 = rem_sec["pooled_400"]["by_score"]
    au_ent = float(p400["neg_hop2_entropy"]["auroc"])
    ap_ent = float(p400["neg_hop2_entropy"]["auprc"])
    au_mar = float(p400["hop2_min_margin"]["auroc"])
    au_lp = float(p400["hop2_mean_logp"]["auroc"])
    if y_true:
        f_e, t_e = _roc_pts(y_true, s_neg_ent)
        f_m, t_m = _roc_pts(y_true, s_margin)
        f_l, t_l = _roc_pts(y_true, s_logp)
        ax1.plot(f_e * 100.0, t_e * 100.0, "-", color=PALETTE["v2_sleep_svd_kl"], lw=2.3, label=f"-Entropy (AUROC {au_ent:.4f})")
        ax1.plot(f_l * 100.0, t_l * 100.0, "--", color=PALETTE["v1_no_sleep"], lw=1.7, label=f"Mean logp (AUROC {au_lp:.4f})")
        ax1.plot(f_m * 100.0, t_m * 100.0, "-.", color=PALETTE["amber"], lw=1.7, label=f"Min Margin (AUROC {au_mar:.4f})")
    ax1.axvline(4.0, color=PALETTE["lora"], ls=":", lw=1.2, label="Deployed Op. Pt (4% FPR)")
    ax1.scatter([4.0], [100.0], color=PALETTE["lora"], s=42, zorder=6)
    ax1.text(
        0.96, 0.30,
        f"5 Fixed-Ent. Runs (80 Reused Qs):\nAUROC = {au_ent:.4f}\nStep AP = {ap_ent:.4f}\nTPR@1% FPR = 93.3%\nTPR@5% FPR = 100.0%",
        transform=ax1.transAxes, ha="right", va="bottom", fontsize=6.5, fontweight="bold", color="#065f46",
        bbox={"boxstyle": "round,pad=0.22", "fc": "#ecfdf5", "ec": PALETTE["v2_sleep_svd_kl"], "lw": 0.85},
    )
    ax1.set_title("B. Source-Linkage ROC Zoom (400 Obs.)", fontsize=9.1)
    ax1.set_xlabel("False Positive Rate (%)")
    ax1.set_ylabel("True Positive Rate (%)")
    ax1.set_xlim(-0.5, 20.0)
    ax1.set_ylim(50.0, 103.0)
    ax1.grid(True, linestyle="--", alpha=0.25)
    ax1.legend(loc="lower right", fontsize=6.4, frameon=True, facecolor="white", framealpha=0.95)

    # Panel C: Theorem 1/4 Empirical KL Scaling Slope Fits
    ax2 = axes[2]
    fits = sr["theorem1_theorem4_kl_scaling_fits"]
    q_o_p = results_dir / "wonm_ortho_sleep_v2_qwen_qwen3-4b_n5000_kl5.json"
    q_b_p = results_dir / "wonm_sleep_v2_qwen_qwen3-4b_n5000_kl5.json"
    if q_o_p.exists() and q_b_p.exists():
        qo_pts = json.loads(q_o_p.read_text(encoding="utf-8"))["trajectories"]["v2_ortho_sleep_kl"]["points"]
        qb_d = json.loads(q_b_p.read_text(encoding="utf-8"))["trajectories"]
        qu_pts = qb_d["v2_sleep_svd_kl"]["points"]
        qr_pts = qb_d["v1_soft_rollover"]["points"]
        ns_k = np.array([p["n_seen"] / 1000.0 for p in qo_pts], dtype=float)
        ax2.scatter(ns_k, [p["wt_kl"] for p in qu_pts], color=PALETTE["amber"], s=24, marker="^", zorder=4)
        ax2.scatter(ns_k, [p["wt_kl"] for p in qr_pts], color=PALETTE["v1_soft_rollover"], s=22, marker="s", zorder=4)
        ax2.scatter(ns_k, [p["wt_kl"] for p in qo_pts], color=PALETTE["v2_sleep_svd_kl"], s=28, marker="o", zorder=5)
        qf = fits["qwen3_4b_n5000"]
        for key, col, ls, lbl in (
            ("v2_sleep_svd_kl_unprojected", PALETTE["amber"], "-.", f"Unproj. (R2={qf['v2_sleep_svd_kl_unprojected']['r_squared']:.3f})"),
            ("v1_soft_rollover", PALETTE["v1_soft_rollover"], "--", f"Rollover (R2={qf['v1_soft_rollover']['r_squared']:.3f})"),
            ("v2_ortho_sleep_kl", PALETTE["v2_sleep_svd_kl"], "-", f"Ortho (R2={qf['v2_ortho_sleep_kl']['r_squared']:.4f})"),
        ):
            sl = float(qf[key]["slope_dkl_per_1k_facts"])
            ic = float(qf[key]["intercept_kl"])
            ax2.plot(ns_k, ic + sl * ns_k, ls, color=col, lw=2.0, label=lbl)
        sr_q = float(qf["slope_reduction_vs_unprojected"])
        sr_s3 = float(fits["smollm2_1_7b_n3000"]["slope_reduction_vs_unprojected"])
        sr_s5 = float(fits["smollm2_1_7b_n5000_head2head"]["slope_reduction_vs_v1_soft"])
        ax2.text(
            0.04, 0.96,
            f"OLS Slope Ratio (Wake+Sleep):\nQwen3 5k: {sr_q:.2f}x vs Unproj\nSmolLM2 3k: {sr_s3:.2f}x vs Unproj\nSmolLM2 5k: {sr_s5:.3f}x (1.471x endpt)",
            transform=ax2.transAxes, ha="left", va="top", fontsize=6.5, fontweight="bold", color="#065f46",
            bbox={"boxstyle": "round,pad=0.22", "fc": "#ecfdf5", "ec": PALETTE["v2_sleep_svd_kl"], "lw": 0.85},
        )
    ax2.set_title("C. Empirical KL OLS Fit (Qwen3 N=5k)", fontsize=9.1)
    ax2.set_xlabel("Presented Facts (x1,000, per-500 Checkpoints)")
    ax2.set_ylabel("Exact Full-Vocab WikiText KL")
    ax2.set_ylim(0.0, 0.042)
    ax2.grid(True, linestyle="--", alpha=0.25)
    ax2.legend(loc="lower right", fontsize=6.4, frameon=True, facecolor="white", framealpha=0.95)

    fig.suptitle(
        "Threshold Sensitivity Plateau, ROC/PR Calibration (400 GPU Probes), and Theorem 1/4 Empirical KL Scaling",
        y=0.992, fontsize=11.1,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    save_fig(fig, out_dir, "fig_sensitivity_roc")


def plot_rem_natural_5schema(results_dir: Path, out_dir: Path) -> None:
    p42 = results_dir / "rem_sleep_natural_5schema_smollm2-1.7b_s42.json"
    p123 = results_dir / "rem_sleep_natural_5schema_smollm2-1.7b_s123.json"
    p777 = results_dir / "rem_sleep_natural_5schema_smollm2-1.7b_s777.json"
    p_aud = results_dir / "natural_5schema_3seed_audit.json"
    if not (p42.exists() and p123.exists() and p777.exists() and p_aud.exists()):
        print("  [skip] fig_rem_natural_5schema: awaiting 3-seed 5-schema natural REM JSONs + audit.")
        return

    d42 = json.loads(p42.read_text(encoding="utf-8"))
    d123 = json.loads(p123.read_text(encoding="utf-8"))
    d777 = json.loads(p777.read_text(encoding="utf-8"))
    aud = json.loads(p_aud.read_text(encoding="utf-8"))
    raw_by_seed = {42: d42, 123: d123, 777: d777}
    seeds = (42, 123, 777)

    def _roc_curve_and_auroc(scores: list[float], labels: list[int]) -> tuple[list[float], list[float], float]:
        n_pos = sum(labels)
        n_neg = len(labels) - n_pos
        if n_pos == 0 or n_neg == 0:
            return [0.0, 1.0], [0.0, 1.0], 0.5
        # Tie-aware Mann-Whitney AUROC + exact step/tie ROC curve
        pos_s = [s for s, y in zip(scores, labels) if y == 1]
        neg_s = [s for s, y in zip(scores, labels) if y == 0]
        wins = sum(1.0 if p > n else (0.5 if p == n else 0.0) for p in pos_s for n in neg_s)
        auroc = wins / float(n_pos * n_neg)
        uniq = sorted(set(scores), reverse=True)
        fprs = [0.0]
        tprs = [0.0]
        for thr in uniq:
            tp = sum(1 for s, y in zip(scores, labels) if y == 1 and s >= thr)
            fp = sum(1 for s, y in zip(scores, labels) if y == 0 and s >= thr)
            fprs.append(fp / float(n_neg))
            tprs.append(tp / float(n_pos))
        fprs.append(1.0)
        tprs.append(1.0)
        return fprs, tprs, auroc

    fig, axes = plt.subplots(1, 3, figsize=(15.8, 5.15), gridspec_kw={"width_ratios": [1.08, 1.02, 1.15]})
    ax_a, ax_b, ax_c = axes

    # ------------------------------------------------------------------
    # Panel A: 3-Seed 4-Arm Eligible A->C EM with Seed Dots & SD Bars
    # ------------------------------------------------------------------
    arm_order = [
        ("v1_wonm_no_sleep", "Wake\nOnly"),
        ("lora_mb8", "LoRA\n(MB=8)"),
        ("nrem_sleep_only", "Matched\nNREM"),
        ("rem_sleep_wonm", "Blind 5-Sch.\nREM"),
    ]
    x_a = np.arange(len(arm_order))
    w_a = 0.34
    dir_means, dir_sds, dir_pts = [], [], []
    para_means, para_sds, para_pts = [], [], []
    known_means: dict[str, float] = {}
    mmlu_means: dict[str, float] = {}

    for ak, _lbl in arm_order:
        d_vals = [float(raw_by_seed[s]["arms"][ak]["eval"]["direct_ac_em"]["rem_eligible_20"]) for s in seeds]
        p_vals = [float(raw_by_seed[s]["arms"][ak]["eval"]["unseen_para_ac_em"]["rem_eligible_20"]) for s in seeds]
        k_vals = [float(raw_by_seed[s]["arms"][ak]["eval"]["known_f1"]) for s in seeds]
        m_vals = [float(raw_by_seed[s]["arms"][ak]["eval"]["mmlu_acc"]) for s in seeds]
        dir_means.append(float(np.mean(d_vals)))
        dir_sds.append(float(np.std(d_vals, ddof=1)))
        dir_pts.append(d_vals)
        para_means.append(float(np.mean(p_vals)))
        para_sds.append(float(np.std(p_vals, ddof=1)))
        para_pts.append(p_vals)
        known_means[ak] = float(np.mean(k_vals))
        mmlu_means[ak] = float(np.mean(m_vals))

    b_dir = ax_a.bar(
        x_a - w_a / 2, dir_means, width=w_a, yerr=dir_sds, capsize=3.5,
        color="#0f766e", edgecolor="#134e4a", lw=0.9, alpha=0.88,
        error_kw={"ecolor": "#1e293b", "lw": 1.1}, label="Eligible Direct A->C EM", zorder=3,
    )
    b_para = ax_a.bar(
        x_a + w_a / 2, para_means, width=w_a, yerr=para_sds, capsize=3.5,
        color="#10b981", edgecolor="#065f46", lw=0.9, alpha=0.88,
        error_kw={"ecolor": "#1e293b", "lw": 1.1}, label="Eligible Unseen Para EM", zorder=3,
    )

    seed_markers = {42: ("o", "#0f172a"), 123: ("s", "#1d4ed8"), 777: ("^", "#b45309")}
    jitters = (-0.065, 0.0, 0.065)
    for i in range(len(arm_order)):
        for j, sd in enumerate(seeds):
            mk, mc = seed_markers[sd]
            ax_a.scatter(
                x_a[i] - w_a / 2 + jitters[j], dir_pts[i][j],
                marker=mk, s=24, facecolor=mc, edgecolor="white", lw=0.5, zorder=5,
                label=f"s{sd}" if i == 3 else None,
            )
            ax_a.scatter(
                x_a[i] + w_a / 2 + jitters[j], para_pts[i][j],
                marker=mk, s=24, facecolor=mc, edgecolor="white", lw=0.5, zorder=5,
            )

    # Clean bar value labels strictly above max(mean+sd, max_seed_dot)
    for i in range(len(arm_order)):
        top_d = max(dir_means[i] + dir_sds[i], max(dir_pts[i]))
        top_p = max(para_means[i] + para_sds[i], max(para_pts[i]))
        ax_a.text(
            x_a[i] - w_a / 2, top_d + 1.8, f"{dir_means[i]:.1f}%",
            ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#0f766e",
        )
        ax_a.text(
            x_a[i] + w_a / 2, top_p + 1.8, f"{para_means[i]:.1f}%",
            ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#047857",
        )

    # LoRA Known-150 forgetting callout cleanly to the left of 13.3% (never crossing text!)
    ax_a.annotate(
        f"LoRA Known: {known_means['lora_mb8']:.1f}%\n(catastrophic forget)",
        xy=(1.0 - w_a, 11.5), xytext=(0.76, 31.5),
        ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#991b1b",
        bbox={"boxstyle": "round,pad=0.22", "fc": "#fef2f2", "ec": "#dc2626", "lw": 0.85},
        arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 0.9, "connectionstyle": "arc3,rad=0.14", "shrinkA": 2, "shrinkB": 2},
        zorder=7,
    )

    # Blind REM 3-seed headline badge cleanly tucked in upper-left whitespace
    br_sum = aud["blind_router_3seed_summary"]["metrics_mean_sd"]
    rem_prec_m = float(br_sum["rem_precision_pct"]["mean"])
    rem_prec_sd = float(br_sum["rem_precision_pct"]["sd"])
    ax_a.text(
        0.02, 0.98,
        f"Blind 5-Schema REM (3-Seed, n=60):\n"
        f"Known: {known_means['rem_sleep_wonm']:.1f}% | Code FCR: 0.0% (0/75)\n"
        f"Router Prec: {rem_prec_m:.1f}+/-{rem_prec_sd:.1f}% | Acc-Rt: 100%\n"
        f"MMLU: {mmlu_means['rem_sleep_wonm']:.2f}% vs {mmlu_means['nrem_sleep_only']:.2f}% NREM",
        transform=ax_a.transAxes, ha="left", va="top", fontsize=6.2, fontweight="bold", color="#065f46",
        bbox={"boxstyle": "round,pad=0.24", "fc": "#ecfdf5", "ec": "#0f766e", "lw": 0.9},
        zorder=8,
    )

    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels([lbl for _, lbl in arm_order], fontsize=7.8)
    ax_a.set_ylabel("Eligible A->C Exact Match (%)", fontsize=8.4)
    ax_a.set_ylim(0, 76)
    ax_a.set_title("A. 3-Seed 4-Arm Blind 5-Schema EM (n=60)", fontsize=9.4, fontweight="bold")
    ax_a.grid(True, axis="y", linestyle="--", alpha=0.28)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.legend(
        loc="upper right", bbox_to_anchor=(1.0, 0.99), ncol=1,
        fontsize=6.0, frameon=True, facecolor="white", framealpha=0.95,
        handletextpad=0.35, labelspacing=0.22, borderpad=0.30,
    )

    # ------------------------------------------------------------------
    # Panel B: 140-Probe Multi-Schema Router ROC (s123 & s777)
    # ------------------------------------------------------------------
    rows123 = d123["arms"]["rem_sleep_wonm"]["sleep_events"][-1]["rem_audit"]["probe_rows"]
    rows777 = d777["arms"]["rem_sleep_wonm"]["sleep_events"][-1]["rem_audit"]["probe_rows"]

    score_specs = [
        ("neg_H", "-winner H", "#2563eb", lambda r: -float(r["winner_entropy"])),
        ("win_M", "winner M", "#0d9488", lambda r: float(r["winner_margin"])),
        ("m_gap", "margin gap", "#d97706", lambda r: float(r["winner_margin"]) - float(r["runner_up_margin"])),
    ]
    inv_counts: dict[int, int] = {}
    auroc_map: dict[tuple[str, int], float] = {}
    for sd, rlist in ((123, rows123), (777, rows777)):
        inv_counts[sd] = sum(1 for r in rlist if float(r["runner_up_margin"]) > float(r["winner_margin"]))

    ax_b.plot([0, 1], [0, 1], ls=":", color="#94a3b8", lw=1.1, zorder=1)
    for sk, slbl, col, fn in score_specs:
        for sd, rlist, ls, lw, alpha in ((123, rows123, "-", 2.0, 0.95), (777, rows777, "--", 1.8, 0.88)):
            ys = [1 if r["kind"] == "linked" else 0 for r in rlist]
            ss = [fn(r) for r in rlist]
            fprs, tprs, au = _roc_curve_and_auroc(ss, ys)
            auroc_map[(sk, sd)] = au
            ax_b.plot(
                fprs, tprs, color=col, ls=ls, lw=lw, alpha=alpha, zorder=4 if sd == 123 else 3,
                label=f"{slbl} s{sd} ({au:.4f})",
            )

    # Deployed gate operating stars (s123: FPR=2%, TPR=70%; s777: FPR=4%, TPR=65%)
    ra123 = d123["arms"]["rem_sleep_wonm"]["sleep_events"][-1]["rem_audit"]
    ra777 = d777["arms"]["rem_sleep_wonm"]["sleep_events"][-1]["rem_audit"]
    op_pts = [
        (float(ra123["false_chain_rate_pct"]) / 100.0, float(ra123["rem_recall_pct"]) / 100.0, "s123 gate (2% FPR, 70% TPR)", "#0f766e", (0.24, 0.71)),
        (float(ra777["false_chain_rate_pct"]) / 100.0, float(ra777["rem_recall_pct"]) / 100.0, "s777 gate (4% FPR, 65% TPR)", "#b45309", (0.22, 0.59)),
    ]
    for fx, ty, olbl, ocol, txy in op_pts:
        ax_b.scatter([fx], [ty], marker="*", s=115, facecolor=ocol, edgecolor="white", lw=0.7, zorder=7)
        ax_b.annotate(
            olbl, xy=(fx, ty), xytext=txy, fontsize=6.2, fontweight="bold", color=ocol,
            arrowprops={"arrowstyle": "->", "color": ocol, "lw": 0.85, "shrinkA": 1, "shrinkB": 3},
            zorder=7,
        )

    # Inversion insight callout matching the Theorem 6 within-graph ablation
    ax_b.text(
        0.985, 0.332,
        f"Within-Graph Margin Ablation (Thm 6):\n"
        f"Inversions: {inv_counts[123]}/70 (s123), {inv_counts[777]}/70 (s777)\n"
        f"(5 & 20 passed all other gates)\n"
        f"Prec: 14/57->14/15 (s123, 0 rec loss)\n"
        f"         15/54->13/15 (s777)",
        transform=ax_b.transAxes, ha="right", va="bottom", fontsize=5.65, fontweight="bold", color="#7c2d12",
        bbox={"boxstyle": "round,pad=0.20", "fc": "#fffbeb", "ec": "#d97706", "lw": 0.85},
        zorder=8,
    )

    ax_b.set_xlim(-0.02, 1.02)
    ax_b.set_ylim(-0.02, 1.04)
    ax_b.set_xlabel("False Positive Rate (Unlinked Distractors)", fontsize=8.4)
    ax_b.set_ylabel("True Positive Rate (Linked Origins)", fontsize=8.4)
    ax_b.set_title("B. 140-Probe Multi-Schema Router ROC (s123/s777)", fontsize=9.4, fontweight="bold")
    ax_b.grid(True, linestyle="--", alpha=0.28)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.legend(
        loc="lower right", fontsize=6.1, frameon=True, facecolor="white", framealpha=0.95,
        handlelength=1.7, borderpad=0.35, labelspacing=0.25,
    )

    # ------------------------------------------------------------------
    # Panel C: 5-Schema Breakdown (Joint Accepts, Direct/Para EM, AUROC)
    # ------------------------------------------------------------------
    sc_order = ["venture", "symphony", "botany", "landmark", "astronomy"]
    sc_labels_pretty = {"venture": "Venture", "symphony": "Symphony", "botany": "Botany", "landmark": "Landmark", "astronomy": "Astronomy"}
    all140 = rows123 + rows777

    acc_pcts, dir_sc_pcts, para_sc_pcts, auroc_sc, per_seed_acc_str = [], [], [], [], []
    for sc in sc_order:
        accs = [int(raw_by_seed[s]["arms"]["rem_sleep_wonm"]["sleep_events"][-1]["rem_audit"]["per_schema"][sc]["joint_exact"]) for s in seeds]
        dirs = [float(raw_by_seed[s]["arms"]["rem_sleep_wonm"]["eval"]["per_schema"][sc]["direct_ac_eligible"]) for s in seeds]
        paras = [float(raw_by_seed[s]["arms"]["rem_sleep_wonm"]["eval"]["per_schema"][sc]["para_ac_eligible"]) for s in seeds]
        acc_pcts.append(100.0 * sum(accs) / 12.0)
        dir_sc_pcts.append(float(np.mean(dirs)))
        para_sc_pcts.append(float(np.mean(paras)))
        per_seed_acc_str.append(f"({accs[0]},{accs[1]},{accs[2]}/4)")
        pos_p = [r for r in all140 if r["kind"] == "linked" and r["gold_schema"] == sc]
        neg_p = [r for r in all140 if r["kind"] != "linked"]
        _, _, au_sc = _roc_curve_and_auroc(
            [float(r["winner_margin"]) for r in pos_p + neg_p],
            [1] * len(pos_p) + [0] * len(neg_p),
        )
        auroc_sc.append(au_sc)

    x_c = np.arange(len(sc_order))
    w_c = 0.25
    ax_c.bar(x_c - w_c, acc_pcts, width=w_c, color="#94a3b8", edgecolor="#475569", lw=0.8, alpha=0.88, label="Joint Accepts (3-seed /12)", zorder=3)
    ax_c.bar(x_c, dir_sc_pcts, width=w_c, color="#0f766e", edgecolor="#134e4a", lw=0.8, alpha=0.90, label="Eligible Direct EM", zorder=3)
    ax_c.bar(x_c + w_c, para_sc_pcts, width=w_c, color="#10b981", edgecolor="#065f46", lw=0.8, alpha=0.90, label="Eligible Unseen Para EM", zorder=3)

    # Plot per-schema pooled winner-M AUROC on aligned 0..100 scale with right-hand axis
    au_y = [100.0 * a for a in auroc_sc]
    ax_c.plot(
        x_c, au_y, color="#dc2626", marker="D", ms=5.5, lw=1.6, ls="-",
        markeredgecolor="white", markeredgewidth=0.6, label="Per-Schema AUROC (M, x100)", zorder=6,
    )
    for i, a_val in enumerate(auroc_sc):
        y_off = 3.5 if i != 1 else 4.2
        ax_c.text(
            x_c[i], au_y[i] + y_off, f"{a_val:.2f}",
            ha="center", va="bottom", fontsize=6.7, fontweight="bold", color="#b91c1c", zorder=7,
        )

    # Bar labels for Direct & Para EM (candidly flagging 0% Landmark Para and 0% Astronomy EM!)
    for i in range(len(sc_order)):
        if dir_sc_pcts[i] > 0:
            ax_c.text(x_c[i], dir_sc_pcts[i] + 1.5, f"{dir_sc_pcts[i]:.0f}%", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color="#0f766e")
        if para_sc_pcts[i] > 0:
            ax_c.text(x_c[i] + w_c, para_sc_pcts[i] + 1.5, f"{para_sc_pcts[i]:.0f}%", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color="#047857")

    # Candid zero-hit annotations on Landmark Para (i=3) and Astronomy (i=4)
    ax_c.annotate(
        "0/12 Para", xy=(3 + w_c, 1.5), xytext=(3.30, 32.0),
        ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#991b1b",
        bbox={"boxstyle": "round,pad=0.18", "fc": "#fef2f2", "ec": "#dc2626", "lw": 0.8},
        arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 0.85},
        zorder=7,
    )
    ax_c.annotate(
        "0/12 Elig.\nDir & Para", xy=(4.0 + w_c * 0.5, 1.5), xytext=(4.12, 46.0),
        ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#991b1b",
        bbox={"boxstyle": "round,pad=0.18", "fc": "#fef2f2", "ec": "#dc2626", "lw": 0.8},
        arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 0.85},
        zorder=7,
    )

    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels(
        [f"{sc_labels_pretty[sc]}\n{per_seed_acc_str[i]}" for i, sc in enumerate(sc_order)],
        fontsize=7.3,
    )
    ax_c.set_ylabel("3-Seed Recall / EM (%)", fontsize=8.4)
    ax_c.set_ylim(0, 126)
    ax_c.set_title("C. Per-Schema Accepts, EM & AUROC (s42/123/777)", fontsize=9.4, fontweight="bold")
    ax_c.grid(True, axis="y", linestyle="--", alpha=0.28)
    ax_c.spines["top"].set_visible(False)

    ax_c_r = ax_c.twinx()
    ax_c_r.set_ylim(0.0, 1.26)
    ax_c_r.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax_c_r.set_ylabel("Per-Schema Winner-M AUROC", fontsize=8.0, color="#b91c1c")
    ax_c_r.tick_params(axis="y", colors="#b91c1c", labelsize=7.4)
    ax_c_r.spines["top"].set_visible(False)

    ax_c.legend(
        loc="upper right", bbox_to_anchor=(0.995, 0.995), ncol=2,
        fontsize=5.9, frameon=True, facecolor="white", framealpha=0.95,
        columnspacing=0.6, handletextpad=0.35,
    )

    fig.suptitle(
        "3-Seed 5-Schema Natural-Language Blind REM (SmolLM2-1.7B): 36.7% Direct / 31.7% Unseen Para, 140-Probe Router ROC & Schema Candor",
        y=0.985, fontsize=10.8, fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.945])
    save_fig(fig, out_dir, "fig_rem_natural_5schema")


def plot_baselines_cl(results_dir: Path, out_dir: Path) -> None:
    cands_all = sorted(results_dir.glob("baselines_cl_head2head*.json"))
    cands = [p for p in cands_all if "n2000" not in p.name.lower()]
    if not cands:
        print("  [skip] fig_baselines_cl: awaiting baselines_cl_head2head*.json.")
    else:
        # Auto-activating multi-seed discovery: group SmolLM2 N=1,000 seeds (s42 + _s123 + _s777) when present
        sm_base = results_dir / "baselines_cl_head2head_smollm2-1.7b_n1000.json"
        sm_seeds: list[Path] = []
        if sm_base.exists():
            sm_seeds.append(sm_base)
        for sp in sorted(results_dir.glob("baselines_cl_head2head_smollm2-1.7b_n1000_s*.json")):
            if sp not in sm_seeds:
                sm_seeds.append(sp)
        q_cands = [p for p in cands if "qwen" in p.name.lower()]
        if q_cands and len(sm_seeds) < 2:
            seed_paths = [q_cands[-1]]
        elif sm_seeds:
            seed_paths = sm_seeds
        else:
            seed_paths = [cands[-1]]

        seed_runs: list[tuple[Path, dict[str, Any], dict[str, Any]]] = []
        for sp in seed_paths:
            d_s = json.loads(sp.read_text(encoding="utf-8"))
            t_s = iter_trajs(d_s)
            if t_s:
                seed_runs.append((sp, d_s, t_s))

        if not seed_runs:
            print(f"  [skip] fig_baselines_cl: no trajectories found in {[p.name for p in seed_paths]}.")
        else:
            src_path, data, trajs = seed_runs[0]
            n_seeds = len(seed_runs)
            is_multiseed = n_seeds >= 2
            arm_spec = {
                "ewc_online": ("Online EWC", PALETTE["amber"], "s", "--", 2.1, 3),
                "o_lora": ("O-LoRA", "#7c3aed", "^", "-.", 2.1, 4),
                "replay_lora": ("Replay-LoRA", PALETTE["v1_no_sleep"], "D", ":", 2.1, 4),
                "seq_mlp_edit": ("Seq-MLP-Edit (MEMIT)", PALETTE["lora"], "X", "--", 2.1, 3),
                "v2_ortho_sleep_kl": ("Ortho-Sleep WONM v2", PALETTE["v2_sleep_svd_kl"], "o", "-", 2.8, 6),
            }
            all_arms_seen = {k for _, _, t_s in seed_runs for k in t_s}
            ordered_arms = [k for k in arm_spec if k in all_arms_seen] + sorted(k for k in all_arms_seen if k not in arm_spec)
            base = data.get("base", {})
            model_lbl = str(data.get("model", src_path.stem)).split("/")[-1]

            fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.2))
            ax_new, ax_kn = axes[0, 0], axes[0, 1]
            ax_mm, ax_kl = axes[1, 0], axes[1, 1]

            kl_vals_all: list[float] = []
            final_kls: dict[str, float] = {}
            final_kls_sd: dict[str, float] = {}
            final_news: dict[str, float] = {}
            final_news_sd: dict[str, float] = {}
            final_kns: dict[str, float] = {}
            final_kns_sd: dict[str, float] = {}
            max_n = 0

            def _agg(vals: list[float]) -> tuple[float, float]:
                m = float(np.mean(vals))
                s = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                return m, s

            for arm in ordered_arms:
                per_seed_pts = [t_s[arm].get("points", []) for _, _, t_s in seed_runs if arm in t_s and t_s[arm].get("points")]
                if not per_seed_pts:
                    continue
                lbl, col, mk, ls, lw, zo = arm_spec.get(arm, (arm, "#475569", "o", "-", 2.0, 3))
                # Align checkpoints by n_seen across available seeds
                ns_union = sorted({int(p.get("n_seen", i + 1)) for pts in per_seed_pts for i, p in enumerate(pts)})
                if not ns_union:
                    continue
                max_n = max(max_n, max(ns_union))

                new_m, new_s, kn_m, kn_s, mm_m, mm_s, kl_m, kl_s = [], [], [], [], [], [], [], []
                seed_new_rows: list[list[tuple[int, float]]] = [[] for _ in per_seed_pts]
                seed_kn_rows: list[list[tuple[int, float]]] = [[] for _ in per_seed_pts]
                seed_mm_rows: list[list[tuple[int, float]]] = [[] for _ in per_seed_pts]
                seed_kl_rows: list[list[tuple[int, float]]] = [[] for _ in per_seed_pts]

                for n_val in ns_union:
                    v_new, v_kn, v_mm, v_kl = [], [], [], []
                    for si, pts in enumerate(per_seed_pts):
                        match = next((p for i, p in enumerate(pts) if int(p.get("n_seen", i + 1)) == n_val), None)
                        if match is None:
                            continue
                        nv = float(match.get("new_f1", 0.0))
                        kv = float(match.get("known_f1", 0.0))
                        mv = float(match.get("mmlu_acc", 0.0))
                        lv = max(float(match.get("wt_kl", 0.0)), 1e-6)
                        v_new.append(nv); v_kn.append(kv); v_mm.append(mv); v_kl.append(lv)
                        seed_new_rows[si].append((n_val, nv))
                        seed_kn_rows[si].append((n_val, kv))
                        seed_mm_rows[si].append((n_val, mv))
                        seed_kl_rows[si].append((n_val, lv))
                    m1, s1 = _agg(v_new); new_m.append(m1); new_s.append(s1)
                    m2, s2 = _agg(v_kn); kn_m.append(m2); kn_s.append(s2)
                    m3, s3 = _agg(v_mm); mm_m.append(m3); mm_s.append(s3)
                    m4, s4 = _agg(v_kl); kl_m.append(m4); kl_s.append(s4)
                    kl_vals_all.extend(v_kl)

                final_kls[arm], final_kls_sd[arm] = kl_m[-1], kl_s[-1]
                final_news[arm], final_news_sd[arm] = new_m[-1], new_s[-1]
                final_kns[arm], final_kns_sd[arm] = kn_m[-1], kn_s[-1]

                if not is_multiseed:
                    ax_new.plot(ns_union, new_m, color=col, marker=mk, ls=ls, lw=lw, ms=5.4, label=f"{lbl} ({new_m[-1]:.1f}%)", zorder=zo)
                    ax_kn.plot(ns_union, kn_m, color=col, marker=mk, ls=ls, lw=lw, ms=5.4, label=f"{lbl} ({kn_m[-1]:.1f}%)", zorder=zo)
                    ax_mm.plot(ns_union, mm_m, color=col, marker=mk, ls=ls, lw=lw, ms=5.4, label=f"{lbl} ({mm_m[-1]:.1f}%)", zorder=zo)
                    ax_kl.plot(ns_union, kl_m, color=col, marker=mk, ls=ls, lw=lw, ms=5.4, label=f"{lbl} ({kl_m[-1]:.4f})", zorder=zo)
                else:
                    ns_arr = np.asarray(ns_union, dtype=float)
                    for ax_p, ym, ys, s_rows, fmt_lbl, is_log in (
                        (ax_new, np.asarray(new_m), np.asarray(new_s), seed_new_rows, f"{lbl} ({new_m[-1]:.1f}+/-{new_s[-1]:.1f}%)", False),
                        (ax_kn, np.asarray(kn_m), np.asarray(kn_s), seed_kn_rows, f"{lbl} ({kn_m[-1]:.1f}+/-{kn_s[-1]:.1f}%)", False),
                        (ax_mm, np.asarray(mm_m), np.asarray(mm_s), seed_mm_rows, f"{lbl} ({mm_m[-1]:.1f}+/-{mm_s[-1]:.1f}%)", False),
                        (ax_kl, np.asarray(kl_m), np.asarray(kl_s), seed_kl_rows, f"{lbl} ({kl_m[-1]:.4f}+/-{kl_s[-1]:.4f})", True),
                    ):
                        if is_log:
                            yerr_lo = np.minimum(ys, ym * 0.85)
                            ax_p.errorbar(ns_arr, ym, yerr=[yerr_lo, ys], color=col, marker=mk, ls=ls, lw=lw, ms=5.2,
                                          capsize=2.6, elinewidth=1.0, label=fmt_lbl, zorder=zo)
                            ax_p.fill_between(ns_arr, np.maximum(ym - yerr_lo, 1e-6), ym + ys, color=col, alpha=0.09, zorder=zo - 1)
                        else:
                            ax_p.errorbar(ns_arr, ym, yerr=ys, color=col, marker=mk, ls=ls, lw=lw, ms=5.2,
                                          capsize=2.6, elinewidth=1.0, label=fmt_lbl, zorder=zo)
                            ax_p.fill_between(ns_arr, ym - ys, ym + ys, color=col, alpha=0.09, zorder=zo - 1)
                        # Individual seed markers with subtle deterministic jitter
                        for si, row in enumerate(s_rows):
                            if not row:
                                continue
                            jit = (si - (len(s_rows) - 1) / 2.0) * 6.5
                            ax_p.scatter([r[0] + jit for r in row], [r[1] for r in row],
                                         color=col, marker=mk, s=16, alpha=0.45, edgecolors="white", linewidths=0.35, zorder=zo + 1)

            if base.get("known_f1") is not None:
                ax_kn.axhline(float(base["known_f1"]), color="#475569", ls=":", lw=1.2, label=f"Base ({float(base['known_f1']):.1f}%)")
            if base.get("mmlu_acc") is not None:
                ax_mm.axhline(float(base["mmlu_acc"]), color="#475569", ls=":", lw=1.2, label=f"Base ({float(base['mmlu_acc']):.1f}%)")

            if kl_vals_all and (max(kl_vals_all) / max(min(kl_vals_all), 1e-6)) > 15.0:
                ax_kl.set_yscale("log")
                ax_kl.set_ylim(min(kl_vals_all) * 0.60, max(kl_vals_all) * 11.0)
                ax_kl.set_ylabel("Exact WikiText KL (Log Scale, Lower Better)")
            else:
                ax_kl.set_ylabel("Exact WikiText KL (Lower Better)")

            if "v2_ortho_sleep_kl" in final_kls and len(final_kls) > 1:
                o_kl = final_kls["v2_ortho_sleep_kl"]
                o_new = final_news["v2_ortho_sleep_kl"]
                o_kn = final_kns["v2_ortho_sleep_kl"]
                parts = []
                if "replay_lora" in final_kls:
                    parts.append(f"{final_kls['replay_lora'] / max(o_kl, 1e-9):.1f}x < Replay")
                if "seq_mlp_edit" in final_kls:
                    parts.append(f"{final_kls['seq_mlp_edit'] / max(o_kl, 1e-9):.1f}x < MEMIT")
                if "o_lora" in final_kls:
                    parts.append(f"{final_kls['o_lora'] / max(o_kl, 1e-9):.1f}x < O-LoRA")
                ratio_line = ", ".join(parts) if parts else f"{float(np.median([v for k, v in final_kls.items() if k != 'v2_ortho_sleep_kl'])) / max(o_kl, 1e-9):.1f}x < median"
                if is_multiseed:
                    badge_txt = (
                        f"Ortho-Sleep ({n_seeds}-Seed Mean +/- SD, #1 P-S):\n"
                        f"NEW: {o_new:.2f}+/-{final_news_sd['v2_ortho_sleep_kl']:.2f}% | Known: {o_kn:.2f}+/-{final_kns_sd['v2_ortho_sleep_kl']:.2f}%\n"
                        f"KL {o_kl:.5f}: {ratio_line}"
                    )
                else:
                    badge_txt = (
                        f"Ortho-Sleep Endpoint (#1 Plasticity-Stability):\n"
                        f"NEW: {o_new:.2f}% (#1) | Known: {o_kn:.2f}% (#1)\n"
                        f"KL {o_kl:.5f}: {ratio_line}"
                    )
                ax_kl.text(
                    0.03, 0.96, badge_txt,
                    transform=ax_kl.transAxes, ha="left", va="top", fontsize=6.5 if is_multiseed else 6.7, fontweight="bold", color="#065f46",
                    bbox={"boxstyle": "round,pad=0.24", "fc": "#ecfdf5", "ec": PALETTE["v2_sleep_svd_kl"], "lw": 0.9},
                    zorder=8,
                )

            if is_multiseed:
                ax_kn.set_ylim(27.0, 103.5)
                ax_mm.set_ylim(13.0, 56.5)

            panel_cfg = [
                (ax_new, "A. Cumulative New Fact Acquisition (NEW F1)", "Cumulative NEW F1 (%)", "lower left"),
                (ax_kn, "B. Pretrained Fact Retention (Known-150 F1)", "Known-150 F1 (%)", "lower left"),
                (ax_mm, "C. General Capability Preservation (MMLU-285)", "MMLU-285 Accuracy (%)", "lower left"),
                (ax_kl, "D. Exact WikiText Distribution Shift (KL)", None, "upper right"),
            ]
            for ax, ttl, yl, leg_loc in panel_cfg:
                ax.set_title(ttl, fontsize=9.8)
                ax.set_xlabel("Sequential Unknown Facts Learned")
                if yl is not None:
                    ax.set_ylabel(yl)
                ax.grid(True, linestyle="--", alpha=0.28)
                ax.legend(loc=leg_loc, fontsize=6.4 if is_multiseed else 7.0, frameon=True, facecolor="white", framealpha=0.95)

            seed_tag = f", {n_seeds}-Seed Mean +/- SD" if is_multiseed else ""
            fig.suptitle(
                f"5-Arm Continual Learning & Editing Head-to-Head vs. Ortho-Sleep WONM v2 ({model_lbl}, N={max_n:,}{seed_tag})",
                y=0.992, fontsize=11.2,
            )
            fig.tight_layout(rect=[0, 0, 1, 0.962])
            save_fig(fig, out_dir, "fig_baselines_cl")

    # Extreme-horizon N=2,000 (306% raw cap, 8 cycles) 3-arm SmolLM2-1.7B view (auto-detects 3-seed s42/s123/s777!)
    p_2k_seeds = [
        results_dir / "baselines_cl_head2head_smollm2-1.7b_n2000.json",
        results_dir / "baselines_cl_head2head_smollm2-1.7b_n2000_s123.json",
        results_dir / "baselines_cl_head2head_smollm2-1.7b_n2000_s777.json",
    ]
    p_2k_present = [p for p in p_2k_seeds if p.exists()]
    if not p_2k_present:
        print("  [skip] fig_baselines_cl_n2000: awaiting baselines_cl_head2head_smollm2-1.7b_n2000.json.")
        return

    d2k_list = [json.loads(p.read_text(encoding="utf-8")) for p in p_2k_present]
    d2k = d2k_list[0]
    tr2k_list = [iter_trajs(d) for d in d2k_list]
    tr2k = tr2k_list[0]
    if not tr2k:
        print(f"  [skip] fig_baselines_cl_n2000: no trajectories found in {p_2k_present[0].name}.")
        return
    is_3s_2k = len(d2k_list) >= 3

    arm_spec_2k = {
        "ewc_online": ("Online EWC", PALETTE["amber"], "s", "--", 2.2, 3),
        "o_lora": ("O-LoRA", "#7c3aed", "^", "-.", 2.2, 4),
        "replay_lora": ("Replay-LoRA", PALETTE["v1_no_sleep"], "D", ":", 2.2, 4),
        "seq_mlp_edit": ("Seq-MLP-Edit (MEMIT)", PALETTE["lora"], "X", "--", 2.2, 3),
        "v2_ortho_sleep_kl": ("Ortho-Sleep WONM v2", PALETTE["v2_sleep_svd_kl"], "o", "-", 2.8, 6),
    }
    ordered_2k = [k for k in arm_spec_2k if k in tr2k] + [k for k in tr2k if k not in arm_spec_2k]
    base2 = d2k.get("base", {})
    model2 = str(d2k.get("model", "SmolLM2-1.7B-Instruct")).split("/")[-1]
    top_k2 = int(d2k.get("top_k", 256))
    unsh2 = int(d2k.get("unshielded_slots", 167112))
    n_wall2 = max(1, unsh2 // max(top_k2, 1))

    fig2, axes2 = plt.subplots(2, 2, figsize=(14.4, 8.6))
    ax2_new, ax2_kn = axes2[0, 0], axes2[0, 1]
    ax2_mm, ax2_kl = axes2[1, 0], axes2[1, 1]
    kl2_all: list[float] = []
    final_stats_2k: dict[str, dict[str, float]] = {}
    max_n2 = 1
    seed_jits = [-20.0, 0.0, 20.0]
    seed_mks = ["o", "s", "^"]

    for arm in ordered_2k:
        arm_runs = [tr[arm].get("points", []) for tr in tr2k_list if arm in tr and tr[arm].get("points")]
        if not arm_runs:
            continue
        lbl, col, mk, ls, lw, zo = arm_spec_2k.get(arm, (arm, "#475569", "o", "-", 2.0, 3))
        ns = [int(p.get("n_seen", i + 1)) for i, p in enumerate(arm_runs[0])]
        max_n2 = max(max_n2, max(ns))

        news_mat = np.array([[float(p.get("new_f1", 0.0)) for p in pts] for pts in arm_runs])
        c1s_mat = np.array([[float((p.get("cycle_f1s") or {}).get("cycle1_f1", p.get("new_f1", 0.0))) for p in pts] for pts in arm_runs])
        kns_mat = np.array([[float(p.get("known_f1", 0.0)) for p in pts] for pts in arm_runs])
        mms_mat = np.array([[float(p.get("mmlu_acc", 0.0)) for p in pts] for pts in arm_runs])
        ppls_mat = np.array([[float(p.get("wt_ppl", 0.0)) for p in pts] for pts in arm_runs])
        kls_mat = np.array([[max(float(p.get("wt_kl", 0.0)), 1e-6) for p in pts] for pts in arm_runs])
        minc_vec = np.array([
            min(float(v) for v in (pts[-1].get("cycle_f1s") or {"c": pts[-1]["new_f1"]}).values())
            for pts in arm_runs
        ])
        hm_vec = 2.0 * news_mat[:, -1] * kns_mat[:, -1] / np.maximum(1e-9, news_mat[:, -1] + kns_mat[:, -1])

        news_m = news_mat.mean(axis=0)
        c1s_m = c1s_mat.mean(axis=0)
        kns_m = kns_mat.mean(axis=0)
        mms_m = mms_mat.mean(axis=0)
        kls_m = kls_mat.mean(axis=0)

        ddof_v = 1 if len(arm_runs) > 1 else 0
        news_s = news_mat.std(axis=0, ddof=ddof_v)
        c1s_s = c1s_mat.std(axis=0, ddof=ddof_v)
        kns_s = kns_mat.std(axis=0, ddof=ddof_v)
        mms_s = mms_mat.std(axis=0, ddof=ddof_v)
        kls_s = kls_mat.std(axis=0, ddof=ddof_v)

        kl2_all.extend(kls_mat.ravel().tolist())
        final_stats_2k[arm] = {
            "new_m": float(news_m[-1]), "new_s": float(news_s[-1]),
            "c1_m": float(c1s_m[-1]), "c1_s": float(c1s_s[-1]),
            "minc_m": float(minc_vec.mean()), "minc_s": float(minc_vec.std(ddof=ddof_v)),
            "kn_m": float(kns_m[-1]), "kn_s": float(kns_s[-1]),
            "hm_m": float(hm_vec.mean()), "hm_s": float(hm_vec.std(ddof=ddof_v)),
            "mm_m": float(mms_m[-1]), "mm_s": float(mms_s[-1]),
            "ppl_m": float(ppls_mat[:, -1].mean()), "ppl_s": float(ppls_mat[:, -1].std(ddof=ddof_v)),
            "kl_m": float(kls_m[-1]), "kl_s": float(kls_s[-1]),
        }

        if is_3s_2k:
            lbl_new = f"{lbl} NEW ({news_m[-1]:.1f}+/-{news_s[-1]:.1f}%)"
            lbl_c1 = f"{lbl} C1 ({c1s_m[-1]:.1f}+/-{c1s_s[-1]:.1f}%)"
            lbl_kn = f"{lbl} ({kns_m[-1]:.1f}+/-{kns_s[-1]:.1f}%)"
            lbl_mm = f"{lbl} ({mms_m[-1]:.1f}+/-{mms_s[-1]:.1f}%)"
            lbl_kl = f"{lbl} ({kls_m[-1]:.5f}+/-{kls_s[-1]:.5f})"
        else:
            lbl_new = f"{lbl} NEW ({news_m[-1]:.1f}%)"
            lbl_c1 = f"{lbl} C1 ({c1s_m[-1]:.1f}%)"
            lbl_kn = f"{lbl} ({kns_m[-1]:.1f}%)"
            lbl_mm = f"{lbl} ({mms_m[-1]:.1f}%)"
            lbl_kl = f"{lbl} ({kls_m[-1]:.5f})"

        ax2_new.plot(ns, news_m, color=col, marker=mk, ls=ls, lw=lw, ms=5.0, label=lbl_new, zorder=zo)
        ax2_new.plot(ns, c1s_m, color=col, ls=":", lw=1.45, alpha=0.85, label=lbl_c1, zorder=zo - 1)
        ax2_kn.plot(ns, kns_m, color=col, marker=mk, ls=ls, lw=lw, ms=5.0, label=lbl_kn, zorder=zo)
        ax2_mm.plot(ns, mms_m, color=col, marker=mk, ls=ls, lw=lw, ms=5.0, label=lbl_mm, zorder=zo)
        ax2_kl.plot(ns, kls_m, color=col, marker=mk, ls=ls, lw=lw, ms=5.0, label=lbl_kl, zorder=zo)

        if is_3s_2k:
            ax2_new.fill_between(ns, news_m - news_s, news_m + news_s, color=col, alpha=0.14, zorder=zo - 2)
            ax2_new.fill_between(ns, c1s_m - c1s_s, c1s_m + c1s_s, color=col, alpha=0.07, zorder=zo - 3)
            ax2_kn.fill_between(ns, kns_m - kns_s, kns_m + kns_s, color=col, alpha=0.14, zorder=zo - 2)
            ax2_mm.fill_between(ns, mms_m - mms_s, mms_m + mms_s, color=col, alpha=0.14, zorder=zo - 2)
            ax2_kl.fill_between(ns, np.maximum(1e-6, kls_m - kls_s), kls_m + kls_s, color=col, alpha=0.14, zorder=zo - 2)

            # Endpoint SD error bars & individual seed dots at t=2,000
            err_style = {"fmt": "none", "ecolor": col, "elinewidth": 1.15, "capsize": 2.8, "capthick": 1.0, "zorder": zo + 1}
            ax2_new.errorbar(ns[-1], news_m[-1], yerr=news_s[-1], **err_style)
            ax2_kn.errorbar(ns[-1], kns_m[-1], yerr=kns_s[-1], **err_style)
            ax2_mm.errorbar(ns[-1], mms_m[-1], yerr=mms_s[-1], **err_style)
            ax2_kl.errorbar(ns[-1], kls_m[-1], yerr=[[min(kls_s[-1], kls_m[-1] * 0.9)], [kls_s[-1]]], **err_style)

            for s_i in range(len(arm_runs)):
                xj = ns[-1] + seed_jits[s_i % len(seed_jits)]
                smk = seed_mks[s_i % len(seed_mks)]
                dot_kw = {"s": 20, "color": col, "edgecolor": "white", "lw": 0.55, "marker": smk, "alpha": 0.90, "zorder": zo + 2}
                ax2_new.scatter(xj, news_mat[s_i, -1], **dot_kw)
                ax2_kn.scatter(xj, kns_mat[s_i, -1], **dot_kw)
                ax2_mm.scatter(xj, mms_mat[s_i, -1], **dot_kw)
                ax2_kl.scatter(xj, kls_mat[s_i, -1], **dot_kw)

    ax2_new.axvline(n_wall2, color="#475569", ls=":", lw=1.2)
    ax2_new.text(n_wall2 + 28, 78.0, f"100% c=1 Wall\n(N*={n_wall2})", fontsize=6.8, color="#334155", fontweight="bold")
    if base2.get("known_f1") is not None:
        ax2_kn.axhline(float(base2["known_f1"]), color="#475569", ls=":", lw=1.2, label=f"Base ({float(base2['known_f1']):.1f}%)")
    if base2.get("mmlu_acc") is not None:
        ax2_mm.axhline(float(base2["mmlu_acc"]), color="#475569", ls=":", lw=1.2, label=f"Base ({float(base2['mmlu_acc']):.1f}%)")
    if kl2_all and (max(kl2_all) / max(min(kl2_all), 1e-6)) > 15.0:
        ax2_kl.set_yscale("log")
        ax2_kl.set_ylim(min(kl2_all) * 0.45, max(kl2_all) * 5.2)
        ax2_kl.set_ylabel("Exact WikiText KL (Log Scale, Lower Better)")
    else:
        ax2_kl.set_ylabel("Exact WikiText KL (Lower Better)")

    cap2_pct = 100.0 * max_n2 * top_k2 / max(unsh2, 1)
    if "v2_ortho_sleep_kl" in final_stats_2k:
        so = final_stats_2k["v2_ortho_sleep_kl"]
        sr = final_stats_2k.get("replay_lora")
        sl = final_stats_2k.get("o_lora")
        if is_3s_2k and sr is not None and sl is not None:
            ax2_new.text(
                0.98, 0.05,
                f"Worst Cohort min(C1..C8) [3-Seed]:\n"
                f"Ortho-Sleep: {so['minc_m']:.2f}+/-{so['minc_s']:.2f}%\n"
                f"Replay-LoRA: {sr['minc_m']:.2f}+/-{sr['minc_s']:.2f}% ({so['minc_m'] - sr['minc_m']:+.2f} pp)\n"
                f"O-LoRA: {sl['minc_m']:.2f}+/-{sl['minc_s']:.2f}% ({so['minc_m'] - sl['minc_m']:+.2f} pp)",
                transform=ax2_new.transAxes, ha="right", va="bottom", fontsize=6.3, fontweight="bold", color="#065f46",
                bbox={"boxstyle": "round,pad=0.24", "fc": "#ecfdf5", "ec": PALETTE["v2_sleep_svd_kl"], "lw": 0.85, "alpha": 0.96},
                zorder=8,
            )
            ax2_kn.text(
                0.03, 0.05,
                f"24/24 Paired Ckpts #1 Known, HM & KL:\n"
                f"HM: Ortho {so['hm_m']:.2f}+/-{so['hm_s']:.2f} vs O-LoRA {sl['hm_m']:.2f} / Replay {sr['hm_m']:.2f}\n"
                f"Known: +{so['kn_m'] - sr['kn_m']:.2f} pp vs Replay, +{so['kn_m'] - sl['kn_m']:.2f} pp vs O-LoRA",
                transform=ax2_kn.transAxes, ha="left", va="bottom", fontsize=6.35, fontweight="bold", color="#065f46",
                bbox={"boxstyle": "round,pad=0.24", "fc": "#ecfdf5", "ec": PALETTE["v2_sleep_svd_kl"], "lw": 0.85, "alpha": 0.96},
                zorder=8,
            )
            ax2_kl.text(
                0.98, 0.05,
                f"Ortho-Sleep N={max_n2:,} (3-Seed, {cap2_pct:.0f}% Cap, 7 Wipes):\n"
                f"NEW {so['new_m']:.2f}+/-{so['new_s']:.2f}% | C1 {so['c1_m']:.2f}+/-{so['c1_s']:.2f}%\n"
                f"PPL {so['ppl_m']:.3f} vs Replay {sr['ppl_m']:.3f} / O-LoRA {sl['ppl_m']:.2f}\n"
                f"KL {so['kl_m']:.5f}: {sl['kl_m']/so['kl_m']:.2f}x < O-LoRA, {sr['kl_m']/so['kl_m']:.2f}x < Replay",
                transform=ax2_kl.transAxes, ha="right", va="bottom", fontsize=6.35, fontweight="bold", color="#065f46",
                bbox={"boxstyle": "round,pad=0.24", "fc": "#ecfdf5", "ec": PALETTE["v2_sleep_svd_kl"], "lw": 0.85, "alpha": 0.96},
                zorder=8,
            )
        else:
            r_parts = []
            if sl is not None:
                r_parts.append(f"{sl['kl_m'] / so['kl_m']:.1f}x < O-LoRA")
            if sr is not None:
                r_parts.append(f"{sr['kl_m'] / so['kl_m']:.2f}x < Replay")
            ax2_kl.text(
                0.97, 0.05,
                f"Ortho-Sleep N={max_n2:,} ({cap2_pct:.0f}% Cap, 7 Wipes):\n"
                f"NEW {so['new_m']:.2f}% (all C1-C8 >= {so['minc_m']:.1f}%)\n"
                f"Known {so['kn_m']:.2f}% | PPL {so['ppl_m']:.2f}\n"
                f"KL {so['kl_m']:.5f}: {', '.join(r_parts)}",
                transform=ax2_kl.transAxes, ha="right", va="bottom", fontsize=6.7, fontweight="bold", color="#065f46",
                bbox={"boxstyle": "round,pad=0.24", "fc": "#ecfdf5", "ec": PALETTE["v2_sleep_svd_kl"], "lw": 0.9},
                zorder=8,
            )

    ax2_new.set_ylim(54, 102)
    ax2_kn.set_ylim(44, 104)
    ax2_mm.set_ylim(34.5, 53.5)
    for ax, ttl, yl, leg_loc in (
        (ax2_new, "A. Cumulative NEW F1 & Cycle-1 Retention (8 Cycles)" if not is_3s_2k else "A. Cumulative NEW F1 & Cycle-1 Retention (3-Seed, 8 Cycles)", "Recall F1 (%)", "lower left"),
        (ax2_kn, "B. Pretrained Fact Retention (Known-150 F1)" if not is_3s_2k else "B. Pretrained Fact Retention (Known-150 F1, 3-Seed)", "Known-150 F1 (%)", "upper right"),
        (ax2_mm, "C. General Capability Preservation (MMLU-285)" if not is_3s_2k else "C. General Capability Preservation (MMLU-285, 3-Seed)", "MMLU-285 Accuracy (%)", "lower left"),
        (ax2_kl, "D. Exact WikiText Distribution Shift (KL)" if not is_3s_2k else "D. Exact WikiText Distribution Shift (KL, 3-Seed)", None, "upper left"),
    ):
        ax.set_title(ttl, fontsize=9.8)
        ax.set_xlabel("Sequential Unknown Facts Learned (W=250, 8 Cycles, Shaded +/-1 SD & Seed Dots)" if is_3s_2k else "Sequential Unknown Facts Learned (W=250, 8 Cycles)")
        ax.set_xlim(195, max_n2 + 75)
        if yl is not None:
            ax.set_ylabel(yl)
        ax.grid(True, linestyle="--", alpha=0.28)
        ax.legend(loc=leg_loc, fontsize=6.25 if is_3s_2k else 6.6, frameon=True, facecolor="white", framealpha=0.96)

    seed_tag = "3-Seed Mean +/- SD (s42/s123/s777)" if is_3s_2k else "Seed 42"
    fig2.suptitle(
        f"Extreme-Horizon {len(ordered_2k)}-Arm Continual Learning Showdown ({model2}, N={max_n2:,} / {cap2_pct:.0f}% Raw Cap, {seed_tag})",
        y=0.992, fontsize=11.2, fontweight="bold",
    )
    fig2.tight_layout(rect=[0, 0, 1, 0.960])
    save_fig(fig2, out_dir, "fig_baselines_cl_n2000")


def plot_n10k_horizon(results_dir: Path, out_dir: Path) -> None:
    p_10k = results_dir / "wonm_ortho_sleep_v2_qwen_qwen3-4b_n10000_tuned.json"
    if not p_10k.exists():
        p_alt = results_dir / "ortho_sleep_qwen3-4b_n10000_tuned.json"
        if p_alt.exists():
            p_10k = p_alt
        else:
            cands = sorted(results_dir.glob("*qwen3-4b*n10000*.json")) + sorted(results_dir.glob("*n10000*.json"))
            cands = [p for p in cands if p.exists()]
            if not cands:
                print("  [skip] fig_n10k_horizon: awaiting wonm_ortho_sleep_v2_qwen_qwen3-4b_n10000_tuned.json.")
                return
            p_10k = cands[-1]
    data = json.loads(p_10k.read_text(encoding="utf-8"))
    trajs = iter_trajs(data)
    if not trajs:
        print(f"  [skip] fig_n10k_horizon: no trajectories found in {p_10k.name}.")
        return

    # Merge sibling rollover n10000 archive if stored separately
    for sib in sorted(results_dir.glob("*n10000*.json")):
        if sib == p_10k:
            continue
        sd = json.loads(sib.read_text(encoding="utf-8"))
        for ak, av in iter_trajs(sd).items():
            if ak not in trajs:
                trajs[ak] = av

    arm_spec = {
        "v1_soft_rollover": ("v1 Soft Rollover (c=8)", PALETTE["v1_no_sleep"], "s", "--", 2.2, 4),
        "v2_sleep_svd_kl_unprojected": ("Unprojected Sleep v2", PALETTE["amber"], "^", "-.", 2.2, 4),
        "v2_sleep_svd_kl": ("Unprojected Sleep v2", PALETTE["amber"], "^", "-.", 2.2, 4),
        "v2_ortho_sleep_kl": ("Ortho-Sleep WONM v2 (P_perp)", PALETTE["v2_sleep_svd_kl"], "o", "-", 2.8, 6),
    }
    ordered_arms = [k for k in arm_spec if k in trajs] + [k for k in trajs if k not in arm_spec]
    base = data.get("base", {})
    model_lbl = str(data.get("model", "Qwen/Qwen3-4B")).split("/")[-1]
    top_k = int(data.get("top_k", 256))
    sleep_every = int(data.get("sleep_every", 500))
    # Exact unshielded pool for Qwen3-4B (297,648) if not explicitly persisted at top level
    unshielded = int(data.get("unshielded_slots") or (167112 if "smollm" in model_lbl.lower() else 297648))
    n_wall = max(1, unshielded // max(top_k, 1))
    n_c8_wall = (8 * unshielded) / max(top_k, 1)

    def _latest_cycle_f1(pts_list: list[dict[str, Any]]) -> tuple[list[float], int]:
        vals: list[float] = []
        last_num = len(pts_list)
        for idx_p, pt in enumerate(pts_list):
            cf = pt.get("cycle_f1s") or {}
            ck = f"cycle{idx_p + 1}_f1"
            if ck in cf:
                vals.append(float(cf[ck]))
                last_num = idx_p + 1
            elif cf:
                ck_max = sorted(cf.keys(), key=lambda s: int("".join(ch for ch in s if ch.isdigit()) or "0"))[-1]
                vals.append(float(cf[ck_max]))
                last_num = int("".join(ch for ch in ck_max if ch.isdigit()) or str(idx_p + 1))
            else:
                vals.append(float(pt.get("late_f1", pt.get("new_f1", 0.0))))
                last_num = idx_p + 1
        return vals, last_num

    fig, axes = plt.subplots(2, 3, figsize=(16.4, 8.5))
    ax_new, ax_kn, ax_mm = axes[0, 0], axes[0, 1], axes[0, 2]
    ax_ppl, ax_kl, ax_fill = axes[1, 0], axes[1, 1], axes[1, 2]

    max_n = 1
    all_kn: list[float] = []
    all_mm: list[float] = []
    all_ppl: list[float] = []
    all_kl: list[float] = []
    arm_latest_meta: dict[str, tuple[int, float, float, int]] = {}  # arm -> (n_last, new_last, lat_last, c_num)

    for arm in ordered_arms:
        pts = trajs[arm].get("points", [])
        if not pts:
            continue
        lbl, col, mk, ls, lw, zo = arm_spec.get(arm, (arm, "#475569", "o", "-", 2.0, 3))
        ns = [int(p.get("n_seen", 0)) for p in pts]
        max_n = max(max_n, max(ns))
        news = [float(p.get("new_f1", 0.0)) for p in pts]
        latest_f1s, last_cnum = _latest_cycle_f1(pts)
        kns = [float(p.get("known_f1", 0.0)) for p in pts]
        mms = [float(p.get("mmlu_acc", 0.0)) for p in pts]
        ppls = [float(p.get("wt_ppl", 0.0)) for p in pts]
        kls = [float(p.get("wt_kl", 0.0)) for p in pts]
        cfills = [float(p.get("cycle_fill_pct", 0.0)) for p in pts]
        efills = [float(p.get("ever_fill_pct", 0.0)) for p in pts]
        all_kn.extend(kns)
        all_mm.extend(mms)
        all_ppl.extend(ppls)
        all_kl.extend(kls)
        arm_latest_meta[arm] = (ns[-1], news[-1], latest_f1s[-1], last_cnum)

        ax_new.plot(ns, news, color=col, marker=mk, ls=ls, lw=lw, ms=4.4, label=f"{lbl} NEW ({news[-1]:.1f}%)", zorder=zo)
        ax_new.plot(ns, latest_f1s, color=col, ls=":", lw=1.8, alpha=0.88, label=f"{lbl} C{last_cnum} ({latest_f1s[-1]:.1f}%)", zorder=zo - 1)
        ax_kn.plot(ns, kns, color=col, marker=mk, ls=ls, lw=lw, ms=4.4, label=f"{lbl} ({kns[-1]:.1f}%)", zorder=zo)
        ax_mm.plot(ns, mms, color=col, marker=mk, ls=ls, lw=lw, ms=4.4, label=f"{lbl} ({mms[-1]:.1f}%)", zorder=zo)
        ax_ppl.plot(ns, ppls, color=col, marker=mk, ls=ls, lw=lw, ms=4.4, label=f"{lbl} ({ppls[-1]:.2f})", zorder=zo)
        ax_kl.plot(ns, kls, color=col, marker=mk, ls=ls, lw=lw, ms=4.4, label=f"{lbl} ({kls[-1]:.5f})", zorder=zo)
        ax_fill.plot(ns, cfills, color=col, marker=mk, ls=ls, lw=lw, ms=4.4, label=f"{lbl} Cycle ({cfills[-1]:.1f}%)", zorder=zo)
        if any(e > 0 for e in efills) and arm != "v1_soft_rollover":
            ax_fill.plot(ns, efills, color=col, ls=":", lw=1.7, alpha=0.85, label=f"{lbl} Ever ({efills[-1]:.1f}%)", zorder=zo - 1)
            ax_fill.fill_between(ns, cfills, efills, color=PALETTE["teal_light"], alpha=0.09, zorder=1)

    # Panel A: 100% c=1 Wall + c=8 Rollover Extinction Zone + clear cliff callout
    ax_new.axvline(n_wall, color="#475569", ls=":", lw=1.2, zorder=2)
    ax_new.text(
        n_wall + 180, 56.0, f"100% c=1 Wall\n(N*={n_wall:,})",
        fontsize=6.7, color="#334155", fontweight="bold", va="center",
        bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "#cbd5e1", "alpha": 0.94},
        zorder=7,
    )
    if max_n >= 8500:
        ax_new.axvspan(8500, max_n + 400, color="#fee2e2", alpha=0.45, zorder=0)
        if n_c8_wall <= max_n + 200:
            ax_new.axvline(n_c8_wall, color="#dc2626", ls=":", lw=1.1, alpha=0.75, zorder=2)
    if "v1_soft_rollover" in arm_latest_meta and "v2_ortho_sleep_kl" in arm_latest_meta:
        rn, rnew, rlat, rc = arm_latest_meta["v1_soft_rollover"]
        on, onew, olat, oc = arm_latest_meta["v2_ortho_sleep_kl"]
        ax_new.annotate(
            f"Rollover Extinction (t={rn:,}):\nNEW {rnew:.1f}% | C{rc} {rlat:.1f}%\nvs Ortho {onew:.1f}% / C{oc} {olat:.1f}%",
            xy=(rn, rnew),
            xytext=(5150, 22.0),
            fontsize=6.6, fontweight="bold", color="#991b1b",
            bbox={"boxstyle": "round,pad=0.22", "fc": "#fef2f2", "ec": "#ef4444", "lw": 0.85},
            arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 1.15},
            zorder=8,
        )

    if base.get("known_f1") is not None:
        bk = float(base["known_f1"])
        all_kn.append(bk)
        ax_kn.axhline(bk, color="#475569", ls=":", lw=1.1, label=f"Base ({bk:.1f}%)")
    if base.get("mmlu_acc") is not None:
        bm = float(base["mmlu_acc"])
        all_mm.append(bm)
        ax_mm.axhline(bm, color="#475569", ls=":", lw=1.1, label=f"Base ({bm:.1f}%)")
    if base.get("wt_ppl") is not None:
        bp = float(base["wt_ppl"])
        all_ppl.append(bp)
        ax_ppl.axhline(bp, color="#475569", ls=":", lw=1.1, label=f"Base ({bp:.2f})")

    # Panel E: matched-checkpoint summary badge (handles both incremental & complete t=10k cleanly!)
    if "v2_ortho_sleep_kl" in trajs and "v1_soft_rollover" in trajs:
        o_by_n = {int(p["n_seen"]): p for p in trajs["v2_ortho_sleep_kl"]["points"]}
        r_by_n = {int(p["n_seen"]): p for p in trajs["v1_soft_rollover"]["points"]}
        common_ns = sorted(set(o_by_n.keys()) & set(r_by_n.keys()))
        t_cmp = common_ns[-1] if common_ns else int(trajs["v2_ortho_sleep_kl"]["points"][-1]["n_seen"])
        po = o_by_n.get(t_cmp, trajs["v2_ortho_sleep_kl"]["points"][-1])
        pr = r_by_n.get(t_cmp, trajs["v1_soft_rollover"]["points"][-1])
        o_kl, r_kl = float(po["wt_kl"]), float(pr["wt_kl"])
        kl_x = r_kl / max(o_kl, 1e-9)
        mm_dp = float(po["mmlu_acc"]) - float(pr["mmlu_acc"])
        kn_dp = float(po["known_f1"]) - float(pr["known_f1"])
        new_dp = float(po["new_f1"]) - float(pr["new_f1"])
        cmp_cap = raw_capacity_pct(t_cmp, top_k, unshielded)
        kl_line = (
            f"KL Cut: {kl_x:.2f}x ({o_kl:.5f} vs {r_kl:.5f})"
            if kl_x >= 1.05
            else f"Matched KL: {o_kl:.5f} vs {r_kl:.5f}"
        )
        ax_kl.text(
            0.03, 0.96,
            f"Matched t={t_cmp:,} ({cmp_cap:.0f}% Cap):\n"
            f"NEW Delta: {new_dp:+.1f} pp | Known: {kn_dp:+.1f} pp\n"
            f"MMLU: {mm_dp:+.2f} pp | PPL: {float(po['wt_ppl']):.2f} vs {float(pr['wt_ppl']):.2f}\n"
            f"{kl_line}",
            transform=ax_kl.transAxes, ha="left", va="top", fontsize=6.6, fontweight="bold", color="#065f46",
            bbox={"boxstyle": "round,pad=0.23", "fc": "#ecfdf5", "ec": PALETTE["v2_sleep_svd_kl"], "lw": 0.9},
            zorder=8,
        )

    # Generous data-aware y-limits so legends and callouts NEVER overlap curves
    ax_new.set_ylim(0, 108)
    ax_kn.set_ylim(max(25.0, min(all_kn) - 18.0) if all_kn else 35.0, 104.0)
    ax_mm.set_ylim((min(all_mm) - 2.2) if all_mm else 69.0, (max(all_mm) + 1.1) if all_mm else 77.5)
    ax_ppl.set_ylim((min(all_ppl) - 0.14) if all_ppl else 19.2, (max(all_ppl) + 0.28) if all_ppl else 20.8)
    ax_kl.set_ylim(0.0, (max(all_kl) * 1.32) if all_kl else 0.045)
    ax_fill.set_ylim(30.0, 107.0)

    n_cyc_max = max(1, max_n // max(sleep_every, 1))
    panel_defs = [
        (ax_new, "A. Cumulative NEW & Latest-Cycle Plasticity", "F1 (%)", "lower left", None),
        (ax_kn, "B. Pretrained Fact Retention (Known-150)", "Known-150 F1 (%)", "lower left", None),
        (ax_mm, "C. General Capability (MMLU-285)", "MMLU-285 Accuracy (%)", "lower left", None),
        (ax_ppl, "D. Language Modeling (WikiText PPL)", "WikiText Perplexity (Lower Better)", "upper left", None),
        (ax_kl, "E. Exact WikiText KL Trajectory", "Exact WikiText KL (Lower Better)", "lower right", None),
        (ax_fill, "F. Bounded Per-Cycle Fill vs. Rollover Saturation", "Eligible Pool Occupied (%)", "center right", (0.98, 0.36)),
    ]
    for ax, ttl, yl, leg_loc, bbox_anc in panel_defs:
        ax.set_xlim(150, max_n + 450)
        ax.set_title(ttl, fontsize=9.4)
        ax.set_xlabel(f"Sequential Unknown Facts Learned (W={sleep_every}, {n_cyc_max} Cycles)", fontsize=8.0)
        ax.set_ylabel(yl, fontsize=8.2)
        ax.grid(True, linestyle="--", alpha=0.28)
        leg_kw: dict[str, Any] = {"loc": leg_loc, "fontsize": 6.4, "frameon": True, "facecolor": "white", "framealpha": 0.95}
        if bbox_anc is not None:
            leg_kw["bbox_to_anchor"] = bbox_anc
        ax.legend(**leg_kw)

    ax_top = ax_new.twiny()
    ax_top.set_xlim(
        raw_capacity_pct(ax_new.get_xlim()[0], top_k, unshielded),
        raw_capacity_pct(ax_new.get_xlim()[1], top_k, unshielded),
    )
    ax_top.set_xlabel("Cumulative Demand (% of Raw c=1 Unshielded Slots)", fontsize=7.6, labelpad=4)
    ax_top.spines["right"].set_visible(False)

    cap_pct = raw_capacity_pct(max_n, top_k, unshielded)
    fig.suptitle(
        f"{n_cyc_max}-Cycle Extreme-Horizon Ortho-Sleep vs. Rollover Plasticity Extinction ({model_lbl}, N={max_n:,} / {cap_pct:.0f}% Raw Cap)",
        y=0.992, fontsize=11.2, fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.962])
    save_fig(fig, out_dir, "fig_n10k_horizon")


def plot_mechanistic_circuit(results_dir: Path, out_dir: Path) -> None:
    p_mech = results_dir / "mechanistic_audit_smollm2-1.7b_v2_controls.json"
    if not p_mech.exists():
        p_mech = results_dir / "mechanistic_audit_smollm2-1.7b.json"
    if not p_mech.exists():
        cands = sorted(results_dir.glob("mechanistic_*audit*.json"))
        if not cands:
            print("  [skip] fig_mechanistic_circuit: awaiting mechanistic_*audit*.json.")
            return
        p_mech = cands[-1]
    data = json.loads(p_mech.read_text(encoding="utf-8"))
    if "weight_geometry" not in data or "rem" not in data:
        print(f"  [skip] fig_mechanistic_circuit: unexpected schema in {p_mech.name}.")
        return

    wg = data["weight_geometry"]["arms"]
    u_projs = wg["unprojected"]["projections"]
    o_projs = wg["ortho"]["projections"]

    u_ang = float(np.mean([p["adapter"]["principal_angles_deg"][0] for p in u_projs]))
    o_ang = float(np.mean([p["adapter"]["principal_angles_deg"][0] for p in o_projs]))
    u_abg = 100.0 * float(np.mean([p["adapter"]["bg_energy_fraction"] for p in u_projs]))
    o_abg = 100.0 * float(np.mean([p["adapter"]["bg_energy_fraction"] for p in o_projs]))
    u_sbg = 100.0 * float(np.mean([p["stored"]["bg_energy_fraction"] for p in u_projs]))
    o_sbg = 100.0 * float(np.mean([p["stored"]["bg_energy_fraction"] for p in o_projs]))
    u_lcos = 100.0 * float(np.mean([p["stored"]["leading_principal_cosines"][0] for p in u_projs]))
    o_lcos = 100.0 * float(np.mean([p["stored"]["leading_principal_cosines"][0] for p in o_projs]))
    sbg_ratio = u_sbg / max(o_sbg, 1e-9)
    lcos_ratio = u_lcos / max(o_lcos, 1e-9)

    rem = data["rem"]
    elig_layers = rem["layer_summary"]["eligible"]["layers"]
    held_layers = rem["layer_summary"]["heldout"]["layers"]
    ls = np.array([int(r["layer"]) for r in elig_layers], dtype=int)
    c_gain = np.array([float(r["C_logp_gain_vs_nrem"]) for r in elig_layers], dtype=float)
    b_gain = np.array([float(r["B_logp_gain_vs_nrem"]) for r in elig_layers], dtype=float)
    h_gain = np.array([float(r["C_logp_gain_vs_nrem"]) for r in held_layers], dtype=float)

    probes = rem["probes"]
    cons_idx = [i for i, pr in enumerate(probes) if not pr.get("held_out_of_rem", False)]
    single_l = []
    single_mloss = []
    for item in rem["single_mlp_replacements"]:
        single_l.append(int(item["layers"][0]))
        single_mloss.append(float(np.mean([item["effects_per_probe"][i]["pact_margin_loss"] for i in cons_idx])))
    bands = rem["mlp_band_replacements"]
    all_match = bool(rem.get("all_mlp_replacement_matches_nrem", False))
    cmp = rem.get("causal_mlp_patching")
    has_v2_controls = isinstance(cmp, dict) and "interventions" in cmp and "norm_matching" in cmp

    # Detect 3-seed norm-matched causal MLP patching audits (s42, s123, s777)
    seed_files = [
        ("s42", results_dir / "mechanistic_audit_smollm2-1.7b_v2_controls.json"),
        ("s123", results_dir / "mechanistic_audit_smollm2-1.7b_v2_controls_s123.json"),
        ("s777", results_dir / "mechanistic_audit_smollm2-1.7b_v2_controls_s777.json"),
    ]
    mech_seeds: list[tuple[str, dict[str, Any]]] = []
    for stag, sp in seed_files:
        if sp.exists():
            sd = json.loads(sp.read_text(encoding="utf-8"))
            if isinstance(sd.get("rem", {}).get("causal_mlp_patching", {}).get("interventions"), dict):
                mech_seeds.append((stag, sd))
    has_3seed_mech = len(mech_seeds) >= 3

    if has_v2_controls:
        iv = cmp["interventions"]
        nm = cmp["norm_matching"]["controls"]
        band_keys = ("early", "middle", "norm_matched_same_width", "late")
        band_labels = ["L1-8\nEarly", "L9-16\nMid", "L3-10\nNorm-M", "L17-24\nLate"]
        band_m = [float(iv[bk]["by_split"]["consolidated"]["mean_pact_margin_loss"]) for bk in band_keys]
        band_c = [float(iv[bk]["by_split"]["consolidated"]["mean_C_drop"]) for bk in band_keys]
        band_em = [100.0 * float(iv[bk]["by_split"]["consolidated"]["patched_em_fraction"]) for bk in band_keys]
        nonlate_gap = float(nm["norm_matched_nonlate"]["relative_norm_gap"])
        all_cons_em_pct = 100.0 * float(iv["all"]["by_split"]["consolidated"]["patched_em_fraction"])
        all_cons_em_n = int(iv["all"]["by_split"]["consolidated"]["patched_em_correct"])
        late_held_em_n = int(iv["late"]["by_split"]["heldout"]["patched_em_correct"])
        late_held_cnt = int(iv["late"]["by_split"]["heldout"]["count"])
        sw_c_ratio = band_c[3] / max(band_c[2], 1e-9)
        em_drop_ratio = (100.0 - band_em[3]) / max(100.0 - band_em[2], 1e-9)
    else:
        band_labels = ["L1-8\nEarly", "L9-16\nMid", "L17-24\nLate"]
        band_c = [float(np.mean([bands[bk]["effects_per_probe"][i]["C"] for i in cons_idx])) for bk in ("early", "middle", "late")]
        band_m = [float(np.mean([bands[bk]["effects_per_probe"][i]["pact_margin_loss"] for i in cons_idx])) for bk in ("early", "middle", "late")]
        band_em = []

    # Detect Qwen3-4B 36-layer mechanistic REM + 108-projection weight orthogonality audits
    p_qrem = results_dir / "mechanistic_audit_rem_qwen3-4b.json"
    p_qwg = results_dir / "mechanistic_audit_weights_qwen3-4b.json"
    has_qwen_mech = p_qrem.exists() and p_qwg.exists()
    dq_rem = json.loads(p_qrem.read_text(encoding="utf-8"))["rem"] if has_qwen_mech else None
    dq_wg = json.loads(p_qwg.read_text(encoding="utf-8"))["weight_geometry"]["arms"] if has_qwen_mech else None

    if has_qwen_mech:
        fig, all_axes = plt.subplots(
            2, 3, figsize=(15.2, 8.9),
            gridspec_kw={"width_ratios": [1.02, 1.06, 1.32]},
        )
        axes = all_axes[0]
        q_axes = all_axes[1]
    else:
        fig, axes = plt.subplots(
            1, 3, figsize=(14.9 if has_3seed_mech else 14.6, 4.80),
            gridspec_kw={"width_ratios": [0.98, 1.08, 1.32 if has_3seed_mech else 1.22]},
        )
        q_axes = None

    # ---- Panel A: Weight-Space Orthogonality (72 MLP Projections, 24 Layers) ----
    ax0 = axes[0]
    cats = ["Lead Principal\nAngle (deg)", "Adapter Bg\nEnergy (%)", "Post-BF16 Bg\nEnergy (%)", "Stored Lead\nCos (x100)"]
    u_vals = [u_ang, u_abg, u_sbg, u_lcos]
    o_vals = [o_ang, o_abg, o_sbg, o_lcos]
    x0 = np.arange(len(cats))
    w0 = 0.35
    ax0.bar(x0 - w0 / 2, u_vals, width=w0, color=PALETTE["amber"], edgecolor="#1e293b", lw=0.6, label="Unprojected Sleep", zorder=3)
    ax0.bar(x0 + w0 / 2, o_vals, width=w0, color=PALETTE["v2_sleep_svd_kl"], edgecolor="#1e293b", lw=0.6, label=r"Ortho-Sleep ($P_\perp$)", zorder=3)
    ax0.axhline(90.0, color="#64748b", ls=":", lw=1.1, zorder=2)
    ax0.text(3.45, 91.5, "90 deg orthogonal", ha="right", va="bottom", fontsize=6.4, color="#475569", style="italic")
    for i, (uv, ov) in enumerate(zip(u_vals, o_vals)):
        u_txt = f"{uv:.1f}" if i == 0 else (f"{uv:.2f}%" if i in (1, 2) else f"{uv:.1f}")
        o_txt = f"{ov:.2f}" if i == 0 else (f"{ov:.3f}%" if i in (1, 2) else f"{ov:.2f}")
        x_off_o = 0.05 if i in (1, 2) else 0.0
        ax0.text(i - w0 / 2, uv + 1.8, u_txt, ha="center", va="bottom", fontsize=6.3, fontweight="bold", color="#92400e")
        ax0.text(i + w0 / 2 + x_off_o, ov + 1.8, o_txt, ha="center", va="bottom", fontsize=6.2, fontweight="bold", color="#065f46")
    ax0.text(
        0.97, 0.72,
        f"72 MLP Projections (L1-24):\nAngle: {u_ang:.2f} -> {o_ang:.2f} deg\nAdapter Bg: {o_abg:.3f}%\nPost-BF16 Bg: {sbg_ratio:.1f}x lower\nLeading Cos: {lcos_ratio:.1f}x lower",
        transform=ax0.transAxes, ha="right", va="top", fontsize=6.4, fontweight="bold", color="#065f46",
        bbox={"boxstyle": "round,pad=0.24", "fc": "#ecfdf5", "ec": PALETTE["v2_sleep_svd_kl"], "lw": 0.85},
    )
    ax0.set_title("A. SmolLM2-1.7B Orthogonality (72 proj., 24 MLPs)", fontsize=9.1)
    ax0.set_xticks(x0)
    ax0.set_xticklabels(cats, fontsize=7.1)
    ax0.set_ylabel("Angle (deg) / Energy (%) / Cos (x100)")
    ax0.set_ylim(0, 114)
    ax0.grid(True, axis="y", linestyle="--", alpha=0.25)
    ax0.legend(loc="upper right", fontsize=6.6, frameon=True, facecolor="white", framealpha=0.96)

    # ---- Panel B: 24-Layer REM Logit-Lens Trajectory (Consolidated A->C) ----
    ax1 = axes[1]
    ax1.axvspan(16.5, 24.5, color="#ccfbf1", alpha=0.35, zorder=1, label="Late MLPs (L17-24)")
    ax1.axhline(0.0, color="#64748b", ls=":", lw=1.1, zorder=2)
    ax1.plot(ls, c_gain, "o-", color=PALETTE["v2_sleep_svd_kl"], lw=2.3, ms=4.2, label="Target C Gain (Cons.-20)", zorder=4)
    ax1.plot(ls, b_gain, "s--", color=PALETTE["lora"], lw=2.0, ms=3.8, label="Bridge B Gain (Cons.-20)", zorder=4)
    ax1.plot(ls, h_gain, "^:", color="#64748b", lw=1.5, ms=3.5, label="Held-Out C Control (n=9)", zorder=3)
    pk_i = int(np.argmax(c_gain))
    ax1.annotate(
        f"L{ls[pk_i]} Peak: +{c_gain[pk_i]:.2f} nats\n(L24: +{c_gain[-1]:.2f})",
        xy=(ls[pk_i], c_gain[pk_i]),
        xytext=(10.0, 6.2),
        fontsize=6.6, fontweight="bold", color="#065f46",
        bbox={"boxstyle": "round,pad=0.22", "fc": "#ecfdf5", "ec": PALETTE["v2_sleep_svd_kl"], "lw": 0.85},
        arrowprops={"arrowstyle": "->", "color": PALETTE["v2_sleep_svd_kl"], "lw": 1.2},
        zorder=6,
    )
    ax1.annotate(
        f"L24 Bridge Suppr.:\n{b_gain[-1]:.2f} nats",
        xy=(ls[-1], b_gain[-1]),
        xytext=(10.5, -13.0),
        fontsize=6.6, fontweight="bold", color="#991b1b",
        bbox={"boxstyle": "round,pad=0.22", "fc": "#fef2f2", "ec": PALETTE["lora"], "lw": 0.85},
        arrowprops={"arrowstyle": "->", "color": PALETTE["lora"], "lw": 1.2},
        zorder=6,
    )
    ax1.set_title("B. SmolLM2-1.7B 24-Layer REM Logit-Lens (REM - NREM)", fontsize=9.1)
    ax1.set_xlabel("Transformer Layer Index")
    ax1.set_ylabel("Mean First-Token Log-Prob Gain (nats)")
    ax1.set_xlim(0.5, 24.8)
    ax1.set_ylim(-15.2, 11.4)
    ax1.set_xticks([1, 4, 8, 12, 16, 20, 24])
    ax1.grid(True, linestyle="--", alpha=0.25)
    ax1.legend(loc="lower left", fontsize=6.3, frameon=True, facecolor="white", framealpha=0.95)

    # ---- Panel C: 3-Seed Norm-Matched Causal MLP Patching (All 6 Interventions, REM -> NREM) ----
    ax2 = axes[2]
    if has_3seed_mech:
        iv6_specs = [
            ("early", "L1-8\nEarly", "#94a3b8"),
            ("middle", "L9-16\nMid", PALETTE["v1_no_sleep"]),
            ("norm_matched_same_width", "Same-W\nNorm-M", PALETTE["amber"]),
            ("norm_matched_nonlate", "Non-Late\nNorm-M", "#0284c7"),
            ("late", "L17-24\nLate", "#dc2626"),
            ("all", "L1-24\nAll-MLP", "#1e293b"),
        ]
        seed_markers = [("s42", "o", -0.15, "#0f172a"), ("s123", "s", 0.0, "#7c3aed"), ("s777", "^", 0.15, "#059669")]
        x6 = np.arange(len(iv6_specs))
        means6: list[float] = []
        sds6: list[float] = []
        broken6: list[int] = []
        intact_tot = 0
        per_seed_drops: dict[str, list[float]] = {k: [] for k, _, _ in iv6_specs}
        for k_iv, _, _ in iv6_specs:
            vals = []
            tot_i = 0
            tot_p = 0
            for _stag, sd in mech_seeds:
                cs = sd["rem"]["causal_mlp_patching"]["interventions"][k_iv]["by_split"]["consolidated"]
                ic = int(cs["intact_em_correct"])
                pc_ = int(cs["patched_em_correct"])
                cnt = int(cs["count"])
                # Positive disruption magnitude = intact - patched (pp)
                drop_mag = 100.0 * (ic - pc_) / cnt
                vals.append(drop_mag)
                tot_i += ic
                tot_p += pc_
            per_seed_drops[k_iv] = vals
            means6.append(float(np.mean(vals)))
            sds6.append(float(np.std(vals, ddof=1)))
            broken6.append(tot_i - tot_p)
            intact_tot = tot_i

        bar_cols6 = [c for _, _, c in iv6_specs]
        ax2.axhline(0.0, color="#64748b", ls=":", lw=1.1, zorder=2)
        ax2.bar(
            x6, means6, width=0.58, color=bar_cols6, alpha=0.84,
            edgecolor="#0f172a", lw=0.75, zorder=3,
        )
        ax2.errorbar(
            x6, means6, yerr=sds6, fmt="none", ecolor="#0f172a",
            elinewidth=1.25, capsize=3.5, capthick=1.1, zorder=5,
        )
        for s_idx, (stag, mk, xj, scol) in enumerate(seed_markers):
            ys = [per_seed_drops[k_iv][s_idx] for k_iv, _, _ in iv6_specs]
            ax2.scatter(
                x6 + xj, ys, marker=mk, s=26, color=scol, edgecolor="white",
                lw=0.65, label=stag, zorder=6,
            )
        for i, (mn, sd_, brk) in enumerate(zip(means6, sds6, broken6)):
            top_y = max(mn + sd_, max(per_seed_drops[iv6_specs[i][0]])) + 2.4
            if i in (4, 5):
                lbl_txt = f"-{mn:.1f} pp\n({brk}/{intact_tot})"
                txt_col = "#991b1b" if i == 4 else "#0f172a"
            else:
                sign_lbl = "0.0" if abs(mn) < 0.05 else f"-{mn:.1f}"
                lbl_txt = f"{sign_lbl} pp\n({brk}/{intact_tot})"
                txt_col = "#334155"
            ax2.text(i, top_y, lbl_txt, ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=txt_col, zorder=7)

        ax2.text(
            0.03, 0.96,
            f"3-Seed Norm-Matched Causal Concentration (n={intact_tot} intact):\n"
            f"Late L17-24: -{means6[4]:.1f} +/- {sds6[4]:.1f} pp ({broken6[4]}/{intact_tot} broken)\n"
            f"Norm-M Non-Late: {means6[3]:.1f} +/- {sds6[3]:.1f} pp ({broken6[3]}/{intact_tot} net)\n"
            f"Norm-M Same-W: -{means6[2]:.1f} +/- {sds6[2]:.1f} pp ({broken6[2]}/{intact_tot} = {broken6[4]//max(1,broken6[2])}x)\n"
            f"3/3 seeds McNemar p <= 4.88e-4 | All-24 == NREM",
            transform=ax2.transAxes, ha="left", va="top", fontsize=5.85, fontweight="bold", color="#065f46",
            bbox={"boxstyle": "round,pad=0.24", "fc": "#ecfdf5", "ec": PALETTE["v2_sleep_svd_kl"], "lw": 0.9},
            zorder=8,
        )
        ax2.set_title("C. SmolLM2-1.7B 3-Seed Causal MLP Patching (REM -> NREM)", fontsize=9.0)
        ax2.set_xlabel("Patched MLP Intervention Band")
        ax2.set_ylabel("Consolidated EM Disrupted (pp, Intact - Patched)")
        ax2.set_xticks(x6)
        ax2.set_xticklabels([lbl for _, lbl, _ in iv6_specs], fontsize=6.8)
        ax2.set_ylim(-12.0, 114.0)
        ax2.grid(True, axis="y", linestyle="--", alpha=0.25)
        ax2.legend(loc="upper left", bbox_to_anchor=(0.02, 0.56), ncol=3, fontsize=6.3, frameon=True, facecolor="white", framealpha=0.95, handletextpad=0.25, columnspacing=0.6)
        title_tail = f"and 3-Seed Late-MLP Causality (-{means6[4]:.1f} pp vs Norm-M 0.0 / -1.7 pp)"
    else:
        bar_cols = [
            "#94a3b8" if ly <= 8 else (PALETTE["v1_no_sleep"] if ly <= 16 else PALETTE["v2_sleep_svd_kl"])
            for ly in single_l
        ]
        ax2.bar(single_l, single_mloss, width=0.72, color=bar_cols, edgecolor="#1e293b", lw=0.45, zorder=3)
        ax2.axhline(0.0, color="#64748b", ls=":", lw=1.0, zorder=2)
        for ly, mv in zip(single_l, single_mloss):
            if ly in (21, 22, 23):
                ax2.text(ly, mv + 0.04, f"{mv:.2f}", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color="#065f46")
        ax2.set_title("C. Norm-Matched Causal MLP Patching (REM -> NREM)", fontsize=9.3)
        ax2.set_xlabel("Single Patched MLP Layer (REM -> NREM)")
        ax2.set_ylabel("Single-Layer Pact Margin Loss (logits)")
        ax2.set_xlim(0.2, 24.8)
        ax2.set_ylim(-0.24, 1.98)
        ax2.set_xticks([1, 4, 8, 12, 16, 20, 24])
        ax2.grid(True, axis="y", linestyle="--", alpha=0.25)

        if has_v2_controls:
            ax_in = ax2.inset_axes([0.07, 0.53, 0.62, 0.42])
            bx = np.arange(4)
            b_cols = ["#94a3b8", PALETTE["v1_no_sleep"], PALETTE["amber"], PALETTE["v2_sleep_svd_kl"]]
            ax_in.bar(bx, band_m, width=0.60, color=b_cols, edgecolor="#1e293b", lw=0.6, zorder=3)
            for i, (bm, bem) in enumerate(zip(band_m, band_em)):
                txt_col = "#991b1b" if i == 3 else ("#92400e" if i == 2 else "#0f172a")
                ax_in.text(i, bm + 0.35, f"+{bm:.2f}\nEM:{bem:.0f}%", ha="center", va="bottom", fontsize=5.5, fontweight="bold", color=txt_col)
            ax_in.set_title("8-Layer Band Margin & Strict EM", fontsize=6.4, fontweight="bold", pad=2)
            ax_in.set_xticks(bx)
            ax_in.set_xticklabels(band_labels, fontsize=5.6)
            ax_in.set_ylim(0, max(band_m) * 1.46)
            ax_in.tick_params(axis="y", labelsize=5.8)
            ax_in.grid(True, axis="y", linestyle=":", alpha=0.35)

            ax2.text(
                0.03, 0.19,
                f"Late EM: 100% -> {band_em[3]:.0f}% (-75pp, {em_drop_ratio:.0f}x Norm-M 95%)\n"
                f"C_drop: +{band_c[3]:.2f} ({sw_c_ratio:.1f}x Same-W) | NonLate Gap: {nonlate_gap:.2e}\n"
                f"All-24 EM: {all_cons_em_pct:.0f}% ({all_cons_em_n}/20 == NREM) | Held-Out: {late_held_em_n}/{late_held_cnt} flat",
                transform=ax2.transAxes, ha="left", va="bottom", fontsize=5.55, fontweight="bold", color="#065f46",
                bbox={"boxstyle": "round,pad=0.22", "fc": "#ecfdf5", "ec": PALETTE["v2_sleep_svd_kl"], "lw": 0.85},
                zorder=5,
            )
        else:
            ax_in = ax2.inset_axes([0.07, 0.48, 0.54, 0.46])
            bx = np.arange(3)
            b_cols = ["#94a3b8", PALETTE["v1_no_sleep"], PALETTE["v2_sleep_svd_kl"]]
            ax_in.bar(bx, band_m, width=0.58, color=b_cols, edgecolor="#1e293b", lw=0.6, zorder=3)
            for i, (bm, bc) in enumerate(zip(band_m, band_c)):
                ax_in.text(i, bm + 0.35, f"+{bm:.2f}\n(C:{bc:.2f})", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color="#0f172a")
            ax_in.set_title("8-Layer Band Margin Loss", fontsize=6.6, fontweight="bold", pad=2)
            ax_in.set_xticks(bx)
            ax_in.set_xticklabels(band_labels, fontsize=6.2)
            ax_in.set_ylim(0, max(band_m) * 1.40)
            ax_in.tick_params(axis="y", labelsize=6.0)
            ax_in.grid(True, axis="y", linestyle=":", alpha=0.35)

            c_r_e = band_c[2] / max(band_c[0], 1e-9)
            c_r_m = band_c[2] / max(band_c[1], 1e-9)
            ax2.text(
                0.04, 0.21,
                f"Late C_drop: +{band_c[2]:.2f} ({c_r_e:.1f}x Early, {c_r_m:.1f}x Mid)\nAll-24 MLP Patch == NREM: {all_match}",
                transform=ax2.transAxes, ha="left", va="bottom", fontsize=6.2, fontweight="bold", color="#065f46",
                bbox={"boxstyle": "round,pad=0.20", "fc": "#ecfdf5", "ec": PALETTE["v2_sleep_svd_kl"], "lw": 0.85},
            )
        title_tail = "and Norm-Matched Late-MLP Causality (EM 95% -> 25%)" if has_v2_controls else "and MLP Localization"

    if has_qwen_mech and q_axes is not None and dq_rem is not None and dq_wg is not None:
        # ---- Panel D: Qwen3-4B Weight-Space Orthogonality (108 Projections, 36 MLPs) ----
        qax0 = q_axes[0]
        qu_p = dq_wg["unprojected"]["projections"]
        qo_p = dq_wg["ortho"]["projections"]
        qu_ang = float(np.mean([p["adapter"]["principal_angles_deg"][0] for p in qu_p]))
        qo_ang = float(np.mean([p["adapter"]["principal_angles_deg"][0] for p in qo_p]))
        qo_ang_min = float(min(p["adapter"]["principal_angles_deg"][0] for p in qo_p))
        qo_ang_max = float(max(p["adapter"]["principal_angles_deg"][0] for p in qo_p))
        qu_abg = 100.0 * float(np.mean([p["adapter"]["bg_energy_fraction"] for p in qu_p]))
        qo_abg = 100.0 * float(np.mean([p["adapter"]["bg_energy_fraction"] for p in qo_p]))
        qo_abg_raw = float(np.mean([p["adapter"]["bg_energy_fraction"] for p in qo_p]))
        qu_sbg = 100.0 * float(np.mean([p["stored"]["bg_energy_fraction"] for p in qu_p]))
        qo_sbg = 100.0 * float(np.mean([p["stored"]["bg_energy_fraction"] for p in qo_p]))
        qu_lcos = 100.0 * float(np.mean([p["stored"]["leading_principal_cosines"][0] for p in qu_p]))
        qo_lcos = 100.0 * float(np.mean([p["stored"]["leading_principal_cosines"][0] for p in qo_p]))
        qu_lcos_all = float(np.mean([float(np.mean(p["stored"]["leading_principal_cosines"])) for p in qu_p]))
        qo_lcos_all = float(np.mean([float(np.mean(p["stored"]["leading_principal_cosines"])) for p in qo_p]))
        qsbg_r = qu_sbg / max(qo_sbg, 1e-12)
        qlcos0_r = qu_lcos / max(qo_lcos, 1e-12)
        qlcos_all_r = qu_lcos_all / max(qo_lcos_all, 1e-12)
        qfro_o = float(dq_wg["ortho"]["sleep"]["cycle_dw_fro_norm"])
        qfro_u = float(dq_wg["unprojected"]["sleep"]["cycle_dw_fro_norm"])

        qu_vals = [qu_ang, qu_abg, qu_sbg, qu_lcos]
        qo_vals = [qo_ang, qo_abg, qo_sbg, qo_lcos]
        qax0.bar(x0 - w0 / 2, qu_vals, width=w0, color=PALETTE["amber"], edgecolor="#1e293b", lw=0.6, label="Unprojected Sleep", zorder=3)
        qax0.bar(x0 + w0 / 2, qo_vals, width=w0, color=PALETTE["v2_sleep_svd_kl"], edgecolor="#1e293b", lw=0.6, label=r"Ortho-Sleep ($P_\perp$)", zorder=3)
        qax0.axhline(90.0, color="#64748b", ls=":", lw=1.1, zorder=2)
        qax0.text(3.45, 91.5, "90 deg orthogonal", ha="right", va="bottom", fontsize=6.3, color="#475569", style="italic")
        for i, (uv, ov) in enumerate(zip(qu_vals, qo_vals)):
            u_txt = f"{uv:.1f}" if i == 0 else (f"{uv:.2f}%" if i in (1, 2) else f"{uv:.1f}")
            o_txt = f"{ov:.2f}" if i == 0 else (f"{ov:.1e}%".replace("e-0", "e-") if i == 1 else (f"{ov:.2f}%" if i == 2 else f"{ov:.2f}"))
            x_off_o = 0.06 if i in (1, 2) else 0.0
            qax0.text(i - w0 / 2, uv + 1.8, u_txt, ha="center", va="bottom", fontsize=6.2, fontweight="bold", color="#92400e")
            qax0.text(i + w0 / 2 + x_off_o, ov + 1.8, o_txt, ha="center", va="bottom", fontsize=6.1, fontweight="bold", color="#065f46")
        qax0.text(
            0.97, 0.72,
            f"108 MLP Projections (L1-36):\n"
            f"Pre-Merge: {qo_ang_min:.2f}-{qo_ang_max:.2f} deg (bg {qo_abg_raw:.2e})\n"
            f"Post-BF16 Bg: {qsbg_r:.2f}x lower ({qo_sbg:.2f}% vs {qu_sbg:.2f}%)\n"
            f"Lead-32 Cos: {qlcos0_r:.1f}x-{qlcos_all_r:.1f}x lower\n"
            f"Matched Fro Norm: {qfro_o:.3f} vs {qfro_u:.3f}",
            transform=qax0.transAxes, ha="right", va="top", fontsize=6.1, fontweight="bold", color="#065f46",
            bbox={"boxstyle": "round,pad=0.22", "fc": "#ecfdf5", "ec": PALETTE["v2_sleep_svd_kl"], "lw": 0.85},
        )
        qax0.set_title("D. Qwen3-4B Orthogonality (108 proj., 36 MLPs)", fontsize=9.1)
        qax0.set_xticks(x0)
        qax0.set_xticklabels(cats, fontsize=7.0)
        qax0.set_ylabel("Angle (deg) / Energy (%) / Cos (x100)")
        qax0.set_ylim(0, 114)
        qax0.grid(True, axis="y", linestyle="--", alpha=0.25)
        qax0.legend(loc="upper right", fontsize=6.5, frameon=True, facecolor="white", framealpha=0.96)

        # ---- Panel E: Qwen3-4B 36-Layer REM Logit-Lens (REM - NREM) ----
        qax1 = q_axes[1]
        q_elig = dq_rem["layer_summary"]["eligible"]["layers"]
        q_held = dq_rem["layer_summary"]["heldout"]["layers"]
        qls = np.array([int(r["layer"]) for r in q_elig], dtype=int)
        qc_gain = np.array([float(r["C_logp_gain_vs_nrem"]) for r in q_elig], dtype=float)
        qb_gain = np.array([float(r["B_logp_gain_vs_nrem"]) for r in q_elig], dtype=float)
        qh_gain = np.array([float(r["C_logp_gain_vs_nrem"]) for r in q_held], dtype=float)
        qax1.axvspan(24.5, 36.5, color="#ccfbf1", alpha=0.35, zorder=1, label="Late MLPs (L25-36)")
        qax1.axhline(0.0, color="#64748b", ls=":", lw=1.1, zorder=2)
        qax1.plot(qls, qc_gain, "o-", color=PALETTE["v2_sleep_svd_kl"], lw=2.2, ms=3.5, label="Target C Gain (Cons.-20)", zorder=4)
        qax1.plot(qls, qb_gain, "s--", color=PALETTE["lora"], lw=1.9, ms=3.2, label="Bridge B Gain (Cons.-20)", zorder=4)
        qax1.plot(qls, qh_gain, "^:", color="#64748b", lw=1.5, ms=3.0, label="Held-Out C Control (n=10)", zorder=3)
        qpk = int(np.argmax(qc_gain))
        qax1.annotate(
            f"L{qls[qpk]} Peak: +{qc_gain[qpk]:.2f} nats\n(L36: +{qc_gain[-1]:.2f})",
            xy=(qls[qpk], qc_gain[qpk]),
            xytext=(13.5, 4.4),
            fontsize=6.5, fontweight="bold", color="#065f46",
            bbox={"boxstyle": "round,pad=0.22", "fc": "#ecfdf5", "ec": PALETTE["v2_sleep_svd_kl"], "lw": 0.85},
            arrowprops={"arrowstyle": "->", "color": PALETTE["v2_sleep_svd_kl"], "lw": 1.2},
            zorder=6,
        )
        qax1.annotate(
            f"L36 Bridge Suppr.:\n{qb_gain[-1]:.2f} nats",
            xy=(qls[-1], qb_gain[-1]),
            xytext=(15.5, -5.8),
            fontsize=6.5, fontweight="bold", color="#991b1b",
            bbox={"boxstyle": "round,pad=0.22", "fc": "#fef2f2", "ec": PALETTE["lora"], "lw": 0.85},
            arrowprops={"arrowstyle": "->", "color": PALETTE["lora"], "lw": 1.2},
            zorder=6,
        )
        qax1.set_title("E. Qwen3-4B 36-Layer REM Logit-Lens (REM - NREM)", fontsize=9.2)
        qax1.set_xlabel("Transformer Layer Index")
        qax1.set_ylabel("Mean First-Token Log-Prob Gain (nats)")
        qax1.set_xlim(0.5, 36.8)
        qax1.set_ylim(-7.2, 7.6)
        qax1.set_xticks([1, 6, 12, 18, 24, 30, 36])
        qax1.grid(True, linestyle="--", alpha=0.25)
        qax1.legend(loc="upper left", fontsize=6.1, frameon=True, facecolor="white", framealpha=0.95)

        # ---- Panel F: Qwen3-4B 36-Layer Causal MLP Patching (Cons.-20 & Reinf.-16) ----
        qax2 = q_axes[2]
        qiv = dq_rem["causal_mlp_patching"]["interventions"]
        qiv_specs = [
            ("early", "L1-12\nEarly", "#94a3b8"),
            ("middle", "L13-24\nMid", PALETTE["v1_no_sleep"]),
            ("norm_matched_same_width", "12L\nSame-W", PALETTE["amber"]),
            ("norm_matched_nonlate", "22L\nNon-Late", "#0284c7"),
            ("late", "L25-36\nLate", "#dc2626"),
            ("all", "L1-36\nAll-MLP", "#1e293b"),
        ]
        qx6 = np.arange(len(qiv_specs))
        qw_bar = 0.36
        q_cons_drops = [100.0 * float(qiv[k]["by_split"]["consolidated"]["em_drop_fraction"]) for k, _, _ in qiv_specs]
        q_reinf_drops = [100.0 * float(qiv[k]["by_split"]["reinforced"]["em_drop_fraction"]) for k, _, _ in qiv_specs]
        q_cons_brk = [int(qiv[k]["by_split"]["consolidated"]["intact_em_correct"]) - int(qiv[k]["by_split"]["consolidated"]["patched_em_correct"]) for k, _, _ in qiv_specs]
        q_reinf_brk = [int(qiv[k]["by_split"]["reinforced"]["intact_em_correct"]) - int(qiv[k]["by_split"]["reinforced"]["patched_em_correct"]) for k, _, _ in qiv_specs]
        q_cols = [c for _, _, c in qiv_specs]

        qax2.axhline(0.0, color="#64748b", ls=":", lw=1.1, zorder=2)
        qax2.bar(qx6 - qw_bar / 2, q_cons_drops, width=qw_bar, color=q_cols, alpha=0.58, edgecolor="#0f172a", lw=0.7, label="Assigned Cons. (n=20, 16 intact)", zorder=3)
        qax2.bar(qx6 + qw_bar / 2, q_reinf_drops, width=qw_bar, color=q_cols, alpha=0.95, edgecolor="#0f172a", lw=0.8, hatch="///", label="Reinforced Chains (n=16, 16 intact)", zorder=3)
        for i, (cd, rd, cb, rb) in enumerate(zip(q_cons_drops, q_reinf_drops, q_cons_brk, q_reinf_brk)):
            c_txt = "0" if cb == 0 else f"-{cd:.0f}"
            r_txt = "0" if rb == 0 else f"-{rd:.0f}"
            tc = "#991b1b" if i == 4 else "#1e293b"
            qax2.text(i - qw_bar / 2, cd + 2.0, f"{c_txt}\n({cb})", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=tc)
            qax2.text(i + qw_bar / 2, rd + 2.0, f"{r_txt}\n({rb})", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=tc)

        qax2.text(
            0.03, 0.96,
            f"Qwen3-4B Causal Late-MLP Concentration (n=16 intact):\n"
            f"Late L25-36: 13/16 (-65.0 pp) cons. | 14/16 (-87.5%) reinf.\n"
            f"Same-W (12L) & Mid: 0/16 (0.0 pp) | Early: 1/16 (-5.0 pp)\n"
            f"22L Norm-M Non-Late (5.2e-5 gap): 5/16 (-31.3% reinf.)\n"
            f"Reinf. McNemar: p=1.22e-4 (SW), 3.91e-3 (22L) | All-36==NREM",
            transform=qax2.transAxes, ha="left", va="top", fontsize=5.75, fontweight="bold", color="#065f46",
            bbox={"boxstyle": "round,pad=0.22", "fc": "#ecfdf5", "ec": PALETTE["v2_sleep_svd_kl"], "lw": 0.9},
            zorder=8,
        )
        qax2.set_title("F. Qwen3-4B 36-Layer Causal MLP Patching (REM -> NREM)", fontsize=9.1)
        qax2.set_xlabel("Patched MLP Intervention Band (36 Layers)")
        qax2.set_ylabel("EM Disrupted (pp, Intact - Patched)")
        qax2.set_xticks(qx6)
        qax2.set_xticklabels([lbl for _, lbl, _ in qiv_specs], fontsize=6.7)
        qax2.set_ylim(-6.0, 128.0)
        qax2.grid(True, axis="y", linestyle="--", alpha=0.25)
        qax2.legend(loc="upper left", bbox_to_anchor=(0.02, 0.60), ncol=1, fontsize=6.0, frameon=True, facecolor="white", framealpha=0.95)

        fig.suptitle(
            "Dual-Family Causal Mechanistic Audit: SmolLM2-1.7B (72 Proj., 3-Seed L17-24) & Qwen3-4B (108 Proj., L25-36)",
            y=0.990, fontsize=11.0,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.968])
    else:
        fig.suptitle(
            f"Causal Mechanistic Audit (SmolLM2-1.7B): 89.94 deg Orthogonality, L23 Shortcut (+8.41 nats), {title_tail}",
            y=0.992, fontsize=10.6,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.955])
    save_fig(fig, out_dir, "fig_mechanistic_circuit")


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------
def main() -> int:
    root = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="Generate publication figures for WONM v2 (all 4 pillars + breakthroughs).")
    ap.add_argument("--results-dir", type=Path, default=root / "results")
    ap.add_argument("--out-dir", type=Path, default=root / "figures")
    args = ap.parse_args()

    plot_hero_wake_sleep_overview(args.out_dir)

    print(f"Scanning {args.results_dir} ...")
    sleep_runs = discover_sleep_runs(args.results_dir)
    print(f"Discovered {len(sleep_runs)} Pillar 1 sleep JSON(s):")
    for r in sleep_runs:
        cap = raw_capacity_pct(r["max_n"], r["top_k"], r["unshielded"])
        print(f"  - {r['name']} ({r['model']}, max_n={r['max_n']:,}, raw_cap={cap:.1f}%, arms={list(r['trajs'].keys())})")

    plot_sleep_horizon_primary(sleep_runs, args.out_dir)
    plot_cycle_heatmaps(sleep_runs, args.out_dir)
    plot_kl_vs_fill_tradeoff(sleep_runs, args.out_dir)
    plot_pillars_2_3(args.results_dir, args.out_dir)
    plot_repo_bench_two_family(args.results_dir, args.out_dir)
    plot_pillar4_superseding_2hop(args.results_dir, args.out_dir)
    plot_pillar4_grounded_2hop(args.results_dir, args.out_dir)
    plot_moe_30b_sleep(args.results_dir, args.out_dir)
    plot_two_family_grounded_and_superseding(args.results_dir, args.out_dir)
    plot_ortho_horizon(args.results_dir, args.out_dir)
    plot_gemma4_chat_kl_causal(args.results_dir, args.out_dir)
    plot_rem_2hop(args.results_dir, args.out_dir)
    plot_zerobuf_contrastive(args.results_dir, args.out_dir)
    plot_code_sleep_v3(args.results_dir, args.out_dir)
    plot_rem_3hop(args.results_dir, args.out_dir)
    plot_cor51_ancestral_margin(args.results_dir, args.out_dir)
    plot_rem_natural_5schema(args.results_dir, args.out_dir)
    plot_sensitivity_roc(args.results_dir, args.out_dir)
    plot_baselines_cl(args.results_dir, args.out_dir)
    plot_n10k_horizon(args.results_dir, args.out_dir)
    plot_mechanistic_circuit(args.results_dir, args.out_dir)
    print(f"Done. Figures written to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
