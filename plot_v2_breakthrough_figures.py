#!/usr/bin/env python3
"""
Publication-Grade Hero & Breakthrough Figure Generator for WONM v2
(`plot_v2_breakthrough_figures.py`)
==================================================================

Generates crisp, camera-ready 300 DPI PNG + vector PDF figures directly from
archived JSON logs inside `wonm-v2/results/` without modifying any existing
`fig1`..`fig7` assets from `plot_v2_figures.py`:

  1. `fig0_v2_architecture.{pdf,png}`:
     Unified Dual-Timescale Wake-Sleep WONM v2 Architecture & Theorem Map.
  2. `fig8_v2_moe_chat_kl_and_schema_sleep.{pdf,png}`:
     Landed Breakthrough Showcase:
       - Panel A: 26B GeGLU Hybrid MoE (`google/gemma-4-26B-A4B-it`) Chat-KL
         breakthrough (`39.08% -> 53.82% -> 75.54%`, `0.853` raw / `0.189` chat
         domain KL, `14.95x` Cycle-4 plasticity).
       - Panel B: Breakthrough B Repo Schema Sleep v3.0 (`100.0%` v2 migration
         pytest execution vs `0.0%` NREM / Wake-only / LoRA).
  3. `fig9_v2_ortho_sleep_nullspace.{pdf,png}` (auto-rendered when ortho JSON present):
     Breakthrough A Progressive Null-Space Orthogonal Sleep vs Unconstrained Sleep
     and v1 Rollover across `N = 5,000` (`430%` raw capacity).
  4. `fig10_v2_rem_sleep_2hop.{pdf,png}` (auto-rendered when REM JSON present):
     Breakthrough C Associative REM Sleep 2-Hop Synthesis (`rem_consolidated_20`
     vs `rem_heldout_10`, blind confidence separation, and false-chain control).
  5. `fig11_v2_zerobuf_contrastive.{pdf,png}` (auto-rendered when zerobuf JSON present):
     Breakthrough D Zero-Buffer Contrastive Sleep (`0 B` prompt buffer vs naive
     free dreaming and prompted upper bound).

Usage:
  python3 wonm-v2/plot_v2_breakthrough_figures.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch
import numpy as np


# Okabe-Ito colorblind-safe publication palette
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_TEAL = "#009E73"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_AMBER = "#E69F00"
C_SLATE = "#334155"
C_GRAY = "#64748B"
C_LIGHT = "#F8FAFC"
C_BORDER = "#CBD5E1"


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.labelweight": "bold",
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.12,
        }
    )


def save_both(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_p = out_dir / f"{stem}.pdf"
    png_p = out_dir / f"{stem}.png"
    fig.savefig(pdf_p, format="pdf")
    fig.savefig(png_p, format="png", dpi=300)
    plt.close(fig)
    print(f"[fig] Saved {png_p.name} + {pdf_p.name}")


def _box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    fc: str,
    ec: str,
    title_color: str = "#0F172A",
    lw: float = 1.6,
    title_size: float = 9.2,
    body_size: float = 7.7,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=3,
    )
    ax.add_patch(patch)
    ax.text(
        x + w * 0.5,
        y + h - 0.028,
        title,
        ha="center",
        va="top",
        fontsize=title_size,
        fontweight="bold",
        color=title_color,
        zorder=4,
    )
    ax.text(
        x + w * 0.5,
        y + h - 0.068,
        body,
        ha="center",
        va="top",
        fontsize=body_size,
        color="#1E293B",
        linespacing=1.32,
        zorder=4,
    )


def _arrow(
    ax: plt.Axes,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    color: str = C_SLATE,
    rad: float = 0.0,
    ls: str = "-",
    lw: float = 1.6,
) -> None:
    arr = patches.FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=6.5,head_width=3.8",
        color=color,
        linestyle=ls,
        linewidth=lw,
        zorder=5,
    )
    ax.add_patch(arr)


# ---------------------------------------------------------------------------
# Figure 0: Master Architecture & Unified Theory Diagram
# ---------------------------------------------------------------------------
def plot_fig0_architecture(out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(12.6, 5.8))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Banner title
    ax.text(
        0.5,
        0.965,
        "WONM v2: Dual-Timescale Hippocampal Wake and Neocortical Sleep Consolidation",
        ha="center",
        va="center",
        fontsize=12.5,
        fontweight="bold",
        color="#0F172A",
    )
    ax.text(
        0.5,
        0.922,
        "Overcoming the Finite Write-Once Capacity Wall (Thm. 4) via Sparse Fast Routing, Orthogonal Projection, Schema/REM/Contrastive Sleep, and 100% Slot Recycling",
        ha="center",
        va="center",
        fontsize=8.4,
        color=C_GRAY,
    )

    # Outer stage containers
    stage1 = FancyBboxPatch(
        (0.012, 0.14), 0.242, 0.73,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        facecolor="#EFF6FF", edgecolor=C_BLUE, linewidth=1.3, linestyle="--", zorder=1
    )
    stage2 = FancyBboxPatch(
        (0.282, 0.14), 0.452, 0.73,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        facecolor="#F0FDF4", edgecolor=C_TEAL, linewidth=1.3, linestyle="--", zorder=1
    )
    stage3 = FancyBboxPatch(
        (0.762, 0.14), 0.226, 0.73,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        facecolor="#FFF7ED", edgecolor=C_ORANGE, linewidth=1.3, linestyle="--", zorder=1
    )
    for st in (stage1, stage2, stage3):
        ax.add_patch(st)

    ax.text(0.133, 0.848, "PHASE 1: FAST HIPPOCAMPAL WAKE", ha="center", va="center",
            fontsize=8.3, fontweight="bold", color=C_BLUE, zorder=2)
    ax.text(0.508, 0.848, "PHASE 2: OFFLINE NEOCORTICAL SLEEP (ZERO EXTERNAL LABELS)", ha="center", va="center",
            fontsize=8.3, fontweight="bold", color=C_TEAL, zorder=2)
    ax.text(0.875, 0.848, "PHASE 3: FOLD & WIPE", ha="center", va="center",
            fontsize=8.3, fontweight="bold", color=C_ORANGE, zorder=2)

    # Phase 1 boxes
    _box(
        ax, 0.027, 0.62, 0.212, 0.19,
        "Continual Fact / Code Stream",
        "W items per cycle (e.g. 500 facts)\nCycle fill capped safely:\nrho_cycle = Wk / (q M_slots) < 0.50\n(Lemma 1: avoids cliff regime)",
        fc="white", ec=C_BLUE, title_color=C_BLUE, title_size=8.6, body_size=7.3,
    )
    _box(
        ax, 0.027, 0.38, 0.212, 0.19,
        "Fast Sparse-Column Kernel v2",
        "Frozen-key W_down cols (k=256)\nSparseColLinear + Triton fused SGD\n684x smaller grad buffer (2.6 MB)\n2.95x dense / 2.75x 3D MoE speed",
        fc="white", ec=C_BLUE, title_color=C_BLUE, title_size=8.6, body_size=7.3,
    )
    _box(
        ax, 0.027, 0.165, 0.212, 0.165,
        "Transient Wake Delta",
        "Delta_W_wake in sparse W_down cols\nEconomy SVD seed (rank r = 32-64)\nExact bitwise rollback ledger",
        fc="#DBEAFE", ec=C_BLUE, title_color="#1E3A8A", title_size=8.6, body_size=7.3,
    )
    _arrow(ax, 0.133, 0.62, 0.133, 0.57, C_BLUE)
    _arrow(ax, 0.133, 0.38, 0.133, 0.33, C_BLUE)

    # Phase 2 boxes (4 unified Sleep engines + shared anchor)
    _box(
        ax, 0.298, 0.635, 0.204, 0.178,
        "A. Ortho-Sleep (Thm 1)",
        "Right-project A_l P_perp^(l)\nImmutable V_bg + evolving V_mem\nIn-sketch RMS < 0.10%\nControlled KL across 10+ cycles",
        fc="white", ec=C_TEAL, title_color="#065F46", title_size=8.3, body_size=7.2,
    )
    _box(
        ax, 0.516, 0.635, 0.204, 0.178,
        "B. Schema Sleep (Thm 2)",
        "Self-recalled API cards ->\nsynthetic coding dreams +\nfail-closed AST gate into\njoint (W_gate, W_up, W_down)",
        fc="white", ec=C_TEAL, title_color="#065F46", title_size=8.3, body_size=7.2,
    )
    _box(
        ax, 0.298, 0.42, 0.204, 0.178,
        "C. REM 2-Hop (Thm 3B)",
        "Blind cross-cycle self-probe\nA -> B_hat -> C_hat with\nraw margin/logp gate\n(100% reinforced / 0% heldout)",
        fc="white", ec=C_TEAL, title_color="#065F46", title_size=8.3, body_size=7.2,
    )
    _box(
        ax, 0.516, 0.42, 0.204, 0.178,
        "D. Zero-Buf Sleep (Thm 3A)",
        "0 B archived prompt buffer\nLikelihood-ratio dreaming:\nz_w + gamma (z_w - z_0)\n+ wake-surprise filtering",
        fc="white", ec=C_TEAL, title_color="#065F46", title_size=8.3, body_size=7.2,
    )
    _box(
        ax, 0.298, 0.165, 0.422, 0.205,
        "Unified KL-Anchored Neocortical Consolidation",
        "FP32 rank-r adapters: MLP (dense) or Attention + Shared MLP (30B/26B MoE)\n"
        "Loss: L_CE(self-dreams) + lambda_KL * KL_coarsened(p_0 || p_theta)\n"
        "Exact (K+1)-bin DPI KL (chat-formatted for IT models) + RMS lr scaling\n"
        "Atomic pre-commit finiteness check before any base weight mutation",
        fc="#DCFCE7", ec=C_TEAL, title_color="#064E3B", title_size=8.5, body_size=7.1,
    )

    # Arrows from Wake to Sleep and within Sleep
    _arrow(ax, 0.242, 0.25, 0.295, 0.25, C_SLATE)
    _arrow(ax, 0.400, 0.42, 0.400, 0.372, C_TEAL)
    _arrow(ax, 0.618, 0.42, 0.618, 0.372, C_TEAL)
    _arrow(ax, 0.400, 0.635, 0.400, 0.598, C_TEAL, ls=":")
    _arrow(ax, 0.618, 0.635, 0.618, 0.598, C_TEAL, ls=":")

    # Phase 3 boxes
    _box(
        ax, 0.777, 0.58, 0.196, 0.23,
        "Atomic Neocortical Merge",
        "Merge W <- W + Delta_W_sleep\nONLY if validation passes\nZero extra inference params\nZero latency overhead at test",
        fc="white", ec=C_ORANGE, title_color="#9A3412", title_size=8.5, body_size=7.3,
    )
    _box(
        ax, 0.777, 0.33, 0.196, 0.20,
        "100% Hippocampal Wipe",
        "Revert transient Wake cols\nReset usage_count = 0\nRecalibrate bg_e2 energy\nRestore rho_cycle -> 0%",
        fc="white", ec=C_ORANGE, title_color="#9A3412", title_size=8.5, body_size=7.3,
    )
    _box(
        ax, 0.777, 0.165, 0.196, 0.125,
        "Verified Across 4 Families",
        "Qwen3-4B (430%) | SmolLM2 (460%)\nQwen3-30B MoE | Gemma-4-26B MoE",
        fc="#FFEDD5", ec=C_ORANGE, title_color="#7C2D12", title_size=8.0, body_size=7.0,
    )
    _arrow(ax, 0.722, 0.265, 0.775, 0.68, C_SLATE, rad=-0.09)
    _arrow(ax, 0.875, 0.58, 0.875, 0.53, C_ORANGE)

    # Bottom recycle loop arrow from Wipe back to Cycle m+1
    _arrow(ax, 0.875, 0.162, 0.133, 0.14, C_ORANGE, rad=-0.055, ls="-", lw=1.9)
    ax.text(
        0.505,
        0.062,
        "Cycle m + 1 begins with 0% locked slots  -->  Extended-Horizon Wake-Sleep (Prop. 1)",
        ha="center",
        va="center",
        fontsize=8.6,
        fontweight="bold",
        color="#9A3412",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#FFF7ED", edgecolor=C_ORANGE, linewidth=1.1),
        zorder=6,
    )

    save_both(fig, out_dir, "fig0_v2_architecture")


# ---------------------------------------------------------------------------
# Figure 8: Gemma-4-26B GeGLU MoE Chat-KL + Repo Schema Sleep v3.0 Showcase
# ---------------------------------------------------------------------------
def plot_fig8_moe_chat_kl_and_schema_sleep(results_dir: Path, out_dir: Path) -> None:
    g_raw_p = results_dir / "wonm_sleep_moe_v2_gemma4-26b-a4b_n500_stress.json"
    g_chat_p = results_dir / "wonm_sleep_moe_v2_gemma4-26b-a4b_n500_chat_kl.json"
    repo_v3_p = results_dir / "repo_sleep_v3_qwen_qwen3-4b.json"
    repo_v23_p = results_dir / "repo_bench_v2_3_qwen_qwen3-4b.json"

    if not (g_raw_p.exists() and g_chat_p.exists() and repo_v3_p.exists() and repo_v23_p.exists()):
        print("[fig8] Skipping: missing required Gemma-4 or Repo Sleep v3 JSONs.")
        return

    g_raw = json.loads(g_raw_p.read_text(encoding="utf-8"))
    g_chat = json.loads(g_chat_p.read_text(encoding="utf-8"))
    repo_v3 = json.loads(repo_v3_p.read_text(encoding="utf-8"))
    repo_v23 = json.loads(repo_v23_p.read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(12.8, 4.9))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.08, 1.0], wspace=0.25)

    # --- Panel A: Gemma-4-26B GeGLU MoE Chat-KL vs Raw-WT vs v1 ---
    ax1 = fig.add_subplot(gs[0, 0])
    pts_v1 = g_raw["trajectories"]["v1_moe_hard_c1"]["points"]
    pts_raw = g_raw["trajectories"]["v2_sleep_moe_kl"]["points"]
    pts_chat = g_chat["trajectories"]["v2_sleep_moe_kl"]["points"]

    xs_v1 = [p["n_seen"] for p in pts_v1]
    ys_v1 = [p["new_f1"] for p in pts_v1]
    xs_raw = [p["n_seen"] for p in pts_raw]
    ys_raw = [p["new_f1"] for p in pts_raw]
    xs_chat = [p["n_seen"] for p in pts_chat]
    ys_chat = [p["new_f1"] for p in pts_chat]

    # Demand = 100% raw capacity vertical line
    cap_100 = 91944.0 / 256.0  # 359.16 facts
    ax1.axvline(cap_100, color=C_GRAY, linestyle=":", linewidth=1.3, zorder=1)
    ax1.text(cap_100 - 8, 95.5, "100% raw c=1\ncapacity (t=359)", fontsize=7.5, color=C_GRAY, ha="right", va="top")

    ax1.plot(xs_v1, ys_v1, "o--", color=C_ORANGE, lw=2.0, ms=6.2,
             label=f"v1_moe_hard_c1 (final {ys_v1[-1]:.1f}%, C4={pts_v1[-1]['cycle_f1s']['cycle4_f1']:.1f}%)")
    ax1.plot(xs_raw, ys_raw, "s-.", color=C_AMBER, lw=2.0, ms=6.0,
             label=f"v2 Sleep Raw-WT KL (final {ys_raw[-1]:.1f}%, KL={pts_raw[-1]['wt_kl']:.3f})")
    ax1.plot(xs_chat, ys_chat, "D-", color=C_TEAL, lw=2.6, ms=6.8,
             label=f"v2 Sleep Chat-KL (final {ys_chat[-1]:.1f}%, KL={pts_chat[-1]['wt_kl']:.3f})")

    # Direct endpoint callouts
    ax1.annotate(
        f"{ys_chat[-1]:.2f}%\n(+36.5 pp vs v1\n+21.7 pp vs Raw-WT\nChat KL: {pts_chat[-1]['wt_kl']:.3f})",
        xy=(xs_chat[-1], ys_chat[-1]),
        xytext=(382, 84.5),
        fontsize=7.6,
        fontweight="bold",
        color="#065F46",
        bbox=dict(boxstyle="round,pad=0.28", fc="#ECFDF5", ec=C_TEAL, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.3),
    )
    ax1.annotate(
        f"{ys_v1[-1]:.2f}%",
        xy=(xs_v1[-1], ys_v1[-1]),
        xytext=(445, 43.5),
        fontsize=8.0,
        fontweight="bold",
        color=C_ORANGE,
    )
    ax1.annotate(
        f"{ys_raw[-1]:.2f}%",
        xy=(xs_raw[-1], ys_raw[-1]),
        xytext=(445, 57.5),
        fontsize=8.0,
        fontweight="bold",
        color="#B45309",
    )

    ax1.set_title("A. 26B GeGLU Hybrid MoE (Gemma-4): Chat-Formatted KL Fix")
    ax1.set_xlabel("Sequential Facts Learned (W = 125, 4% Stress Cap -> 139.2% Demand)")
    ax1.set_ylabel("Cumulative New Fact F1 (%)")
    ax1.set_xlim(105, 535)
    ax1.set_ylim(30, 102)
    ax1.set_xticks([125, 250, 375, 500])
    ax1.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.95)

    # --- Panel B: Breakthrough B Repo Schema Sleep v3.0 ---
    ax2 = fig.add_subplot(gs[0, 1])

    def _find_run(runs: list[dict[str, Any]], name: str) -> dict[str, Any]:
        for r in runs:
            if r.get("name") == name:
                return r
        raise KeyError(name)

    r_lora = _find_run(repo_v23["runs"], "lora_r16_1e-4")
    r_wake = _find_run(repo_v23["runs"], "fast_wonm_perlayer_atomic")
    r_nrem = _find_run(repo_v3["runs"], "nrem_sleep_code")
    r_schema = _find_run(repo_v3["runs"], "schema_sleep_code")

    metrics = [
        "v2 Migration\nPytest Pass",
        "v2 Migration\nImport Recall",
        "v2 Zero-Stale\nSymbol Rate",
        "HumanEval\nRetention",
    ]
    vals = {
        "LoRA (r=16, KL=0.104)": [
            r_lora["phase2_v2"]["v2_migration_pct"],
            r_lora["phase2_v2"]["v2_migration_import_recall_pct"],
            r_lora["phase2_v2"]["v2_zero_stale_pct"],
            r_lora["phase2_v2"]["humaneval_ret_pct"],
        ],
        "Wake-Only WONM (KL=0.0014)": [
            r_wake["phase2_v2"]["v2_migration_pct"],
            r_wake["phase2_v2"]["v2_migration_import_recall_pct"],
            r_wake["phase2_v2"]["v2_zero_stale_pct"],
            r_wake["phase2_v2"]["humaneval_ret_pct"],
        ],
        "NREM Sleep WONM (KL=0.0051)": [
            r_nrem["phase2_v2"]["v2_migration_pct"],
            r_nrem["phase2_v2"]["v2_migration_import_recall_pct"],
            r_nrem["phase2_v2"]["v2_zero_stale_pct"],
            r_nrem["phase2_v2"]["humaneval_ret_pct"],
        ],
        "Schema-Sleep WONM (KL=0.0070)": [
            r_schema["phase2_v2"]["v2_migration_pct"],
            r_schema["phase2_v2"]["v2_migration_import_recall_pct"],
            r_schema["phase2_v2"]["v2_zero_stale_pct"],
            r_schema["phase2_v2"]["humaneval_ret_pct"],
        ],
    }
    colors = [C_ORANGE, C_SKY, C_AMBER, C_TEAL]
    x = np.arange(len(metrics))
    w = 0.195

    for idx, ((lbl, ys), col) in enumerate(zip(vals.items(), colors)):
        offset = (idx - 1.5) * w
        bars = ax2.bar(x + offset, ys, width=w, color=col, edgecolor="#1E293B", linewidth=0.5, label=lbl, zorder=3)
        for m_i, (b, val) in enumerate(zip(bars, ys)):
            # Label Schema-Sleep (idx==3) on bars 0, 1, 3 (bar 2 has shared group label)
            show_lbl = (idx == 3 and m_i != 2) or (m_i == 0 and idx == 0) or (m_i == 2 and idx == 0)
            if show_lbl:
                ax2.text(
                    b.get_x() + b.get_width() / 2.0,
                    val + 1.8,
                    f"{val:.0f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.4,
                    fontweight="bold" if idx == 3 else "normal",
                    color="#065F46" if idx == 3 else C_SLATE,
                )
    ax2.text(2.0 + 0.5 * w, 102.0, "100% (all WONM)", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#065F46")

    ax2.annotate(
        "2/2 unseen v2 migrations\nPASS real pytest (vs 0/2 all controls)",
        xy=(0 + 1.5 * w, 100.0),
        xytext=(0.68, 111.5),
        fontsize=7.7,
        fontweight="bold",
        color="#065F46",
        bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec=C_TEAL, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.2),
    )

    ax2.set_title("B. Multi-File Coding Migration (Qwen3-4B): Schema Sleep v3.0")
    ax2.set_ylabel("Score (%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(metrics)
    ax2.set_ylim(0, 125)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95, fontsize=7.6)

    save_both(fig, out_dir, "fig8_v2_moe_chat_kl_and_schema_sleep")


# ---------------------------------------------------------------------------
# Figure 9: Breakthrough A Progressive Null-Space Orthogonal Sleep
# ---------------------------------------------------------------------------
def plot_fig9_ortho_sleep(results_dir: Path, out_dir: Path) -> None:
    ortho_candidates = sorted(results_dir.glob("wonm_ortho_sleep_*.json"))
    base_n5k_p = results_dir / "wonm_sleep_v2_qwen_qwen3-4b_n5000_kl5.json"
    if not ortho_candidates or not base_n5k_p.exists():
        print("[fig9] Skipping: awaiting wonm_ortho_sleep_*.json in results/.")
        return

    ortho_data = json.loads(ortho_candidates[-1].read_text(encoding="utf-8"))
    base_n5k = json.loads(base_n5k_p.read_text(encoding="utf-8"))

    o_traj = ortho_data.get("trajectories", {}).get("v2_ortho_sleep_kl")
    if not o_traj or not o_traj.get("points"):
        print("[fig9] Skipping: no v2_ortho_sleep_kl points in JSON yet.")
        return

    o_pts = o_traj["points"]
    o_sleeps = o_traj.get("sleep_events", [])
    s_pts = base_n5k["trajectories"]["v2_sleep_svd_kl"]["points"]
    r_pts = base_n5k["trajectories"]["v1_soft_rollover"]["points"]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1))

    # Panel A: Exact WikiText KL Trajectory
    ax = axes[0]
    ax.plot([p["n_seen"] for p in r_pts], [p["wt_kl"] for p in r_pts], "s--", color=C_SKY, lw=1.9, ms=4.8,
            label="v1_soft_rollover (97.7% fill)")
    ax.plot([p["n_seen"] for p in s_pts], [p["wt_kl"] for p in s_pts], "^-.", color=C_ORANGE, lw=2.0, ms=5.2,
            label="v2_sleep_svd_kl (unconstrained)")
    ax.plot([p["n_seen"] for p in o_pts], [p["wt_kl"] for p in o_pts], "o-", color=C_TEAL, lw=2.5, ms=5.8,
            label="v2_ortho_sleep_kl (null-space P_perp)")
    ax.set_title("A. Exact WikiText KL Drift (N -> 5,000)")
    ax.set_xlabel("Sequential Facts Learned")
    ax.set_ylabel("Exact WikiText KL Divergence")
    ax.legend(loc="upper left", frameon=True, facecolor="white")

    # Panel B: New F1 and MMLU-285
    ax = axes[1]
    ax.plot([p["n_seen"] for p in s_pts], [p["new_f1"] for p in s_pts], "^-.", color=C_ORANGE, lw=1.9, ms=4.8,
            label="Unconstrained Sleep New F1")
    ax.plot([p["n_seen"] for p in o_pts], [p["new_f1"] for p in o_pts], "o-", color=C_TEAL, lw=2.4, ms=5.5,
            label="Ortho-Sleep New F1")
    ax.plot([p["n_seen"] for p in s_pts], [p["mmlu_acc"] for p in s_pts], "^:", color=C_AMBER, lw=1.5, ms=4.2,
            label="Unconstrained Sleep MMLU-285")
    ax.plot([p["n_seen"] for p in o_pts], [p["mmlu_acc"] for p in o_pts], "D-", color=C_BLUE, lw=2.0, ms=4.8,
            label="Ortho-Sleep MMLU-285")
    ax.set_title("B. New Fact Recall & MMLU Retention")
    ax.set_xlabel("Sequential Facts Learned")
    ax.set_ylabel("Accuracy / F1 (%)")
    ax.set_ylim(68, 92)
    ax.legend(loc="lower left", frameon=True, facecolor="white", fontsize=7.4)

    # Panel C: Normalized In-Sketch RMS Response (Theorem 1 check)
    ax = axes[2]
    if o_sleeps:
        c_idx = [ev["cycle"] for ev in o_sleeps]
        bg_r = [100.0 * float(ev.get("bg_proj_energy_ratio", ev.get("bg_leakage_ratio", ev.get("bg_ratio", 0.0)))) for ev in o_sleeps]
        mem_r = [100.0 * float(ev.get("mem_proj_energy_ratio", ev.get("mem_leakage_ratio", ev.get("mem_ratio", 0.0)))) for ev in o_sleeps]
        ax.plot(c_idx, bg_r, "o-", color=C_BLUE, lw=2.2, ms=5.5, label="Background V_bg RMS (%)")
        ax.plot(c_idx, mem_r, "s-", color=C_PURPLE, lw=2.2, ms=5.5, label="Prior-cycle V_mem RMS (%)")
        ax.axhline(5.0, color=C_ORANGE, ls="--", lw=1.2, label="5.0% AC upper gate")
        ax.set_title("C. Normalized In-Sketch RMS per Sleep (Thm 1)")
        ax.set_xlabel("Sleep Cycle Index m")
        ax.set_ylabel("Normalized In-Sketch RMS (%)")
        ax.set_ylim(0, max(5.5, max(bg_r + mem_r, default=1.0) * 1.35))
        ax.legend(loc="upper right", frameon=True, facecolor="white", fontsize=7.6)

    fig.tight_layout()
    save_both(fig, out_dir, "fig9_v2_ortho_sleep_nullspace")


# ---------------------------------------------------------------------------
# Figure 10: Breakthrough C Associative REM Sleep 2-Hop
# ---------------------------------------------------------------------------
def plot_fig10_rem_2hop(results_dir: Path, out_dir: Path) -> None:
    rem_candidates = sorted(results_dir.glob("rem_sleep_2hop_*.json"))
    if not rem_candidates:
        print("[fig10] Skipping: awaiting rem_sleep_2hop_*.json in results/.")
        return

    data = json.loads(rem_candidates[-1].read_text(encoding="utf-8"))
    arms = data.get("arms", {})
    if "rem_sleep_wonm" not in arms:
        print("[fig10] Skipping: rem_sleep_wonm arm not yet present in REM JSON.")
        return

    order = [a for a in ("lora_mb8", "v1_wonm_no_sleep", "nrem_sleep_only", "rem_sleep_wonm") if a in arms]
    labels = {
        "lora_mb8": "LoRA (mb8)",
        "v1_wonm_no_sleep": "WONM v1\n(No Sleep)",
        "nrem_sleep_only": "NREM Sleep\n(Budget-Matched)",
        "rem_sleep_wonm": "Associative REM\nSleep-WONM",
    }
    colors = {
        "lora_mb8": C_ORANGE,
        "v1_wonm_no_sleep": C_SKY,
        "nrem_sleep_only": C_AMBER,
        "rem_sleep_wonm": C_TEAL,
    }

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.5))

    # Panel A: Core 2-hop EM metrics across arms (reporting consolidated vs heldout separately!)
    ax = axes[0]
    m_keys = [
        ("ab_em", "Hop-1\nA->B EM"),
        ("bc_em", "Hop-2\nB->C EM"),
        ("rem20_direct", "Reinforced-20\nDirect A->C"),
        ("rem20_para", "Reinforced-20\nUnseen Para"),
        ("held10_direct", "Held-Out-10\nDirect A->C"),
    ]
    x = np.arange(len(m_keys))
    w = 0.19

    for idx, arm in enumerate(order):
        fin = arms[arm]["final"]
        splits = fin.get("em_by_rem_split", {})
        c20 = next((v for k, v in splits.items() if k.startswith("rem_consolidated_")), {})
        h10 = next((v for k, v in splits.items() if k.startswith("rem_heldout_")), {})
        ys = [
            float(fin.get("ab_em", 0.0)),
            float(fin.get("bc_em", 0.0)),
            float(c20.get("ac_direct_em", fin.get("ac_direct_em", 0.0))),
            float(c20.get("ac_para_direct_em", fin.get("ac_para_direct_em", 0.0))),
            float(h10.get("ac_direct_em", 0.0)),
        ]
        off = (idx - (len(order) - 1) / 2.0) * w
        bars = ax.bar(x + off, ys, width=w, color=colors[arm], edgecolor="#1E293B", lw=0.5, label=labels[arm], zorder=3)
        for m_i, (b, val) in enumerate(zip(bars, ys)):
            # Avoid overlapping 100% labels across adjacent WONM bars on Hop-1 / Hop-2
            if arm == "rem_sleep_wonm" or (m_i == 0 and arm == "lora_mb8") or (m_i == 1 and arm in ("lora_mb8", "v1_wonm_no_sleep")) or (m_i == 2 and arm == "lora_mb8"):
                ax.text(b.get_x() + b.get_width() / 2.0, val + 1.6, f"{val:.0f}%",
                        ha="center", va="bottom", fontsize=7.2,
                        fontweight="bold" if arm == "rem_sleep_wonm" else "normal",
                        color="#065F46" if arm == "rem_sleep_wonm" else C_SLATE)

    ax.set_title("A. Double-Novel Cross-Cycle 2-Hop EM (Strict Split)")
    ax.set_ylabel("Strict Exact Match (%)")
    ax.set_xticks(x)
    ax.set_xticklabels([m[1] for m in m_keys])
    ax.set_ylim(0, 138)
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, 0.995), ncol=2, frameon=True, facecolor="white", framealpha=0.98, fontsize=7.3)

    # Panel B: Blind Confidence Gate Separation (Mean Hop-2 Min Margin + Mean Hop-2 NLL)
    ax = axes[1]
    rem_ev = arms["rem_sleep_wonm"].get("sleep2_event", {})
    audit = rem_ev.get("rem_audit", {})
    sep = audit.get("dist_separation", {})
    groups = ["True Linked\nChains (n=30)", "Hard Unlinked\nCities (n=25)", "Code/Numeric\nDistractors (n=25)"]
    g_keys = ["true_chains", "hard_city_distractors", "code_distractors"]
    margins = [float((sep.get(gk) or {}).get("mean_margin") or 0.0) for gk in g_keys]
    nlls = [abs(float((sep.get(gk) or {}).get("mean_logp") or 0.0)) for gk in g_keys]
    gx = np.arange(len(groups))

    ax_r = ax.twinx()
    b1 = ax.bar(gx - 0.18, margins, width=0.34, color=C_BLUE, edgecolor="#1E293B", lw=0.6, label="Mean Hop-2 Min Margin (left)", zorder=2)
    b2 = ax_r.bar(gx + 0.18, nlls, width=0.34, color=C_ORANGE, edgecolor="#1E293B", lw=0.6, label="Mean Hop-2 NLL -log p (right)", zorder=2)
    l1 = ax.axhline(2.5, color=C_BLUE, ls="--", lw=1.2, label="Margin gate (>= 2.5)", zorder=3)
    l2 = ax_r.axhline(0.35, color=C_ORANGE, ls=":", lw=1.2, label="NLL gate (<= 0.35)", zorder=3)
    ax_r.spines["top"].set_visible(False)
    ax_r.grid(False)

    for i, (m_v, n_v) in enumerate(zip(margins, nlls)):
        ax.text(i - 0.18, m_v + 0.22, f"{m_v:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_BLUE)
        ax_r.text(i + 0.18, n_v + 0.018, f"{n_v:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_ORANGE)

    fp = audit.get("false_chain_rate_pct")
    jp = audit.get("joint_precision_pct")
    tr = audit.get("true_chain_recall_pct")
    if fp is not None and jp is not None:
        ax_r.text(
            0.98, 0.97,
            f"Recall: {tr:.1f}% (30/30)\nPrecision: {jp:.1f}% (30/33)\nFalse-Chain: {fp:.1f}% (3/50)",
            transform=ax_r.transAxes, ha="right", va="top", fontsize=7.3, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.28", fc="#ECFDF5", ec=C_TEAL, lw=1.0),
            zorder=10,
        )

    ax.set_title("B. Blind Unsupervised Confidence Gate Separation (Thm 3B)")
    ax.set_xticks(gx)
    ax.set_xticklabels(groups)
    ax.set_ylabel("Mean Hop-2 Min Logit Margin", color=C_BLUE)
    ax_r.set_ylabel("Mean Hop-2 NLL (-mean log p)", color=C_ORANGE)
    ax.set_ylim(0, max(margins + [3.5]) * 1.28)
    ax_r.set_ylim(0, max(nlls + [0.45]) * 1.92)
    handles = [b1, b2, l1, l2]
    ax_r.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.17, 0.98), frameon=True, facecolor="white", framealpha=0.98, fontsize=6.9).set_zorder(10)

    fig.tight_layout()
    save_both(fig, out_dir, "fig10_v2_rem_sleep_2hop")


# ---------------------------------------------------------------------------
# Figure 11: Breakthrough D Zero-Buffer Contrastive Sleep
# ---------------------------------------------------------------------------
def plot_fig11_zerobuf(results_dir: Path, out_dir: Path) -> None:
    zb_candidates = sorted(results_dir.glob("zerobuf_sleep_*.json"))
    if not zb_candidates:
        print("[fig11] Skipping: awaiting zerobuf_sleep_*.json in results/.")
        return

    data = json.loads(zb_candidates[-1].read_text(encoding="utf-8"))
    trajs = data.get("trajectories", {})
    if not trajs:
        print("[fig11] Skipping: no trajectories in zerobuf JSON.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3))
    palette = {
        "v1_hard_c1": (C_ORANGE, "o--", "v1_hard_c1 (0 B)"),
        "sleep_naive_free": (C_AMBER, "s-.", "Naive Free Sleep gamma=0 (0 B)"),
        "sleep_zerobuf_contrastive": (C_BLUE, "D-", "Zero-Buf Contrastive gamma=1.2 (0 B)"),
        "sleep_ortho_zerobuf_contrastive": (C_TEAL, "P-", "Ortho + Zero-Buf Contrastive (0 B)"),
        "sleep_prompted_upper": (C_PURPLE, "^:", "Prompted Sleep Upper Bound"),
    }

    for mode, traj in trajs.items():
        pts = traj.get("points", [])
        if not pts:
            continue
        col, fmt, lbl = palette.get(mode, (C_SLATE, "o-", mode))
        xs = [p["n_seen"] for p in pts]
        axes[0].plot(xs, [p["new_f1"] for p in pts], fmt, color=col, lw=2.2, ms=5.6, label=lbl)
        axes[1].plot(xs, [p["wt_kl"] for p in pts], fmt, color=col, lw=2.2, ms=5.6, label=lbl)

    axes[0].set_title("A. Zero-Buffer Contrastive Sleep: New Fact F1")
    axes[0].set_xlabel("Sequential Facts Learned")
    axes[0].set_ylabel("Cumulative New Fact F1 (%)")
    axes[0].legend(loc="best", frameon=True, facecolor="white", fontsize=7.6)

    axes[1].set_title("B. Zero-Buffer Contrastive Sleep: Exact WikiText KL")
    axes[1].set_xlabel("Sequential Facts Learned")
    axes[1].set_ylabel("Exact WikiText KL Divergence")
    axes[1].legend(loc="best", frameon=True, facecolor="white", fontsize=7.6)

    fig.tight_layout()
    save_both(fig, out_dir, "fig11_v2_zerobuf_contrastive")


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate WONM v2 Hero & Breakthrough Figures")
    ap.add_argument("--workdir", default=str(Path(__file__).resolve().parent))
    args = ap.parse_args()

    workdir = Path(args.workdir)
    results_dir = workdir / "results"
    figures_dir = workdir / "figures"

    configure_style()
    plot_fig0_architecture(figures_dir)
    plot_fig8_moe_chat_kl_and_schema_sleep(results_dir, figures_dir)
    plot_fig9_ortho_sleep(results_dir, figures_dir)
    plot_fig10_rem_2hop(results_dir, figures_dir)
    plot_fig11_zerobuf(results_dir, figures_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
