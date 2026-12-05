#!/usr/bin/env python3
"""
Unified Architecture Figure Builder for WONM v2 (Sleep-WONM).

Generates the iconic wide 2-column vector schematic illustrating the complete
Unified WONM v2 2-Timescale Continual Learning & Sleep Consolidation Loop:
  1. Online Wake Phase: Sparse orthogonal top-K slot writes into frozen-size
     MLP/MoE weights with zero base drift (Theorems 1 & 2) and an optional
     literal 0-byte contrastive buffer mode (Theorem 3).
  2. Blind REM Sleep Phase: Same-epoch and cross-epoch weight-only bridge
     probing across clean process boundaries (Theorems 5, 6, 7) paired with
     Theorem 8 Wake-Delta Contrastive Blind Routing isolating newly edited
     ripple edges over stale pretrained trivia.
  3. Orthogonal-Subspace NREM Consolidation Phase: Dual-domain ridge null-space
     projection P_perp protecting V_bg union V_mem (Theorems 1, 4, 9), atomic
     joint merge into the Late-MLP Neocortical Circuit (L17-24 / L25-36), and
     100% Wake slot wipe back to 0% fill for an unbounded lifelong horizon.

Matplotlib is imported lazily inside `_require_plt()` so this module imports
cleanly in bare Python environments without optional plotting dependencies.

Usage:
  python3 wonm-v2/plot_architecture_figure.py
  python3 wonm-v2/plot_architecture_figure.py --out-dir wonm-v2/figures
  python3 wonm-v2/plot_architecture_figure.py --self-test
"""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Colorblind-safe publication palette (Okabe-Ito / Nature-inspired contrast)
# ---------------------------------------------------------------------------
PALETTE: dict[str, str] = {
    # Neutral inks & surfaces
    "bg": "#FFFFFF",
    "ink": "#0F172A",
    "slate": "#334155",
    "muted": "#64748B",
    "border_light": "#CBD5E1",
    "card_white": "#FFFFFF",
    "panel_grey": "#F1F5F9",
    "col_inactive": "#DDE5EE",
    # Phase 1: Online Wake (Cobalt Blue)
    "p1_dark": "#0B4F8A",
    "p1_mid": "#1D6FA5",
    "p1_light": "#EFF6FC",
    "p1_border": "#8CB8DC",
    "p1_pill_bg": "#DCECF9",
    # Phase 2: Blind REM Sleep (Rich Vermilion / Terracotta)
    "p2_dark": "#B5440B",
    "p2_mid": "#D9611E",
    "p2_light": "#FDF4EE",
    "p2_border": "#E8B18B",
    "p2_pill_bg": "#FBE5D6",
    # Theorem 8 Wake-Delta Spotlight (Deep Indigo / Plum)
    "t8_dark": "#4B368C",
    "t8_mid": "#654BB0",
    "t8_light": "#F5F2FC",
    "t8_border": "#B8A9E0",
    "t8_pill_bg": "#E9E3FA",
    # Phase 3: Orthogonal NREM Consolidation (Deep Emerald / Teal)
    "p3_dark": "#0A6C5C",
    "p3_mid": "#118A74",
    "p3_light": "#EDF8F5",
    "p3_border": "#88C9BC",
    "p3_pill_bg": "#D5EFEA",
    # Status / Loop accents
    "loop_bg": "#F8FAFC",
    "loop_border": "#1E293B",
    "reject_bg": "#F1F5F9",
    "reject_fg": "#64748B",
    "reject_bar": "#94A3B8",
    "select_bg": "#D5EFEA",
    "select_fg": "#0A6C5C",
}

_ARCH_RC_PARAMS: dict[str, Any] = {
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.14,
}

_PLT_CACHE: Any = None


def _require_plt() -> Any:
    """Lazily import matplotlib with Agg backend and publication rcParams."""
    global _PLT_CACHE
    if _PLT_CACHE is not None:
        return _PLT_CACHE
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt_mod
        import matplotlib.patches as patches_mod
    except ImportError as exc:
        raise ImportError(
            "matplotlib is required to render the unified architecture figure. "
            "Install it with `pip install matplotlib` or `pip install -e '.[dev]'`."
        ) from exc
    plt_mod.rcParams.update(_ARCH_RC_PARAMS)
    _PLT_CACHE = (plt_mod, patches_mod)
    return _PLT_CACHE


# ---------------------------------------------------------------------------
# Reusable vector drawing primitives
# ---------------------------------------------------------------------------
def _rbox(
    ax: Any,
    patches: Any,
    x: float,
    y: float,
    w: float,
    h: float,
    fc: str,
    ec: str,
    lw: float = 1.1,
    radius: float = 0.65,
    ls: str = "-",
    zorder: int = 2,
    alpha: float = 1.0,
) -> Any:
    box = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={radius}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
        alpha=alpha,
    )
    ax.add_patch(box)
    return box


def _pill(
    ax: Any,
    patches: Any,
    cx: float,
    cy: float,
    w: float,
    h: float,
    text: str,
    fc: str,
    ec: str,
    fg: str,
    fontsize: float = 7.4,
    weight: str = "bold",
    zorder: int = 6,
) -> None:
    _rbox(
        ax,
        patches,
        cx - w / 2.0,
        cy - h / 2.0,
        w,
        h,
        fc=fc,
        ec=ec,
        lw=0.85,
        radius=h * 0.45,
        zorder=zorder,
    )
    ax.text(
        cx,
        cy,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight=weight,
        color=fg,
        zorder=zorder + 1,
    )


def _arrow(
    ax: Any,
    patches: Any,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: str,
    lw: float = 1.9,
    ms: float = 13.0,
    ls: str = "-",
    rad: float = 0.0,
    zorder: int = 8,
) -> None:
    arr = patches.FancyArrowPatch(
        p0,
        p1,
        arrowstyle="-|>",
        mutation_scale=ms,
        linewidth=lw,
        linestyle=ls,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
        zorder=zorder,
    )
    ax.add_patch(arr)


def _draw_padlock(
    ax: Any,
    patches: Any,
    cx: float,
    cy: float,
    scale: float = 1.0,
    color: str = "#0B4F8A",
    zorder: int = 8,
) -> None:
    """Draw a minimal vector padlock icon centered near (cx, cy)."""
    bw = 1.10 * scale
    bh = 0.90 * scale
    arc = patches.Arc(
        (cx, cy + bh * 0.42),
        width=bw * 0.68,
        height=bh * 0.92,
        angle=0,
        theta1=0,
        theta2=180,
        linewidth=1.35 * scale,
        color=color,
        zorder=zorder,
    )
    ax.add_patch(arc)
    _rbox(
        ax,
        patches,
        cx - bw / 2.0,
        cy - bh * 0.55,
        bw,
        bh,
        fc=color,
        ec=color,
        lw=0.6,
        radius=0.16 * scale,
        zorder=zorder + 1,
    )
    ax.add_patch(
        patches.Circle((cx, cy - bh * 0.08), radius=0.14 * scale, fc="#FFFFFF", ec="none", zorder=zorder + 2)
    )


# ---------------------------------------------------------------------------
# Phase drawers
# ---------------------------------------------------------------------------
def _draw_phase1_wake(ax: Any, patches: Any) -> None:
    x0, y0, w, h = 1.0, 9.2, 29.4, 34.4
    # Outer card
    _rbox(ax, patches, x0, y0, w, h, fc=PALETTE["p1_light"], ec=PALETTE["p1_dark"], lw=1.75, radius=0.95, zorder=1)
    # Header banner
    _rbox(ax, patches, x0 + 0.75, y0 + h - 4.45, w - 1.5, 3.75, fc=PALETTE["p1_dark"], ec="none", radius=0.6, zorder=3)
    ax.text(
        x0 + w / 2.0,
        y0 + h - 1.85,
        "1. WAKE: TRANSIENT STATE",
        ha="center",
        va="center",
        fontsize=10.6,
        fontweight="bold",
        color="#FFFFFF",
        zorder=4,
    )
    ax.text(
        x0 + w / 2.0,
        y0 + h - 3.45,
        "Fast Sparse Episodic Column Indexing",
        ha="center",
        va="center",
        fontsize=8.3,
        color="#DBEAFE",
        zorder=4,
    )

    # Theorem pills row (generous inner padding)
    _pill(
        ax, patches,
        x0 + 9.05, y0 + h - 5.75, 16.1, 1.85,
        "Thm 1 & 2 · 0 Drift if Overlap=0",
        fc=PALETTE["p1_pill_bg"], ec=PALETTE["p1_mid"], fg=PALETTE["p1_dark"], fontsize=7.15,
    )
    _pill(
        ax, patches,
        x0 + 23.15, y0 + h - 5.75, 10.6, 1.85,
        "Thm 3 · 0 B Buffer",
        fc=PALETTE["p1_pill_bg"], ec=PALETTE["p1_mid"], fg=PALETTE["p1_dark"], fontsize=7.2,
    )

    # --- Sub-Card 1A: Sparse Top-K Slot Writes ---
    sx, sy, sw, sh = x0 + 1.0, 21.1, w - 2.0, 15.3
    _rbox(ax, patches, sx, sy, sw, sh, fc=PALETTE["card_white"], ec=PALETTE["p1_border"], lw=1.1, radius=0.6, zorder=2)
    ax.text(
        sx + sw / 2.0, sy + sh - 1.25,
        "Sparse Top-K Slot Writes (Frozen-Size MLP)",
        ha="center", va="center", fontsize=8.45, fontweight="bold", color=PALETTE["p1_dark"], zorder=4,
    )

    # Left mini-box: Frozen Keys (W_g, W_u)
    fx, fy, fw, fh = sx + 0.85, sy + 5.35, 7.6, 7.35
    _rbox(ax, patches, fx, fy, fw, fh, fc=PALETTE["panel_grey"], ec=PALETTE["border_light"], lw=0.95, radius=0.45, zorder=3)
    _draw_padlock(ax, patches, fx + fw / 2.0, fy + fh - 1.55, scale=0.88, color=PALETTE["p1_dark"], zorder=6)
    ax.text(fx + fw / 2.0, fy + 3.8, r"$(W_g, W_u)$", ha="center", va="center", fontsize=8.4, fontweight="bold", color=PALETTE["ink"], zorder=5)
    ax.text(fx + fw / 2.0, fy + 2.25, "Frozen Keys", ha="center", va="center", fontsize=7.4, fontweight="bold", color=PALETTE["slate"], zorder=5)
    ax.text(fx + fw / 2.0, fy + 0.95, r"$\mathrm{KL} < 0.005$", ha="center", va="center", fontsize=7.25, color=PALETTE["p1_dark"], zorder=5)

    # Right matrix graphic: W_down columns
    mx, my, mw, mh = sx + 9.25, sy + 5.35, 17.3, 7.35
    _rbox(ax, patches, mx, my, mw, mh, fc="#F8FAFC", ec=PALETTE["p1_border"], lw=0.95, radius=0.45, zorder=3)
    ax.text(
        mx + mw / 2.0, my + mh - 1.0,
        r"Native $W_{\mathrm{down}}$ Columns ($Wk < K$)",
        ha="center", va="center", fontsize=7.6, fontweight="bold", color=PALETTE["ink"], zorder=5,
    )

    n_cols = 13
    active_cols = {2, 5, 9, 11}
    pad_l = 0.85
    col_span = mw - 2 * pad_l
    col_step = col_span / n_cols
    col_w = col_step * 0.72
    col_h = 3.95
    col_y = my + 1.65
    for idx in range(n_cols):
        cx_bar = mx + pad_l + idx * col_step + (col_step - col_w) / 2.0
        is_act = idx in active_cols
        fc_c = PALETTE["p1_mid"] if is_act else PALETTE["col_inactive"]
        ec_c = PALETTE["p1_dark"] if is_act else "#BAC7D6"
        _rbox(ax, patches, cx_bar, col_y, col_w, col_h, fc=fc_c, ec=ec_c, lw=0.65, radius=0.14, zorder=4)
    ax.text(
        mx + mw / 2.0, my + 0.80,
        r"Top-$k$ low-$E_{\mathrm{bg}}$ · 38.3–76.6% fill",
        ha="center", va="center", fontsize=7.1, color=PALETTE["p1_dark"], fontweight="bold", zorder=5,
    )

    # Equation strip & frozen-size spec
    _rbox(ax, patches, sx + 0.85, sy + 2.35, sw - 1.7, 2.3, fc=PALETTE["p1_light"], ec=PALETTE["p1_border"], lw=0.75, radius=0.35, zorder=3)
    ax.text(
        sx + sw / 2.0, sy + 3.50,
        r"$\Delta W_{\mathrm{wake}} = \Delta W_{\mathrm{wake}}\, Q_S \quad (0\ \mathrm{drift\ if}\ Q_S\phi=0,\ +0\ \mathrm{params})$",
        ha="center", va="center", fontsize=7.65, color=PALETTE["ink"], zorder=5,
    )
    ax.text(
        sx + sw / 2.0, sy + 1.12,
        "SwiGLU / GeGLU / 128-Expert MoEs · Sparse Rollback Ledger",
        ha="center", va="center", fontsize=7.2, color=PALETTE["slate"], zorder=5,
    )

    # --- Sub-Card 1B: 0-Byte Buffer Option (Theorem 3) ---
    bx, by, bw, bh = x0 + 1.0, 12.8, w - 2.0, 7.5
    _rbox(ax, patches, bx, by, bw, bh, fc=PALETTE["card_white"], ec=PALETTE["p1_border"], lw=1.1, radius=0.6, zorder=2)
    ax.text(
        bx + 1.0, by + bh - 1.3,
        "0-Byte Buffer Option",
        ha="left", va="center", fontsize=8.35, fontweight="bold", color=PALETTE["p1_dark"], zorder=4,
    )
    _pill(
        ax, patches,
        bx + bw - 7.65, by + bh - 1.3, 13.7, 1.55,
        "stored_prompt_bytes == 0",
        fc=PALETTE["p1_pill_bg"], ec=PALETTE["p1_mid"], fg=PALETTE["p1_dark"], fontsize=6.7,
    )
    _rbox(ax, patches, bx + 0.85, by + 2.55, bw - 1.7, 2.45, fc=PALETTE["p1_light"], ec=PALETTE["p1_border"], lw=0.75, radius=0.35, zorder=3)
    ax.text(
        bx + bw / 2.0, by + 3.78,
        r"$z_{\mathrm{dream}} = z_{\mathrm{wake}} + \gamma\,(z_{\mathrm{wake}} - z_{\mathrm{base}})$",
        ha="center", va="center", fontsize=8.7, color=PALETTE["ink"], zorder=5,
    )
    ax.text(
        bx + bw / 2.0, by + 1.2,
        "Contrastive self-dreams via single-copy SparseDeltaToggle",
        ha="center", va="center", fontsize=7.25, color=PALETTE["slate"], zorder=5,
    )

    # --- Bottom Kernel Spec Bar ---
    _rbox(ax, patches, x0 + 1.0, 10.0, w - 2.0, 2.0, fc=PALETTE["p1_dark"], ec="none", radius=0.45, zorder=3)
    ax.text(
        x0 + w / 2.0, 11.0,
        "Fast Kernel v2: 684× less grad buf · 2.75–2.95× speed",
        ha="center", va="center", fontsize=7.45, fontweight="bold", color="#FFFFFF", zorder=5,
    )


def _draw_phase2_rem(ax: Any, patches: Any) -> None:
    x0, y0, w, h = 34.2, 9.2, 31.6, 34.4
    # Outer card
    _rbox(ax, patches, x0, y0, w, h, fc=PALETTE["p2_light"], ec=PALETTE["p2_dark"], lw=1.75, radius=0.95, zorder=1)
    # Header banner
    _rbox(ax, patches, x0 + 0.75, y0 + h - 4.45, w - 1.5, 3.75, fc=PALETTE["p2_dark"], ec="none", radius=0.6, zorder=3)
    ax.text(
        x0 + w / 2.0,
        y0 + h - 1.85,
        "2. BLIND REM: SYNTHESIZED TARGET",
        ha="center",
        va="center",
        fontsize=10.5,
        fontweight="bold",
        color="#FFFFFF",
        zorder=4,
    )
    ax.text(
        x0 + w / 2.0,
        y0 + h - 3.45,
        "Weight-Only Bridge Probing & Wake-Delta Routing",
        ha="center",
        va="center",
        fontsize=8.3,
        color="#FFEDD5",
        zorder=4,
    )

    # Theorem pills row
    _pill(
        ax, patches,
        x0 + 8.65, y0 + h - 5.75, 15.1, 1.85,
        "Thm 5–7 · Cross-Epoch REM",
        fc=PALETTE["p2_pill_bg"], ec=PALETTE["p2_mid"], fg=PALETTE["p2_dark"], fontsize=7.35,
    )
    _pill(
        ax, patches,
        x0 + 23.75, y0 + h - 5.75, 13.7, 1.85,
        "Thm 8 & Cor 8.1 · Wake-Delta",
        fc=PALETTE["t8_pill_bg"], ec=PALETTE["t8_mid"], fg=PALETTE["t8_dark"], fontsize=7.2,
    )

    # --- Sub-Card 2A: Same-Epoch & Cross-Epoch Weight-Only Bridge Probing ---
    sx, sy, sw, sh = x0 + 1.0, 23.1, w - 2.0, 13.3
    _rbox(ax, patches, sx, sy, sw, sh, fc=PALETTE["card_white"], ec=PALETTE["p2_border"], lw=1.1, radius=0.6, zorder=2)
    ax.text(
        sx + sw / 2.0, sy + sh - 1.15,
        "Same- & Cross-Epoch Weight-Only Probing (Thm 5–7)",
        ha="center", va="center", fontsize=8.35, fontweight="bold", color=PALETTE["p2_dark"], zorder=4,
    )

    # Process boundary dashed vertical divider (stops neatly above synthesis pill!)
    bx_mid = sx + sw * 0.50
    ax.plot(
        [bx_mid, bx_mid],
        [sy + 5.2, sy + sh - 3.7],
        linestyle=(0, (3.5, 2.2)),
        linewidth=1.35,
        color=PALETTE["t8_dark"],
        zorder=3,
    )
    _pill(
        ax, patches,
        bx_mid, sy + sh - 2.95, 16.0, 1.52,
        "Process Boundary · Donor Swap (Thm 7)",
        fc=PALETTE["t8_pill_bg"], ec=PALETTE["t8_dark"], fg=PALETTE["t8_dark"], fontsize=6.4, zorder=6,
    )

    # Epoch labels
    ax.text(sx + 3.4, sy + sh - 2.95, "Epoch 1", ha="center", va="center", fontsize=7.3, fontweight="bold", color=PALETTE["p1_dark"], zorder=5)
    ax.text(sx + sw - 3.4, sy + sh - 2.95, "Epoch 2", ha="center", va="center", fontsize=7.3, fontweight="bold", color=PALETTE["p2_dark"], zorder=5)

    # Chain nodes: A -> B  |  B_hat -> C/D
    ny = sy + 7.45
    node_w, node_h = 3.2, 2.15
    ax_c, bx_c, b2_c, cd_c = sx + 2.8, sx + 10.6, sx + 18.9, sx + 26.7
    _rbox(ax, patches, ax_c - node_w / 2, ny - node_h / 2, node_w, node_h, fc=PALETTE["p1_pill_bg"], ec=PALETTE["p1_dark"], lw=1.1, radius=0.4, zorder=5)
    ax.text(ax_c, ny, r"$A$", ha="center", va="center", fontsize=9.2, fontweight="bold", color=PALETTE["p1_dark"], zorder=6)

    _rbox(ax, patches, bx_c - node_w / 2, ny - node_h / 2, node_w, node_h, fc=PALETTE["p1_pill_bg"], ec=PALETTE["p1_dark"], lw=1.1, radius=0.4, zorder=5)
    ax.text(bx_c, ny, r"$B$", ha="center", va="center", fontsize=9.2, fontweight="bold", color=PALETTE["p1_dark"], zorder=6)

    _rbox(ax, patches, b2_c - node_w / 2, ny - node_h / 2, node_w, node_h, fc=PALETTE["p2_pill_bg"], ec=PALETTE["p2_dark"], lw=1.1, radius=0.4, zorder=5)
    ax.text(b2_c, ny, r"$\hat{B}$", ha="center", va="center", fontsize=9.2, fontweight="bold", color=PALETTE["p2_dark"], zorder=6)

    _rbox(ax, patches, cd_c - 2.05, ny - node_h / 2, 4.1, node_h, fc=PALETTE["p2_dark"], ec=PALETTE["p2_dark"], lw=1.1, radius=0.4, zorder=5)
    ax.text(cd_c, ny, r"$C / D$", ha="center", va="center", fontsize=8.6, fontweight="bold", color="#FFFFFF", zorder=6)

    # Horizontal arrows between nodes
    _arrow(ax, patches, (ax_c + node_w / 2 + 0.18, ny), (bx_c - node_w / 2 - 0.18, ny), color=PALETTE["p1_dark"], lw=1.55, ms=10.5)
    ax.text((ax_c + bx_c) / 2.0, ny + 0.95, "Wake", ha="center", va="center", fontsize=6.9, color=PALETTE["p1_dark"], fontweight="bold")

    _arrow(ax, patches, (bx_c + node_w / 2 + 0.25, ny), (b2_c - node_w / 2 - 0.25, ny), color=PALETTE["t8_dark"], lw=1.5, ms=10.0, ls="--")
    ax.text(
        (bx_c + b2_c) / 2.0, ny + 1.0, r"Swap $W_{E1}$",
        ha="center", va="center", fontsize=6.65, color=PALETTE["t8_dark"], fontweight="bold",
        bbox={"facecolor": "#FFFFFF", "edgecolor": "none", "pad": 1.0}, zorder=7,
    )

    _arrow(ax, patches, (b2_c + node_w / 2 + 0.18, ny), (cd_c - 2.2, ny), color=PALETTE["p2_dark"], lw=1.55, ms=10.5)
    ax.text((b2_c + cd_c) / 2.0 - 0.15, ny + 0.95, "Probe", ha="center", va="center", fontsize=6.9, color=PALETTE["p2_dark"], fontweight="bold")

    # Synthesis curved arc cleanly passing behind centered opaque pill!
    _arrow(
        ax, patches,
        (ax_c + 0.2, ny - node_h / 2 - 0.15),
        (cd_c - 0.2, ny - node_h / 2 - 0.15),
        color=PALETTE["p2_dark"], lw=1.7, ms=11.5, rad=0.16, zorder=6,
    )
    _pill(
        ax, patches,
        sx + sw / 2.0, sy + 4.3, 17.8, 1.5,
        r"Synthesized Target: $A \rightarrow C / D$",
        fc=PALETTE["p2_pill_bg"], ec=PALETTE["p2_dark"], fg=PALETTE["p2_dark"], fontsize=7.25, zorder=9,
    )

    ax.text(
        sx + sw / 2.0, sy + 2.45,
        r"Only Secret State via $W_{E1}$ · Public Inputs + Basis · $I(J;W\mid X)$",
        ha="center", va="center", fontsize=6.85, fontweight="bold", color=PALETTE["slate"], zorder=5,
    )
    ax.text(
        sx + sw / 2.0, sy + 1.0,
        r"Ancestral margin gate $\tau_M$ blocks leaf-copy distractors (Thm 5–6)",
        ha="center", va="center", fontsize=7.0, color=PALETTE["muted"], zorder=5,
    )

    # --- Sub-Card 2B: Theorem 8 Wake-Delta Contrastive Blind Routing ---
    tx, ty, tw, th = x0 + 1.0, 10.0, w - 2.0, 12.3
    _rbox(ax, patches, tx, ty, tw, th, fc=PALETTE["t8_light"], ec=PALETTE["t8_dark"], lw=1.5, radius=0.6, zorder=2)
    # Crisp slim left accent stripe
    _rbox(ax, patches, tx + 0.06, ty + 0.15, 0.52, th - 0.3, fc=PALETTE["t8_dark"], ec="none", radius=0.22, zorder=3)

    inner_x = tx + 1.2
    inner_w = tw - 1.95
    inner_cx = inner_x + inner_w / 2.0

    ax.text(
        inner_cx, ty + th - 1.15,
        "Theorem 8 · Wake-Delta Contrastive Blind Routing",
        ha="center", va="center", fontsize=8.35, fontweight="bold", color=PALETTE["t8_dark"], zorder=4,
    )

    # Exact Wake-delta equation box
    _rbox(ax, patches, inner_x, ty + 7.75, inner_w, 2.35, fc="#FFFFFF", ec=PALETTE["t8_border"], lw=0.95, radius=0.38, zorder=3)
    ax.text(
        inner_cx, ty + 8.92,
        r"$\Delta \log p_{\mathrm{wake}}(y \mid x) = \log p_{\mathrm{wake}}(y \mid x) - \log p_{\mathrm{base}}(y \mid x)$",
        ha="center", va="center", fontsize=8.45, color=PALETTE["ink"], zorder=5,
    )

    # Mini Contrastive Signal Bar Plot inside Theorem 8 Card
    px0, py0, pw, ph = inner_x, ty + 2.25, inner_w, 5.05
    _rbox(ax, patches, px0, py0, pw, ph, fc="#FFFFFF", ec=PALETTE["t8_border"], lw=0.85, radius=0.38, zorder=3)

    zero_x = px0 + 9.65
    ax.plot([zero_x, zero_x], [py0 + 1.0, py0 + ph - 0.45], color=PALETTE["muted"], lw=1.05, ls="-", zorder=4)
    ax.text(zero_x, py0 + 0.48, r"$\epsilon_{\mathrm{bg}}$", ha="center", va="center", fontsize=6.6, fontweight="bold", color=PALETTE["muted"], zorder=5)

    # Row 1: Newly Edited Ripple Edge -> SELECT
    r1_y = py0 + 3.75
    ax.text(px0 + 0.65, r1_y, "New Ripple Edge", ha="left", va="center", fontsize=7.4, fontweight="bold", color=PALETTE["p3_dark"], zorder=5)
    _rbox(ax, patches, zero_x + 0.14, r1_y - 0.54, 8.75, 1.08, fc=PALETTE["p3_mid"], ec=PALETTE["p3_dark"], lw=0.75, radius=0.22, zorder=5)
    ax.text(zero_x + 4.52, r1_y, r"$+\Delta_{\mathrm{edit}} \gg \epsilon_{\mathrm{bg}}$", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#FFFFFF", zorder=6)
    _pill(
        ax, patches,
        px0 + pw - 4.15, r1_y, 7.1, 1.26,
        "Non-Echo ✓",
        fc=PALETTE["select_bg"], ec=PALETTE["p3_dark"], fg=PALETTE["select_fg"], fontsize=7.0,
    )

    # Row 2: Stale Pretrained Trivia -> REJECT
    r2_y = py0 + 1.9
    ax.text(px0 + 0.65, r2_y, "Stale Base Trivia", ha="left", va="center", fontsize=7.4, fontweight="bold", color=PALETTE["muted"], zorder=5)
    _rbox(ax, patches, zero_x + 0.14, r2_y - 0.54, 1.35, 1.08, fc=PALETTE["reject_bar"], ec=PALETTE["muted"], lw=0.75, radius=0.22, zorder=5)
    ax.text(zero_x + 1.85, r2_y, r"$\Delta \approx 0$ (high $p_{\mathrm{base}}$)", ha="left", va="center", fontsize=6.85, color=PALETTE["muted"], zorder=6)
    _pill(
        ax, patches,
        px0 + pw - 4.15, r2_y, 7.1, 1.26,
        "Rejected ✗",
        fc=PALETTE["reject_bg"], ec=PALETTE["border_light"], fg=PALETTE["reject_fg"], fontsize=7.0,
    )

    ax.text(
        inner_cx, ty + 1.1,
        r"Passing-bank lift gap selects edited edge ($\delta_{\mathrm{edit}} > \epsilon_{\mathrm{bg}} + \tau_{\mathrm{noise}}$)",
        ha="center", va="center", fontsize=6.95, fontweight="bold", color=PALETTE["t8_dark"], zorder=5,
    )


def _draw_phase3_nrem(ax: Any, patches: Any) -> None:
    x0, y0, w, h = 69.6, 9.2, 29.4, 34.4
    # Outer card
    _rbox(ax, patches, x0, y0, w, h, fc=PALETTE["p3_light"], ec=PALETTE["p3_dark"], lw=1.75, radius=0.95, zorder=1)
    # Header banner
    _rbox(ax, patches, x0 + 0.75, y0 + h - 4.45, w - 1.5, 3.75, fc=PALETTE["p3_dark"], ec="none", radius=0.6, zorder=3)
    ax.text(
        x0 + w / 2.0,
        y0 + h - 1.85,
        "3. NREM: NATIVE-WEIGHT UPDATE",
        ha="center",
        va="center",
        fontsize=10.4,
        fontweight="bold",
        color="#FFFFFF",
        zorder=4,
    )
    ax.text(
        x0 + w / 2.0,
        y0 + h - 3.45,
        "All-Layer Null-Space Merge & 0% Slot Reset",
        ha="center",
        va="center",
        fontsize=8.3,
        color="#CCFBF1",
        zorder=4,
    )

    # Theorem pills row
    _pill(
        ax, patches,
        x0 + 8.15, y0 + h - 5.75, 14.2, 1.85,
        r"Thm 1 & 4 · Ridge $P_\perp$",
        fc=PALETTE["p3_pill_bg"], ec=PALETTE["p3_mid"], fg=PALETTE["p3_dark"], fontsize=7.5,
    )
    _pill(
        ax, patches,
        x0 + 22.15, y0 + h - 5.75, 12.6, 1.85,
        "Thm 9 · Margin Law",
        fc=PALETTE["p3_pill_bg"], ec=PALETTE["p3_mid"], fg=PALETTE["p3_dark"], fontsize=7.5,
    )

    # --- Sub-Card 3A: Orthogonal-Subspace Projection P_perp ---
    sx, sy, sw, sh = x0 + 1.0, 22.6, w - 2.0, 13.8
    _rbox(ax, patches, sx, sy, sw, sh, fc=PALETTE["card_white"], ec=PALETTE["p3_border"], lw=1.1, radius=0.6, zorder=2)
    ax.text(
        sx + sw / 2.0, sy + sh - 1.18,
        r"Ridge Null-Space Projection ($V_{\mathrm{bg}} \cup V_{\mathrm{mem}}$)",
        ha="center", va="center", fontsize=8.35, fontweight="bold", color=PALETTE["p3_dark"], zorder=4,
    )

    # 2D Subspace Geometry Mini-Diagram (left) + Property Cards (right)
    gx, gy, gw, gh = sx + 0.85, sy + 5.0, 14.8, 6.85
    _rbox(ax, patches, gx, gy, gw, gh, fc="#F8FAFC", ec=PALETTE["p3_border"], lw=0.85, radius=0.4, zorder=3)

    # Shaded protected subspace parallelogram
    poly_pts = [
        (gx + 0.85, gy + 0.75),
        (gx + 11.75, gy + 0.75),
        (gx + 13.9, gy + 2.15),
        (gx + 3.0, gy + 2.15),
    ]
    ax.add_patch(
        patches.Polygon(poly_pts, closed=True, facecolor="#D5EFEA", edgecolor=PALETTE["p3_mid"], linewidth=0.95, zorder=4)
    )
    ax.text(
        gx + 7.4, gy + 1.42,
        r"Protected: $V_{\mathrm{bg}} \cup V_{\mathrm{mem}}$",
        ha="center", va="center", fontsize=7.0, fontweight="bold", color=PALETTE["p3_dark"], zorder=5,
    )

    # Origin & vectors
    ox, oy = gx + 5.3, gy + 1.95
    # Raw tilted update vector (comfortably inside frame)
    raw_end = (gx + 11.7, gy + 5.35)
    _arrow(ax, patches, (ox, oy), raw_end, color=PALETTE["muted"], lw=1.4, ms=9.5, ls="--", zorder=6)
    ax.text(raw_end[0] + 0.05, raw_end[1] + 0.25, r"$\Delta W_{\mathrm{raw}}$", ha="center", va="bottom", fontsize=7.1, color=PALETTE["muted"], fontweight="bold", zorder=7)
    # Horizontal projection line
    ax.plot([raw_end[0], ox], [raw_end[1], raw_end[1]], color=PALETTE["border_light"], lw=0.9, ls=":", zorder=5)
    # Orthogonal projected update vector
    orth_end = (ox, gy + 6.15)
    _arrow(ax, patches, (ox, oy), orth_end, color=PALETTE["p3_dark"], lw=2.1, ms=11.0, zorder=7)
    ax.text(ox - 0.45, gy + 5.55, r"$B A P_\perp$", ha="right", va="center", fontsize=7.55, fontweight="bold", color=PALETTE["p3_dark"], zorder=7)
    # Crisp right-angle square & non-overlapping 89.9 deg label to LEFT of vertical axis!
    sq = 0.65
    ax.plot([ox, ox + sq, ox + sq], [oy + sq, oy + sq, oy], color=PALETTE["p3_dark"], lw=1.05, zorder=7)
    ax.text(ox - 0.55, oy + 1.15, "89.9°", ha="right", va="center", fontsize=7.05, fontweight="bold", color=PALETTE["p3_dark"], zorder=7)

    # Right-side compact property cards
    rx = sx + 16.3
    rw = sw - 17.15
    _rbox(ax, patches, rx, sy + 8.7, rw, 3.15, fc=PALETTE["p3_light"], ec=PALETTE["p3_border"], lw=0.8, radius=0.35, zorder=3)
    ax.text(rx + rw / 2.0, sy + 10.9, r"Immutable $V_{\mathrm{bg}}$", ha="center", va="center", fontsize=7.45, fontweight="bold", color=PALETTE["p3_dark"], zorder=5)
    ax.text(rx + rw / 2.0, sy + 9.55, r"Appended $V_{\mathrm{mem}}$", ha="center", va="center", fontsize=7.2, color=PALETTE["slate"], zorder=5)

    _rbox(ax, patches, rx, sy + 5.0, rw, 3.15, fc=PALETTE["p3_light"], ec=PALETTE["p3_border"], lw=0.8, radius=0.35, zorder=3)
    ax.text(rx + rw / 2.0, sy + 7.2, "FP64 KL Anchor", ha="center", va="center", fontsize=7.45, fontweight="bold", color=PALETTE["p3_dark"], zorder=5)
    ax.text(rx + rw / 2.0, sy + 5.85, "Coarsened / Chat", ha="center", va="center", fontsize=7.15, color=PALETTE["slate"], zorder=5)

    # Exact Ridge Projection Equation Strip
    _rbox(ax, patches, sx + 0.85, sy + 2.0, sw - 1.7, 2.45, fc=PALETTE["p3_light"], ec=PALETTE["p3_border"], lw=0.85, radius=0.38, zorder=3)
    ax.text(
        sx + sw / 2.0, sy + 3.22,
        r"$P_\perp = I - V_{\mathrm{prot}}(V_{\mathrm{prot}}^\top V_{\mathrm{prot}} + \lambda I)^{-1} V_{\mathrm{prot}}^\top$",
        ha="center", va="center", fontsize=8.45, color=PALETTE["ink"], zorder=5,
    )
    ax.text(
        sx + sw / 2.0, sy + 0.92,
        r"Protects $V_{\mathrm{bg}} \cup V_{\mathrm{mem}}$ · Greedy preserved if $M_2 > D_K$ (Thm 9)",
        ha="center", va="center", fontsize=6.85, color=PALETTE["slate"], zorder=5,
    )

    # --- Sub-Card 3B: All-Layer Joint Native Merge & 0% Slot Wipe ---
    mx, my, mw, mh = x0 + 1.0, 10.0, w - 2.0, 11.8
    _rbox(ax, patches, mx, my, mw, mh, fc=PALETTE["card_white"], ec=PALETTE["p3_border"], lw=1.1, radius=0.6, zorder=2)
    ax.text(
        mx + mw / 2.0, my + mh - 1.15,
        "All-Layer Joint Native Merge & 0% Slot Wipe",
        ha="center", va="center", fontsize=8.35, fontweight="bold", color=PALETTE["p3_dark"], zorder=4,
    )

    # Transformer Layer Stack Visual: ALL layers receive projected merge; late band highlighted for causal probe sensitivity
    lx, ly, lw_tot, lh = mx + 1.0, my + 5.6, mw - 2.0, 2.35
    n_blocks = 12
    step = lw_tot / n_blocks
    bw_l = step * 0.78
    for idx in range(n_blocks):
        bx_i = lx + idx * step + (step - bw_l) / 2.0
        is_late = idx >= 8
        fc_l = PALETTE["p3_mid"] if is_late else "#99DFD6"
        ec_l = PALETTE["p3_dark"] if is_late else PALETTE["p3_mid"]
        _rbox(ax, patches, bx_i, ly, bw_l, lh, fc=fc_l, ec=ec_l, lw=0.8, radius=0.18, zorder=4)

    # Layer bracket & annotations cleanly positioned between title and bars
    late_x0 = lx + 8 * step + 0.08
    late_x1 = lx + lw_tot - 0.08
    bracket_y = ly + lh + 0.25
    ax.plot(
        [late_x0, late_x0, late_x1, late_x1],
        [bracket_y, bracket_y + 0.38, bracket_y + 0.38, bracket_y],
        color=PALETTE["p3_dark"], lw=1.2, zorder=6,
    )
    ax.text((late_x0 + late_x1) / 2.0, bracket_y + 1.05, "Peak Patching (Late)", ha="center", va="center", fontsize=7.0, fontweight="bold", color=PALETTE["p3_dark"], zorder=6)
    ax.text(lx + 4 * step, bracket_y + 0.92, "All Early/Mid MLPs Merged", ha="center", va="center", fontsize=6.95, fontweight="bold", color=PALETTE["p3_mid"], zorder=6)

    ax.text(
        mx + mw / 2.0, my + 4.58,
        r"All-Layer $(W_g, W_u, W_d)$ Merge (72 / 108 proj.) · Late-MLP Sensitivity",
        ha="center", va="center", fontsize=6.85, fontweight="bold", color=PALETTE["slate"], zorder=5,
    )

    # Slot Wipe Gauge Row (generous vertical clearance below circuit label!)
    gy_w = my + 0.82
    gh_w = 2.05
    # Before wipe (filled bar with crisp white text inside filled region)
    _rbox(ax, patches, mx + 0.95, gy_w, 7.1, gh_w, fc="#F8FAFC", ec=PALETTE["p1_border"], lw=0.9, radius=0.35, zorder=3)
    _rbox(ax, patches, mx + 1.1, gy_w + 0.14, 5.2, gh_w - 0.28, fc=PALETTE["p1_mid"], ec="none", radius=0.25, zorder=4)
    ax.text(mx + 3.7, gy_w + gh_w / 2.0, "Wk < K", ha="center", va="center", fontsize=7.1, fontweight="bold", color="#FFFFFF", zorder=6)

    # Wipe arrow
    _arrow(ax, patches, (mx + 8.3, gy_w + gh_w / 2.0), (mx + 11.4, gy_w + gh_w / 2.0), color=PALETTE["p3_dark"], lw=1.65, ms=10.5)
    ax.text(mx + 9.85, gy_w + gh_w + 0.42, "Wipe", ha="center", va="center", fontsize=6.9, fontweight="bold", color=PALETTE["p3_dark"], zorder=6)

    # After wipe (0% empty dashed gauge)
    _rbox(ax, patches, mx + 11.65, gy_w, 8.3, gh_w, fc="#FFFFFF", ec=PALETTE["p3_dark"], lw=1.25, ls="--", radius=0.35, zorder=3)
    ax.text(mx + 15.8, gy_w + gh_w / 2.0, "0% Wake Fill", ha="center", va="center", fontsize=7.55, fontweight="bold", color=PALETTE["p3_dark"], zorder=6)

    # +0 Params badge
    _rbox(ax, patches, mx + 20.5, gy_w, 5.95, gh_w, fc=PALETTE["p3_dark"], ec="none", radius=0.35, zorder=4)
    ax.text(mx + 23.48, gy_w + gh_w / 2.0, "+0 Params", ha="center", va="center", fontsize=7.45, fontweight="bold", color="#FFFFFF", zorder=6)


def _draw_connectors_and_loop(ax: Any, patches: Any) -> None:
    # Connector 1 -> 2
    y_mid = 26.2
    _arrow(ax, patches, (30.6, y_mid), (34.0, y_mid), color=PALETTE["p1_dark"], lw=2.4, ms=15.0, zorder=9)
    ax.text(32.3, y_mid + 1.55, r"$\Delta W_{\mathrm{wake}}$", ha="center", va="center", fontsize=8.3, fontweight="bold", color=PALETTE["p1_dark"], zorder=9)
    ax.text(32.3, y_mid - 1.65, "Wake\nCkpt", ha="center", va="center", fontsize=7.1, color=PALETTE["slate"], zorder=9)

    # Connector 2 -> 3
    _arrow(ax, patches, (66.0, y_mid), (69.4, y_mid), color=PALETTE["p2_dark"], lw=2.4, ms=15.0, zorder=9)
    ax.text(67.7, y_mid + 1.55, r"$\mathcal{D}_{\mathrm{dream}}$", ha="center", va="center", fontsize=8.3, fontweight="bold", color=PALETTE["p2_dark"], zorder=9)
    ax.text(67.7, y_mid - 1.7, "Verified\nTargets", ha="center", va="center", fontsize=7.1, color=PALETTE["slate"], zorder=9)

    # Bottom Return Loop Banner
    lx, ly, lw_b, lh_b = 14.5, 1.35, 71.0, 5.15
    _rbox(ax, patches, lx, ly, lw_b, lh_b, fc=PALETTE["loop_bg"], ec=PALETTE["loop_border"], lw=1.5, radius=0.85, zorder=2)

    ax.text(
        lx + lw_b / 2.0,
        ly + 3.5,
        r"LIFELONG CONSOLIDATION LOOP  (Cycle $m \rightarrow m+1$):  Transient Wake Slots Wiped to 0% Fill",
        ha="center",
        va="center",
        fontsize=8.9,
        fontweight="bold",
        color=PALETTE["ink"],
        zorder=5,
    )
    ax.text(
        lx + lw_b / 2.0,
        ly + 1.55,
        r"Committed Native Weights $W^{(m)}$ (+0 Inference Params)  ·  Immutable $V_{\mathrm{bg}}$, Appended $V_{\mathrm{mem}}$  ·  [Lemma 1, Prop. 1, Thm 4 & 9]",
        ha="center",
        va="center",
        fontsize=7.65,
        color=PALETTE["slate"],
        zorder=5,
    )

    # Right smooth rounded return elbow: Phase 3 bottom -> right edge of loop box
    y_loop = ly + lh_b / 2.0
    x_right = 89.2
    ax.add_patch(
        patches.FancyArrowPatch(
            (x_right, 9.15),
            (lx + lw_b + 0.15, y_loop),
            arrowstyle="-|>",
            mutation_scale=14.0,
            linewidth=2.3,
            color=PALETTE["p3_dark"],
            connectionstyle="angle,angleA=-90,angleB=180,rad=10",
            zorder=9,
        )
    )
    ax.text(x_right + 1.0, 6.45, "0% Fill\nReset", ha="left", va="center", fontsize=7.3, fontweight="bold", color=PALETTE["p3_dark"], zorder=8)

    # Left smooth rounded return elbow: left edge of loop box -> Phase 1 bottom
    x_left = 10.8
    ax.add_patch(
        patches.FancyArrowPatch(
            (lx - 0.05, y_loop),
            (x_left, 9.05),
            arrowstyle="-|>",
            mutation_scale=14.0,
            linewidth=2.3,
            color=PALETTE["p1_dark"],
            connectionstyle="angle,angleA=180,angleB=90,rad=10",
            zorder=9,
        )
    )
    ax.text(x_left - 1.0, 6.45, "Next\nWindow", ha="right", va="center", fontsize=7.3, fontweight="bold", color=PALETTE["p1_dark"], zorder=8)


# ---------------------------------------------------------------------------
# Public rendering entrypoint
# ---------------------------------------------------------------------------
def build_unified_architecture_figure(
    out_dir: Path | str,
    prefix: str = "fig_unified_architecture",
    dpi: int = 300,
) -> tuple[Path, Path]:
    """Render `fig_unified_architecture.{png,pdf}` into `out_dir` and return both paths."""
    plt, patches = _require_plt()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(17.2, 8.2))
    fig.patch.set_facecolor(PALETTE["bg"])
    ax.set_facecolor(PALETTE["bg"])
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(0.4, 49.4)
    ax.axis("off")

    # Main Title & Subtitle
    ax.text(
        50.0,
        47.85,
        "WONM v2 (Sleep-WONM): Unified 2-Timescale Continual Learning & Sleep Consolidation Loop",
        ha="center",
        va="center",
        fontsize=14.2,
        fontweight="bold",
        color=PALETTE["ink"],
    )
    ax.text(
        50.0,
        45.65,
        "Transient Episodic State  →  Synthesized Multi-Hop Targets (REM)  →  All-Layer Orthogonal Native-Weight Update  →  0% Slot Reset",
        ha="center",
        va="center",
        fontsize=9.5,
        color=PALETTE["slate"],
    )

    _draw_phase1_wake(ax, patches)
    _draw_phase2_rem(ax, patches)
    _draw_phase3_nrem(ax, patches)
    _draw_connectors_and_loop(ax, patches)

    png_path = out_path / f"{prefix}.png"
    pdf_path = out_path / f"{prefix}.pdf"
    fig.savefig(png_path, dpi=dpi, facecolor=PALETTE["bg"])
    fig.savefig(pdf_path, facecolor=PALETTE["bg"])
    plt.close(fig)
    return png_path, pdf_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render the unified WONM v2 2-timescale continual learning & sleep architecture figure."
    )
    default_out = Path(__file__).resolve().parent / "figures"
    parser.add_argument("--out-dir", type=Path, default=default_out, help="Output directory for PNG and PDF.")
    parser.add_argument("--prefix", type=str, default="fig_unified_architecture", help="Output filename stem.")
    parser.add_argument("--dpi", type=int, default=300, help="Raster PNG DPI (default: 300).")
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Render into a temporary directory and verify non-empty PNG and PDF outputs.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if args.self_test:
        with tempfile.TemporaryDirectory(prefix="wonm_arch_fig_") as tmp:
            png_p, pdf_p = build_unified_architecture_figure(Path(tmp), prefix=args.prefix, dpi=args.dpi)
            assert png_p.exists() and png_p.stat().st_size > 20_000, f"Invalid PNG: {png_p}"
            assert pdf_p.exists() and pdf_p.stat().st_size > 10_000, f"Invalid PDF: {pdf_p}"
            print(f"SELF_TEST_PASS: png={png_p.stat().st_size}B pdf={pdf_p.stat().st_size}B")
        return 0

    png_p, pdf_p = build_unified_architecture_figure(args.out_dir, prefix=args.prefix, dpi=args.dpi)
    print(f"Wrote {png_p} ({png_p.stat().st_size:,} B) and {pdf_p} ({pdf_p.stat().st_size:,} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
