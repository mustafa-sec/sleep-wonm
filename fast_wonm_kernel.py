#!/usr/bin/env python3
"""
WONM v2 Pillar 2: Custom Autograd + Fused Triton Sparse Backward-Gather &
Sparse-SGD-Scatter Kernels (`fast_wonm_kernel.py`)
==========================================================================

Upgrades both Dense SwiGLU/GeGLU/ReLU^2 Transformers (`FastDenseWONM`) and
Fused-3D Mixture-of-Experts (`FastMoEWONM`, `out_in` & `in_out` layouts) with:

  1. Direct In-Place Sparse-Folded Custom Autograd (`SparseColLinearFunction`
     and `_SparseMoEFoldedBackwardFn`):
     - Base weights (`W_down` / `experts.down_proj`) stay strictly frozen
       (`requires_grad=False`, ZERO full-matrix gradient buffer allocated:
       `1,793 MB -> 2.62 MB` on Qwen3-4B BF16, 684x reduction).
     - After each sparse step, FP32-accumulated `(orig_fp32 + delta_fp32)` is
       scattered directly into `W_down[:, cols]`, so forward executes stock
       cuBLAS `F.linear(a, W_down)` with ZERO side-branch delta GEMM/cast/add
       overhead and backward eliminates `IndexSelectBackward0` full-width
       zero-tensor allocation + scatter-add completely.
     - Saves ONLY `a_sel [N, k_l]` (~1.1 KB/layer vs ~778 KB/layer for full `a`).

  2. Exact Pass-0 + Step-1 Forward Fusion (`fuse_pass0_step1=True`):
     - On dropout-free LLMs/MoEs (Qwen, Llama, Gemma, Mistral, DeepSeek), Pass 0
       (`cur_e2` + `loss_before` + `base_nll`) and Step 1 (`delta == 0`) share
       ONE forward pass (4 fwds instead of 5, or 3 with `compute_loss_after=False`),
       while stopping backward immediately at `min_active_layer`.

  3. Fused `@triton.jit` Kernels (CUDA + Triton) with Exact Pure-PyTorch Fallback
     (Windows CUDA without Triton, Apple Silicon, CPU):
     - `_triton_sparse_gather_bwd_dw_kernel`: FP32 IEEE-precision `d_out^T @ a[:, cols]`
       (zero intermediate `d_out.float()` or gathered `a_sel` allocations).
     - `_triton_wonm_sparse_sgd_scatter_kernel` & `_triton_wonm_apply_global_sc_scatter_kernel`:
       Fused L2 norm + finiteness check + clipped trust-region step + FP32 delta
       accumulation + direct `W_down[:, cols]` scatter (`out_in` & `in_out`)
       with ZERO per-layer GPU->CPU `.item()` synchronization stalls.
     - `_triton_moe_sparse_act_gather_kernel` + `_triton_wonm_moe_sparse_sgd_scatter_kernel`:
       Fused 3D MoE router-filtered sparse backward-gather and multi-expert scatter
       eliminating Python per-expert loops, `F.one_hot`, and `torch.where` syncs.
     - `_triton_sparse_fwd_add_kernel` & `_triton_sparse_bwd_da_patch_kernel`:
       Zero-alloc in-place forward add and sparse `d_a` column patch for
       standalone non-folded `SparseDeltaDenseWrapper.active_delta` mode.

  4. Optional Zero-Body-Backward Mode (`backward_mode="residual_bypass"`):
     - Opt-in frozen-key straight-through residual mode (`backward_mode="exact"`
       remains the strict default with `< 1e-6` exact parity vs `DenseWONM`!).
     - Breaks past the exact dense-`d_x` roofline by skipping backward through
       frozen `W_down`, `gate_proj`, `up_proj`, and Attention layers (~95%+
       activation VRAM reduction and 2.2x-3.0x+ speedup).

  5. Honest Single-Model VRAM Microbenchmark (`--bench`):
     - Fixes the 3x GPU model residency bug (`base` + GPU `base_sd` + `m_ref`
       = 21.8 GB on synthetic Qwen3-4B, which caused WDDM PCIe thrashing on
       12 GB RTX 3060) by storing `base_sd` on CPU and reusing a single GPU
       model across arms, reporting `model_weights_mb`, `peak_vram_mb`, and
       `overhead_vram_mb = peak_vram_mb - model_weights_mb`.

Usage (CPU or CUDA):
  python3 fast_wonm_kernel.py --verify
  python3 fast_wonm_kernel.py --bench
  python3 fast_wonm_kernel.py --verify --bench --bench-moe
"""
from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import sys
import tempfile
import time
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _TRITON_IMPORTED = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_IMPORTED = False

__all__ = [
    "WONMConfig",
    "SparseColLinearFunction",
    "SparseDeltaDenseWrapper",
    "FastDenseWONM",
    "FastSparseMoEWrapper",
    "FastMoEWONM",
    "nonzero_layer_median",
    "compute_surprise_weighted_loss",
    "triton_available",
    "triton_sparse_gather_bwd_dw",
    "triton_wonm_sparse_sgd_scatter",
    "triton_moe_sparse_bwd_dw",
]

ACT_OTHER = -1
ACT_SILU = 0
ACT_GELU_TANH = 1
ACT_RELU2 = 2


def triton_available() -> bool:
    """Return True if Triton is importable on a CUDA-capable environment."""
    return bool(_TRITON_IMPORTED and torch.cuda.is_available())


def _use_triton_for(tensor: torch.Tensor, enabled: bool = True) -> bool:
    return bool(enabled and _TRITON_IMPORTED and tensor.is_cuda)


def _detect_act_type_id(act_fn: Any) -> int:
    """Map common Transformer MLP activation callables to Triton kernel enum IDs."""
    if act_fn is F.silu or isinstance(act_fn, nn.SiLU):
        return ACT_SILU
    name = (getattr(act_fn, "__name__", "") or type(act_fn).__name__).lower()
    if "silu" in name or "swish" in name:
        return ACT_SILU
    if "gelu" in name:
        approx = getattr(act_fn, "approximate", "")
        if "tanh" in name or "newgelu" in name or "fastgelu" in name or approx == "tanh":
            return ACT_GELU_TANH
    if "relu2" in name or "squaredrelu" in name:
        return ACT_RELU2
    return ACT_OTHER


def _model_is_eval_train_identical(model: nn.Module) -> bool:
    """True iff no active Dropout (p > 0) or BatchNorm makes eval() differ from train()."""
    for mod in model.modules():
        if isinstance(mod, (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout)):
            if getattr(mod, "p", 0.0) > 0.0:
                return False
        if isinstance(mod, nn.modules.batchnorm._BatchNorm):
            return False
    return True


# ---------------------------------------------------------------------------
# Fused `@triton.jit` Sparse Kernels (CUDA) + Exact Pure-PyTorch Dispatchers
# ---------------------------------------------------------------------------
if _TRITON_IMPORTED:

    @triton.jit
    def _triton_sparse_gather_bwd_dw_kernel(
        d_out_ptr,
        a_ptr,
        cols_ptr,
        g_out_ptr,
        N,
        M,
        K,
        stride_dn,
        stride_dm,
        stride_an,
        stride_ak,
        stride_gm,
        stride_gk,
        USE_COLS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Compute FP32 IEEE g_out[M, K] = d_out[N, M]^T @ a[N, cols[K]] with zero temp allocs."""
        pid_m = tl.program_id(0)
        pid_k = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        mask_m = offs_m < M
        mask_k = offs_k < K

        if USE_COLS:
            col_idx = tl.load(cols_ptr + offs_k, mask=mask_k, other=0).to(tl.int64)
        else:
            col_idx = offs_k.to(tl.int64)

        acc = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)
        for n0 in range(0, N, BLOCK_N):
            offs_n = (n0 + tl.arange(0, BLOCK_N)).to(tl.int64)
            mask_n = offs_n < N
            d_ptrs = d_out_ptr + offs_n[:, None] * stride_dn + offs_m[None, :].to(tl.int64) * stride_dm
            d_tile = tl.load(d_ptrs, mask=mask_n[:, None] & mask_m[None, :], other=0.0).to(tl.float32)

            a_ptrs = a_ptr + offs_n[:, None] * stride_an + col_idx[None, :] * stride_ak
            a_tile = tl.load(a_ptrs, mask=mask_n[:, None] & mask_k[None, :], other=0.0).to(tl.float32)

            acc = tl.dot(tl.trans(d_tile), a_tile, acc=acc, input_precision="ieee")

        g_ptrs = g_out_ptr + offs_m[:, None].to(tl.int64) * stride_gm + offs_k[None, :].to(tl.int64) * stride_gk
        tl.store(g_ptrs, acc, mask=mask_m[:, None] & mask_k[None, :])

    @triton.jit
    def _triton_sparse_fwd_add_kernel(
        out_ptr,
        a_sel_ptr,
        delta_ptr,
        N,
        M,
        K,
        stride_on,
        stride_om,
        stride_an,
        stride_ak,
        stride_dm,
        stride_dk,
        BLOCK_N: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """In-place fused out[N, M] += (a_sel[N, K] @ delta[M, K]^T).to(out.dtype)."""
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)
        offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        mask_n = offs_n < N
        mask_m = offs_m < M

        acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            offs_k = (k0 + tl.arange(0, BLOCK_K)).to(tl.int64)
            mask_k = offs_k < K
            a_ptrs = a_sel_ptr + offs_n[:, None] * stride_an + offs_k[None, :] * stride_ak
            a_tile = tl.load(a_ptrs, mask=mask_n[:, None] & mask_k[None, :], other=0.0).to(tl.float32)

            d_ptrs = delta_ptr + offs_m[None, :] * stride_dm + offs_k[:, None] * stride_dk
            d_tile = tl.load(d_ptrs, mask=mask_k[:, None] & mask_m[None, :], other=0.0).to(tl.float32)

            acc = tl.dot(a_tile, d_tile, acc=acc, input_precision="ieee")

        o_ptrs = out_ptr + offs_n[:, None] * stride_on + offs_m[None, :] * stride_om
        mask_om = mask_n[:, None] & mask_m[None, :]
        base_out = tl.load(o_ptrs, mask=mask_om, other=0.0)
        updated = (base_out.to(tl.float32) + acc).to(out_ptr.dtype.element_ty)
        tl.store(o_ptrs, updated, mask=mask_om)

    @triton.jit
    def _triton_sparse_bwd_da_patch_kernel(
        da_ptr,
        d_out_ptr,
        delta_ptr,
        cols_ptr,
        N,
        M,
        K,
        stride_dan,
        stride_dad,
        stride_dn,
        stride_dm,
        stride_delm,
        stride_delk,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        """In-place sparse patch da[N, cols[K]] += (d_out[N, M] @ delta[M, K]).to(da.dtype)."""
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        offs_k = (pid_k * BLOCK_K + tl.arange(0, BLOCK_K)).to(tl.int64)
        mask_n = offs_n < N
        mask_k = offs_k < K
        col_idx = tl.load(cols_ptr + offs_k, mask=mask_k, other=0).to(tl.int64)

        acc = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
        for m0 in range(0, M, BLOCK_M):
            offs_m = (m0 + tl.arange(0, BLOCK_M)).to(tl.int64)
            mask_m = offs_m < M
            do_ptrs = d_out_ptr + offs_n[:, None] * stride_dn + offs_m[None, :] * stride_dm
            do_tile = tl.load(do_ptrs, mask=mask_n[:, None] & mask_m[None, :], other=0.0).to(tl.float32)

            del_ptrs = delta_ptr + offs_m[:, None] * stride_delm + offs_k[None, :] * stride_delk
            del_tile = tl.load(del_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0).to(tl.float32)

            acc = tl.dot(do_tile, del_tile, acc=acc, input_precision="ieee")

        da_ptrs = da_ptr + offs_n[:, None] * stride_dan + col_idx[None, :] * stride_dad
        mask_nk = mask_n[:, None] & mask_k[None, :]
        base_da = tl.load(da_ptrs, mask=mask_nk, other=0.0)
        updated = (base_da.to(tl.float32) + acc).to(da_ptr.dtype.element_ty)
        tl.store(da_ptrs, updated, mask=mask_nk)

    @triton.jit
    def _triton_wonm_sparse_sgd_scatter_kernel(
        w_ptr,
        cols_ptr,
        orig_ptr,
        delta_ptr,
        grad_ptr,
        clipped_out_ptr,
        norm2_out_ptr,
        M,
        K,
        stride_wm,
        stride_wn,
        stride_om,
        stride_ok,
        stride_dm,
        stride_dk,
        stride_gm,
        stride_gk,
        l_bud,
        eff_max_lr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """
        Single-CTA per-layer fused Clipped Trust-Region Sparse SGD + FP32 accumulation
        + direct native weight scatter (`W[:, cols] = (orig + delta).to(W.dtype)`).
        Zero GPU->CPU syncs; works for dense `[M, D]` and MoE `out_in`/`in_out` views.
        """
        gn2 = tl.sum(tl.zeros((1,), dtype=tl.float32), axis=0)
        has_bad = tl.sum(tl.zeros((1,), dtype=tl.int32), axis=0)

        for m0 in range(0, M, BLOCK_M):
            offs_m = (m0 + tl.arange(0, BLOCK_M)).to(tl.int64)
            mask_m = offs_m < M
            for k0 in range(0, K, BLOCK_K):
                offs_k = (k0 + tl.arange(0, BLOCK_K)).to(tl.int64)
                mask_k = offs_k < K
                mk = mask_m[:, None] & mask_k[None, :]
                g = tl.load(grad_ptr + offs_m[:, None] * stride_gm + offs_k[None, :] * stride_gk, mask=mk, other=0.0).to(tl.float32)
                bad = (g - g) != 0.0
                has_bad += tl.sum(bad.to(tl.int32))
                g_safe = tl.where(bad, 0.0, g)
                gn2 += tl.sum(g_safe * g_safe)

        gn2_fin = (gn2 - gn2) == 0.0
        gn_sqrt = tl.sqrt(tl.where(gn2_fin & (gn2 > 0.0), gn2, 1.0))
        valid_step = (has_bad == 0) & gn2_fin & (gn2 > 0.0) & (gn_sqrt > 1e-12)
        raw_sc = tl.where(valid_step, l_bud / tl.where(valid_step, gn_sqrt, 1.0), 0.0)
        sc = tl.where(valid_step, tl.minimum(eff_max_lr, raw_sc), 0.0)
        clipped = tl.where(valid_step & (raw_sc > eff_max_lr), 1, 0).to(tl.int32)

        tl.store(clipped_out_ptr, clipped)
        tl.store(norm2_out_ptr, tl.where(valid_step, gn2, 0.0))

        for m0 in range(0, M, BLOCK_M):
            offs_m = (m0 + tl.arange(0, BLOCK_M)).to(tl.int64)
            mask_m = offs_m < M
            for k0 in range(0, K, BLOCK_K):
                offs_k = (k0 + tl.arange(0, BLOCK_K)).to(tl.int64)
                mask_k = offs_k < K
                col_idx = tl.load(cols_ptr + offs_k, mask=mask_k, other=0).to(tl.int64)
                mk = mask_m[:, None] & mask_k[None, :]
                store_mask = mk & valid_step

                g = tl.load(grad_ptr + offs_m[:, None] * stride_gm + offs_k[None, :] * stride_gk, mask=mk, other=0.0).to(tl.float32)
                orig = tl.load(orig_ptr + offs_m[:, None] * stride_om + offs_k[None, :] * stride_ok, mask=mk, other=0.0).to(tl.float32)
                delta = tl.load(delta_ptr + offs_m[:, None] * stride_dm + offs_k[None, :] * stride_dk, mask=mk, other=0.0).to(tl.float32)

                step = tl.where(valid_step, sc * g, 0.0)
                new_delta = delta - step
                new_w = (orig + new_delta).to(w_ptr.dtype.element_ty)

                tl.store(delta_ptr + offs_m[:, None] * stride_dm + offs_k[None, :] * stride_dk, new_delta, mask=store_mask)
                tl.store(w_ptr + offs_m[:, None] * stride_wm + col_idx[None, :] * stride_wn, new_w, mask=store_mask)

    @triton.jit
    def _triton_wonm_apply_global_sc_scatter_kernel(
        w_ptr,
        cols_ptr,
        orig_ptr,
        delta_ptr,
        grad_ptr,
        sc_ptr,
        valid_ptr,
        M,
        K,
        stride_wm,
        stride_wn,
        stride_om,
        stride_ok,
        stride_dm,
        stride_dk,
        stride_gm,
        stride_gk,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Zero-sync global-norm FP32 delta update + native weight scatter reading GPU scalar `sc_ptr`."""
        pid_m = tl.program_id(0)
        pid_k = tl.program_id(1)
        offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        offs_k = (pid_k * BLOCK_K + tl.arange(0, BLOCK_K)).to(tl.int64)
        mask_m = offs_m < M
        mask_k = offs_k < K
        mk = mask_m[:, None] & mask_k[None, :]

        valid_step = tl.load(valid_ptr) != 0
        sc = tl.load(sc_ptr).to(tl.float32)
        col_idx = tl.load(cols_ptr + offs_k, mask=mask_k, other=0).to(tl.int64)

        g = tl.load(grad_ptr + offs_m[:, None] * stride_gm + offs_k[None, :] * stride_gk, mask=mk, other=0.0).to(tl.float32)
        orig = tl.load(orig_ptr + offs_m[:, None] * stride_om + offs_k[None, :] * stride_ok, mask=mk, other=0.0).to(tl.float32)
        delta = tl.load(delta_ptr + offs_m[:, None] * stride_dm + offs_k[None, :] * stride_dk, mask=mk, other=0.0).to(tl.float32)

        step = tl.where(valid_step, sc * g, 0.0)
        new_delta = delta - step
        new_w = (orig + new_delta).to(w_ptr.dtype.element_ty)

        store_mask = mk & valid_step
        tl.store(delta_ptr + offs_m[:, None] * stride_dm + offs_k[None, :] * stride_dk, new_delta, mask=store_mask)
        tl.store(w_ptr + offs_m[:, None] * stride_wm + col_idx[None, :] * stride_wn, new_w, mask=store_mask)

    @triton.jit
    def _triton_moe_sparse_act_gather_kernel(
        hs_ptr,
        tki_ptr,
        tkw_ptr,
        gu_ptr,
        slot_experts_ptr,
        slot_cols_ptr,
        act_out_ptr,
        N,
        H,
        S,
        D_FF,
        TOP_K_E: tl.constexpr,
        stride_hsn,
        stride_hsh,
        stride_tkin,
        stride_tkik,
        stride_tkwn,
        stride_tkwk,
        stride_gue,
        stride_gud,
        stride_guh,
        stride_actn,
        stride_acts,
        ACT_TYPE: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        """
        Fused 3D MoE sparse activation gather across ALL active `(expert, col)` slots
        in one layer (`grid = (S, N)`), skipping ~94% unrouted `(slot, token)` pairs
        before touching `hs` or `gate_up_proj`. Supports both `out_in` & `in_out` strides.
        """
        pid_s = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)

        e_s = tl.load(slot_experts_ptr + pid_s).to(tl.int64)
        c_s = tl.load(slot_cols_ptr + pid_s).to(tl.int64)

        # Accumulate router weight over TOP_K_E slots matching expert e_s
        w_sum = tl.sum(tl.zeros((1,), dtype=tl.float32), axis=0)
        matched = tl.sum(tl.zeros((1,), dtype=tl.int32), axis=0)
        for kp in tl.static_range(0, TOP_K_E):
            ei_k = tl.load(tki_ptr + pid_n * stride_tkin + kp * stride_tkik).to(tl.int64)
            is_hit = ei_k == e_s
            wk = tl.load(tkw_ptr + pid_n * stride_tkwn + kp * stride_tkwk).to(tl.float32)
            w_sum += tl.where(is_hit, wk, 0.0)
            matched += is_hit.to(tl.int32)

        out_val = tl.sum(tl.zeros((1,), dtype=tl.float32), axis=0)
        if matched > 0:
            gate_acc = tl.sum(tl.zeros((1,), dtype=tl.float32), axis=0)
            up_acc = tl.sum(tl.zeros((1,), dtype=tl.float32), axis=0)
            gu_e_base = gu_ptr + e_s * stride_gue
            gate_row_base = gu_e_base + c_s * stride_gud
            up_row_base = gu_e_base + (D_FF + c_s) * stride_gud
            hs_row_base = hs_ptr + pid_n * stride_hsn

            for h0 in range(0, H, BLOCK_H):
                offs_h = (h0 + tl.arange(0, BLOCK_H)).to(tl.int64)
                mask_h = offs_h < H
                hv = tl.load(hs_row_base + offs_h * stride_hsh, mask=mask_h, other=0.0).to(tl.float32)
                gv = tl.load(gate_row_base + offs_h * stride_guh, mask=mask_h, other=0.0).to(tl.float32)
                uv = tl.load(up_row_base + offs_h * stride_guh, mask=mask_h, other=0.0).to(tl.float32)
                gate_acc += tl.sum(hv * gv)
                up_acc += tl.sum(hv * uv)

            if ACT_TYPE == 0:  # SiLU
                act_v = gate_acc * tl.sigmoid(gate_acc)
            elif ACT_TYPE == 1:  # GeGLU tanh approx: 0.5*x*(1 + tanh(sqrt(2/pi)*(x + 0.044715*x^3)))
                z = 0.7978845608028654 * (gate_acc + 0.044715 * gate_acc * gate_acc * gate_acc)
                tanh_z = 2.0 * tl.sigmoid(2.0 * z) - 1.0
                act_v = 0.5 * gate_acc * (1.0 + tanh_z)
            elif ACT_TYPE == 2:  # ReLU^2
                r = tl.maximum(gate_acc, 0.0)
                act_v = r * r
            else:
                act_v = gate_acc

            out_val = act_v * up_acc * w_sum

        tl.store(act_out_ptr + pid_n * stride_actn + pid_s * stride_acts, out_val)

    @triton.jit
    def _triton_wonm_moe_sparse_sgd_scatter_kernel(
        w_ptr,
        slot_experts_ptr,
        slot_cols_ptr,
        orig_ptr,
        delta_ptr,
        grad_ptr,
        clipped_out_ptr,
        norm2_out_ptr,
        M,
        S,
        stride_we,
        stride_wm,
        stride_wn,
        stride_om,
        stride_os,
        stride_dm,
        stride_ds,
        stride_gm,
        stride_gs,
        l_bud,
        eff_max_lr,
        USE_GLOBAL_SC: tl.constexpr,
        global_sc_ptr,
        global_valid_ptr,
        BLOCK_M: tl.constexpr,
        BLOCK_S: tl.constexpr,
    ):
        """
        Single-CTA per-layer fused 3D MoE Clipped Trust-Region Sparse SGD + FP32
        accumulation + direct 3D `down_proj` scatter across all active `(expert, col)` slots.
        Supports both `out_in` (`stride_wm=d_ff, stride_wn=1`) and `in_out` (`stride_wm=1, stride_wn=d_model`).
        """
        if USE_GLOBAL_SC:
            valid_step = tl.load(global_valid_ptr) != 0
            sc = tl.load(global_sc_ptr).to(tl.float32)
        else:
            gn2 = tl.sum(tl.zeros((1,), dtype=tl.float32), axis=0)
            has_bad = tl.sum(tl.zeros((1,), dtype=tl.int32), axis=0)
            for m0 in range(0, M, BLOCK_M):
                offs_m = (m0 + tl.arange(0, BLOCK_M)).to(tl.int64)
                mask_m = offs_m < M
                for s0 in range(0, S, BLOCK_S):
                    offs_s = (s0 + tl.arange(0, BLOCK_S)).to(tl.int64)
                    mask_s = offs_s < S
                    ms = mask_m[:, None] & mask_s[None, :]
                    g = tl.load(grad_ptr + offs_m[:, None] * stride_gm + offs_s[None, :] * stride_gs, mask=ms, other=0.0).to(tl.float32)
                    bad = (g - g) != 0.0
                    has_bad += tl.sum(bad.to(tl.int32))
                    g_safe = tl.where(bad, 0.0, g)
                    gn2 += tl.sum(g_safe * g_safe)

            gn2_fin = (gn2 - gn2) == 0.0
            gn_sqrt = tl.sqrt(tl.where(gn2_fin & (gn2 > 0.0), gn2, 1.0))
            valid_step = (has_bad == 0) & gn2_fin & (gn2 > 0.0) & (gn_sqrt > 1e-12)
            raw_sc = tl.where(valid_step, l_bud / tl.where(valid_step, gn_sqrt, 1.0), 0.0)
            sc = tl.where(valid_step, tl.minimum(eff_max_lr, raw_sc), 0.0)
            clipped = tl.where(valid_step & (raw_sc > eff_max_lr), 1, 0).to(tl.int32)
            tl.store(clipped_out_ptr, clipped)
            tl.store(norm2_out_ptr, tl.where(valid_step, gn2, 0.0))

        for m0 in range(0, M, BLOCK_M):
            offs_m = (m0 + tl.arange(0, BLOCK_M)).to(tl.int64)
            mask_m = offs_m < M
            for s0 in range(0, S, BLOCK_S):
                offs_s = (s0 + tl.arange(0, BLOCK_S)).to(tl.int64)
                mask_s = offs_s < S
                e_idx = tl.load(slot_experts_ptr + offs_s, mask=mask_s, other=0).to(tl.int64)
                c_idx = tl.load(slot_cols_ptr + offs_s, mask=mask_s, other=0).to(tl.int64)
                ms = mask_m[:, None] & mask_s[None, :]
                store_mask = ms & valid_step

                g = tl.load(grad_ptr + offs_m[:, None] * stride_gm + offs_s[None, :] * stride_gs, mask=ms, other=0.0).to(tl.float32)
                orig = tl.load(orig_ptr + offs_m[:, None] * stride_om + offs_s[None, :] * stride_os, mask=ms, other=0.0).to(tl.float32)
                delta = tl.load(delta_ptr + offs_m[:, None] * stride_dm + offs_s[None, :] * stride_ds, mask=ms, other=0.0).to(tl.float32)

                step = tl.where(valid_step, sc * g, 0.0)
                new_delta = delta - step
                new_w = (orig + new_delta).to(w_ptr.dtype.element_ty)

                tl.store(delta_ptr + offs_m[:, None] * stride_dm + offs_s[None, :] * stride_ds, new_delta, mask=store_mask)
                w_ptrs = w_ptr + e_idx[None, :] * stride_we + offs_m[:, None] * stride_wm + c_idx[None, :] * stride_wn
                tl.store(w_ptrs, new_w, mask=store_mask)


# ---------------------------------------------------------------------------
# Python / Triton Dispatch Helpers (Exact Parity Across CUDA+Triton & CPU/Win)
# ---------------------------------------------------------------------------
def triton_sparse_gather_bwd_dw(
    d_out: torch.Tensor,
    a: torch.Tensor,
    cols: Optional[torch.Tensor] = None,
    use_triton: bool = True,
) -> torch.Tensor:
    """
    Compute exact FP32 sparse weight gradient `g_sel = d_out_2d^T @ a_sel` (`[d_model, K]`).
    When `cols` is provided, gathers `a[:, cols]` fused on-the-fly in Triton without
    materializing intermediate `[N, K]` or `[N, d_model]` FP32 tensors.
    """
    d_out_2d = d_out.reshape(-1, d_out.shape[-1])
    a_2d = a.reshape(-1, a.shape[-1])
    n_tok, d_model = d_out_2d.shape
    k_cols = int(cols.numel()) if cols is not None else int(a_2d.shape[1])
    if k_cols == 0:
        return torch.empty((d_model, 0), dtype=torch.float32, device=d_out.device)

    if _use_triton_for(d_out_2d, use_triton):
        d_c = d_out_2d if d_out_2d.stride(1) == 1 else d_out_2d.contiguous()
        a_c = a_2d if a_2d.stride(1) == 1 else a_2d.contiguous()
        g_out = torch.empty((d_model, k_cols), dtype=torch.float32, device=d_out.device)
        use_cols = cols is not None
        cols_i64 = cols.to(device=d_out.device, dtype=torch.int64).contiguous() if use_cols else g_out  # dummy ptr
        block_m, block_n, block_k = 64, 16, 16
        grid = (triton.cdiv(d_model, block_m), triton.cdiv(k_cols, block_k))
        _triton_sparse_gather_bwd_dw_kernel[grid](
            d_c,
            a_c,
            cols_i64,
            g_out,
            n_tok,
            d_model,
            k_cols,
            d_c.stride(0),
            d_c.stride(1),
            a_c.stride(0),
            a_c.stride(1),
            g_out.stride(0),
            g_out.stride(1),
            USE_COLS=use_cols,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
        )
        return g_out

    a_sel = a_2d.index_select(1, cols) if cols is not None else a_2d
    return torch.matmul(d_out_2d.float().transpose(0, 1), a_sel.float())


def _sparse_fwd_add_inplace(
    out: torch.Tensor,
    a_sel: torch.Tensor,
    delta: torch.Tensor,
    use_triton: bool = True,
) -> torch.Tensor:
    """In-place `out += (a_sel @ delta.T).to(out.dtype)` for standalone non-folded deltas."""
    if _use_triton_for(out, use_triton) and out.is_contiguous():
        out_2d = out.reshape(-1, out.shape[-1])
        a_2d = a_sel.reshape(-1, a_sel.shape[-1]).contiguous()
        d_c = delta.contiguous()
        n_tok, d_model = out_2d.shape
        k_cols = a_2d.shape[1]
        block_n, block_m, block_k = 16, 64, 16
        grid = (triton.cdiv(n_tok, block_n), triton.cdiv(d_model, block_m))
        _triton_sparse_fwd_add_kernel[grid](
            out_2d,
            a_2d,
            d_c,
            n_tok,
            d_model,
            k_cols,
            out_2d.stride(0),
            out_2d.stride(1),
            a_2d.stride(0),
            a_2d.stride(1),
            d_c.stride(0),
            d_c.stride(1),
            BLOCK_N=block_n,
            BLOCK_M=block_m,
            BLOCK_K=block_k,
        )
        return out

    delta_out = F.linear(a_sel.to(delta.dtype), delta)
    return out + delta_out.to(out.dtype)


def _sparse_bwd_da_patch_inplace(
    d_a: torch.Tensor,
    d_out: torch.Tensor,
    delta: torch.Tensor,
    cols: torch.Tensor,
    use_triton: bool = True,
) -> torch.Tensor:
    """In-place sparse patch `d_a[..., cols] += (d_out @ delta).to(d_a.dtype)` with zero full-width alloc."""
    da_2d = d_a.reshape(-1, d_a.shape[-1])
    do_2d = d_out.reshape(-1, d_out.shape[-1])
    if _use_triton_for(da_2d, use_triton) and da_2d.is_contiguous():
        do_c = do_2d if do_2d.stride(1) == 1 else do_2d.contiguous()
        del_c = delta.contiguous()
        cols_i64 = cols.to(device=da_2d.device, dtype=torch.int64).contiguous()
        n_tok, d_model = do_c.shape
        k_cols = int(cols_i64.numel())
        block_n, block_k, block_m = 16, 16, 64
        grid = (triton.cdiv(n_tok, block_n), triton.cdiv(k_cols, block_k))
        _triton_sparse_bwd_da_patch_kernel[grid](
            da_2d,
            do_c,
            del_c,
            cols_i64,
            n_tok,
            d_model,
            k_cols,
            da_2d.stride(0),
            da_2d.stride(1),
            do_c.stride(0),
            do_c.stride(1),
            del_c.stride(0),
            del_c.stride(1),
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            BLOCK_M=block_m,
        )
        return d_a

    # Pure-PyTorch fallback: still writes ONLY the k_l active columns (no full [N, d_ff] zero alloc!)
    d_a_sel = torch.matmul(do_2d.to(delta.dtype), delta).to(da_2d.dtype)
    da_2d.index_add_(1, cols, d_a_sel)
    return d_a


@torch.no_grad()
def triton_wonm_sparse_sgd_scatter(
    weight_2d: torch.Tensor,
    cols: torch.Tensor,
    orig_fp32: torch.Tensor,
    delta_fp32: torch.Tensor,
    grad_fp32: torch.Tensor,
    l_bud: float,
    eff_max_lr: float,
    clipped_out: torch.Tensor,
    norm2_out: torch.Tensor,
    use_triton: bool = True,
) -> None:
    """
    Per-layer zero-sync fused Clipped Trust-Region Sparse SGD + FP32 delta accumulation
    + direct scatter into `weight_2d[:, cols]`.
    """
    m_dim, k_cols = grad_fp32.shape
    if k_cols == 0:
        clipped_out.zero_()
        norm2_out.zero_()
        return

    if _use_triton_for(weight_2d, use_triton):
        cols_i64 = cols.to(device=weight_2d.device, dtype=torch.int64).contiguous()
        g_c = grad_fp32.float().contiguous()
        o_c = orig_fp32.contiguous()
        d_c = delta_fp32 if delta_fp32.is_contiguous() else delta_fp32.contiguous()
        _triton_wonm_sparse_sgd_scatter_kernel[(1,)](
            weight_2d,
            cols_i64,
            o_c,
            d_c,
            g_c,
            clipped_out,
            norm2_out,
            m_dim,
            k_cols,
            weight_2d.stride(0),
            weight_2d.stride(1),
            o_c.stride(0),
            o_c.stride(1),
            d_c.stride(0),
            d_c.stride(1),
            g_c.stride(0),
            g_c.stride(1),
            float(l_bud),
            float(eff_max_lr),
            BLOCK_M=128,
            BLOCK_K=16,
        )
        if d_c is not delta_fp32:
            delta_fp32.copy_(d_c)
        return

    # Pure-PyTorch GPU/CPU fallback (zero per-layer `.item()` syncs on GPU!)
    g = grad_fp32.float()
    if weight_2d.is_cuda:
        is_fin = torch.isfinite(g).all()
        gn2 = torch.where(is_fin, g.pow(2).sum(), g.new_zeros(()))
        gn_sqrt = torch.sqrt(gn2.clamp(min=0.0))
        valid = is_fin & torch.isfinite(gn_sqrt) & (gn_sqrt > 1e-12)
        safe_gn = torch.where(valid, gn_sqrt, gn_sqrt.new_ones(()))
        raw_sc = torch.where(valid, g.new_tensor(float(l_bud)) / safe_gn, g.new_zeros(()))
        sc = torch.where(valid, raw_sc.clamp(max=float(eff_max_lr)), g.new_zeros(()))
        clipped_out.fill_(0)
        clipped_out.copy_((valid & (raw_sc > float(eff_max_lr))).to(clipped_out.dtype))
        norm2_out.copy_(torch.where(valid, gn2, gn2.new_zeros(())))
        step = torch.where(valid, sc * g, torch.zeros_like(g))
        delta_fp32.sub_(step)
        weight_2d[:, cols] = (orig_fp32 + delta_fp32).to(weight_2d.dtype)
    else:
        if not torch.isfinite(g).all():
            clipped_out.zero_()
            norm2_out.zero_()
            return
        gn2_f = float(g.pow(2).sum().item())
        gn_sqrt_f = math.sqrt(gn2_f) if (math.isfinite(gn2_f) and gn2_f >= 0.0) else float("nan")
        if not math.isfinite(gn_sqrt_f) or gn_sqrt_f <= 1e-12:
            clipped_out.zero_()
            norm2_out.zero_()
            return
        raw_sc_f = float(l_bud) / gn_sqrt_f
        sc_f = min(float(eff_max_lr), raw_sc_f)
        clipped_out.fill_(1 if raw_sc_f > float(eff_max_lr) else 0)
        norm2_out.fill_(gn2_f)
        delta_fp32.sub_(sc_f * g)
        weight_2d[:, cols] = (orig_fp32 + delta_fp32).to(weight_2d.dtype)


@torch.no_grad()
def _wonm_apply_global_sc_scatter(
    weight_2d: torch.Tensor,
    cols: torch.Tensor,
    orig_fp32: torch.Tensor,
    delta_fp32: torch.Tensor,
    grad_fp32: torch.Tensor,
    sc_t: torch.Tensor,
    valid_t: torch.Tensor,
    use_triton: bool = True,
) -> None:
    """Zero-sync global-norm delta update + native scatter into `weight_2d[:, cols]`."""
    m_dim, k_cols = grad_fp32.shape
    if k_cols == 0:
        return
    if _use_triton_for(weight_2d, use_triton):
        cols_i64 = cols.to(device=weight_2d.device, dtype=torch.int64).contiguous()
        g_c = grad_fp32.float().contiguous()
        o_c = orig_fp32.contiguous()
        d_c = delta_fp32 if delta_fp32.is_contiguous() else delta_fp32.contiguous()
        block_m, block_k = 128, 16
        grid = (triton.cdiv(m_dim, block_m), triton.cdiv(k_cols, block_k))
        _triton_wonm_apply_global_sc_scatter_kernel[grid](
            weight_2d,
            cols_i64,
            o_c,
            d_c,
            g_c,
            sc_t,
            valid_t,
            m_dim,
            k_cols,
            weight_2d.stride(0),
            weight_2d.stride(1),
            o_c.stride(0),
            o_c.stride(1),
            d_c.stride(0),
            d_c.stride(1),
            g_c.stride(0),
            g_c.stride(1),
            BLOCK_M=block_m,
            BLOCK_K=block_k,
        )
        if d_c is not delta_fp32:
            delta_fp32.copy_(d_c)
        return

    valid_b = valid_t.to(torch.bool)
    g = grad_fp32.float()
    step = torch.where(valid_b, sc_t * g, torch.zeros_like(g))
    delta_fp32.sub_(step)
    weight_2d[:, cols] = (orig_fp32 + delta_fp32).to(weight_2d.dtype)


def triton_moe_sparse_bwd_dw(
    d_out_2d: torch.Tensor,
    hs_2d: torch.Tensor,
    tki_2d: torch.Tensor,
    tkw_2d: torch.Tensor,
    gu_weight: torch.Tensor,
    slot_experts: torch.Tensor,
    slot_cols: torch.Tensor,
    d_ff: int,
    is_out_in: bool,
    act_fn: Callable[[torch.Tensor], torch.Tensor],
    act_type_id: int = ACT_OTHER,
    use_triton: bool = True,
) -> torch.Tensor:
    """
    Compute exact FP32 MoE sparse column gradient `[d_model, S]` across all active
    `(expert, col)` pairs in one layer with ZERO Python expert loops on CUDA+Triton
    (and clean vectorized PyTorch fallback on CPU/Windows or custom `act_fn`).
    """
    n_tok, h_dim = hs_2d.shape
    n_slots = int(slot_experts.numel())
    if n_slots == 0:
        return torch.empty((h_dim, 0), dtype=torch.float32, device=d_out_2d.device)

    top_k_e = int(tki_2d.shape[1])
    if _use_triton_for(d_out_2d, use_triton) and act_type_id in (ACT_SILU, ACT_GELU_TANH, ACT_RELU2):
        hs_c = hs_2d.contiguous()
        tki_c = tki_2d.contiguous()
        tkw_c = tkw_2d.contiguous()
        se_i64 = slot_experts.to(device=d_out_2d.device, dtype=torch.int64).contiguous()
        sc_i64 = slot_cols.to(device=d_out_2d.device, dtype=torch.int64).contiguous()
        act_buf = torch.empty((n_tok, n_slots), dtype=torch.float32, device=d_out_2d.device)

        if is_out_in:
            # gu_weight: [E, 2*d_ff, H]
            s_gue, s_gud, s_guh = gu_weight.stride(0), gu_weight.stride(1), gu_weight.stride(2)
        else:
            # gu_weight: [E, H, 2*d_ff]
            s_gue, s_gud, s_guh = gu_weight.stride(0), gu_weight.stride(2), gu_weight.stride(1)

        _triton_moe_sparse_act_gather_kernel[(n_slots, n_tok)](
            hs_c,
            tki_c,
            tkw_c,
            gu_weight,
            se_i64,
            sc_i64,
            act_buf,
            n_tok,
            h_dim,
            n_slots,
            d_ff,
            TOP_K_E=top_k_e,
            stride_hsn=hs_c.stride(0),
            stride_hsh=hs_c.stride(1),
            stride_tkin=tki_c.stride(0),
            stride_tkik=tki_c.stride(1),
            stride_tkwn=tkw_c.stride(0),
            stride_tkwk=tkw_c.stride(1),
            stride_gue=s_gue,
            stride_gud=s_gud,
            stride_guh=s_guh,
            stride_actn=act_buf.stride(0),
            stride_acts=act_buf.stride(1),
            ACT_TYPE=act_type_id,
            BLOCK_H=256,
        )
        return triton_sparse_gather_bwd_dw(d_out_2d, act_buf, cols=None, use_triton=True)

    # Pure-PyTorch vectorized fallback (ZERO F.one_hot, ZERO Python loop over experts!)
    # Gather gate & up rows for all S slots simultaneously: [S, H]
    se = slot_experts.to(device=hs_2d.device, dtype=torch.long)
    sc = slot_cols.to(device=hs_2d.device, dtype=torch.long)
    if is_out_in:
        w_gate = gu_weight[se, sc, :]  # [S, H]
        w_up = gu_weight[se, d_ff + sc, :]  # [S, H]
    else:
        w_gate = gu_weight[se, :, sc]  # [S, H]
        w_up = gu_weight[se, :, d_ff + sc]  # [S, H]

    # Router match mask: [N, K, S] -> summed router weight [N, S]
    match = tki_2d.long().unsqueeze(-1) == se.view(1, 1, n_slots)
    w_ns = (match.to(tkw_2d.dtype) * tkw_2d.unsqueeze(-1)).sum(dim=1)  # [N, S]

    # Compute gated activation ONLY across the S active slots: [N, S]
    gate = torch.matmul(hs_2d.float(), w_gate.float().transpose(0, 1))
    up = torch.matmul(hs_2d.float(), w_up.float().transpose(0, 1))
    act_ns = act_fn(gate) * up * w_ns.float()  # [N, S]
    return torch.matmul(d_out_2d.float().transpose(0, 1), act_ns)  # [H, S]


@torch.no_grad()
def _wonm_moe_sparse_sgd_scatter(
    down_proj_3d: torch.Tensor,
    is_out_in: bool,
    slot_experts: torch.Tensor,
    slot_cols: torch.Tensor,
    orig_fp32: torch.Tensor,
    delta_fp32: torch.Tensor,
    grad_fp32: torch.Tensor,
    l_bud: float,
    eff_max_lr: float,
    clipped_out: torch.Tensor,
    norm2_out: torch.Tensor,
    use_global_sc: bool = False,
    global_sc_t: Optional[torch.Tensor] = None,
    global_valid_t: Optional[torch.Tensor] = None,
    use_triton: bool = True,
) -> None:
    """Fused 3D MoE clipped sparse SGD + FP32 accumulation + direct 3D `down_proj` scatter."""
    m_dim, n_slots = grad_fp32.shape
    if n_slots == 0:
        if not use_global_sc:
            clipped_out.zero_()
            norm2_out.zero_()
        return

    if _use_triton_for(down_proj_3d, use_triton):
        se_i64 = slot_experts.to(device=down_proj_3d.device, dtype=torch.int64).contiguous()
        sc_i64 = slot_cols.to(device=down_proj_3d.device, dtype=torch.int64).contiguous()
        g_c = grad_fp32.float().contiguous()
        o_c = orig_fp32.contiguous()
        d_c = delta_fp32 if delta_fp32.is_contiguous() else delta_fp32.contiguous()
        if is_out_in:
            s_we, s_wm, s_wn = down_proj_3d.stride(0), down_proj_3d.stride(1), down_proj_3d.stride(2)
        else:
            s_we, s_wm, s_wn = down_proj_3d.stride(0), down_proj_3d.stride(2), down_proj_3d.stride(1)

        dummy_sc = global_sc_t if global_sc_t is not None else norm2_out
        dummy_val = global_valid_t if global_valid_t is not None else clipped_out
        _triton_wonm_moe_sparse_sgd_scatter_kernel[(1,)](
            down_proj_3d,
            se_i64,
            sc_i64,
            o_c,
            d_c,
            g_c,
            clipped_out,
            norm2_out,
            m_dim,
            n_slots,
            s_we,
            s_wm,
            s_wn,
            o_c.stride(0),
            o_c.stride(1),
            d_c.stride(0),
            d_c.stride(1),
            g_c.stride(0),
            g_c.stride(1),
            float(l_bud),
            float(eff_max_lr),
            USE_GLOBAL_SC=use_global_sc,
            global_sc_ptr=dummy_sc,
            global_valid_ptr=dummy_val,
            BLOCK_M=128,
            BLOCK_S=16,
        )
        if d_c is not delta_fp32:
            delta_fp32.copy_(d_c)
        return

    # Pure-PyTorch vectorized fallback (works on CPU & Windows CUDA without Triton)
    g = grad_fp32.float()
    se = slot_experts.to(device=down_proj_3d.device, dtype=torch.long)
    sc = slot_cols.to(device=down_proj_3d.device, dtype=torch.long)
    if use_global_sc:
        assert global_sc_t is not None and global_valid_t is not None
        valid_b = global_valid_t.to(torch.bool)
        step = torch.where(valid_b, global_sc_t * g, torch.zeros_like(g))
        delta_fp32.sub_(step)
        new_w = (orig_fp32 + delta_fp32).to(down_proj_3d.dtype)
        if is_out_in:
            down_proj_3d[se, :, sc] = new_w.transpose(0, 1)
        else:
            down_proj_3d[se, sc, :] = new_w.transpose(0, 1)
        return

    if down_proj_3d.is_cuda:
        is_fin = torch.isfinite(g).all()
        gn2 = torch.where(is_fin, g.pow(2).sum(), g.new_zeros(()))
        gn_sqrt = torch.sqrt(gn2.clamp(min=0.0))
        valid = is_fin & torch.isfinite(gn_sqrt) & (gn_sqrt > 1e-12)
        safe_gn = torch.where(valid, gn_sqrt, gn_sqrt.new_ones(()))
        raw_sc = torch.where(valid, g.new_tensor(float(l_bud)) / safe_gn, g.new_zeros(()))
        step_sc = torch.where(valid, raw_sc.clamp(max=float(eff_max_lr)), g.new_zeros(()))
        clipped_out.copy_((valid & (raw_sc > float(eff_max_lr))).to(clipped_out.dtype))
        norm2_out.copy_(torch.where(valid, gn2, gn2.new_zeros(())))
        step = torch.where(valid, step_sc * g, torch.zeros_like(g))
        delta_fp32.sub_(step)
    else:
        if not torch.isfinite(g).all():
            clipped_out.zero_()
            norm2_out.zero_()
            return
        gn2_f = float(g.pow(2).sum().item())
        gn_sqrt_f = math.sqrt(gn2_f) if (math.isfinite(gn2_f) and gn2_f >= 0.0) else float("nan")
        if not math.isfinite(gn_sqrt_f) or gn_sqrt_f <= 1e-12:
            clipped_out.zero_()
            norm2_out.zero_()
            return
        raw_sc_f = float(l_bud) / gn_sqrt_f
        step_sc_f = min(float(eff_max_lr), raw_sc_f)
        clipped_out.fill_(1 if raw_sc_f > float(eff_max_lr) else 0)
        norm2_out.fill_(gn2_f)
        delta_fp32.sub_(step_sc_f * g)

    new_w = (orig_fp32 + delta_fp32).to(down_proj_3d.dtype)
    if is_out_in:
        down_proj_3d[se, :, sc] = new_w.transpose(0, 1)
    else:
        down_proj_3d[se, sc, :] = new_w.transpose(0, 1)


# ---------------------------------------------------------------------------
# Configuration & Shared Math Primitives (API-Compatible with wonm.py)
# ---------------------------------------------------------------------------
@dataclass
class WONMConfig:
    """Configuration for Write-Once Native Memory (v2) continual updates."""

    top_k: int = 256
    step_scale: float = 0.30
    max_lr: float = 0.75
    per_layer_norm: bool = True
    steps_per_example: int = 3
    stop_loss: float = 0.05
    c_max: int = 1
    bg_protect_quantile: float = 0.85
    beta_stream: float = 2.0
    gamma_floor: float = 0.01
    soft_alpha: float = 0.0
    min_act_rel: float = 0.0
    alloc_policy: str = "per_layer"
    mid_band_range: tuple[float, float] = (0.25, 0.80)
    token_scope: str = "full"
    surprise_gate: bool = False
    scale_by_weight_rms: bool = True
    ref_weight_rms: float = 0.025
    # Pillar 2 kernel & systems controls (all defaults preserve exact <1e-6 parity)
    backward_mode: str = "exact"       # "exact" (<1e-6 parity) | "residual_bypass" (opt-in fast approx)
    fuse_pass0_step1: bool = True      # Exact Pass-0 + Step-1 fusion when zero active dropout
    use_triton: bool = True            # Auto-dispatch @triton.jit on CUDA; PyTorch fallback on CPU/Win
    compute_loss_after: bool = True    # Exact post-step diagnostic forward (False skips 1 full fwd)


def nonzero_layer_median(
    bg_e2: torch.Tensor, min_val: float = 1e-8, fallback: float = 1e-6
) -> torch.Tensor:
    """Per-layer median strictly over positive entries (prevents zero-floor collapse)."""
    n_layers = bg_e2.shape[0]
    meds = []
    for li in range(n_layers):
        row = bg_e2[li].reshape(-1)
        pos = row[row > 0]
        if pos.numel() > 0:
            meds.append(pos.median().clamp(min=min_val))
        else:
            meds.append(torch.tensor(fallback, device=bg_e2.device, dtype=bg_e2.dtype))
    out_shape = (n_layers,) + (1,) * (bg_e2.ndim - 1)
    return torch.stack(meds).view(out_shape)


def compute_surprise_weighted_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    base_nll: Optional[torch.Tensor] = None,
    floor_weight: float = 0.05,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Surprise-Gated Causal LM Loss (SG-WONM) matching wonm.py exactly."""
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    valid = shift_labels != -100
    if not valid.any():
        zero = logits.sum() * 0.0
        return zero, torch.zeros_like(shift_labels, dtype=torch.float32)

    per_tok = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=-100,
        reduction="none",
    ).view_as(shift_labels)

    ref_nll = per_tok.detach() if base_nll is None else base_nll
    v_nll = ref_nll[valid]
    med = v_nll.median()
    w = ((ref_nll - med).clamp(min=0.0) + floor_weight) * valid.float()
    loss = (per_tok * w).sum() / w.sum().clamp(min=1e-6)
    return loss, per_tok.detach()


def _get_decoder_layers(model: nn.Module) -> nn.ModuleList:
    base = getattr(model, "model", model)
    if hasattr(base, "language_model") and hasattr(base.language_model, "layers"):
        return base.language_model.layers
    if hasattr(base, "layers"):
        return base.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    raise ValueError(f"Unsupported CausalLM layout: {type(model).__name__}")


def _get_down_proj(layer: nn.Module) -> nn.Linear:
    mlp = getattr(layer, "mlp", None) or getattr(layer, "feed_forward", None)
    if mlp is not None:
        for attr in ("down_proj", "w2", "c_proj"):
            mod = getattr(mlp, attr, None)
            if isinstance(mod, nn.Linear):
                return mod
    raise ValueError(f"Could not locate MLP down_proj Linear on layer {type(layer).__name__}")


def _get_experts_mod(layer: nn.Module) -> Optional[nn.Module]:
    if hasattr(layer, "experts") and hasattr(layer.experts, "down_proj"):
        return layer.experts
    if hasattr(layer, "mlp") and hasattr(layer.mlp, "experts") and hasattr(layer.mlp.experts, "down_proj"):
        return layer.mlp.experts
    return None


def inspect_expert_layout(exp_mod: nn.Module) -> dict[str, Any]:
    """Auto-detect fused 3D MoE weight layout (`out_in` vs `in_out`)."""
    if not (hasattr(exp_mod, "gate_up_proj") and hasattr(exp_mod, "down_proj")):
        raise RuntimeError(
            f"Experts module {type(exp_mod).__name__} lacks fused `gate_up_proj`/`down_proj` tensors."
        )
    gu = exp_mod.gate_up_proj
    dp = exp_mod.down_proj
    if gu.ndim != 3 or dp.ndim != 3:
        raise RuntimeError(f"Expected 3D fused expert tensors, got gate_up={tuple(gu.shape)}, down={tuple(dp.shape)}")
    num_experts = int(dp.shape[0])
    if gu.shape[1] == 2 * dp.shape[2] and gu.shape[2] == dp.shape[1]:
        layout = "out_in"
        d_model, d_ff = int(dp.shape[1]), int(dp.shape[2])
    elif gu.shape[2] == 2 * dp.shape[1] and gu.shape[1] == dp.shape[2]:
        layout = "in_out"
        d_ff, d_model = int(dp.shape[1]), int(dp.shape[2])
    else:
        raise RuntimeError(f"Unrecognized 3D MoE shapes: gate_up={tuple(gu.shape)}, down={tuple(dp.shape)}")

    act_fn = getattr(exp_mod, "act_fn", F.silu)
    sig = inspect.signature(exp_mod.forward)
    return {
        "num_experts": num_experts,
        "d_model": d_model,
        "d_ff": d_ff,
        "layout": layout,
        "act_fn": act_fn,
        "act_type_id": _detect_act_type_id(act_fn),
        "fwd_sig": sig,
    }


def _extract_moe_forward_tensors(
    sig: inspect.Signature,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Kwarg-safe and argument-order-safe extractor for `(hidden_states, top_k_index, top_k_weights)`."""
    bound = sig.bind_partial(*args, **kwargs)
    bound.apply_defaults()
    named = list(bound.arguments.items())

    hidden_states: Optional[torch.Tensor] = None
    top_k_index: Optional[torch.Tensor] = None
    top_k_weights: Optional[torch.Tensor] = None
    leftovers: list[tuple[str, torch.Tensor]] = []

    for name, val in named:
        if not torch.is_tensor(val):
            continue
        lname = name.lower()
        if hidden_states is None and ("hidden" in lname or lname in ("x", "hs", "inputs")):
            hidden_states = val
        elif top_k_index is None and ("index" in lname or "indices" in lname or "selected" in lname or not val.is_floating_point()):
            top_k_index = val
        elif top_k_weights is None and ("weight" in lname or "score" in lname or "gate" in lname):
            top_k_weights = val
        else:
            leftovers.append((lname, val))

    for _lname, val in leftovers:
        if hidden_states is None:
            hidden_states = val
        elif top_k_index is None and not val.is_floating_point():
            top_k_index = val
        elif top_k_weights is None:
            top_k_weights = val
        elif top_k_index is None:
            top_k_index = val

    if hidden_states is None or top_k_index is None or top_k_weights is None:
        raise TypeError(f"Could not extract MoE inputs from {[k for k, _ in named]}")
    return hidden_states, top_k_index, top_k_weights


def _compute_expert_act(
    mod: nn.Module,
    layout_info: dict[str, Any],
    e_i: int,
    cs: torch.Tensor,
    cols_t: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    d_ff = layout_info["d_ff"]
    act_fn = layout_info["act_fn"]
    gu = mod.gate_up_proj[e_i]
    if layout_info["layout"] == "out_in":
        if cols_t is None:
            gate, up = F.linear(cs, gu).chunk(2, dim=-1)
        else:
            gate = F.linear(cs, gu[cols_t, :])
            up = F.linear(cs, gu[d_ff + cols_t, :])
    else:
        if cols_t is None:
            gate, up = (cs @ gu).chunk(2, dim=-1)
        else:
            gate = cs @ gu[:, cols_t]
            up = cs @ gu[:, d_ff + cols_t]
    return act_fn(gate) * up


# ---------------------------------------------------------------------------
# Custom Autograd Functions (Dense SparseColLinearFunction & MoE Folded Fn)
# ---------------------------------------------------------------------------
class SparseColLinearFunction(torch.autograd.Function):
    """
    Custom autograd for frozen-weight sparse-column `down_proj`:
      - Folded mode (`is_folded=True`): `W_down[:, cols]` already holds live folded
        `(orig_fp32 + delta_fp32)`, so forward runs pure cuBLAS `F.linear(a, W_down, bias)`
        with ZERO side-branch overhead, saves ONLY compact `a_sel [N, k_l]` (~1.1 KB/layer),
        and backward runs fused Triton/PyTorch `g_sel = d_out^T @ a_sel` + stock cuBLAS
        `d_a = d_out @ W_down` (only when `ctx.needs_input_grad[0]` is True!).
      - Non-folded mode (`is_folded=False`): fuses `out += a_sel @ delta^T` in-place
        in forward and patches `d_a[..., cols] += d_out @ delta` in-place in backward
        (zero full-width `[N, d_ff]` zero-tensor allocation!).
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        a: torch.Tensor,
        delta_or_slot: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        cols: torch.Tensor,
        is_folded: bool,
        use_triton: bool,
    ) -> torch.Tensor:
        out = F.linear(a, weight, bias)
        a_sel = a.detach().index_select(-1, cols)
        if not is_folded:
            out = _sparse_fwd_add_inplace(out, a_sel, delta_or_slot.detach(), use_triton=use_triton)
            ctx.save_for_backward(a_sel, weight, cols, delta_or_slot.detach())
        else:
            ctx.save_for_backward(a_sel, weight, cols)
        ctx.is_folded = is_folded
        ctx.use_triton = use_triton
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):  # type: ignore[override]
        saved = ctx.saved_tensors
        a_sel, weight, cols = saved[0], saved[1], saved[2]
        use_triton = ctx.use_triton

        d_delta = None
        if ctx.needs_input_grad[1]:
            d_delta = triton_sparse_gather_bwd_dw(grad_out, a_sel, cols=None, use_triton=use_triton)

        d_a = None
        if ctx.needs_input_grad[0]:
            d_a = torch.matmul(grad_out.to(weight.dtype), weight)
            if not ctx.is_folded:
                delta = saved[3]
                d_a = _sparse_bwd_da_patch_inplace(d_a, grad_out, delta, cols, use_triton=use_triton)

        return d_a, d_delta, None, None, None, None, None


class _SparseColCaptureStep1Function(torch.autograd.Function):
    """
    Exact Pass-0 + Step-1 fused custom autograd for Dense `down_proj`:
      - Forward runs stock cuBLAS `F.linear(a, W_down, bias)` while capturing `cur_e2[li]`.
      - After Pass-0 forward finishes and `_select_slots` populates `capture_state["by_layer"]`,
        backward gathers ONLY `a[:, cols_l]` via fused Triton `d_out^T @ a[:, cols_l]`
        directly into `capture_state["grad_sinks"][li]`, and immediately cuts off `d_a`
        propagation at `li <= min_active_layer`.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        a: torch.Tensor,
        trigger: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        layer_idx: int,
        capture_state: dict[str, Any],
        use_triton: bool,
    ) -> torch.Tensor:
        out = F.linear(a, weight, bias)
        ctx.save_for_backward(a.detach(), weight)
        ctx.layer_idx = layer_idx
        ctx.capture_state = capture_state
        ctx.use_triton = use_triton
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):  # type: ignore[override]
        a_saved, weight = ctx.saved_tensors
        state = ctx.capture_state
        li = ctx.layer_idx
        cols = state["by_layer"].get(li, None)
        if cols is not None:
            g_sel = triton_sparse_gather_bwd_dw(grad_out, a_saved, cols=cols, use_triton=ctx.use_triton)
            state["grad_sinks"][li] = g_sel

        d_a = None
        min_l = state.get("min_active_layer", 0)
        if ctx.needs_input_grad[0] and li > min_l:
            d_a = torch.matmul(grad_out.to(weight.dtype), weight)
        return d_a, None, None, None, None, None, None


class _SparseMoEFoldedBackwardFn(torch.autograd.Function):
    """
    Zero-forward-overhead custom autograd for fused 3D MoE layers (`out_in` & `in_out`):
      - Forward returns a zero-copy view of `orig_forward` output (which ALREADY uses
        live folded `down_proj`!), saving only tiny `(hs_2d, tki_2d, tkw_2d)` inputs.
      - Backward computes exact `[d_model, S]` FP32 gradients across all active
        `(expert, col)` pairs via fused Triton (or vectorized PyTorch) and passes
        `d_out` straight through to `orig_forward` (or stops at `min_active_layer`).
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        out: torch.Tensor,
        grad_slot: torch.Tensor,
        hs_2d: torch.Tensor,
        tki_2d: torch.Tensor,
        tkw_2d: torch.Tensor,
        gu_weight: torch.Tensor,
        slot_experts: torch.Tensor,
        slot_cols: torch.Tensor,
        d_ff: int,
        is_out_in: bool,
        act_fn: Callable[[torch.Tensor], torch.Tensor],
        act_type_id: int,
        use_triton: bool,
    ) -> torch.Tensor:
        ctx.save_for_backward(hs_2d.detach(), tki_2d.detach(), tkw_2d.detach(), gu_weight, slot_experts, slot_cols)
        ctx.d_ff = d_ff
        ctx.is_out_in = is_out_in
        ctx.act_fn = act_fn
        ctx.act_type_id = act_type_id
        ctx.use_triton = use_triton
        return out.view_as(out)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):  # type: ignore[override]
        hs_2d, tki_2d, tkw_2d, gu_weight, slot_experts, slot_cols = ctx.saved_tensors
        d_slot = None
        if ctx.needs_input_grad[1]:
            d_out_2d = grad_out.reshape(-1, grad_out.shape[-1])
            d_slot = triton_moe_sparse_bwd_dw(
                d_out_2d,
                hs_2d,
                tki_2d,
                tkw_2d,
                gu_weight,
                slot_experts,
                slot_cols,
                d_ff=ctx.d_ff,
                is_out_in=ctx.is_out_in,
                act_fn=ctx.act_fn,
                act_type_id=ctx.act_type_id,
                use_triton=ctx.use_triton,
            )
        d_in_out = grad_out if ctx.needs_input_grad[0] else None
        return d_in_out, d_slot, None, None, None, None, None, None, None, None, None, None, None


class _SparseMoECaptureStep1Fn(torch.autograd.Function):
    """Exact Pass-0 + Step-1 fused custom autograd for fused 3D MoE layers."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        out: torch.Tensor,
        trigger: torch.Tensor,
        hs_2d: torch.Tensor,
        tki_2d: torch.Tensor,
        tkw_2d: torch.Tensor,
        gu_weight: torch.Tensor,
        layer_idx: int,
        d_ff: int,
        is_out_in: bool,
        act_fn: Callable[[torch.Tensor], torch.Tensor],
        act_type_id: int,
        capture_state: dict[str, Any],
        use_triton: bool,
    ) -> torch.Tensor:
        ctx.save_for_backward(hs_2d.detach(), tki_2d.detach(), tkw_2d.detach(), gu_weight)
        ctx.layer_idx = layer_idx
        ctx.d_ff = d_ff
        ctx.is_out_in = is_out_in
        ctx.act_fn = act_fn
        ctx.act_type_id = act_type_id
        ctx.capture_state = capture_state
        ctx.use_triton = use_triton
        return out.view_as(out)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):  # type: ignore[override]
        hs_2d, tki_2d, tkw_2d, gu_weight = ctx.saved_tensors
        state = ctx.capture_state
        li = ctx.layer_idx
        slot_pair = state["slots_by_layer"].get(li, None)
        if slot_pair is not None:
            se, sc = slot_pair
            d_out_2d = grad_out.reshape(-1, grad_out.shape[-1])
            g_sel = triton_moe_sparse_bwd_dw(
                d_out_2d,
                hs_2d,
                tki_2d,
                tkw_2d,
                gu_weight,
                se,
                sc,
                d_ff=ctx.d_ff,
                is_out_in=ctx.is_out_in,
                act_fn=ctx.act_fn,
                act_type_id=ctx.act_type_id,
                use_triton=ctx.use_triton,
            )
            state["grad_sinks"][li] = g_sel

        min_l = state.get("min_active_layer", 0)
        d_in_out = grad_out if (ctx.needs_input_grad[0] and li > min_l) else None
        return d_in_out, None, None, None, None, None, None, None, None, None, None, None, None


# ---------------------------------------------------------------------------
# Zero-Copy Sparse-Column Dense Wrapper (Backed by SparseColLinearFunction)
# ---------------------------------------------------------------------------
class SparseDeltaDenseWrapper:
    """
    Zero-Copy, Zero-Gradient-Buffer Sparse-Column Wrapper for Dense `down_proj` layers.

    Supports three modes seamlessly:
      1. `active_folded = (cols_t, grad_slot)` (default in `FastDenseWONM`):
         Live updated weights already live in `down_proj.weight[:, cols_t]`, so
         forward adds ZERO delta overhead and backward computes only `g_sel` via
         fused Triton/PyTorch `SparseColLinearFunction` saving only `a_sel [N, k_l]`.
      2. `active_delta = (cols_t, d_param)` (standalone non-folded delta API):
         Adds `a_sel @ d_param^T` in-place in forward and patches `d_a[:, cols_t]`
         in-place in backward with zero full-width `[N, d_ff]` zero-tensor allocation.
      3. `capture_step1_state` (exact Pass-0 + Step-1 fused pass) and `residual_bypass_cols`
         (zero-body-backward straight-through residual mode).
    """

    def __init__(self, down_proj: nn.Linear, layer_idx: int = 0, use_triton: bool = True):
        if not isinstance(down_proj, nn.Linear):
            raise TypeError(f"Expected nn.Linear down_proj, got {type(down_proj).__name__}")
        self.mod = down_proj
        self.orig_forward = down_proj.forward
        self.layer_idx = layer_idx
        self.use_triton = use_triton
        self.d_model = down_proj.out_features
        self.d_ff = down_proj.in_features
        self.active_delta: Optional[tuple[torch.Tensor, nn.Parameter]] = None
        self.active_folded: Optional[tuple[torch.Tensor, nn.Parameter]] = None
        self.capture_step1_state: Optional[dict[str, Any]] = None
        self.capture_callback: Optional[Callable[[torch.Tensor], None]] = None
        self.residual_bypass_cols: Optional[torch.Tensor] = None
        self.residual_saved_a_sel: Optional[torch.Tensor] = None
        self._installed = False

    def install(self) -> "SparseDeltaDenseWrapper":
        if self._installed:
            return self
        orig = self.orig_forward
        mod = self.mod

        def wrapped_forward(a: torch.Tensor) -> torch.Tensor:
            cb = self.capture_callback
            if cb is not None:
                cb(a)

            cs1 = self.capture_step1_state
            if cs1 is not None:
                return _SparseColCaptureStep1Function.apply(
                    a, cs1["trigger"], mod.weight, mod.bias, self.layer_idx, cs1, self.use_triton
                )

            rb_cols = self.residual_bypass_cols
            if rb_cols is not None:
                self.residual_saved_a_sel = a.detach().index_select(-1, rb_cols)
                return orig(a)

            af = self.active_folded
            if af is not None:
                cols_t, grad_slot = af
                return SparseColLinearFunction.apply(
                    a, grad_slot, mod.weight, mod.bias, cols_t, True, self.use_triton
                )

            ad = self.active_delta
            if ad is not None:
                cols_t, d_param = ad
                return SparseColLinearFunction.apply(
                    a, d_param, mod.weight, mod.bias, cols_t, False, self.use_triton
                )

            return orig(a)

        self.mod.forward = wrapped_forward
        self._installed = True
        return self

    def uninstall(self) -> None:
        if self._installed:
            self.mod.forward = self.orig_forward
            self._installed = False
            self.clear_state()

    def clear_state(self) -> None:
        self.active_delta = None
        self.active_folded = None
        self.capture_step1_state = None
        self.capture_callback = None
        self.residual_bypass_cols = None
        self.residual_saved_a_sel = None

    def __enter__(self) -> "SparseDeltaDenseWrapper":
        return self.install()

    def __exit__(self, _exc_type, _exc_val, _exc_tb) -> None:
        self.uninstall()

    @torch.no_grad()
    def fold_into_weight(self, cols_t: torch.Tensor, delta: torch.Tensor) -> None:
        """Fold sparse FP32 delta `[d_model, k_l]` into native `down_proj.weight[:, cols_t]`."""
        w = self.mod.weight.data
        cols_dev = cols_t.to(device=w.device, dtype=torch.long)
        w[:, cols_dev] = (w[:, cols_dev].float() + delta.to(device=w.device, dtype=torch.float32)).to(w.dtype)


# ---------------------------------------------------------------------------
# FastDenseWONM: Drop-In Zero-Gradient-Buffer, Fused-Triton Dense Controller
# ---------------------------------------------------------------------------
class FastDenseWONM:
    """
    Drop-in Dense WONM v2 controller backed by `SparseColLinearFunction` and
    fused `@triton.jit` sparse backward-gather + sparse-SGD-scatter kernels.

    Key Pillar 2 upgrades over v1 `DenseWONM` and initial `SparseDeltaDenseWrapper`:
      - ZERO dense `[d_model, d_ff]` gradient buffers (`1,793 MB -> 2.62 MB` on 4B).
      - ZERO forward side-branch delta GEMM/cast/add (weights folded in-place via
        FP32-accumulated sparse scatter after each step).
      - Exact Pass-0 + Step-1 forward fusion (saves 1 full model forward per fact).
      - Zero per-layer GPU->CPU `.item()` syncs during sparse SGD steps.
      - Batched `_select_slots` (1 sync vs `L`) and batched undo snapshot (1 sync vs `k`).
      - Optional `backward_mode="residual_bypass"` for zero-body-backward speedups.
    """

    def __init__(self, model: nn.Module, config: Optional[Any] = None):
        self.model = model
        self.cfg = config if config is not None else WONMConfig()
        self.layers = _get_decoder_layers(model)
        self.down_mods = [_get_down_proj(l) for l in self.layers]
        self.n_layers = len(self.down_mods)
        self.d_ff = self.down_mods[0].in_features
        self.d_model = self.down_mods[0].out_features
        self.device = self.down_mods[0].weight.device

        self.backward_mode = str(getattr(self.cfg, "backward_mode", "exact"))
        if self.backward_mode not in ("exact", "residual_bypass"):
            raise ValueError(f"Unsupported backward_mode: {self.backward_mode}")
        self.fuse_pass0_step1 = bool(getattr(self.cfg, "fuse_pass0_step1", True))
        self.use_triton = bool(getattr(self.cfg, "use_triton", True))
        self.compute_loss_after = bool(getattr(self.cfg, "compute_loss_after", True))
        self._eval_train_identical = _model_is_eval_train_identical(model)

        l_lo = int(round(self.cfg.mid_band_range[0] * self.n_layers))
        l_hi = max(l_lo + 1, int(round(self.cfg.mid_band_range[1] * self.n_layers)))
        self.active_layers = (
            list(range(l_lo, l_hi)) if self.cfg.alloc_policy == "mid_band" else list(range(self.n_layers))
        )
        self._active_layers_t = torch.tensor(self.active_layers, dtype=torch.long, device=self.device)

        # Weight-RMS statistics matching DenseWONM exactly
        raw_rms = [
            float(m.weight.detach().float().pow(2).mean().sqrt().clamp(min=1e-6).item())
            for m in self.down_mods
        ]
        self.mean_w_rms = sum(raw_rms) / max(1, len(raw_rms))
        self.layer_w_rms = [r / max(1e-8, self.mean_w_rms) for r in raw_rms]
        self.w_scale = (
            (self.mean_w_rms / max(1e-8, float(self.cfg.ref_weight_rms)))
            if self.cfg.scale_by_weight_rms
            else 1.0
        )

        # Lightweight online memory state (~1.4 MB per 350K slots)
        self.bg_e2 = torch.zeros((self.n_layers, self.d_ff), dtype=torch.float32, device=self.device)
        self.hub_shield = torch.zeros((self.n_layers, self.d_ff), dtype=torch.bool, device=self.device)
        self.med_bg = torch.full((self.n_layers, 1), 1e-4, dtype=torch.float32, device=self.device)
        self.stream_e2_sum = torch.zeros((self.n_layers, self.d_ff), dtype=torch.float32, device=self.device)
        self.usage_count = torch.zeros((self.n_layers, self.d_ff), dtype=torch.int32, device=self.device)
        self.n_seen = 0
        self.n_clipped_steps = 0

        # Preallocated tiny per-step GPU scratch for zero-sync clipping/norm tracking
        self._clipped_buf = torch.zeros(self.n_layers, dtype=torch.int32, device=self.device)
        self._norm2_buf = torch.zeros(self.n_layers, dtype=torch.float32, device=self.device)
        self._global_sc_buf = torch.zeros(1, dtype=torch.float32, device=self.device)
        self._global_valid_buf = torch.zeros(1, dtype=torch.int32, device=self.device)

        # Exact bitwise undo ledger: (layer_idx, col_idx) -> original cpu column tensor
        self._undo_ledger: dict[tuple[int, int], torch.Tensor] = {}

        # Freeze all base parameters once
        self._freeze_base_params()

        # Install zero-copy sparse-column wrappers on every down_proj
        self.wrappers = [
            SparseDeltaDenseWrapper(mod, layer_idx=li, use_triton=self.use_triton).install()
            for li, mod in enumerate(self.down_mods)
        ]

    def _freeze_base_params(self) -> None:
        for p in self.model.parameters():
            if p.requires_grad:
                p.requires_grad_(False)

    def remove_wrappers(self) -> None:
        """Uninstall all `SparseDeltaDenseWrapper` forward wrappers from the model."""
        for w in self.wrappers:
            w.uninstall()

    def _clear_wrapper_state(self) -> None:
        for w in self.wrappers:
            w.clear_state()

    @torch.no_grad()
    def calibrate_background(self, batches: Iterable[torch.Tensor]) -> torch.Tensor:
        """Estimate per-neuron background activation energy E[a_j^2] on packed unpadded chunks."""
        e2_sum = torch.zeros((self.n_layers, self.d_ff), dtype=torch.float64, device=self.device)
        n_tok = 0
        for li, w in enumerate(self.wrappers):
            def mk(idx: int):
                def cb(a: torch.Tensor) -> None:
                    e2_sum[idx] += a.detach().float().reshape(-1, self.d_ff).pow(2).sum(dim=0).double()
                return cb
            w.capture_callback = mk(li)

        was_training = self.model.training
        self.model.eval()
        try:
            for input_ids in batches:
                x = input_ids.to(self.device)
                n_tok += x.numel()
                self.model(input_ids=x, use_cache=False)
        finally:
            self._clear_wrapper_state()
            self.model.train(was_training)

        self.set_background_energy((e2_sum / max(1, n_tok)).float())
        return self.bg_e2

    def set_background_energy(self, bg_e2: torch.Tensor) -> None:
        self.bg_e2 = bg_e2.to(device=self.device, dtype=torch.float32)
        self.med_bg = nonzero_layer_median(self.bg_e2)
        if self.cfg.bg_protect_quantile < 1.0:
            q_thresh = torch.quantile(self.bg_e2, self.cfg.bg_protect_quantile, dim=1, keepdim=True)
            self.hub_shield = self.bg_e2 > q_thresh
        else:
            self.hub_shield.zero_()

    def _select_slots(self, cur_e2: torch.Tensor) -> dict[int, torch.Tensor]:
        """Vectorized slot selection (1 GPU->CPU sync instead of L syncs, exact DenseWONM parity)."""
        total_slots = self.n_layers * self.d_ff
        k_req = min(max(0, int(self.cfg.top_k)), total_slots)
        if k_req == 0:
            return {}

        stream_mean = (
            (self.stream_e2_sum / float(self.n_seen)) if self.n_seen > 0 else torch.zeros_like(self.bg_e2)
        )
        base_denom = self.bg_e2 + self.cfg.beta_stream * stream_mean + self.cfg.gamma_floor * self.med_bg
        raw_scores = cur_e2 / base_denom

        if self.cfg.soft_alpha > 0.0:
            usage_pen = (1.0 + self.cfg.soft_alpha * self.usage_count.float()).pow(2)
            raw_scores = raw_scores / usage_pen

        locked = self.hub_shield | (self.usage_count >= self.cfg.c_max)
        if self.cfg.min_act_rel > 0.0:
            dead_mask = cur_e2 < (self.cfg.min_act_rel * self.med_bg)
            live_avail = (~locked) & (~dead_mask)
            if int(live_avail.sum().item()) >= k_req:
                locked = locked | dead_mask

        by_layer: dict[int, torch.Tensor] = {}
        if self.cfg.alloc_policy in ("per_layer", "mid_band"):
            n_act = len(self.active_layers)
            per_l = k_req // n_act
            rem = k_req - per_l * n_act
            sc_act = raw_scores.index_select(0, self._active_layers_t).masked_fill(
                locked.index_select(0, self._active_layers_t), -1.0
            )
            if per_l == 0:
                peak_vals, peak_cols = sc_act.max(dim=1)
                pv_list = peak_vals.cpu().tolist()
                pc_list = peak_cols.cpu().tolist()
                layer_peaks = [
                    (pv, self.active_layers[idx_a], pc)
                    for idx_a, (pv, pc) in enumerate(zip(pv_list, pc_list))
                    if pv > 0.0
                ]
                layer_peaks.sort(key=lambda t: t[0], reverse=True)
                for _val, li, col in layer_peaks[:rem]:
                    by_layer[li] = torch.tensor([col], dtype=torch.long, device=self.device)
            else:
                k_max = min(per_l + (1 if rem > 0 else 0), self.d_ff)
                vals_mat, cols_mat = torch.topk(sc_act, k_max, dim=1)
                valid_mat = vals_mat > 0.0
                # Single bulk sync of [n_act] counts if needed; keep cols on GPU!
                all_valid = bool(valid_mat.all().item())
                if all_valid:
                    for idx_a, li in enumerate(self.active_layers):
                        k_l = per_l + (1 if idx_a < rem else 0)
                        by_layer[li] = cols_mat[idx_a, :k_l].contiguous()
                else:
                    valid_cpu = valid_mat.cpu().tolist()
                    for idx_a, li in enumerate(self.active_layers):
                        k_l = per_l + (1 if idx_a < rem else 0)
                        row_v = valid_cpu[idx_a][:k_l]
                        if all(row_v):
                            by_layer[li] = cols_mat[idx_a, :k_l].contiguous()
                        elif any(row_v):
                            by_layer[li] = cols_mat[idx_a, :k_l][valid_mat[idx_a, :k_l]].contiguous()
        elif self.cfg.alloc_policy == "zscore":
            log_s = torch.log(raw_scores.clamp(min=1e-12))
            z = (log_s - log_s.mean(dim=1, keepdim=True)) / log_s.std(dim=1, keepdim=True).clamp(min=1e-6)
            invalid = locked | (raw_scores <= 0.0)
            z = z.masked_fill(invalid, -1e9)
            vals, flat_idx = torch.topk(z.reshape(-1), k_req)
            tmp: dict[int, list[int]] = {}
            for v, fi in zip(vals.cpu().tolist(), flat_idx.cpu().tolist()):
                if v > -1e8:
                    tmp.setdefault(fi // self.d_ff, []).append(fi % self.d_ff)
            by_layer = {li: torch.tensor(cols, dtype=torch.long, device=self.device) for li, cols in tmp.items()}
        else:
            sc = raw_scores.masked_fill(locked, -1.0).reshape(-1)
            vals, flat_idx = torch.topk(sc, k_req)
            tmp = {}
            for v, fi in zip(vals.cpu().tolist(), flat_idx.cpu().tolist()):
                if v > 0.0:
                    tmp.setdefault(fi // self.d_ff, []).append(fi % self.d_ff)
            by_layer = {li: torch.tensor(cols, dtype=torch.long, device=self.device) for li, cols in tmp.items()}

        return by_layer

    def _forward_loss(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        base_nll: Optional[torch.Tensor] = None,
        use_surprise: Optional[bool] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        sg = self.cfg.surprise_gate if use_surprise is None else use_surprise
        if sg:
            out = self.model(input_ids=input_ids, use_cache=False)
            loss, cur_nll = compute_surprise_weighted_loss(out.logits, labels, base_nll=base_nll)
            return loss, cur_nll
        out = self.model(input_ids=input_ids, labels=labels, use_cache=False)
        return out.loss, None

    @torch.no_grad()
    def _record_lock_and_init_buffers(
        self,
        cur_e2: torch.Tensor,
        by_layer: dict[int, torch.Tensor],
    ) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor], dict[int, nn.Parameter]]:
        """
        Lock claimed slots, snapshot untouched columns in 1 batched GPU->CPU transfer
        (instead of 256 individual `.cpu()` copies), and allocate tiny FP32 `orig`/`delta`/`grad_slot`.
        """
        self.stream_e2_sum += cur_e2
        self.n_seen += 1

        orig_fp32: dict[int, torch.Tensor] = {}
        delta_fp32: dict[int, torch.Tensor] = {}
        grad_slots: dict[int, nn.Parameter] = {}

        # Batch all new-column snapshots across layers into ONE GPU->CPU transfer
        to_copy_slices: list[torch.Tensor] = []
        to_copy_meta: list[tuple[int, list[int]]] = []

        for li, cols in by_layer.items():
            self.usage_count[li, cols] += 1
            w = self.down_mods[li].weight.data
            w_cols = w.index_select(1, cols)  # [d_model, k_l]
            orig_fp32[li] = w_cols.float().contiguous()
            delta_fp32[li] = torch.zeros_like(orig_fp32[li])
            grad_slots[li] = nn.Parameter(torch.empty_like(orig_fp32[li]))

            cols_list = cols.cpu().tolist()
            missing_pos = [pos for pos, c in enumerate(cols_list) if (li, c) not in self._undo_ledger]
            if missing_pos:
                if len(missing_pos) == len(cols_list):
                    to_copy_slices.append(w_cols.detach())
                    to_copy_meta.append((li, cols_list))
                else:
                    pos_t = torch.tensor(missing_pos, dtype=torch.long, device=w.device)
                    to_copy_slices.append(w_cols.index_select(1, pos_t).detach())
                    to_copy_meta.append((li, [cols_list[p] for p in missing_pos]))

        if to_copy_slices:
            packed_cpu = torch.cat(to_copy_slices, dim=1).cpu()
            offset = 0
            for li, c_list in to_copy_meta:
                for c in c_list:
                    self._undo_ledger[(li, c)] = packed_cpu[:, offset].clone()
                    offset += 1

        return orig_fp32, delta_fp32, grad_slots

    @torch.no_grad()
    def _apply_folded_step(
        self,
        by_layer: dict[int, torch.Tensor],
        orig_fp32: dict[int, torch.Tensor],
        delta_fp32: dict[int, torch.Tensor],
        grads_by_layer: dict[int, Optional[torch.Tensor]],
        clipped_acc: torch.Tensor,
    ) -> None:
        """
        Zero-sync Clipped Trust-Region Sparse SGD directly into FP32 `delta_fp32`
        + immediate native scatter into `W_down[:, cols]`.
        Accumulates clip count on GPU (`clipped_acc`) with ZERO `.item()` stalls!
        """
        if not by_layer:
            return

        eff_step_scale = self.cfg.step_scale * self.w_scale
        eff_max_lr = self.cfg.max_lr * self.w_scale

        if self.cfg.per_layer_norm:
            n_active_l = len(by_layer)
            per_l_budget = eff_step_scale / math.sqrt(max(1, n_active_l))
            self._clipped_buf.zero_()
            for li, cols in by_layer.items():
                g = grads_by_layer.get(li, None)
                if g is None:
                    continue
                l_bud = per_l_budget * self.layer_w_rms[li]
                triton_wonm_sparse_sgd_scatter(
                    self.down_mods[li].weight.data,
                    cols,
                    orig_fp32[li],
                    delta_fp32[li],
                    g,
                    l_bud=l_bud,
                    eff_max_lr=eff_max_lr,
                    clipped_out=self._clipped_buf[li : li + 1],
                    norm2_out=self._norm2_buf[li : li + 1],
                    use_triton=self.use_triton,
                )
            clipped_acc += (self._clipped_buf.sum() > 0).to(clipped_acc.dtype)
            return

        # Global trust-region norm (zero per-layer `.item()` syncs!)
        active_grads = [(li, grads_by_layer[li]) for li in by_layer if grads_by_layer.get(li, None) is not None]
        if not active_grads:
            return
        if self.device.type == "cuda":
            all_fin = torch.ones((), dtype=torch.bool, device=self.device)
            norm2 = torch.zeros((), dtype=torch.float32, device=self.device)
            for _li, g in active_grads:
                gf = g.float()
                fin_i = torch.isfinite(gf).all()
                all_fin = all_fin & fin_i
                norm2 = norm2 + torch.where(fin_i, gf.pow(2).sum(), norm2.new_zeros(()))
            gnorm = torch.sqrt(norm2.clamp(min=0.0))
            valid = all_fin & torch.isfinite(gnorm) & (gnorm > 1e-12)
            safe_gn = torch.where(valid, gnorm, gnorm.new_ones(()))
            raw_sc = torch.where(valid, gnorm.new_tensor(float(eff_step_scale)) / safe_gn, gnorm.new_zeros(()))
            sc = torch.where(valid, raw_sc.clamp(max=float(eff_max_lr)), gnorm.new_zeros(()))
            self._global_sc_buf[0] = sc
            self._global_valid_buf[0] = valid.to(torch.int32)
            # Match DenseWONM: clipped=1 if invalid/nonfinite OR raw_sc > eff_max_lr (and n_clipped_steps only if valid & clipped)
            clipped_acc += (valid & (raw_sc > float(eff_max_lr))).to(clipped_acc.dtype)
            for li, g in active_grads:
                _wonm_apply_global_sc_scatter(
                    self.down_mods[li].weight.data,
                    by_layer[li],
                    orig_fp32[li],
                    delta_fp32[li],
                    g,
                    self._global_sc_buf,
                    self._global_valid_buf,
                    use_triton=self.use_triton,
                )
        else:
            norm2_f = 0.0
            for _li, g in active_grads:
                gf = g.float()
                if not torch.isfinite(gf).all():
                    return
                norm2_f += float(gf.pow(2).sum().item())
            gnorm_f = math.sqrt(norm2_f) if (math.isfinite(norm2_f) and norm2_f >= 0.0) else float("nan")
            if not math.isfinite(gnorm_f) or gnorm_f <= 1e-12:
                return
            raw_sc_f = eff_step_scale / gnorm_f
            sc_f = min(eff_max_lr, raw_sc_f)
            if raw_sc_f > eff_max_lr:
                clipped_acc += 1
            self._global_sc_buf.fill_(sc_f)
            self._global_valid_buf.fill_(1)
            for li, g in active_grads:
                _wonm_apply_global_sc_scatter(
                    self.down_mods[li].weight.data,
                    by_layer[li],
                    orig_fp32[li],
                    delta_fp32[li],
                    g,
                    self._global_sc_buf,
                    self._global_valid_buf,
                    use_triton=False,
                )

    def _run_residual_bypass_step(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        base_nll: Optional[torch.Tensor],
        by_layer: dict[int, torch.Tensor],
        orig_fp32: dict[int, torch.Tensor],
        delta_fp32: dict[int, torch.Tensor],
        clipped_acc: torch.Tensor,
        st: int,
    ) -> bool:
        """
        Opt-in Frozen-Key Straight-Through Residual Backward step (`backward_mode="residual_bypass"`):
          - Runs layers 0..L-1 under `grad_enabled=False` (0 body activations retained;
            only `a_sel [N, k_l]` ~1.1 KB/layer captured).
          - Differentiates ONLY through final norm + `lm_head` + loss to get `d_h_last`.
          - Computes `g_sel[li] = d_h_last^T @ a_sel[li]` via fused Triton gather GEMM.
        Returns False if early-stopped or non-finite.
        """
        holder: dict[str, Any] = {"prev_grad": torch.is_grad_enabled(), "h_leaf": None}

        def pre_hook(_mod, _inp):
            holder["prev_grad"] = torch.is_grad_enabled()
            torch.set_grad_enabled(False)

        def post_hook(_mod, _inp, output):
            torch.set_grad_enabled(holder["prev_grad"])
            if isinstance(output, tuple):
                h0 = output[0].detach().requires_grad_(True)
                holder["h_leaf"] = h0
                return (h0,) + output[1:]
            h0 = output.detach().requires_grad_(True)
            holder["h_leaf"] = h0
            return h0

        for li, cols in by_layer.items():
            self.wrappers[li].residual_bypass_cols = cols
            self.wrappers[li].residual_saved_a_sel = None

        h_pre = self.layers[0].register_forward_pre_hook(pre_hook)
        h_post = self.layers[-1].register_forward_hook(post_hook)
        try:
            loss, _ = self._forward_loss(input_ids, labels, base_nll=base_nll)
        finally:
            torch.set_grad_enabled(holder["prev_grad"])
            h_pre.remove()
            h_post.remove()

        lv = float(loss.item())
        if not math.isfinite(lv):
            return False
        if st > 1 and lv < self.cfg.stop_loss:
            return False

        loss.backward()
        h_leaf = holder["h_leaf"]
        if h_leaf is None or h_leaf.grad is None:
            return False
        d_h_last = h_leaf.grad

        grads_by_layer: dict[int, Optional[torch.Tensor]] = {}
        for li in by_layer:
            a_sel = self.wrappers[li].residual_saved_a_sel
            self.wrappers[li].residual_saved_a_sel = None
            if a_sel is not None:
                grads_by_layer[li] = triton_sparse_gather_bwd_dw(
                    d_h_last, a_sel, cols=None, use_triton=self.use_triton
                )
        self._apply_folded_step(by_layer, orig_fp32, delta_fp32, grads_by_layer, clipped_acc)
        return True

    def learn_example(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        prompt_start: int = 0,
        prompt_end: Optional[int] = None,
    ) -> dict[str, float]:
        """Sequentially teach one example via Fused Sparse-Column Autograd & Triton SGD-Scatter."""
        input_ids = input_ids.to(self.device)
        labels = labels.to(self.device)
        was_training = self.model.training
        clipped_acc = torch.zeros((), dtype=torch.int32, device=self.device)

        try:
            self._freeze_base_params()

            cur_e2 = torch.zeros((self.n_layers, self.d_ff), dtype=torch.float32, device=self.device)
            s0 = min(prompt_start, max(0, input_ids.shape[1] - 1))
            e0 = prompt_end if (self.cfg.token_scope == "prompt" and prompt_end is not None) else None

            def _attach_e2_callbacks():
                for li, w in enumerate(self.wrappers):
                    def mk(idx: int):
                        def cb(a: torch.Tensor) -> None:
                            sl = a[:, s0:e0, :] if e0 is not None else a[:, s0:, :]
                            if sl.shape[1] == 0:
                                sl = a[:, -1:, :]
                            cur_e2[idx] = sl.detach().float().reshape(-1, self.d_ff).pow(2).mean(dim=0)
                        return cb
                    w.capture_callback = mk(li)

            elem_bytes = self.down_mods[0].weight.element_size()
            est_cap_bytes = self.n_layers * input_ids.numel() * self.d_ff * elem_bytes
            can_fuse_exact = (
                self.fuse_pass0_step1
                and self.backward_mode == "exact"
                and self.cfg.steps_per_example >= 1
                and self._eval_train_identical
                and est_cap_bytes <= 256 * 1024 * 1024
            )
            can_fuse_bypass = (
                self.fuse_pass0_step1
                and self.backward_mode == "residual_bypass"
                and self.cfg.steps_per_example >= 1
                and self._eval_train_identical
                and est_cap_bytes <= 256 * 1024 * 1024
            )

            self._clear_wrapper_state()

            if can_fuse_exact:
                _attach_e2_callbacks()
                # 1a. Exact Fused Pass 0 + Step 1: ONE forward pass computes cur_e2, loss_before, base_nll,
                #     AND retains the exact autograd graph for Step 1!
                capture_state: dict[str, Any] = {
                    "trigger": torch.zeros(1, device=self.device, requires_grad=True),
                    "by_layer": {},
                    "min_active_layer": 0,
                    "grad_sinks": {},
                }
                for w in self.wrappers:
                    w.capture_step1_state = capture_state

                self.model.eval()
                loss_init, base_nll = self._forward_loss(input_ids, labels, base_nll=None)
                loss_before = float(loss_init.item())
                for w in self.wrappers:
                    w.capture_callback = None

                if not math.isfinite(loss_before):
                    del loss_init
                    self._clear_wrapper_state()
                    return {"loss_before": loss_before, "loss_after": loss_before, "n_claimed": 0, "n_clipped": 0}

                by_layer = self._select_slots(cur_e2)
                orig_fp32, delta_fp32, grad_slots = self._record_lock_and_init_buffers(cur_e2, by_layer)
                n_claimed = sum(int(c.numel()) for c in by_layer.values())

                if by_layer:
                    capture_state["by_layer"] = by_layer
                    capture_state["min_active_layer"] = min(by_layer.keys())
                    loss_init.backward()
                    del loss_init
                    self._apply_folded_step(by_layer, orig_fp32, delta_fp32, capture_state["grad_sinks"], clipped_acc)
                    capture_state["grad_sinks"].clear()
                else:
                    del loss_init
                self._clear_wrapper_state()
                start_step = 2
            elif can_fuse_bypass:
                # 1b. Residual-Bypass Fused Pass 0 + Step 1: body runs under grad_enabled=False,
                #     head differentiates once to get d_h_last, Step 1 gathers directly from Pass-0 `a`.
                a_pass0: dict[int, torch.Tensor] = {}
                for li, w in enumerate(self.wrappers):
                    def mk_rb(idx: int):
                        def cb(a: torch.Tensor) -> None:
                            ad = a.detach()
                            a_pass0[idx] = ad
                            sl = ad[:, s0:e0, :] if e0 is not None else ad[:, s0:, :]
                            if sl.shape[1] == 0:
                                sl = ad[:, -1:, :]
                            cur_e2[idx] = sl.float().reshape(-1, self.d_ff).pow(2).mean(dim=0)
                        return cb
                    w.capture_callback = mk_rb(li)

                holder: dict[str, Any] = {"prev_grad": torch.is_grad_enabled(), "h_leaf": None}
                def pre_hook(_mod, _inp):
                    holder["prev_grad"] = torch.is_grad_enabled()
                    torch.set_grad_enabled(False)
                def post_hook(_mod, _inp, output):
                    torch.set_grad_enabled(holder["prev_grad"])
                    if isinstance(output, tuple):
                        h0 = output[0].detach().requires_grad_(True)
                        holder["h_leaf"] = h0
                        return (h0,) + output[1:]
                    h0 = output.detach().requires_grad_(True)
                    holder["h_leaf"] = h0
                    return h0

                self.model.eval()
                h_pre = self.layers[0].register_forward_pre_hook(pre_hook)
                h_post = self.layers[-1].register_forward_hook(post_hook)
                try:
                    loss_init, base_nll = self._forward_loss(input_ids, labels, base_nll=None)
                finally:
                    torch.set_grad_enabled(holder["prev_grad"])
                    h_pre.remove()
                    h_post.remove()
                self._clear_wrapper_state()
                loss_before = float(loss_init.item())

                if not math.isfinite(loss_before):
                    a_pass0.clear()
                    del loss_init
                    return {"loss_before": loss_before, "loss_after": loss_before, "n_claimed": 0, "n_clipped": 0}

                by_layer = self._select_slots(cur_e2)
                orig_fp32, delta_fp32, grad_slots = self._record_lock_and_init_buffers(cur_e2, by_layer)
                n_claimed = sum(int(c.numel()) for c in by_layer.values())

                if by_layer and holder["h_leaf"] is not None:
                    loss_init.backward()
                    del loss_init
                    d_h_last = holder["h_leaf"].grad
                    if d_h_last is not None:
                        grads_map = {
                            li: triton_sparse_gather_bwd_dw(d_h_last, a_pass0[li], cols=cols, use_triton=self.use_triton)
                            for li, cols in by_layer.items()
                            if li in a_pass0
                        }
                        a_pass0.clear()
                        self._apply_folded_step(by_layer, orig_fp32, delta_fp32, grads_map, clipped_acc)
                else:
                    a_pass0.clear()
                    del loss_init
                start_step = 2
            else:
                _attach_e2_callbacks()
                # 1c. Standard Pass 0 (no_grad) when dropout is present or sequence exceeds cap
                self.model.eval()
                with torch.no_grad():
                    loss_init, base_nll = self._forward_loss(input_ids, labels, base_nll=None)
                    loss_before = float(loss_init.item())
                self._clear_wrapper_state()

                if not math.isfinite(loss_before):
                    return {"loss_before": loss_before, "loss_after": loss_before, "n_claimed": 0, "n_clipped": 0}

                by_layer = self._select_slots(cur_e2)
                orig_fp32, delta_fp32, grad_slots = self._record_lock_and_init_buffers(cur_e2, by_layer)
                n_claimed = sum(int(c.numel()) for c in by_layer.values())
                start_step = 1

            # 2. Remaining Sparse SGD Steps (in-place folded W_down -> ZERO forward delta overhead!)
            if by_layer and start_step <= self.cfg.steps_per_example:
                self.model.train()
                if self.backward_mode == "residual_bypass":
                    for st in range(start_step, self.cfg.steps_per_example + 1):
                        ok = self._run_residual_bypass_step(
                            input_ids, labels, base_nll, by_layer, orig_fp32, delta_fp32, clipped_acc, st
                        )
                        if not ok:
                            break
                else:
                    for li, cols in by_layer.items():
                        self.wrappers[li].active_folded = (cols, grad_slots[li])
                    for st in range(start_step, self.cfg.steps_per_example + 1):
                        for gs in grad_slots.values():
                            gs.grad = None
                        loss, _ = self._forward_loss(input_ids, labels, base_nll=base_nll)
                        lv = float(loss.item())
                        if not math.isfinite(lv):
                            break
                        if st > 1 and lv < self.cfg.stop_loss:
                            break
                        loss.backward()
                        grads_map = {li: gs.grad for li, gs in grad_slots.items()}
                        self._apply_folded_step(by_layer, orig_fp32, delta_fp32, grads_map, clipped_acc)
                self._clear_wrapper_state()

            clipped_count = int(clipped_acc.item())
            self.n_clipped_steps += clipped_count

            if self.compute_loss_after:
                self.model.eval()
                with torch.no_grad():
                    loss_after = float(self._forward_loss(input_ids, labels, base_nll=base_nll)[0].item())
            else:
                loss_after = float("nan")

            return {
                "loss_before": loss_before,
                "loss_after": loss_after,
                "n_claimed": n_claimed,
                "n_clipped": clipped_count,
            }
        finally:
            self._clear_wrapper_state()
            self.model.train(was_training)

    def learn_views(
        self,
        views: Sequence[tuple],
        per_view_steps: bool = True,
    ) -> dict[str, float]:
        """Multi-view consolidation (SC-WONM) via In-Place Folded Sparse-Column Autograd."""
        if not views:
            return {"loss_before": 0.0, "loss_after": 0.0, "n_claimed": 0, "n_clipped": 0}

        norm_views: list[tuple[torch.Tensor, torch.Tensor, int, Optional[int], bool]] = []
        for v in views:
            if len(v) == 5:
                inp, lbl, ps, pe, is_raw = v
                norm_views.append((inp, lbl, ps, pe, bool(is_raw)))
            elif len(v) == 4:
                inp, lbl, ps, pe = v
                norm_views.append((inp, lbl, ps, pe, False))
            else:
                raise ValueError(f"Expected 4-tuple or 5-tuple view, got length {len(v)}")

        was_training = self.model.training
        clipped_acc = torch.zeros((), dtype=torch.int32, device=self.device)
        try:
            self._freeze_base_params()
            self._clear_wrapper_state()

            cur_e2_sum = torch.zeros((self.n_layers, self.d_ff), dtype=torch.float32, device=self.device)
            cur_tmp = torch.zeros((self.n_layers, self.d_ff), dtype=torch.float32, device=self.device)
            cap_state: dict[str, Optional[int]] = {"s0": 0, "e0": None}

            for li, w in enumerate(self.wrappers):
                def mk(idx: int):
                    def cb(a: torch.Tensor) -> None:
                        s0 = int(cap_state["s0"] or 0)
                        e0 = cap_state["e0"]
                        sl = a[:, s0:e0, :] if e0 is not None else a[:, s0:, :]
                        if sl.shape[1] == 0:
                            sl = a[:, -1:, :]
                        cur_tmp[idx] = sl.detach().float().reshape(-1, self.d_ff).pow(2).mean(dim=0)
                    return cb
                w.capture_callback = mk(li)

            self.model.eval()
            base_nlls: list[Optional[torch.Tensor]] = []
            losses_before: list[float] = []
            with torch.no_grad():
                for inp, lbl, p_start, p_end, is_raw in norm_views:
                    cur_tmp.zero_()
                    inp_d, lbl_d = inp.to(self.device), lbl.to(self.device)
                    cap_state["s0"] = min(p_start, max(0, inp_d.shape[1] - 1))
                    cap_state["e0"] = (
                        p_end if (self.cfg.token_scope == "prompt" and p_end is not None and not is_raw) else None
                    )
                    use_sg = bool(self.cfg.surprise_gate and is_raw)
                    loss_v, nll_v = self._forward_loss(inp_d, lbl_d, base_nll=None, use_surprise=use_sg)
                    cur_e2_sum += cur_tmp
                    base_nlls.append(nll_v)
                    losses_before.append(float(loss_v.item()))
            self._clear_wrapper_state()

            if not any(math.isfinite(x) for x in losses_before):
                avg_b = sum(losses_before) / len(losses_before)
                return {"loss_before": avg_b, "loss_after": avg_b, "n_claimed": 0, "n_clipped": 0}

            cur_e2 = cur_e2_sum / float(len(norm_views))
            by_layer = self._select_slots(cur_e2)
            orig_fp32, delta_fp32, grad_slots = self._record_lock_and_init_buffers(cur_e2, by_layer)
            n_claimed = sum(int(c.numel()) for c in by_layer.values())

            if by_layer:
                for li, cols in by_layer.items():
                    self.wrappers[li].active_folded = (cols, grad_slots[li])
                self.model.train()
                if per_view_steps:
                    for st in range(1, self.cfg.steps_per_example + 1):
                        for (inp, lbl, _, _, is_raw), bnll in zip(norm_views, base_nlls):
                            for gs in grad_slots.values():
                                gs.grad = None
                            inp_d, lbl_d = inp.to(self.device), lbl.to(self.device)
                            use_sg = bool(self.cfg.surprise_gate and is_raw)
                            loss_v, _ = self._forward_loss(inp_d, lbl_d, base_nll=bnll, use_surprise=use_sg)
                            lv = float(loss_v.item())
                            if not math.isfinite(lv):
                                continue
                            if st > 1 and lv < self.cfg.stop_loss:
                                continue
                            loss_v.backward()
                            grads_map = {li: gs.grad for li, gs in grad_slots.items()}
                            self._apply_folded_step(by_layer, orig_fp32, delta_fp32, grads_map, clipped_acc)
                else:
                    for st in range(1, self.cfg.steps_per_example + 1):
                        if st > 1:
                            with torch.no_grad():
                                chk_losses = []
                                for (inp, lbl, _, _, is_raw), bnll in zip(norm_views, base_nlls):
                                    use_sg = bool(self.cfg.surprise_gate and is_raw)
                                    lv_t, _ = self._forward_loss(
                                        inp.to(self.device), lbl.to(self.device), base_nll=bnll, use_surprise=use_sg
                                    )
                                    chk_losses.append(float(lv_t.item()))
                                if all(math.isfinite(x) for x in chk_losses) and (
                                    sum(chk_losses) / len(chk_losses)
                                ) < self.cfg.stop_loss:
                                    break
                        for gs in grad_slots.values():
                            gs.grad = None
                        valid_views = 0
                        for (inp, lbl, _, _, is_raw), bnll in zip(norm_views, base_nlls):
                            inp_d, lbl_d = inp.to(self.device), lbl.to(self.device)
                            use_sg = bool(self.cfg.surprise_gate and is_raw)
                            loss_v, _ = self._forward_loss(inp_d, lbl_d, base_nll=bnll, use_surprise=use_sg)
                            if not math.isfinite(float(loss_v.item())):
                                continue
                            (loss_v / float(len(norm_views))).backward()
                            valid_views += 1
                        if valid_views == 0:
                            break
                        grads_map = {li: gs.grad for li, gs in grad_slots.items()}
                        self._apply_folded_step(by_layer, orig_fp32, delta_fp32, grads_map, clipped_acc)
                self._clear_wrapper_state()

            clipped_count = int(clipped_acc.item())
            self.n_clipped_steps += clipped_count

            self.model.eval()
            losses_after = []
            with torch.no_grad():
                for (inp, lbl, _, _, is_raw), bnll in zip(norm_views, base_nlls):
                    use_sg = bool(self.cfg.surprise_gate and is_raw)
                    loss_v, _ = self._forward_loss(
                        inp.to(self.device), lbl.to(self.device), base_nll=bnll, use_surprise=use_sg
                    )
                    losses_after.append(float(loss_v.item()))

            return {
                "loss_before": sum(losses_before) / len(losses_before),
                "loss_after": sum(losses_after) / len(losses_after),
                "n_claimed": n_claimed,
                "n_clipped": clipped_count,
            }
        finally:
            self._clear_wrapper_state()
            self.model.train(was_training)

    @torch.no_grad()
    def export_deltas(self) -> dict[str, Any]:
        """Export sparse modified W_down deltas in the exact `wonm_dense_deltas_v2` format."""
        by_layer: dict[int, list[int]] = {}
        for li, col in self._undo_ledger:
            by_layer.setdefault(li, []).append(col)

        deltas: dict[int, dict[str, torch.Tensor]] = {}
        for li, cols in sorted(by_layer.items()):
            cols_sorted = sorted(cols)
            cols_t = torch.tensor(cols_sorted, dtype=torch.long)
            w_cur = self.down_mods[li].weight.data[:, cols_sorted].detach().cpu().float()
            w_orig = torch.stack([self._undo_ledger[(li, c)].float() for c in cols_sorted], dim=1)
            deltas[li] = {"cols": cols_t, "delta": (w_cur - w_orig).contiguous()}

        return {
            "format": "wonm_dense_deltas_v2",
            "n_layers": self.n_layers,
            "d_model": self.d_model,
            "d_ff": self.d_ff,
            "deltas": deltas,
            "state": {
                "bg_e2": self.bg_e2.detach().cpu().clone(),
                "stream_e2_sum": self.stream_e2_sum.detach().cpu().clone(),
                "usage_count": self.usage_count.detach().cpu().clone(),
                "n_seen": int(self.n_seen),
                "n_clipped_steps": int(self.n_clipped_steps),
            },
        }

    @torch.no_grad()
    def save_deltas(self, path: Union[str, Path]) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.export_deltas(), out_path)
        return out_path

    @torch.no_grad()
    def apply_deltas(self, payload: dict[str, Any], replace: bool = True) -> int:
        if payload.get("format") != "wonm_dense_deltas_v2":
            raise ValueError(f"Unsupported dense delta payload format: {payload.get('format')}")
        if (payload["n_layers"], payload["d_model"], payload["d_ff"]) != (self.n_layers, self.d_model, self.d_ff):
            raise ValueError("Delta checkpoint dimensions do not match target model.")

        if replace and self._undo_ledger:
            self.restore_original_weights()

        n_applied = 0
        for li_raw, entry in payload["deltas"].items():
            li = int(li_raw)
            cols_t = entry["cols"].to(dtype=torch.long)
            delta = entry["delta"].to(device=self.device, dtype=torch.float32)
            w = self.down_mods[li].weight.data
            cols_list = cols_t.tolist()
            for c in cols_list:
                if (li, c) not in self._undo_ledger:
                    self._undo_ledger[(li, c)] = w[:, c].detach().cpu().clone()
            self.wrappers[li].fold_into_weight(cols_t, delta)
            n_applied += len(cols_list)

        state = payload.get("state", {})
        if "bg_e2" in state and float(state["bg_e2"].abs().sum().item()) > 0.0:
            self.set_background_energy(state["bg_e2"])
        if "stream_e2_sum" in state:
            self.stream_e2_sum.copy_(state["stream_e2_sum"].to(device=self.device, dtype=torch.float32))
        if "usage_count" in state:
            self.usage_count.copy_(state["usage_count"].to(device=self.device, dtype=torch.int32))
        self.n_seen = int(state.get("n_seen", self.n_seen))
        self.n_clipped_steps = int(state.get("n_clipped_steps", self.n_clipped_steps))
        return n_applied

    @torch.no_grad()
    def load_deltas(self, path: Union[str, Path], replace: bool = True) -> int:
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        return self.apply_deltas(payload, replace=replace)

    @torch.no_grad()
    def restore_original_weights(self) -> int:
        """Exact bitwise rollback of every modified W_down column."""
        n = len(self._undo_ledger)
        for (li, col), orig in self._undo_ledger.items():
            self.down_mods[li].weight.data[:, col].copy_(orig.to(self.device))
        self._undo_ledger.clear()
        self.stream_e2_sum.zero_()
        self.usage_count.zero_()
        self.n_seen = 0
        self.n_clipped_steps = 0
        return n


# ---------------------------------------------------------------------------
# FastSparseMoEWrapper & FastMoEWONM: Fused 3D MoE Zero-Loop Sparse Folding
# ---------------------------------------------------------------------------
class FastSparseMoEWrapper:
    """
    Zero-Forward-Overhead, Zero-Expert-Loop Sparse Wrapper for Fused 3D MoE layers
    (`out_in` & `in_out` layouts, SiLU / GeGLU / ReLU^2).
    """

    def __init__(self, experts_mod: nn.Module, layer_idx: int = 0, use_triton: bool = True):
        self.mod = experts_mod
        self.orig_forward = experts_mod.forward
        self.layer_idx = layer_idx
        self.use_triton = use_triton
        self.layout_info = inspect_expert_layout(experts_mod)
        self.is_out_in = self.layout_info["layout"] == "out_in"
        self.active_folded: Optional[tuple[torch.Tensor, torch.Tensor, nn.Parameter]] = None
        self.capture_step1_state: Optional[dict[str, Any]] = None
        self.capture_callback: Optional[Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None]] = None
        self._installed = False

    def install(self) -> "FastSparseMoEWrapper":
        if self._installed:
            return self
        mod = self.mod
        orig = self.orig_forward
        info = self.layout_info
        sig = info["fwd_sig"]
        d_model = info["d_model"]
        d_ff = info["d_ff"]
        act_fn = info["act_fn"]
        act_type_id = info["act_type_id"]
        is_out_in = self.is_out_in

        def wrapped(*args, **kwargs):
            cb = self.capture_callback
            cs1 = self.capture_step1_state
            af = self.active_folded
            if cb is None and cs1 is None and af is None:
                return orig(*args, **kwargs)

            hidden_states, top_k_index, top_k_weights = _extract_moe_forward_tensors(sig, args, kwargs)
            hs_2d = hidden_states.reshape(-1, d_model)
            tki_2d = top_k_index.reshape(-1, top_k_index.shape[-1])
            tkw_2d = top_k_weights.reshape(-1, top_k_weights.shape[-1])

            out = orig(*args, **kwargs)
            if cb is not None:
                cb(hs_2d, tki_2d, tkw_2d)

            if cs1 is not None:
                return _SparseMoECaptureStep1Fn.apply(
                    out,
                    cs1["trigger"],
                    hs_2d,
                    tki_2d,
                    tkw_2d,
                    mod.gate_up_proj,
                    self.layer_idx,
                    d_ff,
                    is_out_in,
                    act_fn,
                    act_type_id,
                    cs1,
                    self.use_triton,
                )

            if af is not None:
                slot_experts, slot_cols, grad_slot = af
                return _SparseMoEFoldedBackwardFn.apply(
                    out,
                    grad_slot,
                    hs_2d,
                    tki_2d,
                    tkw_2d,
                    mod.gate_up_proj,
                    slot_experts,
                    slot_cols,
                    d_ff,
                    is_out_in,
                    act_fn,
                    act_type_id,
                    self.use_triton,
                )
            return out

        mod.forward = wrapped
        self._installed = True
        return self

    def uninstall(self) -> None:
        if self._installed:
            self.mod.forward = self.orig_forward
            self._installed = False
            self.clear_state()

    def clear_state(self) -> None:
        self.active_folded = None
        self.capture_step1_state = None
        self.capture_callback = None


class FastMoEWONM:
    """
    Drop-in Fused-3D MoE WONM v2 controller (`out_in` & `in_out`) eliminating:
      - Per-expert Python forward loops, `F.one_hot`, `torch.where`, and `index_add`
      - Redundant Pass-0 + Step-1 30B MoE forward pass (`fuse_pass0_step1=True`)
      - Per-layer/per-expert GPU->CPU `.item()` syncs during sparse SGD scatter
    API- and checkpoint-compatible (`wonm_moe_deltas_v2`) with `wonm.MoEWONM`.
    """

    def __init__(self, model: nn.Module, config: Optional[Any] = None):
        self.model = model
        self.cfg = config if config is not None else WONMConfig()
        self.layers = _get_decoder_layers(model)

        self.moe_layer_indices: list[int] = []
        self.experts_mods: list[nn.Module] = []
        self.layouts: list[dict[str, Any]] = []
        for idx, layer in enumerate(self.layers):
            em = _get_experts_mod(layer)
            if em is not None:
                self.moe_layer_indices.append(idx)
                self.experts_mods.append(em)
                self.layouts.append(inspect_expert_layout(em))
        if not self.experts_mods:
            raise ValueError(f"No fused 3D MoE experts modules found on {type(model).__name__}")

        info0 = self.layouts[0]
        self.n_layers = len(self.experts_mods)
        self.num_experts = info0["num_experts"]
        self.d_model = info0["d_model"]
        self.d_ff = info0["d_ff"]
        self.layout = info0["layout"]
        self.total_slots = self.n_layers * self.num_experts * self.d_ff
        self.device = self.experts_mods[0].down_proj.device

        self.fuse_pass0_step1 = bool(getattr(self.cfg, "fuse_pass0_step1", True))
        self.use_triton = bool(getattr(self.cfg, "use_triton", True))
        self.compute_loss_after = bool(getattr(self.cfg, "compute_loss_after", True))
        self._eval_train_identical = _model_is_eval_train_identical(model)

        l_lo = int(round(self.cfg.mid_band_range[0] * self.n_layers))
        l_hi = max(l_lo + 1, int(round(self.cfg.mid_band_range[1] * self.n_layers)))
        self.active_layers = (
            list(range(l_lo, l_hi)) if self.cfg.alloc_policy == "mid_band" else list(range(self.n_layers))
        )
        self._active_layers_t = torch.tensor(self.active_layers, dtype=torch.long, device=self.device)

        raw_rms = [float(em.down_proj.detach().float().pow(2).mean().sqrt().item()) for em in self.experts_mods]
        mean_rms = sum(raw_rms) / max(1, len(raw_rms))
        self.layer_w_rms = [r / max(1e-8, mean_rms) for r in raw_rms]

        self.bg_e2 = torch.zeros((self.n_layers, self.num_experts, self.d_ff), dtype=torch.float32, device=self.device)
        self.hub_shield = torch.zeros((self.n_layers, self.num_experts, self.d_ff), dtype=torch.bool, device=self.device)
        self.med_bg = torch.full((self.n_layers, 1, 1), 1e-4, dtype=torch.float32, device=self.device)
        self.stream_e2_sum = torch.zeros((self.n_layers, self.num_experts, self.d_ff), dtype=torch.float32, device=self.device)
        self.usage_count = torch.zeros((self.n_layers, self.num_experts, self.d_ff), dtype=torch.int32, device=self.device)
        self.n_seen = 0
        self.n_clipped_steps = 0

        self._clipped_buf = torch.zeros(self.n_layers, dtype=torch.int32, device=self.device)
        self._norm2_buf = torch.zeros(self.n_layers, dtype=torch.float32, device=self.device)
        self._global_sc_buf = torch.zeros(1, dtype=torch.float32, device=self.device)
        self._global_valid_buf = torch.zeros(1, dtype=torch.int32, device=self.device)

        self._undo_ledger: dict[tuple[int, int, int], torch.Tensor] = {}
        self._freeze_base_params()
        self.wrappers = [
            FastSparseMoEWrapper(em, layer_idx=li, use_triton=self.use_triton).install()
            for li, em in enumerate(self.experts_mods)
        ]

    def _freeze_base_params(self) -> None:
        for p in self.model.parameters():
            if p.requires_grad:
                p.requires_grad_(False)

    def remove_wrappers(self) -> None:
        for w in self.wrappers:
            w.uninstall()

    def _clear_wrapper_state(self) -> None:
        for w in self.wrappers:
            w.clear_state()

    def set_background_energy(self, bg_e2: torch.Tensor) -> None:
        self.bg_e2 = bg_e2.to(device=self.device, dtype=torch.float32)
        self.med_bg = nonzero_layer_median(self.bg_e2)
        if self.cfg.bg_protect_quantile < 1.0:
            q_thresh = torch.quantile(self.bg_e2.view(self.n_layers, -1), self.cfg.bg_protect_quantile, dim=1)
            self.hub_shield = self.bg_e2 > q_thresh.view(self.n_layers, 1, 1)
        else:
            self.hub_shield.zero_()

    @torch.no_grad()
    def _capture_layer_e2(
        self,
        li: int,
        hs_2d: torch.Tensor,
        tki_2d: torch.Tensor,
        tkw_2d: torch.Tensor,
        buf: torch.Tensor,
        s0: int,
        e0: Optional[int],
    ) -> int:
        hs_sl = hs_2d[s0:e0] if e0 is not None else hs_2d[s0:]
        tki_sl = tki_2d[s0:e0] if e0 is not None else tki_2d[s0:]
        tkw_sl = tkw_2d[s0:e0] if e0 is not None else tkw_2d[s0:]
        if hs_sl.shape[0] == 0:
            hs_sl, tki_sl, tkw_sl = hs_2d[-1:], tki_2d[-1:], tkw_2d[-1:]
        mod = self.experts_mods[li]
        info = self.layouts[li]
        # Vectorized unique-expert hit detection (1 CPU list transfer instead of E syncs)
        flat_e = tki_sl.reshape(-1)
        uniq_e = torch.unique(flat_e)
        for e_i in uniq_e.cpu().tolist():
            if e_i < 0 or e_i >= info["num_experts"]:
                continue
            hit_mask = tki_sl == e_i
            tok_idx, k_pos = torch.where(hit_mask)
            if tok_idx.numel() == 0:
                continue
            cs = hs_sl[tok_idx]
            act = _compute_expert_act(mod, info, e_i, cs).float() * tkw_sl[tok_idx, k_pos, None].float()
            buf[li, e_i] += act.pow(2).sum(dim=0)
        return int(hs_sl.shape[0])

    @torch.no_grad()
    def calibrate_background(self, batches: Iterable[torch.Tensor]) -> torch.Tensor:
        was_training = self.model.training
        cap_buf = torch.zeros((self.n_layers, self.num_experts, self.d_ff), dtype=torch.float32, device=self.device)
        n_tok = [0]

        for li, w in enumerate(self.wrappers):
            def mk(idx: int):
                def cb(hs_2d: torch.Tensor, tki_2d: torch.Tensor, tkw_2d: torch.Tensor) -> None:
                    cnt = self._capture_layer_e2(idx, hs_2d, tki_2d, tkw_2d, cap_buf, 0, None)
                    if idx == 0:
                        n_tok[0] += cnt
                return cb
            w.capture_callback = mk(li)

        self.model.eval()
        try:
            for input_ids in batches:
                self.model(input_ids=input_ids.to(self.device), use_cache=False)
            bg_e2 = cap_buf / max(1, n_tok[0])
        finally:
            self._clear_wrapper_state()
            self.model.train(was_training)
        self.set_background_energy(bg_e2)
        return self.bg_e2

    def _select_slots_packed(self, cur_e2: torch.Tensor) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
        """Select top_k MoE `(expert, col)` slots packed per layer as `(slot_experts [S_l], slot_cols [S_l])`."""
        k_req = min(max(0, int(self.cfg.top_k)), self.total_slots)
        if k_req == 0:
            return {}

        stream_mean = (self.stream_e2_sum / float(self.n_seen)) if self.n_seen > 0 else torch.zeros_like(self.bg_e2)
        base_denom = self.bg_e2 + self.cfg.beta_stream * stream_mean + self.cfg.gamma_floor * self.med_bg
        raw_scores = cur_e2 / base_denom

        if self.cfg.soft_alpha > 0.0:
            usage_pen = (1.0 + self.cfg.soft_alpha * self.usage_count.float()).pow(2)
            raw_scores = raw_scores / usage_pen

        locked = self.hub_shield | (self.usage_count >= self.cfg.c_max) | (cur_e2 <= 0.0)
        if self.cfg.min_act_rel > 0.0:
            dead_mask = cur_e2 < (self.cfg.min_act_rel * self.med_bg)
            live_avail = (~locked) & (~dead_mask)
            if int(live_avail.sum().item()) >= k_req:
                locked = locked | dead_mask

        ed_size = self.num_experts * self.d_ff
        per_l_pairs: dict[int, tuple[list[int], list[int]]] = {}

        if self.cfg.alloc_policy in ("per_layer", "mid_band"):
            n_act = len(self.active_layers)
            per_l = k_req // n_act
            rem = k_req - per_l * n_act
            sc_act = (
                raw_scores.index_select(0, self._active_layers_t)
                .masked_fill(locked.index_select(0, self._active_layers_t), -1.0)
                .reshape(n_act, ed_size)
            )
            if per_l == 0:
                pvals, pfis = sc_act.max(dim=1)
                peaks = [
                    (pv, self.active_layers[i], fi // self.d_ff, fi % self.d_ff)
                    for i, (pv, fi) in enumerate(zip(pvals.cpu().tolist(), pfis.cpu().tolist()))
                    if pv > 0.0
                ]
                peaks.sort(key=lambda t: t[0], reverse=True)
                for _v, li, ei, ci in peaks[:rem]:
                    es, cs = per_l_pairs.setdefault(li, ([], []))
                    es.append(ei)
                    cs.append(ci)
            else:
                k_max = min(per_l + (1 if rem > 0 else 0), ed_size)
                vals_mat, fi_mat = torch.topk(sc_act, k_max, dim=1)
                vals_cpu = vals_mat.cpu().tolist()
                fi_cpu = fi_mat.cpu().tolist()
                for idx_a, li in enumerate(self.active_layers):
                    k_l = per_l + (1 if idx_a < rem else 0)
                    es, cs = [], []
                    for v, fi in zip(vals_cpu[idx_a][:k_l], fi_cpu[idx_a][:k_l]):
                        if v > 0.0:
                            es.append(fi // self.d_ff)
                            cs.append(fi % self.d_ff)
                    if es:
                        per_l_pairs[li] = (es, cs)
        else:
            sc = raw_scores.masked_fill(locked, -1.0).reshape(-1)
            vals, flat_idx = torch.topk(sc, k_req)
            for v, fi in zip(vals.cpu().tolist(), flat_idx.cpu().tolist()):
                if v <= 0.0:
                    continue
                li = fi // ed_size
                rem_i = fi % ed_size
                es, cs = per_l_pairs.setdefault(li, ([], []))
                es.append(rem_i // self.d_ff)
                cs.append(rem_i % self.d_ff)

        return {
            li: (
                torch.tensor(es, dtype=torch.long, device=self.device),
                torch.tensor(cs, dtype=torch.long, device=self.device),
            )
            for li, (es, cs) in per_l_pairs.items()
        }

    @torch.no_grad()
    def _record_lock_and_init_moe_buffers(
        self,
        cur_e2: torch.Tensor,
        slots_by_layer: dict[int, tuple[torch.Tensor, torch.Tensor]],
    ) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor], dict[int, nn.Parameter]]:
        self.stream_e2_sum += cur_e2
        self.n_seen += 1

        orig_fp32: dict[int, torch.Tensor] = {}
        delta_fp32: dict[int, torch.Tensor] = {}
        grad_slots: dict[int, nn.Parameter] = {}
        to_copy_slices: list[torch.Tensor] = []
        to_copy_meta: list[tuple[int, list[tuple[int, int]]]] = []

        for li, (se, sc) in slots_by_layer.items():
            self.usage_count[li, se, sc] += 1
            dp = self.experts_mods[li].down_proj.data
            is_out_in = self.layouts[li]["layout"] == "out_in"
            # Gather [S_l, d_model] then transpose -> [d_model, S_l]
            w_s_h = dp[se, :, sc] if is_out_in else dp[se, sc, :]  # [S_l, d_model]
            w_h_s = w_s_h.transpose(0, 1).contiguous()  # [d_model, S_l]
            orig_fp32[li] = w_h_s.float().contiguous()
            delta_fp32[li] = torch.zeros_like(orig_fp32[li])
            grad_slots[li] = nn.Parameter(torch.empty_like(orig_fp32[li]))

            pairs = list(zip(se.cpu().tolist(), sc.cpu().tolist()))
            missing_pos = [p for p, (ei, ci) in enumerate(pairs) if (li, ei, ci) not in self._undo_ledger]
            if missing_pos:
                pos_t = torch.tensor(missing_pos, dtype=torch.long, device=dp.device)
                to_copy_slices.append(w_h_s.index_select(1, pos_t).detach())
                to_copy_meta.append((li, [pairs[p] for p in missing_pos]))

        if to_copy_slices:
            packed_cpu = torch.cat(to_copy_slices, dim=1).cpu()
            offset = 0
            for li, pair_list in to_copy_meta:
                for ei, ci in pair_list:
                    self._undo_ledger[(li, ei, ci)] = packed_cpu[:, offset].clone()
                    offset += 1

        return orig_fp32, delta_fp32, grad_slots

    @torch.no_grad()
    def _apply_moe_folded_step(
        self,
        slots_by_layer: dict[int, tuple[torch.Tensor, torch.Tensor]],
        orig_fp32: dict[int, torch.Tensor],
        delta_fp32: dict[int, torch.Tensor],
        grads_by_layer: dict[int, Optional[torch.Tensor]],
        clipped_acc: torch.Tensor,
    ) -> None:
        if not slots_by_layer:
            return
        if self.cfg.per_layer_norm:
            n_active_l = len(slots_by_layer)
            per_l_budget = self.cfg.step_scale / math.sqrt(max(1, n_active_l))
            self._clipped_buf.zero_()
            for li, (se, sc) in slots_by_layer.items():
                g = grads_by_layer.get(li, None)
                if g is None:
                    continue
                l_bud = per_l_budget * self.layer_w_rms[li]
                _wonm_moe_sparse_sgd_scatter(
                    self.experts_mods[li].down_proj.data,
                    self.layouts[li]["layout"] == "out_in",
                    se,
                    sc,
                    orig_fp32[li],
                    delta_fp32[li],
                    g,
                    l_bud=l_bud,
                    eff_max_lr=self.cfg.max_lr,
                    clipped_out=self._clipped_buf[li : li + 1],
                    norm2_out=self._norm2_buf[li : li + 1],
                    use_global_sc=False,
                    use_triton=self.use_triton,
                )
            clipped_acc += (self._clipped_buf.sum() > 0).to(clipped_acc.dtype)
            return

        active_grads = [(li, grads_by_layer[li]) for li in slots_by_layer if grads_by_layer.get(li, None) is not None]
        if not active_grads:
            return
        if self.device.type == "cuda":
            all_fin = torch.ones((), dtype=torch.bool, device=self.device)
            norm2 = torch.zeros((), dtype=torch.float32, device=self.device)
            for _li, g in active_grads:
                gf = g.float()
                fin_i = torch.isfinite(gf).all()
                all_fin = all_fin & fin_i
                norm2 = norm2 + torch.where(fin_i, gf.pow(2).sum(), norm2.new_zeros(()))
            gnorm = torch.sqrt(norm2.clamp(min=0.0))
            valid = all_fin & torch.isfinite(gnorm) & (gnorm > 1e-12)
            safe_gn = torch.where(valid, gnorm, gnorm.new_ones(()))
            raw_sc = torch.where(valid, gnorm.new_tensor(float(self.cfg.step_scale)) / safe_gn, gnorm.new_zeros(()))
            sc_val = torch.where(valid, raw_sc.clamp(max=float(self.cfg.max_lr)), gnorm.new_zeros(()))
            self._global_sc_buf[0] = sc_val
            self._global_valid_buf[0] = valid.to(torch.int32)
            clipped_acc += (valid & (raw_sc > float(self.cfg.max_lr))).to(clipped_acc.dtype)
        else:
            norm2_f = 0.0
            for _li, g in active_grads:
                gf = g.float()
                if not torch.isfinite(gf).all():
                    return
                norm2_f += float(gf.pow(2).sum().item())
            gnorm_f = math.sqrt(norm2_f) if (math.isfinite(norm2_f) and norm2_f >= 0.0) else float("nan")
            if not math.isfinite(gnorm_f) or gnorm_f <= 1e-12:
                return
            raw_sc_f = self.cfg.step_scale / gnorm_f
            sc_f = min(self.cfg.max_lr, raw_sc_f)
            if raw_sc_f > self.cfg.max_lr:
                clipped_acc += 1
            self._global_sc_buf.fill_(sc_f)
            self._global_valid_buf.fill_(1)

        for li, g in active_grads:
            se, sc = slots_by_layer[li]
            _wonm_moe_sparse_sgd_scatter(
                self.experts_mods[li].down_proj.data,
                self.layouts[li]["layout"] == "out_in",
                se,
                sc,
                orig_fp32[li],
                delta_fp32[li],
                g,
                l_bud=0.0,
                eff_max_lr=self.cfg.max_lr,
                clipped_out=self._clipped_buf[li : li + 1],
                norm2_out=self._norm2_buf[li : li + 1],
                use_global_sc=True,
                global_sc_t=self._global_sc_buf,
                global_valid_t=self._global_valid_buf,
                use_triton=self.use_triton,
            )

    def _forward_loss(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        base_nll: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.cfg.surprise_gate:
            out = self.model(input_ids=input_ids, use_cache=False)
            return compute_surprise_weighted_loss(out.logits, labels, base_nll=base_nll)
        return self.model(input_ids=input_ids, labels=labels, use_cache=False).loss, None

    def learn_example(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        prompt_start: int = 0,
        prompt_end: Optional[int] = None,
    ) -> dict[str, float]:
        """Sequentially teach one example via Fused 3D MoE Sparse-Gather & SGD-Scatter."""
        input_ids = input_ids.to(self.device)
        labels = labels.to(self.device)
        was_training = self.model.training
        clipped_acc = torch.zeros((), dtype=torch.int32, device=self.device)

        try:
            self._freeze_base_params()
            self._clear_wrapper_state()

            s0 = min(prompt_start, max(0, input_ids.shape[1] - 1))
            e0 = prompt_end if (self.cfg.token_scope == "prompt" and prompt_end is not None) else None
            cap_buf = torch.zeros((self.n_layers, self.num_experts, self.d_ff), dtype=torch.float32, device=self.device)
            n_tok = [0]

            for li, w in enumerate(self.wrappers):
                def mk(idx: int):
                    def cb(hs_2d: torch.Tensor, tki_2d: torch.Tensor, tkw_2d: torch.Tensor) -> None:
                        cnt = self._capture_layer_e2(idx, hs_2d, tki_2d, tkw_2d, cap_buf, s0, e0)
                        if idx == 0:
                            n_tok[0] += cnt
                    return cb
                w.capture_callback = mk(li)

            can_fuse_s1 = (
                self.fuse_pass0_step1
                and self.cfg.steps_per_example >= 1
                and self._eval_train_identical
            )

            if can_fuse_s1:
                capture_state: dict[str, Any] = {
                    "trigger": torch.zeros(1, device=self.device, requires_grad=True),
                    "slots_by_layer": {},
                    "min_active_layer": 0,
                    "grad_sinks": {},
                }
                for w in self.wrappers:
                    w.capture_step1_state = capture_state

                self.model.eval()
                loss_init, base_nll = self._forward_loss(input_ids, labels, base_nll=None)
                loss_before = float(loss_init.item())
                cur_e2 = cap_buf / max(1, n_tok[0])
                for w in self.wrappers:
                    w.capture_callback = None

                if not math.isfinite(loss_before):
                    del loss_init
                    self._clear_wrapper_state()
                    return {"loss_before": loss_before, "loss_after": loss_before, "n_claimed": 0, "n_clipped": 0}

                slots_by_layer = self._select_slots_packed(cur_e2)
                orig_fp32, delta_fp32, grad_slots = self._record_lock_and_init_moe_buffers(cur_e2, slots_by_layer)
                n_claimed = sum(int(se.numel()) for se, _sc in slots_by_layer.values())

                if slots_by_layer:
                    capture_state["slots_by_layer"] = slots_by_layer
                    capture_state["min_active_layer"] = min(slots_by_layer.keys())
                    loss_init.backward()
                    del loss_init
                    self._apply_moe_folded_step(
                        slots_by_layer, orig_fp32, delta_fp32, capture_state["grad_sinks"], clipped_acc
                    )
                    capture_state["grad_sinks"].clear()
                else:
                    del loss_init
                self._clear_wrapper_state()
                start_step = 2
            else:
                self.model.eval()
                with torch.no_grad():
                    loss_init, base_nll = self._forward_loss(input_ids, labels, base_nll=None)
                    loss_before = float(loss_init.item())
                cur_e2 = cap_buf / max(1, n_tok[0])
                self._clear_wrapper_state()

                if not math.isfinite(loss_before):
                    return {"loss_before": loss_before, "loss_after": loss_before, "n_claimed": 0, "n_clipped": 0}

                slots_by_layer = self._select_slots_packed(cur_e2)
                orig_fp32, delta_fp32, grad_slots = self._record_lock_and_init_moe_buffers(cur_e2, slots_by_layer)
                n_claimed = sum(int(se.numel()) for se, _sc in slots_by_layer.values())
                start_step = 1

            if slots_by_layer and start_step <= self.cfg.steps_per_example:
                for li, (se, sc) in slots_by_layer.items():
                    self.wrappers[li].active_folded = (se, sc, grad_slots[li])
                self.model.train()
                for st in range(start_step, self.cfg.steps_per_example + 1):
                    for gs in grad_slots.values():
                        gs.grad = None
                    loss, _ = self._forward_loss(input_ids, labels, base_nll=base_nll)
                    lv = float(loss.item())
                    if not math.isfinite(lv):
                        break
                    if st > 1 and lv < self.cfg.stop_loss:
                        break
                    loss.backward()
                    grads_map = {li: gs.grad for li, gs in grad_slots.items()}
                    self._apply_moe_folded_step(slots_by_layer, orig_fp32, delta_fp32, grads_map, clipped_acc)
                self._clear_wrapper_state()

            clipped_count = int(clipped_acc.item())
            self.n_clipped_steps += clipped_count

            if self.compute_loss_after:
                self.model.eval()
                with torch.no_grad():
                    loss_after = float(self._forward_loss(input_ids, labels, base_nll=base_nll)[0].item())
            else:
                loss_after = float("nan")

            return {
                "loss_before": loss_before,
                "loss_after": loss_after,
                "n_claimed": n_claimed,
                "n_clipped": clipped_count,
            }
        finally:
            self._clear_wrapper_state()
            self.model.train(was_training)

    @torch.no_grad()
    def export_deltas(self) -> dict[str, Any]:
        by_le: dict[int, dict[int, list[int]]] = {}
        for li, ei, col in self._undo_ledger:
            by_le.setdefault(li, {}).setdefault(ei, []).append(col)

        deltas: dict[int, dict[int, dict[str, torch.Tensor]]] = {}
        for li, ed in sorted(by_le.items()):
            deltas[li] = {}
            dp = self.experts_mods[li].down_proj.data
            is_out_in = self.layouts[li]["layout"] == "out_in"
            for ei, cols in sorted(ed.items()):
                cols_sorted = sorted(cols)
                cols_t = torch.tensor(cols_sorted, dtype=torch.long)
                w_cur = (
                    dp[ei, :, cols_sorted].detach().cpu().float()
                    if is_out_in
                    else dp[ei, cols_sorted, :].T.detach().cpu().float()
                )
                w_orig = torch.stack([self._undo_ledger[(li, ei, c)].float() for c in cols_sorted], dim=1)
                deltas[li][ei] = {"cols": cols_t, "delta": (w_cur - w_orig).contiguous()}

        return {
            "format": "wonm_moe_deltas_v2",
            "n_layers": self.n_layers,
            "num_experts": self.num_experts,
            "d_model": self.d_model,
            "d_ff": self.d_ff,
            "deltas": deltas,
            "state": {
                "bg_e2": self.bg_e2.detach().cpu().clone(),
                "stream_e2_sum": self.stream_e2_sum.detach().cpu().clone(),
                "usage_count": self.usage_count.detach().cpu().clone(),
                "n_seen": int(self.n_seen),
                "n_clipped_steps": int(self.n_clipped_steps),
            },
        }

    @torch.no_grad()
    def save_deltas(self, path: Union[str, Path]) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.export_deltas(), out_path)
        return out_path

    @torch.no_grad()
    def apply_deltas(self, payload: dict[str, Any], replace: bool = True) -> int:
        if payload.get("format") != "wonm_moe_deltas_v2":
            raise ValueError(f"Unsupported MoE delta payload format: {payload.get('format')}")
        if (payload["n_layers"], payload["num_experts"], payload["d_model"], payload["d_ff"]) != (
            self.n_layers,
            self.num_experts,
            self.d_model,
            self.d_ff,
        ):
            raise ValueError("MoE delta checkpoint dimensions do not match target model.")
        if replace and self._undo_ledger:
            self.restore_original_weights()
        n_applied = 0
        for li_raw, ed in payload["deltas"].items():
            li = int(li_raw)
            dp = self.experts_mods[li].down_proj.data
            is_out_in = self.layouts[li]["layout"] == "out_in"
            for ei_raw, entry in ed.items():
                ei = int(ei_raw)
                cols_t = entry["cols"].to(dtype=torch.long)
                delta = entry["delta"].to(device=self.device, dtype=torch.float32)
                for col in cols_t.tolist():
                    key = (li, ei, col)
                    if key not in self._undo_ledger:
                        self._undo_ledger[key] = (
                            dp[ei, :, col].detach().cpu().clone()
                            if is_out_in
                            else dp[ei, col, :].detach().cpu().clone()
                        )
                cols_dev = cols_t.to(device=dp.device)
                if is_out_in:
                    dp[ei, :, cols_dev] = (dp[ei, :, cols_dev].float() + delta).to(dp.dtype)
                else:
                    dp[ei, cols_dev, :] = (dp[ei, cols_dev, :].float() + delta.T).to(dp.dtype)
                n_applied += int(cols_t.numel())

        state = payload.get("state", {})
        if "bg_e2" in state and float(state["bg_e2"].abs().sum().item()) > 0.0:
            self.set_background_energy(state["bg_e2"])
        if "stream_e2_sum" in state:
            self.stream_e2_sum.copy_(state["stream_e2_sum"].to(device=self.device, dtype=torch.float32))
        if "usage_count" in state:
            self.usage_count.copy_(state["usage_count"].to(device=self.device, dtype=torch.int32))
        self.n_seen = int(state.get("n_seen", self.n_seen))
        self.n_clipped_steps = int(state.get("n_clipped_steps", self.n_clipped_steps))
        return n_applied

    @torch.no_grad()
    def load_deltas(self, path: Union[str, Path], replace: bool = True) -> int:
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        return self.apply_deltas(payload, replace=replace)

    @torch.no_grad()
    def restore_original_weights(self) -> int:
        n = len(self._undo_ledger)
        for (li, ei, col), orig_col in self._undo_ledger.items():
            dp = self.experts_mods[li].down_proj.data
            if self.layouts[li]["layout"] == "out_in":
                dp[ei, :, col].copy_(orig_col.to(dp.device))
            else:
                dp[ei, col, :].copy_(orig_col.to(dp.device))
        self._undo_ledger.clear()
        self.stream_e2_sum.zero_()
        self.usage_count.zero_()
        self.n_seen = 0
        self.n_clipped_steps = 0
        return n


# ---------------------------------------------------------------------------
# Synthetic Dense & 3D-MoE Transformers for Parity Verification & Benchmarks
# ---------------------------------------------------------------------------
class _TinyCausalAttn(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__()
        self.n_heads = max(1, min(n_heads, d_model))
        while d_model % self.n_heads != 0:
            self.n_heads -= 1
        self.head_dim = d_model // self.n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(y.transpose(1, 2).contiguous().view(b, t, c))


class _TinySwiGLUMLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _TinyDecoderLayer(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.norm1 = nn.RMSNorm(d_model)
        self.attn = _TinyCausalAttn(d_model)
        self.norm2 = nn.RMSNorm(d_model)
        self.mlp = _TinySwiGLUMLP(d_model, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class SyntheticSwiGLULM(nn.Module):
    def __init__(self, vocab: int = 128, d_model: int = 32, d_ff: int = 64, n_layers: int = 6):
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab, d_model)
        self.model.layers = nn.ModuleList([_TinyDecoderLayer(d_model, d_ff) for _ in range(n_layers)])
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def forward(
        self, input_ids: torch.Tensor, labels: Optional[torch.Tensor] = None, use_cache: bool = False
    ):
        h = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            h = layer(h)
        logits = self.lm_head(h)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits[:, :-1, :].reshape(-1, logits.size(-1)),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
        return types.SimpleNamespace(logits=logits, loss=loss)


class _SyntheticFused3DExperts(nn.Module):
    """Fused 3D MoE experts supporting `out_in` & `in_out` plus SiLU or GeGLU (tanh)."""

    def __init__(self, num_experts: int, d_model: int, d_ff: int, layout: str = "out_in", act: str = "silu"):
        super().__init__()
        self.num_experts = num_experts
        self.d_model = d_model
        self.d_ff = d_ff
        self.layout = layout
        if act == "gelu_tanh":
            self.act_fn = nn.GELU(approximate="tanh")
        else:
            self.act_fn = F.silu
        scale = 1.0 / math.sqrt(d_model)
        if layout == "out_in":
            self.gate_up_proj = nn.Parameter(torch.randn(num_experts, 2 * d_ff, d_model) * scale)
            self.down_proj = nn.Parameter(torch.randn(num_experts, d_model, d_ff) * scale)
        else:
            self.gate_up_proj = nn.Parameter(torch.randn(num_experts, d_model, 2 * d_ff) * scale)
            self.down_proj = nn.Parameter(torch.randn(num_experts, d_ff, d_model) * scale)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        orig_shape = hidden_states.shape
        hs_2d = hidden_states.reshape(-1, self.d_model)
        tki_2d = top_k_index.reshape(-1, top_k_index.shape[-1])
        tkw_2d = top_k_weights.reshape(-1, top_k_weights.shape[-1])
        out = torch.zeros_like(hs_2d)
        for e_i in range(self.num_experts):
            tok_idx, k_pos = torch.where(tki_2d == e_i)
            if tok_idx.numel() == 0:
                continue
            cs = hs_2d[tok_idx]
            if self.layout == "out_in":
                gate, up = F.linear(cs, self.gate_up_proj[e_i]).chunk(2, dim=-1)
                act = self.act_fn(gate) * up
                y = F.linear(act, self.down_proj[e_i]) * tkw_2d[tok_idx, k_pos, None]
            else:
                gate, up = (cs @ self.gate_up_proj[e_i]).chunk(2, dim=-1)
                act = self.act_fn(gate) * up
                y = (act @ self.down_proj[e_i]) * tkw_2d[tok_idx, k_pos, None]
            out = out.index_add(0, tok_idx, y.to(out.dtype))
        return out.reshape(orig_shape)


class _TinyMoEDecoderLayer(nn.Module):
    def __init__(self, d_model: int, d_ff: int, num_experts: int, top_k_e: int, layout: str, act: str):
        super().__init__()
        self.norm1 = nn.RMSNorm(d_model)
        self.attn = _TinyCausalAttn(d_model)
        self.norm2 = nn.RMSNorm(d_model)
        self.gate = nn.Linear(d_model, num_experts, bias=False)
        self.top_k_e = top_k_e
        self.experts = _SyntheticFused3DExperts(num_experts, d_model, d_ff, layout=layout, act=act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        h = self.norm2(x)
        probs = F.softmax(self.gate(h).float(), dim=-1)
        tkw, tki = torch.topk(probs, self.top_k_e, dim=-1)
        tkw = (tkw / tkw.sum(dim=-1, keepdim=True).clamp(min=1e-6)).to(h.dtype)
        return x + self.experts(h, tki, tkw)


class SyntheticMoELM(nn.Module):
    def __init__(
        self,
        vocab: int = 128,
        d_model: int = 32,
        d_ff: int = 32,
        n_layers: int = 4,
        num_experts: int = 8,
        top_k_e: int = 2,
        layout: str = "out_in",
        act: str = "silu",
    ):
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab, d_model)
        self.model.layers = nn.ModuleList(
            [_TinyMoEDecoderLayer(d_model, d_ff, num_experts, top_k_e, layout, act) for _ in range(n_layers)]
        )
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, labels: Optional[torch.Tensor] = None, use_cache: bool = False):
        h = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            h = layer(h)
        logits = self.lm_head(h)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits[:, :-1, :].reshape(-1, logits.size(-1)),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
        return types.SimpleNamespace(logits=logits, loss=loss)


def _import_reference_wonm():
    """Read-only import of DenseWONM, MoEWONM & WONMConfig from sibling releases/wonm/wonm.py."""
    here = Path(__file__).resolve().parent
    for cand in (
        here,
        here.parent / "releases" / "wonm",
        here.parent / "cl-breakthrough",
        here.parent / "wonm-lab",
    ):
        if (cand / "wonm.py").exists():
            if str(cand) not in sys.path:
                sys.path.insert(0, str(cand))
            import wonm as ref_wonm  # noqa: E402
            return ref_wonm.DenseWONM, ref_wonm.MoEWONM, ref_wonm.WONMConfig
    raise ImportError("Could not locate reference wonm.py in ../releases/wonm or ../cl-breakthrough")


# ---------------------------------------------------------------------------
# Verification Suite (--verify)
# ---------------------------------------------------------------------------
def run_verification(device_str: str = "auto") -> int:
    t0 = time.perf_counter()
    RefDenseWONM, RefMoEWONM, RefWONMConfig = _import_reference_wonm()
    dev = torch.device("cuda" if (device_str == "auto" and torch.cuda.is_available()) else (device_str if device_str != "auto" else "cpu"))
    print(f"=== WONM v2 Pillar 2 Verification (device={dev}, triton={triton_available()}) ===")

    # 1. Multi-layer Step-2 exact gradient parity: BOTH non-folded active_delta AND folded SparseColLinearFunction
    torch.manual_seed(101)
    m_ref = SyntheticSwiGLULM(vocab=64, d_model=32, d_ff=64, n_layers=4).to(dev)
    m_nonfold = SyntheticSwiGLULM(vocab=64, d_model=32, d_ff=64, n_layers=4).to(dev)
    m_folded = SyntheticSwiGLULM(vocab=64, d_model=32, d_ff=64, n_layers=4).to(dev)
    m_nonfold.load_state_dict(m_ref.state_dict())
    m_folded.load_state_dict(m_ref.state_dict())

    for p in m_ref.parameters():
        p.requires_grad_(False)
    for layer in m_ref.model.layers:
        layer.mlp.down_proj.weight.requires_grad_(True)
    for m in (m_nonfold, m_folded):
        for p in m.parameters():
            p.requires_grad_(False)

    w_nf = [SparseDeltaDenseWrapper(l.mlp.down_proj, layer_idx=li).install() for li, l in enumerate(m_nonfold.model.layers)]
    w_fd = [SparseDeltaDenseWrapper(l.mlp.down_proj, layer_idx=li).install() for li, l in enumerate(m_folded.model.layers)]
    cols_by_layer = [torch.tensor([li * 3, li * 3 + 5, li * 3 + 11, li * 3 + 19], dtype=torch.long, device=dev) for li in range(4)]
    init_deltas = [torch.randn(32, 4, device=dev) * 0.25 for _ in range(4)]
    dp_nf, gs_fd = [], []
    with torch.no_grad():
        for li in range(4):
            m_ref.model.layers[li].mlp.down_proj.weight.data[:, cols_by_layer[li]] += init_deltas[li]
            m_folded.model.layers[li].mlp.down_proj.weight.data[:, cols_by_layer[li]] += init_deltas[li]
            dp = nn.Parameter(init_deltas[li].clone())
            w_nf[li].active_delta = (cols_by_layer[li], dp)
            dp_nf.append(dp)
            gs = nn.Parameter(torch.empty_like(init_deltas[li]))
            w_fd[li].active_folded = (cols_by_layer[li], gs)
            gs_fd.append(gs)

    inp = torch.randint(0, 64, (2, 12), device=dev)
    lbl = inp.clone()
    lbl[:, :5] = -100

    out_ref = m_ref(inp, labels=lbl)
    out_ref.loss.backward()
    out_nf = m_nonfold(inp, labels=lbl)
    out_nf.loss.backward()
    out_fd = m_folded(inp, labels=lbl)
    out_fd.loss.backward()

    ld_nf = float((out_ref.logits - out_nf.logits).abs().max().item())
    ld_fd = float((out_ref.logits - out_fd.logits).abs().max().item())
    assert ld_nf < 1e-6 and ld_fd < 1e-6, f"Step-2 forward logit mismatch: nf={ld_nf}, fd={ld_fd}"
    for m in (m_nonfold, m_folded):
        for p in m.parameters():
            assert p.grad is None, "Base parameter unexpectedly allocated a gradient buffer!"

    gd_nf = max(float((m_ref.model.layers[li].mlp.down_proj.weight.grad[:, cols_by_layer[li]] - dp_nf[li].grad).abs().max().item()) for li in range(4))
    gd_fd = max(float((m_ref.model.layers[li].mlp.down_proj.weight.grad[:, cols_by_layer[li]] - gs_fd[li].grad).abs().max().item()) for li in range(4))
    assert gd_nf < 1e-6 and gd_fd < 1e-6, f"Multi-layer step-2 grad mismatch: nf={gd_nf}, fd={gd_fd}"
    for w in w_nf + w_fd:
        w.uninstall()
    print(f"  [PASS 1/7] 4-layer dense step-2 grad parity: nonfold={gd_nf:.2e}, folded={gd_fd:.2e} (< 1e-6), 0 base grads")

    # 2. End-to-end exact parity: FastDenseWONM (fused Pass0+Step1 AND unfused) vs reference DenseWONM
    worst_w_diff = 0.0
    worst_logit_diff = 0.0
    for fuse_s1 in (True, False):
        for alloc_policy in ("per_layer", "global"):
            for per_layer_norm in (True, False):
                torch.manual_seed(202 + (1 if alloc_policy == "global" else 0) + (2 if per_layer_norm else 0) + (4 if fuse_s1 else 0))
                m_d = SyntheticSwiGLULM(vocab=64, d_model=24, d_ff=48, n_layers=6).to(dev)
                m_f = SyntheticSwiGLULM(vocab=64, d_model=24, d_ff=48, n_layers=6).to(dev)
                m_f.load_state_dict(m_d.state_dict())
                base_state = {k: v.clone() for k, v in m_d.state_dict().items()}

                ref_cfg = RefWONMConfig(
                    top_k=18,
                    step_scale=0.30,
                    max_lr=0.75,
                    per_layer_norm=per_layer_norm,
                    steps_per_example=4,
                    c_max=1,
                    bg_protect_quantile=0.80,
                    alloc_policy=alloc_policy,
                    scale_by_weight_rms=True,
                    ref_weight_rms=0.025,
                    surprise_gate=True,
                )
                fast_cfg = WONMConfig(**ref_cfg.__dict__, fuse_pass0_step1=fuse_s1)

                c_ref = RefDenseWONM(m_d, ref_cfg)
                c_fast = FastDenseWONM(m_f, fast_cfg)

                bg_batches = [torch.randint(0, 64, (2, 12), device=dev) for _ in range(3)]
                bg_r = c_ref.calibrate_background(bg_batches)
                bg_f = c_fast.calibrate_background(bg_batches)
                assert float((bg_r - bg_f).abs().max().item()) < 1e-6

                for _ in range(4):
                    x = torch.randint(0, 64, (1, 12), device=dev)
                    y = x.clone()
                    y[:, :6] = -100
                    ir = c_ref.learn_example(x, y, prompt_start=1, prompt_end=6)
                    ifast = c_fast.learn_example(x, y, prompt_start=1, prompt_end=6)
                    assert ir["n_claimed"] == ifast["n_claimed"] == 18
                    assert abs(ir["loss_after"] - ifast["loss_after"]) < 1e-5
                    for p in m_f.parameters():
                        assert p.grad is None

                for pvs in (True, False):
                    raw_x = torch.randint(0, 64, (1, 12), device=dev)
                    raw_y = raw_x.clone()
                    raw_y[:, :2] = -100
                    qa_x = torch.randint(0, 64, (1, 12), device=dev)
                    qa_y = qa_x.clone()
                    qa_y[:, :6] = -100
                    views = [(raw_x, raw_y, 0, None, True), (qa_x, qa_y, 1, 6, False)]
                    vr = c_ref.learn_views(views, per_view_steps=pvs)
                    vf = c_fast.learn_views(views, per_view_steps=pvs)
                    assert vr["n_claimed"] == vf["n_claimed"] == 18
                    assert abs(vr["loss_after"] - vf["loss_after"]) < 1e-5

                assert torch.equal(c_ref.usage_count, c_fast.usage_count)
                assert c_ref.n_clipped_steps == c_fast.n_clipped_steps
                for (k, p_r), (_, p_f) in zip(m_d.state_dict().items(), m_f.state_dict().items()):
                    wd = float((p_r - p_f).abs().max().item())
                    worst_w_diff = max(worst_w_diff, wd)
                    assert wd < 1e-6, f"Weight parity failed (fuse={fuse_s1}, {alloc_policy}, pln={per_layer_norm}) on {k}: {wd}"

                probe = torch.randint(0, 64, (2, 10), device=dev)
                with torch.no_grad():
                    logits_r = m_d(probe).logits
                    logits_f = m_f(probe).logits
                    ld = float((logits_r - logits_f).abs().max().item())
                    rel_ld = ld / max(1.0, float(logits_r.abs().max().item()))
                worst_logit_diff = max(worst_logit_diff, rel_ld)
                assert rel_ld < 1e-6 and ld < 5e-6, f"Logit parity failed: abs={ld}, rel={rel_ld}"

                with tempfile.TemporaryDirectory() as tmpd:
                    ckpt = Path(tmpd) / "fast_to_ref.pt"
                    c_fast.save_deltas(ckpt)
                    m_reload = SyntheticSwiGLULM(vocab=64, d_model=24, d_ff=48, n_layers=6).to(dev)
                    m_reload.load_state_dict(base_state)
                    c_reload = RefDenseWONM(m_reload, ref_cfg)
                    c_reload.load_deltas(ckpt)
                    with torch.no_grad():
                        ckpt_ld = float((m_reload(probe).logits - m_f(probe).logits).abs().max().item())
                    assert ckpt_ld < 1e-6, f"Cross-checkpoint load parity failed: {ckpt_ld}"

                c_fast.restore_original_weights()
                for name, p in m_f.state_dict().items():
                    assert torch.equal(p, base_state[name]), f"Bitwise undo failed on {name}"
                c_fast.remove_wrappers()

    print(
        f"  [PASS 2/7] End-to-end Dense parity (8 configs, fused+unfused, learn_example+learn_views+ckpt): "
        f"max|dW|={worst_w_diff:.2e} (< 1e-6), max_rel|dLogit|={worst_logit_diff:.2e}"
    )

    # 3. BF16 High-RMS (W_down RMS = 0.12) zero-underflow & exact parity vs DenseWONM + bitwise undo
    torch.manual_seed(303)
    m_bf_ref = SyntheticSwiGLULM(vocab=64, d_model=32, d_ff=64, n_layers=4).to(dev)
    with torch.no_grad():
        for layer in m_bf_ref.model.layers:
            w = layer.mlp.down_proj.weight
            w.mul_(0.12 / max(float(w.float().pow(2).mean().sqrt().item()), 1e-8))
    m_bf_ref = m_bf_ref.to(torch.bfloat16)
    m_bf_fast = SyntheticSwiGLULM(vocab=64, d_model=32, d_ff=64, n_layers=4).to(dev, dtype=torch.bfloat16)
    m_bf_fast.load_state_dict(m_bf_ref.state_dict())
    orig_bf16 = {k: v.clone() for k, v in m_bf_fast.state_dict().items()}

    rcfg_bf = RefWONMConfig(top_k=16, step_scale=0.30, max_lr=0.75, steps_per_example=4, scale_by_weight_rms=True)
    c_bf_ref = RefDenseWONM(m_bf_ref, rcfg_bf)
    c_bf_fast = FastDenseWONM(m_bf_fast, WONMConfig(**rcfg_bf.__dict__))
    assert abs(c_bf_fast.w_scale - (0.12 / 0.025)) < 0.25
    bg_bf = [torch.randint(0, 64, (2, 12), device=dev) for _ in range(3)]
    c_bf_ref.calibrate_background(bg_bf)
    c_bf_fast.calibrate_background(bg_bf)
    xb = torch.randint(0, 64, (1, 12), device=dev)
    yb = xb.clone()
    yb[:, :6] = -100
    ib_r = c_bf_ref.learn_example(xb, yb, prompt_start=1, prompt_end=6)
    ib_f = c_bf_fast.learn_example(xb, yb, prompt_start=1, prompt_end=6)
    assert ib_f["n_claimed"] == 16 and ib_f["loss_after"] < ib_f["loss_before"]
    bf_w_diff = max(float((p_r.float() - p_f.float()).abs().max().item()) for p_r, p_f in zip(m_bf_ref.parameters(), m_bf_fast.parameters()))
    assert bf_w_diff < 1e-2, f"BF16 weight drift vs DenseWONM too high: {bf_w_diff}"
    for p in m_bf_fast.parameters():
        assert p.grad is None
    assert c_bf_fast.restore_original_weights() == 16
    for k, p in m_bf_fast.state_dict().items():
        assert torch.equal(p, orig_bf16[k])
    c_bf_fast.remove_wrappers()
    print(
        f"  [PASS 3/7] BF16 high-RMS (w_scale={c_bf_fast.w_scale:.2f}): "
        f"loss {ib_f['loss_before']:.3f} -> {ib_f['loss_after']:.3f} (ref {ib_r['loss_after']:.3f}), "
        f"max|dW_bf16|={bf_w_diff:.2e}, exact bitwise undo"
    )

    # 4. Edge-case guards + mid_band early-cutoff + opt-in residual_bypass convergence & undo
    torch.manual_seed(404)
    m_edge = SyntheticSwiGLULM(vocab=64, d_model=16, d_ff=32, n_layers=6).to(dev)
    m_edge.eval()
    c_edge = FastDenseWONM(m_edge, WONMConfig(top_k=3, alloc_policy="mid_band"))
    c_edge.calibrate_background([torch.randint(0, 64, (2, 10), device=dev) for _ in range(2)])
    x_e = torch.randint(0, 64, (1, 10), device=dev)
    nan_info = c_edge.learn_example(x_e, torch.full_like(x_e, -100))
    assert not math.isfinite(nan_info["loss_before"]) and nan_info["n_claimed"] == 0 and c_edge.n_seen == 0
    assert m_edge.training is False
    y_e = x_e.clone()
    y_e[:, :5] = -100
    ok_info = c_edge.learn_example(x_e, y_e)
    assert ok_info["n_claimed"] == 3 and m_edge.training is False
    m_edge.train()
    c_edge.learn_example(x_e, y_e)
    assert m_edge.training is True
    c_edge.remove_wrappers()

    # Opt-in residual_bypass sanity check (zero body backward, loss drops, exact bitwise undo)
    m_rb = SyntheticSwiGLULM(vocab=64, d_model=24, d_ff=48, n_layers=4).to(dev)
    rb_orig = {k: v.clone() for k, v in m_rb.state_dict().items()}
    c_rb = FastDenseWONM(m_rb, WONMConfig(top_k=16, step_scale=0.30, steps_per_example=4, backward_mode="residual_bypass"))
    c_rb.calibrate_background([torch.randint(0, 64, (2, 10), device=dev) for _ in range(2)])
    rb_info = c_rb.learn_example(x_e, y_e)
    assert rb_info["n_claimed"] == 16 and rb_info["loss_after"] < rb_info["loss_before"], f"residual_bypass did not drop loss: {rb_info}"
    for p in m_rb.parameters():
        assert p.grad is None
    c_rb.restore_original_weights()
    for k, p in m_rb.state_dict().items():
        assert torch.equal(p, rb_orig[k])
    c_rb.remove_wrappers()
    print(
        f"  [PASS 4/7] Edge guards + mid_band + residual_bypass: "
        f"loss {rb_info['loss_before']:.3f} -> {rb_info['loss_after']:.3f}, 0 base grads, exact bitwise undo"
    )

    # 5. 2-layer fused-3D MoE Step-2 exact gradient parity (`out_in` & `in_out`, SiLU & GeGLU!)
    worst_moe_gd = 0.0
    for layout in ("out_in", "in_out"):
        for act in ("silu", "gelu_tanh"):
            torch.manual_seed(505 + (1 if layout == "in_out" else 0) + (2 if act == "gelu_tanh" else 0))
            m_mref = SyntheticMoELM(vocab=48, d_model=24, d_ff=32, n_layers=2, num_experts=6, top_k_e=2, layout=layout, act=act).to(dev)
            m_mfast = SyntheticMoELM(vocab=48, d_model=24, d_ff=32, n_layers=2, num_experts=6, top_k_e=2, layout=layout, act=act).to(dev)
            m_mfast.load_state_dict(m_mref.state_dict())

            for p in m_mref.parameters():
                p.requires_grad_(False)
            for lyr in m_mref.model.layers:
                lyr.experts.down_proj.requires_grad_(True)
            for p in m_mfast.parameters():
                p.requires_grad_(False)

            m_wrappers = [FastSparseMoEWrapper(l.experts, layer_idx=li).install() for li, l in enumerate(m_mfast.model.layers)]
            se_list = [torch.tensor([0, 0, 2, 4], dtype=torch.long, device=dev), torch.tensor([1, 3, 3, 5], dtype=torch.long, device=dev)]
            sc_list = [torch.tensor([1, 7, 3, 12], dtype=torch.long, device=dev), torch.tensor([2, 5, 9, 14], dtype=torch.long, device=dev)]
            gslots = []
            with torch.no_grad():
                for li in range(2):
                    d_init = torch.randn(24, 4, device=dev) * 0.20
                    for model_x in (m_mref, m_mfast):
                        dp = model_x.model.layers[li].experts.down_proj.data
                        if layout == "out_in":
                            dp[se_list[li], :, sc_list[li]] += d_init.T
                        else:
                            dp[se_list[li], sc_list[li], :] += d_init.T
                    gs = nn.Parameter(torch.empty_like(d_init))
                    m_wrappers[li].active_folded = (se_list[li], sc_list[li], gs)
                    gslots.append(gs)

            xm = torch.randint(0, 48, (2, 10), device=dev)
            ym = xm.clone()
            ym[:, :4] = -100
            o_mr = m_mref(xm, labels=ym)
            o_mr.loss.backward()
            o_mf = m_mfast(xm, labels=ym)
            o_mf.loss.backward()

            assert float((o_mr.logits - o_mf.logits).abs().max().item()) < 1e-6
            for p in m_mfast.parameters():
                assert p.grad is None
            for li in range(2):
                g_full = m_mref.model.layers[li].experts.down_proj.grad
                g_ref = (
                    g_full[se_list[li], :, sc_list[li]].T
                    if layout == "out_in"
                    else g_full[se_list[li], sc_list[li], :].T
                )
                gd = float((g_ref - gslots[li].grad).abs().max().item())
                worst_moe_gd = max(worst_moe_gd, gd)
                assert gd < 1e-6, f"MoE step-2 grad mismatch ({layout}, {act}): {gd}"
            for w in m_wrappers:
                w.uninstall()

    print(f"  [PASS 5/7] 2-layer 3D MoE step-2 grad parity (out_in/in_out x SiLU/GeGLU): max|dGrad|={worst_moe_gd:.2e} (< 1e-6)")

    # 6. End-to-end FastMoEWONM vs reference MoEWONM (`out_in` & `in_out`, fused Pass0+Step1 + ckpt + bitwise undo)
    worst_moe_w = 0.0
    for layout in ("out_in", "in_out"):
        for pln in (True, False):
            torch.manual_seed(606 + (1 if layout == "in_out" else 0) + (2 if pln else 0))
            m_mr = SyntheticMoELM(vocab=48, d_model=24, d_ff=24, n_layers=3, num_experts=6, top_k_e=2, layout=layout, act="silu").to(dev)
            m_mf = SyntheticMoELM(vocab=48, d_model=24, d_ff=24, n_layers=3, num_experts=6, top_k_e=2, layout=layout, act="silu").to(dev)
            m_mf.load_state_dict(m_mr.state_dict())
            base_m_sd = {k: v.clone() for k, v in m_mr.state_dict().items()}

            rcfg_m = RefWONMConfig(top_k=12, step_scale=0.30, max_lr=0.75, per_layer_norm=pln, steps_per_example=3, c_max=1, bg_protect_quantile=0.80, alloc_policy="global")
            c_mr = RefMoEWONM(m_mr, rcfg_m)
            c_mf = FastMoEWONM(m_mf, WONMConfig(**rcfg_m.__dict__, fuse_pass0_step1=True))

            bg_m = [torch.randint(0, 48, (2, 10), device=dev) for _ in range(2)]
            assert float((c_mr.calibrate_background(bg_m) - c_mf.calibrate_background(bg_m)).abs().max().item()) < 1e-6

            for _ in range(3):
                xm = torch.randint(0, 48, (1, 10), device=dev)
                ym = xm.clone()
                ym[:, :5] = -100
                ir = c_mr.learn_example(xm, ym)
                ifm = c_mf.learn_example(xm, ym)
                assert ir["n_claimed"] == ifm["n_claimed"]
                assert abs(ir["loss_after"] - ifm["loss_after"]) < 1e-5
                for p in m_mf.parameters():
                    assert p.grad is None

            assert torch.equal(c_mr.usage_count, c_mf.usage_count)
            for (k, pr), (_, pf) in zip(m_mr.state_dict().items(), m_mf.state_dict().items()):
                wd = float((pr - pf).abs().max().item())
                worst_moe_w = max(worst_moe_w, wd)
                assert wd < 1e-6, f"FastMoEWONM weight mismatch ({layout}, pln={pln}) on {k}: {wd}"

            with tempfile.TemporaryDirectory() as tmpd:
                p_ckpt = Path(tmpd) / "moe_fast_to_ref.pt"
                c_mf.save_deltas(p_ckpt)
                m_rel = SyntheticMoELM(vocab=48, d_model=24, d_ff=24, n_layers=3, num_experts=6, top_k_e=2, layout=layout, act="silu").to(dev)
                m_rel.load_state_dict(base_m_sd)
                c_rel = RefMoEWONM(m_rel, rcfg_m)
                c_rel.load_deltas(p_ckpt)
                probe_m = torch.randint(0, 48, (2, 8), device=dev)
                with torch.no_grad():
                    assert float((m_rel(probe_m).logits - m_mf(probe_m).logits).abs().max().item()) < 1e-6
                c_rel.remove_wrappers()

            c_mf.restore_original_weights()
            for k, p in m_mf.state_dict().items():
                assert torch.equal(p, base_m_sd[k])
            c_mr.remove_wrappers()
            c_mf.remove_wrappers()

    print(f"  [PASS 6/7] End-to-end FastMoEWONM vs MoEWONM (out_in/in_out x pln + ckpt + undo): max|dW|={worst_moe_w:.2e} (< 1e-6)")

    # 7. Direct kernel parity check: Triton vs Pure-PyTorch (on CUDA+Triton) + nonfinite safety
    torch.manual_seed(707)
    d_out_k = torch.randn(23, 96, device=dev)
    a_k = torch.randn(23, 128, device=dev)
    cols_k = torch.tensor([0, 7, 19, 31, 63, 77, 127], dtype=torch.long, device=dev)
    g_pt = triton_sparse_gather_bwd_dw(d_out_k, a_k, cols=cols_k, use_triton=False)
    g_tr = triton_sparse_gather_bwd_dw(d_out_k, a_k, cols=cols_k, use_triton=True)
    kd_dw = float((g_pt - g_tr).abs().max().item())
    assert kd_dw < 1e-5, f"sparse_gather_bwd_dw Triton/PyTorch mismatch: {kd_dw}"

    # Verify NaN/Inf gradient guard never corrupts weight or delta
    w_t = torch.randn(96, 128, device=dev)
    w_before = w_t.clone()
    orig_t = w_t[:, cols_k].float().clone()
    delta_t = torch.zeros_like(orig_t)
    bad_g = g_pt.clone()
    bad_g[0, 0] = float("nan")
    c_flag = torch.zeros(1, dtype=torch.int32, device=dev)
    n2_slot = torch.zeros(1, dtype=torch.float32, device=dev)
    triton_wonm_sparse_sgd_scatter(w_t, cols_k, orig_t, delta_t, bad_g, 0.3, 0.75, c_flag, n2_slot, use_triton=True)
    assert torch.equal(w_t, w_before) and float(delta_t.abs().max().item()) == 0.0

    # Verify GeGLU tanh identity used in Triton kernel matches PyTorch nn.GELU(approximate='tanh')
    x_gelu = torch.linspace(-10.0, 10.0, 2001, device=dev)
    z_g = 0.7978845608028654 * (x_gelu + 0.044715 * x_gelu.pow(3))
    gelu_tr_math = 0.5 * x_gelu * (1.0 + (2.0 * torch.sigmoid(2.0 * z_g) - 1.0))
    gelu_ref = F.gelu(x_gelu, approximate="tanh")
    gelu_diff = float((gelu_tr_math - gelu_ref).abs().max().item())
    assert gelu_diff < 1e-6, f"Triton GeGLU tanh formula mismatch: {gelu_diff}"

    print(
        f"  [PASS 7/7] Kernel dispatch parity & guards: max|dG|={kd_dw:.2e}, "
        f"GeGLU_tanh_err={gelu_diff:.2e}, NaN-safe zero-write verified"
    )
    print(f"=== ALL 7 VERIFICATION CHECKS PASSED in {time.perf_counter() - t0:.2f}s ===\n")
    return 0


# ---------------------------------------------------------------------------
# Honest Single-Model Latency & VRAM Microbenchmark Harness (--bench)
# ---------------------------------------------------------------------------
def _reset_gpu_mem(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _measure_dense_vs_fast(
    n_layers: int,
    d_model: int,
    d_ff: int,
    seq_len: int,
    top_k: int,
    steps: int,
    iters: int,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    """
    Single-model-resident GPU benchmark:
      - Keeps `base_sd` strictly on CPU so ONLY ONE model copy resides in VRAM!
      - Reports `model_weights_mb`, `peak_vram_mb`, and `overhead_vram_mb`.
      - Compares:
          1. `dense_wonm` (v1 reference, full `W_down.requires_grad=True`)
          2. `fast_dense_wonm_exact` (`<1e-6` exact parity, fused Pass0+Step1 + Triton)
          3. `fast_dense_wonm_exact_nolossafter` (exact streaming without diagnostic Pass 4)
          4. `fast_dense_wonm_residual_bypass` (opt-in zero-body-backward straight-through)
    """
    RefDenseWONM, _RefMoEWONM, RefWONMConfig = _import_reference_wonm()
    vocab = 256

    torch.manual_seed(999)
    _reset_gpu_mem(device)
    model = SyntheticSwiGLULM(vocab=vocab, d_model=d_model, d_ff=d_ff, n_layers=n_layers).to(device=device, dtype=dtype)
    # Keep clean restore checkpoint strictly on CPU (prevents 3x VRAM inflation!)
    base_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model_weights_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    model_weights_mb = round(model_weights_bytes / 1e6, 2)

    bg_batches = [torch.randint(0, vocab, (2, seq_len), device=device) for _ in range(2)]
    examples = []
    for _ in range(iters + 1):
        x = torch.randint(0, vocab, (1, seq_len), device=device)
        y = x.clone()
        y[:, : seq_len // 2] = -100
        examples.append((x, y))

    ref_grad_bytes = n_layers * d_model * d_ff * model.model.layers[0].mlp.down_proj.weight.element_size()
    fast_grad_bytes = top_k * d_model * 4

    def _restore_model_from_cpu() -> None:
        with torch.no_grad():
            for k, t in model.state_dict().items():
                t.copy_(base_sd_cpu[k], non_blocking=False)
        for p in model.parameters():
            p.grad = None
            p.requires_grad_(False)
        _reset_gpu_mem(device)

    def _run_arm(make_ctrl: Callable[[], Any], grad_bytes: int) -> dict[str, Any]:
        _restore_model_from_cpu()
        ctrl = make_ctrl()
        ctrl.calibrate_background(bg_batches)
        # Warmup (includes Triton JIT compilation on first CUDA call)
        ctrl.learn_example(*examples[0])
        _reset_gpu_mem(device)
        t0 = time.perf_counter()
        last_info: dict[str, float] = {}
        for x, y in examples[1:]:
            last_info = ctrl.learn_example(x, y)
        if device.type == "cuda":
            torch.cuda.synchronize()
            peak_mb = round(torch.cuda.max_memory_allocated() / 1e6, 2)
        else:
            peak_mb = 0.0
        ms = round(1000.0 * (time.perf_counter() - t0) / max(1, iters), 2)
        if hasattr(ctrl, "remove_wrappers"):
            ctrl.remove_wrappers()
        del ctrl
        _reset_gpu_mem(device)
        return {
            "ms_per_fact": ms,
            "grad_buf_mb": round(grad_bytes / 1e6, 3),
            "peak_vram_mb": peak_mb,
            "overhead_vram_mb": round(max(0.0, peak_mb - model_weights_mb), 2) if device.type == "cuda" else 0.0,
            "last_loss_before": round(float(last_info.get("loss_before", float("nan"))), 4),
            "last_loss_after": round(float(last_info.get("loss_after", float("nan"))), 4)
            if math.isfinite(float(last_info.get("loss_after", float("nan"))))
            else None,
        }

    dense_res = _run_arm(
        lambda: RefDenseWONM(model, RefWONMConfig(top_k=top_k, steps_per_example=steps, stop_loss=0.0, alloc_policy="per_layer")),
        ref_grad_bytes,
    )
    fast_exact_res = _run_arm(
        lambda: FastDenseWONM(
            model,
            WONMConfig(
                top_k=top_k,
                steps_per_example=steps,
                stop_loss=0.0,
                alloc_policy="per_layer",
                backward_mode="exact",
                fuse_pass0_step1=True,
                compute_loss_after=True,
            ),
        ),
        fast_grad_bytes,
    )
    fast_stream_res = _run_arm(
        lambda: FastDenseWONM(
            model,
            WONMConfig(
                top_k=top_k,
                steps_per_example=steps,
                stop_loss=0.0,
                alloc_policy="per_layer",
                backward_mode="exact",
                fuse_pass0_step1=True,
                compute_loss_after=False,
            ),
        ),
        fast_grad_bytes,
    )
    fast_bypass_res = _run_arm(
        lambda: FastDenseWONM(
            model,
            WONMConfig(
                top_k=top_k,
                steps_per_example=steps,
                stop_loss=0.0,
                alloc_policy="per_layer",
                backward_mode="residual_bypass",
                compute_loss_after=False,
            ),
        ),
        fast_grad_bytes,
    )

    q4b_ref_mb = (36 * 2560 * 9728 * 2) / 1e6
    q4b_fast_mb = (256 * 2560 * 4) / 1e6
    return {
        "device": str(device),
        "dtype": str(dtype).replace("torch.", ""),
        "shape": {"n_layers": n_layers, "d_model": d_model, "d_ff": d_ff, "seq_len": seq_len, "top_k": top_k, "steps": steps},
        "iters": iters,
        "triton_available": triton_available(),
        "model_weights_mb": model_weights_mb,
        "dense_wonm": dense_res,
        "fast_dense_wonm": fast_exact_res,
        "fast_dense_wonm_stream": fast_stream_res,
        "fast_dense_wonm_residual_bypass": fast_bypass_res,
        "speedup_x": round(dense_res["ms_per_fact"] / max(1e-6, fast_exact_res["ms_per_fact"]), 2),
        "speedup_stream_x": round(dense_res["ms_per_fact"] / max(1e-6, fast_stream_res["ms_per_fact"]), 2),
        "speedup_residual_bypass_x": round(dense_res["ms_per_fact"] / max(1e-6, fast_bypass_res["ms_per_fact"]), 2),
        "grad_buf_reduction_x": round(ref_grad_bytes / max(1, fast_grad_bytes), 1),
        "qwen3_4b_projected_grad_mb": {
            "dense_wonm_bf16_mb": round(q4b_ref_mb, 2),
            "fast_dense_wonm_fp32_mb": round(q4b_fast_mb, 2),
            "reduction_x": round(q4b_ref_mb / q4b_fast_mb, 1),
        },
    }


def _measure_moe_vs_fast(
    n_layers: int,
    d_model: int,
    d_ff: int,
    num_experts: int,
    top_k_e: int,
    seq_len: int,
    top_k: int,
    steps: int,
    iters: int,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    _RefDenseWONM, RefMoEWONM, RefWONMConfig = _import_reference_wonm()
    vocab = 256
    torch.manual_seed(1001)
    _reset_gpu_mem(device)
    model = SyntheticMoELM(
        vocab=vocab,
        d_model=d_model,
        d_ff=d_ff,
        n_layers=n_layers,
        num_experts=num_experts,
        top_k_e=top_k_e,
        layout="out_in",
        act="silu",
    ).to(device=device, dtype=dtype)
    base_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model_weights_mb = round(sum(p.numel() * p.element_size() for p in model.parameters()) / 1e6, 2)

    bg_batches = [torch.randint(0, vocab, (2, seq_len), device=device) for _ in range(2)]
    examples = []
    for _ in range(iters + 1):
        x = torch.randint(0, vocab, (1, seq_len), device=device)
        y = x.clone()
        y[:, : seq_len // 2] = -100
        examples.append((x, y))

    def _restore() -> None:
        with torch.no_grad():
            for k, t in model.state_dict().items():
                t.copy_(base_sd_cpu[k], non_blocking=False)
        for p in model.parameters():
            p.grad = None
            p.requires_grad_(False)
        _reset_gpu_mem(device)

    def _run(make_ctrl: Callable[[], Any]) -> dict[str, Any]:
        _restore()
        ctrl = make_ctrl()
        ctrl.calibrate_background(bg_batches)
        ctrl.learn_example(*examples[0])
        _reset_gpu_mem(device)
        t0 = time.perf_counter()
        for x, y in examples[1:]:
            ctrl.learn_example(x, y)
        if device.type == "cuda":
            torch.cuda.synchronize()
            peak_mb = round(torch.cuda.max_memory_allocated() / 1e6, 2)
        else:
            peak_mb = 0.0
        ms = round(1000.0 * (time.perf_counter() - t0) / max(1, iters), 2)
        ctrl.remove_wrappers()
        del ctrl
        _reset_gpu_mem(device)
        return {
            "ms_per_fact": ms,
            "peak_vram_mb": peak_mb,
            "overhead_vram_mb": round(max(0.0, peak_mb - model_weights_mb), 2) if device.type == "cuda" else 0.0,
        }

    ref_res = _run(lambda: RefMoEWONM(model, RefWONMConfig(top_k=top_k, steps_per_example=steps, stop_loss=0.0, alloc_policy="global")))
    fast_res = _run(lambda: FastMoEWONM(model, WONMConfig(top_k=top_k, steps_per_example=steps, stop_loss=0.0, alloc_policy="global", fuse_pass0_step1=True)))
    return {
        "shape": {
            "n_layers": n_layers,
            "d_model": d_model,
            "d_ff": d_ff,
            "num_experts": num_experts,
            "top_k_e": top_k_e,
            "seq_len": seq_len,
            "top_k": top_k,
            "steps": steps,
        },
        "model_weights_mb": model_weights_mb,
        "moe_wonm_ref": ref_res,
        "fast_moe_wonm": fast_res,
        "speedup_x": round(ref_res["ms_per_fact"] / max(1e-6, fast_res["ms_per_fact"]), 2),
    }


def run_benchmark(args: argparse.Namespace) -> int:
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    dtype = torch.bfloat16 if (args.dtype == "bf16" or (args.dtype == "auto" and device.type == "cuda")) else torch.float32

    res = _measure_dense_vs_fast(
        n_layers=args.n_layers,
        d_model=args.d_model,
        d_ff=args.d_ff,
        seq_len=args.seq_len,
        top_k=args.top_k,
        steps=args.steps,
        iters=args.iters,
        device=device,
        dtype=dtype,
    )
    print("=== WONM v2 Pillar 2 Microbenchmark: Single-Model VRAM & Roofline ===")
    print(
        f"Config: device={res['device']} ({res['dtype']}, triton={res['triton_available']}), "
        f"L={args.n_layers}, d_model={args.d_model}, d_ff={args.d_ff}, T={args.seq_len}, "
        f"k={args.top_k}, steps={args.steps}, iters={args.iters}, weights={res['model_weights_mb']:.2f} MB"
    )
    print(f"{'Controller':<30} | {'ms / fact':>9} | {'Speedup':>7} | {'Grad MB':>9} | {'Peak MB':>9} | {'Ovh MB':>8}")
    print("-" * 86)
    base_ms = max(1e-6, res["dense_wonm"]["ms_per_fact"])
    for label, key in (
        ("DenseWONM (v1 ref)", "dense_wonm"),
        ("FastDenseWONM (exact)", "fast_dense_wonm"),
        ("FastDenseWONM (exact stream)", "fast_dense_wonm_stream"),
        ("FastDenseWONM (res-bypass*)", "fast_dense_wonm_residual_bypass"),
    ):
        row = res[key]
        sp = base_ms / max(1e-6, row["ms_per_fact"])
        print(
            f"{label:<30} | {row['ms_per_fact']:>9.2f} | {sp:>6.2f}x | "
            f"{row['grad_buf_mb']:>9.3f} | {row['peak_vram_mb']:>9.2f} | {row['overhead_vram_mb']:>8.2f}"
        )
    print("-" * 86)
    print("* res-bypass = opt-in frozen-key straight-through residual mode (skips body d_x backward).")

    if args.bench_moe:
        moe_res = _measure_moe_vs_fast(
            n_layers=args.moe_layers,
            d_model=args.moe_d_model,
            d_ff=args.moe_d_ff,
            num_experts=args.moe_experts,
            top_k_e=args.moe_top_k_e,
            seq_len=args.seq_len,
            top_k=args.top_k,
            steps=args.steps,
            iters=args.iters,
            device=device,
            dtype=dtype,
        )
        res["moe_bench"] = moe_res
        print(
            f"\n=== 3D MoE Microbenchmark (L={args.moe_layers}, E={args.moe_experts}, "
            f"d={args.moe_d_model}, d_ff={args.moe_d_ff}, topK_e={args.moe_top_k_e}) ==="
        )
        mr, mf = moe_res["moe_wonm_ref"], moe_res["fast_moe_wonm"]
        print(f"MoEWONM (v1 ref)   : {mr['ms_per_fact']:>8.2f} ms/fact | peak={mr['peak_vram_mb']:.2f} MB | ovh={mr['overhead_vram_mb']:.2f} MB")
        print(f"FastMoEWONM (v2)   : {mf['ms_per_fact']:>8.2f} ms/fact | peak={mf['peak_vram_mb']:.2f} MB | ovh={mf['overhead_vram_mb']:.2f} MB | speedup={moe_res['speedup_x']:.2f}x")

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w") as fp:
            json.dump(res, fp, indent=2)
        print(f"Saved microbenchmark JSON -> {out_p}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="WONM v2 Pillar 2 Fused Triton & Custom Autograd Kernels")
    ap.add_argument("--verify", action="store_true", help="Run all 7 exact parity (<1e-6) & MoE checks")
    ap.add_argument("--bench", action="store_true", help="Run single-model VRAM & roofline microbenchmark")
    ap.add_argument("--bench-moe", action="store_true", help="Include 3D MoE microbenchmark in --bench")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--dtype", default="auto", choices=["auto", "fp32", "bf16"])
    ap.add_argument("--n-layers", type=int, default=12)
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--d-ff", type=int, default=2048)
    ap.add_argument("--seq-len", type=int, default=32)
    ap.add_argument("--top-k", type=int, default=96)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--moe-layers", type=int, default=4)
    ap.add_argument("--moe-d-model", type=int, default=256)
    ap.add_argument("--moe-d-ff", type=int, default=256)
    ap.add_argument("--moe-experts", type=int, default=16)
    ap.add_argument("--moe-top-k-e", type=int, default=4)
    ap.add_argument("--out", default="", help="Optional JSON output path for --bench")
    args = ap.parse_args()

    if not args.verify and not args.bench:
        args.verify = True
        args.bench = True

    rc = 0
    if args.verify:
        rc = run_verification(device_str=args.device)
        if rc != 0:
            return rc
    if args.bench:
        rc = run_benchmark(args)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
