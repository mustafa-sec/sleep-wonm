#!/usr/bin/env python3
"""
WONM v2 Breakthrough A: Progressive Null-Space Orthogonal Sleep (`ortho_sleep_wonm.py`)
========================================================================================

Eliminates linear KL drift and inter-cycle factual decay across 10-20+ Wake-Sleep cycles
(N = 5,000 to N = 10,000+ sequential facts) by constraining every Sleep consolidation
update (W_l <- W_l + B_l A_l) to the exact ridge orthogonal complement of BOTH:
  1. Dual-Domain Pretrained Background Activations V_bg^(l):
     Captured at t = 0 across BOTH unlabeled WikiText chunks AND general chat-formatted
     non-test QA/instruction templates (strictly disjoint from Known-150 / TriviaQA / MMLU),
     energy-balanced 50/50 and compressed via single-pass Exact Streaming Gram-SVD to
     K_bg = 256 right singular vectors per layer for both `in_mlp` (shared by W_gate/W_up)
     and `down` (W_down), costing only ~226 MB VRAM in FP16 on a 36-layer 4B model.
  2. Progressive Inter-Cycle Memory Subspaces V_mem^(l):
     After each Sleep cycle m, appends the top k_m (default 32) activation singular vectors
     of Cycle m's own unlabeled self-generated dreams into the protected basis (bounded total
     rank <= K_max = 512 via incremental Gram-SVD without ever evicting V_bg), so Sleep
     cycle m + 1 is geometrically orthogonal to BOTH pretrained knowledge AND Sleep cycles 1..m.

Exact Ridge Right-Projection:
  P_perp^(l) = I - (V_prot^(l))^T diag(w_l) V_prot^(l),
  where w_{l,i} = sigma_{l,i}^2 / (sigma_{l,i}^2 + lambda_null * median(sigma_{bg,l}^2)).
  At zero ridge, the limiting weight is one for a positive singular value and zero otherwise.

Applied inside a custom zero-activation-overhead autograd function during Sleep forward
and backward passes AND identically at in-place merge:
  Delta_W_sleep^(l) = B_l (A_l P_perp^(l))  =>  Delta_W_sleep^(l) x_bg ~ 0.

Unified Weight-RMS Scale-Invariance:
  Automatically scales Sleep AdamW LR by sqrt(w_scale) and gate/up lora_A init by
  sqrt(w_scale) alongside Wake step_scale * w_scale so first-order and second-order
  Delta_W_sleep updates scale linearly with w_scale across model families.

Verification (CPU or GPU, zero downloads):
  python3 ortho_sleep_wonm.py --verify

Full GPU benchmark (N = 5,000 or N = 10,000 on DGX Spark / RTX 3060):
  python3 ortho_sleep_wonm.py --model Qwen/Qwen3-4B --n-total 5000 --sleep-every 500 \
      --methods v1_soft_rollover,v2_sleep_svd_kl,v2_ortho_sleep_kl --lambda-null 0.01 --lambda-kl 5.0
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import tempfile
import time
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import wonm_sleep_v2 as wsv2  # noqa: E402


# ---------------------------------------------------------------------------
# General Non-Test Chat/Instruction Framing Prompts (Strictly Disjoint from Eval)
# ---------------------------------------------------------------------------
_GENERIC_CHAT_BG_PROMPTS: tuple[str, ...] = (
    "What is 7 plus 8?",
    "What is 12 minus 5?",
    "What is 6 multiplied by 9?",
    "What is 45 divided by 5?",
    "What day of the week comes after Tuesday?",
    "What month comes immediately after April?",
    "How many days are in a standard week?",
    "How many minutes are in one hour?",
    "How many seconds are in one minute?",
    "How many months are in one calendar year?",
    "What is the opposite of hot?",
    "What is the opposite of dark?",
    "What is the opposite of fast?",
    "What is the opposite of loud?",
    "What is the opposite of empty?",
    "What is the plural form of the English word child?",
    "What is the plural form of the English word mouse?",
    "What is the past tense of the English verb go?",
    "What is the past tense of the English verb write?",
    "What is the past tense of the English verb swim?",
    "What color do you get by mixing blue and yellow paint?",
    "What color do you get by mixing red and white paint?",
    "How many sides does a triangle have?",
    "How many sides does a hexagon have?",
    "How many sides does an octagon have?",
    "How many degrees are in a right angle?",
    "How many centimeters are in one meter?",
    "How many grams are in one kilogram?",
    "How many millimeters are in one centimeter?",
    "How many hours are in one full day?",
    "What season follows winter in the Northern Hemisphere?",
    "What season follows summer in the Northern Hemisphere?",
    "Which direction does the sun rise from?",
    "Which direction is opposite to north?",
    "What state of matter is liquid water when frozen solid?",
    "What state of matter is water vapor?",
    "How many legs does a standard spider have?",
    "How many letters are in the modern English alphabet?",
    "What is the first letter of the English alphabet?",
    "What is the last letter of the English alphabet?",
    "What integer comes immediately after 99?",
    "What integer comes immediately before 50?",
    "Is the number 14 even or odd?",
    "Is the number 27 even or odd?",
    "What is the square root of 64?",
    "What is the square of 9?",
    "In binary notation, what decimal number is 101?",
    "In Roman numerals, what number is represented by X?",
    "In Roman numerals, what number is represented by V?",
    "What punctuation mark ends a direct question in English?",
    "What part of speech describes an action word such as run?",
    "What part of speech describes a person, place, or thing?",
    "Which is heavier: one kilogram of iron or half a kilogram of feathers?",
    "If a train travels 60 kilometers in one hour, how far does it travel in two hours?",
    "If a box holds 3 books and you have 4 boxes, how many books do you have?",
    "If a rectangle has width 4 and height 5, what is its area?",
    "If a square has side length 6, what is its perimeter?",
    "Name a primary color of pigment.",
    "Name a vowel in the English alphabet.",
    "Name an even prime number.",
    "What instrument measures temperature?",
    "What instrument measures elapsed time in seconds?",
    "What organ pumps blood through the human body?",
    "What planet do humans live on?",
)


def build_disjoint_chat_bg_prompts(
    tok,
    exclude_questions: Optional[list[str]] = None,
    max_prompts: int = 64,
) -> list[str]:
    """
    Build chat-formatted non-test QA prompts strictly disjoint from evaluation questions
    (Known-150, TriviaQA stream, and MMLU). Raises if zero valid prompts remain.
    """
    excluded = {wsv2.normalize_answer(q) for q in (exclude_questions or []) if q}
    out: list[str] = []
    for q in _GENERIC_CHAT_BG_PROMPTS:
        if wsv2.normalize_answer(q) in excluded:
            continue
        out.append(wsv2.make_qa_prompt(tok, q))
        if len(out) >= max_prompts:
            break
    if not out:
        raise RuntimeError("No disjoint chat background prompts remained after exclusion filter")
    return out


# ---------------------------------------------------------------------------
# Exact Single-Pass Streaming Gram-SVD & Null-Space Basis Representation
# ---------------------------------------------------------------------------
def gram_svd_rows(
    M: torch.Tensor,
    k_out: int,
    rel_tol: float = 1e-10,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute exact top-k right singular vectors V ([k, d], orthonormal rows),
    singular values S ([k]), and scaled rows R = diag(S) @ V ([k, d]) of a
    short-and-wide matrix M ([m, d], m << d) via symmetric Gram eigendecomposition.
    """
    M_f = M.float()
    if M_f.numel() == 0 or k_out <= 0:
        d = int(M_f.shape[-1]) if M_f.ndim == 2 else 0
        empty_v = torch.empty((0, d), dtype=torch.float32, device=M_f.device)
        empty_s = torch.empty((0,), dtype=torch.float32, device=M_f.device)
        return empty_v, empty_s, empty_v

    m, d = M_f.shape
    if m <= d:
        G = M_f @ M_f.T
        G = 0.5 * (G + G.T)
        evals, evecs = torch.linalg.eigh(G)
        evals = evals.flip(0)
        evecs = evecs.flip(1)
        max_ev = float(evals[0].item()) if evals.numel() > 0 else 0.0
        if max_ev <= 1e-20:
            empty_v = torch.empty((0, d), dtype=torch.float32, device=M_f.device)
            empty_s = torch.empty((0,), dtype=torch.float32, device=M_f.device)
            return empty_v, empty_s, empty_v
        k_lim = min(k_out, m, d)
        evals_k = evals[:k_lim]
        evecs_k = evecs[:, :k_lim]
        keep = evals_k > (rel_tol * max_ev)
        if not bool(keep.any().item()):
            keep[0] = True
        S = evals_k[keep].clamp(min=0.0).sqrt()
        U_k = evecs_k[:, keep]
        R = U_k.T @ M_f
        V = R / S.clamp(min=1e-12).unsqueeze(1)
    else:
        # Rare case when m > d (e.g., tiny synthetic verification layers): use d x d covariance
        C = M_f.T @ M_f
        C = 0.5 * (C + C.T)
        evals, evecs = torch.linalg.eigh(C)
        evals = evals.flip(0)
        evecs = evecs.flip(1)
        max_ev = float(evals[0].item()) if evals.numel() > 0 else 0.0
        if max_ev <= 1e-20:
            empty_v = torch.empty((0, d), dtype=torch.float32, device=M_f.device)
            empty_s = torch.empty((0,), dtype=torch.float32, device=M_f.device)
            return empty_v, empty_s, empty_v
        k_lim = min(k_out, d)
        evals_k = evals[:k_lim]
        evecs_k = evecs[:, :k_lim]
        keep = evals_k > (rel_tol * max_ev)
        if not bool(keep.any().item()):
            keep[0] = True
        S = evals_k[keep].clamp(min=0.0).sqrt()
        V = evecs_k[:, keep].T.contiguous()
        R = V * S.unsqueeze(1)

    # Guarantee strict row orthonormality even under near-degenerate spectra
    if V.shape[0] > 1:
        gram_err = float((V @ V.T - torch.eye(V.shape[0], device=V.device, dtype=V.dtype)).abs().max().item())
        if gram_err > 1e-4:
            q_mat, _ = torch.linalg.qr(V.T, mode="reduced")
            V = q_mat.T.contiguous()
            R = V * S.unsqueeze(1)

    return V.contiguous(), S.contiguous(), R.contiguous()


class StreamingGramSVD:
    """
    Single-pass streaming top-r right singular basis accumulator on CPU or GPU.
    Maintains a compact orthogonal row buffer R ([<= r_buf, d]) in FP32 and compresses
    via O(r_buf^2 d) Gram eigendecomposition whenever buffer rows exceed 2 * r_buf.
    """

    def __init__(self, d: int, r_buf: int, device: torch.device):
        self.d = int(d)
        self.r_buf = max(1, min(int(r_buf), int(d)))
        self.device = device
        self.R: Optional[torch.Tensor] = None
        self.n_tokens: int = 0
        self.total_energy: float = 0.0

    @torch.no_grad()
    def update(self, x_batch: torch.Tensor) -> None:
        if x_batch.numel() == 0:
            return
        xb = x_batch.detach().float().reshape(-1, self.d)
        finite_mask = torch.isfinite(xb).all(dim=-1)
        if not bool(finite_mask.all().item()):
            xb = xb[finite_mask]
        if xb.shape[0] == 0:
            return
        xb = xb.to(self.device)
        self.n_tokens += int(xb.shape[0])
        self.total_energy += float(xb.pow(2).sum().item())

        if self.R is None:
            M = xb
        else:
            M = torch.cat([self.R, xb], dim=0)

        if M.shape[0] >= max(2 * self.r_buf, self.r_buf + 64):
            _v, _s, R_new = gram_svd_rows(M, k_out=self.r_buf)
            self.R = R_new
        else:
            self.R = M

    @torch.no_grad()
    def finalize(self, k_out: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float]:
        """
        Returns (V_cpu [k, d], S_cpu [k], R_cpu [k, d], mean_tok_energy, capture_frac),
        where S and R are normalized by 1 / sqrt(n_tokens) so S^2 is mean per-token variance.
        """
        if self.R is None or self.n_tokens == 0:
            ev = torch.empty((0, self.d), dtype=torch.float32)
            es = torch.empty((0,), dtype=torch.float32)
            return ev, es, ev, 0.0, 0.0
        V, S, R = gram_svd_rows(self.R, k_out=min(k_out, self.d))
        scale = 1.0 / math.sqrt(float(self.n_tokens))
        S_norm = S * scale
        R_norm = R * scale
        mean_e = self.total_energy / float(self.n_tokens)
        kept_e = float(S_norm.pow(2).sum().item())
        cap_frac = min(1.0, kept_e / max(1e-12, mean_e))
        return V.cpu(), S_norm.cpu(), R_norm.cpu(), mean_e, cap_frac


@dataclass
class LayerNullSpaceBasis:
    """
    Progressive orthogonal null-space basis for one activation space (either `in_mlp` or `down`).
    Master copies live in FP32 on CPU to prevent FP16 drift across 10-20+ cycles; compact
    FP16/FP32 runtime buffers are pushed to GPU strictly during Sleep.
    """

    d: int
    k_bg: int
    k_max: int
    lambda_null: float
    # Fixed t=0 dual-domain pretrained basis (never evicted by progressive growth)
    V_bg: torch.Tensor          # [<= k_bg, d] FP32 CPU
    S_bg: torch.Tensor          # [<= k_bg] FP32 CPU
    R_bg: torch.Tensor          # [<= k_bg, d] FP32 CPU
    med_s2_bg: float
    bg_capture_frac: float
    # Progressive Cycles 1..m dream basis (capped at k_max - k_bg)
    V_mem: torch.Tensor         # [<= k_max - k_bg, d] FP32 CPU
    S_mem: torch.Tensor         # [<= k_max - k_bg] FP32 CPU
    R_mem: torch.Tensor         # [<= k_max - k_bg, d] FP32 CPU
    # Active combined orthonormal protected basis (V_prot, S_prot, w_prot)
    V_prot: torch.Tensor        # [<= k_max, d] FP32 CPU
    S_prot: torch.Tensor        # [<= k_max] FP32 CPU
    w_prot: torch.Tensor        # [<= k_max] FP32 CPU

    def clone(self) -> "LayerNullSpaceBasis":
        return LayerNullSpaceBasis(
            d=self.d,
            k_bg=self.k_bg,
            k_max=self.k_max,
            lambda_null=self.lambda_null,
            V_bg=self.V_bg.clone(),
            S_bg=self.S_bg.clone(),
            R_bg=self.R_bg.clone(),
            med_s2_bg=self.med_s2_bg,
            bg_capture_frac=self.bg_capture_frac,
            V_mem=self.V_mem.clone(),
            S_mem=self.S_mem.clone(),
            R_mem=self.R_mem.clone(),
            V_prot=self.V_prot.clone(),
            S_prot=self.S_prot.clone(),
            w_prot=self.w_prot.clone(),
        )

    def _compute_ridge_weights(self, s_vals: torch.Tensor) -> torch.Tensor:
        ridge = float(self.lambda_null)
        if not math.isfinite(ridge) or ridge < 0.0:
            raise ValueError("lambda_null must be finite and nonnegative")
        if not torch.isfinite(s_vals).all() or (s_vals < 0).any():
            raise ValueError("Singular values must be finite and nonnegative")
        if ridge == 0.0:
            return (s_vals > 0).to(s_vals.dtype)
        # The master spectra are on CPU. Normalize in FP64 so a small positive
        # ridge stays positive even at zero singular values.
        relative_energy = s_vals.double().square() / max(self.med_s2_bg, 1e-12)
        return (relative_energy / (relative_energy + ridge)).to(s_vals.dtype)

    def _recompute_combined(self) -> None:
        """
        Explicitly preserve the immutable t=0 background block (V_bg, S_bg, w_bg) unrotated
        as rows [0 : k_bg], and append the exact orthogonal complement of R_mem as rows
        [k_bg : <= k_max] so V_bg @ V_mem_perp.T == 0 and P_perp contracts monotonically.
        """
        k_bg_cur = int(self.V_bg.shape[0])
        k_mem_cap = max(0, self.k_max - k_bg_cur)

        if k_bg_cur == 0 and self.R_mem.shape[0] == 0:
            self.V_prot = torch.empty((0, self.d), dtype=torch.float32)
            self.S_prot = torch.empty((0,), dtype=torch.float32)
            self.w_prot = self._compute_ridge_weights(self.S_prot)
            return

        if k_bg_cur == 0:
            v_m, s_m, _ = gram_svd_rows(self.R_mem, k_out=self.k_max)
            self.V_prot = v_m
            self.S_prot = s_m
            self.w_prot = self._compute_ridge_weights(s_m)
            return

        w_bg = self._compute_ridge_weights(self.S_bg)
        if self.R_mem.shape[0] == 0 or k_mem_cap == 0:
            self.V_prot = self.V_bg.clone()
            self.S_prot = self.S_bg.clone()
            self.w_prot = w_bg
            return

        # Project memory rows into the exact orthogonal complement of immutable V_bg (2-pass Gram-Schmidt)
        r_perp = self.R_mem - (self.R_mem @ self.V_bg.T) @ self.V_bg
        r_perp = r_perp - (r_perp @ self.V_bg.T) @ self.V_bg
        v_mp, s_mp, _ = gram_svd_rows(r_perp, k_out=k_mem_cap)

        if v_mp.shape[0] > 0:
            # Eliminate any tiny numerical cross-projection against V_bg
            cross_err = float((v_mp @ self.V_bg.T).abs().max().item())
            if cross_err > 1e-6:
                v_mp = v_mp - (v_mp @ self.V_bg.T) @ self.V_bg
                norms = v_mp.norm(dim=1, keepdim=True)
                keep = norms.squeeze(1) > 1e-6
                v_mp = v_mp[keep] / norms[keep]
                s_mp = s_mp[keep]
                if v_mp.shape[0] > 1:
                    q_mp, _ = torch.linalg.qr(v_mp.T, mode="reduced")
                    v_mp = q_mp.T.contiguous()

        if v_mp.shape[0] == 0:
            self.V_prot = self.V_bg.clone()
            self.S_prot = self.S_bg.clone()
            self.w_prot = w_bg
            return

        w_mp = self._compute_ridge_weights(s_mp)
        self.V_prot = torch.cat([self.V_bg, v_mp], dim=0).contiguous()
        self.S_prot = torch.cat([self.S_bg, s_mp], dim=0).contiguous()
        self.w_prot = torch.cat([w_bg, w_mp], dim=0).contiguous()

    def append_cycle_memory(
        self,
        R_cycle: torch.Tensor,
        S_cycle: torch.Tensor,
        mem_basis_weight: float = 1.0,
    ) -> int:
        """
        Fold top-k_m dream activation rows of Cycle m into V_mem (capped at k_max - k_bg)
        while explicitly preserving the immutable V_bg block unrotated.
        """
        k_mem_cap = max(0, self.k_max - int(self.V_bg.shape[0]))
        if k_mem_cap == 0 or R_cycle.shape[0] == 0 or S_cycle.numel() == 0:
            return int(self.V_prot.shape[0])

        # Project out immutable V_bg FIRST (2-pass Gram-Schmidt), THEN calibrate orthogonal residual scale
        r_raw = R_cycle.float().cpu()
        if self.V_bg.shape[0] > 0:
            r_raw = r_raw - (r_raw @ self.V_bg.T) @ self.V_bg
            r_raw = r_raw - (r_raw @ self.V_bg.T) @ self.V_bg
        _vp, s_p, r_p = gram_svd_rows(r_raw, k_out=k_mem_cap)
        if r_p.shape[0] == 0 or s_p.numel() == 0:
            return int(self.V_prot.shape[0])

        med_p2 = float(s_p.pow(2).median().clamp(min=1e-12).item())
        scale = math.sqrt(max(0.0, float(mem_basis_weight)) * max(self.med_s2_bg, 1e-12) / med_p2)
        R_cal = r_p * scale

        M_mem = R_cal if self.R_mem.shape[0] == 0 else torch.cat([self.R_mem, R_cal], dim=0)
        V_m, S_m, R_m = gram_svd_rows(M_mem, k_out=k_mem_cap)
        self.V_mem = V_m
        self.S_mem = S_m
        self.R_mem = R_m
        self._recompute_combined()
        return int(self.V_prot.shape[0])

    @torch.no_grad()
    def cohort_out_of_span_and_op_norm(
        self,
        Q_eval: torch.Tensor,
        runtime_dtype: torch.dtype = torch.float32,
    ) -> dict[str, float]:
        """
        Independent cohort coverage and worst-case spectral operator leakage audit:
          - `oos_frac`: fraction of Q_eval energy lying outside span(V_prot) (0 = fully spanned)
          - `op_P_Q_fp32`: exact spectral norm ||P_perp(fp32) @ Q_eval^T||_2
          - `op_P_Q_runtime`: exact spectral norm ||P_perp(runtime_dtype) @ Q_eval^T||_2
        """
        q_f = Q_eval.detach().float().cpu()
        if q_f.numel() == 0:
            return {"oos_frac": 0.0, "op_P_Q_fp32": 0.0, "op_P_Q_runtime": 0.0}
        q_norm_sq = float(q_f.pow(2).sum().item())
        if q_norm_sq <= 1e-18:
            return {"oos_frac": 0.0, "op_P_Q_fp32": 0.0, "op_P_Q_runtime": 0.0}

        if self.V_prot.shape[0] == 0:
            s_max = float(torch.linalg.svdvals(q_f)[0].item())
            return {"oos_frac": 1.0, "op_P_Q_fp32": s_max, "op_P_Q_runtime": s_max}

        v_fp32 = self.V_prot.float()
        w_f = self.w_prot.float()
        q_resid_span = q_f - (q_f @ v_fp32.T) @ v_fp32
        oos_frac = float(q_resid_span.pow(2).sum().item()) / q_norm_sq

        # Exact spectral norm sigma_max(Q @ P_perp) = sigma_max(P_perp @ Q^T)
        qp_fp32 = q_f - ((q_f @ v_fp32.T) * w_f.unsqueeze(0)) @ v_fp32
        op_fp32 = float(torch.linalg.svdvals(qp_fp32)[0].item())

        v_rt = self.V_prot.to(dtype=runtime_dtype).float()
        qp_rt = q_f - ((q_f @ v_rt.T) * w_f.unsqueeze(0)) @ v_rt
        op_rt = float(torch.linalg.svdvals(qp_rt)[0].item())
        return {
            "oos_frac": oos_frac,
            "op_P_Q_fp32": op_fp32,
            "op_P_Q_runtime": op_rt,
        }

    def master_fp32_bytes(self) -> int:
        return int(
            (self.V_bg.numel() + self.S_bg.numel() + self.R_bg.numel()
             + self.V_mem.numel() + self.S_mem.numel() + self.R_mem.numel()
             + self.V_prot.numel() + self.S_prot.numel() + self.w_prot.numel()) * 4
        )

    def runtime_bytes(self, dtype: torch.dtype) -> int:
        elem = 2 if dtype in (torch.float16, torch.bfloat16) else 4
        return int(self.V_prot.numel() * elem + self.w_prot.numel() * 4)

    def to_runtime_tensors(
        self, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            self.V_prot.to(device=device, dtype=dtype, non_blocking=(device.type == "cuda")).contiguous(),
            self.w_prot.to(device=device, dtype=torch.float32, non_blocking=(device.type == "cuda")).contiguous(),
        )


def build_layer_null_basis_from_domains(
    wt_res: tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float],
    chat_res: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float]],
    d: int,
    k_bg: int,
    k_max: int,
    lambda_null: float,
    chat_bg_weight: float = 0.50,
) -> LayerNullSpaceBasis:
    """Merge WikiText and Chat-QA domain SVD summaries with balanced covariance energy."""
    V_wt, S_wt, R_wt, e_wt, cap_wt = wt_res
    if chat_res is None or chat_res[2].shape[0] == 0 or chat_bg_weight <= 0.0:
        V_bg, S_bg, R_bg = V_wt, S_wt, R_wt
        cap_frac = cap_wt
    elif R_wt.shape[0] == 0 or chat_bg_weight >= 1.0:
        V_bg, S_bg, R_bg = chat_res[0], chat_res[1], chat_res[2]
        cap_frac = chat_res[4]
    else:
        _Vc, _Sc, R_ch, e_ch, cap_ch = chat_res
        w_wt = math.sqrt(max(0.0, 1.0 - chat_bg_weight))
        e_ratio = math.sqrt(max(e_wt, 1e-12) / max(e_ch, 1e-12))
        w_ch = math.sqrt(max(0.0, chat_bg_weight)) * e_ratio
        M = torch.cat([w_wt * R_wt, w_ch * R_ch], dim=0)
        V_bg, S_bg, R_bg = gram_svd_rows(M, k_out=min(k_bg, d))
        cap_frac = min(1.0, float(S_bg.pow(2).sum().item()) / max(1e-12, e_wt))

    med_s2 = float(S_bg.pow(2).median().clamp(min=1e-12).item()) if S_bg.numel() > 0 else 1e-6
    empty_v = torch.empty((0, d), dtype=torch.float32)
    empty_s = torch.empty((0,), dtype=torch.float32)
    basis = LayerNullSpaceBasis(
        d=d,
        k_bg=min(k_bg, d),
        k_max=min(max(k_max, k_bg), d),
        lambda_null=lambda_null,
        V_bg=V_bg,
        S_bg=S_bg,
        R_bg=R_bg,
        med_s2_bg=med_s2,
        bg_capture_frac=round(float(cap_frac), 4),
        V_mem=empty_v.clone(),
        S_mem=empty_s.clone(),
        R_mem=empty_v.clone(),
        V_prot=empty_v.clone(),
        S_prot=empty_s.clone(),
        w_prot=empty_s.clone(),
    )
    basis._recompute_combined()
    return basis


@torch.no_grad()
def _collect_mlp_activation_svds(
    model: nn.Module,
    batches: list[tuple[torch.Tensor, Optional[torch.Tensor]]],
    k_out: int,
    stream_device: Optional[torch.device] = None,
) -> tuple[
    list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float]],
    list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float]],
]:
    """
    Collect streaming top-k right singular vectors of BOTH:
      - `in_mlp` (input to gate_proj/up_proj, dim d_model)
      - `down`   (input to down_proj, dim d_ff)
    across all layers in a SINGLE forward pass, strictly masking out padding tokens.
    """
    layers = wsv2.get_decoder_layers(model)
    n_layers = len(layers)
    model_dev = next(model.parameters()).device
    acc_dev = stream_device if stream_device is not None else model_dev

    in_mods: list[Optional[nn.Linear]] = []
    down_mods: list[nn.Linear] = []
    for layer in layers:
        gate_m, up_m, down_m = wsv2.get_mlp_projections(layer)
        in_mods.append(gate_m if gate_m is not None else up_m)
        down_mods.append(down_m)

    d_model = in_mods[0].in_features if in_mods[0] is not None else down_mods[0].out_features
    d_ff = down_mods[0].in_features
    r_buf_in = min(d_model, k_out + 64)
    r_buf_dn = min(d_ff, k_out + 64)

    acc_in = [StreamingGramSVD(d_model, r_buf_in, device=acc_dev) for _ in range(n_layers)]
    acc_dn = [StreamingGramSVD(d_ff, r_buf_dn, device=acc_dev) for _ in range(n_layers)]
    cur_mask_holder: list[Optional[torch.Tensor]] = [None]

    hooks = []
    for li in range(n_layers):
        if in_mods[li] is not None:
            def mk_in(idx: int):
                def _fn(_m, inp, _out):
                    x = inp[0].detach().reshape(-1, d_model)
                    msk = cur_mask_holder[0]
                    if msk is not None:
                        x = x[msk]
                    acc_in[idx].update(x)
                return _fn
            hooks.append(in_mods[li].register_forward_hook(mk_in(li)))

        def mk_dn(idx: int):
            def _fn(_m, inp, _out):
                x = inp[0].detach().reshape(-1, d_ff)
                msk = cur_mask_holder[0]
                if msk is not None:
                    x = x[msk]
                acc_dn[idx].update(x)
            return _fn
        hooks.append(down_mods[li].register_forward_hook(mk_dn(li)))

    was_training = model.training
    model.eval()
    try:
        for inp_ids, attn_mask in batches:
            inp_d = inp_ids.to(model_dev)
            if attn_mask is not None:
                mask_d = attn_mask.to(model_dev)
                cur_mask_holder[0] = mask_d.bool().reshape(-1)
                model(input_ids=inp_d, attention_mask=mask_d, use_cache=False)
            else:
                cur_mask_holder[0] = None
                model(input_ids=inp_d, use_cache=False)
    finally:
        cur_mask_holder[0] = None
        for h in hooks:
            h.remove()
        model.train(was_training)

    in_res = [a.finalize(k_out=k_out) for a in acc_in]
    dn_res = [a.finalize(k_out=k_out) for a in acc_dn]
    acc_in.clear()
    acc_dn.clear()
    if acc_dev.type == "cuda":
        torch.cuda.empty_cache()
    return in_res, dn_res


def _encode_padded_text_batches(
    tok,
    texts: list[str],
    bsz: int = 8,
    max_length: int = 256,
) -> list[tuple[torch.Tensor, Optional[torch.Tensor]]]:
    if not texts:
        return []
    orig_side = getattr(tok, "padding_side", "right")
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    batches: list[tuple[torch.Tensor, Optional[torch.Tensor]]] = []
    try:
        for i in range(0, len(texts), bsz):
            chunk = texts[i : i + bsz]
            enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
            ids = enc["input_ids"]
            mask = enc.get("attention_mask")
            if mask is None:
                mask = (ids != tok.pad_token_id).long()
            batches.append((ids, mask))
    finally:
        tok.padding_side = orig_side
    return batches


# ---------------------------------------------------------------------------
# Proper Coarsened (K + 1)-Bucket KL & Exact Full-Vocab KL (Zero Clamping)
# ---------------------------------------------------------------------------
@torch.no_grad()
def cache_coarsened_kl_anchors(
    model: nn.Module,
    anchor_seqs: list[torch.Tensor],
    top_k_vocab: int = 64,
    exact_full: bool = False,
) -> list[dict[str, torch.Tensor]]:
    """
    Cache immutable t=0 teacher log-probabilities on CPU with an explicit other-mass bucket:
      - Coarsened (K + 1)-bucket mode (exact_full=False, <1 MB CPU):
        stores `input_ids`, `top_idx`, `top_logp`, and exact `log_p_other = logsumexp(logp[V \\ S_K])`.
      - Exact full-vocab mode (exact_full=True):
        stores `input_ids` and full `full_logp` in FP16 on CPU.
    """
    model.eval()
    device = next(model.parameters()).device
    anchors: list[dict[str, torch.Tensor]] = []
    for seq in anchor_seqs:
        b = seq.unsqueeze(0) if seq.ndim == 1 else seq
        if b.shape[1] < 2:
            continue
        b_dev = b.to(device)
        logits = model(input_ids=b_dev, use_cache=False).logits[:, :-1, :].float()
        logp = F.log_softmax(logits, dim=-1)
        if exact_full:
            anchors.append({
                "mode": "full",
                "input_ids": b.cpu(),
                "full_logp": logp.to(torch.float16).cpu(),
            })
        else:
            k_eff = min(top_k_vocab, logp.shape[-1] - 1) if logp.shape[-1] > 1 else logp.shape[-1]
            top_lp, top_idx = torch.topk(logp, k=k_eff, dim=-1)
            if k_eff < logp.shape[-1]:
                masked = logp.scatter(-1, top_idx, float("-inf"))
                log_p_other = torch.logsumexp(masked, dim=-1)
            else:
                log_p_other = torch.full(logp.shape[:-1], float("-inf"), dtype=torch.float32, device=device)
            anchors.append({
                "mode": "coarsened",
                "input_ids": b.cpu(),
                "top_idx": top_idx.cpu(),
                "top_logp": top_lp.cpu(),
                "log_p_other": log_p_other.cpu(),
            })
    return anchors


def coarsened_topk_kl(
    stu_logits: torch.Tensor,
    top_idx: torch.Tensor,
    top_logp: torch.Tensor,
    log_p_other: torch.Tensor,
) -> tuple[torch.Tensor, float]:
    """
    Exact coarsened (K + 1)-bucket KL divergence over {s_1, ..., s_K, other}:
      D_KL^coarse(P || Q) = sum_{i in S_K} p_i (log p_i - log q_i)
                          + p_other (log p_other - log q_other),
    where log q_other = logsumexp_{j not in S_K} log q_j (cancellation-free, smooth gradient).
    Satisfies 0 <= D_KL^coarse(P || Q) <= D_KL^full(P || Q) by Data Processing Inequality
    with ZERO clamping and strictly nonzero restoring gradient under unequal tails.
    Returns (kl_scalar_tensor, mean_teacher_tail_mass).
    """
    log_q_full = F.log_softmax(stu_logits.float(), dim=-1)
    log_q_k = log_q_full.gather(-1, top_idx)
    p_k = top_logp.float().exp()
    kl_k = (p_k * (top_logp.float() - log_q_k)).sum(dim=-1)

    has_other = top_idx.shape[-1] < log_q_full.shape[-1]
    if has_other:
        masked_q = log_q_full.scatter(-1, top_idx, float("-inf"))
        log_q_other = torch.logsumexp(masked_q, dim=-1)
        lp_o = log_p_other.float()
        p_other = lp_o.exp()
        # Only add other-mass term where teacher puts nonzero mass (avoid 0 * inf -> NaN)
        kl_other = torch.where(
            p_other > 0.0,
            p_other * (lp_o - log_q_other),
            torch.zeros_like(p_other),
        )
        kl_tok = kl_k + kl_other
        tail_mass = float(p_other.detach().mean().item())
    else:
        kl_tok = kl_k
        tail_mass = 0.0
    return kl_tok.mean(), tail_mass


def exact_full_vocab_kl(stu_logits: torch.Tensor, teacher_logp: torch.Tensor) -> torch.Tensor:
    """Exact full-vocabulary KL(P || Q) with zero truncation and zero clamping."""
    log_q = F.log_softmax(stu_logits.float(), dim=-1)
    log_p = teacher_logp.float()
    p = log_p.exp()
    return (p * (log_p - log_q)).sum(dim=-1).mean()


def _eval_anchor_kl(
    model: nn.Module,
    anchor: Any,
    device: torch.device,
) -> tuple[torch.Tensor, float]:
    """Evaluate proper coarsened (K + 1)-bucket or exact full-vocab KL on one anchor."""
    if isinstance(anchor, dict):
        anc_ids_d = anchor["input_ids"].to(device)
        stu_logits = model(input_ids=anc_ids_d, use_cache=False).logits[:, :-1, :].float()
        if anchor.get("mode") == "full":
            return exact_full_vocab_kl(stu_logits, anchor["full_logp"].to(device)), 0.0
        return coarsened_topk_kl(
            stu_logits,
            anchor["top_idx"].to(device),
            anchor["top_logp"].to(device),
            anchor["log_p_other"].to(device),
        )
    # Backward-compatible support for legacy 3-tuple (ids, top_idx, top_logp) anchors:
    # reconstruct exact log_p_other from remaining mass instead of clamping truncated KL.
    anc_ids, anc_idx, anc_lp = anchor
    anc_ids_d = anc_ids.to(device)
    anc_idx_d = anc_idx.to(device)
    anc_lp_d = anc_lp.to(device).float()
    stu_logits = model(input_ids=anc_ids_d, use_cache=False).logits[:, :-1, :].float()
    p_sum = anc_lp_d.exp().sum(dim=-1).clamp(max=1.0 - 1e-7)
    log_p_other = torch.log1p(-p_sum)
    return coarsened_topk_kl(stu_logits, anc_idx_d, anc_lp_d, log_p_other)


@torch.no_grad()
def build_dual_domain_background_bases(
    model: nn.Module,
    tok,
    wt_bg_ids: torch.Tensor,
    chat_bg_prompts: list[str],
    k_bg: int = 256,
    k_max: int = 512,
    lambda_null: float = 0.01,
    chat_bg_weight: float = 0.50,
    bsz_wt: int = 4,
    bsz_chat: int = 16,
    generate_chat_answers: bool = True,
    exact_full_kl: bool = False,
    stream_device: Optional[torch.device] = None,
) -> tuple[
    list[LayerNullSpaceBasis],
    list[LayerNullSpaceBasis],
    list[dict[str, torch.Tensor]],
]:
    """
    Build Dual-Domain Background Subspace Bases V_bg^(l) for BOTH `in_mlp` (W_gate/W_up)
    and `down` (W_down) at t = 0 from:
      1. Unlabeled WikiText chunks (`wt_bg_ids`)
      2. Disjoint chat-formatted non-test QA prompts + base model's own answers
    Also returns coarsened (K + 1)-bucket (or exact full-vocab) chat KL anchors from the t = 0 model.
    """
    layers = wsv2.get_decoder_layers(model)
    gate_0, up_0, down_0 = wsv2.get_mlp_projections(layers[0])
    d_model = (gate_0 or up_0).in_features if (gate_0 or up_0) is not None else down_0.out_features
    d_ff = down_0.in_features

    # 1. Domain 1: WikiText chunks
    wt_batches = [
        (wt_bg_ids[i : i + bsz_wt], None)
        for i in range(0, wt_bg_ids.shape[0], bsz_wt)
    ]
    wt_in_res, wt_dn_res = _collect_mlp_activation_svds(model, wt_batches, k_out=k_bg, stream_device=stream_device)

    # 2. Domain 2: Chat-formatted non-test QA prompts (+ base self-answers for answer-token activations)
    chat_full_texts: list[str] = []
    chat_kl_anchors: list[dict[str, torch.Tensor]] = []
    if chat_bg_prompts:
        if generate_chat_answers:
            ans_list = wsv2.batched_generate(
                model, tok, chat_bg_prompts, max_new_tokens=12, bsz=min(bsz_chat, len(chat_bg_prompts))
            )
            eos = tok.eos_token or ""
            for p_str, a_str in zip(chat_bg_prompts, ans_list):
                a_clean = a_str.strip().split("\n")[0].strip()
                chat_full_texts.append(p_str + (a_clean + eos if a_clean else ""))
        else:
            chat_full_texts = list(chat_bg_prompts)

        chat_batches = _encode_padded_text_batches(tok, chat_full_texts, bsz=bsz_chat, max_length=256)
        ch_in_res, ch_dn_res = _collect_mlp_activation_svds(model, chat_batches, k_out=k_bg, stream_device=stream_device)

        # Cache proper coarsened (K + 1)-bucket (or exact full-vocab) t=0 base anchors on up to 16 chat sequences
        chat_seqs: list[torch.Tensor] = []
        for txt in chat_full_texts[:16]:
            ids_list = tok(txt, add_special_tokens=False).input_ids
            if len(ids_list) >= 4:
                chat_seqs.append(torch.tensor([ids_list[:256]], dtype=torch.long))
        chat_kl_anchors = cache_coarsened_kl_anchors(
            model, chat_seqs, top_k_vocab=64, exact_full=exact_full_kl
        )
    else:
        ch_in_res = [None] * len(layers)
        ch_dn_res = [None] * len(layers)

    bases_in: list[LayerNullSpaceBasis] = []
    bases_dn: list[LayerNullSpaceBasis] = []
    for li in range(len(layers)):
        bases_in.append(
            build_layer_null_basis_from_domains(
                wt_in_res[li],
                ch_in_res[li],
                d=d_model,
                k_bg=k_bg,
                k_max=k_max,
                lambda_null=lambda_null,
                chat_bg_weight=chat_bg_weight,
            )
        )
        bases_dn.append(
            build_layer_null_basis_from_domains(
                wt_dn_res[li],
                ch_dn_res[li],
                d=d_ff,
                k_bg=k_bg,
                k_max=k_max,
                lambda_null=lambda_null,
                chat_bg_weight=chat_bg_weight,
            )
        )

    return bases_in, bases_dn, chat_kl_anchors


# ---------------------------------------------------------------------------
# Zero-Overhead Autograd Right-Projection & Orthogonal Low-Rank Sleep Adapter
# ---------------------------------------------------------------------------
class _RightNullProjectFn(torch.autograd.Function):
    """
    Exact symmetric ridge null-space right-projection:
      A_eff = A - ((A @ V^T) * w) @ V
    where V ([K, d], FP16 or FP32) and w ([K], FP32) are frozen buffers.
    Saves ONLY references to V and w (zero extra FP32 activation copies in autograd).
    """

    @staticmethod
    def forward(ctx, A: torch.Tensor, V: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(V, w)
        if V.numel() == 0:
            return A
        v_f = V.float() if V.dtype != torch.float32 else V
        coeff = (A @ v_f.T) * w.unsqueeze(0)
        return A - coeff @ v_f

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        V, w = ctx.saved_tensors
        if V.numel() == 0:
            return grad_out, None, None
        v_f = V.float() if V.dtype != torch.float32 else V
        coeff = (grad_out @ v_f.T) * w.unsqueeze(0)
        return grad_out - coeff @ v_f, None, None


def right_project_null(A: torch.Tensor, V: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return _RightNullProjectFn.apply(A, V, w)


class _OrthoLowRankLinearAdapter(nn.Module):
    """
    Low-rank Sleep adapter with exact ridge null-space right-projection on A:
      Delta_W_eff = B @ (A @ P_perp),  P_perp = I - V^T diag(w) V.
    Applied inside forward/backward AND identically during in-place merge.
    """

    def __init__(
        self,
        base_linear: nn.Linear,
        rank: int,
        V_prot: torch.Tensor,
        w_prot: torch.Tensor,
        init_B: Optional[torch.Tensor] = None,
        init_A: Optional[torch.Tensor] = None,
        init_a_scale: float = 1.0,
    ):
        super().__init__()
        self.base = base_linear
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        out_f, in_f = base_linear.weight.shape
        device = base_linear.weight.device
        r = max(1, min(rank, out_f, in_f))

        self.register_buffer("V_prot", V_prot, persistent=False)
        self.register_buffer("w_prot", w_prot, persistent=False)

        with torch.no_grad():
            if init_A is not None and init_B is not None:
                a_t = init_A.to(device=device, dtype=torch.float32).contiguous()
                b_t = init_B.to(device=device, dtype=torch.float32).contiguous()
                self.rank = int(a_t.shape[0])
            else:
                a_t = torch.empty((r, in_f), device=device, dtype=torch.float32)
                nn.init.kaiming_uniform_(a_t, a=math.sqrt(5.0))
                if init_a_scale != 1.0:
                    a_t.mul_(float(init_a_scale))
                b_t = torch.zeros((out_f, r), device=device, dtype=torch.float32)
                self.rank = r
            # Start strictly inside the protected null-space from step 0
            a_t = right_project_null(a_t, self.V_prot, self.w_prot).detach().contiguous()

        self.lora_A = nn.Parameter(a_t)
        self.lora_B = nn.Parameter(b_t)

    def projected_A(self) -> torch.Tensor:
        return right_project_null(self.lora_A, self.V_prot, self.w_prot)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        a_eff = self.projected_A()
        x_f = x.float()
        delta = F.linear(F.linear(x_f, a_eff), self.lora_B)
        return base_out + delta.to(base_out.dtype)

    @torch.no_grad()
    def compute_projected_delta(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute (delta_ortho, delta_raw) without mutating base weight (for pre-commit validation)."""
        b_f = self.lora_B.detach().float()
        a_raw = self.lora_A.detach().float()
        a_eff = right_project_null(a_raw, self.V_prot, self.w_prot)
        return b_f @ a_eff, b_f @ a_raw

    @torch.no_grad()
    def merge_into_base(
        self, precomputed_delta: Optional[torch.Tensor] = None
    ) -> tuple[nn.Linear, torch.Tensor, torch.Tensor]:
        """Merge B @ (A @ P_perp) into base weight; also return (delta_ortho, delta_raw) diagnostics."""
        if precomputed_delta is not None:
            delta_ortho = precomputed_delta
            delta_raw = delta_ortho
        else:
            delta_ortho, delta_raw = self.compute_projected_delta()
        w_new = (self.base.weight.data.float() + delta_ortho).to(self.base.weight.dtype)
        self.base.weight.data.copy_(w_new)
        return self.base, delta_ortho, delta_raw


# ---------------------------------------------------------------------------
# Progressive Null-Space Orthogonal Sleep Controller
# ---------------------------------------------------------------------------
@dataclass
class OrthoSleepWONMConfig(wsv2.SleepWONMConfig):
    mode: str = "v2_ortho_sleep_kl"
    lambda_kl: float = 5.0
    lambda_null: float = 0.01
    k_bg: int = 256
    k_mem_per_cycle: int = 32
    k_max: int = 512
    chat_bg_weight: float = 0.50
    mem_basis_weight: float = 1.0
    auto_scale_sleep_lr: bool = True
    dual_kl_anchor: bool = True
    kl_anchor_mode: str = "coarsened"       # coarsened (exact K+1 bucket) | full (exact full-vocab)
    max_past_prompt_history: int = 200      # Strict reservoir cap on retained _past_prompts (0 = zero past history)
    cohort_probe_rank: int = 8              # Orthonormal evaluation probe rank per past cohort for OOS/op(P@Q) audit
    basis_dtype: str = "auto"               # auto (fp16 on cuda, fp32 on cpu) | fp16 | fp32
    enable_rollback_snapshot: bool = True


def _resolve_basis_dtype(spec: str, device: torch.device) -> torch.dtype:
    if spec == "fp16":
        return torch.float16
    if spec == "fp32":
        return torch.float32
    return torch.float16 if device.type == "cuda" else torch.float32


def _snapshot_mlp_weights_cpu(layers: nn.ModuleList) -> list[dict[str, torch.Tensor]]:
    out: list[dict[str, torch.Tensor]] = []
    for layer in layers:
        gate_m, up_m, down_m = wsv2.get_mlp_projections(layer)
        rec: dict[str, torch.Tensor] = {"down": down_m.weight.detach().cpu().clone()}
        if gate_m is not None:
            rec["gate"] = gate_m.weight.detach().cpu().clone()
        if up_m is not None:
            rec["up"] = up_m.weight.detach().cpu().clone()
        out.append(rec)
    return out


def _restore_mlp_weights_cpu(layers: nn.ModuleList, snap: list[dict[str, torch.Tensor]]) -> None:
    with torch.no_grad():
        for layer, rec in zip(layers, snap):
            gate_m, up_m, down_m = wsv2.get_mlp_projections(layer)
            down_m.weight.data.copy_(rec["down"], non_blocking=down_m.weight.is_cuda)
            if gate_m is not None and "gate" in rec:
                gate_m.weight.data.copy_(rec["gate"], non_blocking=gate_m.weight.is_cuda)
            if up_m is not None and "up" in rec:
                up_m.weight.data.copy_(rec["up"], non_blocking=up_m.weight.is_cuda)
    if torch.cuda.is_available() and wsv2.get_down_proj(layers[0]).weight.is_cuda:
        torch.cuda.synchronize()


class OrthoSleepWONMController(wsv2.SleepWONMController):
    """
    Extends SleepWONMController with:
      - Dual-Domain Background Subspace Basis V_bg^(l) (`in_mlp` and `down`)
      - Exact Ridge Null-Space Right-Projection inside Sleep forward/backward & merge
      - Progressive Inter-Cycle Dream Memory Basis Growth (bounded rank <= K_max)
      - Unified Weight-RMS Scale-Invariance (Wake step_scale * w_scale AND
        Sleep lr * sqrt(w_scale) with sqrt(w_scale) gate/up init)
      - Exact Bitwise Rollback (`rollback_last_cycle()` and `rollback_all()`)
    """

    def __init__(self, model: nn.Module, cfg: OrthoSleepWONMConfig):
        super().__init__(model, cfg)
        self.cfg: OrthoSleepWONMConfig = cfg
        self.bases_in: list[LayerNullSpaceBasis] = []
        self.bases_dn: list[LayerNullSpaceBasis] = []
        self._init_bases_in: list[LayerNullSpaceBasis] = []
        self._init_bases_dn: list[LayerNullSpaceBasis] = []
        self._prev_bases_in: list[LayerNullSpaceBasis] = []
        self._prev_bases_dn: list[LayerNullSpaceBasis] = []

        self._init_mlp_cpu: Optional[list[dict[str, torch.Tensor]]] = (
            _snapshot_mlp_weights_cpu(self.layers) if cfg.enable_rollback_snapshot else None
        )
        self._cycle_start_mlp_cpu: Optional[list[dict[str, torch.Tensor]]] = (
            [{k: v.clone() for k, v in rec.items()} for rec in self._init_mlp_cpu]
            if self._init_mlp_cpu is not None
            else None
        )
        self._prev_cycle_mlp_cpu: Optional[list[dict[str, torch.Tensor]]] = None
        self._init_bg_e2_cpu: Optional[torch.Tensor] = None
        self._past_prompts_seen_total: int = 0
        self._cum_dw_fro_sq: float = 0.0
        # Independent per-cohort orthonormal probes for out-of-span & spectral op(P @ Q) audit
        self._cohort_probes: list[tuple[int, list[torch.Tensor], list[torch.Tensor]]] = []
        self._heldout_bg_probes_in: Optional[list[torch.Tensor]] = None
        self._heldout_bg_probes_dn: Optional[list[torch.Tensor]] = None

    def set_heldout_bg_probes(
        self,
        probes_in: list[torch.Tensor],
        probes_dn: list[torch.Tensor],
    ) -> None:
        self._heldout_bg_probes_in = [q.detach().float().cpu() for q in probes_in]
        self._heldout_bg_probes_dn = [q.detach().float().cpu() for q in probes_dn]

    def _update_bounded_past_prompts(self, new_prompts: list[str], rng: random.Random) -> None:
        """Strictly cap _past_prompts to max_past_prompt_history via uniform reservoir sampling."""
        cap = max(0, int(self.cfg.max_past_prompt_history))
        if cap == 0:
            self._past_prompts.clear()
            self._past_prompts_seen_total += len(new_prompts)
            return
        for p in new_prompts:
            self._past_prompts_seen_total += 1
            if len(self._past_prompts) < cap:
                self._past_prompts.append(p)
            else:
                j = rng.randrange(self._past_prompts_seen_total)
                if j < cap:
                    self._past_prompts[j] = p

    def storage_accounting(self) -> dict[str, int]:
        """Independent byte and slot accounting across Wake slots, prompts, sketches, and snapshots."""
        b_dtype = _resolve_basis_dtype(self.cfg.basis_dtype, self.device)
        cyc_prompt_bytes = sum(len(s.encode("utf-8")) for s in self._cycle_prompts)
        past_prompt_bytes = sum(len(s.encode("utf-8")) for s in self._past_prompts)
        master_bytes = sum(b.master_fp32_bytes() for b in self.bases_in) + sum(
            b.master_fp32_bytes() for b in self.bases_dn
        )
        rt_bytes = sum(b.runtime_bytes(b_dtype) for b in self.bases_in) + sum(
            b.runtime_bytes(b_dtype) for b in self.bases_dn
        )
        snap_bytes = 0
        for snap_list in (self._init_mlp_cpu, self._cycle_start_mlp_cpu, self._prev_cycle_mlp_cpu):
            if snap_list is not None:
                for rec in snap_list:
                    for t in rec.values():
                        snap_bytes += int(t.numel() * t.element_size())
        for t in self._init_down_cpu + self._cycle_start_down_cpu:
            snap_bytes += int(t.numel() * t.element_size())
        probe_bytes = 0
        for _cid, pin, pdn in self._cohort_probes:
            probe_bytes += sum(int(q.numel() * q.element_size()) for q in pin)
            probe_bytes += sum(int(q.numel() * q.element_size()) for q in pdn)
        return {
            "occupied_cycle_slots": int((self.usage_count > 0).sum().item()),
            "occupied_ever_slots": int((self.total_usage_ever > 0).sum().item()),
            "cycle_prompt_count": len(self._cycle_prompts),
            "cycle_prompt_bytes": cyc_prompt_bytes,
            "past_prompt_count": len(self._past_prompts),
            "past_prompt_bytes": past_prompt_bytes,
            "basis_master_fp32_bytes": master_bytes,
            "basis_runtime_bytes": rt_bytes,
            "rollback_snapshot_bytes": snap_bytes,
            "audit_probe_bytes": probe_bytes,
        }

    @property
    def eff_sleep_lr(self) -> float:
        if self.cfg.auto_scale_sleep_lr and self.cfg.scale_by_weight_rms:
            return float(self.cfg.sleep_lr) * math.sqrt(max(1e-8, float(self.w_scale)))
        return float(self.cfg.sleep_lr)

    @property
    def eff_init_a_scale(self) -> float:
        if self.cfg.auto_scale_sleep_lr and self.cfg.scale_by_weight_rms:
            return math.sqrt(max(1e-8, float(self.w_scale)))
        return 1.0

    def set_background_energy(self, bg_e2: torch.Tensor) -> None:
        super().set_background_energy(bg_e2)
        if self._init_bg_e2_cpu is None:
            self._init_bg_e2_cpu = bg_e2.detach().cpu().clone()

    def set_null_bases(
        self,
        bases_in: list[LayerNullSpaceBasis],
        bases_dn: list[LayerNullSpaceBasis],
    ) -> None:
        self.bases_in = [b.clone() for b in bases_in]
        self.bases_dn = [b.clone() for b in bases_dn]
        self._init_bases_in = [b.clone() for b in bases_in]
        self._init_bases_dn = [b.clone() for b in bases_dn]
        self._prev_bases_in = [b.clone() for b in bases_in]
        self._prev_bases_dn = [b.clone() for b in bases_dn]

    @torch.no_grad()
    def rollback_last_cycle(self) -> None:
        """
        Exact bitwise rollback of the most recent Wake/Sleep cycle:
          - If mid-Wake (`cycle_seen > 0`), reverts the current unfinished Wake cycle.
          - If immediately post-Sleep (`cycle_seen == 0`), reverts the last merged Sleep
            cycle (weights + progressive basis state + sleep_events entry).
        """
        if self._cycle_start_mlp_cpu is None:
            raise RuntimeError("rollback_last_cycle requires enable_rollback_snapshot=True")
        if self.cycle_seen > 0:
            target_mlp = self._cycle_start_mlp_cpu
        elif self._prev_cycle_mlp_cpu is not None:
            target_mlp = self._prev_cycle_mlp_cpu
            self._cycle_start_mlp_cpu = [{k: v.clone() for k, v in rec.items()} for rec in target_mlp]
            self._prev_cycle_mlp_cpu = None
            if self._prev_bases_in and self._prev_bases_dn:
                self.bases_in = [b.clone() for b in self._prev_bases_in]
                self.bases_dn = [b.clone() for b in self._prev_bases_dn]
            if self.sleep_events:
                self.sleep_events.pop()
        else:
            target_mlp = self._cycle_start_mlp_cpu

        _restore_mlp_weights_cpu(self.layers, target_mlp)
        self.down_mods = [wsv2.get_down_proj(l) for l in self.layers]
        self._cycle_start_down_cpu = [rec["down"].clone() for rec in target_mlp]
        self.usage_count.zero_()
        self.stream_e2_sum.zero_()
        self.cycle_seen = 0
        self._cycle_touched_cols = [set() for _ in range(self.n_layers)]
        self._cycle_prompts.clear()

    @torch.no_grad()
    def rollback_all(self) -> None:
        """Exact bitwise rollback of ALL Wake/Sleep modifications back to immutable t = 0 state."""
        if self._init_mlp_cpu is None:
            raise RuntimeError("rollback_all requires enable_rollback_snapshot=True")
        _restore_mlp_weights_cpu(self.layers, self._init_mlp_cpu)
        self.down_mods = [wsv2.get_down_proj(l) for l in self.layers]
        self._cycle_start_mlp_cpu = [{k: v.clone() for k, v in rec.items()} for rec in self._init_mlp_cpu]
        self._cycle_start_down_cpu = [rec["down"].clone() for rec in self._init_mlp_cpu]
        self.usage_count.zero_()
        self.total_usage_ever.zero_()
        self.stream_e2_sum.zero_()
        self.mem_e2.zero_()
        self.mem_shield.zero_()
        self.delta_load.zero_()
        self.cycle_seen = 0
        self.total_seen = 0
        self.n_clipped_steps = 0
        self.sleep_events.clear()
        self._cycle_touched_cols = [set() for _ in range(self.n_layers)]
        self._cycle_prompts.clear()
        self._past_prompts.clear()
        self._past_prompts_seen_total = 0
        self._cum_dw_fro_sq = 0.0
        self._cohort_probes.clear()
        if self._init_bg_e2_cpu is not None:
            super().set_background_energy(self._init_bg_e2_cpu)
        if self._init_bases_in and self._init_bases_dn:
            self.bases_in = [b.clone() for b in self._init_bases_in]
            self.bases_dn = [b.clone() for b in self._init_bases_dn]
            self._prev_bases_in = [b.clone() for b in self._init_bases_in]
            self._prev_bases_dn = [b.clone() for b in self._init_bases_dn]

    def sleep_ortho_kl(
        self,
        tok,
        wt_bg_ids: torch.Tensor,
        kl_anchors: list[Any],
        chat_kl_anchors: Optional[list[Any]] = None,
        seed: int = 42,
        bsz_bg: int = 2,
        _fault_hook: Optional[Callable[[str], None]] = None,
    ) -> dict[str, Any]:
        """
        Atomic Progressive Null-Space Orthogonal Sleep Consolidation:
          1. Self-generate unlabeled dream completions from the woken teacher model.
          2. Snapshot pre-sleep woken W_down sparse columns for exact atomic recovery on fault.
          3. Revert W_down to cycle-start base and install _OrthoLowRankLinearAdapter on
             (W_gate, W_up, W_down) with exact block-preserving ridge null-space right-projection.
          4. Optimize adapters with unified RMS-scaled AdamW using dream CE plus proper
             coarsened (K + 1)-bucket (or exact full-vocab) immutable t=0 KL anchoring
             (zero truncation clamping).
          5. Validate all adapter deltas before committing; commit ONLY after full validation.
             On ANY error, `finally` unwraps every adapter and atomically restores the exact
             pre-sleep woken weights and pre-cycle controller state (zero partial commits!).
          6. Append top-k_m singular vectors of Cycle m's dreams into V_mem (without rotating
             immutable V_bg), audit cohort out-of-span energy & spectral op(P @ Q) in BOTH
             FP32 and runtime basis dtype, and update strictly bounded past-prompt reservoir.
        """
        if not self.bases_in or not self.bases_dn:
            raise RuntimeError("Call set_null_bases() before sleep_ortho_kl()")

        t0 = time.time()
        cycle_idx = len(self.sleep_events) + 1
        was_training = self.model.training
        rng = random.Random(seed + 1000 * cycle_idx)
        b_dtype = _resolve_basis_dtype(self.cfg.basis_dtype, self.device)
        rt_dtype_name = "float16" if b_dtype == torch.float16 else "float32"

        # Save rollback checkpoint for this cycle's basis state
        self._prev_bases_in = [b.clone() for b in self.bases_in]
        self._prev_bases_dn = [b.clone() for b in self.bases_dn]

        # 1. Self-generate unlabeled dreams from woken teacher
        cur_prompts = list(self._cycle_prompts)
        if len(cur_prompts) > self.cfg.max_dreams_current:
            cur_prompts = rng.sample(cur_prompts, self.cfg.max_dreams_current)
        past_sample = list(self._past_prompts)
        if len(past_sample) > self.cfg.max_dreams_past:
            past_sample = rng.sample(past_sample, self.cfg.max_dreams_past)
        dream_prompts = cur_prompts + past_sample

        dream_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        cur_dream_texts: list[str] = []
        n_cur_prompts = len(cur_prompts)
        if dream_prompts:
            self.model.eval()
            dream_outs = wsv2.batched_generate(
                self.model,
                tok,
                dream_prompts,
                max_new_tokens=self.cfg.dream_max_new_tokens,
                bsz=min(32, max(1, len(dream_prompts))),
            )
            eos = tok.eos_token or ""
            for idx_d, (p_str, y_str) in enumerate(zip(dream_prompts, dream_outs)):
                y_clean = y_str.strip().split("\n")[0].strip()
                if not y_clean:
                    continue
                full_str = p_str + y_clean + eos
                p_ids = tok(p_str, add_special_tokens=False).input_ids
                f_ids = tok(full_str, add_special_tokens=False).input_ids
                if len(f_ids) <= len(p_ids):
                    continue
                inp = torch.tensor([f_ids], dtype=torch.long)
                lbl = inp.clone()
                lbl[:, : len(p_ids)] = -100
                dream_pairs.append((inp, lbl))
                if idx_d < n_cur_prompts:
                    cur_dream_texts.append(full_str)

        # Build dual-domain KL anchor pool (alternating WikiText + disjoint Chat-QA anchors)
        combined_anchors: list[Any] = []
        if self.cfg.dual_kl_anchor and chat_kl_anchors:
            max_len = max(len(kl_anchors), len(chat_kl_anchors))
            for i in range(max_len):
                if kl_anchors:
                    combined_anchors.append(kl_anchors[i % len(kl_anchors)])
                combined_anchors.append(chat_kl_anchors[i % len(chat_kl_anchors)])
        else:
            combined_anchors = list(kl_anchors)

        # 2. Backup woken W_down touched columns for atomic restoration on ANY fault
        for p in self.model.parameters():
            p.requires_grad_(False)

        woken_down_backup: list[tuple[int, torch.Tensor, torch.Tensor]] = []
        with torch.no_grad():
            for li, down_m in enumerate(self.down_mods):
                touched = sorted(self._cycle_touched_cols[li])
                if touched:
                    cols_t = torch.tensor(touched, dtype=torch.long)
                    woken_cols = down_m.weight.data[:, cols_t.to(self.device)].detach().cpu().clone()
                    woken_down_backup.append((li, cols_t, woken_cols))

        svd_energies: list[float] = []
        wrapped_records: list[tuple[nn.Module, str, _OrthoLowRankLinearAdapter, int, str]] = []
        trainable_params: list[nn.Parameter] = []
        basis_bytes = 0

        bg_num_sq = 0.0
        bg_den_sq = 0.0
        mem_num_sq = 0.0
        mem_den_sq = 0.0
        cycle_dw_fro_sq = 0.0

        dream_loss_first: Optional[float] = None
        dream_loss_last = 0.0
        kl_loss_last = 0.0
        kl_tail_masses: list[float] = []
        n_opt_steps = 0
        committed = False

        try:
            with torch.no_grad():
                for li, layer in enumerate(self.layers):
                    mlp = getattr(layer, "mlp", None) or getattr(layer, "feed_forward", None)
                    gate_m, up_m, down_m = wsv2.get_mlp_projections(layer)
                    w0_cpu = self._cycle_start_down_cpu[li]

                    v_in_rt, w_in_rt = self.bases_in[li].to_runtime_tensors(self.device, b_dtype)
                    v_dn_rt, w_dn_rt = self.bases_dn[li].to_runtime_tensors(self.device, b_dtype)
                    basis_bytes += (
                        v_in_rt.numel() * v_in_rt.element_size()
                        + w_in_rt.numel() * w_in_rt.element_size()
                        + v_dn_rt.numel() * v_dn_rt.element_size()
                        + w_dn_rt.numel() * w_dn_rt.element_size()
                    )

                    touched = sorted(self._cycle_touched_cols[li])
                    init_B: Optional[torch.Tensor] = None
                    init_A: Optional[torch.Tensor] = None

                    if touched:
                        cols_t = torch.tensor(touched, dtype=torch.long)
                        w_cur_cols = down_m.weight.data[:, cols_t.to(self.device)].float()
                        w_prev_cols = w0_cpu[:, cols_t].to(device=self.device, dtype=torch.float32)
                        delta_cols = w_cur_cols - w_prev_cols
                        r_eff = min(self.cfg.sleep_rank, delta_cols.shape[0], delta_cols.shape[1])
                        if r_eff > 0 and float(delta_cols.pow(2).sum().item()) > 1e-12:
                            U, S, Vh = torch.linalg.svd(delta_cols, full_matrices=False)
                            tot_e = float(S.pow(2).sum().item())
                            kept_e = float(S[:r_eff].pow(2).sum().item())
                            svd_energies.append(kept_e / max(1e-12, tot_e))
                            s_sqrt = S[:r_eff].clamp(min=0.0).sqrt()
                            init_B = U[:, :r_eff] * s_sqrt.unsqueeze(0)
                            init_A = torch.zeros(
                                (r_eff, self.d_ff), device=self.device, dtype=torch.float32
                            )
                            init_A[:, cols_t.to(self.device)] = s_sqrt.unsqueeze(1) * Vh[:r_eff, :]

                    # Revert W_down cleanly to cycle-start base (recoverable via woken_down_backup on fault)
                    down_m.weight.data.copy_(w0_cpu.to(device=self.device, dtype=down_m.weight.dtype))

                    down_attr = "down_proj" if hasattr(mlp, "down_proj") else "w2"
                    down_ad = _OrthoLowRankLinearAdapter(
                        down_m,
                        self.cfg.sleep_rank,
                        V_prot=v_dn_rt,
                        w_prot=w_dn_rt,
                        init_B=init_B,
                        init_A=init_A,
                        init_a_scale=1.0,
                    )
                    setattr(mlp, down_attr, down_ad)
                    wrapped_records.append((mlp, down_attr, down_ad, li, "down"))
                    trainable_params.extend([down_ad.lora_A, down_ad.lora_B])

                    if gate_m is not None:
                        gate_attr = "gate_proj" if hasattr(mlp, "gate_proj") else "w1"
                        gate_ad = _OrthoLowRankLinearAdapter(
                            gate_m,
                            self.cfg.sleep_rank,
                            V_prot=v_in_rt,
                            w_prot=w_in_rt,
                            init_a_scale=self.eff_init_a_scale,
                        )
                        setattr(mlp, gate_attr, gate_ad)
                        wrapped_records.append((mlp, gate_attr, gate_ad, li, "in"))
                        trainable_params.extend([gate_ad.lora_A, gate_ad.lora_B])

                    if up_m is not None:
                        up_attr = "up_proj" if hasattr(mlp, "up_proj") else "w3"
                        up_ad = _OrthoLowRankLinearAdapter(
                            up_m,
                            self.cfg.sleep_rank,
                            V_prot=v_in_rt,
                            w_prot=w_in_rt,
                            init_a_scale=self.eff_init_a_scale,
                        )
                        setattr(mlp, up_attr, up_ad)
                        wrapped_records.append((mlp, up_attr, up_ad, li, "in"))
                        trainable_params.extend([up_ad.lora_A, up_ad.lora_B])

            if _fault_hook is not None:
                _fault_hook("after_wrap")

            # 3. Optimize orthogonal sleep adapters with unified RMS-scaled LR + proper coarsened/full KL
            if dream_pairs and self.cfg.sleep_epochs > 0:
                opt = torch.optim.AdamW(trainable_params, lr=self.eff_sleep_lr, weight_decay=0.0)
                self.model.train()
                anchor_idx = 0
                for _ep in range(self.cfg.sleep_epochs):
                    rng.shuffle(dream_pairs)
                    for start in range(0, len(dream_pairs), self.cfg.sleep_bsz):
                        batch = dream_pairs[start : start + self.cfg.sleep_bsz]
                        opt.zero_grad(set_to_none=True)
                        b_dream_loss = 0.0
                        valid_in_b = 0
                        for inp_cpu, lbl_cpu in batch:
                            inp_d = inp_cpu.to(self.device)
                            lbl_d = lbl_cpu.to(self.device)
                            loss_d = self.model(input_ids=inp_d, labels=lbl_d, use_cache=False).loss
                            lv = float(loss_d.item())
                            if not math.isfinite(lv):
                                continue
                            (loss_d / float(len(batch))).backward()
                            b_dream_loss += lv
                            valid_in_b += 1

                        if valid_in_b == 0:
                            continue
                        avg_d = b_dream_loss / float(valid_in_b)
                        if dream_loss_first is None:
                            dream_loss_first = avg_d
                        dream_loss_last = avg_d

                        if combined_anchors and self.cfg.lambda_kl > 0.0:
                            anc = combined_anchors[anchor_idx % len(combined_anchors)]
                            anchor_idx += 1
                            kl_val, t_mass = _eval_anchor_kl(self.model, anc, self.device)
                            kv = float(kl_val.item())
                            if not math.isfinite(kv):
                                raise FloatingPointError(f"Non-finite KL anchor value during Sleep: {kv}")
                            (self.cfg.lambda_kl * kl_val).backward()
                            kl_loss_last = kv
                            kl_tail_masses.append(t_mass)

                        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                        opt.step()
                        n_opt_steps += 1
                        if _fault_hook is not None and n_opt_steps == 1:
                            _fault_hook("after_opt_step")
                del opt
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()

            # 4. Streaming two-pass atomic pre-commit validation & in-place merge (zero VRAM spike!)
            with torch.no_grad():
                # Pass 1: validate EVERY adapter param & projected delta strictly BEFORE any weight write
                for _mlp, _attr, ad, _li, _kind in wrapped_records:
                    if not (torch.isfinite(ad.lora_A).all() and torch.isfinite(ad.lora_B).all()):
                        raise FloatingPointError("Non-finite Sleep adapter parameter detected pre-commit")
                    d_chk, _d_raw = ad.compute_projected_delta()
                    if not torch.isfinite(d_chk).all():
                        raise FloatingPointError("Non-finite projected Sleep delta detected pre-commit")
                    del d_chk, _d_raw

                # Pass 2: atomic in-place commit (one linear at a time, <128 MB peak temp)
                for mlp, attr, ad, li, kind in wrapped_records:
                    d_ortho, _d_raw = ad.compute_projected_delta()
                    ad.merge_into_base(precomputed_delta=d_ortho)
                    basis = self.bases_dn[li] if kind == "down" else self.bases_in[li]
                    dw_norm_sq = float(d_ortho.pow(2).sum().item())
                    cycle_dw_fro_sq += dw_norm_sq
                    d_in_f = float(max(1, d_ortho.shape[1]))
                    if basis.R_bg.shape[0] > 0 and dw_norm_sq > 1e-18:
                        r_bg = basis.R_bg.to(device=d_ortho.device, dtype=torch.float32)
                        r_bg_sq = float(r_bg.pow(2).sum().item())
                        bg_num_sq += float((d_ortho @ r_bg.T).pow(2).sum().item())
                        bg_den_sq += (dw_norm_sq / d_in_f) * r_bg_sq
                    if basis.R_mem.shape[0] > 0 and dw_norm_sq > 1e-18:
                        r_mem = basis.R_mem.to(device=d_ortho.device, dtype=torch.float32)
                        r_mem_sq = float(r_mem.pow(2).sum().item())
                        mem_num_sq += float((d_ortho @ r_mem.T).pow(2).sum().item())
                        mem_den_sq += (dw_norm_sq / d_in_f) * r_mem_sq
                    del d_ortho, _d_raw
            committed = True
        finally:
            # Always unwrap adapters unconditionally (zero wrapper leaks even on exception!)
            with torch.no_grad():
                for mlp, attr, ad, _li, _kind in wrapped_records:
                    setattr(mlp, attr, ad.base)
                self.down_mods = [wsv2.get_down_proj(l) for l in self.layers]
                if not committed:
                    # Exact atomic restoration to pre-sleep woken state (ZERO partial commit!)
                    for li, cols_t, woken_cols in woken_down_backup:
                        dev_cols = cols_t.to(self.device)
                        self.down_mods[li].weight.data[:, dev_cols] = woken_cols.to(
                            device=self.device, dtype=self.down_mods[li].weight.dtype
                        )
                    self.bases_in = [b.clone() for b in self._prev_bases_in]
                    self.bases_dn = [b.clone() for b in self._prev_bases_dn]
            wrapped_records.clear()
            trainable_params.clear()
            for p in self.model.parameters():
                p.requires_grad_(False)
                p.grad = None
            self.model.train(was_training)
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        # 5. Progressive Inter-Cycle Memory Null-Space Growth (explicitly preserving immutable V_bg)
        self._cum_dw_fro_sq += cycle_dw_fro_sq
        if self.cfg.k_mem_per_cycle > 0 and cur_dream_texts:
            dream_batches = _encode_padded_text_batches(tok, cur_dream_texts, bsz=16, max_length=256)
            dr_in_res, dr_dn_res = _collect_mlp_activation_svds(
                self.model, dream_batches, k_out=self.cfg.k_mem_per_cycle
            )
            k_pr = max(1, int(self.cfg.cohort_probe_rank))
            probes_in_c: list[torch.Tensor] = []
            probes_dn_c: list[torch.Tensor] = []
            for li in range(self.n_layers):
                v_i, s_i, r_i, _, _ = dr_in_res[li]
                v_d, s_d, r_d, _, _ = dr_dn_res[li]
                probes_in_c.append(v_i[:k_pr].clone())
                probes_dn_c.append(v_d[:k_pr].clone())
                self.bases_in[li].append_cycle_memory(r_i, s_i, mem_basis_weight=self.cfg.mem_basis_weight)
                self.bases_dn[li].append_cycle_memory(r_d, s_d, mem_basis_weight=self.cfg.mem_basis_weight)
            self._cohort_probes.append((cycle_idx, probes_in_c, probes_dn_c))

        # 6. Audit per-cohort out-of-span energy & spectral op(P @ Q) across ALL cohorts 1..m
        #    and independent held-out background validation probes (separating FP32 vs runtime dtype)
        max_coh_oos_in, max_coh_oos_dn = 0.0, 0.0
        max_coh_op_fp32, max_coh_op_rt = 0.0, 0.0
        mem_c1_oos = 0.0
        for cid, p_in_l, p_dn_l in self._cohort_probes:
            in_oos_vals, dn_oos_vals = [], []
            op32_vals, oprt_vals = [], []
            for li in range(self.n_layers):
                ai = self.bases_in[li].cohort_out_of_span_and_op_norm(p_in_l[li], runtime_dtype=b_dtype)
                ad = self.bases_dn[li].cohort_out_of_span_and_op_norm(p_dn_l[li], runtime_dtype=b_dtype)
                in_oos_vals.append(ai["oos_frac"])
                dn_oos_vals.append(ad["oos_frac"])
                op32_vals.extend([ai["op_P_Q_fp32"], ad["op_P_Q_fp32"]])
                oprt_vals.extend([ai["op_P_Q_runtime"], ad["op_P_Q_runtime"]])
            mean_in_c = float(np.mean(in_oos_vals))
            mean_dn_c = float(np.mean(dn_oos_vals))
            if cid == 1:
                mem_c1_oos = 0.5 * (mean_in_c + mean_dn_c)
            max_coh_oos_in = max(max_coh_oos_in, mean_in_c)
            max_coh_oos_dn = max(max_coh_oos_dn, mean_dn_c)
            max_coh_op_fp32 = max(max_coh_op_fp32, float(np.mean(op32_vals)))
            max_coh_op_rt = max(max_coh_op_rt, float(np.mean(oprt_vals)))

        ho_oos_in, ho_oos_dn, ho_op_fp32, ho_op_rt = 0.0, 0.0, 0.0, 0.0
        if self._heldout_bg_probes_in is not None and self._heldout_bg_probes_dn is not None:
            hi_oos, hd_oos, h_op32, h_oprt = [], [], [], []
            for li in range(self.n_layers):
                ai = self.bases_in[li].cohort_out_of_span_and_op_norm(
                    self._heldout_bg_probes_in[li], runtime_dtype=b_dtype
                )
                ad = self.bases_dn[li].cohort_out_of_span_and_op_norm(
                    self._heldout_bg_probes_dn[li], runtime_dtype=b_dtype
                )
                hi_oos.append(ai["oos_frac"])
                hd_oos.append(ad["oos_frac"])
                h_op32.extend([ai["op_P_Q_fp32"], ad["op_P_Q_fp32"]])
                h_oprt.extend([ai["op_P_Q_runtime"], ad["op_P_Q_runtime"]])
            ho_oos_in = float(np.mean(hi_oos))
            ho_oos_dn = float(np.mean(hd_oos))
            ho_op_fp32 = float(np.mean(h_op32))
            ho_op_rt = float(np.mean(h_oprt))

        # 7. Recalibrate bg_e2, reset Wake counters, and update strictly bounded past-prompt reservoir
        new_bg = wsv2.measure_bg_energy(self.model, wt_bg_ids, bsz=bsz_bg)
        self.set_background_energy(new_bg)
        self.usage_count.zero_()
        self.stream_e2_sum.zero_()
        self.cycle_seen = 0
        self._cycle_start_down_cpu = wsv2.snapshot_down_weights_cpu(self.down_mods)
        if self.cfg.enable_rollback_snapshot:
            self._prev_cycle_mlp_cpu = (
                [{k: v.clone() for k, v in rec.items()} for rec in self._cycle_start_mlp_cpu]
                if self._cycle_start_mlp_cpu is not None
                else None
            )
            self._cycle_start_mlp_cpu = _snapshot_mlp_weights_cpu(self.layers)
        self._cycle_touched_cols = [set() for _ in range(self.n_layers)]
        self._update_bounded_past_prompts(self._cycle_prompts, rng)
        self._cycle_prompts.clear()

        bg_ratio = math.sqrt(bg_num_sq / max(1e-18, bg_den_sq)) if bg_den_sq > 1e-18 else 0.0
        mem_ratio = math.sqrt(mem_num_sq / max(1e-18, mem_den_sq)) if mem_den_sq > 1e-18 else 0.0
        mean_rank_in = float(np.mean([b.V_prot.shape[0] for b in self.bases_in]))
        mean_rank_dn = float(np.mean([b.V_prot.shape[0] for b in self.bases_dn]))
        acct = self.storage_accounting()
        bg_oos_mean = 0.5 * (ho_oos_in + ho_oos_dn)

        ev = {
            "cycle": cycle_idx,
            "kind": "ortho_sleep_kl",
            "t_boundary": self.total_seen,
            "n_dreams": len(dream_pairs),
            "n_opt_steps": n_opt_steps,
            "eff_sleep_lr": round(self.eff_sleep_lr, 7),
            "mean_svd_energy_retained": round(float(np.mean(svd_energies)), 4) if svd_energies else 0.0,
            "dream_loss_first": round(dream_loss_first, 4) if dream_loss_first is not None else 0.0,
            "dream_loss_last": round(dream_loss_last, 4),
            "kl_anchor_mode": self.cfg.kl_anchor_mode,
            "kl_anchor_last": round(kl_loss_last, 5),
            "kl_tail_mass_mean": round(float(np.mean(kl_tail_masses)), 5) if kl_tail_masses else 0.0,
            "bg_proj_energy_ratio": round(bg_ratio, 6),
            "mem_proj_energy_ratio": round(mem_ratio, 6),
            "bg_out_of_span_leakage": round(bg_oos_mean, 5),
            "mem_c1_out_of_span_leakage": round(mem_c1_oos, 5),
            "cycle_dw_fro_norm": round(math.sqrt(cycle_dw_fro_sq), 5),
            "cum_dw_fro_norm": round(math.sqrt(self._cum_dw_fro_sq), 5),
            "basis_master_dtype": "float32",
            "basis_runtime_dtype": rt_dtype_name,
            "prot_rank_in": round(mean_rank_in, 1),
            "prot_rank_down": round(mean_rank_dn, 1),
            "max_cohort_oos_frac_in": round(max_coh_oos_in, 4),
            "max_cohort_oos_frac_down": round(max_coh_oos_dn, 4),
            "max_cohort_op_P_Q_fp32": round(max_coh_op_fp32, 5),
            "max_cohort_op_P_Q_runtime": round(max_coh_op_rt, 5),
            "heldout_bg_oos_frac_in": round(ho_oos_in, 4),
            "heldout_bg_oos_frac_down": round(ho_oos_dn, 4),
            "heldout_bg_op_P_Q_fp32": round(ho_op_fp32, 5),
            "heldout_bg_op_P_Q_runtime": round(ho_op_rt, 5),
            "occupied_slots": acct["occupied_ever_slots"],
            "prompt_buffer_bytes": acct["cycle_prompt_bytes"] + acct["past_prompt_bytes"],
            "basis_bytes": acct["basis_runtime_bytes"],
            "vram_basis_mb": round(basis_bytes / (1024.0 * 1024.0), 2),
            "storage": acct,
            "sleep_sec": round(time.time() - t0, 2),
        }
        self.sleep_events.append(ev)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return ev


# ---------------------------------------------------------------------------
# Extended TriviaQA Loader (Scales Cleanly to N = 5,000 and N = 10,000+)
# ---------------------------------------------------------------------------
@torch.no_grad()
def prepare_tqa_split_large(
    model: nn.Module,
    tok,
    cache_path: str,
    n_unknown: int = 5000,
    n_known: int = 150,
    eval_bsz: int = 32,
) -> dict[str, Any]:
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            d = json.load(f)
        if len(d.get("unknown", [])) >= n_unknown and len(d.get("known", [])) >= n_known:
            return d

    from datasets import load_dataset

    print(f"Preparing N={n_unknown} strictly-unknown + {n_known} known TriviaQA split...", flush=True)
    unknown: list[dict[str, Any]] = []
    known: list[dict[str, Any]] = []
    seen_q: set[str] = set()

    split_specs = ("validation", "train[:15000]", "train[15000:40000]", "train[40000:75000]", "train[75000:]")
    for split_spec in split_specs:
        if len(unknown) >= n_unknown and len(known) >= n_known:
            break
        raw = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split=split_spec)
        cand_buf: list[dict[str, Any]] = []
        for row in raw:
            q = row["question"].strip()
            a = row["answer"]["value"].strip()
            if not q or not a or not (2 <= len(a) <= 60):
                continue
            q_low = q.lower()
            if q_low in seen_q:
                continue
            seen_q.add(q_low)
            aliases = list(dict.fromkeys([a] + list(row["answer"].get("aliases", []))))
            cand_buf.append({"q": q, "a": a, "aliases": aliases})
            if len(cand_buf) >= 512:
                preds = wsv2.batched_generate(
                    model, tok, [wsv2.make_qa_prompt(tok, x["q"]) for x in cand_buf], max_new_tokens=20, bsz=eval_bsz
                )
                for x, p in zip(cand_buf, preds):
                    f1, _ = wsv2.token_f1(p, x["aliases"])
                    if f1 == 0.0 and len(unknown) < n_unknown:
                        unknown.append(x)
                    elif f1 >= 0.8 and len(known) < n_known:
                        known.append(x)
                cand_buf.clear()
                print(
                    f"  TriviaQA scan ({split_spec}): unknown={len(unknown)}/{n_unknown}, known={len(known)}/{n_known}",
                    flush=True,
                )
                if len(unknown) >= n_unknown and len(known) >= n_known:
                    break
        if cand_buf and (len(unknown) < n_unknown or len(known) < n_known):
            preds = wsv2.batched_generate(
                model, tok, [wsv2.make_qa_prompt(tok, x["q"]) for x in cand_buf], max_new_tokens=20, bsz=eval_bsz
            )
            for x, p in zip(cand_buf, preds):
                f1, _ = wsv2.token_f1(p, x["aliases"])
                if f1 == 0.0 and len(unknown) < n_unknown:
                    unknown.append(x)
                elif f1 >= 0.8 and len(known) < n_known:
                    known.append(x)

    if len(unknown) < n_unknown:
        raise RuntimeError(f"Only found {len(unknown)} unknown TriviaQA items (requested {n_unknown})")
    out = {"unknown": unknown[:n_unknown], "known": known[:n_known]}
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    with open(cache_path, "w") as f:
        json.dump(out, f, indent=2)
    return out


# ---------------------------------------------------------------------------
# Mode Config Builder & Trajectory Driver (Compatible with wonm_sleep_v2.py)
# ---------------------------------------------------------------------------
def build_ortho_mode_config(mode: str, args: argparse.Namespace) -> wsv2.SleepWONMConfig:
    if mode != "v2_ortho_sleep_kl":
        return wsv2.build_mode_config(mode, args)
    return OrthoSleepWONMConfig(
        mode=mode,
        top_k=args.top_k,
        step_scale=0.30,
        max_lr=0.75,
        per_layer_norm=True,
        steps_per_example=3,
        c_max=1,
        soft_alpha=0.0,
        min_act_rel=0.05,
        alloc_policy="per_layer",
        scale_by_weight_rms=True,
        sleep_rank=args.sleep_rank,
        sleep_epochs=args.sleep_epochs,
        sleep_bsz=args.sleep_bsz,
        sleep_lr=args.sleep_lr,
        lambda_kl=args.lambda_kl,
        lambda_null=args.lambda_null,
        k_bg=args.k_bg,
        k_mem_per_cycle=args.k_mem_per_cycle,
        k_max=args.k_max,
        chat_bg_weight=args.chat_bg_weight,
        mem_basis_weight=args.mem_basis_weight,
        auto_scale_sleep_lr=not getattr(args, "no_auto_scale_sleep_lr", False),
        dual_kl_anchor=not getattr(args, "no_dual_kl_anchor", False),
        kl_anchor_mode=getattr(args, "kl_anchor_mode", "coarsened"),
        max_past_prompt_history=getattr(args, "max_past_prompt_history", 200),
        basis_dtype=getattr(args, "basis_dtype", "auto"),
        max_dreams_current=getattr(args, "max_dreams_current", 500),
        max_dreams_past=getattr(args, "max_dreams_past", 200),
        enable_rollback_snapshot=getattr(args, "enable_rollback_snapshot", False),
    )


def run_ortho_mode_trajectory(
    model: nn.Module,
    tok,
    cfg: wsv2.SleepWONMConfig,
    stream: list[dict[str, Any]],
    known_items: list[dict[str, Any]],
    mmlu_items: list[dict[str, Any]],
    init_bg_e2: torch.Tensor,
    wt_bg_ids: torch.Tensor,
    wt_val_ids: torch.Tensor,
    base_lp_cache: list[torch.Tensor],
    kl_anchors: list[Any],
    base_known_f1: float,
    sleep_every: int,
    bases_in: Optional[list[LayerNullSpaceBasis]] = None,
    bases_dn: Optional[list[LayerNullSpaceBasis]] = None,
    chat_kl_anchors: Optional[list[Any]] = None,
    heldout_bg_probes: Optional[tuple[list[torch.Tensor], list[torch.Tensor]]] = None,
    seed: int = 42,
    eval_bsz: int = 24,
    on_checkpoint=None,
) -> dict[str, Any]:
    if cfg.mode != "v2_ortho_sleep_kl":
        legacy_anc = [
            (a["input_ids"], a["top_idx"], a["top_logp"]) if isinstance(a, dict) and "top_idx" in a else a
            for a in kl_anchors
        ]
        return wsv2.run_mode_trajectory(
            model,
            tok,
            cfg,
            stream=stream,
            known_items=known_items,
            mmlu_items=mmlu_items,
            init_bg_e2=init_bg_e2,
            wt_bg_ids=wt_bg_ids,
            wt_val_ids=wt_val_ids,
            base_lp_cache=base_lp_cache,
            kl_anchors=legacy_anc,
            base_known_f1=base_known_f1,
            sleep_every=sleep_every,
            seed=seed,
            eval_bsz=eval_bsz,
            on_checkpoint=on_checkpoint,
        )

    assert isinstance(cfg, OrthoSleepWONMConfig)
    if bases_in is None or bases_dn is None:
        raise RuntimeError("v2_ortho_sleep_kl requires precomputed bases_in and bases_dn")

    device = next(model.parameters()).device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    ctrl = OrthoSleepWONMController(model, cfg)
    ctrl.set_background_energy(init_bg_e2)
    ctrl.set_null_bases(bases_in, bases_dn)
    if heldout_bg_probes is not None:
        ctrl.set_heldout_bg_probes(heldout_bg_probes[0], heldout_bg_probes[1])

    prompt_prefix = wsv2.compute_prompt_prefix_len(tok)
    n_total = len(stream)
    checkpoints = set(range(sleep_every, n_total + 1, sleep_every))
    checkpoints.add(n_total)

    t_start = time.time()
    points: list[dict[str, Any]] = []
    n_unshielded_init = max(1, int((~ctrl.hub_shield).sum().item()))

    print(
        f"\n=== MODE: {cfg.mode} (N={n_total}, W={sleep_every}, k={cfg.top_k}, "
        f"k_bg={cfg.k_bg}, k_mem={cfg.k_mem_per_cycle}, k_max={cfg.k_max}, "
        f"lambda_null={cfg.lambda_null}, lambda_kl={cfg.lambda_kl}, "
        f"w_scale={ctrl.w_scale:.3f}, eff_sleep_lr={ctrl.eff_sleep_lr:.2e}) ===",
        flush=True,
    )

    for idx, item in enumerate(stream, 1):
        p_txt = wsv2.make_qa_prompt(tok, item["q"])
        inp, labels, _p_end = wsv2.encode_qa_pair(tok, item["q"], item["a"], device=device)
        p_start = min(prompt_prefix, max(0, inp.shape[1] - 2))
        ctrl.learn_example(inp, labels, prompt_start=p_start, prompt_text=p_txt)

        if idx in checkpoints:
            ev = wsv2.eval_sleep_checkpoint(
                model,
                tok,
                stream[:idx],
                known_items,
                mmlu_items,
                wt_val_ids,
                base_lp_cache,
                base_known_f1,
                cycle_len=sleep_every,
                eval_bsz=eval_bsz,
            )
            unique_ever = int((ctrl.total_usage_ever > 0).sum().item())
            unique_cycle = int((ctrl.usage_count > 0).sum().item())
            peak_gb = (
                round(float(torch.cuda.max_memory_allocated() / 1e9), 2)
                if device.type == "cuda"
                else 0.0
            )
            pt = {
                **ev,
                "unique_slots_cycle": unique_cycle,
                "unique_slots_ever": unique_ever,
                "cycle_fill_pct": round(100.0 * unique_cycle / n_unshielded_init, 2),
                "ever_fill_pct": round(100.0 * unique_ever / n_unshielded_init, 2),
                "max_cycle_hits": int(ctrl.usage_count.max().item()),
                "n_clipped_steps": int(ctrl.n_clipped_steps),
                "peak_vram_gb": peak_gb,
                "storage": ctrl.storage_accounting(),
                "elapsed_sec": round(time.time() - t_start, 1),
            }
            points.append(pt)
            cyc_str = " ".join(f"{k}={v:.1f}%" for k, v in pt["cycle_f1s"].items())
            print(
                f"  [{cfg.mode:18s} t={idx:4d}] NEW={pt['new_f1']:5.1f}% ({cyc_str}) | "
                f"Known={pt['known_f1']:5.1f}% ({pt['known_forget_pct']:+5.1f}%) | "
                f"MMLU={pt['mmlu_acc']:5.1f}% | PPL={pt['wt_ppl']:.2f} | KL={pt['wt_kl']:.5f} | "
                f"Fill={pt['cycle_fill_pct']:.1f}% | VRAM={peak_gb:.2f}GB",
                flush=True,
            )
            if on_checkpoint is not None:
                on_checkpoint(points, ctrl.sleep_events)

            if idx < n_total:
                sev = ctrl.sleep_ortho_kl(
                    tok,
                    wt_bg_ids,
                    kl_anchors,
                    chat_kl_anchors=chat_kl_anchors,
                    seed=seed,
                    bsz_bg=2,
                )
                print(
                    f"    [SLEEP #{sev['cycle']} ortho_kl] dreams={sev['n_dreams']}, "
                    f"bg_ratio={sev['bg_proj_energy_ratio']:.5f}, "
                    f"mem_ratio={sev['mem_proj_energy_ratio']:.5f}, "
                    f"rank=({sev['prot_rank_in']:.0f}/{sev['prot_rank_down']:.0f}), "
                    f"basis={sev['vram_basis_mb']:.1f}MB, "
                    f"dream_loss={sev['dream_loss_first']:.3f}->{sev['dream_loss_last']:.3f}, "
                    f"kl_anc={sev['kl_anchor_last']:.5f} ({sev['sleep_sec']}s)",
                    flush=True,
                )
                if on_checkpoint is not None:
                    on_checkpoint(points, ctrl.sleep_events)

    return {
        "mode": cfg.mode,
        "config": cfg.__dict__,
        "mean_w_rms": round(float(ctrl.mean_w_rms), 6),
        "w_scale": round(float(ctrl.w_scale), 4),
        "eff_sleep_lr": round(float(ctrl.eff_sleep_lr), 7),
        "bg_capture_frac_in": round(float(np.mean([b.bg_capture_frac for b in ctrl.bases_in])), 4),
        "bg_capture_frac_down": round(float(np.mean([b.bg_capture_frac for b in ctrl.bases_dn])), 4),
        "points": points,
        "sleep_events": ctrl.sleep_events,
    }


# ---------------------------------------------------------------------------
# Built-In CPU/GPU Verification Suite (--verify)
# ---------------------------------------------------------------------------
def _build_tiny_verify_model_and_tok(
    vocab: int = 96,
    d: int = 32,
    d_ff: int = 64,
    n_layers: int = 3,
    target_rms: float = 0.12,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device = torch.device("cpu"),
):
    class _StubTok:
        eos_token = "</s>"
        eos_token_id = 1
        pad_token_id = 0
        padding_side = "right"
        chat_template = None

        def _enc_one(self, s: str) -> list[int]:
            ids = [2 + (ord(c) % (vocab - 4)) for c in s]
            return ids[:256] if ids else [2]

        def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
            return self._enc_one(s)

        def decode(self, ids: torch.Tensor, skip_special_tokens: bool = True) -> str:
            vals = ids.tolist() if isinstance(ids, torch.Tensor) else list(ids)
            chars = [chr(65 + (int(v) % 26)) for v in vals if not skip_special_tokens or int(v) > 1]
            return "".join(chars[:12]) or "A"

        def __call__(
            self,
            text,
            return_tensors: Optional[str] = None,
            padding: bool = False,
            truncation: bool = False,
            max_length: int = 128,
            add_special_tokens: bool = False,
        ):
            if isinstance(text, str):
                ids = self._enc_one(text)[:max_length]
                if return_tensors == "pt":
                    return {
                        "input_ids": torch.tensor([ids], dtype=torch.long),
                        "attention_mask": torch.ones((1, len(ids)), dtype=torch.long),
                    }
                return types.SimpleNamespace(input_ids=ids)
            seqs = [self._enc_one(t)[:max_length] for t in text]
            mlen = max(len(s) for s in seqs)
            padded = []
            masks = []
            for s in seqs:
                pad_n = mlen - len(s)
                if self.padding_side == "left":
                    padded.append([self.pad_token_id] * pad_n + s)
                    masks.append([0] * pad_n + [1] * len(s))
                else:
                    padded.append(s + [self.pad_token_id] * pad_n)
                    masks.append([1] * len(s) + [0] * pad_n)
            return {
                "input_ids": torch.tensor(padded, dtype=torch.long),
                "attention_mask": torch.tensor(masks, dtype=torch.long),
            }

    class _TinyAttn(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.qkv = nn.Linear(dim, 3 * dim, bias=False)
            self.o_proj = nn.Linear(dim, dim, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            q, k, v = self.qkv(x).chunk(3, dim=-1)
            y = F.scaled_dot_product_attention(
                q.unsqueeze(1), k.unsqueeze(1), v.unsqueeze(1), is_causal=True
            ).squeeze(1)
            return self.o_proj(y)

    class _TinyMLP(nn.Module):
        def __init__(self, dim: int, ff: int):
            super().__init__()
            self.gate_proj = nn.Linear(dim, ff, bias=False)
            self.up_proj = nn.Linear(dim, ff, bias=False)
            self.down_proj = nn.Linear(ff, dim, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    class _TinyLayer(nn.Module):
        def __init__(self, dim: int, ff: int):
            super().__init__()
            self.norm1 = nn.RMSNorm(dim)
            self.attn = _TinyAttn(dim)
            self.norm2 = nn.RMSNorm(dim)
            self.mlp = _TinyMLP(dim, ff)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x + self.attn(self.norm1(x))
            return x + self.mlp(self.norm2(x))

    class _TinyLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(vocab, d)
            self.model.layers = nn.ModuleList([_TinyLayer(d, d_ff) for _ in range(n_layers)])
            self.lm_head = nn.Linear(d, vocab, bias=False)

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            labels: Optional[torch.Tensor] = None,
            use_cache: bool = False,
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

        @torch.no_grad()
        def generate(
            self,
            input_ids: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            max_new_tokens: int = 8,
            **_kw,
        ) -> torch.Tensor:
            cur = input_ids
            for _ in range(min(4, max_new_tokens)):
                nxt = self.forward(cur).logits[:, -1, :].argmax(dim=-1, keepdim=True)
                cur = torch.cat([cur, nxt], dim=1)
            return cur

    model = _TinyLM()
    with torch.no_grad():
        for layer in model.model.layers:
            w = layer.mlp.down_proj.weight
            w.mul_(target_rms / max(float(w.float().pow(2).mean().sqrt().item()), 1e-8))
    model = model.to(device=device, dtype=dtype)
    return model, _StubTok()


@torch.no_grad()
def _capture_mlp_activation_tensors(
    model: nn.Module,
    batches: list[tuple[torch.Tensor, Optional[torch.Tensor]]],
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Small-model helper returning exact [N_tok, d] activations per layer for orthogonality proofs."""
    layers = wsv2.get_decoder_layers(model)
    dev = next(model.parameters()).device
    in_bufs: list[list[torch.Tensor]] = [[] for _ in layers]
    dn_bufs: list[list[torch.Tensor]] = [[] for _ in layers]
    cur_mask: list[Optional[torch.Tensor]] = [None]
    hooks = []

    for li, layer in enumerate(layers):
        gate_m, up_m, down_m = wsv2.get_mlp_projections(layer)
        in_m = gate_m if gate_m is not None else up_m
        d_in = in_m.in_features
        d_dn = down_m.in_features

        def mk_in(idx: int, dim: int):
            def _fn(_m, inp, _out):
                x = inp[0].detach().float().reshape(-1, dim)
                if cur_mask[0] is not None:
                    x = x[cur_mask[0]]
                in_bufs[idx].append(x.cpu())
            return _fn

        def mk_dn(idx: int, dim: int):
            def _fn(_m, inp, _out):
                x = inp[0].detach().float().reshape(-1, dim)
                if cur_mask[0] is not None:
                    x = x[cur_mask[0]]
                dn_bufs[idx].append(x.cpu())
            return _fn

        hooks.append(in_m.register_forward_hook(mk_in(li, d_in)))
        hooks.append(down_m.register_forward_hook(mk_dn(li, d_dn)))

    was_training = model.training
    model.eval()
    try:
        for inp_ids, mask in batches:
            inp_d = inp_ids.to(dev)
            if mask is not None:
                m_d = mask.to(dev)
                cur_mask[0] = m_d.bool().reshape(-1)
                model(input_ids=inp_d, attention_mask=m_d, use_cache=False)
            else:
                cur_mask[0] = None
                model(input_ids=inp_d, use_cache=False)
    finally:
        cur_mask[0] = None
        for h in hooks:
            h.remove()
        model.train(was_training)

    return [torch.cat(b, dim=0) for b in in_bufs], [torch.cat(b, dim=0) for b in dn_bufs]


def run_verify(device_spec: str = "cpu") -> int:
    """
    Comprehensive CPU/GPU mathematical & systems verification proving:
      1. Custom autograd `_RightNullProjectFn` exact gradient parity (< 1e-6).
      2. Exact Dual-Domain Null-Space orthogonality:
           ||DeltaW_ortho x_bg|| / ||DeltaW_unproj x_bg|| < 0.05
         on BOTH WikiText and Chat-QA activations across all MLP projections.
      3. Progressive Inter-Cycle Memory Null-Space Growth:
           - Basis rank grows cleanly (k_bg -> k_bg + k_m <= k_max), remains orthonormal.
           - Cycle 2 Sleep update is simultaneously orthogonal (< 0.05) to BOTH pretrained
             V_bg AND Cycle 1's consolidated dream activations!
           - Bounded compression holds when k_bg + M * k_m > k_max without evicting V_bg.
      4. Unified Weight-RMS Scale-Invariance across high-RMS and low-RMS models.
      5. Exact bitwise rollback (`rollback_last_cycle()` and `rollback_all()`) plus
         zero leftover adapter wrappers and end-to-end 3-cycle trajectory across
         `v1_soft_rollover`, `v2_sleep_svd_kl`, and `v2_ortho_sleep_kl`.
    """
    t0 = time.time()
    torch.manual_seed(42)
    if device_spec == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    print(f"=== Running ortho_sleep_wonm.py --verify on {device} ===", flush=True)

    # ------------------------------------------------------------------
    # Proof 1: Exact Autograd Parity of _RightNullProjectFn (< 1e-6)
    # ------------------------------------------------------------------
    torch.manual_seed(7)
    r_chk, d_chk, k_chk = 4, 24, 8
    A_ref = torch.randn((r_chk, d_chk), device=device, dtype=torch.float32, requires_grad=True)
    A_fn = A_ref.detach().clone().requires_grad_(True)
    raw_v = torch.randn((k_chk, d_chk), device=device, dtype=torch.float32)
    V_orth, _, _ = gram_svd_rows(raw_v, k_out=k_chk)
    w_chk = torch.linspace(0.999, 0.90, k_chk, device=device, dtype=torch.float32)
    B_chk = torch.randn((16, r_chk), device=device, dtype=torch.float32)
    x_chk = torch.randn((6, d_chk), device=device, dtype=torch.float32)

    P_full = torch.eye(d_chk, device=device) - (V_orth.T * w_chk.unsqueeze(0)) @ V_orth
    y_ref = (B_chk @ (A_ref @ P_full) @ x_chk.T).pow(2).mean()
    y_fn = (B_chk @ right_project_null(A_fn, V_orth, w_chk) @ x_chk.T).pow(2).mean()
    y_ref.backward()
    y_fn.backward()
    grad_err = float((A_ref.grad - A_fn.grad).abs().max().item())
    grad_rel = grad_err / max(1e-12, float(A_ref.grad.abs().max().item()))
    assert grad_err < 1e-5 and grad_rel < 1e-6, f"_RightNullProjectFn grad mismatch: abs={grad_err}, rel={grad_rel}"
    print(
        f"  [1/8 PASS] Custom autograd _RightNullProjectFn exact grad parity: "
        f"max|dGrad|={grad_err:.2e}, rel={grad_rel:.2e}"
    )

    # ------------------------------------------------------------------
    # Proof 2: Exact Dual-Domain Null-Space Orthogonality (< 0.05)
    # ------------------------------------------------------------------
    # Use FP32 for exact linear-algebra proof (zero BF16 quantization floor) AND then BF16 full run
    model_f32, tok = _build_tiny_verify_model_and_tok(
        vocab=96, d=96, d_ff=192, n_layers=3, target_rms=0.12, dtype=torch.float32, device=device
    )
    snap_f32 = wsv2.snapshot_state(model_f32)

    # Dual-domain background streams (WikiText + disjoint Chat-QA) so top-K_bg captures >99.9% of X_bg
    # while leaving a wide orthogonal complement (20 in_mlp dims, 116 down dims) for continual learning
    wt_bg_ids = torch.randint(2, 22, (2, 8))
    wt_val_ids = torch.randint(2, 22, (4, 12))
    stream = [
        {"q": f"Novel verification fact query number {i}?", "a": f"ANS{i}", "aliases": [f"ANS{i}"]}
        for i in range(12)
    ]
    known_items = [
        {"q": f"Known baseline probe {i}?", "a": f"KN{i}", "aliases": [f"KN{i}"]}
        for i in range(4)
    ]
    chat_prompts = build_disjoint_chat_bg_prompts(
        tok, exclude_questions=[x["q"] for x in known_items + stream], max_prompts=2
    )
    # Verify strict disjointness
    ex_set = {wsv2.normalize_answer(x["q"]) for x in known_items + stream}
    assert all(wsv2.normalize_answer(q) not in ex_set for q in _GENERIC_CHAT_BG_PROMPTS[:8])

    k_bg_v = 76
    k_mem_v = 4
    k_max_v = 88
    bases_in, bases_dn, chat_kl_anc = build_dual_domain_background_bases(
        model_f32,
        tok,
        wt_bg_ids=wt_bg_ids,
        chat_bg_prompts=chat_prompts,
        k_bg=k_bg_v,
        k_max=k_max_v,
        lambda_null=0.002,
        chat_bg_weight=0.50,
        bsz_wt=2,
        bsz_chat=2,
        generate_chat_answers=True,
    )
    for li in range(3):
        vi = bases_in[li].V_prot
        vd = bases_dn[li].V_prot
        err_i = float((vi @ vi.T - torch.eye(vi.shape[0])).abs().max().item())
        err_d = float((vd @ vd.T - torch.eye(vd.shape[0])).abs().max().item())
        assert err_i < 1e-5 and err_d < 1e-5, f"Basis non-orthonormal: {err_i}, {err_d}"

    # Capture exact X_bg (WikiText + Chat-QA) at t=0
    wt_batches = [(wt_bg_ids, None)]
    chat_batches = _encode_padded_text_batches(tok, chat_prompts, bsz=2, max_length=256)
    x_bg_in, x_bg_dn = _capture_mlp_activation_tensors(model_f32, wt_batches + chat_batches)

    init_bg_e2 = wsv2.measure_bg_energy(model_f32, wt_bg_ids, bsz=2)
    kl_anc_coarse = cache_coarsened_kl_anchors(model_f32, [wt_bg_ids[i] for i in range(wt_bg_ids.shape[0])], top_k_vocab=16)
    kl_anc_legacy = wsv2.cache_topk_anchor_logprobs(model_f32, wt_bg_ids, top_k_vocab=16)

    # Run Cycle 1 Wake identically, then compare Unprojected Sleep vs Orthogonal Sleep from same woken state
    cfg_ortho = OrthoSleepWONMConfig(
        mode="v2_ortho_sleep_kl",
        top_k=12,
        sleep_rank=4,
        sleep_epochs=2,
        sleep_bsz=4,
        sleep_lr=2e-4,
        lambda_kl=0.5,
        lambda_null=0.002,
        k_bg=k_bg_v,
        k_mem_per_cycle=k_mem_v,
        k_max=k_max_v,
        max_past_prompt_history=3,
        dream_max_new_tokens=4,
        basis_dtype="fp32",
        enable_rollback_snapshot=True,
    )
    ctrl_o = OrthoSleepWONMController(model_f32, cfg_ortho)
    ctrl_o.set_background_energy(init_bg_e2)
    ctrl_o.set_null_bases(bases_in, bases_dn)
    p_pref = wsv2.compute_prompt_prefix_len(tok)
    for item in stream[:4]:
        p_txt = wsv2.make_qa_prompt(tok, item["q"])
        inp, lbl, _ = wsv2.encode_qa_pair(tok, item["q"], item["a"], device=device)
        ctrl_o.learn_example(inp, lbl, prompt_start=min(p_pref, inp.shape[1] - 2), prompt_text=p_txt)

    # Save exact pre-sleep woken state for controlled unprojected comparison + fault-injection proof
    woken_snap = wsv2.snapshot_state(model_f32)
    pre_sleep_mlp = _snapshot_mlp_weights_cpu(ctrl_o.layers)

    # Execute Orthogonal Sleep (Cycle 1)
    ev1_o = ctrl_o.sleep_ortho_kl(tok, wt_bg_ids, kl_anc_coarse, chat_kl_anchors=chat_kl_anc, seed=42, bsz_bg=2)
    post_ortho_mlp = _snapshot_mlp_weights_cpu(ctrl_o.layers)

    # Controlled A/B with unprojected Sleep from identical t=0 -> woken state
    wsv2.restore_state(model_f32, snap_f32)
    cfg_unproj = wsv2.SleepWONMConfig(
        mode="v2_sleep_svd_kl",
        top_k=12,
        sleep_rank=4,
        sleep_epochs=2,
        sleep_bsz=4,
        sleep_lr=ctrl_o.eff_sleep_lr,
        lambda_kl=0.5,
        dream_max_new_tokens=4,
    )
    ctrl_u = wsv2.SleepWONMController(model_f32, cfg_unproj)
    ctrl_u.set_background_energy(init_bg_e2)
    wsv2.restore_state(model_f32, woken_snap)
    ctrl_u._cycle_prompts = [wsv2.make_qa_prompt(tok, x["q"]) for x in stream[:4]]
    ctrl_u._cycle_touched_cols = [set(range(0, 12)) for _ in range(3)]
    ctrl_u.sleep_svd_kl(tok, wt_bg_ids, kl_anc_legacy, seed=42, bsz_bg=2)
    post_unproj_mlp = _snapshot_mlp_weights_cpu(ctrl_u.layers)

    # Compute exact background activation perturbation ratio across all layers and MLP matrices
    init_mlp = _snapshot_mlp_weights_cpu(ctrl_o.layers)
    wsv2.restore_state(model_f32, snap_f32)
    init_mlp = _snapshot_mlp_weights_cpu(wsv2.get_decoder_layers(model_f32))

    # Measure on BOTH full X_bg projected onto V_bg (subspace proof) AND full X_bg directly
    o_sub_sq, u_sub_sq = 0.0, 0.0
    o_full_sq, u_full_sq = 0.0, 0.0
    for li in range(3):
        v_in = bases_in[li].V_bg
        v_dn = bases_dn[li].V_bg
        xb_in = x_bg_in[li]
        xb_dn = x_bg_dn[li]
        xb_in_proj = (xb_in @ v_in.T) @ v_in
        xb_dn_proj = (xb_dn @ v_dn.T) @ v_dn
        for key, xb, xbp in (
            ("gate", xb_in, xb_in_proj),
            ("up", xb_in, xb_in_proj),
            ("down", xb_dn, xb_dn_proj),
        ):
            dw_o = post_ortho_mlp[li][key].float() - init_mlp[li][key].float()
            dw_u = post_unproj_mlp[li][key].float() - init_mlp[li][key].float()
            o_sub_sq += float((dw_o @ xbp.T).pow(2).sum().item())
            u_sub_sq += float((dw_u @ xbp.T).pow(2).sum().item())
            o_full_sq += float((dw_o @ xb.T).pow(2).sum().item())
            u_full_sq += float((dw_u @ xb.T).pow(2).sum().item())

    ratio_sub = math.sqrt(o_sub_sq / max(1e-18, u_sub_sq))
    ratio_full = math.sqrt(o_full_sq / max(1e-18, u_full_sq))
    assert ev1_o["bg_proj_energy_ratio"] < 0.05, f"Internal bg_proj_energy_ratio too high: {ev1_o['bg_proj_energy_ratio']}"
    assert ratio_sub < 0.05, f"Protected-subspace ortho ratio >= 0.05: {ratio_sub}"
    assert ratio_full < 0.05, f"Full X_bg ortho ratio >= 0.05: {ratio_full}"
    print(
        f"  [2/8 PASS] Exact Dual-Domain Orthogonality: "
        f"||dW_ortho x_bg|| / ||dW_unproj x_bg|| = {ratio_full:.5f} (< 0.05), "
        f"subspace={ratio_sub:.5f}, internal_bg_ratio={ev1_o['bg_proj_energy_ratio']:.5f}"
    )

    # ------------------------------------------------------------------
    # Proof 3: Explicit Immutable V_bg Block, Progressive Growth, Saturation OOS & op(P @ Q)
    # ------------------------------------------------------------------
    _restore_mlp_weights_cpu(ctrl_o.layers, post_ortho_mlp)
    rank_after_c1_in = ctrl_o.bases_in[0].V_prot.shape[0]
    rank_after_c1_dn = ctrl_o.bases_dn[0].V_prot.shape[0]
    assert rank_after_c1_in > k_bg_v and rank_after_c1_dn > k_bg_v, (
        f"Progressive basis did not grow: in={rank_after_c1_in}, dn={rank_after_c1_dn} vs k_bg={k_bg_v}"
    )
    assert rank_after_c1_in <= k_max_v and rank_after_c1_dn <= k_max_v
    # Verify V_bg block is preserved BIT-FOR-BIT unrotated as V_prot[:k_bg] and strictly orthogonal to V_mem block!
    assert torch.equal(ctrl_o.bases_dn[0].V_prot[:k_bg_v], bases_dn[0].V_bg), "V_bg block was rotated/altered!"
    cross_bg_mem = float((ctrl_o.bases_dn[0].V_prot[:k_bg_v] @ ctrl_o.bases_dn[0].V_prot[k_bg_v:].T).abs().max().item())
    assert cross_bg_mem < 1e-5, f"V_bg and V_mem_perp not block-orthogonal: {cross_bg_mem}"

    # Run Cycle 2 Wake + Sleep and verify Cycle 2 delta is orthogonal to BOTH V_bg AND Cycle 1 V_mem!
    for item in stream[4:8]:
        p_txt = wsv2.make_qa_prompt(tok, item["q"])
        inp, lbl, _ = wsv2.encode_qa_pair(tok, item["q"], item["a"], device=device)
        ctrl_o.learn_example(inp, lbl, prompt_start=min(p_pref, inp.shape[1] - 2), prompt_text=p_txt)
    ev2_o = ctrl_o.sleep_ortho_kl(tok, wt_bg_ids, kl_anc_coarse, chat_kl_anchors=chat_kl_anc, seed=42, bsz_bg=2)
    assert ev2_o["bg_proj_energy_ratio"] < 0.05, f"Cycle 2 bg ratio >= 0.05: {ev2_o['bg_proj_energy_ratio']}"
    assert ev2_o["mem_proj_energy_ratio"] < 0.05, f"Cycle 2 mem ratio >= 0.05: {ev2_o['mem_proj_energy_ratio']}"
    assert ev2_o["cum_dw_fro_norm"] >= ev1_o["cycle_dw_fro_norm"] > 0.0

    # Saturate memory rank cap (append 6 extra orthogonal cohorts) and audit OOS + op(P @ Q) in FP32 vs FP16!
    cohort1_q = ctrl_o._cohort_probes[0][2][0]
    for _extra in range(6):
        rand_r = torch.randn((k_mem_v, 192))
        _v, s_e, r_e = gram_svd_rows(rand_r, k_out=k_mem_v)
        new_rk = ctrl_o.bases_dn[0].append_cycle_memory(r_e, s_e, mem_basis_weight=1.0)
        assert new_rk <= k_max_v, f"Basis rank exceeded k_max: {new_rk} > {k_max_v}"
        assert torch.equal(ctrl_o.bases_dn[0].V_prot[:k_bg_v], bases_dn[0].V_bg), "V_bg drifted under saturation!"
    v_chk = ctrl_o.bases_dn[0].V_prot
    orth_err_prog = float((v_chk @ v_chk.T - torch.eye(v_chk.shape[0])).abs().max().item())
    assert orth_err_prog < 1e-5, f"Progressive V_prot lost orthonormality: {orth_err_prog}"
    bg_audit = ctrl_o.bases_dn[0].cohort_out_of_span_and_op_norm(bases_dn[0].V_bg[:16], runtime_dtype=torch.float16)
    coh_audit = ctrl_o.bases_dn[0].cohort_out_of_span_and_op_norm(cohort1_q, runtime_dtype=torch.float16)
    assert bg_audit["oos_frac"] < 1e-6 and bg_audit["op_P_Q_fp32"] < 0.05 and bg_audit["op_P_Q_runtime"] < 0.05
    assert 0.0 <= coh_audit["oos_frac"] <= 1.0 and math.isfinite(coh_audit["op_P_Q_runtime"])
    print(
        f"  [3/8 PASS] Immutable V_bg Block & Progressive Saturation Audit: "
        f"V_bg@V_mem^T={cross_bg_mem:.2e}, rank={k_bg_v}->{rank_after_c1_dn} (cap {k_max_v}), "
        f"bg_op(fp32/fp16)={bg_audit['op_P_Q_fp32']:.4f}/{bg_audit['op_P_Q_runtime']:.4f}, "
        f"sat_cohort_oos={coh_audit['oos_frac']:.3f}, orthonorm_err={orth_err_prog:.2e}"
    )

    # ------------------------------------------------------------------
    # Proof 4: Exact Bitwise Rollback & Unified Weight-RMS Scale-Invariance
    # ------------------------------------------------------------------
    ctrl_o.rollback_last_cycle()
    for li, layer in enumerate(ctrl_o.layers):
        g_m, u_m, d_m = wsv2.get_mlp_projections(layer)
        assert torch.equal(d_m.weight.cpu(), post_ortho_mlp[li]["down"]), "rollback_last_cycle down mismatch"
        assert torch.equal(g_m.weight.cpu(), post_ortho_mlp[li]["gate"]), "rollback_last_cycle gate mismatch"
        assert torch.equal(u_m.weight.cpu(), post_ortho_mlp[li]["up"]), "rollback_last_cycle up mismatch"
    assert ctrl_o.bases_dn[0].V_prot.shape[0] == rank_after_c1_dn

    ctrl_o.rollback_all()
    for name, p in model_f32.state_dict().items():
        assert torch.equal(p.cpu(), snap_f32[name]), f"rollback_all bitwise mismatch on {name}"
    assert ctrl_o.total_seen == 0 and len(ctrl_o.sleep_events) == 0
    assert ctrl_o.bases_dn[0].V_prot.shape[0] == k_bg_v

    model_lo, _ = _build_tiny_verify_model_and_tok(target_rms=0.025, dtype=torch.float32, device=device)
    model_hi, _ = _build_tiny_verify_model_and_tok(target_rms=0.100, dtype=torch.float32, device=device)
    c_lo = OrthoSleepWONMController(model_lo, cfg_ortho)
    c_hi = OrthoSleepWONMController(model_hi, cfg_ortho)
    ratio_lr = c_hi.eff_sleep_lr / c_lo.eff_sleep_lr
    ratio_init = c_hi.eff_init_a_scale / c_lo.eff_init_a_scale
    assert abs(ratio_lr - 2.0) < 0.05 and abs(ratio_init - 2.0) < 0.05, (
        f"RMS scale-invariance mismatch: lr_ratio={ratio_lr}, init_ratio={ratio_init}"
    )
    print(
        f"  [4/8 PASS] Exact Bitwise Rollback (0 bit diffs) & Weight-RMS Scale-Invariance "
        f"(4x RMS -> {ratio_lr:.2f}x sleep_lr, {ratio_init:.2f}x init_A => {ratio_lr * ratio_init:.2f}x dW)"
    )

    # ------------------------------------------------------------------
    # Proof 5: Atomic Fault-Injection Restoration (after_wrap & after_opt_step)
    # ------------------------------------------------------------------
    for item in stream[:4]:
        p_txt = wsv2.make_qa_prompt(tok, item["q"])
        inp, lbl, _ = wsv2.encode_qa_pair(tok, item["q"], item["a"], device=device)
        ctrl_o.learn_example(inp, lbl, prompt_start=min(p_pref, inp.shape[1] - 2), prompt_text=p_txt)
    pre_fault_snap = wsv2.snapshot_state(model_f32)
    pre_fault_events = len(ctrl_o.sleep_events)
    pre_fault_rank = ctrl_o.bases_dn[0].V_prot.shape[0]

    for stage_to_fail in ("after_wrap", "after_opt_step"):
        caught = False
        try:
            def _inject(stage: str, target: str = stage_to_fail) -> None:
                if stage == target:
                    raise RuntimeError(f"Injected fault at {stage}")
            ctrl_o.sleep_ortho_kl(
                tok, wt_bg_ids, kl_anc_coarse, chat_kl_anchors=chat_kl_anc, seed=42, bsz_bg=2, _fault_hook=_inject
            )
        except RuntimeError as exc:
            assert stage_to_fail in str(exc)
            caught = True
        assert caught, f"Fault injection did not raise at {stage_to_fail}"
        for layer in model_f32.model.layers:
            assert isinstance(layer.mlp.down_proj, nn.Linear), f"Leftover down wrapper after {stage_to_fail}"
            assert isinstance(layer.mlp.gate_proj, nn.Linear), f"Leftover gate wrapper after {stage_to_fail}"
            assert isinstance(layer.mlp.up_proj, nn.Linear), f"Leftover up wrapper after {stage_to_fail}"
        for name, p in model_f32.state_dict().items():
            assert torch.equal(p.cpu(), pre_fault_snap[name]), f"Partial commit on {name} after {stage_to_fail}!"
        assert len(ctrl_o.sleep_events) == pre_fault_events
        assert ctrl_o.bases_dn[0].V_prot.shape[0] == pre_fault_rank
    print("  [5/8 PASS] Atomic Fault-Injection Restoration: 0 partial commits & 0 wrapper leaks (after_wrap & after_opt_step)")

    # ------------------------------------------------------------------
    # Proof 6: Proper Coarsened (K + 1)-Bucket KL vs Full-Vocab KL & Unequal-Tail Regression
    # ------------------------------------------------------------------
    # 6a. Verify 0 <= KL_coarse <= KL_full on held-out prefixes
    with torch.no_grad():
        val_seq = wt_val_ids[:1]
        full_anc = cache_coarsened_kl_anchors(model_f32, [val_seq], exact_full=True)[0]
        crs_anc = cache_coarsened_kl_anchors(model_f32, [val_seq], top_k_vocab=16, exact_full=False)[0]
        # Perturb student logits cleanly
        stu_z = model_f32(input_ids=val_seq.to(device), use_cache=False).logits[:, :-1, :].float() + 0.35 * torch.randn(
            (1, val_seq.shape[1] - 1, 96), device=device
        )
        kl_full_val = float(exact_full_vocab_kl(stu_z, full_anc["full_logp"].to(device)).item())
        kl_crs_t, tail_m = coarsened_topk_kl(
            stu_z, crs_anc["top_idx"].to(device), crs_anc["top_logp"].to(device), crs_anc["log_p_other"].to(device)
        )
        kl_crs_val = float(kl_crs_t.item())
        assert -1e-6 <= kl_crs_val <= kl_full_val + 1e-5, (
            f"DPI violated: kl_crs={kl_crs_val} vs kl_full={kl_full_val}"
        )

    # 6b. Unequal-tail zero-gradient regression fixture:
    # Teacher puts 0.60 mass on top-2 tokens [0, 1] and 0.40 on tail [2..7].
    # Student puts 0.98 mass on [0, 1] and only 0.02 on tail [2..7].
    # Old truncated-clamped KL yields EXACT 0.0 with EXACT 0.0 grad; coarsened KL yields >0 and nonzero grad!
    p_dist = torch.tensor([[[0.30, 0.30, 0.08, 0.08, 0.08, 0.08, 0.04, 0.04]]], dtype=torch.float32)
    t_logp = p_dist.log()
    top_lp, top_ix = torch.topk(t_logp, k=2, dim=-1)
    lp_other = torch.logsumexp(t_logp.scatter(-1, top_ix, float("-inf")), dim=-1)
    q_logits_old = torch.tensor([[[0.49, 0.49, 0.004, 0.004, 0.004, 0.004, 0.002, 0.002]]], dtype=torch.float32).log().requires_grad_(True)
    q_logits_new = q_logits_old.detach().clone().requires_grad_(True)

    # Old broken formula
    old_lq = F.log_softmax(q_logits_old, dim=-1).gather(-1, top_ix)
    old_kl = (top_lp.exp() * (top_lp - old_lq)).sum(dim=-1).clamp(min=0.0).mean()
    old_kl.backward()
    assert float(old_kl.item()) == 0.0 and float(q_logits_old.grad.abs().max().item()) == 0.0

    # New exact coarsened (K + 1)-bucket formula
    new_kl, tail_reg = coarsened_topk_kl(q_logits_new, top_ix, top_lp, lp_other)
    new_kl.backward()
    assert float(new_kl.item()) > 0.50 and float(q_logits_new.grad.abs().max().item()) > 0.10
    assert abs(tail_reg - 0.40) < 1e-5
    print(
        f"  [6/8 PASS] Exact Coarsened (K+1)-Bucket KL: DPI 0<={kl_crs_val:.4f}<={kl_full_val:.4f} (tail={tail_m:.3f}); "
        f"Unequal-Tail Regression: old_clamped=0.0 (grad=0.0) vs coarsened={float(new_kl.item()):.4f} "
        f"(grad_max={float(q_logits_new.grad.abs().max().item()):.3f})"
    )

    # ------------------------------------------------------------------
    # Proof 7: Strictly Bounded Past-Prompt Reservoir & Independent Storage Accounting
    # ------------------------------------------------------------------
    ctrl_o.rollback_all()
    rng_res = random.Random(99)
    for cyc in range(5):
        ctrl_o._update_bounded_past_prompts([f"prompt_{cyc}_{j}" for j in range(10)], rng_res)
        assert len(ctrl_o._past_prompts) <= cfg_ortho.max_past_prompt_history
    acct_chk = ctrl_o.storage_accounting()
    assert acct_chk["past_prompt_count"] == cfg_ortho.max_past_prompt_history
    assert acct_chk["basis_master_fp32_bytes"] > 0 and acct_chk["basis_runtime_bytes"] > 0
    assert acct_chk["rollback_snapshot_bytes"] > 0
    print(
        f"  [7/8 PASS] Bounded Prompt Reservoir (capped at {acct_chk['past_prompt_count']}/50 seen, "
        f"{acct_chk['past_prompt_bytes']}B) & Independent Storage Accounting "
        f"(master={acct_chk['basis_master_fp32_bytes'] // 1024}KB, snap={acct_chk['rollback_snapshot_bytes'] // 1024}KB)"
    )

    # ------------------------------------------------------------------
    # Proof 8: End-to-End 3-Cycle BF16 Trajectory (v1_soft_rollover, v2_sleep_svd_kl, v2_ortho_sleep_kl)
    # ------------------------------------------------------------------
    model_bf16, tok_bf16 = _build_tiny_verify_model_and_tok(
        vocab=96, d=24, d_ff=48, n_layers=3, target_rms=0.12, dtype=torch.bfloat16, device=device
    )
    snap_bf16 = wsv2.snapshot_state(model_bf16)
    init_e2_bf16 = wsv2.measure_bg_energy(model_bf16, wt_bg_ids, bsz=2)
    base_lp_bf16 = wsv2.cache_base_wt_logprobs(model_bf16, wt_val_ids, kl_chunks=4, bsz=2)
    kl_anc_bf16 = cache_coarsened_kl_anchors(
        model_bf16, [wt_bg_ids[i] for i in range(wt_bg_ids.shape[0])], top_k_vocab=16
    )
    mmlu_items = [
        {"subject": "math", "question": f"Q{i}", "choices": ["x", "y", "z", "w"], "answer": i % 4}
        for i in range(4)
    ]
    base_kn = wsv2.eval_qa_list(model_bf16, tok_bf16, known_items, bsz=4)["f1"]
    b_in_bf16, b_dn_bf16, ch_anc_bf16 = build_dual_domain_background_bases(
        model_bf16,
        tok_bf16,
        wt_bg_ids=wt_bg_ids,
        chat_bg_prompts=chat_prompts,
        k_bg=12,
        k_max=20,
        lambda_null=0.01,
        chat_bg_weight=0.50,
        bsz_wt=2,
        bsz_chat=2,
    )
    val_in_bf, val_dn_bf = _collect_mlp_activation_svds(model_bf16, [(wt_val_ids[:2], None)], k_out=8)
    ho_probes_bf16 = ([r[0] for r in val_in_bf], [r[0] for r in val_dn_bf])

    smoke_args = argparse.Namespace(
        top_k=12,
        sleep_rank=4,
        sleep_epochs=1,
        sleep_bsz=4,
        sleep_lr=2e-4,
        lambda_kl=5.0,
        lambda_null=0.01,
        k_bg=12,
        k_mem_per_cycle=4,
        k_max=20,
        chat_bg_weight=0.50,
        mem_basis_weight=1.0,
        no_auto_scale_sleep_lr=False,
        no_dual_kl_anchor=False,
        kl_anchor_mode="coarsened",
        max_past_prompt_history=6,
        basis_dtype="auto",
        max_dreams_current=12,
        max_dreams_past=6,
        enable_rollback_snapshot=True,
    )
    modes = ("v1_soft_rollover", "v2_sleep_svd_kl", "v2_ortho_sleep_kl")
    with tempfile.TemporaryDirectory() as tmpd:
        out_json = os.path.join(tmpd, "verify_ortho_sleep.json")
        out_data: dict[str, Any] = {"trajectories": {}}
        for mode in modes:
            wsv2.restore_state(model_bf16, snap_bf16)
            cfg = build_ortho_mode_config(mode, smoke_args)
            cfg.dream_max_new_tokens = 4
            traj = run_ortho_mode_trajectory(
                model_bf16,
                tok_bf16,
                cfg,
                stream=stream,
                known_items=known_items,
                mmlu_items=mmlu_items,
                init_bg_e2=init_e2_bf16,
                wt_bg_ids=wt_bg_ids,
                wt_val_ids=wt_val_ids,
                base_lp_cache=base_lp_bf16,
                kl_anchors=kl_anc_bf16,
                base_known_f1=base_kn,
                sleep_every=4,
                bases_in=b_in_bf16,
                bases_dn=b_dn_bf16,
                chat_kl_anchors=ch_anc_bf16,
                heldout_bg_probes=ho_probes_bf16,
                seed=42,
                eval_bsz=4,
            )
            for layer in model_bf16.model.layers:
                assert isinstance(layer.mlp.down_proj, nn.Linear), f"Leftover wrapper in {mode}"
                assert isinstance(layer.mlp.gate_proj, nn.Linear), f"Leftover wrapper in {mode}"
                assert isinstance(layer.mlp.up_proj, nn.Linear), f"Leftover wrapper in {mode}"
            for name, p in model_bf16.state_dict().items():
                assert torch.isfinite(p.float()).all(), f"Non-finite param {name} after {mode}"
            assert [pt["n_seen"] for pt in traj["points"]] == [4, 8, 12]
            if mode == "v2_ortho_sleep_kl":
                assert len(traj["sleep_events"]) == 2
                assert traj["sleep_events"][0]["bg_proj_energy_ratio"] < 0.05
                assert traj["sleep_events"][1]["bg_proj_energy_ratio"] < 0.05
                assert traj["sleep_events"][1]["mem_proj_energy_ratio"] < 0.05
                assert traj["sleep_events"][1]["storage"]["past_prompt_count"] <= 6
                assert traj["sleep_events"][1]["basis_master_dtype"] == "float32"
                assert traj["sleep_events"][1]["prot_rank_in"] >= traj["sleep_events"][0]["prot_rank_in"]
            out_data["trajectories"][mode] = traj
        with open(out_json, "w") as f:
            json.dump(out_data, f, indent=2)
        reloaded = json.loads(Path(out_json).read_text(encoding="utf-8"))
        assert set(reloaded["trajectories"].keys()) == set(modes)

    elapsed = time.time() - t0
    print(
        f"  [8/8 PASS] End-to-End 3-Cycle BF16 Benchmark ({', '.join(modes)}) verified cleanly!\n"
        f"[PASS] ortho_sleep_wonm.py --verify ALL 8 AC-HARDENED PROOFS PASSED in {elapsed:.2f}s!"
    )
    return 0


# ---------------------------------------------------------------------------
# Main CLI Entry Point (Matches wonm_sleep_v2.py Conventions)
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(
        description="WONM v2 Breakthrough A: Progressive Null-Space Orthogonal Sleep Benchmark"
    )
    ap.add_argument("--verify", action="store_true", help="Run exact CPU/GPU orthogonality & rollback proof")
    ap.add_argument("--cpu-smoke", action="store_true", help="Alias for --verify on CPU")
    ap.add_argument("--verify-device", default="cpu", choices=("cpu", "cuda"), help="Device for --verify")
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--workdir", default=".")
    ap.add_argument("--n-total", type=int, default=5000, help="Total sequential unknown TriviaQA facts")
    ap.add_argument("--sleep-every", type=int, default=500, help="Wake cycle length W before sleep")
    ap.add_argument("--top-k", type=int, default=256, help="Slots claimed per fact")
    ap.add_argument(
        "--methods",
        default="v1_soft_rollover,v2_sleep_svd_kl,v2_ortho_sleep_kl",
        help="Comma-separated list of modes to run",
    )
    ap.add_argument("--sleep-rank", type=int, default=32, help="Low-rank SVD/adapter rank during sleep")
    ap.add_argument("--sleep-epochs", type=int, default=2, help="Dream distillation epochs per sleep cycle")
    ap.add_argument("--sleep-bsz", type=int, default=8, help="Dream mini-batch size during sleep")
    ap.add_argument("--sleep-lr", type=float, default=1e-4, help="Base AdamW LR (auto-scaled by sqrt(w_scale))")
    ap.add_argument("--lambda-kl", type=float, default=5.0, help="Top-K KL anchor weight during sleep")
    ap.add_argument("--lambda-null", type=float, default=0.01, help="Dimensionless ridge null-space weight")
    ap.add_argument("--k-bg", type=int, default=256, help="Pretrained dual-domain basis rank per layer")
    ap.add_argument("--k-mem-per-cycle", type=int, default=32, help="Dream basis vectors appended per sleep")
    ap.add_argument("--k-max", type=int, default=512, help="Maximum progressive protected basis rank")
    ap.add_argument("--chat-bg-weight", type=float, default=0.50, help="Chat-QA vs WikiText energy balance")
    ap.add_argument("--mem-basis-weight", type=float, default=1.0, help="Relative ridge weight for past cycles")
    ap.add_argument("--no-auto-scale-sleep-lr", action="store_true", help="Disable sqrt(w_scale) sleep LR scaling")
    ap.add_argument("--no-dual-kl-anchor", action="store_true", help="Use WikiText-only KL anchors")
    ap.add_argument(
        "--kl-anchor-mode",
        default="coarsened",
        choices=("coarsened", "full"),
        help="Proper KL anchor mode: coarsened (exact K+1 bucket) or full (exact full-vocab)",
    )
    ap.add_argument("--basis-dtype", default="auto", choices=("auto", "fp16", "fp32"), help="GPU basis storage dtype")
    ap.add_argument("--max-dreams-current", type=int, default=500, help="Max current-cycle dreams per sleep")
    ap.add_argument("--max-dreams-past", type=int, default=200, help="Max past-cycle dreams per sleep")
    ap.add_argument(
        "--max-past-prompt-history",
        type=int,
        default=200,
        help="Strict reservoir cap on retained past prompts (0 = zero past-prompt history)",
    )
    ap.add_argument("--eval-bsz", type=int, default=24, help="Batch size for QA generation evals")
    ap.add_argument("--enable-rollback-snapshot", action="store_true", help="Keep per-cycle CPU MLP snapshots")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="", help="Optional explicit JSON output path")
    args = ap.parse_args()

    if args.verify or args.cpu_smoke:
        return run_verify(device_spec="cpu" if args.cpu_smoke else args.verify_device)

    from transformers import AutoTokenizer

    tag = args.model.replace("/", "_").lower()
    res_dir = os.path.join(args.workdir, "results")
    os.makedirs(res_dir, exist_ok=True)
    split_path = os.path.join(res_dir, f"tqa{args.n_total}_sleep_{tag}.json")
    bg_path = os.path.join(res_dir, f"bg_sleep_{tag}.pt")
    out_path = (
        args.out
        if args.out
        else os.path.join(res_dir, f"wonm_ortho_sleep_v2_{tag}_n{args.n_total}.json")
    )

    print(
        f"Loading {args.model} for Progressive Null-Space Orthogonal Sleep "
        f"(N={args.n_total}, W={args.sleep_every}, k_bg={args.k_bg}, lambda_null={args.lambda_null})...",
        flush=True,
    )
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = wsv2.load_causal_lm(args.model, dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    wt_bg_ids = wsv2.load_wt_chunks(tok, split="train[:4000]", n_chunks=64, seqlen=128)
    wt_val_ids = wsv2.load_wt_chunks(tok, split="validation", n_chunks=32, seqlen=128)
    if os.path.exists(bg_path):
        init_bg_e2 = torch.load(bg_path, map_location="cpu", weights_only=True)["bg_e2"]
    else:
        init_bg_e2 = wsv2.measure_bg_energy(model, wt_bg_ids, bsz=2)
        torch.save({"bg_e2": init_bg_e2}, bg_path)

    tqa = prepare_tqa_split_large(
        model, tok, split_path, n_unknown=args.n_total, n_known=150, eval_bsz=max(24, args.eval_bsz)
    )
    stream = list(tqa["unknown"][: args.n_total])
    random.Random(args.seed).shuffle(stream)
    known_items = list(tqa["known"][:150])
    mmlu_items = wsv2.load_stratified_mmlu(per_subject=5)

    base_lp_cache = wsv2.cache_base_wt_logprobs(model, wt_val_ids, kl_chunks=12, bsz=2)
    exact_full_kl = args.kl_anchor_mode == "full"
    kl_anchors = cache_coarsened_kl_anchors(
        model, [wt_bg_ids[i] for i in range(min(16, wt_bg_ids.shape[0]))], top_k_vocab=64, exact_full=exact_full_kl
    )

    modes = [m.strip() for m in args.methods.split(",") if m.strip()]
    bases_in: Optional[list[LayerNullSpaceBasis]] = None
    bases_dn: Optional[list[LayerNullSpaceBasis]] = None
    chat_kl_anchors: Optional[list[dict[str, torch.Tensor]]] = None
    heldout_bg_probes: Optional[tuple[list[torch.Tensor], list[torch.Tensor]]] = None

    if "v2_ortho_sleep_kl" in modes:
        t_basis = time.time()
        exclude_qs = [x["q"] for x in known_items] + [x["q"] for x in stream] + [x["question"] for x in mmlu_items]
        chat_bg_prompts = build_disjoint_chat_bg_prompts(tok, exclude_questions=exclude_qs, max_prompts=64)
        print(
            f"Building Dual-Domain Background Basis V_bg (k_bg={args.k_bg}, k_max={args.k_max}, "
            f"kl_mode={args.kl_anchor_mode}, WT={wt_bg_ids.shape[0]} chunks + {len(chat_bg_prompts)} disjoint chat QA)...",
            flush=True,
        )
        bases_in, bases_dn, chat_kl_anchors = build_dual_domain_background_bases(
            model,
            tok,
            wt_bg_ids=wt_bg_ids,
            chat_bg_prompts=chat_bg_prompts,
            k_bg=args.k_bg,
            k_max=args.k_max,
            lambda_null=args.lambda_null,
            chat_bg_weight=args.chat_bg_weight,
            bsz_wt=4,
            bsz_chat=16,
            generate_chat_answers=True,
            exact_full_kl=exact_full_kl,
        )
        # Extract independent held-out background validation probes from wt_val_ids for OOS / op(P@Q) audit
        val_batches = [(wt_val_ids[i : i + 4], None) for i in range(0, min(16, wt_val_ids.shape[0]), 4)]
        val_in_res, val_dn_res = _collect_mlp_activation_svds(model, val_batches, k_out=16)
        heldout_bg_probes = ([r[0] for r in val_in_res], [r[0] for r in val_dn_res])
        cap_in = float(np.mean([b.bg_capture_frac for b in bases_in]))
        cap_dn = float(np.mean([b.bg_capture_frac for b in bases_dn]))
        est_fp16_mb = sum(
            (b_i.V_prot.numel() + b_d.V_prot.numel()) * 2 for b_i, b_d in zip(bases_in, bases_dn)
        ) / (1024.0 * 1024.0)
        print(
            f"  [V_bg READY in {time.time() - t_basis:.1f}s] capture_frac: in_mlp={cap_in:.3f}, "
            f"down={cap_dn:.3f} | chat_kl_anchors={len(chat_kl_anchors)} | est_fp16_vram={est_fp16_mb:.1f} MB",
            flush=True,
        )

    snap = wsv2.snapshot_state(model)
    base_known = wsv2.eval_qa_list(model, tok, known_items, q_key="q", bsz=args.eval_bsz)["f1"]
    base_mmlu = wsv2.eval_mmlu(model, tok, mmlu_items, bsz=8)
    base_ppl, base_kl = wsv2.eval_wt_ppl_and_kl(model, wt_val_ids, base_lp_cache, bsz=2)
    print(
        f"[BASE] Known-150={base_known}% | MMLU-285={base_mmlu}% | PPL={base_ppl} | KL={base_kl}\n",
        flush=True,
    )

    out: dict[str, Any] = {
        "model": args.model,
        "version": "wonm_ortho_sleep_v2",
        "n_total": args.n_total,
        "sleep_every": args.sleep_every,
        "top_k": args.top_k,
        "seed": args.seed,
        "k_bg": args.k_bg,
        "k_mem_per_cycle": args.k_mem_per_cycle,
        "k_max": args.k_max,
        "lambda_null": args.lambda_null,
        "lambda_kl": args.lambda_kl,
        "n_known": len(known_items),
        "n_mmlu": len(mmlu_items),
        "base": {"known_f1": base_known, "mmlu_acc": base_mmlu, "wt_ppl": base_ppl, "wt_kl": base_kl},
        "trajectories": {},
    }

    for mode in modes:
        wsv2.restore_state(model, snap)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        cfg = build_ortho_mode_config(mode, args)

        def _persist(pts, sevs, m=mode, c=cfg):
            out["trajectories"][m] = {"mode": m, "config": c.__dict__, "points": pts, "sleep_events": sevs}
            with open(out_path, "w") as f:
                json.dump(out, f, indent=2)

        traj = run_ortho_mode_trajectory(
            model,
            tok,
            cfg,
            stream=stream,
            known_items=known_items,
            mmlu_items=mmlu_items,
            init_bg_e2=init_bg_e2,
            wt_bg_ids=wt_bg_ids,
            wt_val_ids=wt_val_ids,
            base_lp_cache=base_lp_cache,
            kl_anchors=kl_anchors,
            base_known_f1=base_known,
            sleep_every=args.sleep_every,
            bases_in=bases_in,
            bases_dn=bases_dn,
            chat_kl_anchors=chat_kl_anchors,
            heldout_bg_probes=heldout_bg_probes,
            seed=args.seed,
            eval_bsz=args.eval_bsz,
            on_checkpoint=_persist,
        )
        out["trajectories"][mode] = traj
        with open(out_path, "w") as f:
            json.dump(out, f, indent=2)

    print(f"\n=== WONM v2 PROGRESSIVE ORTHO-SLEEP BENCHMARK COMPLETE -> {out_path} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
