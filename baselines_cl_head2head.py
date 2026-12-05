#!/usr/bin/env python3
"""
WONM v2 Head-to-Head Continual Learning & Model Editing Baselines
(`baselines_cl_head2head.py`)
=================================================================

Matched-stream comparison of continual learning and model editing baselines against Dual-Domain Null-Space `Ortho-Sleep-WONM`
on the EXACT SAME sequential TriviaQA stream (N = 1,000 to 3,000, W = 250 or 500),
evaluating identical metrics at every cycle boundary:
  - NEW F1 (cumulative + per-cycle `cycle1_f1..cycleK_f1` + early/late F1)
  - Known-150 F1 & forgetting %
  - MMLU-285 accuracy
  - WikiText-103 PPL & Exact Full-Vocab KL vs base model
  - Persistent method tensor and UTF-8 payload bytes and peak allocated GPU memory

All 5 comparators maintain a FIXED model parameter count after every cycle (all
adapters merged cleanly into weights) and undergo exact bitwise restore between arms:
  1. `ewc_online`:       Online Diagonal Fisher EWC (Kirkpatrick et al. 2017; Schwarz et al.
                         ICML 2018) on MLP weights with calibrated dual-domain WikiText+Chat
                         Fisher F_bg, online cycle Fisher accumulation (gamma_ewc * F + F_c),
                         and hook-streamed updates (zero GPU optimizer-state bloat + unbiased
                         stochastic rounding in BF16).
  2. `o_lora`:           Orthogonal LoRA (Wang et al., EMNLP 2023): per-cycle MLP LoRA
                         adapters trained with exact subspace orthogonality penalty
                         lambda_ortho * sum(abs(A_t A_{<t}^T)) against all prior task
                         subspaces A_{<t}, merged cleanly into weights at cycle end.
  3. `replay_lora`:      Experience-Replay LoRA with matched bounded reservoir replay buffer
                         (default 200 past QA items, matched to Ortho-Sleep's past prompt cap)
                         + matched rank + exact dual-domain coarsened KL anchor (lambda_kl=5.0),
                         merged cleanly into weights at cycle end.
  4. `seq_mlp_edit`:     Sequential Batch Least-Squares W_down Key-Value Editing in the
                         ROME/MEMIT family (Meng et al., ICLR 2023) with exact Woodbury
                         covariance regularization C_0 = I + V_bg^T diag(alpha) V_bg
                         and multi-layer residual spreading across mid-upper MLP down_proj layers.
  5. `v2_ortho_sleep_kl`: Dual-Domain Progressive Null-Space `Ortho-Sleep-WONM` (reusing
                         `ortho_sleep_wonm.py` directly on the identical stream & bases).

Select hyperparameters with equal trial counts per arm on --pilot-after FINAL_N, save each
trial with --out and freeze the selection before evaluating the final stream. The EWC
background prior and QA-specific MEMIT target position are benchmark adaptations.

Fast CPU verification (all 5 arms + Fisher/O-LoRA/Replay/MEMIT math audits + bitwise restore):
  python3 baselines_cl_head2head.py --self-test

Full GPU head-to-head run:
  python3 baselines_cl_head2head.py --model Qwen/Qwen3-4B --workdir wonm-v2 --n-total 1000 --sleep-every 250
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
import time
import types
from typing import Any, Callable, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Reuse proven engines & evaluators from sibling scripts (strictly inside wonm-v2/)
_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import ortho_sleep_wonm as osw  # noqa: E402
import wonm_sleep_v2 as wsv2  # noqa: E402


# ---------------------------------------------------------------------------
# Shared Utilities: Batch Packing, Stochastic BF16 Rounding, MLP Targets
# ---------------------------------------------------------------------------
def restore_benchmark_state(model: nn.Module, snapshot: dict[str, torch.Tensor]) -> None:
    """Reset a frozen evaluation model. Check persistent parameters and buffers bytewise."""
    wsv2.restore_state(model, snapshot)
    current = model.state_dict()
    if current.keys() != snapshot.keys():
        raise RuntimeError("Arm changed model state keys")
    for name, actual in current.items():
        ref = snapshot[name]
        if (actual.dtype != ref.dtype or actual.shape != ref.shape or
                not torch.equal(actual.cpu().contiguous().reshape(-1).view(torch.uint8),
                                ref.contiguous().reshape(-1).view(torch.uint8))):
            raise RuntimeError(f"Arm restore failed for {name}")
    model.eval().requires_grad_(False)
    model.zero_grad(set_to_none=True)


@torch.no_grad()
def cache_eval_reference(model, wt_ids, kl_chunks=12, bsz=2):
    """Keep FP32 teacher log probabilities so an unchanged model has zero self-KL."""
    model.eval()
    device = next(model.parameters()).device
    cache = []
    for batch in wt_ids[:kl_chunks].split(bsz):
        logits = model(input_ids=batch.to(device), use_cache=False).logits[:, :-1].float()
        cache.append(logits.log_softmax(-1).cpu())
    return cache


def _get_layers(model: nn.Module) -> nn.ModuleList:
    return wsv2.get_decoder_layers(model)


def _iter_mlp_targets(
    model: nn.Module,
    target_kind: str = "all",
) -> list[tuple[int, nn.Module, str, nn.Linear]]:
    """Return `(layer_idx, mlp_module, attr_name, linear)` for MLP projections."""
    layers = _get_layers(model)
    out: list[tuple[int, nn.Module, str, nn.Linear]] = []
    for li, layer in enumerate(layers):
        mlp = getattr(layer, "mlp", None) or getattr(layer, "feed_forward", None)
        gate_m, up_m, down_m = wsv2.get_mlp_projections(layer)
        if target_kind == "all":
            if gate_m is not None:
                gate_attr = "gate_proj" if hasattr(mlp, "gate_proj") else "w1"
                out.append((li, mlp, gate_attr, gate_m))
            if up_m is not None:
                up_attr = "up_proj" if hasattr(mlp, "up_proj") else "w3"
                out.append((li, mlp, up_attr, up_m))
        down_attr = "down_proj" if hasattr(mlp, "down_proj") else "w2"
        out.append((li, mlp, down_attr, down_m))
    return out


def _pad_id_of(tok) -> int:
    pid = getattr(tok, "pad_token_id", None)
    if pid is None:
        pid = getattr(tok, "eos_token_id", None)
    if isinstance(pid, (list, tuple)):
        pid = pid[0]
    return int(pid) if pid is not None else 0


def _pack_qa_batch(
    tok,
    items: list[dict[str, Any]],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode a list of QA dicts into right-padded `(input_ids, attention_mask, labels)`."""
    pad_id = _pad_id_of(tok)
    seqs: list[tuple[torch.Tensor, torch.Tensor]] = []
    for item in items:
        inp, lbl, _ = wsv2.encode_qa_pair(tok, item["q"], item["a"], device=torch.device("cpu"))
        seqs.append((inp.squeeze(0), lbl.squeeze(0)))
    max_len = max(int(s[0].numel()) for s in seqs)
    bsz = len(seqs)
    ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    mask = torch.zeros((bsz, max_len), dtype=torch.long)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long)
    for bi, (s_id, s_lb) in enumerate(seqs):
        L = int(s_id.numel())
        ids[bi, :L] = s_id
        mask[bi, :L] = 1
        labels[bi, :L] = s_lb
    return ids.to(device), mask.to(device), labels.to(device)


def _forward_with_mask_fallback(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    labels: Optional[torch.Tensor] = None,
):
    kwargs: dict[str, Any] = {"input_ids": input_ids, "use_cache": False}
    if attention_mask is not None:
        kwargs["attention_mask"] = attention_mask
    if labels is not None:
        kwargs["labels"] = labels
    try:
        return model(**kwargs)
    except TypeError as exc:
        if "unexpected keyword argument 'attention_mask'" not in str(exc):
            raise
        kwargs.pop("attention_mask", None)
        return model(**kwargs)


def _stochastic_round_to_dtype(
    x_fp32: torch.Tensor,
    target_dtype: torch.dtype,
    gen: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """
    Exact unbiased bit-level stochastic rounding for FP32 -> BF16 (prevents small-LR
    weight-update underflow in BF16 without requiring FP32 master weight copies in VRAM).
    """
    if target_dtype != torch.bfloat16:
        return x_fp32.to(target_dtype)
    x_c = x_fp32.contiguous()
    bits = x_c.view(torch.int32)
    rand_u16 = torch.randint(
        0, 1 << 16, bits.shape, device=bits.device, dtype=torch.int32, generator=gen
    )
    finite = torch.isfinite(x_c)
    rounded_bits = (bits + rand_u16) & (~0xFFFF)
    rounded = rounded_bits.view(torch.float32).to(torch.bfloat16)
    return torch.where(finite, rounded, x_c.to(torch.bfloat16))


def _set_grad_checkpointing(model: nn.Module, enabled: bool) -> None:
    if enabled:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.gradient_checkpointing_disable()


def _update_reservoir(
    buf: list[dict[str, Any]],
    new_items: list[dict[str, Any]],
    capacity: int,
    total_seen_before: int,
    rng: random.Random,
) -> int:
    """Exact Vitter Algorithm-R bounded reservoir sampling."""
    seen = total_seen_before
    for item in new_items:
        seen += 1
        if capacity <= 0:
            continue
        if len(buf) < capacity:
            buf.append({"q": item["q"], "a": item["a"]})
        else:
            j = rng.randrange(seen)
            if j < capacity:
                buf[j] = {"q": item["q"], "a": item["a"]}
    return seen


def kl_anchor_bytes(anchors):
    return sum(t.numel() * t.element_size() for anchor in anchors for t in anchor.values()
               if isinstance(t, torch.Tensor))


def _sum_aux_components(storage: dict[str, int]) -> int:
    return sum(value for name, value in storage.items()
               if name.endswith("_bytes") and name != "total_aux_bytes")


def account_ortho_checkpoints(points, events, bg_e2, anchor_bytes):
    """Complete the shared controller's ledger at pre-Sleep points and post-Sleep events."""
    if not points:
        return
    initial = points[0]["storage"]["basis_master_fp32_bytes"]
    # Persistent per-slot tensors: bg, initial bg, mem, delta, stream (FP32),
    # current and lifetime usage (int32), hub and memory shields (bool).
    routing = bg_e2.numel() * (5 * 4 + 2 * 4 + 2) + bg_e2.shape[0] * 4

    def complete(entry, previous):
        ledger = entry["storage"]
        # The controller reports the projected size of a Sleep-time cast of
        # V_prot and w_prot alongside its persistent FP32 masters. Incremental
        # callbacks revisit earlier records after their estimate has been moved.
        if "basis_runtime_bytes" in ledger:
            workspace = entry.setdefault("sleep_workspace_estimate", {})
            workspace["basis_runtime_bytes"] = ledger.pop("basis_runtime_bytes")
        ledger.update(kl_anchor_bytes=anchor_bytes, routing_tensor_bytes=routing,
                      basis_backup_bytes=initial + previous)
        ledger["total_aux_bytes"] = _sum_aux_components(ledger)

    for i, point in enumerate(points):
        complete(point, points[max(i - 1, 0)]["storage"]["basis_master_fp32_bytes"])
    for event, point in zip(events, points):
        complete(event, point["storage"]["basis_master_fp32_bytes"])


def _qa_buffer_bytes(items: list[dict[str, Any]]) -> int:
    return sum(len(x["q"].encode("utf-8")) + len(x["a"].encode("utf-8")) for x in items)


# ---------------------------------------------------------------------------
# Baseline 1: Online Diagonal Fisher EWC (`ewc_online`)
#   Kirkpatrick et al. (PNAS 2017) + Schwarz et al. (ICML 2018 Online EWC)
# ---------------------------------------------------------------------------
@dataclass
class OnlineEWCConfig:
    ewc_lambda: float = 1.0
    ewc_gamma: float = 0.90
    ewc_lr: float = 0.02
    ewc_epochs: int = 3
    ewc_bsz: int = 4
    ewc_grad_clip: float = 1.0
    ewc_targets: str = "all"       # all (gate+up+down) | down
    fisher_wt_chunks: int = 16
    fisher_chat_prompts: int = 32
    fisher_cycle_samples: int = 64
    grad_ckpt: bool = True


def _estimate_diagonal_fisher(
    model: nn.Module,
    targets: list[tuple[int, nn.Module, str, nn.Linear]],
    batches: list[tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]],
) -> list[torch.Tensor]:
    """
    Estimate mean squared per-sequence score (summed answer log likelihood) using
    post-accumulate-grad hooks so at most ONE layer's gradient exists in VRAM at a time.
    Returns list of CPU tensors aligned with `targets`.
    """
    device = next(model.parameters()).device
    was_training = model.training
    for p in model.parameters():
        p.requires_grad_(False)

    f_acc = [torch.zeros_like(mod.weight, device="cpu", dtype=torch.float32)
             for _, _, _, mod in targets]
    hooks = []
    n_valid = 0

    try:
        for idx_t, (_li, _mlp, _attr, mod) in enumerate(targets):
            mod.weight.requires_grad_(True)

            def mk_hook(ti: int):
                def _gh(p: torch.Tensor) -> None:
                    if p.grad is not None:
                        g2 = p.grad.detach().float().square().to(device="cpu", dtype=f_acc[ti].dtype)
                        f_acc[ti].add_(g2)
                        p.grad = None
                return _gh

            hooks.append(mod.weight.register_post_accumulate_grad_hook(mk_hook(idx_t)))

        model.eval()
        for ids, mask, labels in batches:
            for row in range(len(ids)):
                row_labels = labels[row:row + 1].to(device)
                n_tokens = int((row_labels[:, 1:] != -100).sum())
                if n_tokens == 0:
                    raise ValueError("Empty supervised sequence in Fisher calibration")
                out = _forward_with_mask_fallback(
                    model, ids[row:row + 1].to(device),
                    attention_mask=mask[row:row + 1].to(device) if mask is not None else None,
                    labels=row_labels,
                )
                score = out.loss.float() * n_tokens
                if not torch.isfinite(score):
                    raise FloatingPointError("Nonfinite Fisher calibration loss")
                score.backward()
                del out, score
                n_valid += 1
    finally:
        for h in hooks:
            h.remove()
        for p in model.parameters():
            p.requires_grad_(False)
            p.grad = None
        model.train(was_training)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if not n_valid:
        raise ValueError("No Fisher calibration sequences")
    denom = float(n_valid)
    for t in f_acc:
        t.div_(denom)
    return f_acc


def _normalize_fisher_list(f_list: list[torch.Tensor]) -> tuple[list[torch.Tensor], float]:
    """Scale diagonal Fisher so global mean equals 1.0 (scale-invariant ewc_lambda across models)."""
    tot_sum = 0.0
    tot_n = 0
    for f in f_list:
        tot_sum += float(f.float().sum().item())
        tot_n += int(f.numel())
    mean_f = tot_sum / max(1, tot_n)
    scale = max(mean_f, 1e-12)
    if not math.isfinite(mean_f) or mean_f <= 0:
        raise FloatingPointError("Degenerate empirical Fisher")
    for f in f_list:
        f.div_(scale)
    return f_list, mean_f


def compute_ewc_quadratic_penalty(
    targets: list[tuple[int, nn.Module, str, nn.Linear]],
    fisher_cpu: list[torch.Tensor],
    anchor_cpu: list[torch.Tensor],
    ewc_lambda: float,
) -> float:
    """Exact scalar EWC quadratic penalty (lambda / 2) * sum_i F_i * (W_i - W*_i)^2."""
    total = 0.0
    with torch.no_grad():
        for (_li, _mlp, _attr, mod), f_c, w0_c in zip(targets, fisher_cpu, anchor_cpu):
            w = mod.weight.detach().to("cpu", dtype=torch.float32)
            diff = w - w0_c.float()
            total += float((f_c.float() * diff.square()).sum().item())
    return 0.5 * float(ewc_lambda) * total


def _build_bg_fisher_batches(
    model: nn.Module,
    tok,
    wt_bg_ids: torch.Tensor,
    chat_bg_prompts: list[str],
    max_wt: int,
    max_chat: int,
    eval_bsz: int = 8,
) -> list[tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]]:
    """Build unlabeled WikiText + self-generated disjoint Chat batches for F_bg calibration."""
    batches: list[tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]] = []
    n_wt = min(int(wt_bg_ids.shape[0]), max_wt)
    for i in range(0, n_wt, 2):
        chunk = wt_bg_ids[i : min(n_wt, i + 2)].cpu()
        batches.append((chunk, None, chunk.clone()))

    chat_slice = chat_bg_prompts[:max_chat]
    if chat_slice:
        preds = wsv2.batched_generate(model, tok, chat_slice, max_new_tokens=16, bsz=eval_bsz)
        eos = tok.eos_token or ""
        for p_txt, ans in zip(chat_slice, preds):
            p_ids = tok(p_txt, add_special_tokens=False).input_ids
            if not ans.strip():
                continue
            full_ids = tok(p_txt + ans.strip() + eos, add_special_tokens=False).input_ids
            if len(full_ids) <= max(1, len(p_ids)):
                continue
            inp = torch.tensor([full_ids], dtype=torch.long)
            lbl = inp.clone()
            lbl[:, : min(len(p_ids), len(full_ids) - 1)] = -100
            mask = torch.ones_like(inp)
            batches.append((inp, mask, lbl))
    return batches


def run_ewc_online_trajectory(
    model: nn.Module,
    tok,
    stream: list[dict[str, Any]],
    known_items: list[dict[str, Any]],
    mmlu_items: list[dict[str, Any]],
    wt_bg_ids: torch.Tensor,
    chat_bg_prompts: list[str],
    wt_val_ids: torch.Tensor,
    base_lp_cache: list[torch.Tensor],
    base_known_f1: float,
    cfg: OnlineEWCConfig,
    sleep_every: int,
    seed: int = 42,
    eval_bsz: int = 24,
    on_checkpoint: Optional[Callable[[list[dict[str, Any]], list[dict[str, Any]]], None]] = None,
) -> dict[str, Any]:
    """
    Online diagonal empirical-Fisher EWC (Kirkpatrick et al. 2017; Schwarz et al. 2018):
      - Calibrates dual-domain diagonal Fisher F_0 = F_bg on WikiText + disjoint Chat.
      - For each cycle, takes a clipped CE step and applies the proximal operator
        for the EWC quadratic, streamed via post-accumulate-grad hooks
        with unbiased stochastic rounding in BF16.
      - At cycle end: computes cycle Fisher F_c on cycle c data and consolidates online:
            F^* <- gamma_ewc * F^* + F_c,   W^* <- W_c.
    """
    device = next(model.parameters()).device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t_start = time.time()
    rng = random.Random(seed)
    sr_gen = torch.Generator(device=device).manual_seed(seed + 777)
    targets = _iter_mlp_targets(model, target_kind=cfg.ewc_targets)
    if cfg.ewc_lr <= 0 or cfg.ewc_lambda < 0 or not 0 <= cfg.ewc_gamma <= 1:
        raise ValueError("Invalid EWC learning rate, strength or decay")

    use_gc = bool(cfg.grad_ckpt and device.type == "cuda")
    if use_gc:
        _set_grad_checkpointing(model, True)

    try:
        # 1. Calibrate background diagonal Fisher F_bg on WikiText + disjoint Chat
        t_f0 = time.time()
        bg_batches = _build_bg_fisher_batches(
            model, tok, wt_bg_ids, chat_bg_prompts, cfg.fisher_wt_chunks, cfg.fisher_chat_prompts, eval_bsz=eval_bsz
        )
        f_bg_raw = _estimate_diagonal_fisher(model, targets, bg_batches)
        fisher_cpu, bg_f_mean = _normalize_fisher_list(f_bg_raw)
        anchor_cpu = [
            mod.weight.detach().to(device="cpu", copy=True)
            for _, _, _, mod in targets
        ]
        fisher_bytes = sum(t.numel() * t.element_size() for t in fisher_cpu)
        anchor_bytes = sum(t.numel() * t.element_size() for t in anchor_cpu)
        print(
            f"\n=== BASELINE: ewc_online (N={len(stream)}, W={sleep_every}, targets={cfg.ewc_targets}, "
            f"lambda={cfg.ewc_lambda}, gamma={cfg.ewc_gamma}, lr={cfg.ewc_lr}, "
            f"F_bg_mean={bg_f_mean:.3e}, aux={(fisher_bytes + anchor_bytes) / 1e6:.1f}MB, "
            f"cal={time.time() - t_f0:.1f}s) ===",
            flush=True,
        )

        points: list[dict[str, Any]] = []
        cycle_events: list[dict[str, Any]] = []
        n_total = len(stream)

        for c_start in range(0, n_total, sleep_every):
            c_end = min(n_total, c_start + sleep_every)
            c_idx = (c_start // sleep_every) + 1
            cyc_items = list(stream[c_start:c_end])
            t_c0 = time.time()

            # Fixed questions and tokens before/after training; CE measured in FP32.
            probe = _pack_qa_batch(tok, cyc_items[:min(8, len(cyc_items))], device)
            @torch.no_grad()
            def probe_ce():
                model.eval()
                ids, mask, labels = probe
                logits = _forward_with_mask_fallback(model, ids, mask).logits[:, :-1].float()
                return F.cross_entropy(logits.flatten(0, 1), labels[:, 1:].reshape(-1)).item()
            cycle_ce_before = probe_ce()

            was_training = model.training
            for p in model.parameters():
                p.requires_grad_(False)
            hooks = []
            step_state = {"loss_first": None, "loss_last": 0.0, "n_steps": 0, "n_clipped": 0}

            try:
                for ti, (_li, _mlp, _attr, mod) in enumerate(targets):
                    mod.weight.requires_grad_(True)

                    def mk_step_hook(idx_t: int):
                        def _gh(p: torch.Tensor) -> None:
                            if p.grad is None:
                                return
                            with torch.no_grad():
                                g_task = p.grad.detach().float()
                                p.grad = None
                                f_dev = fisher_cpu[idx_t].to(device=p.device, dtype=torch.float32)
                                w0_dev = anchor_cpu[idx_t].to(device=p.device, dtype=torch.float32)
                                w_f = p.data.float()
                                g_norm = float(g_task.norm())
                                if not math.isfinite(g_norm):
                                    raise FloatingPointError("Nonfinite EWC gradient")
                                if cfg.ewc_grad_clip > 0 and g_norm > cfg.ewc_grad_clip:
                                    g_task.mul_(cfg.ewc_grad_clip / g_norm)
                                    step_state["n_clipped"] += 1
                                # Proximal SGD solves the diagonal quadratic exactly. Its
                                # shrinkage is bounded even on high-Fisher coordinates.
                                strength = cfg.ewc_lr * cfg.ewc_lambda * f_dev
                                step = (cfg.ewc_lr * g_task + strength * (w_f - w0_dev)) / (1 + strength)
                                updated = _stochastic_round_to_dtype(w_f - step, p.dtype, gen=sr_gen)
                                if not updated.isfinite().all():
                                    raise FloatingPointError("Nonfinite EWC weight")
                                p.copy_(updated)
                        return _gh

                    hooks.append(mod.weight.register_post_accumulate_grad_hook(mk_step_hook(ti)))

                model.train()
                for _ep in range(cfg.ewc_epochs):
                    order = list(cyc_items)
                    rng.shuffle(order)
                    for b0 in range(0, len(order), cfg.ewc_bsz):
                        batch = order[b0 : b0 + cfg.ewc_bsz]
                        ids, mask, labels = _pack_qa_batch(tok, batch, device=device)
                        out = _forward_with_mask_fallback(model, ids, attention_mask=mask, labels=labels)
                        loss = out.loss
                        lv = float(loss.item())
                        if not math.isfinite(lv):
                            raise FloatingPointError("Nonfinite EWC training loss")
                        if step_state["loss_first"] is None:
                            step_state["loss_first"] = lv
                        step_state["loss_last"] = lv
                        loss.backward()
                        del out, loss
                        step_state["n_steps"] += 1
            finally:
                for h in hooks:
                    h.remove()
                for p in model.parameters():
                    p.requires_grad_(False)
                    p.grad = None
                model.train(was_training)
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            ewc_pen = compute_ewc_quadratic_penalty(targets, fisher_cpu, anchor_cpu, cfg.ewc_lambda)

            # Evaluate at cycle boundary BEFORE consolidating F_c (identical checkpoint semantics!)
            ev = wsv2.eval_sleep_checkpoint(
                model,
                tok,
                stream[:c_end],
                known_items,
                mmlu_items,
                wt_val_ids,
                base_lp_cache,
                base_known_f1,
                cycle_len=sleep_every,
                eval_bsz=eval_bsz,
            )
            peak_gb = (
                round(float(torch.cuda.max_memory_allocated() / 1e9), 2) if device.type == "cuda" else 0.0
            )
            storage = {
                "prompt_buffer_bytes": 0,
                "replay_buffer_bytes": 0,
                "fisher_bytes": fisher_bytes,
                "anchor_weight_bytes": anchor_bytes,
                "subspace_bytes": 0,
            }
            storage["total_aux_bytes"] = _sum_aux_components(storage)
            pt = {
                **ev,
                "peak_vram_gb": peak_gb,
                "storage": storage,
                "ewc_penalty": round(ewc_pen, 4),
                "elapsed_sec": round(time.time() - t_start, 1),
            }
            points.append(pt)
            cyc_str = " ".join(f"{k}={v:.1f}%" for k, v in pt["cycle_f1s"].items())
            print(
                f"  [ewc_online         t={c_end:4d}] NEW={pt['new_f1']:5.1f}% ({cyc_str}) | "
                f"Known={pt['known_f1']:5.1f}% ({pt['known_forget_pct']:+5.1f}%) | "
                f"MMLU={pt['mmlu_acc']:5.1f}% | PPL={pt['wt_ppl']:.2f} | KL={pt['wt_kl']:.5f} | "
                f"EWC_pen={ewc_pen:.2f} | VRAM={peak_gb:.2f}GB",
                flush=True,
            )

            # Online Fisher Consolidation for next cycle: F* <- gamma * F* + F_c, W* <- W_c
            f_c_mean = 0.0
            if c_end < n_total:
                sample_c = list(cyc_items)
                if len(sample_c) > cfg.fisher_cycle_samples:
                    sample_c = rng.sample(sample_c, cfg.fisher_cycle_samples)
                cyc_batches = [
                    _pack_qa_batch(tok, sample_c[i : i + 2], device=torch.device("cpu"))
                    for i in range(0, len(sample_c), 2)
                ]
                f_c_raw = _estimate_diagonal_fisher(model, targets, cyc_batches)
                f_c_norm, f_c_mean = _normalize_fisher_list(f_c_raw)
                for ti, (_li, _mlp, _attr, mod) in enumerate(targets):
                    fisher_cpu[ti].mul_(cfg.ewc_gamma).add_(f_c_norm[ti])
                    anchor_cpu[ti].copy_(mod.weight.detach())
                del f_c_raw, f_c_norm

            cycle_events.append({
                "cycle": c_idx,
                "kind": "ewc_online",
                "t_boundary": c_end,
                "n_opt_steps": step_state["n_steps"],
                "n_clipped": step_state["n_clipped"],
                "loss_first": round(step_state["loss_first"], 4) if step_state["loss_first"] is not None else 0.0,
                "loss_last": round(step_state["loss_last"], 4),
                "ewc_penalty": round(ewc_pen, 4),
                "probe_ce_before": cycle_ce_before,
                "probe_ce_after": probe_ce(),
                "background_fisher_raw_mean": bg_f_mean,
                "cycle_fisher_raw_mean": float(f_c_mean),
                "cycle_sec": round(time.time() - t_c0, 2),
            })
            if on_checkpoint is not None:
                on_checkpoint(points, cycle_events)
    finally:
        if use_gc:
            _set_grad_checkpointing(model, False)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "method": "ewc_online",
        "config": asdict(cfg),
        "points": points,
        "cycle_events": cycle_events,
        "final_storage": points[-1]["storage"] if points else {},
        "total_sec": round(time.time() - t_start, 1),
    }


# ---------------------------------------------------------------------------
# Baseline 2: Orthogonal LoRA (`o_lora`, Wang et al., EMNLP 2023)
# ---------------------------------------------------------------------------
@dataclass
class OLoRAConfig:
    rank: int = 16
    epochs: int = 3
    bsz: int = 4
    lr: float = 1e-3
    lambda_ortho: float = 0.50
    lambda_l2: float = 0.0
    grad_clip: float = 1.0
    targets: str = "all"
    grad_ckpt: bool = True


def _compute_olora_orth_loss_and_overlap(
    adapters: list[wsv2._LowRankLinearAdapter],
    prev_A_list: list[Optional[torch.Tensor]],
) -> tuple[torch.Tensor, float]:
    """
    Exact O-LoRA subspace orthogonality penalty (Wang et al., EMNLP 2023):
      L_orth = sum_l sum(abs(A_t^(l) (A_{<t}^(l))^T))
    Also computes normalized cosine overlap max_l || A_hat_t A_hat_{<t}^T ||_F / sqrt(r).
    """
    device = adapters[0].lora_A.device
    orth_loss = torch.zeros((), device=device, dtype=torch.float32)
    max_overlap = 0.0
    for ad, prev_a in zip(adapters, prev_A_list):
        if prev_a is None or prev_a.numel() == 0:
            continue
        p_dev = prev_a.to(device=device, dtype=torch.float32)
        prod = ad.lora_A @ p_dev.T  # [r_t, r_prev]
        orth_loss = orth_loss + prod.abs().sum()
        with torch.no_grad():
            a_norm = F.normalize(ad.lora_A.detach(), dim=-1)
            p_norm = F.normalize(p_dev, dim=-1)
            ov = float((a_norm @ p_norm.T).norm().item()) / math.sqrt(max(1, ad.lora_A.shape[0]))
            if ov > max_overlap:
                max_overlap = ov
    return orth_loss, max_overlap


def run_olora_trajectory(
    model: nn.Module,
    tok,
    stream: list[dict[str, Any]],
    known_items: list[dict[str, Any]],
    mmlu_items: list[dict[str, Any]],
    wt_val_ids: torch.Tensor,
    base_lp_cache: list[torch.Tensor],
    base_known_f1: float,
    cfg: OLoRAConfig,
    sleep_every: int,
    seed: int = 42,
    eval_bsz: int = 24,
    on_checkpoint: Optional[Callable[[list[dict[str, Any]], list[dict[str, Any]]], None]] = None,
) -> dict[str, Any]:
    """
    Canonical Orthogonal LoRA (Wang et al., EMNLP 2023):
      At each cycle t, installs fresh rank-r MLP LoRA adapters (A_t, B_t), optimizes
        L_CE(D_t) + lambda_ortho * sum_l sum(abs(A_t^(l) A_{<t}^(l)^T)) + lambda_l2 * (||A_t||_F + ||B_t||_F),
      merges B_t A_t cleanly into frozen weights (fixed parameter count!), and appends A_t to A_{<t}.
    """
    device = next(model.parameters()).device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t_start = time.time()
    rng = random.Random(seed)
    n_total = len(stream)
    base_targets = _iter_mlp_targets(model, target_kind=cfg.targets)
    prev_A_cpu: list[Optional[torch.Tensor]] = [None for _ in base_targets]

    print(
        f"\n=== BASELINE: o_lora (N={n_total}, W={sleep_every}, rank={cfg.rank}/cycle, "
        f"epochs={cfg.epochs}, lr={cfg.lr}, lambda_ortho={cfg.lambda_ortho}, lambda_l2={cfg.lambda_l2}) ===",
        flush=True,
    )

    points: list[dict[str, Any]] = []
    cycle_events: list[dict[str, Any]] = []
    use_gc = bool(cfg.grad_ckpt and device.type == "cuda")

    for c_start in range(0, n_total, sleep_every):
        c_end = min(n_total, c_start + sleep_every)
        c_idx = (c_start // sleep_every) + 1
        cyc_items = list(stream[c_start:c_end])
        t_c0 = time.time()

        torch.manual_seed(seed + 1000 * c_idx)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed + 1000 * c_idx)

        for p in model.parameters():
            p.requires_grad_(False)

        wrapped: list[tuple[nn.Module, str, wsv2._LowRankLinearAdapter]] = []
        adapters: list[wsv2._LowRankLinearAdapter] = []
        trainable_params: list[nn.Parameter] = []
        cur_targets = _iter_mlp_targets(model, target_kind=cfg.targets)

        was_training = model.training
        loss_first: Optional[float] = None
        loss_last = 0.0
        orth_loss_last = 0.0
        max_overlap_final = 0.0
        n_steps = 0

        try:
            for _li, mlp, attr, lin in cur_targets:
                ad = wsv2._LowRankLinearAdapter(lin, rank=cfg.rank)
                setattr(mlp, attr, ad)
                wrapped.append((mlp, attr, ad))
                adapters.append(ad)
                trainable_params.extend([ad.lora_A, ad.lora_B])

            if use_gc:
                _set_grad_checkpointing(model, True)

            opt = torch.optim.AdamW(trainable_params, lr=cfg.lr, weight_decay=0.0)
            model.train()

            for _ep in range(cfg.epochs):
                order = list(cyc_items)
                rng.shuffle(order)
                for b0 in range(0, len(order), cfg.bsz):
                    batch = order[b0 : b0 + cfg.bsz]
                    ids, mask, labels = _pack_qa_batch(tok, batch, device=device)
                    opt.zero_grad(set_to_none=True)
                    out = _forward_with_mask_fallback(model, ids, attention_mask=mask, labels=labels)
                    ce_loss = out.loss
                    lv = float(ce_loss.item())
                    if not math.isfinite(lv):
                        raise FloatingPointError("Nonfinite adapter training loss")

                    orth_t, ov = _compute_olora_orth_loss_and_overlap(adapters, prev_A_cpu)
                    l2_t = sum(
                        ad.lora_A.norm() + ad.lora_B.norm() for ad in adapters
                    )
                    total_loss = ce_loss + float(cfg.lambda_ortho) * orth_t + float(cfg.lambda_l2) * l2_t
                    total_loss.backward()
                    torch.nn.utils.clip_grad_norm_(trainable_params, cfg.grad_clip, error_if_nonfinite=True)
                    opt.step()

                    if loss_first is None:
                        loss_first = lv
                    loss_last = lv
                    orth_loss_last = float(orth_t.item())
                    max_overlap_final = ov
                    n_steps += 1
                    del out, ce_loss, total_loss, orth_t, l2_t

            opt.zero_grad(set_to_none=True)
            del opt

            # Final orthogonality audit before merge
            with torch.no_grad():
                orth_fin, max_overlap_final = _compute_olora_orth_loss_and_overlap(adapters, prev_A_cpu)
                orth_loss_last = float(orth_fin.item())

            # Merge adapters cleanly into base weights (fixed parameter count!) and save A_t into A_{<t}
            with torch.no_grad():
                for idx_a, (mlp, attr, ad) in enumerate(wrapped):
                    a_save = ad.lora_A.detach().to(device="cpu", dtype=torch.float32, copy=True)
                    if prev_A_cpu[idx_a] is None:
                        prev_A_cpu[idx_a] = a_save
                    else:
                        prev_A_cpu[idx_a] = torch.cat([prev_A_cpu[idx_a], a_save], dim=0)
                    base_mod = ad.merge_into_base()
                    setattr(mlp, attr, base_mod)
        finally:
            if use_gc:
                _set_grad_checkpointing(model, False)
            # Ensure adapters are unwrapped even on error
            for mlp, attr, ad in wrapped:
                if getattr(mlp, attr) is ad:
                    setattr(mlp, attr, ad.base)
            wrapped.clear()
            adapters.clear()
            trainable_params.clear()
            for p in model.parameters():
                p.requires_grad_(False)
                p.grad = None
            model.train(was_training)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        subspace_bytes = sum(t.numel() * t.element_size() for t in prev_A_cpu if t is not None)
        ev = wsv2.eval_sleep_checkpoint(
            model,
            tok,
            stream[:c_end],
            known_items,
            mmlu_items,
            wt_val_ids,
            base_lp_cache,
            base_known_f1,
            cycle_len=sleep_every,
            eval_bsz=eval_bsz,
        )
        peak_gb = (
            round(float(torch.cuda.max_memory_allocated() / 1e9), 2) if device.type == "cuda" else 0.0
        )
        storage = {
            "prompt_buffer_bytes": 0,
            "replay_buffer_bytes": 0,
            "fisher_bytes": 0,
            "anchor_weight_bytes": 0,
            "subspace_bytes": subspace_bytes,
        }
        storage["total_aux_bytes"] = _sum_aux_components(storage)
        pt = {
            **ev,
            "peak_vram_gb": peak_gb,
            "storage": storage,
            "olora_orth_loss": round(orth_loss_last, 6),
            "olora_max_subspace_overlap": round(max_overlap_final, 5),
            "elapsed_sec": round(time.time() - t_start, 1),
        }
        points.append(pt)
        cycle_events.append({
            "cycle": c_idx,
            "kind": "o_lora",
            "t_boundary": c_end,
            "n_opt_steps": n_steps,
            "loss_first": round(loss_first, 4) if loss_first is not None else 0.0,
            "loss_last": round(loss_last, 4),
            "orth_loss_last": round(orth_loss_last, 6),
            "max_subspace_overlap": round(max_overlap_final, 5),
            "cumulative_factor_rows": int(prev_A_cpu[0].shape[0]) if prev_A_cpu[0] is not None else 0,
            "cycle_sec": round(time.time() - t_c0, 2),
        })
        cyc_str = " ".join(f"{k}={v:.1f}%" for k, v in pt["cycle_f1s"].items())
        print(
            f"  [o_lora             t={c_end:4d}] NEW={pt['new_f1']:5.1f}% ({cyc_str}) | "
            f"Known={pt['known_f1']:5.1f}% ({pt['known_forget_pct']:+5.1f}%) | "
            f"MMLU={pt['mmlu_acc']:5.1f}% | PPL={pt['wt_ppl']:.2f} | KL={pt['wt_kl']:.5f} | "
            f"ov={max_overlap_final:.4f} | VRAM={peak_gb:.2f}GB",
            flush=True,
        )
        if on_checkpoint is not None:
            on_checkpoint(points, cycle_events)

    return {
        "method": "o_lora",
        "config": asdict(cfg),
        "points": points,
        "cycle_events": cycle_events,
        "final_storage": points[-1]["storage"] if points else {},
        "total_sec": round(time.time() - t_start, 1),
    }


# ---------------------------------------------------------------------------
# Baseline 3: Experience-Replay LoRA with Matched Buffer & KL Anchor (`replay_lora`)
# ---------------------------------------------------------------------------
@dataclass
class ReplayLoRAConfig:
    rank: int = 64
    epochs: int = 3
    bsz: int = 4
    lr: float = 1e-4
    lambda_kl: float = 5.0
    replay_buffer_size: int = 200
    max_replay_per_cycle: int = 200
    grad_clip: float = 1.0
    targets: str = "all"
    grad_ckpt: bool = True


def run_replay_lora_trajectory(
    model: nn.Module,
    tok,
    stream: list[dict[str, Any]],
    known_items: list[dict[str, Any]],
    mmlu_items: list[dict[str, Any]],
    wt_val_ids: torch.Tensor,
    base_lp_cache: list[torch.Tensor],
    kl_anchors: list[Any],
    chat_kl_anchors: Optional[list[Any]],
    base_known_f1: float,
    cfg: ReplayLoRAConfig,
    sleep_every: int,
    seed: int = 42,
    eval_bsz: int = 24,
    on_checkpoint: Optional[Callable[[list[dict[str, Any]], list[dict[str, Any]]], None]] = None,
) -> dict[str, Any]:
    """
    Experience-Replay LoRA matched to Ortho-Sleep-WONM:
      - Matched LoRA rank (default 64 on gate/up/down), matched epochs (default 3),
        matched bounded replay buffer capacity (default 200 past labeled QA pairs —
        strictly stronger supervision than unlabeled prompts!), AND identical dual-domain
        coarsened KL anchor (lambda_kl = 5.0).
      - Merged cleanly into base weights at every cycle boundary (fixed parameter count).
    """
    device = next(model.parameters()).device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t_start = time.time()
    rng = random.Random(seed)
    n_total = len(stream)
    replay_buf: list[dict[str, Any]] = []
    replay_seen_total = 0

    if cfg.lambda_kl > 0 and (not kl_anchors or not chat_kl_anchors):
        raise ValueError("Dual-domain Replay-LoRA requires both anchor pools")
    domains = (kl_anchors, chat_kl_anchors or [])
    # Same cycling schedule as Ortho-Sleep, including unequal pool lengths.
    all_anchors = [pool[i % len(pool)] for i in range(max(map(len, domains)))
                   for pool in domains if pool]
    anchor_bytes = sum(kl_anchor_bytes(pool) for pool in domains)


    print(
        f"\n=== BASELINE: replay_lora (N={n_total}, W={sleep_every}, rank={cfg.rank}, "
        f"epochs={cfg.epochs}, lr={cfg.lr}, lambda_kl={cfg.lambda_kl}, "
        f"buf_cap={cfg.replay_buffer_size}, anchors={len(all_anchors)}) ===",
        flush=True,
    )

    points: list[dict[str, Any]] = []
    cycle_events: list[dict[str, Any]] = []
    use_gc = bool(cfg.grad_ckpt and device.type == "cuda")

    for c_start in range(0, n_total, sleep_every):
        c_end = min(n_total, c_start + sleep_every)
        c_idx = (c_start // sleep_every) + 1
        cyc_items = list(stream[c_start:c_end])
        t_c0 = time.time()

        replay_sample = list(replay_buf)
        if len(replay_sample) > cfg.max_replay_per_cycle:
            replay_sample = rng.sample(replay_sample, cfg.max_replay_per_cycle)
        train_items = cyc_items + replay_sample

        torch.manual_seed(seed + 2000 * c_idx)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed + 2000 * c_idx)

        for p in model.parameters():
            p.requires_grad_(False)

        wrapped: list[tuple[nn.Module, str, wsv2._LowRankLinearAdapter]] = []
        trainable_params: list[nn.Parameter] = []
        cur_targets = _iter_mlp_targets(model, target_kind=cfg.targets)

        was_training = model.training
        loss_first: Optional[float] = None
        loss_last = 0.0
        kl_last = 0.0
        n_steps = 0

        try:
            for _li, mlp, attr, lin in cur_targets:
                ad = wsv2._LowRankLinearAdapter(lin, rank=cfg.rank)
                setattr(mlp, attr, ad)
                wrapped.append((mlp, attr, ad))
                trainable_params.extend([ad.lora_A, ad.lora_B])

            if use_gc:
                _set_grad_checkpointing(model, True)

            opt = torch.optim.AdamW(trainable_params, lr=cfg.lr, weight_decay=0.0)
            model.train()
            anchor_idx = 0

            for _ep in range(cfg.epochs):
                order = list(train_items)
                rng.shuffle(order)
                for b0 in range(0, len(order), cfg.bsz):
                    batch = order[b0 : b0 + cfg.bsz]
                    ids, mask, labels = _pack_qa_batch(tok, batch, device=device)
                    opt.zero_grad(set_to_none=True)
                    out = _forward_with_mask_fallback(model, ids, attention_mask=mask, labels=labels)
                    ce_loss = out.loss
                    lv = float(ce_loss.item())
                    if not math.isfinite(lv):
                        raise FloatingPointError("Nonfinite adapter training loss")
                    ce_loss.backward()
                    del out, ce_loss

                    if all_anchors and cfg.lambda_kl > 0.0:
                        anc = all_anchors[anchor_idx % len(all_anchors)]
                        anchor_idx += 1
                        kl_val, _tail = osw._eval_anchor_kl(
                            model, anc, device=device
                        )
                        kl_last = float(kl_val.item())
                        if not math.isfinite(kl_last):
                            raise FloatingPointError("Nonfinite replay KL")
                        (float(cfg.lambda_kl) * kl_val).backward()
                        del kl_val

                    torch.nn.utils.clip_grad_norm_(trainable_params, cfg.grad_clip, error_if_nonfinite=True)
                    opt.step()

                    if loss_first is None:
                        loss_first = lv
                    loss_last = lv
                    n_steps += 1

            opt.zero_grad(set_to_none=True)
            del opt

            with torch.no_grad():
                for mlp, attr, ad in wrapped:
                    base_mod = ad.merge_into_base()
                    setattr(mlp, attr, base_mod)
        finally:
            if use_gc:
                _set_grad_checkpointing(model, False)
            for mlp, attr, ad in wrapped:
                if getattr(mlp, attr) is ad:
                    setattr(mlp, attr, ad.base)
            wrapped.clear()
            trainable_params.clear()
            for p in model.parameters():
                p.requires_grad_(False)
                p.grad = None
            model.train(was_training)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # Update bounded labeled QA reservoir buffer after cycle completes
        replay_seen_total = _update_reservoir(
            replay_buf, cyc_items, cfg.replay_buffer_size, replay_seen_total, rng
        )
        buf_bytes = _qa_buffer_bytes(replay_buf)

        ev = wsv2.eval_sleep_checkpoint(
            model,
            tok,
            stream[:c_end],
            known_items,
            mmlu_items,
            wt_val_ids,
            base_lp_cache,
            base_known_f1,
            cycle_len=sleep_every,
            eval_bsz=eval_bsz,
        )
        peak_gb = (
            round(float(torch.cuda.max_memory_allocated() / 1e9), 2) if device.type == "cuda" else 0.0
        )
        storage = {
            "prompt_buffer_bytes": 0,
            "replay_buffer_bytes": buf_bytes,
            "replay_buffer_count": len(replay_buf),
            "fisher_bytes": 0,
            "anchor_weight_bytes": 0,
            "subspace_bytes": 0,
            "kl_anchor_bytes": anchor_bytes,
        }
        storage["total_aux_bytes"] = _sum_aux_components(storage)
        pt = {
            **ev,
            "peak_vram_gb": peak_gb,
            "storage": storage,
            "kl_anchor_last": round(kl_last, 5),
            "elapsed_sec": round(time.time() - t_start, 1),
        }
        points.append(pt)
        cycle_events.append({
            "cycle": c_idx,
            "kind": "replay_lora",
            "t_boundary": c_end,
            "n_train_items": len(train_items),
            "n_replay_items": len(replay_sample),
            "wt_anchor_steps": (anchor_idx + 1) // 2,
            "chat_anchor_steps": anchor_idx // 2,
            "n_opt_steps": n_steps,
            "loss_first": round(loss_first, 4) if loss_first is not None else 0.0,
            "loss_last": round(loss_last, 4),
            "kl_anchor_last": round(kl_last, 5),
            "cycle_sec": round(time.time() - t_c0, 2),
        })
        cyc_str = " ".join(f"{k}={v:.1f}%" for k, v in pt["cycle_f1s"].items())
        print(
            f"  [replay_lora        t={c_end:4d}] NEW={pt['new_f1']:5.1f}% ({cyc_str}) | "
            f"Known={pt['known_f1']:5.1f}% ({pt['known_forget_pct']:+5.1f}%) | "
            f"MMLU={pt['mmlu_acc']:5.1f}% | PPL={pt['wt_ppl']:.2f} | KL={pt['wt_kl']:.5f} | "
            f"buf={len(replay_buf)} ({buf_bytes}B) | VRAM={peak_gb:.2f}GB",
            flush=True,
        )
        if on_checkpoint is not None:
            on_checkpoint(points, cycle_events)

    return {
        "method": "replay_lora",
        "config": asdict(cfg),
        "points": points,
        "cycle_events": cycle_events,
        "final_storage": points[-1]["storage"] if points else {},
        "total_sec": round(time.time() - t_start, 1),
    }


# ---------------------------------------------------------------------------
# Baseline 4: Sequential Batch Least-Squares W_down Editing (ROME / MEMIT Family)
#   Meng et al. (NeurIPS 2022 ROME / ICLR 2023 MEMIT) with Exact Woodbury C_0^{-1}
# ---------------------------------------------------------------------------
@dataclass
class SeqMLPEditConfig:
    n_edit_layers: int = 6         # Contiguous mid-upper MLP down_proj band (standard MEMIT)
    layer_start_frac: float = 0.30 # Band start fraction (e.g. layers 11..16 on 36L Qwen3-4B)
    cov_lambda: float = 15000.0    # MEMIT covariance strength (scales C_0 = I + cov_lambda * V^T S_norm^2 V)
    z_steps: int = 16              # Target hidden-state optimization steps per fact
    z_lr: float = 0.50             # Adam LR for target residual delta_i
    z_max_norm_ratio: float = 0.75 # Clamp ||delta_i|| <= z_max_norm_ratio * ||h_i||
    z_weight_decay: float = 1e-3
    z_stop_loss: float = 0.05
    edit_chunk_size: int = 128     # Max facts per closed-form Woodbury solve


def solve_memit_woodbury_update(
    R: torch.Tensor,
    K: torch.Tensor,
    V_bg: torch.Tensor,
    s_bg: torch.Tensor,
    cov_lambda: float = 15000.0,
) -> tuple[torch.Tensor, float]:
    """
    Exact MEMIT closed-form batch least-squares update (Meng et al., ICLR 2023 Eq. 14):
      min_{dW}  0.5 || dW C_0^{1/2} ||_F^2 + 0.5 || dW K - R ||_F^2
    where C_0 = I + V_bg^T diag(alpha_i) V_bg  (alpha_i = cov_lambda * s_i^2 / median(s^2))
    is the chosen low-rank-plus-identity covariance model.

    With U = diag(sqrt(alpha)) V_bg, two FP64 Cholesky solves give
      C_0^{-1} K = K - U^T (I + U U^T)^{-1} U K
      dW = R (I_m + K^T C_0^{-1} K)^{-1} K^T C_0^{-1}
    Shapes: R [d_model, m], K [d_ff, m], V_bg [k_bg, d_ff], s_bg [k_bg].
    Returns `(delta_W [d_model, d_ff] in float32, relative_normal_eq_residual)`.
    """
    if not math.isfinite(cov_lambda) or cov_lambda < 0:
        raise ValueError("Covariance strength must be finite and nonnegative")
    R_d = R.to(torch.float64)
    K_d = K.to(torch.float64)
    V_d = V_bg.to(torch.float64)
    s2 = s_bg.to(torch.float64).square().clamp(min=0.0)
    if s2.numel() > 0 and float(s2.max().item()) > 0.0:
        pos = s2[s2 > 0]
        med_s2 = float(pos.median().item()) if pos.numel() > 0 else 1.0
        alpha = (float(cov_lambda) / max(med_s2, 1e-12)) * s2
    else:
        alpha = torch.zeros_like(s2)

    # Woodbury on the supplied (potentially quantized) factors. Assuming V V^T = I
    # can make the inverse indefinite precisely where the covariance is strongest.
    if V_d.numel() > 0:
        U = alpha.sqrt().unsqueeze(1) * V_d
        gram = U @ U.T
        gram.diagonal().add_(1)
        C0_inv_K = K_d - U.T @ torch.cholesky_solve(U @ K_d, torch.linalg.cholesky(gram))
    else:
        C0_inv_K = K_d

    m = K_d.shape[1]
    # M = I_m + K^T C_0^{-1} K  [m, m] (strictly SPD!)
    M = torch.eye(m, device=K_d.device, dtype=torch.float64) + K_d.T @ C0_inv_K
    # Solve M X = R^T  ->  X^T = R M^{-1}  [d_model, m]
    R_Minv = torch.cholesky_solve(R_d.T, torch.linalg.cholesky((M + M.T) * 0.5)).T
    delta_W_d = R_Minv @ C0_inv_K.T  # [d_model, d_ff]

    # Exact normal-equation residual check: || dW (C_0 + K K^T) - R K^T ||_F / || R K^T ||_F
    if V_d.numel() > 0:
        dW_C0 = delta_W_d + ((delta_W_d @ V_d.T) * alpha.unsqueeze(0)) @ V_d
    else:
        dW_C0 = delta_W_d
    lhs = dW_C0 + (delta_W_d @ K_d) @ K_d.T
    rhs = R_d @ K_d.T
    rel_res = float((lhs - rhs).norm().item()) / max(1e-12, float(rhs.norm().item()))
    if not math.isfinite(rel_res) or rel_res > 1e-5:
        raise FloatingPointError(f"Unreliable Woodbury solve, relative residual {rel_res:g}")
    return delta_W_d.to(torch.float32), rel_res


def _select_memit_band(n_layers: int, n_edit_layers: int, start_frac: float) -> list[int]:
    n_edit = max(1, min(n_layers, n_edit_layers))
    start = int(round(start_frac * n_layers))
    start = max(0, min(start, n_layers - n_edit))
    return list(range(start, start + n_edit))


def _optimize_memit_target_delta(
    model: nn.Module,
    target_layer: nn.Module,
    inp: torch.Tensor,
    labels: torch.Tensor,
    lookup_pos: int,
    cfg: SeqMLPEditConfig,
) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    """
    MEMIT Step 1 (Meng et al., ICLR 2023): optimize target residual vector `delta` added
    to `target_layer` output at token index `lookup_pos` so that answer NLL is minimized.
    Returns `(h_orig [d_model], delta [d_model], loss_before, loss_after)`.
    """
    device = inp.device
    was_training = model.training
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()

    captured_h: list[torch.Tensor] = []

    def _cap_hook(_m, _in, out):
        h = out[0] if isinstance(out, tuple) else out
        captured_h.append(h[:, lookup_pos, :].detach().float().squeeze(0).clone())
        return out

    h_handle = target_layer.register_forward_hook(_cap_hook)
    try:
        with torch.no_grad():
            loss_before = float(model(input_ids=inp, labels=labels, use_cache=False).loss.item())
    finally:
        h_handle.remove()

    if not captured_h or not math.isfinite(loss_before):
        model.train(was_training)
        raise FloatingPointError("Missing or nonfinite edit target")

    h_orig = captured_h[0]
    h_norm = max(1e-6, float(h_orig.norm().item()))
    max_delta_norm = float(cfg.z_max_norm_ratio) * h_norm
    delta = torch.zeros_like(h_orig, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=cfg.z_lr)

    def _inject_hook(_m, _in, out):
        if isinstance(out, tuple):
            h = out[0].clone()
            h[:, lookup_pos, :] = h[:, lookup_pos, :] + delta.to(h.dtype)
            return (h,) + out[1:]
        h = out.clone()
        h[:, lookup_pos, :] = h[:, lookup_pos, :] + delta.to(h.dtype)
        return h

    inj_handle = target_layer.register_forward_hook(_inject_hook)
    loss_after = loss_before
    try:
        for _st in range(cfg.z_steps):
            opt.zero_grad(set_to_none=True)
            loss_ce = model(input_ids=inp, labels=labels, use_cache=False).loss
            lv = float(loss_ce.item())
            if not math.isfinite(lv):
                raise FloatingPointError("Nonfinite edit target loss")
            loss_after = lv
            if lv < cfg.z_stop_loss:
                break
            reg = float(cfg.z_weight_decay) * (delta.norm() / h_norm).square()
            (loss_ce + reg).backward()
            if not torch.isfinite(delta.grad).all():
                raise FloatingPointError("Nonfinite edit target gradient")
            opt.step()
            with torch.no_grad():
                dn = float(delta.norm().item())
                if dn > max_delta_norm:
                    delta.mul_(max_delta_norm / max(dn, 1e-12))
        with torch.no_grad():
            loss_after = float(model(input_ids=inp, labels=labels, use_cache=False).loss)
            if not math.isfinite(loss_after):
                raise FloatingPointError("Nonfinite final edit target")
    finally:
        inj_handle.remove()
        model.train(was_training)

    return h_orig.detach(), delta.detach(), loss_before, loss_after


def run_seq_mlp_edit_trajectory(
    model: nn.Module,
    tok,
    stream: list[dict[str, Any]],
    known_items: list[dict[str, Any]],
    mmlu_items: list[dict[str, Any]],
    wt_val_ids: torch.Tensor,
    base_lp_cache: list[torch.Tensor],
    bases_dn: list[osw.LayerNullSpaceBasis],
    base_known_f1: float,
    cfg: SeqMLPEditConfig,
    sleep_every: int,
    seed: int = 42,
    eval_bsz: int = 24,
    on_checkpoint: Optional[Callable[[list[dict[str, Any]], list[dict[str, Any]]], None]] = None,
) -> dict[str, Any]:
    """
    Sequential Batch Least-Squares W_down Editing (ROME / MEMIT family, Meng et al. 2023):
      - Uses pretrained background key covariance C_0^(l) = I + cov_lambda * V_bg^T S_norm^2 V_bg
        (derived directly from the exact dual-domain streaming Gram-SVD basis `bases_dn`).
      - For each cycle batch (in sub-chunks <= `edit_chunk_size`):
          1. Optimizes target residual z_i* = h_i + delta_i at top edited layer `l_last`.
          2. Sequentially spreads remaining residuals across `l in [l_start .. l_last]`
             and applies exact Woodbury closed-form least-squares update to `W_down^(l)`.
    """
    device = next(model.parameters()).device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t_start = time.time()
    layers = _get_layers(model)
    band = _select_memit_band(len(layers), cfg.n_edit_layers, cfg.layer_start_frac)
    l_last = band[-1]
    n_total = len(stream)
    cov_bytes = sum(
        bases_dn[li].V_bg.numel() * bases_dn[li].V_bg.element_size()
        + bases_dn[li].S_bg.numel() * bases_dn[li].S_bg.element_size()
        for li in band
    )

    print(
        f"\n=== BASELINE: seq_mlp_edit (MEMIT-Woodbury, N={n_total}, W={sleep_every}, "
        f"band={band[0]}..{band[-1]} ({len(band)}L), cov_lambda={cfg.cov_lambda:.1f}, "
        f"z_steps={cfg.z_steps}, chunk={cfg.edit_chunk_size}, cov={cov_bytes / 1e6:.1f}MB) ===",
        flush=True,
    )

    points: list[dict[str, Any]] = []
    cycle_events: list[dict[str, Any]] = []

    for c_start in range(0, n_total, sleep_every):
        c_end = min(n_total, c_start + sleep_every)
        c_idx = (c_start // sleep_every) + 1
        cyc_items = list(stream[c_start:c_end])
        t_c0 = time.time()

        z_loss_b_list: list[float] = []
        z_loss_a_list: list[float] = []
        rel_residuals: list[float] = []
        dw_norms: list[float] = []
        applied_fit: list[float] = []

        for ch0 in range(0, len(cyc_items), cfg.edit_chunk_size):
            chunk = cyc_items[ch0 : ch0 + cfg.edit_chunk_size]
            encoded: list[tuple[torch.Tensor, torch.Tensor, int]] = []
            z_targets: list[torch.Tensor] = []

            # Step 1: Optimize target hidden states z_i* at top edited layer l_last
            for item in chunk:
                inp, lbl, p_end = wsv2.encode_qa_pair(tok, item["q"], item["a"], device=device)
                lookup_pos = max(0, min(int(p_end) - 1, int(inp.shape[1]) - 2))
                h0, delta_i, lb, la = _optimize_memit_target_delta(
                    model, layers[l_last], inp, lbl, lookup_pos, cfg
                )
                encoded.append((inp, lbl, lookup_pos))
                z_targets.append((h0 + delta_i).detach().cpu())
                z_loss_b_list.append(lb)
                z_loss_a_list.append(la)

            z_target_mat = torch.stack(z_targets, dim=1).to(device)  # [d_model, m]

            # Step 2: Spread remaining residuals across band layers l_start .. l_last
            for b_pos, li in enumerate(band):
                n_rem = len(band) - b_pos
                down_m = wsv2.get_down_proj(layers[li])
                ks_list: list[torch.Tensor] = []
                hs_top_list: list[torch.Tensor] = []

                with torch.no_grad():
                    cur_k: list[torch.Tensor] = []
                    cur_h: list[torch.Tensor] = []

                    def _k_hook(_m, inp_t, _out):
                        cur_k.append(inp_t[0][0].detach().float())

                    def _top_hook(_m, _in, out):
                        h = out[0] if isinstance(out, tuple) else out
                        cur_h.append(h[0].detach().float())
                        return out

                    hk_k = down_m.register_forward_hook(_k_hook)
                    hk_t = layers[l_last].register_forward_hook(_top_hook)
                    try:
                        for inp, _lbl, lpos in encoded:
                            cur_k.clear()
                            cur_h.clear()
                            model(input_ids=inp, use_cache=False)
                            ks_list.append(cur_k[0][lpos].clone())
                            hs_top_list.append(cur_h[0][lpos].clone())
                    finally:
                        hk_k.remove()
                        hk_t.remove()

                    K_mat = torch.stack(ks_list, dim=1)       # [d_ff, m]
                    H_cur = torch.stack(hs_top_list, dim=1)   # [d_model, m]
                    R_layer = (z_target_mat - H_cur) / float(n_rem)

                    v_bg = bases_dn[li].V_bg.to(device=device, dtype=torch.float32)
                    s_bg = bases_dn[li].S_bg.to(device=device, dtype=torch.float32)
                    delta_W, rel_res = solve_memit_woodbury_update(
                        R_layer, K_mat, v_bg, s_bg, cov_lambda=cfg.cov_lambda
                    )
                    w_new = (down_m.weight.float() + delta_W).to(down_m.weight.dtype)
                    if not torch.isfinite(w_new).all():
                        raise FloatingPointError("Nonfinite merged edit weight")
                    applied = w_new.float() - down_m.weight.float()
                    fit_error = (applied @ K_mat - R_layer).norm() / R_layer.norm().clamp_min(1e-12)
                    applied_fit.append(float(fit_error))
                    dw_norms.append(float(applied.norm()))
                    down_m.weight.copy_(w_new)
                    del applied, w_new
                    rel_residuals.append(rel_res)
                    del K_mat, H_cur, R_layer, delta_W, v_bg, s_bg

            if device.type == "cuda":
                torch.cuda.empty_cache()

        ev = wsv2.eval_sleep_checkpoint(
            model,
            tok,
            stream[:c_end],
            known_items,
            mmlu_items,
            wt_val_ids,
            base_lp_cache,
            base_known_f1,
            cycle_len=sleep_every,
            eval_bsz=eval_bsz,
        )
        peak_gb = (
            round(float(torch.cuda.max_memory_allocated() / 1e9), 2) if device.type == "cuda" else 0.0
        )
        storage = {
            "prompt_buffer_bytes": 0,
            "replay_buffer_bytes": 0,
            "fisher_bytes": 0,
            "anchor_weight_bytes": 0,
            "subspace_bytes": cov_bytes,
        }
        storage["total_aux_bytes"] = _sum_aux_components(storage)
        mean_res = float(np.mean(rel_residuals)) if rel_residuals else 0.0
        pt = {
            **ev,
            "peak_vram_gb": peak_gb,
            "storage": storage,
            "memit_mean_normal_eq_res": round(mean_res, 8),
            "elapsed_sec": round(time.time() - t_start, 1),
        }
        points.append(pt)
        cycle_events.append({
            "cycle": c_idx,
            "kind": "seq_mlp_edit",
            "t_boundary": c_end,
            "band": band,
            "z_loss_before_mean": round(float(np.mean(z_loss_b_list)), 4) if z_loss_b_list else 0.0,
            "z_loss_after_mean": round(float(np.mean(z_loss_a_list)), 4) if z_loss_a_list else 0.0,
            "mean_normal_eq_residual": mean_res,
            "mean_applied_key_relative_fit_error": float(np.mean(applied_fit)),
            "mean_layer_dw_fro": round(float(np.mean(dw_norms)), 4) if dw_norms else 0.0,
            "cycle_sec": round(time.time() - t_c0, 2),
        })
        cyc_str = " ".join(f"{k}={v:.1f}%" for k, v in pt["cycle_f1s"].items())
        print(
            f"  [seq_mlp_edit       t={c_end:4d}] NEW={pt['new_f1']:5.1f}% ({cyc_str}) | "
            f"Known={pt['known_f1']:5.1f}% ({pt['known_forget_pct']:+5.1f}%) | "
            f"MMLU={pt['mmlu_acc']:5.1f}% | PPL={pt['wt_ppl']:.2f} | KL={pt['wt_kl']:.5f} | "
            f"res={mean_res:.1e} | VRAM={peak_gb:.2f}GB",
            flush=True,
        )
        if on_checkpoint is not None:
            on_checkpoint(points, cycle_events)

    return {
        "method": "seq_mlp_edit",
        "config": asdict(cfg),
        "points": points,
        "cycle_events": cycle_events,
        "final_storage": points[-1]["storage"] if points else {},
        "total_sec": round(time.time() - t_start, 1),
    }


# ---------------------------------------------------------------------------
# Fast CPU Self-Test (--self-test): All 5 Arms + Mathematical Constraint Audits
# ---------------------------------------------------------------------------
def self_test_baselines() -> int:
    for dtype in (torch.bfloat16, torch.float32):
        _self_test_baselines_dtype(dtype)
    return 0


def _self_test_baselines_dtype(dtype: torch.dtype) -> int:
    t0 = time.perf_counter()
    print("=== WONM v2 Head-to-Head CL & Editing Baselines Self-Test (5 Arms) ===")
    torch.manual_seed(42)
    vocab = 96

    class _StubTok:
        eos_token = "</s>"
        eos_token_id = 1
        bos_token_id = 2
        pad_token_id = 0
        padding_side = "right"
        chat_template = None

        def _enc_one(self, s: str) -> list[int]:
            out: list[int] = []
            i = 0
            while i < len(s):
                if s[i : i + 4] == "</s>":
                    out.append(self.eos_token_id)
                    i += 4
                elif s[i] == "\n":
                    out.append(3)
                    i += 1
                else:
                    out.append(4 + (ord(s[i]) % (vocab - 6)))
                    i += 1
            return out[:128] if out else [4]

        def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
            return self._enc_one(s)

        def decode(self, ids, skip_special_tokens: bool = True) -> str:
            vals = ids.tolist() if isinstance(ids, torch.Tensor) else list(ids)
            chars: list[str] = []
            for v in vals:
                iv = int(v)
                if skip_special_tokens and iv in (0, 1, 2):
                    continue
                chars.append("\n" if iv == 3 else chr(97 + ((iv - 4) % 26)))
            return "".join(chars)

        def __call__(
            self,
            text,
            return_tensors=None,
            padding=False,
            truncation=False,
            max_length=128,
            add_special_tokens=False,
        ):
            if isinstance(text, str):
                ids = self._enc_one(text)[:max_length]
                if return_tensors == "pt":
                    return {"input_ids": torch.tensor([ids], dtype=torch.long)}
                return types.SimpleNamespace(input_ids=ids)
            seqs = [self._enc_one(t)[:max_length] for t in text]
            mlen = max(len(s) for s in seqs)
            padded = [
                ([self.pad_token_id] * (mlen - len(s)) + s)
                if self.padding_side == "left"
                else (s + [self.pad_token_id] * (mlen - len(s)))
                for s in seqs
            ]
            mask = [
                ([0] * (mlen - len(s)) + [1] * len(s))
                if self.padding_side == "left"
                else ([1] * len(s) + [0] * (mlen - len(s)))
                for s in seqs
            ]
            return {
                "input_ids": torch.tensor(padded, dtype=torch.long),
                "attention_mask": torch.tensor(mask, dtype=torch.long),
            }

    class _TinyMLP(nn.Module):
        def __init__(self, d: int, d_ff: int):
            super().__init__()
            self.gate_proj = nn.Linear(d, d_ff, bias=False)
            self.up_proj = nn.Linear(d, d_ff, bias=False)
            self.down_proj = nn.Linear(d_ff, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    class _TinyLayer(nn.Module):
        def __init__(self, d: int, d_ff: int):
            super().__init__()
            self.norm = nn.RMSNorm(d)
            self.mlp = _TinyMLP(d, d_ff)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.mlp(self.norm(x))

    class _TinyLM(nn.Module):
        def __init__(self, d: int = 24, d_ff: int = 64, n_layers: int = 3):
            super().__init__()
            self.config = types.SimpleNamespace(hidden_size=d)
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
        def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 6, **_kw) -> torch.Tensor:
            cur = input_ids
            for _ in range(min(4, max_new_tokens)):
                nxt = self.forward(cur).logits[:, -1, :].argmax(dim=-1, keepdim=True)
                cur = torch.cat([cur, nxt], dim=1)
            return cur

    tok = _StubTok()
    model = _TinyLM(d=24, d_ff=64, n_layers=3).to(dtype)
    snap = wsv2.snapshot_state(model)

    wt_bg = torch.randint(4, vocab - 2, (6, 16))
    wt_val = torch.randint(4, vocab - 2, (4, 16))
    stream_tiny = [
        {"q": f"Who discovered synthetic comet {i}?", "a": f"Name{i}", "aliases": [f"Name{i}"]}
        for i in range(6)
    ]
    known_tiny = [{"q": "Known fact K0?", "a": "Val0", "aliases": ["Val0"]}]
    mmlu_tiny = [{"subject": "s", "question": "Q", "choices": ["a", "b", "c", "d"], "answer": 0}]
    chat_bg_tiny = osw.build_disjoint_chat_bg_prompts(tok, exclude_questions=[], max_prompts=8)

    # 1. Exact MEMIT Woodbury closed-form normal-equation & background covariance suppression check
    rng_t = torch.Generator().manual_seed(7)
    d_m, d_ff, m_k, k_b = 24, 64, 5, 10
    R_test = torch.randn(d_m, m_k, generator=rng_t)
    K_test = torch.randn(d_ff, m_k, generator=rng_t)
    Q_orth, _ = torch.linalg.qr(torch.randn(d_ff, k_b, generator=rng_t))
    V_test = Q_orth.T.contiguous()
    s_test = torch.linspace(4.0, 1.0, k_b)
    # Near-dependent keys and nonorthogonal quantized covariance factors.
    V_bad = V_test.bfloat16().double()
    V_bad[0] = V_bad[1]
    K_bad = K_test.double()
    K_bad[:, 0] = K_bad[:, 1]
    fitted, _ = solve_memit_woodbury_update(R_test, K_bad, V_bad, s_test)
    alpha = 15000 * s_test.double().square() / s_test.double().square().median()
    system = torch.eye(d_ff).double() + V_bad.T @ (alpha[:, None] * V_bad) + K_bad @ K_bad.T
    oracle = torch.linalg.solve(system, K_bad @ R_test.double().T).T
    torch.testing.assert_close(fitted, oracle.float(), rtol=1e-5, atol=1e-7)
    dW_low, res_low = solve_memit_woodbury_update(R_test, K_test, V_test, s_test, cov_lambda=10.0)
    dW_hi, res_hi = solve_memit_woodbury_update(R_test, K_test, V_test, s_test, cov_lambda=5000.0)
    assert res_low < 1e-5 and res_hi < 1e-5, f"Woodbury normal-eq residual too high: {res_low}, {res_hi}"
    proj_low = float((dW_low @ V_test.T).norm().item())
    proj_hi = float((dW_hi @ V_test.T).norm().item())
    assert proj_hi < 0.25 * proj_low, f"Covariance C_0 failed to suppress V_bg projection: {proj_hi} vs {proj_low}"
    print(
        f"  [PASS 1/5] Exact MEMIT Woodbury solver verified "
        f"(normal_eq_res={res_hi:.2e}, bg_proj {proj_low:.3f}->{proj_hi:.4f})"
    )

    # 2. Stochastic BF16 rounding unbiasedness & small-update non-underflow check
    w_base = torch.full((4096,), 0.02, dtype=torch.bfloat16)
    tiny_step = 1e-5  # Smaller than 0.5 * ULP(0.02) in BF16!
    naive_diff = float(((w_base.float() - tiny_step).to(torch.bfloat16) - w_base).abs().max().item())
    sr_out = _stochastic_round_to_dtype(w_base.float() - tiny_step, torch.bfloat16, gen=torch.Generator().manual_seed(9))
    sr_mean_shift = float((w_base.float() - sr_out.float()).mean().item())
    assert naive_diff == 0.0 and abs(sr_mean_shift - tiny_step) < 0.5 * tiny_step
    print(
        f"  [PASS 2/5] Unbiased BF16 stochastic rounding verified "
        f"(naive_underflow={naive_diff:.1e}, sr_mean_shift={sr_mean_shift:.2e} vs target={tiny_step:.2e})"
    )

    # 3. Calibrate shared background stats, KL anchors, and dual-domain V_bg once
    init_bg = wsv2.measure_bg_energy(model, wt_bg, bsz=2)
    base_lp = cache_eval_reference(model, wt_val, kl_chunks=4, bsz=2)
    kl_anc = osw.cache_coarsened_kl_anchors(model, [wt_bg[i] for i in range(4)], top_k_vocab=16)
    bases_in, bases_dn, chat_anc = osw.build_dual_domain_background_bases(
        model,
        tok,
        wt_bg_ids=wt_bg,
        chat_bg_prompts=chat_bg_tiny,
        k_bg=6,
        k_max=12,
        lambda_null=0.01,
        chat_bg_weight=0.50,
        bsz_wt=2,
        bsz_chat=4,
        generate_chat_answers=True,
    )

    assert wsv2.eval_wt_ppl_and_kl(model, wt_val, base_lp, bsz=2)[1] == 0
    # Independent probability-space oracle for both teacher domains under tail drift.
    for anchor in (kl_anc[0], chat_anc[0]):
        idx = anchor["top_idx"]
        logits = model(input_ids=anchor["input_ids"], use_cache=False).logits[:, :-1].detach().float()
        shifted = logits.scatter_add(-1, idx, torch.ones_like(idx, dtype=logits.dtype)).requires_grad_()
        observed, _ = osw.coarsened_topk_kl(shifted, idx, anchor["top_logp"], anchor["log_p_other"])
        def buckets(z):
            p = z.double().softmax(-1)
            return torch.cat([p.gather(-1, idx), p.scatter(-1, idx, 0.).sum(-1, keepdim=True)], -1)
        p, q = buckets(logits), buckets(shifted)
        expected = (p * (p.log() - q.log())).sum(-1).mean()
        torch.testing.assert_close(observed.double(), expected, rtol=3e-5, atol=2e-6)
        assert observed > 0 and torch.autograd.grad(observed, shifted)[0].abs().max() > 0

    # 4. Run ALL FIVE comparators head-to-head on identical two-cycle stream with bitwise restore
    trajs: dict[str, Any] = {}

    # (a) Online Diagonal Fisher EWC
    restore_benchmark_state(model, snap)
    tr_ewc = run_ewc_online_trajectory(
        model, tok, stream_tiny, known_tiny, mmlu_tiny, wt_bg, chat_bg_tiny, wt_val, base_lp,
        base_known_f1=50.0,
        cfg=OnlineEWCConfig(
            fisher_wt_chunks=4, fisher_chat_prompts=4, fisher_cycle_samples=3, grad_ckpt=False,
        ),
        sleep_every=3, seed=42, eval_bsz=4,
    )
    assert len(tr_ewc["points"]) == 2
    first = tr_ewc["cycle_events"][0]
    assert first["n_opt_steps"] == OnlineEWCConfig.ewc_epochs
    assert first["probe_ce_after"] < first["probe_ce_before"] - 1e-3, first
    print(f"  EWC Cycle 1 {dtype} probe CE {first['probe_ce_before']:.4f} -> {first['probe_ce_after']:.4f}")
    assert tr_ewc["final_storage"]["fisher_bytes"] > 0
    assert any(not torch.equal(snap[k], t) for k, t in model.state_dict().items())
    # Independent per-sequence log-likelihood score oracle, including opposing gradients.
    targets = _iter_mlp_targets(model, "down")[:1]
    param = targets[0][-1].weight
    batch_ids = torch.tensor([[4, 12, 3], [4, 18, 3]])
    fish = _estimate_diagonal_fisher(model, targets, [(batch_ids, None, batch_ids)])[0]
    param.requires_grad_(True)
    scores = [torch.autograd.grad(model(row[None], labels=row[None]).loss * 2, param)[0].float()
              for row in batch_ids]
    param.requires_grad_(False)
    torch.testing.assert_close(fish, torch.stack(scores).square().mean(0))
    assert not torch.allclose(fish, torch.stack(scores).mean(0).square())
    trajs["ewc_online"] = tr_ewc

    # (b) Orthogonal LoRA (Wang et al., EMNLP 2023) — verify lambda_ortho strictly shrinks overlap!
    restore_benchmark_state(model, snap)
    ad = wsv2._LowRankLinearAdapter(nn.Linear(7, 5, bias=False).to(dtype), 3)
    old_a = torch.randn(4, 7)
    overlap, _ = _compute_olora_orth_loss_and_overlap([ad], [old_a])
    torch.testing.assert_close(overlap, (old_a @ ad.lora_A.T).abs().sum())
    with torch.no_grad():
        ad.lora_B.normal_()
        ref = (ad.base.weight.float() + ad.lora_B @ ad.lora_A).to(dtype)
        weight_ref = ad.base.weight
        merged = ad.merge_into_base()
        assert merged.weight is weight_ref and torch.equal(weight_ref, ref)
    tr_olora_nopen = run_olora_trajectory(
        model, tok, stream_tiny, known_tiny, mmlu_tiny, wt_val, base_lp,
        base_known_f1=50.0,
        cfg=OLoRAConfig(rank=4, epochs=2, bsz=2, lr=5e-3, lambda_ortho=0.0, lambda_l2=0.0, grad_ckpt=False),
        sleep_every=3, seed=42, eval_bsz=4,
    )
    restore_benchmark_state(model, snap)
    tr_olora = run_olora_trajectory(
        model, tok, stream_tiny, known_tiny, mmlu_tiny, wt_val, base_lp,
        base_known_f1=50.0,
        cfg=OLoRAConfig(rank=4, epochs=2, bsz=2, lr=5e-3, lambda_ortho=5.0, lambda_l2=1e-4, grad_ckpt=False),
        sleep_every=3, seed=42, eval_bsz=4,
    )
    assert len(tr_olora["points"]) == 2
    assert tr_olora["cycle_events"][1]["cumulative_factor_rows"] == 8
    assert tr_olora["cycle_events"][1]["orth_loss_last"] < tr_olora_nopen["cycle_events"][1]["orth_loss_last"], (
        f"O-LoRA penalty failed to reduce subspace overlap: "
        f"{tr_olora['cycle_events'][1]['orth_loss_last']} vs {tr_olora_nopen['cycle_events'][1]['orth_loss_last']}"
    )
    assert tr_olora["final_storage"]["subspace_bytes"] > 0
    assert not any(isinstance(m, wsv2._LowRankLinearAdapter) for m in model.modules())
    assert any(not torch.equal(snap[k], t) for k, t in model.state_dict().items())
    trajs["o_lora"] = tr_olora

    # (c) Experience-Replay LoRA
    restore_benchmark_state(model, snap)
    tr_rlora = run_replay_lora_trajectory(
        model, tok, stream_tiny, known_tiny, mmlu_tiny, wt_val, base_lp, kl_anc, chat_anc,
        base_known_f1=50.0,
        cfg=ReplayLoRAConfig(
            rank=4, epochs=1, bsz=2, lr=2e-3, lambda_kl=5.0,
            replay_buffer_size=4, max_replay_per_cycle=4, grad_ckpt=False,
        ),
        sleep_every=3, seed=42, eval_bsz=4,
    )
    assert len(tr_rlora["points"]) == 2
    assert tr_rlora["cycle_events"][1]["n_replay_items"] == 3
    st = tr_rlora["final_storage"]
    assert st["replay_buffer_count"] == 4
    assert st["replay_buffer_bytes"] == _qa_buffer_bytes(stream_tiny[:4])
    anc_bytes = sum(t.numel() * t.element_size() for a in kl_anc + chat_anc for t in a.values()
                    if isinstance(t, torch.Tensor))
    assert st["total_aux_bytes"] == st["replay_buffer_bytes"] + anc_bytes
    assert tr_rlora["cycle_events"][0]["chat_anchor_steps"] == 1
    assert tr_rlora["cycle_events"][0]["wt_anchor_steps"] == 1
    assert not any(isinstance(m, wsv2._LowRankLinearAdapter) for m in model.modules())
    trajs["replay_lora"] = tr_rlora

    # (d) Sequential MLP Editing (MEMIT-Woodbury)
    restore_benchmark_state(model, snap)
    tr_memit = run_seq_mlp_edit_trajectory(
        model, tok, stream_tiny, known_tiny, mmlu_tiny, wt_val, base_lp, bases_dn,
        base_known_f1=50.0,
        cfg=SeqMLPEditConfig(n_edit_layers=2, layer_start_frac=0.33, cov_lambda=100.0, z_steps=3, edit_chunk_size=3),
        sleep_every=3, seed=42, eval_bsz=4,
    )
    assert len(tr_memit["points"]) == 2
    assert tr_memit["cycle_events"][0]["mean_normal_eq_residual"] < 1e-4
    assert tr_memit["cycle_events"][0]["z_loss_after_mean"] < tr_memit["cycle_events"][0]["z_loss_before_mean"]
    assert any(not torch.equal(snap[k], t) for k, t in model.state_dict().items())
    trajs["seq_mlp_edit"] = tr_memit

    # (e) Dual-Domain Ortho-Sleep-WONM
    restore_benchmark_state(model, snap)
    ortho_cfg = osw.OrthoSleepWONMConfig(
        mode="v2_ortho_sleep_kl",
        top_k=9,
        step_scale=0.30,
        max_lr=0.75,
        steps_per_example=2,
        sleep_rank=4,
        sleep_epochs=1,
        sleep_bsz=2,
        sleep_lr=2e-4,
        lambda_kl=5.0,
        lambda_null=0.01,
        k_bg=6,
        k_mem_per_cycle=4,
        k_max=12,
        basis_dtype="fp16" if dtype == torch.bfloat16 else "fp32",
        enable_rollback_snapshot=(dtype == torch.float32),
        max_past_prompt_history=4,
        max_dreams_current=4,
        max_dreams_past=4,
    )

    def account_callback(points, events):
        account_ortho_checkpoints(points, events, init_bg, anc_bytes)

    tr_ortho = osw.run_ortho_mode_trajectory(
        model, tok, ortho_cfg, stream_tiny, known_tiny, mmlu_tiny,
        init_bg, wt_bg, wt_val, base_lp, kl_anc, base_known_f1=50.0,
        sleep_every=3, bases_in=bases_in, bases_dn=bases_dn,
        chat_kl_anchors=chat_anc, seed=42, eval_bsz=4, on_checkpoint=account_callback,
    )
    assert len(tr_ortho["points"]) == 2
    assert len(tr_ortho["sleep_events"]) == 1
    assert tr_ortho["sleep_events"][0]["bg_proj_energy_ratio"] < 0.05
    before = json.dumps(tr_ortho)
    account_callback(tr_ortho["points"], tr_ortho["sleep_events"])
    assert json.dumps(tr_ortho) == before
    first, second = (p["storage"] for p in tr_ortho["points"])
    rt_elem_size = 2 if ortho_cfg.basis_dtype == "fp16" else 4
    initial_runtime = sum(b.V_prot.numel() * rt_elem_size + b.w_prot.numel() * 4
                          for b in bases_in + bases_dn)
    assert tr_ortho["points"][0]["sleep_workspace_estimate"]["basis_runtime_bytes"] == initial_runtime > 0
    event = tr_ortho["sleep_events"][0]
    assert event["basis_bytes"] == event["sleep_workspace_estimate"]["basis_runtime_bytes"]
    assert event["sleep_workspace_estimate"] == tr_ortho["points"][1]["sleep_workspace_estimate"]
    assert first["basis_backup_bytes"] == second["basis_backup_bytes"] == 2 * first["basis_master_fp32_bytes"]
    down_bytes = sum(layer.mlp.down_proj.weight.nbytes for layer in model.model.layers)
    mlp_bytes = sum(p.nbytes for layer in model.model.layers for p in layer.mlp.parameters())
    full_copy_bytes = mlp_bytes if ortho_cfg.enable_rollback_snapshot else 0
    assert first["rollback_snapshot_bytes"] == 2 * down_bytes + 2 * full_copy_bytes
    assert second["rollback_snapshot_bytes"] == 2 * down_bytes + 3 * full_copy_bytes
    assert first["kl_anchor_bytes"] == st["kl_anchor_bytes"] and first["total_aux_bytes"] > anc_bytes
    tr_ortho["final_storage"] = second
    trajs["v2_ortho_sleep_kl"] = tr_ortho
    print("  [PASS 3/5] All 5 comparators executed cleanly on identical two-cycle stream")

    # 5. Exact bitwise restore & JSON serialization round-trip
    restore_benchmark_state(model, snap)
    for k, p in model.state_dict().items():
        assert torch.equal(p, snap[k]), f"Bitwise restore mismatch on {k}"
    _ppl, kl_self = wsv2.eval_wt_ppl_and_kl(model, wt_val, base_lp, bsz=2)
    assert kl_self == 0.0, f"Self KL too high after restore: {kl_self}"
    print(f"  [PASS 4/5] Exact bitwise model restore verified (torch.equal=True, self_KL={kl_self:.5f})")

    with tempfile.TemporaryDirectory() as tmpd:
        out_f = Path(tmpd) / "cl_head2head_smoke.json"
        with open(out_f, "w") as f:
            json.dump(trajs, f, indent=2)
        loaded = json.loads(out_f.read_text())
        assert set(loaded.keys()) == {"ewc_online", "o_lora", "replay_lora", "seq_mlp_edit", "v2_ortho_sleep_kl"}
        for name, tr in loaded.items():
            assert len(tr["points"]) == 2, f"Missing checkpoints for {name}"
            for pt in tr["points"]:
                for req in ("n_seen", "new_f1", "cycle_f1s", "known_f1", "mmlu_acc", "wt_ppl", "wt_kl", "peak_vram_gb"):
                    assert req in pt, f"Missing {req} in {name}"
            assert tr["final_storage"] == tr["points"][-1]["storage"]
            for record in tr["points"] + tr.get("sleep_events", []):
                ledger = record["storage"].copy()
                total = ledger.pop("total_aux_bytes")
                assert "basis_runtime_bytes" not in ledger
                assert total == sum(v for k, v in ledger.items() if k.endswith("_bytes")), name
    print("  [PASS 5/5] Complete 5-arm JSON schema & incremental serialization round-trip verified")
    print(f"=== SELF-TEST PASS in {time.perf_counter() - t0:.2f}s ===")
    return 0


# ---------------------------------------------------------------------------
# Full GPU Benchmark Runner (N = 1,000..3,000, W = 250 or 500)
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(
        description="WONM v2 Head-to-Head Continual Learning & Model Editing Baselines vs Ortho-Sleep-WONM"
    )
    ap.add_argument("--self-test", action="store_true", help="Run fast CPU 5-arm self-test & math audits")
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--workdir", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    ap.add_argument("--pilot-after", type=int, default=None, metavar="FINAL_N",
                    help="Tune on disjoint facts after the first FINAL_N benchmark items, separate Known, MMLU dev and WikiText train holdouts.")
    ap.add_argument("--n-total", type=int, default=1000)
    ap.add_argument("--sleep-every", type=int, default=250)
    ap.add_argument(
        "--methods",
        default="ewc_online,o_lora,replay_lora,seq_mlp_edit,v2_ortho_sleep_kl",
        help="Comma-separated comparators to run",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-bsz", type=int, default=24)
    ap.add_argument("--out", default="", help="Optional explicit JSON output path")
    # Online EWC hyperparams
    ap.add_argument("--ewc-lambda", type=float, default=OnlineEWCConfig.ewc_lambda)
    ap.add_argument("--ewc-gamma", type=float, default=0.90)
    ap.add_argument("--ewc-lr", type=float, default=OnlineEWCConfig.ewc_lr)
    ap.add_argument("--ewc-epochs", type=int, default=3)
    ap.add_argument("--ewc-bsz", type=int, default=4)
    ap.add_argument("--ewc-targets", default="all", choices=["all", "down"])
    # O-LoRA hyperparams (Wang et al. EMNLP 2023)
    ap.add_argument("--olora-rank", type=int, default=16)
    ap.add_argument("--olora-epochs", type=int, default=3)
    ap.add_argument("--olora-bsz", type=int, default=4)
    ap.add_argument("--olora-lr", type=float, default=OLoRAConfig.lr)
    ap.add_argument("--olora-lambda-ortho", type=float, default=0.50)
    ap.add_argument("--olora-lambda-l2", type=float, default=OLoRAConfig.lambda_l2)
    # Experience-Replay LoRA hyperparams (buffer/rank/KL matched to Ortho-Sleep)
    ap.add_argument("--replay-rank", type=int, default=None)
    ap.add_argument("--replay-epochs", type=int, default=None)
    ap.add_argument("--replay-bsz", type=int, default=None)
    ap.add_argument("--replay-lr", type=float, default=None)
    ap.add_argument("--replay-buffer-size", type=int, default=None)
    # Sequential MLP Editing (MEMIT-Woodbury) hyperparams
    ap.add_argument("--memit-n-layers", type=int, default=6)
    ap.add_argument("--memit-start-frac", type=float, default=0.30)
    ap.add_argument("--memit-cov-lambda", type=float, default=15000.0)
    ap.add_argument("--memit-z-steps", type=int, default=16)
    ap.add_argument("--memit-z-lr", type=float, default=0.50)
    ap.add_argument("--memit-chunk-size", type=int, default=128)
    # Ortho-Sleep-WONM hyperparams (matched to ortho_sleep_wonm.py defaults)
    ap.add_argument("--top-k", type=int, default=256)
    ap.add_argument("--sleep-rank", type=int, default=64)
    ap.add_argument("--sleep-epochs", type=int, default=3)
    ap.add_argument("--sleep-bsz", type=int, default=4)
    ap.add_argument("--sleep-lr", type=float, default=1e-4)
    ap.add_argument("--lambda-kl", type=float, default=5.0)
    ap.add_argument("--lambda-null", type=float, default=0.01)
    ap.add_argument("--k-bg", type=int, default=256)
    ap.add_argument("--k-mem-per-cycle", type=int, default=32)
    ap.add_argument("--k-max", type=int, default=512)
    ap.add_argument("--chat-bg-weight", type=float, default=0.50)
    ap.add_argument("--mem-basis-weight", type=float, default=1.0)
    ap.add_argument("--max-past-prompt-history", type=int, default=200)
    ap.add_argument("--basis-dtype", default="auto", choices=["auto", "fp16", "fp32"])
    ap.add_argument("--no-grad-ckpt", action="store_true", help="Disable gradient checkpointing on CUDA")
    args = ap.parse_args()

    if args.self_test:
        return self_test_baselines()

    from transformers import AutoTokenizer

    valid_methods = ("ewc_online", "o_lora", "replay_lora", "seq_mlp_edit", "v2_ortho_sleep_kl")
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    if args.n_total < 1 or args.sleep_every < 1 or (args.pilot_after is not None and args.pilot_after < 1):
        ap.error("Stream sizes must be positive")
    for m in methods:
        if m not in valid_methods:
            raise ValueError(f"Unknown method '{m}'; expected one of {valid_methods}")

    tag = args.model.replace("/", "_").lower() + ("_fp32" if args.dtype == "fp32" else "")
    res_dir = Path(args.workdir) / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    bg_path = res_dir / f"bg_sleep_{tag}.pt"
    offset = args.pilot_after or 0
    required_unknown = offset + args.n_total
    required_known = 300 if offset else 150
    final_n = offset or args.n_total
    final_cache = res_dir / f"tqa_sleep_{tag}_n{max(final_n, 1500)}.json"
    if not final_cache.exists():
        final_cache = res_dir / f"tqa_sleep_{tag}_n{final_n}.json"
    tqa_cache = str(res_dir / f"tqa_sleep_{tag}_pilot_n{required_unknown}.json" if offset else final_cache)
    run_tag = f"_pilot_after{offset}" if offset else ""
    out_path = (
        Path(args.out)
        if args.out
        else res_dir / f"baselines_cl_head2head_{tag}_n{args.n_total}_w{args.sleep_every}{run_tag}.json"
    )

    print(
        f"Loading {args.model} for 5-Arm Head-to-Head CL & Editing Benchmark "
        f"(N={args.n_total}, W={args.sleep_every}, methods={methods})...",
        flush=True,
    )
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = wsv2.load_causal_lm(args.model, dtype=torch.bfloat16 if args.dtype == "bf16" else torch.float32, device_map="cuda")
    model.eval()

    wt_bg_ids = wsv2.load_wt_chunks(tok, split="train[:4000]", n_chunks=64, seqlen=128)
    wt_val_ids = wsv2.load_wt_chunks(tok, split="train[4000:8000]" if offset else "validation", n_chunks=32, seqlen=128)
    if bg_path.exists():
        init_bg_e2 = torch.load(bg_path, map_location="cpu", weights_only=True)["bg_e2"]
    else:
        init_bg_e2 = wsv2.measure_bg_energy(model, wt_bg_ids, bsz=2)
        torch.save({"bg_e2": init_bg_e2}, bg_path)

    tqa_split = osw.prepare_tqa_split_large(
        model, tok, tqa_cache, n_unknown=required_unknown, n_known=required_known, eval_bsz=args.eval_bsz
    )
    unknown_pool, known_pool = tqa_split["unknown"], tqa_split["known"]
    if offset:
        final = osw.prepare_tqa_split_large(model, tok, str(final_cache), n_unknown=offset,
                                            n_known=150, eval_bsz=args.eval_bsz)
        reserved = {x["q"].strip().casefold() for x in final["unknown"][:offset] + final["known"][:150]}
        unknown_pool = [x for x in unknown_pool if x["q"].strip().casefold() not in reserved]
        known_pool = [x for x in known_pool if x["q"].strip().casefold() not in reserved]
    stream = list(unknown_pool[:args.n_total])
    random.Random(args.seed).shuffle(stream)
    known_items = list(known_pool[:150])
    if len(known_items) != 150 or len(stream) != args.n_total:
        raise RuntimeError("Incomplete TriviaQA split")
    if offset:
        from datasets import load_dataset
        mmlu_items = list(load_dataset("cais/mmlu", "all", split="dev"))
    else:
        mmlu_items = wsv2.load_stratified_mmlu(per_subject=5)
    base_lp_cache = cache_eval_reference(model, wt_val_ids, kl_chunks=12, bsz=2)
    kl_anchors = osw.cache_coarsened_kl_anchors(model, [wt_bg_ids[i] for i in range(min(16, int(wt_bg_ids.shape[0])))], top_k_vocab=64)

    excl_qs = [x["q"] for x in stream] + [x["q"] for x in known_items] + [x["question"] for x in mmlu_items]
    chat_bg_prompts = osw.build_disjoint_chat_bg_prompts(tok, exclude_questions=excl_qs, max_prompts=64)

    need_bases = any(m in methods for m in ("seq_mlp_edit", "v2_ortho_sleep_kl", "replay_lora"))
    bases_in = None
    bases_dn = None
    chat_kl_anchors = None
    if need_bases:
        t_bg0 = time.time()
        bases_in, bases_dn, chat_kl_anchors = osw.build_dual_domain_background_bases(
            model,
            tok,
            wt_bg_ids=wt_bg_ids,
            chat_bg_prompts=chat_bg_prompts,
            k_bg=args.k_bg,
            k_max=args.k_max,
            lambda_null=args.lambda_null,
            chat_bg_weight=args.chat_bg_weight,
            bsz_wt=4,
            bsz_chat=4,
            generate_chat_answers=True,
            stream_device=torch.device("cpu"),
        )
        print(f"[CALIBRATION] Dual-domain V_bg & chat KL anchors built in {time.time() - t_bg0:.1f}s", flush=True)

    snap = wsv2.snapshot_state(model)
    base_ev = wsv2.eval_sleep_checkpoint(
        model,
        tok,
        stream[:50],
        known_items,
        mmlu_items,
        wt_val_ids,
        base_lp_cache,
        base_known_f1=100.0,
        cycle_len=args.sleep_every,
        eval_bsz=args.eval_bsz,
    )
    print(
        f"[BASE] Known={base_ev['known_f1']}% | MMLU={base_ev['mmlu_acc']}% | "
        f"PPL={base_ev['wt_ppl']} | KL={base_ev['wt_kl']:.5f}",
        flush=True,
    )

    results: dict[str, Any] = {
        "model": args.model,
        "version": "baselines_cl_head2head_v2",
        "n_total": args.n_total,
        "sleep_every": args.sleep_every,
        "methods": methods,
        "storage_schema_version": 2,
        "storage_scope": (
            "storage.total_aux_bytes sums all other *_bytes fields in storage. These count "
            "persistent method-specific tensor payload and UTF-8 text at the checkpoint. "
            "sleep_workspace_estimate.basis_runtime_bytes gives the nominal Sleep-time basis "
            "payload for the recorded rank and dtype. Shared evaluation, Python overhead and "
            "transient training workspace are excluded from persistent totals."
        ),
        "pilot_after": args.pilot_after,
        "stream_sha256": hashlib.sha256(json.dumps([x["q"] for x in stream]).encode()).hexdigest(),
        "known_sha256": hashlib.sha256(json.dumps([x["q"] for x in known_items]).encode()).hexdigest(),
        "dtype": args.dtype,
        "checkpoint_phase": "After learning all current facts. Ortho-Sleep measured before boundary Sleep. LoRA measured after merge.",
        "olora_protocol": "Authors' L1 cross-Gram objective, per-cycle factors on gate/up/down with unit adapter scaling.",
        "ewc_protocol": "Normalized per-sequence empirical Fisher, dual-domain base prior, proximal SGD and per-matrix task-gradient clipping.",
        "edit_protocol": "MEMIT-family QA adaptation, final prompt token, no subject annotations or context ensemble, dual-domain low-rank covariance.",

        "seed": args.seed,
        "base": {
            "known_f1": base_ev["known_f1"],
            "mmlu_acc": base_ev["mmlu_acc"],
            "wt_ppl": base_ev["wt_ppl"],
            "wt_kl": base_ev["wt_kl"],
        },
        "trajectories": {},
    }

    def _save() -> None:
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)

    _save()
    shared_anchor_bytes = kl_anchor_bytes(kl_anchors) + kl_anchor_bytes(chat_kl_anchors or [])
    if args.replay_rank is None:
        args.replay_rank = args.sleep_rank
    if args.replay_epochs is None:
        args.replay_epochs = args.sleep_epochs
    if args.replay_bsz is None:
        args.replay_bsz = args.sleep_bsz
    if args.replay_lr is None and "replay_lora" in methods:
        # Same measurement on the restored base weights as the Ortho-Sleep controller.
        cfg = osw.build_ortho_mode_config("v2_ortho_sleep_kl", args)
        down_rms = [float(wsv2.get_down_proj(layer).weight.detach().float()
                          .square().mean().sqrt().clamp_min(1e-6)) for layer in _get_layers(model)]
        scale = sum(down_rms) / len(down_rms) / max(1e-8, cfg.ref_weight_rms)
        args.replay_lr = cfg.sleep_lr * math.sqrt(max(1e-8, scale)) if (
            cfg.auto_scale_sleep_lr and cfg.scale_by_weight_rms) else cfg.sleep_lr
    if args.replay_buffer_size is None:
        args.replay_buffer_size = args.max_past_prompt_history
    grad_ckpt = not bool(args.no_grad_ckpt)

    for method in methods:
        restore_benchmark_state(model, snap)
        torch.manual_seed(args.seed)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        def _make_cb(m_name: str):
            def _cb(pts, evs):
                if m_name == "v2_ortho_sleep_kl":
                    account_ortho_checkpoints(pts, evs, init_bg_e2, shared_anchor_bytes)
                results["trajectories"][m_name] = {"method": m_name, "points": pts, "cycle_events": evs}
                _save()
            return _cb

        if method == "ewc_online":
            tr = run_ewc_online_trajectory(
                model, tok, stream, known_items, mmlu_items, wt_bg_ids, chat_bg_prompts,
                wt_val_ids, base_lp_cache, base_known_f1=base_ev["known_f1"],
                cfg=OnlineEWCConfig(
                    ewc_lambda=args.ewc_lambda,
                    ewc_gamma=args.ewc_gamma,
                    ewc_lr=args.ewc_lr,
                    ewc_epochs=args.ewc_epochs,
                    ewc_bsz=args.ewc_bsz,
                    ewc_targets=args.ewc_targets,
                    grad_ckpt=grad_ckpt,
                ),
                sleep_every=args.sleep_every, seed=args.seed, eval_bsz=args.eval_bsz,
                on_checkpoint=_make_cb(method),
            )
        elif method == "o_lora":
            tr = run_olora_trajectory(
                model, tok, stream, known_items, mmlu_items, wt_val_ids, base_lp_cache,
                base_known_f1=base_ev["known_f1"],
                cfg=OLoRAConfig(
                    rank=args.olora_rank,
                    epochs=args.olora_epochs,
                    bsz=args.olora_bsz,
                    lr=args.olora_lr,
                    lambda_ortho=args.olora_lambda_ortho,
                    lambda_l2=args.olora_lambda_l2,
                    grad_ckpt=grad_ckpt,
                ),
                sleep_every=args.sleep_every, seed=args.seed, eval_bsz=args.eval_bsz,
                on_checkpoint=_make_cb(method),
            )
        elif method == "replay_lora":
            tr = run_replay_lora_trajectory(
                model, tok, stream, known_items, mmlu_items, wt_val_ids, base_lp_cache,
                kl_anchors, chat_kl_anchors, base_known_f1=base_ev["known_f1"],
                cfg=ReplayLoRAConfig(
                    rank=args.replay_rank,
                    epochs=args.replay_epochs,
                    bsz=args.replay_bsz,
                    lr=args.replay_lr,
                    lambda_kl=args.lambda_kl,
                    replay_buffer_size=args.replay_buffer_size,
                    max_replay_per_cycle=min(args.replay_buffer_size, 200),
                    grad_ckpt=grad_ckpt,
                ),
                sleep_every=args.sleep_every, seed=args.seed, eval_bsz=args.eval_bsz,
                on_checkpoint=_make_cb(method),
            )
        elif method == "seq_mlp_edit":
            assert bases_dn is not None
            tr = run_seq_mlp_edit_trajectory(
                model, tok, stream, known_items, mmlu_items, wt_val_ids, base_lp_cache, bases_dn,
                base_known_f1=base_ev["known_f1"],
                cfg=SeqMLPEditConfig(
                    n_edit_layers=args.memit_n_layers,
                    layer_start_frac=args.memit_start_frac,
                    cov_lambda=args.memit_cov_lambda,
                    z_steps=args.memit_z_steps,
                    z_lr=args.memit_z_lr,
                    edit_chunk_size=args.memit_chunk_size,
                ),
                sleep_every=args.sleep_every, seed=args.seed, eval_bsz=args.eval_bsz,
                on_checkpoint=_make_cb(method),
            )
        else:
            assert bases_in is not None and bases_dn is not None
            ortho_cfg = osw.build_ortho_mode_config("v2_ortho_sleep_kl", args)
            tr = osw.run_ortho_mode_trajectory(
                model, tok, ortho_cfg, stream, known_items, mmlu_items,
                init_bg_e2, wt_bg_ids, wt_val_ids, base_lp_cache, kl_anchors,
                base_known_f1=base_ev["known_f1"], sleep_every=args.sleep_every,
                bases_in=bases_in, bases_dn=bases_dn, chat_kl_anchors=chat_kl_anchors,
                seed=args.seed, eval_bsz=args.eval_bsz, on_checkpoint=_make_cb(method),
            )
            tr["final_storage"] = tr["points"][-1]["storage"]

        results["trajectories"][method] = tr
        _save()

    restore_benchmark_state(model, snap)
    print(f"\n=== 5-ARM CL HEAD-TO-HEAD COMPLETE -> {out_path} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
