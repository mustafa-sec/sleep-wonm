#!/usr/bin/env python3
"""
WONM v2 Capstone: Dual-Timescale Sleep-WONM for 30B+ Fine-Grained MoEs
(`wonm_sleep_moe_v2.py`)
======================================================================

Extends Dual-Timescale Sleep-WONM to 30B+ 128-expert Mixture-of-Experts models on
a single 128 GB DGX Spark (supporting both `in_out` Qwen3-30B-A3B and `out_in`
multimodal hybrid Gemma-4-26B-A4B-it):

  1. Wake Phase (Fast Sparse-Delta Folding in Fused 3D MoE Experts):
     - Auto-detects fused 3D weight orientation (`in_out` vs `out_in`), 2D vs 3D
       `hidden_states`, and argument order while keeping the native `grouped_mm`
       fast path active at zero overhead during inference, eval, and sleep.
     - Keeps all 50-72 GB of MoE weights frozen (`requires_grad=False`, 0 GB MoE
       gradient buffers), computes exact multi-layer sparse gradients on tiny FP32
       `[d_model, k_e]` delta parameters, and folds updates in FP32 into `down_proj`.
     - Uses `nonzero_moe_median` to prevent floor collapse on 93.75%-sparse MoEs,
       plus optional `--stress-slot-cap-frac` to cleanly demonstrate crossing >100%
       writable MoE capacity on 30B Qwen3-30B-A3B within 1,000-1,500 facts.

  2. Sleep Phase (Label-Free Dream Self-Distillation + KL Anchor every W facts):
     - Self-generates teacher dream completions from the woken model using ONLY
       unlabeled prompts from the finished cycle (+ past unlabeled prompt sample).
     - Reverts/clears the transient sparse MoE expert Wake slots bit-exact via
       `_cycle_wake_ledger`.
     - Optimizes lightweight FP32 low-rank neocortical sleep adapters strictly on
       text-decoder attention (`q/k/v/o_proj`) + shared dense MLP (`gate/up/down_proj`
       if present, e.g. Gemma-4 parallel dense MLP) while structurally excluding
       `vision_tower`, `audio_tower`, multimodal projectors, and MoE routers.
     - Trains adapters with `L_dream + lambda_kl * KL_topK(K=64)` (`lambda_kl=5.0`)
       on cached WikiText anchors, merges adapters in-place (zero extra inference
       params), recalibrates MoE `bg_e2`, and resets `usage_count = 0` so 100% of
       MoE expert Wake slots are freed.

  3. Two-Ledger Exact Bitwise Rollback (native-dtype CPU snapshots):
     - Restores both `_cycle_wake_ledger` (touched MoE `down_proj` columns) and
       `_neocortex_undo_ledger` (sleep-merged text attention / shared MLP weights)
       to exact bitwise identity (`torch.equal == True`) between arms.

Fast CPU self-test (zero GPU, zero downloads):
  python3 wonm_sleep_moe_v2.py --self-test

DGX Spark 30B MoE run (standard or capacity-overflow stress test):
  python3 wonm_sleep_moe_v2.py --model Qwen/Qwen3-30B-A3B-Instruct-2507 --n-total 1000 --sleep-every 250
  python3 wonm_sleep_moe_v2.py --model Qwen/Qwen3-30B-A3B-Instruct-2507 --n-total 1000 --sleep-every 250 --stress-slot-cap-frac 0.04
"""
from __future__ import annotations

import argparse
import copy
import gc
import inspect
import json
import math
import os
import random
import sys
import tempfile
import time
import types
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Reuse proven evaluation, KL anchor, and low-rank adapter primitives from sibling modules
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import ortho_sleep_wonm as osw  # noqa: E402
from wonm_sleep_v2 import (  # noqa: E402
    _LowRankLinearAdapter,
    batched_generate,
    cache_base_wt_logprobs,
    eval_wt_ppl_and_kl,
    load_stratified_mmlu,
    load_wt_chunks,
    token_f1,
)


# ---------------------------------------------------------------------------
# Multimodal-Safe & Grouped-MM MoE Loader + Architecture Introspection
# ---------------------------------------------------------------------------
def load_moe_model_and_tok(
    model_id: str,
    experts_impl: str = "grouped_mm",
    dtype: torch.dtype = torch.bfloat16,
    device_map: str = "cuda",
) -> tuple[nn.Module, Any, Optional[str]]:
    """
    Load CausalLM or multimodal ConditionalGeneration (e.g. Gemma-4-26B-A4B-it) in BF16,
    preferring fused `grouped_mm` MoE kernels with graceful fallback.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    # batched_mm can gather a weight matrix per routed token. Keep it explicit on 26B models.
    impl_chain: list[Optional[str]] = list(dict.fromkeys([experts_impl, "eager"])) if experts_impl else [None]
    last_err: Optional[Exception] = None
    for impl in impl_chain:
        for dtype_key in ("dtype", "torch_dtype"):
            kw: dict[str, Any] = {dtype_key: dtype, "device_map": device_map}
            if impl is not None:
                kw["experts_implementation"] = impl
            try:
                model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
                print(
                    f"[loader] Loaded {model_id} via AutoModelForCausalLM (experts_implementation={impl})",
                    flush=True,
                )
                return model, tok, impl
            except torch.OutOfMemoryError:
                raise
            except Exception as exc1:
                last_err = RuntimeError(str(exc1))
                try:
                    from transformers import AutoModelForImageTextToText

                    model = AutoModelForImageTextToText.from_pretrained(model_id, **kw)
                    print(
                        f"[loader] Loaded {model_id} via AutoModelForImageTextToText (experts_implementation={impl})",
                        flush=True,
                    )
                    return model, tok, impl
                except torch.OutOfMemoryError:
                    raise
                except Exception as exc2:
                    last_err = RuntimeError(str(exc2))
    raise last_err if last_err is not None else RuntimeError(f"Failed to load {model_id}")


def get_text_layers(model: nn.Module) -> nn.ModuleList:
    """Locate text decoder layers cleanly across Qwen3-MoE and multimodal Gemma-4."""
    base = getattr(model, "model", model)
    if hasattr(base, "language_model") and hasattr(base.language_model, "layers"):
        return base.language_model.layers
    if hasattr(base, "layers"):
        return base.layers
    raise ValueError(f"Could not locate text decoder layers on {type(model).__name__}")


def get_experts_module(layer: nn.Module) -> Optional[nn.Module]:
    """Locate fused 3D MoE experts module on a text decoder layer."""
    if hasattr(layer, "experts") and hasattr(layer.experts, "down_proj"):
        return layer.experts
    if hasattr(layer, "mlp") and hasattr(layer.mlp, "experts") and hasattr(layer.mlp.experts, "down_proj"):
        return layer.mlp.experts
    return None


def inspect_expert_layout(exp_mod: nn.Module) -> dict[str, Any]:
    """
    Auto-detect fused 3D MoE tensor orientation (`out_in` vs `in_out`):
      - `out_in` (Gemma-4-26B-A4B-it): `gate_up_proj [E, 2*d_ff, d_model]`, `down_proj [E, d_model, d_ff]`
      - `in_out` (Qwen3-30B-A3B):      `gate_up_proj [E, d_model, 2*d_ff]`, `down_proj [E, d_ff, d_model]`
    """
    if not (hasattr(exp_mod, "gate_up_proj") and hasattr(exp_mod, "down_proj")):
        raise RuntimeError(f"Experts module {type(exp_mod).__name__} lacks fused gate_up_proj / down_proj.")
    gu = exp_mod.gate_up_proj
    dp = exp_mod.down_proj
    if gu.ndim != 3 or dp.ndim != 3 or gu.shape[0] != dp.shape[0]:
        raise RuntimeError(f"Expected 3D fused expert weights, got gate_up={tuple(gu.shape)}, down={tuple(dp.shape)}")

    num_experts = int(dp.shape[0])
    if gu.shape[1] == 2 * dp.shape[2] and gu.shape[2] == dp.shape[1]:
        layout = "out_in"
        d_model = int(dp.shape[1])
        d_ff = int(dp.shape[2])
    elif gu.shape[2] == 2 * dp.shape[1] and gu.shape[1] == dp.shape[2]:
        layout = "in_out"
        d_ff = int(dp.shape[1])
        d_model = int(dp.shape[2])
    else:
        raise RuntimeError(
            f"Unrecognized 3D MoE tensor shapes: gate_up={tuple(gu.shape)}, down={tuple(dp.shape)}"
        )

    act_fn = getattr(exp_mod, "act_fn", None)
    if not callable(act_fn):
        raise ValueError(f"Missing gated activation on {type(exp_mod).__name__}")
    sig = inspect.signature(exp_mod.forward)
    return {
        "num_experts": num_experts,
        "d_model": d_model,
        "d_ff": d_ff,
        "layout": layout,
        "act_fn": act_fn,
        "fwd_sig": sig,
    }


def extract_moe_forward_tensors(
    sig: inspect.Signature,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Kwarg-safe and argument-order-safe extraction of `(hidden_states, top_k_index, top_k_weights)`."""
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
        elif top_k_index is None and (
            "index" in lname or "indices" in lname or "selected" in lname or not val.is_floating_point()
        ):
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
        raise TypeError(
            f"Could not extract (hidden_states, top_k_index, top_k_weights) from {[k for k, _ in named]}"
        )
    return hidden_states, top_k_index, top_k_weights


def compute_expert_act(
    mod: nn.Module,
    layout_info: dict[str, Any],
    e_i: int,
    cs: torch.Tensor,
    cols_t: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute gated expert activation `act_fn(gate) * up` for both `out_in` and `in_out` layouts."""
    d_ff = layout_info["d_ff"]
    act_fn = layout_info["act_fn"]
    gu = mod.gate_up_proj[e_i]
    cs = cs.to(gu.dtype)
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


def nonzero_moe_median(bg_e2: torch.Tensor, min_val: float = 1e-8, fallback: float = 1e-6) -> torch.Tensor:
    """Per-layer median strictly over positive entries (prevents zero-floor collapse on 128-expert MoEs)."""
    n_layers = bg_e2.shape[0]
    meds = []
    for li in range(n_layers):
        row = bg_e2[li].reshape(-1)
        pos = row[row > 0]
        if pos.numel() > 0:
            meds.append(pos.median().clamp(min=min_val))
        else:
            meds.append(torch.tensor(fallback, device=bg_e2.device, dtype=bg_e2.dtype))
    return torch.stack(meds).view(n_layers, 1, 1)


def discover_sleep_linear_targets(
    model: nn.Module,
    include_shared_mlp: bool = True,
) -> list[tuple[str, nn.Module, str, nn.Linear]]:
    """
    Discover text-decoder `nn.Linear` targets for neocortical Sleep consolidation:
      - Attention: `q_proj`, `k_proj`, `v_proj`, `o_proj`
      - Optional shared dense MLP (e.g. Gemma-4 parallel dense MLP): `gate_proj`, `up_proj`, `down_proj`
    Walks strictly inside `get_text_layers(model)` and explicitly excludes `vision_tower`,
    `audio_tower`, multimodal projectors, MoE routers, and fused 3D expert tensors.
    """
    allowed = {"q_proj", "k_proj", "v_proj", "o_proj"}
    if include_shared_mlp:
        allowed |= {"gate_proj", "up_proj", "down_proj"}
    forbidden_parts = ("vision", "audio", "mm_projector", "multi_modal", "router")

    targets: list[tuple[str, nn.Module, str, nn.Linear]] = []
    layers = get_text_layers(model)
    for li, layer in enumerate(layers):
        for sub_name, parent in layer.named_modules():
            full_parent = f"layer_{li}.{sub_name}" if sub_name else f"layer_{li}"
            if "experts" in sub_name.split(".") or any(bad in full_parent.lower() for bad in forbidden_parts):
                continue
            for attr, child in list(parent._modules.items()):
                if attr not in allowed or child is None:
                    continue
                if not isinstance(child, nn.Linear):
                    raise TypeError(f"Unsupported Sleep projection {full_parent}.{attr}: {type(child).__name__}")
                full_name = f"{full_parent}.{attr}"
                if any(bad in full_name.lower() for bad in forbidden_parts):
                    continue
                targets.append((full_name, parent, attr, child))
    config = getattr(model, "config", None)
    config = getattr(config, "text_config", config)
    if getattr(config, "model_type", None) == "gemma4_text" and config.enable_moe_block:
        found = {name for name, _, _, _ in targets}
        for li, layer in enumerate(layers):
            required = {"self_attn.q_proj", "self_attn.o_proj"}
            if not getattr(layer.self_attn, "is_kv_shared_layer", False):
                required.add("self_attn.k_proj")
                if not (config.attention_k_eq_v and config.layer_types[li] == "full_attention"):
                    required.add("self_attn.v_proj")
            if include_shared_mlp:
                required.update(f"mlp.{attr}" for attr in ("gate_proj", "up_proj", "down_proj"))
            missing = {f"layer_{li}.{leaf}" for leaf in required} - found
            if missing or get_experts_module(layer) is None:
                raise RuntimeError(f"Incomplete Gemma hybrid layer {li}: dense={sorted(missing)}, "
                                   f"routed_experts={get_experts_module(layer) is not None}")
    return targets


def group_sleep_linear_targets(
    sleep_targets: list[tuple[str, nn.Module, str, nn.Linear]],
) -> tuple[dict[str, str], list[tuple[str, nn.Linear]]]:
    """
    Group neocortical Sleep targets that share the EXACT same input activation vector:
      - `q_proj`, `k_proj`, `v_proj` under the same parent -> one shared `__qkv__` basis
      - `o_proj` -> `__o__` basis
      - `gate_proj`, `up_proj` under the same parent -> one shared `__gate_up__` basis
      - `down_proj` -> `__down__` basis
    Cuts Streaming Gram-SVD compute AND GPU basis VRAM roughly in half on 26B/30B MoEs
    (e.g. 205 Gemma-4 linears -> ~120 input spaces; 192 Qwen3-30B linears -> 96 spaces).
    """
    target_to_group: dict[str, str] = {}
    group_reps: list[tuple[str, nn.Linear]] = []
    seen_groups: set[str] = set()
    for full_name, _parent, attr, lin in sleep_targets:
        full_parent = full_name.rsplit(".", 1)[0] if "." in full_name else full_name
        d_in = int(lin.in_features)
        if attr in ("q_proj", "k_proj", "v_proj"):
            gkey = f"{full_parent}.__qkv__{d_in}"
        elif attr == "o_proj":
            gkey = f"{full_parent}.__o__{d_in}"
        elif attr in ("gate_proj", "up_proj"):
            gkey = f"{full_parent}.__gate_up__{d_in}"
        elif attr == "down_proj":
            gkey = f"{full_parent}.__down__{d_in}"
        else:
            gkey = f"{full_name}__{d_in}"
        target_to_group[full_name] = gkey
        if gkey not in seen_groups:
            seen_groups.add(gkey)
            group_reps.append((gkey, lin))
    return target_to_group, group_reps


@torch.no_grad()
def _merge_sleep_weight(adapter, basis, name: str) -> np.ndarray:
    """Merge in bounded row blocks. Report squared responses before and after storage rounding."""
    weight = adapter.base.weight
    a = adapter.lora_A.float() if basis is None else adapter.projected_A().float()
    refs = [] if basis is None else [basis.R_bg.to(weight.device), basis.R_mem.to(weight.device)]
    # Axes: proposed/stored update, background/memory domain, numerator/isotropic denominator.
    stats = torch.zeros((2, 2, 2), device=weight.device)
    energies = [r.square().sum() / weight.shape[1] for r in refs]
    for start in range(0, weight.shape[0], 256):
        block = weight[start:start + 256]
        original = block.float()
        delta = adapter.lora_B[start:start + 256].float() @ a
        merged = (original + delta).to(weight.dtype)
        if not torch.isfinite(merged).all():
            raise FloatingPointError(f"Unrepresentable Sleep merge on {name}")
        if refs:
            updates = torch.stack((delta, merged.float() - original))
            norm_sq = updates.square().sum(dim=(1, 2))
            for domain, ref in enumerate(refs):
                if ref.numel():
                    stats[:, domain, 0] += (updates @ ref.T).square().sum(dim=(1, 2))
                    stats[:, domain, 1] += norm_sq * energies[domain]
        block.copy_(merged)
    return stats.double().cpu().numpy()


def _basis_storage_bytes(*tables: dict[str, osw.LayerNullSpaceBasis]) -> int:
    storages = {}
    for table in tables:
        for basis in table.values():
            for tensor in vars(basis).values():
                if torch.is_tensor(tensor):
                    storage = tensor.untyped_storage()
                    storages[storage.data_ptr()] = storage.nbytes()
    return sum(storages.values())


@torch.no_grad()
def _append_moe_memory(old, initial, rows: torch.Tensor, mem_basis_weight: float):
    """Append independent directions in unused rank slots. Pin all earlier rows and ridge weights."""
    room = min(old.d, old.k_max) - len(old.V_prot)
    if room <= 0:
        return old
    protected = old.V_prot.double()
    residual = rows.double()
    # Reorthogonalize before extracting directions, especially for nearly collinear dreams.
    for _ in range(2):
        residual = residual - (residual @ protected.T) @ protected
    _, singular, vectors = torch.linalg.svd(residual, full_matrices=False)
    tol = torch.finfo(rows.dtype).eps * rows.norm().item()
    count = min(room, int((singular > tol).sum()))
    if count == 0:
        return old
    strengths = singular[:count].float()
    # Use the shared domain weighting and ridge rule on only the incoming directions.
    incoming = copy.copy(initial)
    incoming.append_cycle_memory(strengths[:, None] * vectors[:count].float(), strengths,
                                 mem_basis_weight=mem_basis_weight)
    n_bg = len(initial.V_bg)
    new = copy.copy(old)
    for key in ("V_mem", "S_mem", "R_mem"):
        setattr(new, key, torch.cat((getattr(old, key), getattr(incoming, key))))
    for key in ("V_prot", "S_prot", "w_prot"):
        setattr(new, key, torch.cat((getattr(old, key), getattr(incoming, key)[n_bg:])))
    if not all(torch.isfinite(t).all() for t in (new.R_mem, new.V_prot, new.w_prot)):
        raise FloatingPointError("Nonfinite MoE memory basis")
    return new


@torch.no_grad()
def _collect_neocortex_activation_svds(
    model: nn.Module,
    group_reps: list[tuple[str, nn.Linear]],
    batches: list[tuple[torch.Tensor, Optional[torch.Tensor]]],
    k_out: int,
    stream_device: Optional[torch.device] = None,
) -> dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float]]:
    """
    Collect single-pass Streaming Gram-SVD right singular vectors for each unique
    neocortical input group in `group_reps`. Persistent SVD accumulators live on CPU by default.
    """
    if not group_reps or not batches:
        raise ValueError("Missing projection groups or calibration inputs")
    model_dev = next(model.parameters()).device
    acc_dev = stream_device if stream_device is not None else torch.device("cpu")

    fwd_params = {}
    # Check if model.forward accepts `attention_mask` (HF models do; tiny test stubs may not)
    try:
        fwd_params = inspect.signature(model.forward).parameters
        accepts_attn_mask = (
            "attention_mask" in fwd_params
            or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in fwd_params.values())
        )
    except (TypeError, ValueError):
        accepts_attn_mask = True

    # Calibration needs hidden activations only. Avoid a full 262k-token vocabulary head.
    forward_kw = {"logits_to_keep": 1} if "logits_to_keep" in fwd_params else {}
    accs: dict[str, osw.StreamingGramSVD] = {}
    hooks = []
    cur_mask_holder: list[Optional[torch.Tensor]] = [None]

    for gkey, rep_lin in group_reps:
        d_in = int(rep_lin.in_features)
        r_buf = min(d_in, max(1, int(k_out)) + 32)
        accs[gkey] = osw.StreamingGramSVD(d_in, r_buf, device=acc_dev)

        def _make_hook(key: str, dim_in: int):
            def _fn(_m, inp, _out):
                if not inp or inp[0] is None:
                    return
                x = inp[0].detach()
                x2 = x.reshape(-1, dim_in)
                msk = cur_mask_holder[0]
                if msk is not None:
                    if msk.numel() != x2.shape[0]:
                        raise ValueError(f"Activation/mask length mismatch for {key}")
                    msk_dev = msk if msk.device == x2.device else msk.to(x2.device)
                    x2 = x2[msk_dev]
                accs[key].update(x2)
            return _fn

        hooks.append(rep_lin.register_forward_hook(_make_hook(gkey, d_in)))

    was_training = model.training
    model.eval()
    try:
        for inp_ids, attn_mask in batches:
            inp_d = inp_ids.to(model_dev)
            if attn_mask is not None:
                mask_d = attn_mask.to(model_dev)
                cur_mask_holder[0] = mask_d.bool().reshape(-1)
                if accepts_attn_mask:
                    model(input_ids=inp_d, attention_mask=mask_d, use_cache=False, **forward_kw)
                else:
                    model(input_ids=inp_d, use_cache=False, **forward_kw)
            else:
                cur_mask_holder[0] = None
                model(input_ids=inp_d, use_cache=False, **forward_kw)
    finally:
        cur_mask_holder[0] = None
        for h in hooks:
            h.remove()
        model.train(was_training)

    out: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float]] = {}
    for gkey, acc in accs.items():
        out[gkey] = acc.finalize(k_out=k_out)
        v, strength, rows, _, _ = out[gkey]
        if not strength.numel() or not (strength > 0).any() or not all(
            torch.isfinite(t).all() for t in (v, strength, rows)
        ):
            raise RuntimeError(f"No finite, nonzero calibration directions for {gkey}")
    accs.clear()
    if acc_dev.type == "cuda":
        torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------------------
# Prompt Formatting & Evaluation Helpers (Qwen3-MoE + Gemma-4 Safe)
# ---------------------------------------------------------------------------
def make_moe_qa_prompt(tok, question: str, is_gemma: bool = False) -> str:
    if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
        if is_gemma:
            msgs = [
                {
                    "role": "user",
                    "content": (
                        "Answer the question with only the short factual answer, nothing else.\n\n"
                        f"Question: {question.strip()}"
                    ),
                }
            ]
        else:
            msgs = [
                {"role": "system", "content": "Answer the question with only the short factual answer, nothing else."},
                {"role": "user", "content": question.strip()},
            ]
        try:
            return tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return f"Question: {question.strip()}\nAnswer:"


def make_moe_mmlu_prompt(tok, item: dict[str, Any]) -> str:
    letters = ["A", "B", "C", "D"]
    choices = "\n".join(f"{l}. {c}" for l, c in zip(letters, item["choices"]))
    q = (
        f"Question ({item['subject'].replace('_', ' ')}):\n"
        f"{item['question']}\n{choices}\n"
        "Answer with only the letter (A, B, C, or D)."
    )
    if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
        msgs = [{"role": "user", "content": q}]
        try:
            return tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return f"{q}\nAnswer:"


def format_chat_anchor_text(tok, lead: str, cont: str, is_gemma: bool = False) -> str:
    """Format an unlabeled passage (lead + continuation) using the model's native chat template."""
    if is_gemma:
        if not getattr(tok, "chat_template", None):
            raise ValueError("Gemma Chat-KL requires its native chat template")
        return make_moe_qa_prompt(tok, f"What follows this passage?\n\n{lead}", is_gemma=True) + cont
    user_msg = f"Continue the following encyclopedic passage naturally:\n\n{lead}"
    if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
        msgs = [{"role": "user", "content": user_msg}]
        try:
            p_txt = tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            p_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return p_txt + cont
    return f"User: {user_msg}\nAssistant: {cont}"


def load_chat_anchor_chunks(
    tok,
    split: str = "train[:4000]",
    n_chunks: int = 32,
    seqlen: int = 128,
    is_gemma: bool = False,
) -> torch.Tensor:
    """
    Build chat-framed continuation anchor chunks [n_chunks, seqlen] from unlabeled WikiText-103
    paragraphs formatted with `apply_chat_template`. Keeps KL-anchored sleep and perplexity
    evaluation on the instruction-tuned manifold for chat/multimodal models (e.g. Gemma-4-it).
    """
    from datasets import load_dataset

    wt = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split=split)
    chunks: list[list[int]] = []
    for row in wt:
        txt = row["text"].strip()
        if len(txt) < 320 or txt.startswith("="):
            continue
        words = txt.split()
        if len(words) < 60:
            continue
        lead = " ".join(words[:18])
        cont = " ".join(words[18:])
        prefix = format_chat_anchor_text(tok, lead, "", is_gemma=is_gemma)
        prompt_ids = tok(prefix, add_special_tokens=False).input_ids
        ids = prompt_ids + tok(cont, add_special_tokens=False).input_ids
        if len(prompt_ids) < seqlen <= len(ids):
            chunks.append(ids[:seqlen])
            if len(chunks) >= n_chunks:
                break
    if len(chunks) != n_chunks:
        raise RuntimeError(f"Only {len(chunks)}/{n_chunks} usable chat paragraphs in {split}")
    return torch.tensor(chunks, dtype=torch.long)


def encode_moe_qa_pair(
    tok, question: str, answer: str, is_gemma: bool = False, device: Optional[torch.device] = None
) -> tuple[torch.Tensor, torch.Tensor, int]:
    p_txt = make_moe_qa_prompt(tok, question, is_gemma=is_gemma)
    eos = tok.eos_token or ""
    p_ids = tok(p_txt, add_special_tokens=False).input_ids
    f_ids = p_ids + tok(answer.strip() + eos, add_special_tokens=False).input_ids
    inp = torch.tensor([f_ids], dtype=torch.long, device=device)
    lbl = inp.clone()
    lbl[:, : len(p_ids)] = -100
    return inp, lbl, len(p_ids)


def compute_moe_prompt_prefix_len(tok, is_gemma: bool = False) -> int:
    empty = tok(make_moe_qa_prompt(tok, "", is_gemma=is_gemma), add_special_tokens=False).input_ids
    return max(0, len(empty) - 10)


@torch.no_grad()
def eval_moe_qa(
    model: nn.Module,
    tok,
    items: list[dict[str, Any]],
    q_key: str = "q",
    is_gemma: bool = False,
    bsz: int = 64,
) -> dict[str, Any]:
    if not items:
        return {"f1": 0.0, "em": 0.0, "f1s": []}
    prompts = [make_moe_qa_prompt(tok, x[q_key], is_gemma=is_gemma) for x in items]
    order = sorted(range(len(prompts)), key=lambda idx: len(prompts[idx]))
    sorted_preds = batched_generate(model, tok, [prompts[j] for j in order], max_new_tokens=16, bsz=bsz)
    preds = [""] * len(prompts)
    for orig_j, p in zip(order, sorted_preds):
        preds[orig_j] = p
    f1s, ems = [], []
    for x, p in zip(items, preds):
        f1, em = token_f1(p, x["aliases"])
        f1s.append(f1)
        ems.append(em)
    return {
        "f1": round(100.0 * float(np.mean(f1s)), 2),
        "em": round(100.0 * float(np.mean(ems)), 2),
        "f1s": f1s,
    }


@torch.no_grad()
def eval_moe_mmlu(model: nn.Module, tok, items: list[dict[str, Any]], bsz: int = 16) -> float:
    if not items:
        return 0.0
    model.eval()
    device = next(model.parameters()).device
    orig_side = getattr(tok, "padding_side", "right")
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    letter_ids = [tok.encode(l, add_special_tokens=False)[0] for l in ["A", "B", "C", "D"]]
    letter_t = torch.tensor(letter_ids, dtype=torch.long, device=device)
    prompts = [make_moe_mmlu_prompt(tok, x) for x in items]
    order = sorted(range(len(prompts)), key=lambda idx: len(prompts[idx]))
    correct = 0
    last_only = {"logits_to_keep": 1} if "logits_to_keep" in inspect.signature(model.forward).parameters else {}
    try:
        for i in range(0, len(order), bsz):
            idxs = order[i : i + bsz]
            enc = tok([prompts[j] for j in idxs], return_tensors="pt", padding=True, truncation=True, max_length=1024,
                      add_special_tokens=False)
            enc_dev = {k: v.to(device) for k, v in enc.items()}
            logits = model(**enc_dev, use_cache=False, **last_only).logits[:, -1, :]
            preds = logits.index_select(1, letter_t).argmax(dim=-1).cpu().tolist()
            for p, j in zip(preds, idxs):
                if p == items[j]["answer"]:
                    correct += 1
    finally:
        tok.padding_side = orig_side
    return round(100.0 * correct / max(1, len(items)), 2)


def _write_json_atomic(path: Path, payload: dict) -> None:
    """Publish a complete JSON document, retaining the last checkpoint on write failure."""
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(payload, f, indent=2, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
            f.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


@torch.no_grad()
def prepare_moe_tqa_split(
    model: nn.Module,
    tok,
    cache_path: str,
    n_unknown: int = 1000,
    n_known: int = 150,
    is_gemma: bool = False,
    scan_bsz: int = 128,
) -> dict[str, Any]:
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            cached = json.load(f)
        if len(cached.get("unknown", [])) >= n_unknown and len(cached.get("known", [])) >= n_known:
            return cached

    from datasets import load_dataset

    print(
        f"Scanning TriviaQA for {n_unknown} strictly-unknown (base F1 == 0) + {n_known} known facts...",
        flush=True,
    )
    unknown: list[dict[str, Any]] = []
    known: list[dict[str, Any]] = []
    seen_q: set[str] = set()

    for split_spec in ("validation", "train[:10000]"):
        if len(unknown) >= n_unknown and len(known) >= n_known:
            break
        raw = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split=split_spec)
        cand_buf: list[dict[str, Any]] = []
        for row in raw:
            q = row["question"].strip()
            a = row["answer"]["value"].strip()
            if not q or not a or not (2 <= len(a) <= 60):
                continue
            ql = q.lower()
            if ql in seen_q:
                continue
            seen_q.add(ql)
            aliases = list(dict.fromkeys([a] + list(row["answer"].get("aliases", []))))
            cand_buf.append({"q": q, "a": a, "aliases": aliases})
            if len(cand_buf) >= 512:
                preds = batched_generate(
                    model,
                    tok,
                    [make_moe_qa_prompt(tok, x["q"], is_gemma=is_gemma) for x in cand_buf],
                    max_new_tokens=16,
                    bsz=scan_bsz,
                )
                for x, p in zip(cand_buf, preds):
                    f1, _ = token_f1(p, x["aliases"])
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
            preds = batched_generate(
                model,
                tok,
                [make_moe_qa_prompt(tok, x["q"], is_gemma=is_gemma) for x in cand_buf],
                max_new_tokens=16,
                bsz=scan_bsz,
            )
            for x, p in zip(cand_buf, preds):
                f1, _ = token_f1(p, x["aliases"])
                if f1 == 0.0 and len(unknown) < n_unknown:
                    unknown.append(x)
                elif f1 >= 0.8 and len(known) < n_known:
                    known.append(x)

    if len(unknown) < n_unknown:
        raise RuntimeError(f"Only found {len(unknown)} unknown TriviaQA facts (requested {n_unknown})")
    out = {"unknown": unknown[:n_unknown], "known": known[:n_known]}
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    _write_json_atomic(Path(cache_path), out)
    return out


# ---------------------------------------------------------------------------
# Dual-Timescale Sleep-WONM MoE Controller
# ---------------------------------------------------------------------------
@dataclass
class SleepMoEWONMConfig:
    mode: str = "v2_sleep_moe_kl"       # v1_moe_hard_c1 | v2_sleep_moe_kl
    top_k: int = 256
    step_scale: float = 0.40            # ~0.40 on Qwen3-30B-A3B, ~1.0 on double-RMSNorm Gemma-4
    max_lr: float = 1.0
    per_layer_norm: bool = True
    steps_per_example: int = 3
    stop_loss: float = 0.05
    c_max: int = 1
    bg_protect_quantile: float = 0.85
    beta_stream: float = 2.0
    gamma_floor: float = 0.01
    min_act_rel: float = 0.05
    alloc_policy: str = "per_layer"     # per_layer | global
    # Optional capacity-overflow stress test (1.0 = full MoE; e.g. 0.04 = 4% writable Wake bank)
    stress_slot_cap_frac: float = 1.0
    stress_seed: int = 42
    # Sleep phase: label-free dreaming + coarsened top-K KL-anchored neocortical consolidation
    sleep_rank: int = 32
    sleep_epochs: int = 3
    sleep_bsz: int = 8
    sleep_lr: float = 1e-4
    lambda_kl: float = 5.0
    include_shared_mlp: bool = True
    max_dreams_current: int = 500
    max_dreams_past: int = 200
    dream_max_new_tokens: int = 16
    dream_bsz: int = 64
    grad_ckpt_sleep: bool = False
    # Optional Progressive Null-Space Orthogonal Sleep (--ortho-sleep, default False!)
    ortho_sleep: bool = False
    lambda_null: float = 0.01
    k_bg: int = 128
    k_mem_per_cycle: int = 24
    k_max: int = 256
    mem_basis_weight: float = 1.0
    basis_dtype: str = "auto"           # auto (fp16 on cuda, fp32 on cpu) | fp16 | fp32


class SleepMoEWONMController:
    """
    Dual-Timescale Sleep-WONM Controller for fused 3D MoEs (`in_out` and `out_in`):
      - Wake phase: Zero-gradient-buffer Sparse-Delta Folding on fused 3D MoE `down_proj`
        (preserving `grouped_mm` fast path, exact FP32 accumulation, and bitwise revert).
      - Sleep phase: Label-free teacher dreaming -> exact bitwise revert of transient Wake
        MoE slots -> lightweight FP32 low-rank neocortical adapters on text-decoder attention
        (+ shared dense MLP if present, strictly excluding `vision_tower` & routers) with
        `L_dream + lambda_kl * KL_topK(K=64)` -> in-place merge -> recalibrate `bg_e2` ->
        100% Wake-slot reset (`usage_count = 0`).
      - Two-ledger exact bitwise `restore_all()` restoring all modified weights.
    """

    def __init__(self, model: nn.Module, cfg: SleepMoEWONMConfig):
        self.model = model
        self.cfg = cfg
        self.layers = get_text_layers(model)

        self.moe_layer_indices: list[int] = []
        self.experts_mods: list[nn.Module] = []
        self.layouts: list[dict[str, Any]] = []
        for idx, layer in enumerate(self.layers):
            em = get_experts_module(layer)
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
        self._capture_kwargs = {"logits_to_keep": 1} if "logits_to_keep" in inspect.signature(model.forward).parameters else {}

        # Relative per-layer weight RMS (mean-normalized to 1.0)
        if any(any(info[k] != info0[k] for k in ("num_experts", "d_ff", "d_model")) for info in self.layouts):
            raise ValueError("MoE layers have incompatible expert dimensions")
        # Reduce one expert at a time instead of expanding a whole Gemma layer to FP32.
        raw_rms = []
        for em in self.experts_mods:
            w = em.down_proj.detach()
            sums = torch.stack([expert.float().square().sum() for expert in w.unbind()])
            raw_rms.append(float((sums.sum() / w.numel()).sqrt()))
        self.mean_w_rms = sum(raw_rms) / max(1, len(raw_rms))
        self.layer_w_rms = [r / max(1e-8, self.mean_w_rms) for r in raw_rms]

        # Lightweight online MoE state
        self.bg_e2 = torch.zeros((self.n_layers, self.num_experts, self.d_ff), dtype=torch.float32, device=self.device)
        self.med_bg = torch.full((self.n_layers, 1, 1), 1e-4, dtype=torch.float32, device=self.device)
        self.hub_shield = torch.zeros((self.n_layers, self.num_experts, self.d_ff), dtype=torch.bool, device=self.device)
        self.capacity_block = torch.zeros(
            (self.n_layers, self.num_experts, self.d_ff), dtype=torch.bool, device=self.device
        )
        self.stream_e2_sum = torch.zeros(
            (self.n_layers, self.num_experts, self.d_ff), dtype=torch.float32, device=self.device
        )
        self.usage_count = torch.zeros(
            (self.n_layers, self.num_experts, self.d_ff), dtype=torch.int32, device=self.device
        )
        self.total_usage_ever = torch.zeros(
            (self.n_layers, self.num_experts, self.d_ff), dtype=torch.int32, device=self.device
        )
        self.cycle_seen = 0
        self.total_seen = 0
        self.n_clipped_steps = 0

        # Capture & Sparse-Delta Folding runtime hooks
        self.capture_buf: Optional[torch.Tensor] = None
        self.capture_start_tok: int = 0
        self.capture_end_tok: Optional[int] = None
        self.capture_n_tok: int = 0
        self.active_deltas: Optional[dict[int, dict[int, tuple[torch.Tensor, nn.Parameter]]]] = None

        # Two-ledger exact bitwise rollback (only touched expert columns and dense targets)
        self._cycle_wake_ledger: dict[tuple[int, int, int], torch.Tensor] = {}
        self._neocortex_undo_ledger: dict[str, tuple[nn.Linear, torch.Tensor]] = {}

        # Unlabeled prompt banks for label-free Sleep dreaming (ZERO ground-truth answers!)
        self._cycle_prompts: list[str] = []
        self._past_prompts: list[str] = []
        self.sleep_events: list[dict[str, Any]] = []

        # Discover text-decoder neocortical targets once (vision_tower excluded!)
        self.sleep_targets = discover_sleep_linear_targets(model, include_shared_mlp=cfg.include_shared_mlp)
        self._sleep_target_groups, self._sleep_group_reps = group_sleep_linear_targets(self.sleep_targets)

        # Optional Progressive Null-Space Orthogonal Sleep bases (FP32 CPU master copies!)
        self.ortho_bases: dict[str, osw.LayerNullSpaceBasis] = {}
        self._init_ortho_bases: dict[str, osw.LayerNullSpaceBasis] = {}

        self._orig_forwards: list[Any] = []
        self._installed = False
        self.install_wrappers()
        self._build_capacity_block()

    def _build_capacity_block(self) -> None:
        """Optionally restrict writable hippocampal bank to `stress_slot_cap_frac` for >100% capacity stress tests."""
        frac = float(self.cfg.stress_slot_cap_frac)
        if frac >= 0.999999:
            self.capacity_block.zero_()
            return
        frac = max(1e-4, min(1.0, frac))
        gen = torch.Generator(device="cpu").manual_seed(int(self.cfg.stress_seed))
        # Deterministic per-layer selection of allowed slots so every layer stays balanced
        ed_size = self.num_experts * self.d_ff
        n_allow = max(1, int(round(frac * ed_size)))
        block_cpu = torch.ones((self.n_layers, ed_size), dtype=torch.bool)
        for li in range(self.n_layers):
            perm = torch.randperm(ed_size, generator=gen)[:n_allow]
            block_cpu[li, perm] = False
        self.capacity_block = block_cpu.view(self.n_layers, self.num_experts, self.d_ff).to(self.device)

    @property
    def writable_slots(self) -> int:
        return int((~(self.hub_shield | self.capacity_block)).sum().item())

    def install_wrappers(self) -> None:
        if self._installed:
            return
        self._orig_forwards = []
        for li, (exp_mod, linfo) in enumerate(zip(self.experts_mods, self.layouts)):
            orig_fwd = exp_mod.forward
            self._orig_forwards.append(orig_fwd)
            sig = linfo["fwd_sig"]

            def make_wrapped(idx: int, mod: nn.Module, orig: Any, info: dict[str, Any], fwd_sig: inspect.Signature):
                def wrapped_forward(*args, **kwargs):
                    # Zero-overhead direct passthrough (preserves grouped_mm fast path during eval & sleep!)
                    if self.capture_buf is None and self.active_deltas is None:
                        return orig(*args, **kwargs)

                    hidden_states, top_k_index, top_k_weights = extract_moe_forward_tensors(fwd_sig, args, kwargs)
                    hs_2d = hidden_states.reshape(-1, info["d_model"])
                    tki_2d = top_k_index.reshape(-1, top_k_index.shape[-1])
                    tkw_2d = top_k_weights.reshape(-1, top_k_weights.shape[-1])

                    out = orig(*args, **kwargs)
                    orig_shape = out.shape

                    if self.capture_buf is not None:
                        with torch.no_grad():
                            s = self.capture_start_tok
                            e = self.capture_end_tok
                            hs_sl = hs_2d[s:e] if e is not None else hs_2d[s:]
                            tki_sl = tki_2d[s:e] if e is not None else tki_2d[s:]
                            tkw_sl = tkw_2d[s:e] if e is not None else tkw_2d[s:]
                            if hs_sl.shape[0] == 0:
                                hs_sl, tki_sl, tkw_sl = hs_2d[-1:], tki_2d[-1:], tkw_2d[-1:]
                            if idx == 0:
                                self.capture_n_tok += int(hs_sl.shape[0])
                            emask = F.one_hot(tki_sl.long(), num_classes=info["num_experts"] + 1).permute(2, 1, 0)
                            ehit = torch.greater(emask.sum(dim=(-1, -2)), 0).nonzero()
                            for e_t in ehit:
                                e_i = int(e_t[0].item())
                                if e_i >= info["num_experts"]:
                                    continue
                                k_pos, tok_idx = torch.where(emask[e_i])
                                cs = hs_sl[tok_idx]
                                act = compute_expert_act(mod, info, e_i, cs).float() * tkw_sl[tok_idx, k_pos, None].float()
                                self.capture_buf[idx, e_i] += act.pow(2).sum(dim=0)
                        return out

                    layer_deltas = self.active_deltas.get(idx, None) if self.active_deltas is not None else None
                    if not layer_deltas:
                        return out

                    out_2d = out.reshape(-1, info["d_model"])
                    delta_out = torch.zeros_like(out_2d)
                    with torch.no_grad():
                        emask = F.one_hot(tki_2d.long(), num_classes=info["num_experts"] + 1).permute(2, 1, 0)
                    for e_i, (cols_t, d_param) in layer_deltas.items():
                        k_pos, tok_idx = torch.where(emask[e_i])
                        if tok_idx.numel() == 0:
                            continue
                        # Keep cs & top_k_weights in autograd graph for exact multi-layer backprop!
                        cs = hs_2d[tok_idx]
                        act_sel = compute_expert_act(mod, info, e_i, cs, cols_t=cols_t) * tkw_2d[tok_idx, k_pos, None]
                        contrib = F.linear(act_sel.to(d_param.dtype), d_param).to(delta_out.dtype)
                        delta_out = delta_out.index_add(0, tok_idx, contrib)
                    return (out_2d + delta_out).reshape(orig_shape)

                return wrapped_forward

            exp_mod.forward = make_wrapped(li, exp_mod, orig_fwd, linfo, sig)
        self._installed = True

    def remove_wrappers(self) -> None:
        if not self._installed:
            return
        for exp_mod, orig in zip(self.experts_mods, self._orig_forwards):
            exp_mod.forward = orig
        self._installed = False
        self.capture_buf = None
        self.active_deltas = None

    def set_background_energy(self, bg_e2: torch.Tensor) -> None:
        if bg_e2.shape != self.usage_count.shape or not torch.isfinite(bg_e2).all():
            raise ValueError("Invalid MoE background energy")
        self.bg_e2 = bg_e2.to(device=self.device, dtype=torch.float32)
        self.med_bg = nonzero_moe_median(self.bg_e2)
        if self.cfg.bg_protect_quantile < 1.0:
            q_thresh = torch.quantile(self.bg_e2.view(self.n_layers, -1), self.cfg.bg_protect_quantile, dim=1)
            self.hub_shield = self.bg_e2 > q_thresh.view(self.n_layers, 1, 1)
        else:
            self.hub_shield = torch.zeros_like(self.hub_shield)

    @torch.no_grad()
    def measure_moe_bg_energy(self, wt_bg_ids: torch.Tensor, bsz: int = 4) -> torch.Tensor:
        """Measure router-weighted background energy E[a_tilde_{l,e,j}^2] on WikiText chunks."""
        was_training = self.model.training
        self.capture_buf = torch.zeros(
            (self.n_layers, self.num_experts, self.d_ff), dtype=torch.float32, device=self.device
        )
        self.capture_start_tok = 0
        self.capture_end_tok = None
        self.capture_n_tok = 0
        self.model.eval()
        try:
            for i in range(0, wt_bg_ids.shape[0], bsz):
                b = wt_bg_ids[i : i + bsz].to(self.device)
                self.model(input_ids=b, use_cache=False, **self._capture_kwargs)
            bg_e2 = (self.capture_buf / max(1, self.capture_n_tok)).cpu()
        finally:
            self.capture_buf = None
            self.model.train(was_training)
        return bg_e2

    def _select_slots(self, cur_e2: torch.Tensor) -> dict[int, dict[int, torch.Tensor]]:
        k_req = min(max(0, int(self.cfg.top_k)), self.total_slots)
        if k_req == 0:
            return {}

        stream_mean = (
            (self.stream_e2_sum / float(self.cycle_seen)) if self.cycle_seen > 0 else torch.zeros_like(self.bg_e2)
        )
        base_denom = self.bg_e2 + self.cfg.beta_stream * stream_mean + self.cfg.gamma_floor * self.med_bg
        raw_scores = cur_e2 / base_denom

        locked = self.hub_shield | self.capacity_block | (self.usage_count >= self.cfg.c_max) | (cur_e2 <= 0.0)
        if self.cfg.min_act_rel > 0.0:
            dead_mask = cur_e2 < (self.cfg.min_act_rel * self.med_bg)
            live_avail = (~locked) & (~dead_mask)
            if int(live_avail.sum().item()) >= k_req:
                locked = locked | dead_mask

        per_le_lists: dict[int, dict[int, list[int]]] = {}
        ed_size = self.num_experts * self.d_ff

        if self.cfg.alloc_policy == "per_layer":
            per_l = k_req // self.n_layers
            rem = k_req - per_l * self.n_layers
            if per_l == 0:
                peaks = []
                for li in range(self.n_layers):
                    sc_l = raw_scores[li].masked_fill(locked[li], -1.0).reshape(-1)
                    pv, pfi = sc_l.max(dim=0)
                    if float(pv.item()) > 0.0:
                        fi = int(pfi.item())
                        peaks.append((float(pv.item()), li, fi // self.d_ff, fi % self.d_ff))
                peaks.sort(key=lambda t: t[0], reverse=True)
                for _v, li, ei, ci in peaks[:rem]:
                    per_le_lists.setdefault(li, {}).setdefault(ei, []).append(ci)
            else:
                for li in range(self.n_layers):
                    k_l = per_l + (1 if li < rem else 0)
                    sc_l = raw_scores[li].masked_fill(locked[li], -1.0).reshape(-1)
                    vals, flat_idx = torch.topk(sc_l, min(k_l, ed_size))
                    for v, fi in zip(vals.cpu().tolist(), flat_idx.cpu().tolist()):
                        if v > 0.0:
                            per_le_lists.setdefault(li, {}).setdefault(fi // self.d_ff, []).append(fi % self.d_ff)
        else:
            sc = raw_scores.masked_fill(locked, -1.0).reshape(-1)
            vals, flat_idx = torch.topk(sc, k_req)
            for v, fi in zip(vals.cpu().tolist(), flat_idx.cpu().tolist()):
                if v <= 0.0:
                    continue
                li = fi // ed_size
                rem_i = fi % ed_size
                per_le_lists.setdefault(li, {}).setdefault(rem_i // self.d_ff, []).append(rem_i % self.d_ff)

        return {
            li: {ei: torch.tensor(cols, dtype=torch.long, device=self.device) for ei, cols in ed.items()}
            for li, ed in per_le_lists.items()
        }

    @torch.no_grad()
    def record_and_apply_delta(self, li: int, e_i: int, cols_t: torch.Tensor, delta: torch.Tensor) -> None:
        """Fold FP32 delta `[d_model, k_e]` into `down_proj` for either `out_in` or `in_out` layout."""
        dp = self.experts_mods[li].down_proj.data
        is_out_in = self.layouts[li]["layout"] == "out_in"
        for col in cols_t.cpu().tolist():
            key = (li, e_i, col)
            if key not in self._cycle_wake_ledger:
                if is_out_in:
                    self._cycle_wake_ledger[key] = dp[e_i, :, col].detach().cpu().clone()
                else:
                    self._cycle_wake_ledger[key] = dp[e_i, col, :].detach().cpu().clone()
        cols_dev = cols_t.to(device=dp.device)
        if is_out_in:
            dp[e_i, :, cols_dev] = (
                dp[e_i, :, cols_dev].float() + delta.to(device=dp.device, dtype=torch.float32)
            ).to(dp.dtype)
        else:
            dp[e_i, cols_dev, :] = (
                dp[e_i, cols_dev, :].float() + delta.T.to(device=dp.device, dtype=torch.float32)
            ).to(dp.dtype)

    @torch.no_grad()
    def revert_cycle_wake_slots(self) -> int:
        """Bitwise revert of every MoE `down_proj` column modified in the current Wake cycle."""
        n = len(self._cycle_wake_ledger)
        if n == 0:
            return 0
        for (li, e_i, col), orig_col in self._cycle_wake_ledger.items():
            dp = self.experts_mods[li].down_proj.data
            if self.layouts[li]["layout"] == "out_in":
                dp[e_i, :, col].copy_(orig_col)
            else:
                dp[e_i, col, :].copy_(orig_col)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self._cycle_wake_ledger.clear()
        return n

    @torch.no_grad()
    def restore_all(self) -> dict[str, int]:
        """Exact bitwise rollback of ALL MoE Wake deltas AND ALL Sleep neocortical merges."""
        n_moe = self.revert_cycle_wake_slots()
        n_neo = len(self._neocortex_undo_ledger)
        for _name, (lin_mod, orig_w) in self._neocortex_undo_ledger.items():
            lin_mod.weight.data.copy_(orig_w)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self._neocortex_undo_ledger.clear()

        self.stream_e2_sum.zero_()
        self.usage_count.zero_()
        self.total_usage_ever.zero_()
        self.cycle_seen = 0
        self.total_seen = 0
        self.n_clipped_steps = 0
        self._cycle_prompts.clear()
        self._past_prompts.clear()
        self.sleep_events.clear()
        self.ortho_bases = dict(self._init_ortho_bases)
        return {"moe_cols_restored": n_moe, "neocortex_modules_restored": n_neo}

    @torch.no_grad()
    def calibrate_ortho_bases(
        self,
        anchor_ids: torch.Tensor,
        bsz: int = 4,
    ) -> dict[str, Any]:
        """
        Calibrate immutable t=0 background null-space bases `V_bg` across all grouped
        neocortical Sleep targets using single-pass CPU-accumulated Streaming Gram-SVD.
        """
        if self._init_ortho_bases or self.sleep_events or self._cycle_wake_ledger:
            raise RuntimeError("V_bg must be calibrated once on the pre-Sleep base model")
        if not self._sleep_group_reps or self.cfg.k_bg < 1 or self.cfg.k_max < self.cfg.k_bg:
            raise ValueError("Ortho-Sleep needs dense targets and 0 < k_bg <= k_max")
        t0 = time.time()
        batches = [
            (anchor_ids[i : i + bsz], None)
            for i in range(0, anchor_ids.shape[0], bsz)
        ]
        svds = _collect_neocortex_activation_svds(
            self.model,
            self._sleep_group_reps,
            batches,
            k_out=self.cfg.k_bg,
            stream_device=torch.device("cpu"),
        )
        b_dtype = osw._resolve_basis_dtype(self.cfg.basis_dtype, self.device)
        bases: dict[str, osw.LayerNullSpaceBasis] = {}
        k_vals: list[int] = []
        cap_vals: list[float] = []
        runtime_bytes = 0
        for gkey, rep_lin in self._sleep_group_reps:
            res = svds[gkey]
            d_in = int(rep_lin.in_features)
            basis = osw.build_layer_null_basis_from_domains(
                res,
                None,
                d=d_in,
                k_bg=self.cfg.k_bg,
                k_max=self.cfg.k_max,
                lambda_null=self.cfg.lambda_null,
                chat_bg_weight=0.0,
            )
            bases[gkey] = basis
            k_vals.append(int(basis.V_bg.shape[0]))
            cap_vals.append(float(basis.bg_capture_frac))
            runtime_bytes += basis.runtime_bytes(b_dtype)

        master_bytes = _basis_storage_bytes(bases)
        self.ortho_bases = bases
        self._init_ortho_bases = dict(bases)

        return {
            "n_groups": len(bases),
            "n_targets": len(self.sleep_targets),
            "mean_k_bg": round(float(np.mean(k_vals)), 2) if k_vals else 0.0,
            "mean_bg_capture_frac": round(float(np.mean(cap_vals)), 4) if cap_vals else 0.0,
            "basis_master_fp32_bytes": master_bytes,
            "master_fp32_mb": round(master_bytes / 1e6, 2),
            "runtime_est_mb": round(runtime_bytes / 1e6, 2),
            "calib_sec": round(time.time() - t0, 2),
        }

    @torch.no_grad()
    def _apply_delta_step(
        self, active_deltas: dict[int, dict[int, tuple[torch.Tensor, nn.Parameter]]]
    ) -> dict[str, float]:
        if not active_deltas:
            return {"gnorm": 0.0, "clipped": 0.0}

        if self.cfg.per_layer_norm:
            n_act = len(active_deltas)
            per_l_budget = self.cfg.step_scale / math.sqrt(max(1, n_act))
            tot_norm2 = 0.0
            clipped_any = 0.0
            for li, ed in active_deltas.items():
                l_params = [dp for _, dp in ed.values() if dp.grad is not None]
                if not l_params or not all(torch.isfinite(dp.grad).all() for dp in l_params):
                    continue
                gn = sum(float(dp.grad.float().pow(2).sum().item()) for dp in l_params)
                gn_sqrt = math.sqrt(gn) if math.isfinite(gn) and gn >= 0.0 else float("nan")
                if not math.isfinite(gn_sqrt) or gn_sqrt <= 1e-12:
                    continue
                tot_norm2 += gn
                l_bud = per_l_budget * self.layer_w_rms[li]
                raw_sc = l_bud / gn_sqrt
                sc = min(self.cfg.max_lr, raw_sc)
                if raw_sc > self.cfg.max_lr:
                    clipped_any = 1.0
                for dp in l_params:
                    dp.data -= sc * dp.grad.float()
            if clipped_any > 0.0:
                self.n_clipped_steps += 1
            return {"gnorm": math.sqrt(tot_norm2), "clipped": clipped_any}

        all_params = [dp for ed in active_deltas.values() for _, dp in ed.values() if dp.grad is not None]
        if not all_params or not all(torch.isfinite(dp.grad).all() for dp in all_params):
            return {"gnorm": 0.0, "clipped": 1.0}
        norm2 = sum(float(dp.grad.float().pow(2).sum().item()) for dp in all_params)
        gnorm = math.sqrt(norm2) if math.isfinite(norm2) and norm2 >= 0.0 else float("nan")
        if not math.isfinite(gnorm) or gnorm <= 1e-12:
            return {"gnorm": 0.0, "clipped": 1.0}
        raw_sc = self.cfg.step_scale / gnorm
        sc = min(self.cfg.max_lr, raw_sc)
        clipped = 1.0 if raw_sc > self.cfg.max_lr else 0.0
        if clipped > 0.0:
            self.n_clipped_steps += 1
        for dp in all_params:
            dp.data -= sc * dp.grad.float()
        return {"gnorm": gnorm, "clipped": clipped}

    def learn_example(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        prompt_start: int = 0,
        prompt_text: Optional[str] = None,
    ) -> dict[str, float]:
        """Wake step: claim <= top_k unlocked MoE expert slots and fold exact FP32 sparse deltas."""
        input_ids = input_ids.to(self.device)
        labels = labels.to(self.device)
        was_training = self.model.training

        try:
            for p in self.model.parameters():
                p.requires_grad_(False)

            s0 = min(prompt_start, max(0, input_ids.shape[1] - 1))
            self.capture_buf = torch.zeros(
                (self.n_layers, self.num_experts, self.d_ff), dtype=torch.float32, device=self.device
            )
            self.capture_start_tok = s0
            self.capture_end_tok = None
            self.capture_n_tok = 0
            self.model.eval()
            with torch.no_grad():
                loss_before = float(self.model(input_ids=input_ids, labels=labels, use_cache=False).loss.item())
            cur_e2 = self.capture_buf / max(1, self.capture_n_tok)
            self.capture_buf = None

            if not math.isfinite(loss_before):
                return {"loss_before": loss_before, "loss_after": loss_before, "n_claimed": 0, "n_clipped": 0}

            per_le = self._select_slots(cur_e2)
            self.stream_e2_sum += cur_e2
            self.cycle_seen += 1
            self.total_seen += 1
            if prompt_text is not None:
                self._cycle_prompts.append(prompt_text)

            active_deltas: dict[int, dict[int, tuple[torch.Tensor, nn.Parameter]]] = {}
            delta_params: list[nn.Parameter] = []
            n_claimed = 0
            for li, ed in per_le.items():
                active_deltas[li] = {}
                for ei, cols_t in ed.items():
                    self.usage_count[li, ei, cols_t] += 1
                    self.total_usage_ever[li, ei, cols_t] += 1
                    dp = nn.Parameter(torch.zeros((self.d_model, len(cols_t)), dtype=torch.float32, device=self.device))
                    active_deltas[li][ei] = (cols_t, dp)
                    delta_params.append(dp)
                    n_claimed += len(cols_t)

            clipped_count = 0
            if delta_params:
                self.active_deltas = active_deltas
                self.model.train()
                for st in range(1, self.cfg.steps_per_example + 1):
                    for dp in delta_params:
                        dp.grad = None
                    loss = self.model(input_ids=input_ids, labels=labels, use_cache=False).loss
                    lv = float(loss.item())
                    if not math.isfinite(lv):
                        break
                    if st > 1 and lv < self.cfg.stop_loss:
                        break
                    loss.backward()
                    step_info = self._apply_delta_step(active_deltas)
                    clipped_count += int(step_info["clipped"])
                self.active_deltas = None

                with torch.no_grad():
                    for li, ed in active_deltas.items():
                        for ei, (cols_t, dp) in ed.items():
                            self.record_and_apply_delta(li, ei, cols_t, dp.data)

            self.model.eval()
            with torch.no_grad():
                loss_after = float(self.model(input_ids=input_ids, labels=labels, use_cache=False).loss.item())

            return {
                "loss_before": loss_before,
                "loss_after": loss_after,
                "n_claimed": n_claimed,
                "n_clipped": clipped_count,
            }
        finally:
            self.capture_buf = None
            self.active_deltas = None
            self.model.train(was_training)

    # -----------------------------------------------------------------------
    # Sleep Phase: Label-Free Teacher Dreaming -> Wipe Wake MoE Slots ->
    # KL-Anchored Neocortical Attention (+ Shared MLP) Consolidation -> Reset
    # -----------------------------------------------------------------------
    def sleep_moe_kl(
        self,
        tok,
        wt_bg_ids: torch.Tensor,
        kl_anchors: list[Any],
        seed: int = 42,
        bsz_bg: int = 4,
        ortho_anchor_ids: Optional[torch.Tensor] = None,
        _fault_hook: Optional[Callable[[str], None]] = None,
    ) -> dict[str, Any]:
        """
        Atomic Dual-Timescale MoE Sleep Phase (supports optional `--ortho-sleep`):
          1. Self-generate teacher dream completions from the woken model (with live MoE Wake
             slots active!) using ONLY unlabeled prompts from the finished cycle + past sample.
          2. Snapshot pre-sleep woken MoE columns for exact atomic recovery on fault, then
             bitwise-revert every transient MoE expert Wake slot (`revert_cycle_wake_slots()`).
          3. Snapshot neocortical targets (once, before first sleep) and wrap text-decoder
             attention (`q/k/v/o_proj`) + shared dense MLP (`gate/up/down_proj` if present,
             excluding `vision_tower` & routers) with FP32 `_LowRankLinearAdapter` (or
             `_OrthoLowRankLinearAdapter` with immutable `V_bg` + capped `V_mem` when
             `cfg.ortho_sleep=True`).
          4. Optimize ONLY the lightweight low-rank sleep adapters with
             `L_dream + lambda_kl * D_KL^coarse(K=64 + other)` on cached anchors (exact DPI >= 0).
          5. Check each merged block in the storage dtype. On error, `finally`
             unwraps every adapter and atomically restores exact pre-sleep woken MoE columns
             and controller state (zero partial commits, zero wrapper leaks!).
          6. When `cfg.ortho_sleep=True`, append Cycle m dream singular vectors into `V_mem`
             (preserving immutable `V_bg` unrotated via CPU-accumulated Streaming Gram-SVD).
          7. Recalibrate MoE `bg_e2` and reset `usage_count = 0` so 100% of Wake slots are freed.
        """
        t0 = time.time()
        cycle_idx = len(self.sleep_events) + 1
        was_training = self.model.training
        rng = random.Random(seed + 1000 * cycle_idx)
        use_ortho = bool(self.cfg.ortho_sleep)
        b_dtype = osw._resolve_basis_dtype(self.cfg.basis_dtype, self.device)

        # 1. Label-free teacher dreaming while Wake MoE slots are active (ZERO ground-truth labels!)
        cur_prompts = list(self._cycle_prompts)
        if len(cur_prompts) > self.cfg.max_dreams_current:
            cur_prompts = rng.sample(cur_prompts, self.cfg.max_dreams_current)
        past_sample = list(self._past_prompts)
        if len(past_sample) > self.cfg.max_dreams_past:
            past_sample = rng.sample(past_sample, self.cfg.max_dreams_past)
        dream_prompts = cur_prompts + past_sample

        dream_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        cur_dream_ids: list[torch.Tensor] = []
        n_cur_prompts = len(cur_prompts)
        if self.cfg.lambda_kl > 0 and (not kl_anchors or any(
            not isinstance(a, dict) or a.get("mode") != "coarsened" for a in kl_anchors
        )):
            raise ValueError("Positive lambda_kl requires cached top-K plus other-mass anchors")
        if dream_prompts:
            self.model.eval()
            padding_side = tok.padding_side
            try:
                dream_outs = batched_generate(
                    self.model,
                    tok,
                    dream_prompts,
                    max_new_tokens=self.cfg.dream_max_new_tokens,
                    bsz=min(self.cfg.dream_bsz, max(1, len(dream_prompts))),
                )
            finally:
                tok.padding_side = padding_side
                self.model.train(was_training)
            if len(dream_outs) != len(dream_prompts):
                raise RuntimeError("Dream generator returned an incomplete batch")
            eos = tok.eos_token or ""
            for idx_d, (p_str, y_str) in enumerate(zip(dream_prompts, dream_outs)):
                y_clean = y_str.strip().split("\n")[0].strip()
                if not y_clean:
                    continue
                p_ids = tok(p_str, add_special_tokens=False).input_ids
                f_ids = p_ids + tok(y_clean + eos, add_special_tokens=False).input_ids
                if len(f_ids) <= len(p_ids):
                    continue
                inp = torch.tensor([f_ids], dtype=torch.long)
                lbl = inp.clone()
                lbl[:, : len(p_ids)] = -100
                dream_pairs.append((inp, lbl))
                if idx_d < n_cur_prompts:
                    cur_dream_ids.append(inp[0])

        # 2. Backup pre-sleep woken MoE columns for exact atomic restoration on ANY fault,
        #    then revert transient MoE expert Wake slots bit-exact BEFORE neocortical sleep!
        if not dream_pairs or not self.sleep_targets or self.cfg.sleep_epochs < 1:
            raise RuntimeError("Sleep requires nonempty dreams, dense targets and optimizer steps")
        if use_ortho and self.cfg.k_mem_per_cycle > 0 and not cur_dream_ids:
            raise RuntimeError("No current-cohort dream completions for memory calibration")
        saved_wake_ledger = self._cycle_wake_ledger.copy()
        previous_bases, initial_bases = self.ortho_bases, self._init_ortho_bases
        previous_bg = self.bg_e2, self.med_bg, self.hub_shield
        previous_capture = self.capture_start_tok, self.capture_end_tok, self.capture_n_tok
        current_weight_undo = []

        woken_moe_backup: list[tuple[int, int, int, torch.Tensor]] = []
        with torch.no_grad():
            for li, e_i, col in self._cycle_wake_ledger.keys():
                dp = self.experts_mods[li].down_proj.data
                if self.layouts[li]["layout"] == "out_in":
                    cur_col = dp[e_i, :, col].detach().cpu().clone()
                else:
                    cur_col = dp[e_i, col, :].detach().cpu().clone()
                woken_moe_backup.append((li, e_i, col, cur_col))

        # 3. Install lightweight FP32 low-rank neocortical sleep adapters on text decoder linears
        for p in self.model.parameters():
            p.requires_grad_(False)

        wrapped_records: list[tuple[nn.Module, str, Any, str, str]] = []
        trainable_params: list[nn.Parameter] = []
        new_neo_keys: set[str] = set()
        group_rt_tensors: dict[tuple[str, torch.device], tuple[torch.Tensor, torch.Tensor]] = {}
        basis_runtime_bytes = 0

        cpu_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None
        torch.random.default_generator.manual_seed(seed + 1000 * cycle_idx)
        if cuda_rng is not None:
            with torch.cuda.device(self.device):
                torch.cuda.manual_seed(seed + 1000 * cycle_idx)
        enable_ckpt = self.cfg.grad_ckpt_sleep and not getattr(self.model, "is_gradient_checkpointing", False)

        dream_loss_first: Optional[float] = None
        dream_loss_last = 0.0
        kl_loss_last = 0.0
        kl_tail_masses: list[float] = []
        n_opt_steps = 0
        projection_stats = np.zeros((2, 2, 2), dtype=np.float64)
        succeeded = False

        try:
            n_reverted_cols = self.revert_cycle_wake_slots()
            if use_ortho and not self.ortho_bases:
                calib_ids = ortho_anchor_ids if ortho_anchor_ids is not None else wt_bg_ids
                self.calibrate_ortho_bases(calib_ids, bsz=bsz_bg)
            with torch.no_grad():
                for full_name, parent, attr, lin in self.sleep_targets:
                    if full_name not in self._neocortex_undo_ledger:
                        new_neo_keys.add(full_name)
                        self._neocortex_undo_ledger[full_name] = (lin, lin.weight.detach().to(device="cpu", copy=True))
                    gkey = self._sleep_target_groups[full_name]
                    if use_ortho:
                        lin_dev = lin.weight.device
                        cache_k = (gkey, lin_dev)
                        if cache_k not in group_rt_tensors:
                            v_rt, w_rt = self.ortho_bases[gkey].to_runtime_tensors(lin_dev, b_dtype)
                            group_rt_tensors[cache_k] = (v_rt, w_rt)
                            basis_runtime_bytes += (
                                v_rt.numel() * v_rt.element_size() + w_rt.numel() * w_rt.element_size()
                            )
                        v_rt, w_rt = group_rt_tensors[cache_k]
                        ad: Any = osw._OrthoLowRankLinearAdapter(
                            lin, self.cfg.sleep_rank, V_prot=v_rt, w_prot=w_rt
                        )
                    else:
                        ad = _LowRankLinearAdapter(lin, self.cfg.sleep_rank)
                    wrapped_records.append((parent, attr, ad, full_name, gkey))
                    setattr(parent, attr, ad)
                    trainable_params.extend([ad.lora_A, ad.lora_B])

            if _fault_hook is not None:
                _fault_hook("after_wrap")

            if enable_ckpt:
                self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

            # 4. Optimize adapters with Dream CE + exact coarsened (K + 1)-bucket KL anchor
            opt = torch.optim.AdamW(trainable_params, lr=self.cfg.sleep_lr, weight_decay=0.0)
            self.model.train()
            anchor_idx = 0
            for _ep in range(self.cfg.sleep_epochs):
                rng.shuffle(dream_pairs)
                for start in range(0, len(dream_pairs), self.cfg.sleep_bsz):
                    batch = dream_pairs[start : start + self.cfg.sleep_bsz]
                    opt.zero_grad(set_to_none=True)
                    b_dream_loss = 0.0
                    for inp_cpu, lbl_cpu in batch:
                        inp_d = inp_cpu.to(self.device)
                        lbl_d = lbl_cpu.to(self.device)
                        loss_d = self.model(input_ids=inp_d, labels=lbl_d, use_cache=False).loss
                        lv = float(loss_d.item())
                        if not math.isfinite(lv):
                            raise FloatingPointError("Nonfinite MoE dream loss")
                        (loss_d / float(len(batch))).backward()
                        b_dream_loss += lv

                    avg_d = b_dream_loss / len(batch)
                    if dream_loss_first is None:
                        dream_loss_first = avg_d
                    dream_loss_last = avg_d

                    if kl_anchors and self.cfg.lambda_kl > 0.0:
                        anc = kl_anchors[anchor_idx % len(kl_anchors)]
                        anchor_idx += 1
                        kl_val, t_mass = osw._eval_anchor_kl(self.model, anc, self.device)
                        kv = float(kl_val.item())
                        if not math.isfinite(kv):
                            raise FloatingPointError(f"Non-finite KL anchor value during MoE Sleep: {kv}")
                        (self.cfg.lambda_kl * kl_val).backward()
                        kl_loss_last = kv
                        kl_tail_masses.append(t_mass)

                    if n_opt_steps == 0:
                        for _, _, ad, name, _ in wrapped_records:
                            if ad.lora_B.grad is None:
                                raise RuntimeError(f"Sleep projection received no gradient: {name}")
                    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0, error_if_nonfinite=True)
                    opt.step()
                    n_opt_steps += 1
                    if _fault_hook is not None and n_opt_steps == 1:
                        _fault_hook("after_opt_step")
            del opt

            if not n_opt_steps:
                raise RuntimeError("No optimizer step completed during Sleep")
            # Keep the pre-cycle weights until all post-merge calibration succeeds.
            # At Sleep 1 the run-level undo image doubles as the transaction image.
            with torch.no_grad():
                for parent, attr, ad, name, gkey in wrapped_records:
                    weight = ad.base.weight
                    undo = (self._neocortex_undo_ledger[name][1] if name in new_neo_keys
                            else weight.detach().to(device="cpu", copy=True))
                    current_weight_undo.append((weight, undo))
                    basis = self.ortho_bases[gkey] if use_ortho else None
                    projection_stats += _merge_sleep_weight(ad, basis, name)
                    setattr(parent, attr, ad.base)
                    if _fault_hook is not None:
                        _fault_hook("after_merge_target")

            # Any failure collecting new memory or router-energy statistics rolls back the merge.
            next_bases = dict(self.ortho_bases)
            if use_ortho and self.cfg.k_mem_per_cycle > 0:
                # Calibrate on the exact token IDs used for CE, including Gemma's single BOS.
                dream_batches = []
                batch_size = min(16, self.cfg.dream_bsz)
                for start in range(0, len(cur_dream_ids), batch_size):
                    seqs = cur_dream_ids[start:start + batch_size]
                    ids = nn.utils.rnn.pad_sequence(seqs, batch_first=True, padding_value=tok.pad_token_id)
                    mask = torch.arange(ids.shape[1])[None, :] < torch.tensor([len(seq) for seq in seqs])[:, None]
                    dream_batches.append((ids, mask))
                dr_svds = _collect_neocortex_activation_svds(
                    self.model, self._sleep_group_reps, dream_batches,
                    k_out=self.cfg.k_mem_per_cycle, stream_device=torch.device("cpu"),
                )
                for gkey, old in self.ortho_bases.items():
                    rows = dr_svds[gkey][2]
                    next_bases[gkey] = _append_moe_memory(
                        old, self._init_ortho_bases[gkey], rows, self.cfg.mem_basis_weight
                    )
            if _fault_hook is not None:
                _fault_hook("after_memory_growth")
            new_bg = self.measure_moe_bg_energy(wt_bg_ids, bsz=bsz_bg)
            prev_claimed = int((self.usage_count > 0).sum().item())
            next_past = self._past_prompts + self._cycle_prompts
            next_usage = torch.zeros_like(self.usage_count)
            next_stream = torch.zeros_like(self.stream_e2_sum)
            self.set_background_energy(new_bg)
            if _fault_hook is not None:
                _fault_hook("after_background_update")
            prot_rank_mean = float(np.mean([len(b.V_prot) for b in next_bases.values()])) if next_bases else 0.0
            # Live FP32 CPU storage includes t=0 reset state; count shared tensor storage once.
            basis_master_bytes = _basis_storage_bytes(next_bases, self._init_ortho_bases)
            numerator, denominator = projection_stats[:, :, 0], projection_stats[:, :, 1]
            ratios = np.divide(numerator, denominator, where=denominator > 1e-18,
                               out=np.zeros_like(numerator))
            prompt_buf_bytes = sum(len(s.encode("utf-8")) for s in next_past)

            ev = {
                "cycle": cycle_idx,
                "kind": "sleep_moe_ortho_kl" if use_ortho else "sleep_moe_kl",
                "ortho_sleep": use_ortho,
                "t_boundary": self.total_seen,
                "n_dreams": len(dream_pairs),
                "n_reverted_moe_cols": n_reverted_cols,
                "prev_cycle_claimed_slots": prev_claimed,
                "occupied_slots": 0,
                "n_neocortex_targets": len(self.sleep_targets),
                "n_ortho_groups": len(self.ortho_bases) if use_ortho else 0,
                "n_opt_steps": n_opt_steps,
                "dream_loss_first": round(dream_loss_first, 4) if dream_loss_first is not None else 0.0,
                "dream_loss_last": round(dream_loss_last, 4),
                "kl_anchor_last": round(kl_loss_last, 5),
                "kl_tail_mass_mean": round(float(np.mean(kl_tail_masses)), 5) if kl_tail_masses else 0.0,
                "bg_proj_energy_ratio": round(float(ratios[0, 0]), 6),
                "mem_proj_energy_ratio": round(float(ratios[0, 1]), 6),
                "stored_bg_proj_energy_ratio": round(float(ratios[1, 0]), 6),
                "stored_mem_proj_energy_ratio": round(float(ratios[1, 1]), 6),
                "projection_ratio_units": "squared response / isotropic expected squared response",
                "memory_rank_before": {k: len(b.V_mem) for k, b in self.ortho_bases.items()},
                "memory_rank_after": {k: len(b.V_mem) for k, b in next_bases.items()},
                "n_current_dreams": len(cur_dream_ids),
                "n_current_prompts": len(cur_prompts),
                "run_undo_bytes": sum(w.nbytes for _, w in self._neocortex_undo_ledger.values()),
                "cycle_dense_backup_bytes": sum(w.nbytes for _, w in current_weight_undo)
                                            if cycle_idx > 1 else 0,
                "basis_master_fp32_bytes": basis_master_bytes,
                "basis_runtime_bytes": basis_runtime_bytes,
                "prot_rank_mean": round(prot_rank_mean, 2),
                "vram_basis_mb": round(basis_runtime_bytes / 1e6, 2),
                "basis_master_fp32_mb": round(basis_master_bytes / 1e6, 2),
                "prompt_buffer_bytes": prompt_buf_bytes,
                "sleep_sec": round(time.time() - t0, 2),
            }
            self.sleep_events.append(ev)
            self.ortho_bases = next_bases
            self.usage_count, self.stream_e2_sum = next_usage, next_stream
            self.cycle_seen = 0
            self._past_prompts, self._cycle_prompts = next_past, []
            succeeded = True
            return ev
        finally:
            # Always unwrap adapters unconditionally (zero wrapper leaks even on exception!)
            with torch.no_grad():
                for parent, attr, ad, _full_name, _gkey in wrapped_records:
                    setattr(parent, attr, ad.base)
                if not succeeded:
                    for weight, original in current_weight_undo:
                        weight.copy_(original)
                    self.bg_e2, self.med_bg, self.hub_shield = previous_bg
                    self.capture_start_tok, self.capture_end_tok, self.capture_n_tok = previous_capture
                    self.ortho_bases, self._init_ortho_bases = previous_bases, initial_bases
                    # Exact atomic restoration to pre-sleep woken state
                    for li, e_i, col, woken_col in woken_moe_backup:
                        dp = self.experts_mods[li].down_proj.data
                        if self.layouts[li]["layout"] == "out_in":
                            dp[e_i, :, col].copy_(woken_col)
                        else:
                            dp[e_i, col, :].copy_(woken_col)
                    if self.device.type == "cuda" and woken_moe_backup:
                        torch.cuda.synchronize()
                    self._cycle_wake_ledger = saved_wake_ledger
                    for k_new in new_neo_keys:
                        self._neocortex_undo_ledger.pop(k_new, None)
            wrapped_records.clear()
            trainable_params.clear()
            group_rt_tensors.clear()
            for p in self.model.parameters():
                p.requires_grad_(False)
                p.grad = None
            self.model.train(was_training)
            torch.set_rng_state(cpu_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state(cuda_rng, self.device)
            if enable_ckpt and getattr(self.model, "is_gradient_checkpointing", False):
                self.model.gradient_checkpointing_disable()
            gc.collect()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()



# ---------------------------------------------------------------------------
# Trajectory Runner & Checkpoint Evaluator
# ---------------------------------------------------------------------------
def eval_moe_sleep_checkpoint(
    model: nn.Module,
    tok,
    stream_seen: list[dict[str, Any]],
    known_items: list[dict[str, Any]],
    mmlu_items: list[dict[str, Any]],
    wt_val_ids: torch.Tensor,
    base_lp_cache: list[torch.Tensor],
    base_known_f1: float,
    cycle_len: int,
    is_gemma: bool = False,
    eval_bsz: int = 64,
) -> dict[str, Any]:
    t0 = time.time()
    new_res = eval_moe_qa(model, tok, stream_seen, q_key="q", is_gemma=is_gemma, bsz=eval_bsz)
    f1s = new_res["f1s"]
    n = len(f1s)
    k_edge = min(100, max(1, n // 4))
    cycle_f1s: dict[str, float] = {}
    for c_start in range(0, n, cycle_len):
        c_end = min(n, c_start + cycle_len)
        c_idx = (c_start // cycle_len) + 1
        cycle_f1s[f"cycle{c_idx}_f1"] = round(100.0 * float(np.mean(f1s[c_start:c_end])), 2)

    kn_f1 = eval_moe_qa(model, tok, known_items, q_key="q", is_gemma=is_gemma, bsz=eval_bsz)["f1"] if known_items else 0.0
    kn_drop = round(100.0 * (base_known_f1 - kn_f1) / max(1e-6, base_known_f1), 2) if known_items else 0.0
    mmlu_acc = eval_moe_mmlu(model, tok, mmlu_items, bsz=min(32, eval_bsz)) if mmlu_items else 0.0
    wt_ppl, wt_kl = eval_wt_ppl_and_kl(model, wt_val_ids, base_lp_cache, bsz=2)

    return {
        "n_seen": n,
        "new_f1": new_res["f1"],
        "new_em": new_res["em"],
        "early_f1": round(100.0 * float(np.mean(f1s[:k_edge])), 2) if n else 0.0,
        "late_f1": round(100.0 * float(np.mean(f1s[-k_edge:])), 2) if n else 0.0,
        "cycle_f1s": cycle_f1s,
        "known_f1": kn_f1,
        "known_forget_pct": kn_drop,
        "mmlu_acc": mmlu_acc,
        "wt_ppl": wt_ppl,
        "wt_kl": wt_kl,
        "eval_sec": round(time.time() - t0, 1),
    }


def run_moe_trajectory(
    model: nn.Module,
    tok,
    ctrl: SleepMoEWONMController,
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
    checkpoints: list[int],
    seed: int = 42,
    is_gemma: bool = False,
    eval_bsz: int = 64,
    ortho_anchor_ids: Optional[torch.Tensor] = None,
    save_progress: Optional[Callable[[dict], None]] = None,
) -> dict[str, Any]:
    """Run one full multi-cycle continual trajectory (`v1_moe_hard_c1` or `v2_sleep_moe_kl`)."""
    device = ctrl.device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    ctrl.restore_all()
    ctrl.set_background_energy(init_bg_e2)
    prompt_prefix = compute_moe_prompt_prefix_len(tok, is_gemma=is_gemma)
    writable = max(1, ctrl.writable_slots)

    traj: dict[str, Any] = {
        "mode": ctrl.cfg.mode,
        "config": asdict(ctrl.cfg),
        "layout": ctrl.layout,
        "total_slots": ctrl.total_slots,
        "writable_slots": writable,
        "n_neocortex_targets": len(ctrl.sleep_targets),
        "neocortex_target_leaves": sorted({attr for _, _, attr, _ in ctrl.sleep_targets}),
        "mean_w_rms": round(ctrl.mean_w_rms, 6),
        "points": [],
        "sleep_events": [],
    }

    t_start = time.time()
    n_total = len(stream)
    print(
        f"\n=== Sleep-WONM MoE Mode: {ctrl.cfg.mode} | layout={ctrl.layout} | "
        f"N={n_total}, W={sleep_every}, k={ctrl.cfg.top_k}, writable={writable:,}/{ctrl.total_slots:,} "
        f"(cap_frac={ctrl.cfg.stress_slot_cap_frac}), neocortex={len(ctrl.sleep_targets)} linears "
        f"({traj['neocortex_target_leaves']}) ===",
        flush=True,
    )

    zero_claim_streak = 0
    for idx, item in enumerate(stream, 1):
        p_txt = make_moe_qa_prompt(tok, item["q"], is_gemma=is_gemma)
        inp, lbl, _ = encode_moe_qa_pair(tok, item["q"], item["a"], is_gemma=is_gemma, device=device)
        p_start = min(prompt_prefix, max(0, inp.shape[1] - 2))
        step_res = ctrl.learn_example(inp, lbl, prompt_start=p_start, prompt_text=p_txt)
        if step_res["n_claimed"] == 0:
            zero_claim_streak += 1
        else:
            zero_claim_streak = 0

        if idx in (1, 10, 50) or (idx % 100 == 0):
            u_cyc = int((ctrl.usage_count > 0).sum().item())
            fill_pct = 100.0 * u_cyc / float(writable)
            dem_pct = 100.0 * (idx * ctrl.cfg.top_k) / float(writable)
            print(
                f"  [{ctrl.cfg.mode} t={idx:4d}/{n_total}] loss {step_res['loss_before']:.2f}->{step_res['loss_after']:.2f} | "
                f"claimed={step_res['n_claimed']} | cycle_fill={fill_pct:5.1f}% | cum_demand={dem_pct:5.1f}% | "
                f"dt={time.time() - t_start:.1f}s",
                flush=True,
            )

        # Checkpoint evaluation (BEFORE sleep at boundary so Wake performance is visible)
        if idx in checkpoints:
            ev = eval_moe_sleep_checkpoint(
                model,
                tok,
                stream[:idx],
                known_items,
                mmlu_items,
                wt_val_ids,
                base_lp_cache,
                base_known_f1,
                cycle_len=sleep_every,
                is_gemma=is_gemma,
                eval_bsz=eval_bsz,
            )
            u_cyc = int((ctrl.usage_count > 0).sum().item())
            u_ever = int((ctrl.total_usage_ever > 0).sum().item())
            ev["unique_slots_cycle"] = u_cyc
            ev["unique_slots_ever"] = u_ever
            ev["cycle_fill_pct"] = round(100.0 * u_cyc / float(writable), 2)
            ev["ever_fill_pct"] = round(100.0 * u_ever / float(writable), 2)
            ev["cumulative_demand_pct"] = round(100.0 * (idx * ctrl.cfg.top_k) / float(writable), 2)
            ev["total_slots_pct"] = round(100.0 * u_cyc / float(ctrl.total_slots), 3)
            ev["max_cycle_hits"] = int(ctrl.usage_count.max().item())
            ev["zero_claim_streak"] = zero_claim_streak
            ev["n_clipped_steps"] = int(ctrl.n_clipped_steps)
            ev["peak_vram_gb"] = (
                round(float(torch.cuda.max_memory_allocated() / 1e9), 2) if device.type == "cuda" else 0.0
            )
            ev["elapsed_sec"] = round(time.time() - t_start, 1)
            traj["points"].append(ev)
            if save_progress is not None:
                save_progress(traj)
            print(
                f"  >>> [t={idx:4d}] NEW={ev['new_f1']:5.1f}% (E={ev['early_f1']:5.1f} L={ev['late_f1']:5.1f}) | "
                f"Known={ev['known_f1']:5.1f}% ({ev['known_forget_pct']:+5.1f}%) | MMLU={ev['mmlu_acc']:5.1f}% | "
                f"PPL={ev['wt_ppl']:.2f} KL={ev['wt_kl']:.5f} | fill={ev['cycle_fill_pct']:5.1f}% "
                f"(dem={ev['cumulative_demand_pct']:5.1f}%) | VRAM={ev['peak_vram_gb']:.2f}GB",
                flush=True,
            )

        # Sleep phase between Wake cycles (strictly for v2_sleep_moe_kl, not after final fact)
        if ctrl.cfg.mode == "v2_sleep_moe_kl" and (idx % sleep_every == 0) and (idx < n_total):
            sev = ctrl.sleep_moe_kl(
                tok,
                wt_bg_ids,
                kl_anchors,
                seed=seed,
                bsz_bg=4,
                ortho_anchor_ids=ortho_anchor_ids,
            )
            traj["sleep_events"] = list(ctrl.sleep_events)
            if save_progress is not None:
                save_progress(traj)
            ortho_msg = (
                f" | ortho[bg={sev['bg_proj_energy_ratio']:.4f}, mem={sev['mem_proj_energy_ratio']:.4f}, "
                f"rank={sev['prot_rank_mean']:.1f}, vram={sev['vram_basis_mb']:.1f}MB]"
                if sev.get("ortho_sleep")
                else ""
            )
            print(
                f"  ~~~ [SLEEP #{sev['cycle']} @ t={idx}] dreams={sev['n_dreams']} | reverted={sev['n_reverted_moe_cols']:,} cols | "
                f"steps={sev['n_opt_steps']} | loss {sev['dream_loss_first']:.3f}->{sev['dream_loss_last']:.3f} | "
                f"kl_anc={sev['kl_anchor_last']:.5f}{ortho_msg} | 100% MoE Wake slots freed | {sev['sleep_sec']:.1f}s ~~~",
                flush=True,
            )

    traj["sleep_events"] = list(ctrl.sleep_events)
    return traj


# ---------------------------------------------------------------------------
# 5-Second Live GPU Dry-Check (--dry-check)
# ---------------------------------------------------------------------------
def run_live_dry_check(
    model: nn.Module,
    tok,
    ctrl: SleepMoEWONMController,
    wt_bg_ids: torch.Tensor,
    kl_anchors: list[Any],
    is_gemma: bool = False,
    ortho_anchor_ids: Optional[torch.Tensor] = None,
) -> None:
    """Quick live GPU verification of capture, sparse-delta backward, 1-step sleep merge, and bitwise undo."""
    print("[DRY-CHECK] Running live MoE Wake + Sleep + bitwise rollback verification...", flush=True)
    inp, lbl, _ = encode_moe_qa_pair(tok, "What is the capital of France?", "Paris", is_gemma=is_gemma, device=ctrl.device)
    p_txt = make_moe_qa_prompt(tok, "What is the capital of France?", is_gemma=is_gemma)
    with torch.no_grad():
        base_loss = float(model(input_ids=inp, labels=lbl, use_cache=False).loss.item())

    bg_tiny = ctrl.measure_moe_bg_energy(wt_bg_ids[:2], bsz=2)
    ctrl.set_background_energy(bg_tiny)
    w_res = ctrl.learn_example(inp, lbl, prompt_start=0, prompt_text=p_txt)
    assert w_res["n_claimed"] > 0 and math.isfinite(w_res["loss_after"]), f"Wake step failed: {w_res}"

    orig_ep = ctrl.cfg.sleep_epochs
    ctrl.cfg.sleep_epochs = 1
    sev = ctrl.sleep_moe_kl(
        tok,
        wt_bg_ids[:2],
        kl_anchors[:2],
        seed=42,
        bsz_bg=2,
        ortho_anchor_ids=(ortho_anchor_ids[:2] if ortho_anchor_ids is not None else wt_bg_ids[:2]),
    )
    ctrl.cfg.sleep_epochs = orig_ep
    assert int(ctrl.usage_count.sum().item()) == 0, "Wake slots not wiped to 0 after Sleep!"
    assert sev["n_reverted_moe_cols"] == w_res["n_claimed"]

    restored = ctrl.restore_all()
    with torch.no_grad():
        undo_loss = float(model(input_ids=inp, labels=lbl, use_cache=False).loss.item())
    assert abs(base_loss - undo_loss) < 1e-5, f"Bitwise undo loss drift: {base_loss} vs {undo_loss}"
    print(
        f"[DRY-CHECK PASS] layout={ctrl.layout}, claimed={w_res['n_claimed']}, sleep_targets={sev['n_neocortex_targets']}, "
        f"ortho={sev.get('ortho_sleep', False)}, bg_ratio={sev.get('bg_proj_energy_ratio', 0.0):.5f}, "
        f"restored={restored}, undo_loss_diff={abs(base_loss - undo_loss):.2e}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Fast CPU Self-Test (--self-test): Both in_out & out_in 3D MoEs, Vision Safety,
# Grad Parity, Multi-Cycle Sleep, >100% Capacity Stress Test, and Bitwise Undo
# ---------------------------------------------------------------------------
def self_test_moe_sleep() -> int:
    t0 = time.perf_counter()
    print("=== WONM v2 Capstone Self-Test: Dual-Timescale Sleep-WONM for 3D MoEs ===")
    torch.manual_seed(42)
    vocab = 96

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
            return "".join(chars[:10]) or "A"

        def __call__(
            self, text, return_tensors=None, padding=False, truncation=False, max_length=256, add_special_tokens=False
        ):
            if isinstance(text, str):
                ids = self._enc_one(text)[:max_length]
                if return_tensors == "pt":
                    return {"input_ids": torch.tensor([ids], dtype=torch.long)}
                return types.SimpleNamespace(input_ids=ids)
            seqs = [self._enc_one(t)[:max_length] for t in text]
            mlen = max(len(s) for s in seqs)
            padded = [
                ([self.pad_token_id] * (mlen - len(s)) + s) if self.padding_side == "left" else (s + [self.pad_token_id] * (mlen - len(s)))
                for s in seqs
            ]
            return {"input_ids": torch.tensor(padded, dtype=torch.long)}

    class _TinyAttn(nn.Module):
        def __init__(self, d: int):
            super().__init__()
            self.q_proj = nn.Linear(d, d, bias=False)
            self.k_proj = nn.Linear(d, d, bias=False)
            self.v_proj = nn.Linear(d, d, bias=False)
            self.o_proj = nn.Linear(d, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
            y = F.scaled_dot_product_attention(q.unsqueeze(1), k.unsqueeze(1), v.unsqueeze(1), is_causal=True).squeeze(1)
            return self.o_proj(y)

    class _TinySharedMLP(nn.Module):
        def __init__(self, d: int, d_shared: int):
            super().__init__()
            self.gate_proj = nn.Linear(d, d_shared, bias=False)
            self.up_proj = nn.Linear(d, d_shared, bias=False)
            self.down_proj = nn.Linear(d_shared, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.down_proj(F.gelu(self.gate_proj(x)) * self.up_proj(x))

    class _TinyFused3DExperts(nn.Module):
        """Simulates both `in_out` (Qwen3-30B-A3B) and `out_in` (Gemma-4-26B-A4B-it) fused 3D MoEs."""

        def __init__(self, n_exp: int, d: int, d_ff: int, layout: str):
            super().__init__()
            self.num_experts = n_exp
            self.layout = layout
            self.act_fn = F.silu if layout == "in_out" else F.gelu
            if layout == "in_out":
                self.gate_up_proj = nn.Parameter(torch.randn(n_exp, d, 2 * d_ff) * 0.08)
                self.down_proj = nn.Parameter(torch.randn(n_exp, d_ff, d) * 0.08)
            else:
                self.gate_up_proj = nn.Parameter(torch.randn(n_exp, 2 * d_ff, d) * 0.08)
                self.down_proj = nn.Parameter(torch.randn(n_exp, d, d_ff) * 0.08)

        def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor):
            orig_shape = hidden_states.shape
            hs = hidden_states.reshape(-1, orig_shape[-1])
            tki = top_k_index.reshape(-1, top_k_index.shape[-1])
            tkw = top_k_weights.reshape(-1, top_k_weights.shape[-1])
            out = torch.zeros_like(hs)
            emask = F.one_hot(tki.long(), num_classes=self.num_experts).permute(2, 1, 0)
            for e_i in range(self.num_experts):
                k_pos, tok_idx = torch.where(emask[e_i])
                if tok_idx.numel() == 0:
                    continue
                cs = hs[tok_idx]
                if self.layout == "in_out":
                    gate, up = (cs @ self.gate_up_proj[e_i]).chunk(2, dim=-1)
                    act = self.act_fn(gate) * up
                    y = (act @ self.down_proj[e_i]) * tkw[tok_idx, k_pos, None]
                else:
                    gate, up = F.linear(cs, self.gate_up_proj[e_i]).chunk(2, dim=-1)
                    act = self.act_fn(gate) * up
                    y = F.linear(act, self.down_proj[e_i]) * tkw[tok_idx, k_pos, None]
                out = out.index_add(0, tok_idx, y.to(out.dtype))
            return out.reshape(orig_shape)

    class _TinyQwenMoELayer(nn.Module):
        """Mimics Qwen3-30B-A3B (`in_out`, 2D hs into `layer.mlp.experts`, router `layer.mlp.gate`)."""

        def __init__(self, d: int, n_exp: int, d_ff: int):
            super().__init__()
            self.norm1 = nn.RMSNorm(d)
            self.self_attn = _TinyAttn(d)
            self.norm2 = nn.RMSNorm(d)
            self.mlp = nn.Module()
            self.mlp.gate = nn.Linear(d, n_exp, bias=False)
            self.mlp.experts = _TinyFused3DExperts(n_exp, d, d_ff, layout="in_out")

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x + self.self_attn(self.norm1(x))
            h = self.norm2(x)
            b, t, d = h.shape
            h2 = h.reshape(-1, d)
            probs = F.softmax(self.mlp.gate(h2).float(), dim=-1)
            tkw, tki = torch.topk(probs, k=2, dim=-1)
            tkw = (tkw / tkw.sum(dim=-1, keepdim=True)).to(h.dtype)
            y = self.mlp.experts(h2, tki, tkw).reshape(b, t, d)
            return x + y

    class _TinyGemma4HybridLayer(nn.Module):
        """Mimics Gemma-4-26B-A4B-it (`out_in`, 3D hs into `layer.experts`, parallel shared `layer.mlp`)."""

        def __init__(self, d: int, n_exp: int, d_ff: int):
            super().__init__()
            self.norm1 = nn.RMSNorm(d)
            self.self_attn = _TinyAttn(d)
            self.norm2 = nn.RMSNorm(d)
            self.mlp = _TinySharedMLP(d, d_shared=d * 2)
            self.router = nn.Linear(d, n_exp, bias=False)
            self.experts = _TinyFused3DExperts(n_exp, d, d_ff, layout="out_in")

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x + self.self_attn(self.norm1(x))
            h = self.norm2(x)
            probs = F.softmax(self.router(h).float(), dim=-1)
            tkw, tki = torch.topk(probs, k=2, dim=-1)
            tkw = (tkw / tkw.sum(dim=-1, keepdim=True)).to(h.dtype)
            y_dense = self.mlp(h)
            y_moe = self.experts(h, tki, tkw)
            return x + y_dense + y_moe

    class _TinyVisionTower(nn.Module):
        """Dummy multimodal vision tower whose linears MUST stay 100% untouched during Sleep."""

        def __init__(self, d: int):
            super().__init__()
            self.q_proj = nn.Linear(d, d, bias=False)
            self.k_proj = nn.Linear(d, d, bias=False)
            self.v_proj = nn.Linear(d, d, bias=False)
            self.o_proj = nn.Linear(d, d, bias=False)
            self.gate_proj = nn.Linear(d, d, bias=False)
            self.up_proj = nn.Linear(d, d, bias=False)
            self.down_proj = nn.Linear(d, d, bias=False)

    class _TinyMoELM(nn.Module):
        def __init__(self, layout: str, d: int = 24, n_exp: int = 6, d_ff: int = 12, n_layers: int = 2):
            super().__init__()
            self.layout = layout
            self.model = nn.Module()
            if layout == "in_out":
                self.model.embed_tokens = nn.Embedding(vocab, d)
                self.model.layers = nn.ModuleList([_TinyQwenMoELayer(d, n_exp, d_ff) for _ in range(n_layers)])
            else:
                self.model.vision_tower = _TinyVisionTower(d)
                self.model.language_model = nn.Module()
                self.model.language_model.embed_tokens = nn.Embedding(vocab, d)
                self.model.language_model.layers = nn.ModuleList(
                    [_TinyGemma4HybridLayer(d, n_exp, d_ff) for _ in range(n_layers)]
                )
            self.lm_head = nn.Linear(d, vocab, bias=False)

        def forward(self, input_ids: torch.Tensor, labels: Optional[torch.Tensor] = None, use_cache: bool = False):
            if self.layout == "in_out":
                h = self.model.embed_tokens(input_ids)
                layers = self.model.layers
            else:
                h = self.model.language_model.embed_tokens(input_ids)
                layers = self.model.language_model.layers
            for layer in layers:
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
        def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 8, **_kw) -> torch.Tensor:
            cur = input_ids
            for _ in range(min(4, max_new_tokens)):
                nxt = self.forward(cur).logits[:, -1, :].argmax(dim=-1, keepdim=True)
                cur = torch.cat([cur, nxt], dim=1)
            return cur

    tok = _StubTok()
    wt_bg = torch.randint(2, vocab - 2, (4, 16))
    wt_val = torch.randint(2, vocab - 2, (4, 16))
    mmlu_tiny = [{"subject": "s", "question": "Q", "choices": ["a", "b", "c", "d"], "answer": 0}]
    stream_tiny = [
        {"q": f"Synthetic MoE question {i} about entity E{i}?", "a": f"Ans{i}", "aliases": [f"Ans{i}"]}
        for i in range(12)
    ]
    known_tiny = [{"q": "Known fact K0?", "a": "Val0", "aliases": ["Val0"]}]

    # 1 & 2. Test BOTH in_out (Qwen3-30B-A3B style) and out_in (Gemma-4-26B multimodal hybrid style)
    max_grad_err_all = 0.0
    for layout in ("in_out", "out_in"):
        torch.manual_seed(42 if layout == "in_out" else 77)
        m_fp32 = _TinyMoELM(layout=layout, d=24, n_exp=6, d_ff=12, n_layers=2)
        targets = discover_sleep_linear_targets(m_fp32, include_shared_mlp=True)
        t_names = [n for n, _, _, _ in targets]
        # Verify exact target counts & strict vision_tower / router exclusion
        expected_n = 2 * 4 if layout == "in_out" else 2 * 7  # 4 attn on Qwen3-MoE, 4 attn + 3 shared MLP on Gemma-4
        assert len(targets) == expected_n, f"{layout}: expected {expected_n} targets, got {len(targets)}: {t_names}"
        assert not any("vision" in n or "router" in n or n.endswith(".gate") for n in t_names)

        # Exact sparse-delta gradient parity vs full autograd on down_proj (FP32)
        inp_g = torch.randint(2, vocab - 2, (1, 10))
        lbl_g = inp_g.clone()
        lbl_g[:, :4] = -100
        ctrl_g = SleepMoEWONMController(m_fp32, SleepMoEWONMConfig(top_k=6, bg_protect_quantile=0.85))
        # Measure dense reference grads on down_proj
        ctrl_g.remove_wrappers()
        for p in m_fp32.parameters():
            p.requires_grad_(False)
        for em in ctrl_g.experts_mods:
            em.down_proj.requires_grad_(True)
            em.down_proj.grad = None
        m_fp32(input_ids=inp_g, labels=lbl_g).loss.backward()
        ref_grads = [em.down_proj.grad.detach().clone() for em in ctrl_g.experts_mods]
        for em in ctrl_g.experts_mods:
            em.down_proj.requires_grad_(False)
            em.down_proj.grad = None

        # Compare against Sparse-Delta Folding grads on active routed experts
        ctrl_g.install_wrappers()
        active_d: dict[int, dict[int, tuple[torch.Tensor, nn.Parameter]]] = {}
        for li in range(ctrl_g.n_layers):
            active_d[li] = {}
            cols_t = torch.tensor([0, 3, 7], dtype=torch.long)
            for ei in range(ctrl_g.num_experts):
                dp = nn.Parameter(torch.zeros((ctrl_g.d_model, len(cols_t)), dtype=torch.float32))
                active_d[li][ei] = (cols_t, dp)
        ctrl_g.active_deltas = active_d
        m_fp32(input_ids=inp_g, labels=lbl_g).loss.backward()
        ctrl_g.active_deltas = None
        for li in range(ctrl_g.n_layers):
            for ei, (cols_t, dp) in active_d[li].items():
                got = dp.grad if dp.grad is not None else torch.zeros_like(dp)
                ref = ref_grads[li][ei, :, cols_t] if layout == "out_in" else ref_grads[li][ei, cols_t, :].T
                err = float((got - ref).abs().max().item())
                max_grad_err_all = max(max_grad_err_all, err)
                assert err < 1e-5, f"{layout} L{li} E{ei} sparse-delta grad mismatch: {err:.2e}"
        ctrl_g.remove_wrappers()

    print("  [PASS 1/8] Layout detection (in_out + out_in), 2D/3D forward, and vision/router exclusion verified")
    print(f"  [PASS 2/8] Exact Sparse-Delta gradient parity verified on in_out & out_in (max|dGrad|={max_grad_err_all:.2e})")

    # 3, 4, 5, 6. Multi-cycle BF16 Sleep + Capacity Stress Test + Exact Bitwise Undo on BOTH layouts
    last_traj = None
    for layout in ("in_out", "out_in"):
        torch.manual_seed(101 if layout == "in_out" else 202)
        model = _TinyMoELM(layout=layout, d=24, n_exp=6, d_ff=12, n_layers=2).to(torch.bfloat16)
        snap = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        vision_snap = (
            {k: v.detach().cpu().clone() for k, v in model.model.vision_tower.state_dict().items()}
            if layout == "out_in"
            else {}
        )
        base_lp = cache_base_wt_logprobs(model, wt_val, kl_chunks=4, bsz=2)
        kl_anc = osw.cache_coarsened_kl_anchors(
            model, [wt_bg[i] for i in range(int(wt_bg.shape[0]))], top_k_vocab=16
        )

        # Total slots = 2 * 6 * 12 = 144. Unshielded at q=0.85 ~= 122.
        # Stress cap frac = 0.35 -> ~42 writable slots!
        # With N=12, W=4, top_k=6: per cycle = 24 slots (~57% fill), cumulative = 72 slots (~170% demand -> >100% overflow!).
        cfg_sleep = SleepMoEWONMConfig(
            mode="v2_sleep_moe_kl",
            top_k=6,
            step_scale=0.35,
            max_lr=0.80,
            steps_per_example=2,
            c_max=1,
            bg_protect_quantile=0.85,
            alloc_policy="per_layer",
            stress_slot_cap_frac=0.35,
            sleep_rank=4,
            sleep_epochs=1,
            sleep_bsz=2,
            sleep_lr=2e-4,
            lambda_kl=5.0,
            dream_max_new_tokens=4,
            dream_bsz=4,
        )
        ctrl = SleepMoEWONMController(model, cfg_sleep)
        init_bg = ctrl.measure_moe_bg_energy(wt_bg, bsz=2)
        ctrl.set_background_energy(init_bg)

        # Run v2_sleep_moe_kl across 3 cycles (2 sleeps!) with default ortho_sleep=False
        traj_sleep = run_moe_trajectory(
            model,
            tok,
            ctrl,
            stream_tiny,
            known_tiny,
            mmlu_tiny,
            init_bg,
            wt_bg,
            wt_val,
            base_lp,
            kl_anc,
            base_known_f1=50.0,
            sleep_every=4,
            checkpoints=[4, 8, 12],
            seed=42,
            is_gemma=(layout == "out_in"),
            eval_bsz=4,
        )
        assert len(traj_sleep["sleep_events"]) == 2
        for sev in traj_sleep["sleep_events"]:
            assert sev["n_dreams"] > 0 and sev["n_opt_steps"] > 0 and sev["n_reverted_moe_cols"] > 0
            assert sev["ortho_sleep"] is False
            assert sev["kl_anchor_last"] >= 0.0
        # Verify zero leftover adapter wrappers anywhere!
        for mod in model.modules():
            assert not isinstance(mod, (_LowRankLinearAdapter, osw._OrthoLowRankLinearAdapter)), (
                "Leftover Sleep adapter after Sleep!"
            )
        # Verify vision_tower is 100% bitwise untouched during Sleep on Gemma-4 style model!
        if layout == "out_in":
            for vk, vp in model.model.vision_tower.state_dict().items():
                assert torch.equal(vp.cpu(), vision_snap[vk]), f"vision_tower mutated on {vk}!"
        # Verify cycle fill stays bounded while cumulative demand crosses >100%
        p_end_sleep = traj_sleep["points"][-1]
        assert p_end_sleep["cumulative_demand_pct"] > 100.0
        assert p_end_sleep["cycle_fill_pct"] < 85.0, f"Sleep fill not bounded: {p_end_sleep['cycle_fill_pct']}"
        assert math.isfinite(p_end_sleep["wt_kl"]) and p_end_sleep["wt_kl"] >= 0.0

        # Exact bitwise restore check after Sleep + Wake!
        ctrl.restore_all()
        for k, p in model.state_dict().items():
            assert torch.equal(p.cpu(), snap[k]), f"Bitwise restore mismatch on {layout} key {k}"
        _ppl_u, kl_u = eval_wt_ppl_and_kl(model, wt_val, base_lp, bsz=2)
        assert kl_u < 1e-3, f"Expected near-zero base self-KL after restore, got {kl_u}"

        # Now run v1_moe_hard_c1 on the EXACT same stress cap to verify it saturates at higher fill!
        ctrl.cfg.mode = "v1_moe_hard_c1"
        traj_v1 = run_moe_trajectory(
            model,
            tok,
            ctrl,
            stream_tiny,
            known_tiny,
            mmlu_tiny,
            init_bg,
            wt_bg,
            wt_val,
            base_lp,
            kl_anc,
            base_known_f1=50.0,
            sleep_every=4,
            checkpoints=[4, 8, 12],
            seed=42,
            is_gemma=(layout == "out_in"),
            eval_bsz=4,
        )
        assert len(traj_v1["sleep_events"]) == 0
        p_end_v1 = traj_v1["points"][-1]
        assert p_end_v1["cycle_fill_pct"] > p_end_sleep["cycle_fill_pct"], (
            f"Expected v1_moe_hard_c1 fill ({p_end_v1['cycle_fill_pct']}%) > v2_sleep_moe_kl ({p_end_sleep['cycle_fill_pct']}%)"
        )

        # Bitwise restore again after v1_moe_hard_c1
        ctrl.restore_all()
        for k, p in model.state_dict().items():
            assert torch.equal(p.cpu(), snap[k]), f"Post-v1 restore mismatch on {layout} key {k}"
        ctrl.remove_wrappers()
        last_traj = {"layout": layout, "v2_sleep_moe_kl": traj_sleep, "v1_moe_hard_c1": traj_v1}

    print("  [PASS 3/8] Multi-cycle Sleep-WONM (dreaming, Wake-slot wipe, adapter merge, vision_tower intact, bg recal) verified")
    print("  [PASS 4/8] >100% MoE capacity stress test verified (v2_sleep_moe_kl bounded vs v1_moe_hard_c1 saturation)")
    print(f"  [PASS 5/8] Two-ledger exact bitwise rollback verified (torch.equal=True on 100% of params, base_self_KL={kl_u:.5f})")

    # Verify chat-anchor formatting path (both chat_template and plain fallback)
    chat_plain = format_chat_anchor_text(tok, "The Eiffel Tower", "was built in Paris.")
    assert "The Eiffel Tower" in chat_plain and "was built in Paris." in chat_plain
    mock_tok = types.SimpleNamespace(
        chat_template="dummy",
        apply_chat_template=lambda msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False: (
            f"<bos><|turn>user\n{msgs[0]['content']}<turn|>\n<|turn>model\n"
        ),
    )
    chat_tmpl = format_chat_anchor_text(mock_tok, "The Eiffel Tower", "was built in Paris.", is_gemma=True)
    assert chat_tmpl == make_moe_qa_prompt(
        mock_tok, "What follows this passage?\n\nThe Eiffel Tower", is_gemma=True
    ) + "was built in Paris."
    assert chat_tmpl.startswith("<bos><|turn>user") and chat_tmpl.endswith("was built in Paris.")

    with tempfile.TemporaryDirectory() as tmpd:
        p = Path(tmpd) / "moe_sleep_smoke.json"
        _write_json_atomic(p, last_traj)
        intact = p.read_bytes()
        try:
            _write_json_atomic(p, {"broken": float("nan")})
        except ValueError:
            assert p.read_bytes() == intact and list(p.parent.iterdir()) == [p]
        else:
            raise AssertionError("Failed JSON serialization replaced the previous checkpoint")
        reloaded = json.loads(p.read_text())
        assert len(reloaded["v2_sleep_moe_kl"]["sleep_events"]) == 2
    print("  [PASS 6/8] JSON trajectory serialization & chat-anchor formatting verified")

    # 7. Progressive Null-Space Orthogonal MoE Sleep (--ortho-sleep) on BOTH in_out & out_in
    max_bg_ratio = 0.0
    max_mem_ratio = 0.0
    max_cross_orth = 0.0
    for layout in ("in_out", "out_in"):
        torch.manual_seed(303 if layout == "in_out" else 404)
        m_o = _TinyMoELM(layout=layout, d=24, n_exp=6, d_ff=12, n_layers=2).to(torch.bfloat16)
        snap_o = {k: v.detach().cpu().clone() for k, v in m_o.state_dict().items()}
        vision_snap_o = (
            {k: v.detach().cpu().clone() for k, v in m_o.model.vision_tower.state_dict().items()}
            if layout == "out_in"
            else {}
        )
        base_lp_o = cache_base_wt_logprobs(m_o, wt_val, kl_chunks=4, bsz=2)
        kl_anc_o = osw.cache_coarsened_kl_anchors(
            m_o, [wt_bg[i] for i in range(int(wt_bg.shape[0]))], top_k_vocab=16
        )
        cfg_ortho = SleepMoEWONMConfig(
            mode="v2_sleep_moe_kl",
            top_k=6,
            step_scale=0.35,
            max_lr=0.80,
            steps_per_example=2,
            c_max=1,
            bg_protect_quantile=0.85,
            alloc_policy="per_layer",
            stress_slot_cap_frac=0.35,
            sleep_rank=4,
            sleep_epochs=1,
            sleep_bsz=2,
            sleep_lr=5e-4,
            lambda_kl=5.0,
            dream_max_new_tokens=4,
            dream_bsz=4,
            ortho_sleep=True,
            lambda_null=0.01,
            k_bg=8,
            k_mem_per_cycle=4,
            k_max=14,
            basis_dtype="fp32",
        )
        if layout == "out_in":
            cfg_ortho.basis_dtype = "fp16"
        ctrl_o = SleepMoEWONMController(m_o, cfg_ortho)
        expected_groups = 2 * 2 if layout == "in_out" else 2 * 4
        calib_o = ctrl_o.calibrate_ortho_bases(wt_bg, bsz=2)
        assert calib_o["n_groups"] == expected_groups, (
            f"{layout}: expected {expected_groups} ortho groups, got {calib_o['n_groups']}"
        )
        v_bg_snap = {k: b.V_bg.clone() for k, b in ctrl_o.ortho_bases.items()}
        init_bg_o = ctrl_o.measure_moe_bg_energy(wt_bg, bsz=2)
        ctrl_o.set_background_energy(init_bg_o)

        traj_ortho = run_moe_trajectory(
            m_o,
            tok,
            ctrl_o,
            stream_tiny,
            known_tiny,
            mmlu_tiny,
            init_bg_o,
            wt_bg,
            wt_val,
            base_lp_o,
            kl_anc_o,
            base_known_f1=50.0,
            sleep_every=4,
            checkpoints=[4, 8, 12],
            seed=42,
            is_gemma=(layout == "out_in"),
            eval_bsz=4,
            ortho_anchor_ids=wt_bg,
        )
        assert len(traj_ortho["sleep_events"]) == 2
        ev1, ev2 = traj_ortho["sleep_events"]
        assert ev1["ortho_sleep"] is True and ev2["ortho_sleep"] is True
        assert ev1["bg_proj_energy_ratio"] < 0.05 and ev2["bg_proj_energy_ratio"] < 0.05, (
            f"{layout}: ortho bg leakage too high: {ev1['bg_proj_energy_ratio']}, {ev2['bg_proj_energy_ratio']}"
        )
        assert ev2["mem_proj_energy_ratio"] < 0.05, (
            f"{layout}: ortho Cycle-2 mem leakage too high: {ev2['mem_proj_energy_ratio']}"
        )
        max_bg_ratio = max(max_bg_ratio, ev1["bg_proj_energy_ratio"], ev2["bg_proj_energy_ratio"])
        max_mem_ratio = max(max_mem_ratio, ev2["mem_proj_energy_ratio"])

        # Verify immutable V_bg + exact orthogonality V_bg @ V_mem^T == 0 across both sleeps
        for gkey, basis in ctrl_o.ortho_bases.items():
            assert torch.equal(basis.V_bg, v_bg_snap[gkey]), f"{layout} {gkey}: V_bg mutated!"
            assert basis.V_prot.shape[0] <= cfg_ortho.k_max
            if basis.V_mem.shape[0] > 0:
                cross = float((basis.V_bg @ basis.V_mem.T).abs().max().item())
                max_cross_orth = max(max_cross_orth, cross)
                assert cross < 1e-5, f"{layout} {gkey}: V_bg/V_mem non-orthogonal ({cross:.2e})"
        for mod in m_o.modules():
            assert not isinstance(mod, (_LowRankLinearAdapter, osw._OrthoLowRankLinearAdapter))
        n_changed_o = sum(
            1 for k, p in m_o.state_dict().items() if not torch.equal(p.cpu(), snap_o[k])
        )
        assert n_changed_o >= len(ctrl_o.sleep_targets), (
            f"{layout}: expected non-zero ortho Sleep updates on neocortex, only {n_changed_o} tensors changed"
        )
        if layout == "out_in":
            for vk, vp in m_o.model.vision_tower.state_dict().items():
                assert torch.equal(vp.cpu(), vision_snap_o[vk]), f"ortho-sleep mutated vision_tower.{vk}!"

        ctrl_o.restore_all()
        for k, p in m_o.state_dict().items():
            assert torch.equal(p.cpu(), snap_o[k]), f"ortho-sleep bitwise restore mismatch on {layout} {k}"
        for gkey, basis in ctrl_o.ortho_bases.items():
            assert basis.V_mem.shape[0] == 0, f"{layout} {gkey}: V_mem not reset by restore_all()"
        ctrl_o.remove_wrappers()

    print(
        f"  [PASS 7/8] --ortho-sleep on in_out & out_in verified (max_bg_ratio={max_bg_ratio:.5f}, "
        f"max_mem_ratio={max_mem_ratio:.5f}, max|V_bg@V_mem^T|={max_cross_orth:.2e}, V_bg immutable, bitwise undo)"
    )

    # 8. Atomic Merge Safety (fault injection mid-Sleep) + Coarsened KL DPI non-negativity
    torch.manual_seed(505)
    m_f = _TinyMoELM(layout="out_in", d=24, n_exp=6, d_ff=12, n_layers=2).to(torch.bfloat16)
    kl_anc_f = osw.cache_coarsened_kl_anchors(
        m_f, [wt_bg[i] for i in range(int(wt_bg.shape[0]))], top_k_vocab=16
    )
    cfg_f = SleepMoEWONMConfig(
        mode="v2_sleep_moe_kl",
        top_k=6,
        step_scale=0.35,
        max_lr=0.80,
        steps_per_example=2,
        bg_protect_quantile=0.85,
        sleep_rank=4,
        sleep_epochs=1,
        sleep_bsz=2,
        sleep_lr=5e-4,
        lambda_kl=5.0,
        dream_max_new_tokens=4,
        dream_bsz=4,
        ortho_sleep=True,
        lambda_null=0.01,
        k_bg=8,
        k_mem_per_cycle=4,
        k_max=14,
        basis_dtype="fp32",
    )
    ctrl_f = SleepMoEWONMController(m_f, cfg_f)
    ctrl_f.calibrate_ortho_bases(wt_bg, bsz=2)
    ctrl_f.set_background_energy(ctrl_f.measure_moe_bg_energy(wt_bg, bsz=2))
    for item in stream_tiny[:4]:
        p_txt = make_moe_qa_prompt(tok, item["q"], is_gemma=True)
        inp, lbl, _ = encode_moe_qa_pair(tok, item["q"], item["a"], is_gemma=True, device=ctrl_f.device)
        ctrl_f.learn_example(inp, lbl, prompt_start=0, prompt_text=p_txt)

    woken_snap = {k: v.detach().cpu().clone() for k, v in m_f.state_dict().items()}
    woken_ledger_len = len(ctrl_f._cycle_wake_ledger)
    assert woken_ledger_len > 0

    for stage in ("after_wrap", "after_opt_step", "after_merge_target", "after_memory_growth", "after_background_update"):
        raised = False
        try:
            ctrl_f.sleep_moe_kl(
                tok,
                wt_bg,
                kl_anc_f,
                seed=42,
                bsz_bg=2,
                ortho_anchor_ids=wt_bg,
                _fault_hook=(lambda s, target=stage: (_ for _ in ()).throw(RuntimeError(f"fault:{s}")) if s == target else None),
            )
        except RuntimeError as exc:
            raised = f"fault:{stage}" in str(exc)
        assert raised, f"Fault hook at {stage} did not propagate"
        for mod in m_f.modules():
            assert not isinstance(mod, (_LowRankLinearAdapter, osw._OrthoLowRankLinearAdapter))
        for k, p in m_f.state_dict().items():
            assert torch.equal(p.cpu(), woken_snap[k]), f"Atomic rollback violated at {stage} on {k}"
        assert len(ctrl_f._cycle_wake_ledger) == woken_ledger_len
        assert len(ctrl_f.sleep_events) == 0

    # Subsequent clean Sleep MUST succeed cleanly after aborted attempts!
    sev_ok = ctrl_f.sleep_moe_kl(tok, wt_bg, kl_anc_f, seed=42, bsz_bg=2, ortho_anchor_ids=wt_bg)
    assert sev_ok["n_opt_steps"] > 0 and sev_ok["bg_proj_energy_ratio"] < 0.05
    assert math.isfinite(sev_ok["stored_bg_proj_energy_ratio"])
    assert sev_ok["kl_anchor_last"] >= 0.0 and sev_ok["kl_tail_mass_mean"] > 0.0
    # Compare the actual cached-anchor training path (K=64) with an independent FP64
    # categorical calculation. Perturb enough logit mass to distinguish tail gradients.
    class ConstantLogits(nn.Module):
        def __init__(self):
            super().__init__()
            self.z = nn.Parameter(torch.linspace(-2., 2., 96))
        def forward(self, input_ids, **kwargs):
            return types.SimpleNamespace(logits=self.z.expand(*input_ids.shape, -1))

    probe = ConstantLogits()
    anc = osw.cache_coarsened_kl_anchors(probe, [wt_bg[0]], top_k_vocab=64)[0]
    p = probe.z.detach().double().softmax(0)
    with torch.no_grad():
        probe.z[:32] += 2.
    q = probe.z.double().softmax(0)
    p_bins = torch.cat((p[32:], p[:32].sum().view(1)))
    q_bins = torch.cat((q[32:], q[:32].sum().view(1)))
    exact = (p_bins * (p_bins.log() - q_bins.log())).sum()
    measured, tail = osw._eval_anchor_kl(probe, anc, torch.device("cpu"))
    assert abs(tail - float(p_bins[-1])) < 1e-6 and abs(float((measured - exact).detach())) < 1e-6
    g_actual = torch.autograd.grad(measured, probe.z)[0]
    g_exact = torch.autograd.grad(exact, probe.z)[0]
    torch.testing.assert_close(g_actual, g_exact, rtol=1e-5, atol=1e-7)

    cohort1 = {k: b.V_mem.clone() for k, b in ctrl_f.ortho_bases.items()}
    assert all(len(v) for v in cohort1.values())
    for cycle in (2, 3):
        ctrl_f.learn_example(inp, lbl, prompt_text=p_txt)
        if cycle == 2:
            # A later-cycle abort must recover the previous merge, not the original t=0 model.
            before = {k: v.clone() for k, v in m_f.state_dict().items()}
            usage = ctrl_f.usage_count.clone()
            bg = ctrl_f.bg_e2.clone()
            prompts = list(ctrl_f._cycle_prompts)
            def inject(stage):
                if stage == "after_background_update":
                    raise RuntimeError("injected post-merge failure")
            try:
                ctrl_f.sleep_moe_kl(tok, wt_bg, kl_anc_f, _fault_hook=inject)
            except RuntimeError as exc:
                assert str(exc) == "injected post-merge failure"
            else:
                raise AssertionError("Missing post-merge fault")
            assert all(torch.equal(v, before[k]) for k, v in m_f.state_dict().items())
            assert torch.equal(usage, ctrl_f.usage_count) and torch.equal(bg, ctrl_f.bg_e2)
            assert prompts == ctrl_f._cycle_prompts and len(ctrl_f.sleep_events) == 1
        event = ctrl_f.sleep_moe_kl(tok, wt_bg, kl_anc_f)
        assert all(event["memory_rank_before"].values())
        for k, b in ctrl_f.ortho_bases.items():
            assert torch.equal(cohort1[k], b.V_mem[:len(cohort1[k])])
            assert torch.equal(b.V_bg, ctrl_f._init_ortho_bases[k].V_bg)
            assert len(b.V_prot) <= cfg_f.k_max
    ctrl_f.restore_all()
    ctrl_f.remove_wrappers()
    print("  [PASS 8/8] Atomic rollback through merges and recalibration, Cohort-1 retention across three Sleeps verified")
    print(f"=== SELF-TEST PASS in {time.perf_counter() - t0:.2f}s ===")
    return 0


# ---------------------------------------------------------------------------
# Full DGX Spark / GPU Runner
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="WONM v2 Capstone: Dual-Timescale Sleep-WONM for 30B+ MoEs")
    ap.add_argument("--self-test", action="store_true", help="Run fast CPU self-test on both in_out & out_in 3D MoEs")
    ap.add_argument("--dry-check", action="store_true", help="Run 5s live GPU check on target MoE and exit")
    ap.add_argument("--model", default="Qwen/Qwen3-30B-A3B-Instruct-2507")
    ap.add_argument("--experts-impl", default="grouped_mm", help="MoE kernel impl: grouped_mm | batched_mm | ''")
    ap.add_argument("--workdir", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--n-total", type=int, default=1000)
    ap.add_argument("--sleep-every", type=int, default=250)
    ap.add_argument("--checkpoints", default="", help="Comma-separated checkpoints (default: multiples of sleep-every)")
    ap.add_argument("--modes", "--methods", dest="modes", default="v1_moe_hard_c1,v2_sleep_moe_kl")
    ap.add_argument(
        "--kl-anchor-mode",
        default="wikitext",
        choices=["wikitext", "chat"],
        help="KL anchor & eval corpus framing: raw 'wikitext' chunks or chat-templated WikiText passages ('chat')",
    )
    ap.add_argument("--top-k", type=int, default=256)
    ap.add_argument("--step-scale", type=float, default=0.40, help="~0.40 on Qwen3-30B-A3B, ~1.0 on Gemma-4-26B-A4B-it")
    ap.add_argument("--max-lr", type=float, default=1.0)
    ap.add_argument("--steps-per-example", type=int, default=3)
    ap.add_argument("--alloc-policy", default="per_layer", choices=["per_layer", "global"])
    ap.add_argument(
        "--stress-slot-cap-frac",
        type=float,
        default=1.0,
        help="1.0 = full MoE; e.g. 0.04 restricts writable Wake bank so N=1000 crosses >150%% capacity cleanly",
    )
    ap.add_argument("--sleep-rank", type=int, default=32)
    ap.add_argument("--sleep-epochs", type=int, default=3)
    ap.add_argument("--sleep-bsz", type=int, default=8)
    ap.add_argument("--sleep-lr", type=float, default=1e-4)
    ap.add_argument("--lambda-kl", type=float, default=5.0)
    ap.add_argument(
        "--ortho-sleep",
        action="store_true",
        help="Enable Progressive Null-Space Orthogonal Sleep on MoE neocortical targets (default: False)",
    )
    ap.add_argument("--lambda-null", type=float, default=0.01, help="Ridge damping for null-space projection")
    ap.add_argument("--k-bg", type=int, default=128, help="Immutable background basis rank K_bg per neocortical group")
    ap.add_argument("--k-mem-per-cycle", type=int, default=24, help="Dream basis rank appended per Sleep cycle")
    ap.add_argument("--k-max", type=int, default=256, help="Total protected basis rank cap (V_bg + V_mem)")
    ap.add_argument("--no-shared-mlp", action="store_true", help="Exclude shared dense MLP from Sleep targets")
    ap.add_argument("--grad-ckpt-sleep", action="store_true", help="Enable gradient checkpointing during Sleep")
    ap.add_argument("--eval-bsz", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="", help="Optional explicit JSON output path")
    args = ap.parse_args()

    if args.self_test:
        return self_test_moe_sleep()

    is_gemma = "gemma" in args.model.lower()
    tag = args.model.replace("/", "_").lower()
    res_dir = Path(args.workdir) / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    splits_path = str(res_dir / f"tqa_moe_sleep_{tag}_n{args.n_total}.json")
    bg_path = res_dir / f"bg_moe_sleep_{tag}.pt"
    cap_tag = f"_cap{int(round(args.stress_slot_cap_frac * 1000))}" if args.stress_slot_cap_frac < 0.9999 else ""
    ortho_tag = "_ortho" if args.ortho_sleep else ""
    anchor_tag = "_chat" if args.kl_anchor_mode == "chat" else ""
    out_path = (
        Path(args.out)
        if args.out
        else res_dir / f"wonm_sleep_moe_v2_{tag}_n{args.n_total}_w{args.sleep_every}{cap_tag}{ortho_tag}{anchor_tag}.json"
    )

    if args.checkpoints.strip():
        checkpoints = sorted({int(x) for x in args.checkpoints.split(",") if x.strip() and int(x) <= args.n_total})
    else:
        checkpoints = list(range(args.sleep_every, args.n_total + 1, args.sleep_every))
        if args.n_total not in checkpoints:
            checkpoints.append(args.n_total)

    t0 = time.time()
    print(f"Loading MoE {args.model} in BF16 on DGX Spark (impl={args.experts_impl})...", flush=True)
    model, tok, used_impl = load_moe_model_and_tok(args.model, experts_impl=args.experts_impl)
    model.eval()
    print(
        f"Loaded in {time.time() - t0:.1f}s | VRAM={torch.cuda.memory_allocated() / 1e9:.2f}GB | impl={used_impl}",
        flush=True,
    )

    wt_bg_ids = load_wt_chunks(tok, split="train[:4000]", n_chunks=64, seqlen=128)
    if is_gemma and tok.bos_token_id is not None:
        bos_bg = torch.full((wt_bg_ids.shape[0], 1), tok.bos_token_id, dtype=wt_bg_ids.dtype)
        wt_bg_ids = torch.cat([bos_bg, wt_bg_ids[:, :-1]], dim=1)

    if args.kl_anchor_mode == "chat":
        anchor_bg_ids = load_chat_anchor_chunks(tok, split="train[:4000]", n_chunks=32, seqlen=128, is_gemma=is_gemma)
        wt_val_ids = load_chat_anchor_chunks(tok, split="validation", n_chunks=32, seqlen=128, is_gemma=is_gemma)
        print(
            f"[anchor] Built chat-formatted WikiText KL anchors: bg={tuple(anchor_bg_ids.shape)}, val={tuple(wt_val_ids.shape)}",
            flush=True,
        )
    else:
        anchor_bg_ids = wt_bg_ids
        wt_val_ids = load_wt_chunks(tok, split="validation", n_chunks=32, seqlen=128)
        if is_gemma and tok.bos_token_id is not None:
            bos_val = torch.full((wt_val_ids.shape[0], 1), tok.bos_token_id, dtype=wt_val_ids.dtype)
            wt_val_ids = torch.cat([bos_val, wt_val_ids[:, :-1]], dim=1)

    kl_anchors = osw.cache_coarsened_kl_anchors(
        model,
        [anchor_bg_ids[i] for i in range(min(16, int(anchor_bg_ids.shape[0])))],
        top_k_vocab=64,
    )

    base_cfg = SleepMoEWONMConfig(
        mode="v2_sleep_moe_kl",
        top_k=args.top_k,
        step_scale=args.step_scale,
        max_lr=args.max_lr,
        per_layer_norm=True,
        steps_per_example=args.steps_per_example,
        c_max=1,
        bg_protect_quantile=0.85,
        alloc_policy=args.alloc_policy,
        stress_slot_cap_frac=args.stress_slot_cap_frac,
        stress_seed=args.seed,
        sleep_rank=args.sleep_rank,
        sleep_epochs=args.sleep_epochs,
        sleep_bsz=args.sleep_bsz,
        sleep_lr=args.sleep_lr,
        lambda_kl=args.lambda_kl,
        include_shared_mlp=not args.no_shared_mlp,
        dream_bsz=args.eval_bsz,
        grad_ckpt_sleep=args.grad_ckpt_sleep,
        ortho_sleep=args.ortho_sleep,
        lambda_null=args.lambda_null,
        k_bg=args.k_bg,
        k_mem_per_cycle=args.k_mem_per_cycle,
        k_max=args.k_max,
    )
    ctrl = SleepMoEWONMController(model, base_cfg)
    print(
        f"MoE Architecture: {ctrl.n_layers}L x {ctrl.num_experts}E x {ctrl.d_ff} = {ctrl.total_slots:,} slots "
        f"(layout={ctrl.layout}, neocortex_targets={len(ctrl.sleep_targets)}, "
        f"ortho_groups={len(ctrl._sleep_group_reps)}, ortho_sleep={args.ortho_sleep})",
        flush=True,
    )

    ortho_calib: Optional[dict[str, Any]] = None
    if args.ortho_sleep:
        ortho_calib = ctrl.calibrate_ortho_bases(anchor_bg_ids, bsz=4)
        print(
            f"[ortho-sleep] Calibrated {ortho_calib['n_groups']} shared input bases across "
            f"{ortho_calib['n_targets']} linears on '{args.kl_anchor_mode}' anchors: "
            f"mean_k_bg={ortho_calib['mean_k_bg']}, bg_capture={ortho_calib['mean_bg_capture_frac']:.3f}, "
            f"master_cpu={ortho_calib['master_fp32_mb']:.1f}MB, runtime_gpu_est={ortho_calib['runtime_est_mb']:.1f}MB "
            f"({ortho_calib['calib_sec']:.1f}s)",
            flush=True,
        )

    if args.dry_check:
        run_live_dry_check(
            model,
            tok,
            ctrl,
            wt_bg_ids,
            kl_anchors,
            is_gemma=is_gemma,
            ortho_anchor_ids=anchor_bg_ids,
        )
        return 0

    if bg_path.exists():
        init_bg_e2 = torch.load(bg_path, map_location="cpu", weights_only=True)["bg_e2"]
        print(f"Loaded cached MoE bg_e2 from {bg_path}", flush=True)
    else:
        init_bg_e2 = ctrl.measure_moe_bg_energy(wt_bg_ids, bsz=4)
        torch.save({"bg_e2": init_bg_e2}, bg_path)
        print(f"Saved MoE bg_e2 to {bg_path}", flush=True)

    tqa_split = prepare_moe_tqa_split(
        model, tok, splits_path, n_unknown=args.n_total, n_known=150, is_gemma=is_gemma, scan_bsz=args.eval_bsz
    )
    stream = list(tqa_split["unknown"][: args.n_total])
    random.Random(args.seed).shuffle(stream)
    known_items = list(tqa_split["known"])
    mmlu_items = load_stratified_mmlu(per_subject=5)
    base_lp_cache = cache_base_wt_logprobs(model, wt_val_ids, kl_chunks=12, bsz=2)

    # Resume cleanly if output already exists with matching metadata
    results: dict[str, Any] = {
        "model": args.model,
        "version": "wonm_sleep_moe_v2",
        "experts_impl": used_impl,
        "layout": ctrl.layout,
        "n_layers": ctrl.n_layers,
        "num_experts": ctrl.num_experts,
        "d_ff": ctrl.d_ff,
        "total_slots": ctrl.total_slots,
        "n_total": args.n_total,
        "sleep_every": args.sleep_every,
        "checkpoints": checkpoints,
        "top_k": args.top_k,
        "stress_slot_cap_frac": args.stress_slot_cap_frac,
        "lambda_kl": args.lambda_kl,
        "kl_anchor_mode": args.kl_anchor_mode,
        "kl_anchor_top_k": 64,
        "kl_anchor_other_bin": True,
        "ortho_sleep": bool(args.ortho_sleep),
        "lambda_null": args.lambda_null,
        "k_bg": args.k_bg,
        "k_mem_per_cycle": args.k_mem_per_cycle,
        "k_max": args.k_max,
        "ortho_calibration": ortho_calib,
        "seed": args.seed,
        "run_config": asdict(base_cfg),
        "protocol_version": 2,
        "in_progress": {},
        "base": None,
        "trajectories": {},
    }
    if out_path.exists():
        prev = json.loads(out_path.read_text())
        identity = ("model", "protocol_version", "run_config", "experts_impl", "n_total",
                    "sleep_every", "kl_anchor_mode", "checkpoints", "seed")
        if any(prev.get(k) != results[k] for k in identity):
            raise ValueError(f"Existing result has different run settings or protocol: {out_path}. Use --out.")
        for field in ("base", "trajectories", "in_progress"):
            results[field] = prev[field]
        print(f"[resume] Loaded {len(results['trajectories'])} completed mode(s)", flush=True)

    if results["base"] is None:
        base_kn = eval_moe_qa(model, tok, known_items, q_key="q", is_gemma=is_gemma, bsz=args.eval_bsz)["f1"]
        base_mmlu = eval_moe_mmlu(model, tok, mmlu_items, bsz=min(32, args.eval_bsz))
        base_ppl, base_kl = eval_wt_ppl_and_kl(model, wt_val_ids, base_lp_cache, bsz=2)
        results["base"] = {
            "known_f1": base_kn,
            "mmlu_acc": base_mmlu,
            "wt_ppl": base_ppl,
            "wt_kl": base_kl,
        }
        _write_json_atomic(out_path, results)

    base_eval = results["base"]
    print(
        f"[MOE BASE] Known={base_eval['known_f1']}% | MMLU={base_eval['mmlu_acc']}% | "
        f"PPL={base_eval['wt_ppl']} | KL={base_eval['wt_kl']:.5f}",
        flush=True,
    )

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    for mode in modes:
        if mode not in ("v1_moe_hard_c1", "v2_sleep_moe_kl"):
            raise ValueError(f"Unknown mode '{mode}'. Expected 'v1_moe_hard_c1' or 'v2_sleep_moe_kl'.")
        if mode in results["trajectories"]:
            print(f"[resume] Skipping already-completed mode '{mode}'", flush=True)
            continue

        def save_partial(partial):
            results["in_progress"][partial["mode"]] = partial
            _write_json_atomic(out_path, results)

        ctrl.cfg.mode = mode
        traj = run_moe_trajectory(
            model,
            tok,
            ctrl,
            stream,
            known_items,
            mmlu_items,
            init_bg_e2,
            wt_bg_ids,
            wt_val_ids,
            base_lp_cache,
            kl_anchors,
            base_known_f1=base_eval["known_f1"],
            sleep_every=args.sleep_every,
            checkpoints=checkpoints,
            seed=args.seed,
            is_gemma=is_gemma,
            eval_bsz=args.eval_bsz,
            ortho_anchor_ids=anchor_bg_ids,
            save_progress=save_partial,
        )
        ctrl.restore_all()
        results["in_progress"].pop(mode, None)
        results["trajectories"][mode] = traj
        _write_json_atomic(out_path, results)

    print(f"\n=== WONM v2 CAPSTONE SLEEP-MOE COMPLETE -> {out_path} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
