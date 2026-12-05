#!/usr/bin/env python3
"""
WONM v2 Unified Drop-In Python API (`wonm_unified_v2.py`)
=========================================================

Clean, production-grade continual learning interface wrapping the tested WONM v2
Wake-Sleep consolidation primitives in a single drop-in engine:

    from wonm_unified_v2 import WONMSleepEngine, WONMUnifiedConfig

    engine = WONMSleepEngine(model, tokenizer, WONMUnifiedConfig())
    engine.calibrate_background(wt_bg_ids, chat_bg_prompts=chat_prompts)
    wake_info = engine.wake_learn([{"q": "Question?", "a": "Answer"}])
    sleep_info = engine.sleep_consolidate(mode="ortho_sleep")

Supported Sleep Consolidation Modes:
  1. `ortho_sleep`        : Dual-domain immutable V_bg + progressive V_mem ridge
                            null-space projection P_perp with coarsened KL anchor.
  2. `ortho_zerobuf`      : True 0-byte replay buffer (`stored_prompt_bytes == 0`)
                            Contrastive Wake-Delta dreaming + Ortho null-space P_perp.
  3. `rem_sleep`          : Blind positive-entropy + logit-margin associative REM
                            chaining consolidated through Ortho null-space P_perp.
  4. `schema_code_sleep`  : Self-context-distillation code consolidation with AST
                            and signature verification strictly against Wake-recalled
                            API cards, projected through Ortho null-space P_perp.

Guarantees enforced on every call:
  - Exact frozen parameter count invariance (`param_delta == 0`, zero leftover wrappers).
  - Automatic Weight-RMS scale-invariant Wake and Sleep learning-rate scaling.
  - Immutable V_bg + progressive orthogonal V_mem ridge projection P_perp.
  - Atomic FP64 finiteness guard and exact bitwise rollback on any fault.
  - Consistent structured telemetry dictionary across all four modes.

Fast CPU verification (all 4 modes + parameter invariance + bitwise fault rollback):
  python3 wonm_unified_v2.py --self-test
"""
from __future__ import annotations

import argparse
from copy import copy
from dataclasses import dataclass, field
from functools import wraps
from threading import RLock
import gc
import math
from pathlib import Path
import random
import re
import sys
import time
import types
from typing import Any, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Reuse tested primitives from sibling modules strictly inside wonm-v2/
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import ortho_sleep_wonm as osw  # noqa: E402
import rem_sleep_2hop as rem2  # noqa: E402
import rem_sleep_natural_multihop as rem_nat  # noqa: E402
import wonm_repo_sleep_v3_2 as code32  # noqa: E402
import wonm_sleep_v2 as wsv2  # noqa: E402
import zerobuf_sleep_wonm as zbuf  # noqa: E402


class _PromptOnlyOrthoSleepController(rem2.PromptOnlyWakeMixin, osw.OrthoSleepWONMController):
    """Ortho-Sleep controller selecting Wake slots strictly on prompt activations."""


VALID_SLEEP_MODES: tuple[str, ...] = (
    "ortho_sleep",
    "ortho_zerobuf",
    "rem_sleep",
    "schema_code_sleep",
)


# ---------------------------------------------------------------------------
# Unified Configuration
# ---------------------------------------------------------------------------
@dataclass
class WONMUnifiedConfig:
    # Wake parameters (sparse down_proj write-once memory)
    top_k: int = 256
    step_scale: float = 0.30
    max_lr: float = 0.75
    per_layer_norm: bool = True
    steps_per_example: int = 3
    stop_loss: float = 0.05
    c_max: int = 1
    bg_protect_quantile: float = 0.85
    alloc_policy: str = "per_layer"
    scale_by_weight_rms: bool = True
    ref_weight_rms: float = 0.025
    # Dual-token / Zero-buffer Wake parameters
    wake_prompt_loss_weight: float = 0.25
    q_wake_steps: int = 0
    zero_buffer_wake: bool = False
    wake_prompt_only_select: bool = False
    # Shared Sleep consolidation parameters
    sleep_rank: int = 64
    sleep_epochs: int = 3
    sleep_bsz: int = 4
    sleep_lr: float = 1e-4
    lambda_kl: float = 5.0
    auto_scale_sleep_lr: bool = True
    grad_ckpt_sleep: bool = False
    max_past_prompt_history: int = 200
    max_dreams_current: int = 500
    max_dreams_past: int = 200
    # Dual-domain immutable V_bg + progressive V_mem ridge null-space P_perp
    k_bg: int = 256
    k_mem_per_cycle: int = 32
    k_max: int = 512
    lambda_null: float = 0.01
    chat_bg_weight: float = 0.50
    mem_basis_weight: float = 1.0
    basis_dtype: str = "auto"
    # Zero-buffer contrastive dreaming parameters (`ortho_zerobuf`)
    n_dreams: int = 320
    dream_bsz: int = 16
    dream_max_q_tokens: int = 36
    dream_max_a_tokens: int = 16
    gamma: float = 1.2
    tau_plaus: float = math.log(10.0)
    dream_temp: float = 0.9
    dream_top_p: float = 0.92
    rep_penalty: float = 1.15
    ascii_question_filter: bool = True
    multi_starter: bool = True
    min_q_chars: int = 6
    min_surprise: float = 0.5
    min_wake_logp: float = -1.2
    # Associative REM parameters (`rem_sleep`, Corollary 5.1 + 5-schema blind router)
    rem_probe_templates: tuple[tuple[str, str], ...] = ()
    rem_synthesis_templates: dict[str, tuple[str, ...]] = field(default_factory=dict)
    rem_repeats: int = 3
    rem_max_new_tokens: int = 12
    rem_min_logp: float = -0.35
    rem_min_margin: float = 2.5
    rem_max_entropy: float = 0.85
    rem_min_hop1_margin: float = 1.0
    rem_tau_ancestral_margin: float = 3.0
    rem3_min_logp: float = -0.35
    rem3_min_margin: float = 5.5
    rem3_max_entropy: float = 0.25
    # Schema code consolidation parameters (`schema_code_sleep`)
    code_sleep_epochs: int = 6
    code_max_api_tokens: int = 256
    code_max_dream_tokens: int = 256
    code_templates: Optional[list[str]] = None
    # Safety and determinism
    fp64_finiteness_guard: bool = True
    seed: int = 42


# ---------------------------------------------------------------------------
# Atomic Snapshot & FP64 Finiteness Verification Helpers
# ---------------------------------------------------------------------------
def count_model_parameters(model: nn.Module) -> int:
    return sum(int(p.numel()) for p in model.parameters())


def verify_fp64_weights_finite(model: nn.Module, only_mlp: bool = False) -> tuple[bool, list[str]]:
    """
    Validate finiteness of weights promoted to FP64 so subnormal/overflow boundary
    anomalies are caught before finalizing any Sleep commit.
    """
    bad: list[str] = []
    with torch.no_grad():
        if only_mlp:
            for li, layer in enumerate(wsv2.get_decoder_layers(model)):
                gate_m, up_m, down_m = wsv2.get_mlp_projections(layer)
                for tag, mod in (("gate", gate_m), ("up", up_m), ("down", down_m)):
                    if mod is None:
                        continue
                    w64 = mod.weight.detach().to(torch.float64)
                    if not bool(torch.isfinite(w64).all().item()):
                        bad.append(f"layer{li}.{tag}")
        else:
            for name, p in model.named_parameters():
                if not bool(torch.isfinite(p.detach().to(torch.float64)).all().item()):
                    bad.append(name)
    return (len(bad) == 0), bad


def _has_unmerged_adapters(model: nn.Module) -> bool:
    return any(
        isinstance(mod, (wsv2._LowRankLinearAdapter, osw._OrthoLowRankLinearAdapter))
        for mod in model.modules()
    )


def _controller_checkpoint(ctrl, *, sleep: bool) -> dict[str, Any]:
    # Cycle-start weight snapshots, old events and cohort probes are immutable
    # entries. Copy their containers, without duplicating multi-GB baseline tensors.
    state = vars(ctrl).copy()
    for key, value in state.items():
        if isinstance(value, list):
            state[key] = value.copy()
        elif isinstance(value, torch.Tensor) and not key.startswith("_init_"):
            state[key] = value.clone()
    state["_cycle_touched_cols"] = [cols.copy() for cols in ctrl._cycle_touched_cols]
    if sleep:
        for key in ("bases_in", "bases_dn"):
            state[key] = [basis.clone() for basis in state[key]]
    return state


def _atomic_update(kind):
    """Serialize public updates and restore the entry state if any stage fails."""
    def decorate(method):
        @wraps(method)
        def guarded(self, *args, **kwargs):
            with self._update_lock:
                self.verify_parameter_count()
                # Calibration only reads weights. Wake mutates down projections.
                # Sleep can replace projections temporarily and merge into the base.
                weights = []
                if kind == "wake":
                    weights = [mod.weight for mod in self.down_mods]
                elif kind == "sleep":
                    weights = list(self.model.parameters())
                tensors = [(v, v.detach().to("cpu", copy=True))
                           for v in (*weights, *self.model.buffers())]
                modules = [(m, m._modules.copy(), m._parameters.copy(), m._buffers.copy(),
                            m.training) for m in self.model.modules()]
                grads = [(p, p.grad) for p in self.model.parameters()]
                controllers = [(c, _controller_checkpoint(c, sleep=kind == "sleep"))
                               for c in (self._ortho_ctrl, self._zb_ctrl)]
                engine = vars(self).copy()
                for key in ("_unlabeled_rem_questions", "_cycle_repo_api_prompts", "sleep_history"):
                    engine[key] = copy(engine[key])
                cpu_rng = torch.get_rng_state()
                cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
                padding = self.tok.padding_side
                try:
                    return method(self, *args, **kwargs)
                except BaseException:
                    # Restore the registered objects first, including tied aliases and
                    # any projection still wrapped when the delegated method failed.
                    for m, children, params, buffers, training in modules:
                        m._modules, m._parameters, m._buffers = children, params, buffers
                    with torch.no_grad():
                        for tensor, before in tensors:
                            tensor.copy_(before)
                        for param, grad in grads:
                            param.requires_grad_(False)
                            param.grad = grad
                    for ctrl, state in controllers:
                        vars(ctrl).clear()
                        vars(ctrl).update(state)
                    vars(self).clear()
                    vars(self).update(engine)
                    torch.set_rng_state(cpu_rng)
                    if cuda_rng is not None:
                        torch.cuda.set_rng_state_all(cuda_rng)
                    raise
                finally:
                    for m, _, _, _, training in modules:
                        m.training = training
                    self.tok.padding_side = padding
        return guarded
    return decorate


def _answer_pair(tok, prompt: str, answer: str, device="cpu"):
    """Keep the actual inference prompt intact even when BPE would merge across the seam."""
    p_ids = list(tok(prompt, add_special_tokens=False).input_ids)
    if not p_ids or not answer.strip():
        raise ValueError("Expected a nonempty prompt and answer")
    a_ids = list(tok(answer.strip(), add_special_tokens=False).input_ids)
    if not a_ids:
        raise ValueError("Answer did not produce any tokens")
    eos_id = getattr(tok, "eos_token_id", None)
    if isinstance(eos_id, (list, tuple)):
        eos_id = next(iter(eos_id), None)
    if eos_id is not None:
        a_ids.append(int(eos_id))
    elif getattr(tok, "eos_token", None):
        a_ids.extend(tok(tok.eos_token, add_special_tokens=False).input_ids)
    inp = torch.tensor([p_ids + a_ids], dtype=torch.long, device=device)
    labels = inp.clone()
    labels[:, :len(p_ids)] = -100
    return inp, labels, len(p_ids)


def _extract_subject_generic(q: str) -> str:
    """
    Share the production label-blind subject extractor from
    `rem_sleep_natural_multihop.extract_subject_from_cycle1_prompt` first so
    five-schema natural-language synthesis matches the runner identically,
    falling back to generic capitalized-entity cues for custom prompts.
    """
    nat_subj = rem_nat.extract_subject_from_cycle1_prompt(q)
    if nat_subj:
        return nat_subj
    s = q.strip().rstrip("?.!")
    m_hq = re.search(
        r"\b(?:is|was)\s+([A-Z][A-Za-z0-9_-]+(?:\s+[A-Z][A-Za-z0-9_-]+)*)\s+"
        r"(?:headquartered|located|based|governed|founded|hosted)\b",
        s,
    )
    if m_hq:
        return m_hq.group(1).strip()
    m = re.search(
        r"\b(?:is|was|by|of|for|hosts|governs)\s+([A-Z][A-Za-z0-9_-]+(?:\s+[A-Z][A-Za-z0-9_-]+)*)\s*$",
        s,
    )
    if m:
        return m.group(1).strip()
    m2 = re.match(r"^([A-Z][A-Za-z0-9_-]+(?:\s+[A-Z][A-Za-z0-9_-]+){0,2})\b", s)
    if m2 and m2.group(1).lower() not in {"what", "which", "who", "where", "when", "name", "in"}:
        return m2.group(1).strip()
    return s


_REM_REJECT_ANSWERS: frozenset[str] = frozenset(
    {"unknown", "none", "na", "n a", "null", "unassigned"}
)
_REM_CONF_KEYS: tuple[str, ...] = (
    "mean_logp",
    "min_margin",
    "first_margin",
    "mean_entropy",
)
DEFAULT_MULTI_SCHEMA_TIE_ORDER: tuple[str, ...] = (
    "venture",
    "landmark",
    "symphony",
    "botany",
    "astronomy",
)


def _is_finite_number(value: Any) -> bool:
    if value is None or isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _conf_all_finite(conf: Any) -> bool:
    return isinstance(conf, dict) and all(_is_finite_number(conf.get(k)) for k in _REM_CONF_KEYS)


def _validate_finite_thresholds(*, max_words: int, **thresholds: Any) -> None:
    for name, val in thresholds.items():
        if not _is_finite_number(val):
            raise ValueError(f"Threshold {name!r} must be a finite number, got {val!r}")
    if isinstance(max_words, bool) or not isinstance(max_words, int) or max_words < 1:
        raise ValueError(f"max_words must be a positive integer, got {max_words!r}")


def _multischema_chain_rejection_reason(
    hop1_conf: Optional[dict[str, Any]],
    hop2_conf: dict[str, Any],
    *,
    min_logp: float = -0.35,
    min_margin: float = 2.5,
    max_entropy: float = 0.85,
    min_hop1_margin: float = 1.0,
    max_words: int = 4,
    allow_candidate_only: bool = False,
    reject_answers: frozenset[str] = _REM_REJECT_ANSWERS,
) -> Optional[str]:
    """
    Exact parity implementation of `rem_sleep_natural_multihop._chain_rejection_reason`.
    Validates finite thresholds, shares the production thinking-tag span guard
    (`rem_sleep_2hop.has_thinking_tag`), requires a Hop-1 bridge for joint acceptance
    unless `allow_candidate_only=True`, and preserves exact rejection precedence.
    """
    _validate_finite_thresholds(
        max_words=max_words,
        min_logp=min_logp,
        min_margin=min_margin,
        max_entropy=max_entropy,
        min_hop1_margin=min_hop1_margin,
    )
    if hop1_conf is None and not allow_candidate_only:
        return "missing_hop1_bridge"
    confs_to_check = (hop1_conf, hop2_conf) if hop1_conf is not None else (hop2_conf,)
    if not all(_conf_all_finite(c) for c in confs_to_check):
        return "nonfinite_confidence"
    if min(float(c["mean_entropy"]) for c in confs_to_check) < 0.0:
        return "negative_entropy"
    b_hat = str(hop1_conf.get("text", "")).strip() if hop1_conf is not None else ""
    c_hat = str(hop2_conf.get("text", "")).strip()
    if (hop1_conf is not None and rem2.has_thinking_tag(b_hat)) or rem2.has_thinking_tag(c_hat):
        return "thinking_tag"
    if (hop1_conf is not None and not b_hat) or not c_hat:
        return "empty_answer"
    if (hop1_conf is not None and len(b_hat.split()) > max_words) or len(c_hat.split()) > max_words:
        return "answer_too_long"
    c_low = wsv2.normalize_answer(c_hat)
    if not c_low or c_low in reject_answers:
        return "invalid_target"
    if hop1_conf is not None and wsv2.normalize_answer(b_hat) == c_low:
        return "repeated_bridge"
    if hop1_conf is not None and not float(hop1_conf["first_margin"]) >= float(min_hop1_margin):
        return "hop1_first_margin"
    if not float(hop2_conf["mean_logp"]) >= float(min_logp):
        return "hop2_mean_logp"
    if not float(hop2_conf["min_margin"]) >= float(min_margin):
        return "hop2_min_margin"
    if not float(hop2_conf["mean_entropy"]) <= float(max_entropy):
        return "hop2_mean_entropy"
    return None


def gate_recursive_rem_chain(
    hop_confs: Sequence[dict[str, Any]],
    *,
    tau_ancestral_margin: float = 3.0,
    min_logp: float = -0.35,
    min_margin: float = 5.5,
    max_entropy: float = 0.25,
    max_words: int = 3,
    answers: Optional[Sequence[str]] = None,
    reject_answers: frozenset[str] = _REM_REJECT_ANSWERS,
) -> dict[str, Any]:
    """
    Corollary 5.1 Depth-L Recursive Ancestral-Margin REM Gate.

    Enforces finite thresholds, span-bound answers, production thinking-tag span
    rejection, ancestral first-token logit margin `first_margin >= tau_ancestral_margin`
    on every upstream hop `0 .. L-2` together with the leaf composite confidence gate
    (`mean_logp >= min_logp`, `min_margin >= min_margin`, `mean_entropy <= max_entropy`)
    on terminal hop `L-1`, plus finiteness, entropy non-negativity, length, target
    validity, and non-repeated adjacent bridge invariants.
    """
    _validate_finite_thresholds(
        max_words=max_words,
        tau_ancestral_margin=tau_ancestral_margin,
        min_logp=min_logp,
        min_margin=min_margin,
        max_entropy=max_entropy,
    )
    hops = list(hop_confs)
    if len(hops) < 2:
        raise ValueError("gate_recursive_rem_chain requires at least 2 hops (L >= 2)")
    if answers is not None:
        if len(answers) != len(hops):
            raise ValueError(f"answers length ({len(answers)}) must match hop_confs length ({len(hops)})")
        for idx, (conf, ans) in enumerate(zip(hops, answers)):
            if isinstance(conf, dict) and conf.get("text") is not None:
                if str(conf["text"]).strip() != str(ans).strip():
                    raise ValueError(
                        f"answers[{idx}] ({str(ans).strip()!r}) does not match decoded span "
                        f"hop_confs[{idx}]['text'] ({str(conf['text']).strip()!r})"
                    )

    thresholds = {
        "tau_ancestral_margin": float(tau_ancestral_margin),
        "min_logp": float(min_logp),
        "min_margin": float(min_margin),
        "max_entropy": float(max_entropy),
        "max_words": int(max_words),
    }

    def _result(
        accepted: bool,
        reason: Optional[str],
        failed_hop: Optional[int] = None,
        min_anc: Optional[float] = None,
        leaf_logp: Optional[float] = None,
        leaf_margin: Optional[float] = None,
        leaf_ent: Optional[float] = None,
    ) -> dict[str, Any]:
        return {
            "accepted": accepted,
            "rejection_reason": reason,
            "failed_hop_index": failed_hop,
            "depth": len(hops),
            "min_ancestral_first_margin": min_anc,
            "leaf_mean_logp": leaf_logp,
            "leaf_min_margin": leaf_margin,
            "leaf_mean_entropy": leaf_ent,
            "thresholds": thresholds,
        }

    for idx, conf in enumerate(hops):
        if not _conf_all_finite(conf):
            return _result(False, "nonfinite_confidence", failed_hop=idx)

    anc_margins = [float(c["first_margin"]) for c in hops[:-1]]
    min_anc = min(anc_margins)
    leaf = hops[-1]
    leaf_logp = float(leaf["mean_logp"])
    leaf_margin = float(leaf["min_margin"])
    leaf_ent = float(leaf["mean_entropy"])

    for idx, conf in enumerate(hops):
        if float(conf["mean_entropy"]) < 0.0:
            return _result(False, "negative_entropy", idx, min_anc, leaf_logp, leaf_margin, leaf_ent)

    texts = (
        [str(a).strip() for a in answers]
        if answers is not None
        else [str(c.get("text", "")).strip() for c in hops]
    )
    for idx, txt in enumerate(texts):
        if rem2.has_thinking_tag(txt):
            return _result(False, "thinking_tag", idx, min_anc, leaf_logp, leaf_margin, leaf_ent)
    for idx, txt in enumerate(texts):
        if not txt:
            return _result(False, "empty_answer", idx, min_anc, leaf_logp, leaf_margin, leaf_ent)
    for idx, txt in enumerate(texts):
        if len(txt.split()) > max_words:
            return _result(False, "answer_too_long", idx, min_anc, leaf_logp, leaf_margin, leaf_ent)

    norm_texts = [wsv2.normalize_answer(t) for t in texts]
    if not norm_texts[-1] or norm_texts[-1] in reject_answers:
        return _result(False, "invalid_target", len(hops) - 1, min_anc, leaf_logp, leaf_margin, leaf_ent)
    for idx in range(len(norm_texts) - 1):
        if norm_texts[idx] == norm_texts[idx + 1]:
            return _result(False, "repeated_bridge", idx + 1, min_anc, leaf_logp, leaf_margin, leaf_ent)

    for idx in range(len(hops) - 1):
        if not float(hops[idx]["first_margin"]) >= float(tau_ancestral_margin):
            return _result(False, "ancestral_first_margin", idx, min_anc, leaf_logp, leaf_margin, leaf_ent)

    if not leaf_logp >= float(min_logp):
        return _result(False, "leaf_mean_logp", len(hops) - 1, min_anc, leaf_logp, leaf_margin, leaf_ent)
    if not leaf_margin >= float(min_margin):
        return _result(False, "leaf_min_margin", len(hops) - 1, min_anc, leaf_logp, leaf_margin, leaf_ent)
    if not leaf_ent <= float(max_entropy):
        return _result(False, "leaf_mean_entropy", len(hops) - 1, min_anc, leaf_logp, leaf_margin, leaf_ent)

    return _result(True, None, None, min_anc, leaf_logp, leaf_margin, leaf_ent)


def route_multi_schema_rem(
    candidates: dict[str, dict[str, Any]] | Sequence[tuple[str, dict[str, Any]]],
    *,
    hop1_conf: Optional[dict[str, Any]] = None,
    min_logp: float = -0.35,
    min_margin: float = 2.5,
    max_entropy: float = 0.85,
    min_hop1_margin: float = 1.0,
    max_words: int = 4,
    tie_order: Optional[Sequence[str]] = None,
    strict_finite: bool = False,
    allow_candidate_only: bool = False,
) -> dict[str, Any]:
    """
    Competitive schema-agnostic multi-schema blind REM router.

    Matches `rem_sleep_natural_multihop.py` exact tie-breaking order:
      1. `empty_ascending` (non-empty text preferred over empty text)
      2. `mean_entropy_ascending` (lowest generative Shannon entropy wins)
      3. `mean_logp_descending` (highest mean token log-probability tie-breaker)
      4. `min_margin_descending` (highest minimum top-1-vs-top-2 logit margin tie-breaker)
      5. `schema_order` (canonical tie-break order from `tie_order` or input order)

    Enforces finite thresholds, unique schema IDs, production thinking-tag span
    rejection, explicit candidate-only opt-in (`allow_candidate_only=True` when
    `hop1_conf is None`), and fail-closed nonfinite rival handling (`strict_finite=True`
    raises `FloatingPointError`; `strict_finite=False` rejects the probe).
    """
    _validate_finite_thresholds(
        max_words=max_words,
        min_logp=min_logp,
        min_margin=min_margin,
        max_entropy=max_entropy,
        min_hop1_margin=min_hop1_margin,
    )
    cand_items: list[tuple[str, dict[str, Any]]] = (
        list(candidates.items()) if isinstance(candidates, dict) else [(str(k), v) for k, v in candidates]
    )
    if not cand_items:
        raise ValueError("route_multi_schema_rem requires at least one schema candidate")

    seen_sids: set[str] = set()
    for sid, _ in cand_items:
        if sid in seen_sids:
            raise ValueError(f"Duplicate schema ID in route_multi_schema_rem: {sid!r}")
        seen_sids.add(sid)

    any_nonfinite_cand = any(not _conf_all_finite(conf) for _sid, conf in cand_items)
    hop1_nonfinite = hop1_conf is not None and not _conf_all_finite(hop1_conf)
    if strict_finite and (any_nonfinite_cand or hop1_nonfinite):
        raise FloatingPointError("Nonfinite schema confidence")

    if tie_order is not None:
        order_map = {str(s): i for i, s in enumerate(tie_order)}
        fallback_base = len(order_map)
        for i, (sid, _) in enumerate(cand_items):
            if sid not in order_map:
                order_map[sid] = fallback_base + i
    else:
        order_map = {sid: i for i, (sid, _) in enumerate(cand_items)}

    def _sort_key(item: tuple[str, dict[str, Any]]) -> tuple[int, int, float, float, float, int]:
        sid, conf = item
        txt = str(conf.get("text", "")).strip()
        if not _conf_all_finite(conf):
            return (1, 1, float("inf"), float("inf"), float("inf"), order_map[sid])
        return (
            0,
            0 if txt else 1,
            float(conf["mean_entropy"]),
            -float(conf["mean_logp"]),
            -float(conf["min_margin"]),
            order_map[sid],
        )

    ranked = sorted(cand_items, key=_sort_key)
    best_sid, best_conf = ranked[0]

    candidate_scores: dict[str, dict[str, Any]] = {}
    for rank, (sid, conf) in enumerate(ranked, start=1):
        gate_reason = _multischema_chain_rejection_reason(
            hop1_conf,
            conf,
            min_logp=min_logp,
            min_margin=min_margin,
            max_entropy=max_entropy,
            min_hop1_margin=min_hop1_margin,
            max_words=max_words,
            allow_candidate_only=allow_candidate_only,
        )
        if rank == 1 and any_nonfinite_cand and gate_reason is None:
            gate_reason = "nonfinite_confidence"
        candidate_scores[sid] = {
            **conf,
            "rank": rank,
            "gate_rejection_reason": gate_reason,
            "rejection_reason": gate_reason if rank == 1 else "lower_router_rank",
        }

    winner_rejection = candidate_scores[best_sid]["rejection_reason"]
    accepted = winner_rejection is None

    runner_sid: Optional[str] = None
    runner_entropy: Optional[float] = None
    runner_margin: Optional[float] = None
    entropy_gap: Optional[float] = None
    if len(ranked) >= 2:
        runner_sid, runner_conf = ranked[1]
        if _is_finite_number(runner_conf.get("mean_entropy")):
            runner_entropy = float(runner_conf["mean_entropy"])
        if _is_finite_number(runner_conf.get("min_margin")):
            runner_margin = float(runner_conf["min_margin"])
        if (
            str(runner_conf.get("text", "")).strip()
            and runner_entropy is not None
            and _is_finite_number(best_conf.get("mean_entropy"))
        ):
            entropy_gap = runner_entropy - float(best_conf["mean_entropy"])

    winner_entropy = float(best_conf["mean_entropy"]) if _is_finite_number(best_conf.get("mean_entropy")) else None
    winner_margin = float(best_conf["min_margin"]) if _is_finite_number(best_conf.get("min_margin")) else None

    return {
        "winner_schema": best_sid,
        "winner_conf": best_conf,
        "winner_entropy": winner_entropy,
        "winner_margin": winner_margin,
        "runner_up_schema": runner_sid,
        "runner_up_entropy": runner_entropy,
        "runner_up_margin": runner_margin,
        "entropy_gap": entropy_gap,
        "accepted": accepted,
        "rejection_reason": winner_rejection,
        "routing_mode": "candidate_only" if (hop1_conf is None and allow_candidate_only) else "joint_bridge",
        "ranked_schemas": [sid for sid, _ in ranked],
        "candidate_scores": candidate_scores,
        "router_sort_keys": [
            "empty_ascending",
            "mean_entropy_ascending",
            "mean_logp_descending",
            "min_margin_descending",
            "schema_order",
        ],
        "thresholds": {
            "min_logp": float(min_logp),
            "min_margin": float(min_margin),
            "max_entropy": float(max_entropy),
            "min_hop1_margin": float(min_hop1_margin),
        },
    }


# ---------------------------------------------------------------------------
# Unified Drop-In Engine: WONMSleepEngine
# ---------------------------------------------------------------------------
class WONMSleepEngine:
    """
    Drop-in unified continual learning engine for HuggingFace / PyTorch causal LMs.

    Provides:
      - `calibrate_background(wt_bg_ids, chat_bg_prompts=None)`
      - `wake_learn(items, zero_buffer=None, ...)`
      - `sleep_consolidate(mode="ortho_sleep" | "ortho_zerobuf" | "rem_sleep" | "schema_code_sleep")`
      - `gate_recursive_rem_chain(hop_confs, tau_ancestral_margin=3.0, ...)`
      - `route_multi_schema_rem(candidates, hop1_conf=None, ...)`
      - `verify_parameter_count()`
    """

    @staticmethod
    def gate_recursive_rem_chain(
        hop_confs: Sequence[dict[str, Any]],
        *,
        tau_ancestral_margin: float = 3.0,
        min_logp: float = -0.35,
        min_margin: float = 5.5,
        max_entropy: float = 0.25,
        max_words: int = 3,
        answers: Optional[Sequence[str]] = None,
        reject_answers: frozenset[str] = _REM_REJECT_ANSWERS,
    ) -> dict[str, Any]:
        """Corollary 5.1 depth-L recursive ancestral-margin REM gate."""
        return gate_recursive_rem_chain(
            hop_confs,
            tau_ancestral_margin=tau_ancestral_margin,
            min_logp=min_logp,
            min_margin=min_margin,
            max_entropy=max_entropy,
            max_words=max_words,
            answers=answers,
            reject_answers=reject_answers,
        )

    @staticmethod
    def route_multi_schema_rem(
        candidates: dict[str, dict[str, Any]] | Sequence[tuple[str, dict[str, Any]]],
        *,
        hop1_conf: Optional[dict[str, Any]] = None,
        min_logp: float = -0.35,
        min_margin: float = 2.5,
        max_entropy: float = 0.85,
        min_hop1_margin: float = 1.0,
        max_words: int = 4,
        tie_order: Optional[Sequence[str]] = None,
        strict_finite: bool = False,
        allow_candidate_only: bool = False,
    ) -> dict[str, Any]:
        """Competitive minimum-entropy + min-margin + logprob multi-schema blind REM router."""
        return route_multi_schema_rem(
            candidates,
            hop1_conf=hop1_conf,
            min_logp=min_logp,
            min_margin=min_margin,
            max_entropy=max_entropy,
            min_hop1_margin=min_hop1_margin,
            max_words=max_words,
            tie_order=tie_order,
            strict_finite=strict_finite,
            allow_candidate_only=allow_candidate_only,
        )

    def gate_recursive_from_config(
        self,
        hop_confs: Sequence[dict[str, Any]],
        *,
        answers: Optional[Sequence[str]] = None,
        max_words: int = 3,
    ) -> dict[str, Any]:
        """Run Corollary 5.1 recursive gating using the engine's configured depth-3 thresholds."""
        return gate_recursive_rem_chain(
            hop_confs,
            tau_ancestral_margin=self.cfg.rem_tau_ancestral_margin,
            min_logp=self.cfg.rem3_min_logp,
            min_margin=self.cfg.rem3_min_margin,
            max_entropy=self.cfg.rem3_max_entropy,
            max_words=max_words,
            answers=answers,
        )

    def __init__(
        self,
        model: nn.Module,
        tokenizer,
        config: Optional[WONMUnifiedConfig] = None,
    ):
        self.model = model
        self.tok = tokenizer
        self.cfg = config if config is not None else WONMUnifiedConfig()
        if not _is_finite_number(self.cfg.lambda_null) or float(self.cfg.lambda_null) < 0.0:
            raise ValueError(f"lambda_null must be finite and nonnegative, got {self.cfg.lambda_null!r}")
        if not _is_finite_number(self.cfg.sleep_lr) or float(self.cfg.sleep_lr) <= 0.0:
            raise ValueError(f"sleep_lr must be finite and positive, got {self.cfg.sleep_lr!r}")
        self.device = next(model.parameters()).device
        self._update_lock = RLock()
        # The engine owns this model for adaptation. All base parameters are
        # frozen between calls. Record aliases too, so re-binding a tied head fails.
        model.requires_grad_(False)
        self._base_parameters = dict(model.named_parameters(remove_duplicate=False))
        self._base_dtypes = {name: p.dtype for name, p in self._base_parameters.items()}

        # Exact base parameter count & schema for +0 parameter invariance audit
        self.base_param_count: int = count_model_parameters(model)
        self.base_param_shapes: dict[str, tuple[int, ...]] = {
            k: tuple(v.shape) for k, v in model.state_dict().items()
        }

        self.layers = wsv2.get_decoder_layers(model)
        self.n_layers = len(self.layers)
        self.down_mods = [wsv2.get_down_proj(l) for l in self.layers]

        # Build backing OrthoSleepWONMController & ZeroBufSleepWONMController sharing exact state
        self._ortho_cfg = osw.OrthoSleepWONMConfig(
            mode="v2_ortho_sleep_kl",
            top_k=self.cfg.top_k,
            step_scale=self.cfg.step_scale,
            max_lr=self.cfg.max_lr,
            per_layer_norm=self.cfg.per_layer_norm,
            steps_per_example=self.cfg.steps_per_example,
            stop_loss=self.cfg.stop_loss,
            c_max=self.cfg.c_max,
            bg_protect_quantile=self.cfg.bg_protect_quantile,
            alloc_policy=self.cfg.alloc_policy,
            scale_by_weight_rms=self.cfg.scale_by_weight_rms,
            ref_weight_rms=self.cfg.ref_weight_rms,
            sleep_rank=self.cfg.sleep_rank,
            sleep_epochs=self.cfg.sleep_epochs,
            sleep_bsz=self.cfg.sleep_bsz,
            sleep_lr=self.cfg.sleep_lr,
            lambda_kl=self.cfg.lambda_kl,
            lambda_null=self.cfg.lambda_null,
            k_bg=self.cfg.k_bg,
            k_mem_per_cycle=self.cfg.k_mem_per_cycle,
            k_max=self.cfg.k_max,
            chat_bg_weight=self.cfg.chat_bg_weight,
            mem_basis_weight=self.cfg.mem_basis_weight,
            auto_scale_sleep_lr=self.cfg.auto_scale_sleep_lr,
            dual_kl_anchor=True,
            kl_anchor_mode="coarsened",
            enable_rollback_snapshot=False,  # The engine owns the complete transaction snapshot.
            max_past_prompt_history=self.cfg.max_past_prompt_history,
            basis_dtype=self.cfg.basis_dtype,
            max_dreams_current=self.cfg.max_dreams_current,
            max_dreams_past=self.cfg.max_dreams_past,
        )
        ortho_cls = (
            _PromptOnlyOrthoSleepController
            if self.cfg.wake_prompt_only_select
            else osw.OrthoSleepWONMController
        )
        self._ortho_ctrl = ortho_cls(model, self._ortho_cfg)

        self._zb_cfg = zbuf.ZeroBufSleepConfig(
            mode="sleep_ortho_zerobuf_contrastive",
            use_ortho_sleep=True,
            wake_prompt_loss_weight=self.cfg.wake_prompt_loss_weight,
            q_wake_steps=self.cfg.q_wake_steps,
            top_k=self.cfg.top_k,
            step_scale=self.cfg.step_scale,
            max_lr=self.cfg.max_lr,
            per_layer_norm=self.cfg.per_layer_norm,
            steps_per_example=self.cfg.steps_per_example,
            stop_loss=self.cfg.stop_loss,
            c_max=self.cfg.c_max,
            bg_protect_quantile=self.cfg.bg_protect_quantile,
            alloc_policy=self.cfg.alloc_policy,
            scale_by_weight_rms=self.cfg.scale_by_weight_rms,
            ref_weight_rms=self.cfg.ref_weight_rms,
            sleep_rank=self.cfg.sleep_rank,
            sleep_epochs=self.cfg.sleep_epochs,
            sleep_bsz=self.cfg.sleep_bsz,
            sleep_lr=self.cfg.sleep_lr,
            lambda_kl=self.cfg.lambda_kl,
            n_dreams=self.cfg.n_dreams,
            dream_bsz=self.cfg.dream_bsz,
            dream_max_q_tokens=self.cfg.dream_max_q_tokens,
            dream_max_a_tokens=self.cfg.dream_max_a_tokens,
            gamma=self.cfg.gamma,
            tau_plaus=self.cfg.tau_plaus,
            dream_temp=self.cfg.dream_temp,
            dream_top_p=self.cfg.dream_top_p,
            rep_penalty=self.cfg.rep_penalty,
            ascii_question_filter=self.cfg.ascii_question_filter,
            multi_starter=self.cfg.multi_starter,
            min_q_chars=self.cfg.min_q_chars,
            min_surprise=self.cfg.min_surprise,
            min_wake_logp=self.cfg.min_wake_logp,
            k_bg=self.cfg.k_bg,
            k_mem_per_cycle=self.cfg.k_mem_per_cycle,
            k_max=self.cfg.k_max,
            lambda_null=self.cfg.lambda_null,
            chat_bg_weight=self.cfg.chat_bg_weight,
            mem_basis_weight=self.cfg.mem_basis_weight,
            auto_scale_sleep_lr=self.cfg.auto_scale_sleep_lr,
            basis_dtype=self.cfg.basis_dtype,
            grad_ckpt_sleep=self.cfg.grad_ckpt_sleep,
        )
        self._zb_ctrl = zbuf.ZeroBufSleepWONMController(model, self._zb_cfg)

        self._span_info = zbuf.inspect_qa_template_spans(tokenizer)
        self._prompt_prefix = wsv2.compute_prompt_prefix_len(tokenizer)

        # Calibration state
        self._calibrated: bool = False
        self._wt_bg_ids: Optional[torch.Tensor] = None
        self._kl_anchors_ortho: list[dict[str, torch.Tensor]] = []
        self._chat_kl_anchors: list[dict[str, torch.Tensor]] = []
        self._kl_anchors_tuple: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]] = []

        # Cycle tracking across unified Wake/Sleep calls
        self._active_zero_buffer_cycle: bool = bool(self.cfg.zero_buffer_wake)
        self._unlabeled_rem_questions: list[str] = []
        self._cycle_repo_api_prompts: dict[str, str] = {}
        self.sleep_history: list[dict[str, Any]] = []
        self.wake_examples_total: int = 0

    @property
    def w_scale(self) -> float:
        return float(self._ortho_ctrl.w_scale)

    @property
    def eff_wake_step_scale(self) -> float:
        return float(self.cfg.step_scale) * (self.w_scale if self.cfg.scale_by_weight_rms else 1.0)

    @property
    def eff_sleep_lr(self) -> float:
        return float(self._ortho_ctrl.eff_sleep_lr)

    @property
    def stored_prompt_bytes(self) -> int:
        """Logical UTF-8 payload of retained user-prompt entries across all stores."""
        strings = (*self._ortho_ctrl._cycle_prompts, *self._ortho_ctrl._past_prompts,
                   *self._unlabeled_rem_questions, *self._cycle_repo_api_prompts.keys(),
                   *self._cycle_repo_api_prompts.values())
        return self._zb_ctrl.stored_prompt_bytes + sum(len(s.encode("utf-8")) for s in strings)

    def _clear_prompt_stores(self) -> None:
        for ctrl in (self._ortho_ctrl, self._zb_ctrl):
            ctrl._cycle_prompts.clear()
            ctrl._past_prompts.clear()
        self._ortho_ctrl._past_prompts_seen_total = 0
        self._unlabeled_rem_questions.clear()
        self._cycle_repo_api_prompts.clear()

    def verify_parameter_count(self) -> dict[str, Any]:
        cur_count = count_model_parameters(self.model)
        delta = cur_count - self.base_param_count
        has_wrappers = _has_unmerged_adapters(self.model)
        cur_shapes = {k: tuple(v.shape) for k, v in self.model.state_dict().items()}
        shapes_match = cur_shapes == self.base_param_shapes
        current = dict(self.model.named_parameters(remove_duplicate=False))
        bindings_match = current.keys() == self._base_parameters.keys() and all(
            p is self._base_parameters[name] and p.dtype == self._base_dtypes[name]
            for name, p in current.items()
        )
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        if delta or has_wrappers or not shapes_match or not bindings_match or trainable:
            raise RuntimeError(
                f"Parameter invariance violated: delta={delta}, wrappers={has_wrappers}, shapes_match={shapes_match}, "
                f"bindings_match={bindings_match}, trainable={trainable}"
            )
        return {
            "base_param_count": self.base_param_count,
            "current_param_count": cur_count,
            "param_delta": delta,
            "unmerged_adapters": has_wrappers,
            "shapes_match": shapes_match,
            "bindings_match": bindings_match,
            "trainable_param_count": trainable,
        }

    @_atomic_update("calibrate")
    @torch.no_grad()
    def calibrate_background(
        self,
        wt_bg_ids: torch.Tensor,
        chat_bg_prompts: Optional[list[str]] = None,
        kl_top_k: int = 64,
        bsz_wt: int = 2,
        bsz_chat: int = 4,
        generate_chat_answers: bool = True,
    ) -> dict[str, Any]:
        """
        Calibrate t=0 background activation energy `bg_e2`, immutable dual-domain
        null-space bases `(V_bg_in, V_bg_down)`, and exact coarsened KL anchors.
        """
        t0 = time.time()
        if self.wake_examples_total or self.sleep_history:
            raise RuntimeError("Background calibration requires the pre-Wake model")
        self._wt_bg_ids = wt_bg_ids.detach().cpu().clone()
        bg_e2 = wsv2.measure_bg_energy(self.model, wt_bg_ids, bsz=bsz_wt)
        self._ortho_ctrl.set_background_energy(bg_e2)
        self._zb_ctrl.set_background_energy(bg_e2)

        chat_prompts = (
            list(chat_bg_prompts)
            if chat_bg_prompts is not None
            else osw.build_disjoint_chat_bg_prompts(self.tok, exclude_questions=[], max_prompts=16)
        )
        bases_in, bases_dn, chat_anc = osw.build_dual_domain_background_bases(
            self.model,
            self.tok,
            wt_bg_ids=wt_bg_ids,
            chat_bg_prompts=chat_prompts,
            k_bg=self.cfg.k_bg,
            k_max=self.cfg.k_max,
            lambda_null=self.cfg.lambda_null,
            chat_bg_weight=self.cfg.chat_bg_weight,
            bsz_wt=bsz_wt,
            bsz_chat=bsz_chat,
            generate_chat_answers=generate_chat_answers,
            stream_device=torch.device("cpu"),
        )
        self._ortho_ctrl.set_null_bases(bases_in, bases_dn)
        self._zb_ctrl.set_null_bases(bases_in, bases_dn)

        n_anc = min(16, int(wt_bg_ids.shape[0]))
        self._kl_anchors_ortho = osw.cache_coarsened_kl_anchors(
            self.model, [wt_bg_ids[i] for i in range(n_anc)], top_k_vocab=kl_top_k
        )
        self._chat_kl_anchors = list(chat_anc)
        self._kl_anchors_tuple = rem2.cache_topk_anchor_logprobs(
            self.model, wt_bg_ids[:n_anc], top_k_vocab=kl_top_k
        )
        self._calibrated = True
        pinfo = self.verify_parameter_count()

        return {
            "calibrated": True,
            "w_scale": round(self.w_scale, 4),
            "eff_wake_step_scale": round(self.eff_wake_step_scale, 5),
            "eff_sleep_lr": round(self.eff_sleep_lr, 7),
            "k_bg_in": int(self._ortho_ctrl.bases_in[0].V_bg.shape[0]),
            "k_bg_down": int(self._ortho_ctrl.bases_dn[0].V_bg.shape[0]),
            "basis_master_fp32_bytes": int(self._zb_ctrl.basis_master_fp32_bytes()),
            "basis_runtime_bytes": int(self._zb_ctrl.basis_runtime_bytes()),
            "n_wt_kl_anchors": len(self._kl_anchors_ortho),
            "n_chat_kl_anchors": len(self._chat_kl_anchors),
            "param_delta": pinfo["param_delta"],
            "calibration_sec": round(time.time() - t0, 2),
        }

    def _sync_ctrl_from_primary(self, source: str, *, after_sleep: bool = True) -> None:
        """Keep Ortho and ZeroBuf controllers synchronized on shared Wake/Basis state."""
        src = self._zb_ctrl if source == "zb" else self._ortho_ctrl
        dst = self._ortho_ctrl if source == "zb" else self._zb_ctrl
        dst.usage_count.copy_(src.usage_count)
        dst.total_usage_ever.copy_(src.total_usage_ever)
        dst.stream_e2_sum.copy_(src.stream_e2_sum)
        dst.cycle_seen = src.cycle_seen
        dst.total_seen = src.total_seen
        dst._cycle_touched_cols = [set(s) for s in src._cycle_touched_cols]
        dst.n_clipped_steps = src.n_clipped_steps
        if after_sleep:
            dst._cycle_start_down_cpu = src._cycle_start_down_cpu.copy()
            dst.bases_in = [b.clone() for b in src.bases_in]
            dst.bases_dn = [b.clone() for b in src.bases_dn]
        dst.med_bg.copy_(src.med_bg)
        dst.mem_shield.copy_(src.mem_shield)
        dst.mem_e2.copy_(src.mem_e2)
        dst.delta_load.copy_(src.delta_load)
        dst.bg_e2.copy_(src.bg_e2)
        dst.hub_shield.copy_(src.hub_shield)

    @_atomic_update("wake")
    def wake_learn(
        self,
        items: Sequence[dict[str, Any]] | dict[str, Any],
        zero_buffer: Optional[bool] = None,
        record_rem_questions: bool = True,
        repo_api_prompts: Optional[dict[str, str]] = None,
    ) -> dict[str, Any]:
        """
        Online sparse Wake learning on one or more `{"q": str, "a": str}` items.
        When `zero_buffer=True`, uses single-pass Dual-Token Wake Capture with literal
        `stored_prompt_bytes == 0` (zero prompts stored anywhere on controller!).
        """
        if not self._calibrated:
            raise RuntimeError("Call calibrate_background() before wake_learn()")
        batch = [items] if isinstance(items, dict) else list(items)
        use_zb = self.cfg.zero_buffer_wake if zero_buffer is None else bool(zero_buffer)
        self._active_zero_buffer_cycle = use_zb
        if use_zb:
            if repo_api_prompts:
                raise ValueError("repo_api_prompts requires a prompted Wake cycle")
            self._clear_prompt_stores()

        if repo_api_prompts:
            self._cycle_repo_api_prompts.update(repo_api_prompts)

        losses_b: list[float] = []
        losses_a: list[float] = []
        q_losses_b: list[float] = []
        q_losses_a: list[float] = []
        total_claimed = 0

        for item in batch:
            q_txt = str(item["q"])
            a_txt = str(item["a"])
            p_txt = wsv2.make_qa_prompt(self.tok, q_txt)
            inp, ans_lbl, p_len = _answer_pair(self.tok, p_txt, a_txt, self.device)
            if use_zb:
                q_start = min(int(self._span_info["prefix_len"]), p_len)
                q_end = max(q_start, p_len - int(self._span_info["suffix_len"]))
                q_lbl = torch.full_like(inp, -100)
                q_lbl[:, max(1, q_start):q_end] = inp[:, max(1, q_start):q_end]
                p_start = min(q_start, max(0, inp.shape[1] - 2))
                st = self._zb_ctrl.learn_example_dual(
                    inp, ans_lbl, q_labels=q_lbl, prompt_start=p_start, prompt_text=None
                )
                lb = float(st.get("loss_before", float("nan")))
                la = float(st.get("loss_after", float("nan")))
                qlb = float(st.get("q_loss_before", 0.0))
                qla = float(st.get("q_loss_after", 0.0))
                if not all(math.isfinite(v) for v in (lb, la, qlb, qla)):
                    raise FloatingPointError("Nonfinite Wake loss in zero-buffer update")
                q_losses_b.append(qlb)
                q_losses_a.append(qla)
            else:
                p_start = min(self._prompt_prefix, max(0, inp.shape[1] - 2))
                st = self._ortho_ctrl.learn_example(inp, ans_lbl, prompt_start=p_start, prompt_text=p_txt)
                lb = float(st.get("loss_before", float("nan")))
                la = float(st.get("loss_after", float("nan")))
                if not (math.isfinite(lb) and math.isfinite(la)):
                    raise FloatingPointError("Nonfinite Wake loss in prompted update")
                if record_rem_questions and q_txt not in self._unlabeled_rem_questions:
                    self._unlabeled_rem_questions.append(q_txt)
            losses_b.append(lb)
            losses_a.append(la)
            total_claimed += int(st.get("n_claimed", 0))
            self.wake_examples_total += 1

        if self.cfg.fp64_finiteness_guard:
            active = self._zb_ctrl if use_zb else self._ortho_ctrl
            for mod, cols in zip(self.down_mods, active._cycle_touched_cols):
                if cols and not torch.isfinite(mod.weight[:, sorted(cols)]).all().item():
                    raise FloatingPointError("Nonfinite updated Wake column")
        self._sync_ctrl_from_primary("zb" if use_zb else "ortho", after_sleep=False)
        pinfo = self.verify_parameter_count()
        unshielded = max(1, int((~self._ortho_ctrl.hub_shield).sum().item()))
        u_cyc = int((self._ortho_ctrl.usage_count > 0).sum().item())

        return {
            "n_examples": len(batch),
            "zero_buffer": use_zb,
            "mean_loss_before": round(float(np.mean(losses_b)), 4) if losses_b else 0.0,
            "mean_loss_after": round(float(np.mean(losses_a)), 4) if losses_a else 0.0,
            "mean_q_loss_before": round(float(np.mean(q_losses_b)), 4) if q_losses_b else 0.0,
            "mean_q_loss_after": round(float(np.mean(q_losses_a)), 4) if q_losses_a else 0.0,
            "total_claimed_slots": total_claimed,
            "unique_cycle_slots": u_cyc,
            "cycle_fill_pct": round(100.0 * u_cyc / unshielded, 2),
            "stored_prompt_bytes": self.stored_prompt_bytes,
            "w_scale": round(self.w_scale, 4),
            "param_delta": pinfo["param_delta"],
        }

    def _run_ortho_adapter_sleep_on_pairs(
        self,
        dream_pairs: list[tuple[torch.Tensor, torch.Tensor]],
        seed: int,
        epochs: int,
        bsz_bg: int = 2,
    ) -> dict[str, Any]:
        """
        Shared Ortho Null-Space SVD+KL Sleep consolidation engine used by both
        `rem_sleep` and `schema_code_sleep`, guaranteeing immutable V_bg + progressive
        V_mem protection, exact coarsened KL anchoring, and 100% Wake slot wipe.
        """
        if not dream_pairs or epochs <= 0:
            raise ValueError("Consolidation requires training rows and positive epochs")
        ctrl = self._ortho_ctrl
        cycle_idx = len(self.sleep_history) + 1
        was_training = self.model.training
        rng = random.Random(seed + 1000 * cycle_idx)
        b_dtype = osw._resolve_basis_dtype(self.cfg.basis_dtype, self.device)

        # 1. Extract SVD seeds from sparse Wake delta and revert down_proj to cycle-start
        svd_inits: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        with torch.no_grad():
            for li, layer in enumerate(self.layers):
                _, _, down_m = wsv2.get_mlp_projections(layer)
                touched = sorted(ctrl._cycle_touched_cols[li])
                if touched:
                    cols_t = torch.tensor(touched, dtype=torch.long)
                    cols_dev = cols_t.to(self.device)
                    w_cur = down_m.weight[:, cols_dev].float()
                    w_prev = ctrl._cycle_start_down_cpu[li][:, cols_t].to(device=self.device, dtype=torch.float32)
                    delta_cols = (w_cur - w_prev).contiguous()
                    if float(delta_cols.pow(2).sum().item()) > 1e-12:
                        r_eff = min(self.cfg.sleep_rank, delta_cols.shape[0], delta_cols.shape[1])
                        if r_eff > 0:
                            U, S, Vh = torch.linalg.svd(delta_cols, full_matrices=False)
                            s_sqrt = S[:r_eff].clamp(min=0.0).sqrt()
                            init_B = U[:, :r_eff] * s_sqrt.unsqueeze(0)
                            init_A = torch.zeros((r_eff, ctrl.d_ff), device=self.device, dtype=torch.float32)
                            init_A[:, cols_dev] = s_sqrt.unsqueeze(1) * Vh[:r_eff, :]
                            svd_inits[li] = (init_B, init_A)
            for down_m, w0_c in zip(ctrl.down_mods, ctrl._cycle_start_down_cpu):
                down_m.weight.copy_(w0_c)

        # 2. Wrap MLP projections in _OrthoLowRankLinearAdapter with P_perp
        for p in self.model.parameters():
            p.requires_grad_(False)

        wrapped: list[tuple[nn.Module, str, osw._OrthoLowRankLinearAdapter, int, str]] = []
        trainable_params: list[nn.Parameter] = []
        dream_loss_first: Optional[float] = None
        dream_loss_last = 0.0
        kl_loss_last = 0.0
        n_opt_steps = 0
        bg_num_sq, bg_den_sq = 0.0, 0.0
        mem_num_sq, mem_den_sq = 0.0, 0.0

        torch.manual_seed(seed + 1000 * cycle_idx)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed + 1000 * cycle_idx)

        try:
            with torch.no_grad():
                for li, layer in enumerate(self.layers):
                    mlp = getattr(layer, "mlp", None) or getattr(layer, "feed_forward", None)
                    gate_m, up_m, down_m = wsv2.get_mlp_projections(layer)
                    init_B, init_A = svd_inits.get(li, (None, None))
                    v_in_rt, w_in_rt = ctrl.bases_in[li].to_runtime_tensors(self.device, b_dtype)
                    v_dn_rt, w_dn_rt = ctrl.bases_dn[li].to_runtime_tensors(self.device, b_dtype)
                    init_a_sc = ctrl.eff_init_a_scale

                    down_attr = "down_proj" if hasattr(mlp, "down_proj") else "w2"
                    down_ad = osw._OrthoLowRankLinearAdapter(
                        down_m, self.cfg.sleep_rank, V_prot=v_dn_rt, w_prot=w_dn_rt,
                        init_B=init_B, init_A=init_A, init_a_scale=1.0,
                    )
                    setattr(mlp, down_attr, down_ad)
                    wrapped.append((mlp, down_attr, down_ad, li, "down"))
                    trainable_params.extend([down_ad.lora_A, down_ad.lora_B])

                    if gate_m is not None:
                        gate_attr = "gate_proj" if hasattr(mlp, "gate_proj") else "w1"
                        gate_ad = osw._OrthoLowRankLinearAdapter(
                            gate_m, self.cfg.sleep_rank, V_prot=v_in_rt, w_prot=w_in_rt,
                            init_a_scale=init_a_sc,
                        )
                        setattr(mlp, gate_attr, gate_ad)
                        wrapped.append((mlp, gate_attr, gate_ad, li, "in"))
                        trainable_params.extend([gate_ad.lora_A, gate_ad.lora_B])

                    if up_m is not None:
                        up_attr = "up_proj" if hasattr(mlp, "up_proj") else "w3"
                        up_ad = osw._OrthoLowRankLinearAdapter(
                            up_m, self.cfg.sleep_rank, V_prot=v_in_rt, w_prot=w_in_rt,
                            init_a_scale=init_a_sc,
                        )
                        setattr(mlp, up_attr, up_ad)
                        wrapped.append((mlp, up_attr, up_ad, li, "in"))
                        trainable_params.extend([up_ad.lora_A, up_ad.lora_B])

            svd_inits.clear()
            domains = [anchors for anchors in (self._kl_anchors_ortho, self._chat_kl_anchors) if anchors]
            all_anchors = [anchors[i % len(anchors)] for i in range(max(map(len, domains), default=0))
                           for anchors in domains]
            if trainable_params and dream_pairs and epochs > 0:
                opt = torch.optim.AdamW(trainable_params, lr=self.eff_sleep_lr, weight_decay=0.0)
                self.model.train()
                anchor_idx = 0
                for _ep in range(epochs):
                    rng.shuffle(dream_pairs)
                    for start in range(0, len(dream_pairs), self.cfg.sleep_bsz):
                        batch = dream_pairs[start : start + self.cfg.sleep_bsz]
                        opt.zero_grad(set_to_none=True)
                        b_loss = 0.0
                        for inp_c, lbl_c in batch:
                            loss_d = self.model(
                                input_ids=inp_c.to(self.device),
                                labels=lbl_c.to(self.device),
                                use_cache=False,
                            ).loss
                            lv = float(loss_d.item())
                            if not math.isfinite(lv):
                                raise FloatingPointError("Nonfinite dream loss during unified Sleep")
                            (loss_d / float(len(batch))).backward()
                            b_loss += lv
                        avg_d = b_loss / float(len(batch))
                        if dream_loss_first is None:
                            dream_loss_first = avg_d
                        dream_loss_last = avg_d

                        if all_anchors and self.cfg.lambda_kl > 0.0:
                            anc = all_anchors[anchor_idx % len(all_anchors)]
                            anchor_idx += 1
                            kl_t, _ = osw._eval_anchor_kl(self.model, anc, device=self.device)
                            kl_v = float(kl_t.item())
                            if not math.isfinite(kl_v):
                                raise FloatingPointError("Nonfinite coarsened anchor KL")
                            kl_loss_last = kl_v
                            (float(self.cfg.lambda_kl) * kl_t).backward()

                        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0, error_if_nonfinite=True)
                        opt.step()
                        n_opt_steps += 1
                opt.zero_grad(set_to_none=True)
                del opt

            # 3. Projected in-place merge with FP64 finiteness guard.
            # Note: `_OrthoLowRankLinearAdapter` filters `init_A` at initialization and again
            # via `projected_A()` during forward/merge, so protected SVD seed components start
            # attenuated by the squared residual factor. Per-projection RMS diagnostics share
            # the exact `delta_sq > 1e-18` cutoff used in `ortho_sleep_wonm.py`.
            with torch.no_grad():
                for _mlp, _attr, ad, li, kind in wrapped:
                    a_eff = ad.projected_A()
                    if not (torch.isfinite(a_eff).all() and torch.isfinite(ad.lora_B).all()):
                        raise FloatingPointError("Nonfinite projected Sleep adapter before commit")
                    basis = ctrl.bases_dn[li] if kind == "down" else ctrl.bases_in[li]
                    r_bg = basis.R_bg.to(self.device)
                    r_mem = basis.R_mem.to(self.device)
                    delta_sq = 0.0
                    proj_bg_num_sq = 0.0
                    proj_mem_num_sq = 0.0
                    for w_blk, b_blk in zip(ad.base.weight.split(256), ad.lora_B.split(256)):
                        delta = b_blk @ a_eff
                        upd = (w_blk.float() + delta).to(w_blk.dtype)
                        if self.cfg.fp64_finiteness_guard and not bool(torch.isfinite(upd.to(torch.float64)).all().item()):
                            raise FloatingPointError("Nonfinite merged Sleep weight in FP64 guard")
                        w_blk.copy_(upd)
                        delta_sq += float(delta.square().sum().item())
                        if r_bg.numel():
                            proj_bg_num_sq += float((delta @ r_bg.T).square().sum().item())
                        if r_mem.numel():
                            proj_mem_num_sq += float((delta @ r_mem.T).square().sum().item())
                    d_in_f = float(max(1, a_eff.shape[1]))
                    if basis.R_bg.shape[0] > 0 and delta_sq > 1e-18:
                        bg_num_sq += proj_bg_num_sq
                        bg_den_sq += (delta_sq / d_in_f) * float(basis.R_bg.square().sum().item())
                    if basis.R_mem.shape[0] > 0 and delta_sq > 1e-18:
                        mem_num_sq += proj_mem_num_sq
                        mem_den_sq += (delta_sq / d_in_f) * float(basis.R_mem.square().sum().item())
        finally:
            for mlp, attr, ad, _li, _kind in wrapped:
                setattr(mlp, attr, ad.base)
            wrapped.clear()
            trainable_params.clear()
            ctrl.down_mods = [wsv2.get_down_proj(l) for l in self.layers]
            self.down_mods = ctrl.down_mods
            for p in self.model.parameters():
                p.requires_grad_(False)
                p.grad = None
            self.model.train(was_training)
            gc.collect()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        # 4. Progressive V_mem growth from consolidated dreams (never evicting immutable V_bg)
        if self.cfg.k_mem_per_cycle > 0 and dream_pairs:
            pad_id = getattr(self.tok, "pad_token_id", None)
            if pad_id is None:
                pad_id = getattr(self.tok, "eos_token_id", 0) or 0
            if isinstance(pad_id, (list, tuple)):
                pad_id = int(pad_id[0])
            dr_batches = zbuf._pad_dream_id_batches(dream_pairs, pad_id=int(pad_id), bsz=4)
            if dr_batches:
                dr_in, dr_dn = osw._collect_mlp_activation_svds(
                    self.model, dr_batches, k_out=self.cfg.k_mem_per_cycle, stream_device=torch.device("cpu")
                )
                for li in range(self.n_layers):
                    ctrl.bases_in[li].append_cycle_memory(dr_in[li][2], dr_in[li][1], mem_basis_weight=self.cfg.mem_basis_weight)
                    ctrl.bases_dn[li].append_cycle_memory(dr_dn[li][2], dr_dn[li][1], mem_basis_weight=self.cfg.mem_basis_weight)

        # 5. Recalibrate bg_e2 and wipe 100% of Wake slots
        assert self._wt_bg_ids is not None
        new_bg = wsv2.measure_bg_energy(self.model, self._wt_bg_ids, bsz=bsz_bg)
        ctrl.set_background_energy(new_bg)
        ctrl.usage_count.zero_()
        ctrl.stream_e2_sum.zero_()
        ctrl.cycle_seen = 0
        ctrl._cycle_start_down_cpu = wsv2.snapshot_down_weights_cpu(ctrl.down_mods)
        ctrl._cycle_touched_cols = [set() for _ in range(self.n_layers)]
        ctrl._update_bounded_past_prompts(ctrl._cycle_prompts, rng)
        ctrl._cycle_prompts.clear()

        bg_ratio = math.sqrt(bg_num_sq / max(1e-18, bg_den_sq)) if bg_den_sq > 1e-18 else 0.0
        mem_ratio = math.sqrt(mem_num_sq / max(1e-18, mem_den_sq)) if mem_den_sq > 1e-18 else 0.0
        return {
            "n_dreams": len(dream_pairs),
            "n_opt_steps": n_opt_steps,
            "dream_loss_first": round(dream_loss_first, 4) if dream_loss_first is not None else 0.0,
            "dream_loss_last": round(dream_loss_last, 4),
            "kl_anchor_last": round(kl_loss_last, 5),
            "bg_proj_energy_ratio": round(bg_ratio, 6),
            "mem_proj_energy_ratio": round(mem_ratio, 6),
            "prot_rank_in": round(float(np.mean([b.V_prot.shape[0] for b in ctrl.bases_in])), 1),
            "prot_rank_down": round(float(np.mean([b.V_prot.shape[0] for b in ctrl.bases_dn])), 1),
        }

    def _build_rem_dream_pairs(
        self,
        probe_templates: Optional[Sequence[tuple[str, str]]] = None,
        synthesis_templates: Optional[dict[str, Sequence[str]]] = None,
    ) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], dict[str, Any]]:
        """Generate NREM + blind entropy-gated REM associative bridge dreams."""
        cur_p = list(dict.fromkeys(self._ortho_ctrl._cycle_prompts))
        past_p = list(dict.fromkeys(self._ortho_ctrl._past_prompts))
        nrem_prompts = cur_p + past_p
        nrem_ans = wsv2.batched_generate(self.model, self.tok, nrem_prompts, max_new_tokens=16, bsz=16) if nrem_prompts else []

        dream_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for p_str, ans in zip(nrem_prompts, nrem_ans):
            a_clean = ans.strip().split("\n")[0].strip()
            if not a_clean:
                continue
            inp_c, lbl_c, _ = _answer_pair(self.tok, p_str, a_clean)
            dream_pairs.append((inp_c, lbl_c))

        n_nrem = len(dream_pairs)
        probes = tuple(probe_templates) if probe_templates is not None else tuple(self.cfg.rem_probe_templates)
        if not probes:
            probes = (("default", "Which sovereign pact governs {b}?"),)
        synth_map = (
            {k: tuple(v) for k, v in synthesis_templates.items()}
            if synthesis_templates is not None
            else dict(self.cfg.rem_synthesis_templates)
        )

        c1_qs = list(self._unlabeled_rem_questions)
        n_rem_accepted = 0
        n_rem_rows = 0
        ents_accepted: list[float] = []
        if c1_qs and probes:
            probe_order = tuple(str(sid) for sid, _ in probes)
            if len(set(probe_order)) != len(probe_order):
                raise ValueError(f"Duplicate schema IDs in rem_probe_templates: {probe_order!r}")
            rem_max_toks = max(1, int(self.cfg.rem_max_new_tokens))
            h1_prompts = [wsv2.make_qa_prompt(self.tok, q) for q in c1_qs]
            h1_confs = rem2.generate_with_confidence(
                self.model, self.tok, h1_prompts, max_new_tokens=rem_max_toks, bsz=16
            )
            flat_h2_prompts: list[str] = []
            for h1 in h1_confs:
                b_hat = h1["text"] or "Unknown"
                for _sid, p_tmpl in probes:
                    flat_h2_prompts.append(wsv2.make_qa_prompt(self.tok, p_tmpl.format(b=b_hat)))
            flat_h2_confs = rem2.generate_with_confidence(
                self.model, self.tok, flat_h2_prompts, max_new_tokens=rem_max_toks, bsz=16
            )
            n_p = len(probes)
            for qi, (q1, h1) in enumerate(zip(c1_qs, h1_confs)):
                cands = [(probe_order[si], flat_h2_confs[qi * n_p + si]) for si in range(n_p)]
                routed = self.route_multi_schema_rem(
                    cands,
                    hop1_conf=h1,
                    min_logp=self.cfg.rem_min_logp,
                    min_margin=self.cfg.rem_min_margin,
                    max_entropy=self.cfg.rem_max_entropy,
                    min_hop1_margin=self.cfg.rem_min_hop1_margin,
                    tie_order=probe_order,
                    strict_finite=True,
                )
                if not routed["accepted"]:
                    continue
                best_sid = str(routed["winner_schema"])
                h2 = routed["winner_conf"]
                n_rem_accepted += 1
                ents_accepted.append(float(h2["mean_entropy"]))
                subj = _extract_subject_generic(q1)
                tmpls = synth_map.get(best_sid) or ("State the associated target linked to {a}.",)
                for rep_i in range(max(1, self.cfg.rem_repeats)):
                    q_rem = tmpls[rep_i % len(tmpls)].format(a=subj)
                    inp_r, lbl_r, _ = _answer_pair(self.tok, wsv2.make_qa_prompt(self.tok, q_rem), h2["text"])
                    dream_pairs.append((inp_r, lbl_r))
                    n_rem_rows += 1

        return dream_pairs, {
            "n_nrem_dreams": n_nrem,
            "n_rem_probed": len(c1_qs),
            "n_rem_accepted": n_rem_accepted,
            "n_rem_rows": n_rem_rows,
            "mean_accepted_entropy": round(float(np.mean(ents_accepted)), 4) if ents_accepted else 0.0,
        }

    def _build_schema_code_dream_pairs(
        self,
        repo_api_prompts: Optional[dict[str, str]] = None,
    ) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], dict[str, Any]]:
        """
        Recall each repo's API card greedily from Wake weights, synthesize generic
        code dreams (`GENERIC_SCHEMA_TEMPLATES`), and filter strictly via AST +
        recalled-API self-consistency & signature verification (`wonm_repo_sleep_v3_2`).
        """
        api_map = dict(self._cycle_repo_api_prompts)
        if repo_api_prompts:
            api_map.update(repo_api_prompts)
        templates = list(self.cfg.code_templates) if self.cfg.code_templates is not None else list(code32.GENERIC_SCHEMA_TEMPLATES[:4])

        # Start with NREM self-dreams from Wake prompts
        cur_p = list(dict.fromkeys(self._ortho_ctrl._cycle_prompts))
        nrem_ans = wsv2.batched_generate(self.model, self.tok, cur_p, max_new_tokens=32, bsz=16) if cur_p else []
        dream_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for p_str, ans in zip(cur_p, nrem_ans):
            a_clean = ans.strip()
            if not a_clean:
                continue
            inp_c, lbl_c, _ = _answer_pair(self.tok, p_str, a_clean)
            dream_pairs.append((inp_c, lbl_c))

        n_repos = len(api_map)
        n_ast_checked = 0
        n_ast_passed = 0
        n_empty_api = 0
        for repo_id, api_prompt in api_map.items():
            recalled_api = wsv2.batched_generate(
                self.model, self.tok, [api_prompt], max_new_tokens=self.cfg.code_max_api_tokens, bsz=1
            )[0]
            if not code32.extract_declared_symbols_from_recalled_api(recalled_api, repo_id)["all_symbols"]:
                n_empty_api += 1
                continue
            for tmpl in templates:
                user_task = tmpl.format(repo=repo_id)
                teacher_p = code32._make_teacher_schema_prompt(
                    self.tok, repo_id, user_task, recalled_api, "", ""
                )
                raw_code = wsv2.batched_generate(
                    self.model, self.tok, [teacher_p], max_new_tokens=self.cfg.code_max_dream_tokens, bsz=1
                )[0]
                code_str = code32.extract_python_code(raw_code)
                n_ast_checked += 1
                ok_sig, _ = code32.verify_signature_consistency(code_str, repo_id, recalled_api)
                if ok_sig:
                    n_ast_passed += 1
                    stu_p = wsv2.make_qa_prompt(self.tok, user_task)
                    built = code32.build_boundary_safe_pair(self.tok, stu_p, code_str)
                    if built is not None:
                        inp_c, lbl_c, _ = built
                        dream_pairs.append((inp_c, lbl_c))

        return dream_pairs, {
            "n_repos_probed": n_repos,
            "n_empty_recalled_api": n_empty_api,
            "n_ast_checked": n_ast_checked,
            "n_ast_passed": n_ast_passed,
        }

    @_atomic_update("sleep")
    def sleep_consolidate(
        self,
        mode: str = "ortho_sleep",
        seed: Optional[int] = None,
        bsz_bg: int = 2,
        rem_probe_templates: Optional[Sequence[tuple[str, str]]] = None,
        rem_synthesis_templates: Optional[dict[str, Sequence[str]]] = None,
        repo_api_prompts: Optional[dict[str, str]] = None,
    ) -> dict[str, Any]:
        """
        Execute atomic Sleep consolidation under one of the 4 unified WONM v2 modes:
          - `ortho_sleep`
          - `ortho_zerobuf`
          - `rem_sleep`
          - `schema_code_sleep`

        Enforces:
          1. Pre-Sleep exact weight + basis + controller snapshot.
          2. FP64 finiteness guard over all merged weights before commit finishes.
          3. Exact bitwise rollback of weights, bases, and controller state on ANY fault.
          4. Exact +0 parameter count invariance verification.
        """
        if not self._calibrated or self._wt_bg_ids is None:
            raise RuntimeError("Call calibrate_background() before sleep_consolidate()")
        if mode not in VALID_SLEEP_MODES:
            raise ValueError(f"Unknown sleep mode '{mode}'; expected one of {VALID_SLEEP_MODES}")

        t0 = time.time()
        eff_seed = self.cfg.seed if seed is None else int(seed)
        cycle_idx = len(self.sleep_history) + 1
        param_before = count_model_parameters(self.model)
        resolved_sleep_lr = float(self.eff_sleep_lr)

        mode_details: dict[str, Any] = {}
        if mode == "ortho_sleep":
            ev = self._ortho_ctrl.sleep_ortho_kl(
                self.tok,
                self._wt_bg_ids,
                self._kl_anchors_ortho,
                chat_kl_anchors=self._chat_kl_anchors,
                seed=eff_seed,
                bsz_bg=bsz_bg,
            )
            self._sync_ctrl_from_primary("ortho")
            core = {
                "n_dreams": int(ev["n_dreams"]),
                "n_opt_steps": int(ev["n_opt_steps"]),
                "dream_loss_first": float(ev["dream_loss_first"]),
                "dream_loss_last": float(ev["dream_loss_last"]),
                "kl_anchor_last": float(ev["kl_anchor_last"]),
                "bg_proj_energy_ratio": float(ev["bg_proj_energy_ratio"]),
                "mem_proj_energy_ratio": float(ev["mem_proj_energy_ratio"]),
                "prot_rank_in": float(ev["prot_rank_in"]),
                "prot_rank_down": float(ev["prot_rank_down"]),
            }
            mode_details = {"storage": ev.get("storage", {})}

        elif mode == "ortho_zerobuf":
            # Strict 0-byte replay buffer enforcement + native ZeroBuf resolved LR
            self._clear_prompt_stores()
            self._active_zero_buffer_cycle = True
            ev, _scored = self._zb_ctrl.sleep_zerobuf_contrastive(
                self.tok,
                self._span_info,
                self._wt_bg_ids,
                self._kl_anchors_tuple,
                seed=eff_seed,
                bsz_bg=bsz_bg,
            )
            if "eff_sleep_lr" in ev:
                resolved_sleep_lr = float(ev["eff_sleep_lr"])
            self._sync_ctrl_from_primary("zb")
            core = {
                "n_dreams": int(ev["n_dreams"]),
                "n_opt_steps": int(ev["n_opt_steps"]),
                "dream_loss_first": float(ev["dream_loss_first"]),
                "dream_loss_last": float(ev["dream_loss_last"]),
                "kl_anchor_last": float(ev["kl_anchor_last"]),
                "bg_proj_energy_ratio": float(ev["bg_proj_energy_ratio"]),
                "mem_proj_energy_ratio": float(ev["mem_proj_energy_ratio"]),
                "prot_rank_in": float(ev["prot_rank_in"]),
                "prot_rank_down": float(ev["prot_rank_down"]),
            }
            mode_details = {
                "n_unique_questions": int(ev["n_unique_questions"]),
                "n_kept_dreams": int(ev["n_kept_dreams"]),
                "sparse_delta_toggle_bytes": int(ev["sparse_delta_toggle_bytes"]),
                "n_truncated_at_qmark": int(ev.get("n_truncated_at_qmark", 0)),
                "n_filtered_non_ascii": int(ev.get("n_filtered_non_ascii", 0)),
                "n_filtered_rep_loop": int(ev.get("n_filtered_rep_loop", 0)),
            }
            if self.stored_prompt_bytes:
                raise RuntimeError("Zero-buffer Sleep retained prompt entries")

        elif mode == "rem_sleep":
            dream_pairs, rem_details = self._build_rem_dream_pairs(
                probe_templates=rem_probe_templates,
                synthesis_templates=rem_synthesis_templates,
            )
            core = self._run_ortho_adapter_sleep_on_pairs(
                dream_pairs, seed=eff_seed, epochs=self.cfg.sleep_epochs, bsz_bg=bsz_bg
            )
            self._sync_ctrl_from_primary("ortho")
            mode_details = rem_details

        else:  # schema_code_sleep
            dream_pairs, code_details = self._build_schema_code_dream_pairs(
                repo_api_prompts=repo_api_prompts
            )
            core = self._run_ortho_adapter_sleep_on_pairs(
                dream_pairs, seed=eff_seed, epochs=self.cfg.code_sleep_epochs, bsz_bg=bsz_bg
            )
            self._sync_ctrl_from_primary("ortho")
            mode_details = code_details

        self._cycle_repo_api_prompts.clear()
        if core["n_opt_steps"] == 0 and self._ortho_ctrl.total_seen:
            raise RuntimeError("Sleep produced no optimizer updates")
        # Atomic FP64 finiteness guard over merged MLP weights before finalizing
        if self.cfg.fp64_finiteness_guard:
            ok_fin, bad_names = verify_fp64_weights_finite(self.model, only_mlp=True)
            if not ok_fin:
                raise FloatingPointError(f"FP64 finiteness guard failed on {bad_names}")

        pinfo = self.verify_parameter_count()
        wake_slots_after = int((self._ortho_ctrl.usage_count > 0).sum().item())
        telemetry = {
            "cycle": cycle_idx,
            "mode": mode,
            "param_count_before": param_before,
            "param_count_after": pinfo["current_param_count"],
            "param_delta": pinfo["param_delta"],
            "fp64_finite_verified": self.cfg.fp64_finiteness_guard,
            "w_scale": round(self.w_scale, 4),
            "eff_sleep_lr": round(resolved_sleep_lr, 7),
            "optimizer_sleep_lr": resolved_sleep_lr,
            "stored_prompt_bytes": self.stored_prompt_bytes,
            "wake_slots_after_sleep": wake_slots_after,
            "basis_runtime_bytes": int(self._zb_ctrl.basis_runtime_bytes()),
            **core,
            "mode_details": mode_details,
            "sleep_sec": round(time.time() - t0, 2),
        }
        self.sleep_history.append(telemetry)
        # Delegates derive the next cycle's seed from their own event counts.
        # Record intervening modes there as well when a caller switches modes.
        for ctrl in (self._ortho_ctrl, self._zb_ctrl):
            if len(ctrl.sleep_events) < cycle_idx:
                ctrl.sleep_events.append({"cycle": cycle_idx, "kind": mode})
        return telemetry


# ---------------------------------------------------------------------------
# Fast CPU Self-Test (--self-test): All 4 Modes + Parameter Invariance + Rollback
# ---------------------------------------------------------------------------
def _make_cpu_test_model():
    vocab = 96

    class _StubTok:
        eos_token = "</s>"
        eos_token_id = 1
        bos_token_id = 2
        pad_token_id = 0
        padding_side = "right"
        chat_template = None

        def _enc(self, s: str) -> list[int]:
            out: list[int] = []
            i = 0
            while i < len(s) and len(out) < 256:
                if s[i : i + 4] == "</s>":
                    out.append(self.eos_token_id)
                    i += 4
                elif s[i] == "\n":
                    out.append(3)
                    i += 1
                else:
                    out.append(4 + (ord(s[i]) % (vocab - 6)))
                    i += 1
            return out or [4]

        def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
            return self._enc(s)

        def decode(self, ids, skip_special_tokens: bool = True) -> str:
            vals = ids.tolist() if isinstance(ids, torch.Tensor) else list(ids)
            out: list[str] = []
            for v in vals:
                iv = int(v)
                if skip_special_tokens and iv in (0, 1, 2):
                    continue
                out.append("\n" if iv == 3 else chr(97 + ((iv - 4) % 26)))
            return "".join(out)

        def __call__(self, text, return_tensors=None, padding=False, truncation=False, max_length=256, add_special_tokens=False):
            if isinstance(text, str):
                ids = self._enc(text)[:max_length]
                return {"input_ids": torch.tensor([ids], dtype=torch.long)} if return_tensors == "pt" else types.SimpleNamespace(input_ids=ids)
            seqs = [self._enc(t)[:max_length] for t in text]
            mlen = max(len(s) for s in seqs)
            pad_l = self.padding_side == "left"
            padded = [([0] * (mlen - len(s)) + s) if pad_l else (s + [0] * (mlen - len(s))) for s in seqs]
            mask = [([0] * (mlen - len(s)) + [1] * len(s)) if pad_l else ([1] * len(s) + [0] * (mlen - len(s))) for s in seqs]
            return {"input_ids": torch.tensor(padded, dtype=torch.long), "attention_mask": torch.tensor(mask, dtype=torch.long)}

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
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(vocab, d)
            self.model.layers = nn.ModuleList([_TinyLayer(d, d_ff) for _ in range(n_layers)])
            self.lm_head = nn.Linear(d, vocab, bias=False)

        def forward(self, input_ids, attention_mask=None, labels=None, use_cache=False):
            h = self.model.embed_tokens(input_ids)
            for layer in self.model.layers:
                h = layer(h)
            logits = self.lm_head(h)
            loss = None
            if labels is not None:
                loss = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1), ignore_index=-100)
            return types.SimpleNamespace(logits=logits, loss=loss)

        @torch.no_grad()
        def generate(self, input_ids, max_new_tokens=6, **_kw):
            cur = input_ids
            for _ in range(min(4, max_new_tokens)):
                nxt = self.forward(cur).logits[:, -1, :].argmax(dim=-1, keepdim=True)
                cur = torch.cat([cur, nxt], dim=1)
            return cur

    return _TinyLM().to(torch.bfloat16), _StubTok()


def self_test_unified_api() -> int:
    t0 = time.perf_counter()
    print("=== WONM v2 Unified Drop-In API Self-Test (`wonm_unified_v2.py`) ===")
    torch.manual_seed(42)
    model, tok = _make_cpu_test_model()
    base_snap = wsv2.snapshot_state(model)
    wt_bg = torch.randint(4, model.lm_head.out_features - 2, (4, 16))
    chat_bg = osw.build_disjoint_chat_bg_prompts(tok, exclude_questions=[], max_prompts=6)
    wake_items = [
        {"q": "Which city hosts Kestrel Bio?", "a": "Kyoto"},
        {"q": "Which pact governs Kyoto?", "a": "Cobalt"},
        {"q": "What is the API of sample_pkg?", "a": "sample_pkg.core.Runner"},
    ]

    cfg = WONMUnifiedConfig(
        top_k=9,
        steps_per_example=2,
        sleep_rank=4,
        sleep_epochs=1,
        code_sleep_epochs=1,
        sleep_bsz=2,
        sleep_lr=2e-4,
        lambda_kl=5.0,
        k_bg=6,
        k_mem_per_cycle=4,
        k_max=12,
        lambda_null=0.01,
        basis_dtype="fp32",
        n_dreams=6,
        dream_bsz=3,
        dream_max_q_tokens=6,
        dream_max_a_tokens=4,
        min_q_chars=1,
        min_surprise=-50.0,
        min_wake_logp=-50.0,
        code_max_api_tokens=8,
        code_max_dream_tokens=8,
    )

    # 1. Verify all 4 sleep modes + exact +0 parameter invariance + Weight-RMS scaling + immutable V_bg
    for idx_m, mode in enumerate(VALID_SLEEP_MODES, 1):
        wsv2.restore_state(model, base_snap)
        engine = WONMSleepEngine(model, tok, cfg)
        cal = engine.calibrate_background(wt_bg, chat_bg_prompts=chat_bg, kl_top_k=16)
        expected_lr = cfg.sleep_lr * math.sqrt(engine.w_scale)
        assert abs(engine.eff_sleep_lr - expected_lr) < 1e-8
        assert cal["param_delta"] == 0

        is_zb = mode == "ortho_zerobuf"
        wk = engine.wake_learn(
            wake_items,
            zero_buffer=is_zb,
            repo_api_prompts=({"sample_pkg": wsv2.make_qa_prompt(tok, wake_items[2]["q"])} if mode == "schema_code_sleep" else None),
        )
        assert wk["param_delta"] == 0
        if is_zb:
            assert wk["stored_prompt_bytes"] == 0

        sl = engine.sleep_consolidate(mode=mode)
        assert sl["mode"] == mode
        assert sl["param_delta"] == 0
        assert sl["param_count_before"] == sl["param_count_after"] == engine.base_param_count
        assert sl["fp64_finite_verified"] is True
        assert sl["wake_slots_after_sleep"] == 0
        assert sl["bg_proj_energy_ratio"] < 0.05, f"{mode}: bg_proj={sl['bg_proj_energy_ratio']}"
        if is_zb:
            assert sl["stored_prompt_bytes"] == 0
        # Verify immutable V_bg preserved identically
        for li, b in enumerate(engine._ortho_ctrl.bases_in):
            k0 = b.V_bg.shape[0]
            assert torch.equal(b.V_prot[:k0], b.V_bg), f"{mode} rotated V_bg at layer {li}"
        print(
            f"  [PASS {idx_m}/7] mode={mode:17s} | param_delta=+0 | bg_proj={sl['bg_proj_energy_ratio']:.5f} | "
            f"buf={sl['stored_prompt_bytes']}B | slots_after={sl['wake_slots_after_sleep']}"
        )

    # 2. Verify atomic bitwise rollback on mid-step optimizer failure
    wsv2.restore_state(model, base_snap)
    engine_f = WONMSleepEngine(model, tok, cfg)
    engine_f.calibrate_background(wt_bg, chat_bg_prompts=chat_bg, kl_top_k=16)
    engine_f.wake_learn(wake_items[:2], zero_buffer=False)
    pre_fault_snap = wsv2.snapshot_state(model)
    pre_vprot = [b.V_prot.clone() for b in engine_f._ortho_ctrl.bases_in]
    orig_step = torch.optim.AdamW.step

    def _boom(opt, *a, **kw):
        raise RuntimeError("injected unified Sleep fault")

    torch.optim.AdamW.step = _boom
    try:
        engine_f.sleep_consolidate(mode="ortho_sleep")
    except RuntimeError as exc:
        assert str(exc) == "injected unified Sleep fault"
    else:
        raise AssertionError("Expected injected fault")
    finally:
        torch.optim.AdamW.step = orig_step
    assert all(torch.equal(pre_fault_snap[k], t) for k, t in model.state_dict().items())
    assert all(torch.equal(pre_vprot[li], engine_f._ortho_ctrl.bases_in[li].V_prot) for li in range(len(pre_vprot)))
    assert engine_f.verify_parameter_count()["param_delta"] == 0
    assert len(engine_f.sleep_history) == 0
    print("  [PASS 5/7] Atomic bitwise rollback under optimizer fault verified (torch.equal=True)")

    # 3. Verify FP64 finiteness guard catches NaN corruption & restores bitwise identically
    orig_proj = osw._OrthoLowRankLinearAdapter.projected_A

    def _inject_nan(ad):
        out = orig_proj(ad).clone()
        out.fill_(float("nan"))
        return out

    osw._OrthoLowRankLinearAdapter.projected_A = _inject_nan
    try:
        engine_f.sleep_consolidate(mode="rem_sleep")
    except FloatingPointError:
        pass
    else:
        raise AssertionError("FP64 finiteness guard failed to catch NaN adapter")
    finally:
        osw._OrthoLowRankLinearAdapter.projected_A = orig_proj
    assert all(torch.equal(pre_fault_snap[k], t) for k, t in model.state_dict().items())
    assert engine_f.verify_parameter_count()["param_delta"] == 0
    print("  [PASS 6/7] FP64 finiteness guard + bitwise NaN rollback verified (torch.equal=True)")

    # 4. Verify Corollary 5.1 recursive depth-L ancestral gate + competitive multi-schema router
    h1_ok = {"text": "Kyoto", "mean_logp": -0.02, "min_margin": 6.0, "first_margin": 5.5, "mean_entropy": 0.05}
    h2_ok = {"text": "Cobalt", "mean_logp": -0.03, "min_margin": 6.2, "first_margin": 4.2, "mean_entropy": 0.06}
    h3_ok = {"text": "Shekel", "mean_logp": -0.04, "min_margin": 6.8, "first_margin": 6.8, "mean_entropy": 0.08}
    g_pass = WONMSleepEngine.gate_recursive_rem_chain([h1_ok, h2_ok, h3_ok], tau_ancestral_margin=3.0)
    assert g_pass["accepted"] is True and g_pass["depth"] == 3 and g_pass["rejection_reason"] is None
    h2_weak = dict(h2_ok, first_margin=1.5)
    g_fail = WONMSleepEngine.gate_recursive_rem_chain([h1_ok, h2_weak, h3_ok], tau_ancestral_margin=3.0)
    assert g_fail["accepted"] is False and g_fail["rejection_reason"] == "ancestral_first_margin" and g_fail["failed_hop_index"] == 1
    routed = WONMSleepEngine.route_multi_schema_rem(
        {
            "landmark": {"text": "Alloy", "mean_logp": -0.40, "min_margin": 1.0, "first_margin": 1.2, "mean_entropy": 1.20},
            "venture": {"text": "Lumen Array", "mean_logp": -0.05, "min_margin": 5.2, "first_margin": 5.8, "mean_entropy": 0.04},
        },
        hop1_conf=h1_ok,
        tie_order=DEFAULT_MULTI_SCHEMA_TIE_ORDER,
    )
    assert routed["accepted"] is True and routed["winner_schema"] == "venture" and routed["runner_up_schema"] == "landmark"
    print("  [PASS 7/7] Corollary 5.1 recursive depth-L gate + multi-schema blind REM router verified")

    print(f"=== SELF-TEST PASS in {time.perf_counter() - t0:.2f}s ===")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="WONM v2 Unified Drop-In Python API")
    ap.add_argument("--self-test", action="store_true", help="Run fast CPU 7/7 verification suite")
    args = ap.parse_args()
    if args.self_test:
        return self_test_unified_api()
    print(
        "Import `WONMSleepEngine` and `WONMUnifiedConfig` from `wonm_unified_v2`, "
        "or run `python3 wonm_unified_v2.py --self-test` to verify all 4 modes."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
