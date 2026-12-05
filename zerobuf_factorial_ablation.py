#!/usr/bin/env python3
"""
Controlled 2x2 Zero-Buffer Factorial Ablation Runner (WONM v2 — Wave 6).

Eliminates every confounder identified in earlier 0 B Zero-Buffer Sleep runs by
implementing an exact controlled 2x2 factorial crossing:

    Scoring axis    : naive (Wake log-prob ranking)  vs.  contrastive (Wake-minus-Base surprise ranking)
    Projection axis : unproj (unconstrained LoRA)    vs.  ortho (ridge null-space right-projection P_perp)

All four 0 B factorial arms (`naive_unproj`, `naive_ortho`, `contrastive_unproj`,
`contrastive_ortho`) are strictly matched on every Sleep cycle for:
  1. Identical candidate pool per matched state (SHA-256/BLAKE2b state-fingerprinted
     `CandidatePoolCache`; bit-for-bit identical pool across all 4 arms at Sleep 1
     and at any subsequent matched state).
  2. Identical generation budget (`n_dreams`, `pool_gamma`, `dream_temp`, `dream_top_p`,
     `rep_penalty`, `multi_starter`, `ascii_question_filter`, max token lengths, seed).
  3. Identical retained dream count (exact fixed `K_retain` rows per Sleep across all
     4 arms, with deterministic cycling padding logged via `n_unique_retained` and
     `n_padded_for_parity` if fewer than `K_retain` valid unique candidates exist).
  4. Identical effective learning rate AND adapter initialization scale across projected
     and unprojected arms (explicitly eliminating the `sqrt(w_scale) ~= 0.9518` ortho-only
     asymmetry in `ZeroBufSleepWONMController.eff_sleep_lr`).
  5. Identical optimizer step count (`n_opt_steps == sleep_epochs * ceil(K_retain / sleep_bsz)`).
  6. Strict `stored_prompt_bytes == 0` audit at every checkpoint, Sleep event, and endpoint
     (with optional separate `v1_hard_c1` wake-wall and `prompted_upper` oracle controls).

Imports hardened Wake/Sleep/Ortho primitives from `zerobuf_sleep_wonm.py`,
`ortho_sleep_wonm.py`, and `wonm_sleep_v2.py` without modifying them.
"""
from __future__ import annotations

import argparse
import copy as copy_mod
import gc
import hashlib
import json
import math
import os
import random
import sys
import tempfile
import time
import types
from copy import copy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from ortho_sleep_wonm import (  # noqa: E402
    LayerNullSpaceBasis,
    _OrthoLowRankLinearAdapter,
    _collect_mlp_activation_svds,
    _resolve_basis_dtype,
    build_disjoint_chat_bg_prompts,
    build_dual_domain_background_bases,
)
from wonm_sleep_v2 import (  # noqa: E402
    _LowRankLinearAdapter,
    cache_base_wt_logprobs,
    eval_qa_list,
    eval_sleep_checkpoint,
    get_down_proj,
    get_mlp_projections,
    load_causal_lm,
    load_stratified_mmlu,
    load_wt_chunks,
    make_qa_prompt,
    measure_bg_energy,
    prepare_tqa_split,
    restore_state,
    snapshot_down_weights_cpu,
    snapshot_state,
)
from zerobuf_sleep_wonm import (  # noqa: E402
    NativeColumnToggle,
    ZeroBufSleepConfig,
    ZeroBufSleepWONMController,
    _pad_dream_id_batches,
    atomic_json_dump,
    cache_topk_anchor_logprobs,
    check_answer_prefix,
    compute_dream_recovery_diagnostics,
    dream_questions_contrastive,
    encode_qa_pair_dual,
    inspect_qa_template_spans,
    publication_guard,
    recall_and_score_wake_surprise,
)


# ---------------------------------------------------------------------------
# Factorial Arm Registry & Configuration
# ---------------------------------------------------------------------------
FACTORIAL_ARMS: tuple[str, ...] = (
    "naive_unproj",
    "naive_ortho",
    "contrastive_unproj",
    "contrastive_ortho",
)

REFERENCE_ARMS: tuple[str, ...] = (
    "v1_hard_c1",
    "prompted_upper",
)

ALL_VALID_ARMS: tuple[str, ...] = FACTORIAL_ARMS + REFERENCE_ARMS

ARM_SPECS: dict[str, dict[str, Any]] = {
    "naive_unproj": {
        "family": "factorial_zerobuf",
        "scoring": "naive",
        "use_ortho": False,
        "base_mode": "sleep_naive_free",
        "zero_buffer": True,
    },
    "naive_ortho": {
        "family": "factorial_zerobuf",
        "scoring": "naive",
        "use_ortho": True,
        "base_mode": "sleep_naive_free",
        "zero_buffer": True,
    },
    "contrastive_unproj": {
        "family": "factorial_zerobuf",
        "scoring": "contrastive",
        "use_ortho": False,
        "base_mode": "sleep_zerobuf_contrastive",
        "zero_buffer": True,
    },
    "contrastive_ortho": {
        "family": "factorial_zerobuf",
        "scoring": "contrastive",
        "use_ortho": True,
        "base_mode": "sleep_ortho_zerobuf_contrastive",
        "zero_buffer": True,
    },
    "v1_hard_c1": {
        "family": "wake_wall",
        "scoring": "none",
        "use_ortho": False,
        "base_mode": "v1_hard_c1",
        "zero_buffer": True,
    },
    "prompted_upper": {
        "family": "prompted_oracle",
        "scoring": "prompted",
        "use_ortho": False,
        "base_mode": "sleep_prompted_upper",
        "zero_buffer": False,
    },
}


@dataclass
class ControlledFactorialZeroBufConfig(ZeroBufSleepConfig):
    """Configuration extending ZeroBufSleepConfig with strict 2x2 factorial parity controls."""

    arm_name: str = "contrastive_ortho"
    scoring_mode: str = "contrastive"  # "naive" | "contrastive" | "prompted" | "none"
    k_retain: int = 160
    pool_mode: str = "shared_contrastive"  # "shared_contrastive" | "shared_free" | "arm_specific"
    pool_gamma: float = 1.3
    match_lr_mode: str = "matched_scaled"  # "matched_scaled" | "matched_nominal"
    enforce_step_parity: bool = True

    def expected_opt_steps(self) -> int:
        if self.sleep_epochs <= 0 or self.k_retain <= 0:
            return 0
        return int(self.sleep_epochs) * int(math.ceil(float(self.k_retain) / max(1, int(self.sleep_bsz))))

    def resolved_pool_gamma(self) -> float:
        if self.pool_mode == "shared_contrastive":
            return float(self.pool_gamma)
        if self.pool_mode == "shared_free":
            return 0.0
        if self.pool_mode == "arm_specific":
            return float(self.pool_gamma) if self.scoring_mode == "contrastive" else 0.0
        raise ValueError(f"Unknown pool_mode '{self.pool_mode}'")


def resolve_factorial_arms(arms_arg: str) -> list[str]:
    raw = arms_arg.strip().lower()
    if raw in ("all", "default"):
        return list(ALL_VALID_ARMS)
    if raw in ("factorial", "factorial_only", "2x2"):
        return list(FACTORIAL_ARMS)
    if raw in ("factorial+wall", "2x2+wall"):
        return list(FACTORIAL_ARMS) + ["v1_hard_c1"]
    names = [x.strip() for x in arms_arg.split(",") if x.strip()]
    if not names:
        raise ValueError("At least one arm must be specified")
    seen: set[str] = set()
    out: list[str] = []
    for name in names:
        if name not in ARM_SPECS:
            raise ValueError(f"Unknown arm '{name}'; expected one of {ALL_VALID_ARMS}")
        if name in seen:
            raise ValueError(f"Duplicate arm '{name}'")
        seen.add(name)
        out.append(name)
    return out


# ---------------------------------------------------------------------------
# Deterministic State Fingerprinting & Shared Candidate Pool Cache
# ---------------------------------------------------------------------------
def _hash_tensor_bytes(hasher: "hashlib._Hash", t: torch.Tensor) -> None:
    arr = t.detach().to("cpu").contiguous().view(torch.uint8).numpy()
    hasher.update(str(tuple(t.shape)).encode("ascii"))
    hasher.update(str(t.dtype).encode("ascii"))
    hasher.update(arr.tobytes())


def compute_state_fingerprint(
    layers: list[nn.Module],
    cycle_idx: int,
    total_seen: int,
    cycle_touched_cols: list[set[int]],
    pool_cfg: dict[str, Any],
) -> str:
    """
    Compute a collision-resistant BLAKE2b-128 fingerprint of the exact pre-Sleep
    MLP state (gate, up, down weights + touched Wake columns) and candidate pool
    generation parameters. Two arms get the same fingerprint if and only if they
    enter Sleep `cycle_idx` from bit-for-bit identical MLP weights, touched slots,
    and candidate generation config.
    """
    h = hashlib.blake2b(digest_size=16)
    h.update(f"cycle={cycle_idx}|seen={total_seen}|".encode("ascii"))
    h.update(json.dumps(pool_cfg, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    for li, layer in enumerate(layers):
        gate_m, up_m, down_m = get_mlp_projections(layer)
        h.update(f"|L{li}:".encode("ascii"))
        if gate_m is not None:
            _hash_tensor_bytes(h, gate_m.weight)
        if up_m is not None:
            _hash_tensor_bytes(h, up_m.weight)
        _hash_tensor_bytes(h, down_m.weight)
        touched = sorted(cycle_touched_cols[li]) if li < len(cycle_touched_cols) else []
        h.update(f"|T={touched}".encode("ascii"))
    return h.hexdigest()


def _dream_q(d: dict[str, Any]) -> str:
    return str(d.get("q", d.get("question", "")))


def _dream_a(d: dict[str, Any]) -> str:
    return str(d.get("a", d.get("answer", "")))


def compute_pool_digest(scored_dreams: list[dict[str, Any]]) -> str:
    """Deterministic SHA-256 digest of a scored candidate pool."""
    h = hashlib.sha256()
    for idx, d in enumerate(scored_dreams):
        rec = (
            idx,
            _dream_q(d),
            _dream_a(d),
            round(float(d.get("mean_logp_wake", 0.0)), 6),
            round(float(d.get("mean_logp_base", 0.0)), 6),
            round(float(d.get("surprise", 0.0)), 6),
            int(d.get("p_len", 0)),
            int(d.get("stop_idx", 0)),
        )
        h.update(json.dumps(rec, separators=(",", ":")).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()[:24]


def compute_selection_digest(selected_dreams: list[dict[str, Any]]) -> str:
    """Deterministic SHA-256 digest of the ordered retained dream list."""
    h = hashlib.sha256()
    for idx, d in enumerate(selected_dreams):
        rec = (idx, _dream_q(d), _dream_a(d))
        h.update(json.dumps(rec, separators=(",", ":")).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()[:24]


class CandidatePoolCache:
    """
    In-memory cache sharing generated & scored 0 B candidate dream pools across
    factorial arms that enter Sleep `cycle_idx` from the exact same model state
    and generation config (zero stored user prompts — stores ONLY self-dreamed
    candidates scoped to a single factorial benchmark run).
    """

    def __init__(self) -> None:
        self._entries: dict[str, dict[str, Any]] = {}
        self.hits: int = 0
        self.misses: int = 0

    def get(self, state_fingerprint: str) -> Optional[dict[str, Any]]:
        entry = self._entries.get(state_fingerprint)
        if entry is None:
            return None
        self.hits += 1
        return {
            "unique_qs": list(entry["unique_qs"]),
            "q_diag": copy_mod.deepcopy(entry["q_diag"]),
            "scored_dreams": copy_mod.deepcopy(entry["scored_dreams"]),
            "pool_digest": str(entry["pool_digest"]),
            "origin_arm": str(entry["origin_arm"]),
        }

    def put(
        self,
        state_fingerprint: str,
        unique_qs: list[str],
        q_diag: dict[str, Any],
        scored_dreams: list[dict[str, Any]],
        origin_arm: str,
    ) -> str:
        pool_digest = compute_pool_digest(scored_dreams)
        self.misses += 1
        self._entries[state_fingerprint] = {
            "unique_qs": list(unique_qs),
            "q_diag": copy_mod.deepcopy(q_diag),
            "scored_dreams": copy_mod.deepcopy(scored_dreams),
            "pool_digest": pool_digest,
            "origin_arm": origin_arm,
        }
        return pool_digest


# ---------------------------------------------------------------------------
# Exact Fixed-K_retain Scoring Selector (Naive vs. Contrastive)
# ---------------------------------------------------------------------------
def _is_valid_scored_dream(d: dict[str, Any]) -> bool:
    full_ids = d.get("full_ids")
    if not isinstance(full_ids, (list, tuple)) or len(full_ids) < 2:
        return False
    p_len = int(d.get("p_len", -1))
    stop_idx = int(d.get("stop_idx", -1))
    if p_len < 0 or stop_idx <= p_len or stop_idx > len(full_ids):
        return False
    lp_w = float(d.get("mean_logp_wake", float("nan")))
    surp = float(d.get("surprise", float("nan")))
    if not (math.isfinite(lp_w) and math.isfinite(surp)):
        return False
    return True


def select_retained_dreams(
    scored_dreams: list[dict[str, Any]],
    scoring_mode: str,
    k_retain: int,
    min_wake_logp: float = -1.2,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Deterministically select EXACTLY `k_retain` dream rows from `scored_dreams`
    under the requested scoring axis:
      - `naive`: ranks strictly by Wake self-confidence `mean_logp_wake` descending
        (100% invariant to `mean_logp_base` and `surprise`).
      - `contrastive`: prefers plausible Wake generations (`mean_logp_wake >= min_wake_logp`)
        ranked by Wake-minus-Base contrastive `surprise` descending, then fills any
        deficit from remaining candidates ranked by `surprise` descending.

    If `0 < len(valid) < k_retain`, deterministically cycles the ranked list to
    guarantee exact `k_retain` rows (and therefore exact optimizer step parity),
    explicitly logging `n_unique_retained` and `n_padded_for_parity`.
    """
    if scoring_mode not in ("naive", "contrastive"):
        raise ValueError(f"scoring_mode must be 'naive' or 'contrastive', got '{scoring_mode}'")
    if k_retain <= 0:
        raise ValueError(f"k_retain must be > 0, got {k_retain}")

    valid = [d for d in scored_dreams if _is_valid_scored_dream(d)]
    n_valid = len(valid)

    if scoring_mode == "naive":
        ranked = sorted(
            valid,
            key=lambda d: (
                float(d["mean_logp_wake"]),
                _dream_q(d),
                _dream_a(d),
            ),
            reverse=True,
        )
        n_primary = n_valid
    else:
        primary = [d for d in valid if float(d["mean_logp_wake"]) >= float(min_wake_logp)]
        overflow = [d for d in valid if float(d["mean_logp_wake"]) < float(min_wake_logp)]
        key_fn = lambda d: (
            float(d["surprise"]),
            float(d["mean_logp_wake"]),
            _dream_q(d),
            _dream_a(d),
        )
        primary.sort(key=key_fn, reverse=True)
        overflow.sort(key=key_fn, reverse=True)
        ranked = primary + overflow
        n_primary = len(primary)

    if n_valid == 0:
        selected: list[dict[str, Any]] = []
        n_unique_retained = 0
        n_padded_for_parity = 0
    elif n_valid >= k_retain:
        selected = [copy_mod.deepcopy(d) for d in ranked[:k_retain]]
        n_unique_retained = k_retain
        n_padded_for_parity = 0
    else:
        selected = [copy_mod.deepcopy(ranked[i % n_valid]) for i in range(k_retain)]
        n_unique_retained = n_valid
        n_padded_for_parity = k_retain - n_valid

    sel_stats: dict[str, Any] = {
        "scoring_mode": scoring_mode,
        "k_retain_target": int(k_retain),
        "n_valid_pool": n_valid,
        "n_primary_tier": n_primary,
        "n_selected": len(selected),
        "n_unique_retained": n_unique_retained,
        "n_padded_for_parity": n_padded_for_parity,
        "selection_digest": compute_selection_digest(selected),
        "mean_surprise_pool": round(float(np.mean([float(d["surprise"]) for d in valid])), 4) if valid else 0.0,
        "mean_surprise_kept": round(float(np.mean([float(d["surprise"]) for d in selected])), 4) if selected else 0.0,
        "mean_wake_logp_pool": round(float(np.mean([float(d["mean_logp_wake"]) for d in valid])), 4) if valid else 0.0,
        "mean_wake_logp_kept": round(float(np.mean([float(d["mean_logp_wake"]) for d in selected])), 4) if selected else 0.0,
        "min_surprise_kept": round(float(min(float(d["surprise"]) for d in selected)), 4) if selected else 0.0,
        "min_wake_logp_kept": round(float(min(float(d["mean_logp_wake"]) for d in selected)), 4) if selected else 0.0,
        "selected_qa_keys": [f"{_dream_q(d)} ||| {_dream_a(d)}" for d in selected[:n_unique_retained]],
    }
    return selected, sel_stats


def compute_kept_recovery_diagnostics(
    scored_dreams: list[dict[str, Any]],
    kept_dreams: list[dict[str, Any]],
    true_questions: list[str],
) -> dict[str, Any]:
    """
    Read-only post-hoc paper telemetry measuring lexical recovery (Jaccard >= 0.40)
    on BOTH the full candidate pool and the EXACT retained `kept_dreams` subset.
    NEVER used during Wake or Sleep!
    """
    base_diag = compute_dream_recovery_diagnostics(
        scored_dreams, true_questions, min_surprise=-1e9, min_wake_logp=-1e9
    )
    kept_diag = compute_dream_recovery_diagnostics(
        kept_dreams, true_questions, min_surprise=-1e9, min_wake_logp=-1e9
    )
    return {
        "all_pct_jaccard_ge_040": base_diag["all_pct_jaccard_ge_040"],
        "all_mean_best_jaccard": base_diag["all_mean_best_jaccard"],
        "kept_pct_jaccard_ge_040": kept_diag["all_pct_jaccard_ge_040"],
        "kept_mean_best_jaccard": kept_diag["all_mean_best_jaccard"],
        "true_coverage_all_ge_040": base_diag["true_coverage_ge_040"],
        "true_coverage_kept_ge_040": kept_diag["true_coverage_ge_040"],
        "n_pool": len(scored_dreams),
        "n_kept": len(kept_dreams),
    }


# ---------------------------------------------------------------------------
# Controlled 2x2 Factorial Zero-Buffer Sleep Controller
# ---------------------------------------------------------------------------
class ControlledFactorialZeroBufController(ZeroBufSleepWONMController):
    """
    Subclass of `ZeroBufSleepWONMController` enforcing strict 2x2 factorial parity:
      - Exact matched `eff_sleep_lr` AND `init_a_scale` across unprojected and ortho arms.
      - Exact matched candidate pool per matched pre-Sleep state via `CandidatePoolCache`.
      - Exact fixed `K_retain` dream selection (`naive` vs. `contrastive`).
      - Exact fixed optimizer step count (`expected_opt_steps`) across all 4 zero-buffer arms.
      - Strict literal `stored_prompt_bytes == 0` check on every Sleep event.
    """

    def __init__(self, model: nn.Module, cfg: ControlledFactorialZeroBufConfig):
        super().__init__(model, cfg)
        self.fcfg: ControlledFactorialZeroBufConfig = cfg
        if cfg.match_lr_mode not in ("matched_scaled", "matched_nominal"):
            raise ValueError(f"Unknown match_lr_mode '{cfg.match_lr_mode}'")

    @property
    def lr_scale_factor(self) -> float:
        """Identical LR & adapter-init scale factor applied to BOTH unprojected and ortho arms."""
        if self.fcfg.match_lr_mode == "matched_scaled" and self.fcfg.scale_by_weight_rms:
            return math.sqrt(max(1e-8, float(self.w_scale)))
        return 1.0

    @property
    def eff_sleep_lr(self) -> float:
        """Exact matched effective Sleep LR across projected and unprojected arms."""
        return float(self.fcfg.sleep_lr) * self.lr_scale_factor

    @property
    def adapter_init_a_scale(self) -> float:
        """Exact matched gate/up adapter lora_A initialization scale across projected and unprojected arms."""
        return self.lr_scale_factor

    def sleep_controlled_factorial(
        self,
        tok,
        span_info: dict[str, Any],
        wt_bg_ids: torch.Tensor,
        kl_anchors: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]],
        seed: int = 42,
        bsz_bg: int = 2,
        pool_cache: Optional[CandidatePoolCache] = None,
    ) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
        """
        Execute one strictly controlled Sleep cycle.
        Returns `(sleep_event, scored_pool, kept_dreams)`.
        """
        prompted = self.fcfg.scoring_mode == "prompted"
        use_ortho = self.ortho_enabled
        eff_sleep_lr = self.eff_sleep_lr
        init_a_sc = self.adapter_init_a_scale
        expected_steps = self.fcfg.expected_opt_steps()

        if not prompted:
            if self.stored_prompt_bytes != 0 or self._cycle_prompts or self._past_prompts:
                raise RuntimeError("Zero-buffer invariant violated before Sleep!")
        if use_ortho and (not self.bases_in or not self.bases_dn):
            raise RuntimeError("Call set_null_bases() before ortho zero-buffer sleep!")
        if use_ortho:
            self.validate_null_bases(self.bases_in, self.bases_dn)

        t0 = time.time()
        cycle_idx = len(self.sleep_events) + 1
        was_training = self.model.training
        rng = random.Random(seed + 1000 * cycle_idx)
        b_dtype = _resolve_basis_dtype(self.fcfg.basis_dtype, self.device)
        rt_dtype_name = "float16" if b_dtype == torch.float16 else "float32"

        # 0. Compute exact pre-Sleep state fingerprint BEFORE reverting W_down
        pool_gamma = self.fcfg.resolved_pool_gamma() if not prompted else 0.0
        pool_seed = int(seed + 200 * cycle_idx)
        pool_cfg_dict = {
            "pool_mode": self.fcfg.pool_mode,
            "n_dreams": int(self.fcfg.n_dreams),
            "dream_bsz": int(self.fcfg.dream_bsz),
            "dream_max_q_tokens": int(self.fcfg.dream_max_q_tokens),
            "dream_max_a_tokens": int(self.fcfg.dream_max_a_tokens),
            "pool_gamma": round(float(pool_gamma), 6),
            "tau_plaus": round(float(self.fcfg.tau_plaus), 6),
            "dream_temp": round(float(self.fcfg.dream_temp), 6),
            "dream_top_p": round(float(self.fcfg.dream_top_p), 6),
            "rep_penalty": round(float(self.fcfg.rep_penalty), 6),
            "min_q_chars": int(self.fcfg.min_q_chars),
            "ascii_question_filter": bool(self.fcfg.ascii_question_filter),
            "multi_starter": bool(self.fcfg.multi_starter),
            "pool_seed": pool_seed,
        }
        state_fp = (
            compute_state_fingerprint(
                self.layers,
                cycle_idx=cycle_idx,
                total_seen=self.total_seen,
                cycle_touched_cols=self._cycle_touched_cols,
                pool_cfg=pool_cfg_dict,
            )
            if not prompted
            else f"prompted_c{cycle_idx}"
        )

        # 1. Extract sparse touched Delta_W_wake columns, economy SVD seed, backup Wake columns
        native_columns: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        svd_inits: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        svd_energies: list[float] = []
        n_touched_total = 0
        wake_backup: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

        with torch.no_grad():
            for li, layer in enumerate(self.layers):
                _, _, down_m = get_mlp_projections(layer)
                w0_cpu = self._cycle_start_down_cpu[li]
                touched = sorted(self._cycle_touched_cols[li])
                if touched:
                    n_touched_total += len(touched)
                    cols_t = torch.tensor(touched, dtype=torch.long)
                    cols_dev = cols_t.to(self.device)
                    current = down_m.weight[:, cols_dev]
                    wake_backup[li] = (cols_t, current.cpu())
                    w_cur = current.float()
                    w_prev = w0_cpu[:, cols_t].to(device=self.device, dtype=torch.float32)
                    delta_cols = (w_cur - w_prev).contiguous()
                    if not prompted:
                        native_columns[li] = (cols_dev, w0_cpu[:, cols_t].to(self.device), current)
                    if float(delta_cols.pow(2).sum().item()) > 1e-12:
                        r_eff = min(self.fcfg.sleep_rank, delta_cols.shape[0], delta_cols.shape[1])
                        if r_eff > 0:
                            U, S, Vh = torch.linalg.svd(delta_cols, full_matrices=False)
                            tot_e = float(S.pow(2).sum().item())
                            kept_e = float(S[:r_eff].pow(2).sum().item())
                            svd_energies.append(kept_e / max(1e-12, tot_e))
                            s_sqrt = S[:r_eff].clamp(min=0.0).sqrt()
                            init_B = U[:, :r_eff] * s_sqrt.unsqueeze(0)
                            init_A = torch.zeros((r_eff, self.d_ff), device=self.device, dtype=torch.float32)
                            init_A[:, cols_dev] = s_sqrt.unsqueeze(1) * Vh[:r_eff, :]
                            svd_inits[li] = (init_B, init_A)

        @torch.no_grad()
        def restore_wake() -> None:
            for li, (indices, values) in wake_backup.items():
                self.down_mods[li].weight.index_copy_(1, indices.to(self.device), values.to(self.device))

        # 2. Generate/Fetch Matched Candidate Pool and Select EXACT K_retain Rows
        t_dream0 = time.time()
        q_diag: dict[str, Any] = {"n_requested": 0, "n_unique_questions": 0}
        scored_dreams: list[dict[str, Any]] = []
        kept_dreams: list[dict[str, Any]] = []
        dream_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        sel_stats: dict[str, Any] = {}
        pool_cache_hit = False
        pool_origin_arm = self.fcfg.arm_name
        pool_digest = ""

        toggle = NativeColumnToggle(self.down_mods, native_columns)
        sparse_delta_toggle_bytes = toggle.nbytes
        storage_before = self.aux_state_bytes() + sparse_delta_toggle_bytes + sum(
            tensor.numel() * tensor.element_size()
            for pairs in (wake_backup, svd_inits)
            for pair in pairs.values()
            for tensor in pair
        )
        try:
            with torch.no_grad():
                for down, initial in zip(self.down_mods, self._cycle_start_down_cpu):
                    down.weight.copy_(initial)

            if prompted:
                current_p = list(dict.fromkeys(self._cycle_prompts))
                past_p = list(dict.fromkeys(self._past_prompts))
                if len(current_p) > self.fcfg.max_dreams_current:
                    current_p = rng.sample(current_p, self.fcfg.max_dreams_current)
                if len(past_p) > self.fcfg.max_dreams_past:
                    past_p = rng.sample(past_p, self.fcfg.max_dreams_past)
                prompts = current_p + past_p
                toggle.enabled = True
                restore_wake()
                try:
                    scored_dreams = recall_and_score_wake_surprise(
                        self.model,
                        tok,
                        toggle,
                        prompts,
                        max_a_tokens=self.fcfg.dream_max_a_tokens,
                        gen_bsz=4,
                        diagnostics=q_diag,
                        formatted_prompts=True,
                    )
                finally:
                    with torch.no_grad():
                        for down, initial in zip(self.down_mods, self._cycle_start_down_cpu):
                            down.weight.copy_(initial)
                kept_dreams = list(scored_dreams)
                q_diag.update(n_requested=len(prompts), n_unique_questions=len(set(prompts)))
                pool_digest = compute_pool_digest(scored_dreams)
                sel_stats = {
                    "scoring_mode": "prompted",
                    "k_retain_target": len(kept_dreams),
                    "n_valid_pool": len(scored_dreams),
                    "n_primary_tier": len(kept_dreams),
                    "n_selected": len(kept_dreams),
                    "n_unique_retained": len(kept_dreams),
                    "n_padded_for_parity": 0,
                    "selection_digest": compute_selection_digest(kept_dreams),
                    "mean_surprise_pool": round(float(np.mean([d["surprise"] for d in scored_dreams])), 4) if scored_dreams else 0.0,
                    "mean_surprise_kept": round(float(np.mean([d["surprise"] for d in kept_dreams])), 4) if kept_dreams else 0.0,
                    "mean_wake_logp_pool": round(float(np.mean([d["mean_logp_wake"] for d in scored_dreams])), 4) if scored_dreams else 0.0,
                    "mean_wake_logp_kept": round(float(np.mean([d["mean_logp_wake"] for d in kept_dreams])), 4) if kept_dreams else 0.0,
                    "min_surprise_kept": round(float(min(d["surprise"] for d in kept_dreams)), 4) if kept_dreams else 0.0,
                    "min_wake_logp_kept": round(float(min(d["mean_logp_wake"] for d in kept_dreams)), 4) if kept_dreams else 0.0,
                    "selected_qa_keys": [],
                }
            else:
                cached = pool_cache.get(state_fp) if pool_cache is not None else None
                if cached is not None:
                    q_diag = cached["q_diag"]
                    scored_dreams = cached["scored_dreams"]
                    pool_digest = cached["pool_digest"]
                    pool_origin_arm = cached["origin_arm"]
                    pool_cache_hit = True
                else:
                    unique_qs, q_diag = dream_questions_contrastive(
                        self.model,
                        tok,
                        toggle,
                        span_info=span_info,
                        n_dreams=self.fcfg.n_dreams,
                        bsz=self.fcfg.dream_bsz,
                        max_q_tokens=self.fcfg.dream_max_q_tokens,
                        gamma=pool_gamma,
                        tau_plaus=self.fcfg.tau_plaus,
                        temperature=self.fcfg.dream_temp,
                        top_p=self.fcfg.dream_top_p,
                        min_q_chars=self.fcfg.min_q_chars,
                        seed=pool_seed,
                        rep_penalty=self.fcfg.rep_penalty,
                        ascii_question_filter=self.fcfg.ascii_question_filter,
                        multi_starter=self.fcfg.multi_starter,
                        truncate_at_qmark=True,
                    )
                    scored_dreams = recall_and_score_wake_surprise(
                        self.model,
                        tok,
                        toggle,
                        unique_qs,
                        max_a_tokens=self.fcfg.dream_max_a_tokens,
                        gen_bsz=4,
                        score_bsz=4,
                        diagnostics=q_diag,
                    )
                    if pool_cache is not None:
                        pool_digest = pool_cache.put(
                            state_fp, unique_qs, q_diag, scored_dreams, origin_arm=self.fcfg.arm_name
                        )
                    else:
                        pool_digest = compute_pool_digest(scored_dreams)

                kept_dreams, sel_stats = select_retained_dreams(
                    scored_dreams,
                    scoring_mode=self.fcfg.scoring_mode,
                    k_retain=self.fcfg.k_retain,
                    min_wake_logp=self.fcfg.min_wake_logp,
                )

            for d in kept_dreams:
                inp_c = torch.tensor([d["full_ids"][: d["stop_idx"]]], dtype=torch.long)
                lbl_c = inp_c.clone()
                lbl_c[:, : d["p_len"]] = -100
                dream_pairs.append((inp_c, lbl_c))
            toggle.remove()
        except BaseException:
            restore_wake()
            raise
        finally:
            native_columns.clear()
        dream_sec = round(time.time() - t_dream0, 2)

        # 3. Install SVD-seeded FP32 low-rank adapters with IDENTICAL init_a_scale
        wrapped_records: list[tuple[nn.Module, str, nn.Module, int, str]] = []
        trainable_params: list[nn.Parameter] = []
        dream_loss_first: Optional[float] = None
        dream_loss_last = 0.0
        kl_loss_last = 0.0
        n_opt_steps = 0
        used_empty_kl_fallback = False
        vram_basis_bytes = 0
        bg_num_sq = 0.0
        bg_den_sq = 0.0
        mem_num_sq = 0.0
        mem_den_sq = 0.0

        try:
            for p in self.model.parameters():
                p.requires_grad_(False)
            torch.manual_seed(seed + 1000 * cycle_idx)
            if self.device.type == "cuda":
                torch.cuda.manual_seed_all(seed + 1000 * cycle_idx)
            with torch.no_grad():
                for li, layer in enumerate(self.layers):
                    mlp = getattr(layer, "mlp", None) or getattr(layer, "feed_forward", None)
                    gate_m, up_m, down_m = get_mlp_projections(layer)
                    init_B, init_A = svd_inits.get(li, (None, None))

                    if use_ortho:
                        v_in_rt, w_in_rt = self.bases_in[li].to_runtime_tensors(self.device, b_dtype)
                        v_dn_rt, w_dn_rt = self.bases_dn[li].to_runtime_tensors(self.device, b_dtype)
                        vram_basis_bytes += (
                            v_in_rt.numel() * v_in_rt.element_size()
                            + w_in_rt.numel() * w_in_rt.element_size()
                            + v_dn_rt.numel() * v_dn_rt.element_size()
                            + w_dn_rt.numel() * w_dn_rt.element_size()
                        )

                    down_attr = "down_proj" if hasattr(mlp, "down_proj") else "w2"
                    if use_ortho:
                        down_ad: nn.Module = _OrthoLowRankLinearAdapter(
                            down_m,
                            self.fcfg.sleep_rank,
                            V_prot=v_dn_rt,
                            w_prot=w_dn_rt,
                            init_B=init_B,
                            init_A=init_A,
                            init_a_scale=1.0,
                        )
                    else:
                        down_ad = _LowRankLinearAdapter(down_m, self.fcfg.sleep_rank, init_B=init_B, init_A=init_A)
                    setattr(mlp, down_attr, down_ad)
                    wrapped_records.append((mlp, down_attr, down_ad, li, "down"))
                    trainable_params.extend([down_ad.lora_A, down_ad.lora_B])

                    if gate_m is not None:
                        gate_attr = "gate_proj" if hasattr(mlp, "gate_proj") else "w1"
                        if use_ortho:
                            gate_ad: nn.Module = _OrthoLowRankLinearAdapter(
                                gate_m,
                                self.fcfg.sleep_rank,
                                V_prot=v_in_rt,
                                w_prot=w_in_rt,
                                init_a_scale=init_a_sc,
                            )
                        else:
                            gate_ad = _LowRankLinearAdapter(gate_m, self.fcfg.sleep_rank)
                            if init_a_sc != 1.0:
                                gate_ad.lora_A.data.mul_(float(init_a_sc))
                        setattr(mlp, gate_attr, gate_ad)
                        wrapped_records.append((mlp, gate_attr, gate_ad, li, "in"))
                        trainable_params.extend([gate_ad.lora_A, gate_ad.lora_B])

                    if up_m is not None:
                        up_attr = "up_proj" if hasattr(mlp, "up_proj") else "w3"
                        if use_ortho:
                            up_ad: nn.Module = _OrthoLowRankLinearAdapter(
                                up_m,
                                self.fcfg.sleep_rank,
                                V_prot=v_in_rt,
                                w_prot=w_in_rt,
                                init_a_scale=init_a_sc,
                            )
                        else:
                            up_ad = _LowRankLinearAdapter(up_m, self.fcfg.sleep_rank)
                            if init_a_sc != 1.0:
                                up_ad.lora_A.data.mul_(float(init_a_sc))
                        setattr(mlp, up_attr, up_ad)
                        wrapped_records.append((mlp, up_attr, up_ad, li, "in"))
                        trainable_params.extend([up_ad.lora_A, up_ad.lora_B])

            svd_inits.clear()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

            # 4. KL-Anchored Dream Self-Distillation with EXACT matched LR & step count
            if trainable_params and self.fcfg.sleep_epochs > 0:
                if self.fcfg.grad_ckpt_sleep:
                    if hasattr(self.model, "enable_input_require_grads"):
                        try:
                            self.model.enable_input_require_grads()
                        except Exception:
                            pass
                    if hasattr(self.model, "gradient_checkpointing_enable"):
                        try:
                            self.model.gradient_checkpointing_enable(
                                gradient_checkpointing_kwargs={"use_reentrant": False}
                            )
                        except Exception:
                            pass
                opt = torch.optim.AdamW(trainable_params, lr=eff_sleep_lr, weight_decay=0.0)
                self.model.train()
                anchor_idx = 0

                if dream_pairs:
                    for _ep in range(self.fcfg.sleep_epochs):
                        rng.shuffle(dream_pairs)
                        for start in range(0, len(dream_pairs), self.fcfg.sleep_bsz):
                            batch = dream_pairs[start : start + self.fcfg.sleep_bsz]
                            opt.zero_grad(set_to_none=True)
                            b_loss = 0.0
                            valid_b = 0
                            for inp_c, lbl_c in batch:
                                inp_d = inp_c.to(self.device)
                                lbl_d = lbl_c.to(self.device)
                                loss_d = self.model(input_ids=inp_d, labels=lbl_d, use_cache=False).loss
                                lv = float(loss_d.item())
                                if not math.isfinite(lv):
                                    raise FloatingPointError("Nonfinite dream loss")
                                (loss_d / float(len(batch))).backward()
                                b_loss += lv
                                valid_b += 1

                            if valid_b == 0:
                                continue
                            avg_d = b_loss / float(valid_b)
                            if dream_loss_first is None:
                                dream_loss_first = avg_d
                            dream_loss_last = avg_d

                            if kl_anchors and self.fcfg.lambda_kl > 0.0:
                                kl_loss_last = self._backprop_anchor(kl_anchors[anchor_idx % len(kl_anchors)])
                                anchor_idx += 1

                            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0, error_if_nonfinite=True)
                            opt.step()
                            n_opt_steps += 1
                elif kl_anchors and self.fcfg.lambda_kl > 0.0:
                    used_empty_kl_fallback = True
                    fallback_steps = expected_steps if (not prompted and self.fcfg.enforce_step_parity) else min(len(kl_anchors), 8)
                    for step_a in range(fallback_steps):
                        opt.zero_grad(set_to_none=True)
                        kl_loss_last = self._backprop_anchor(kl_anchors[step_a % len(kl_anchors)])
                        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0, error_if_nonfinite=True)
                        opt.step()
                        n_opt_steps += 1

                opt.zero_grad(set_to_none=True)
                del opt
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()

            if (not prompted) and self.fcfg.enforce_step_parity and self.fcfg.sleep_epochs > 0:
                if n_opt_steps != expected_steps:
                    raise RuntimeError(
                        f"Optimizer step parity violated for {self.fcfg.arm_name} C{cycle_idx}: "
                        f"got {n_opt_steps}, expected {expected_steps}"
                    )

            # 5. Row-blocked commit with rollback safety + ortho energy diagnostics
            originals: list[tuple[nn.Linear, torch.Tensor]] = []
            commit_started = False
            try:
                with torch.no_grad():
                    for _, _, ad, li, kind in wrapped_records:
                        a_eff = ad.projected_A() if isinstance(ad, _OrthoLowRankLinearAdapter) else ad.lora_A
                        if not (torch.isfinite(a_eff).all() and torch.isfinite(ad.lora_B).all()):
                            raise FloatingPointError("Nonfinite Sleep adapter before commit")
                        if kind == "in":
                            originals.append((ad.base, ad.base.weight.detach().to("cpu", copy=True)))
                        commit_started = True
                        basis = (self.bases_dn if kind == "down" else self.bases_in)[li] if use_ortho else None
                        rows_bg = basis.R_bg.to(self.device) if basis is not None else None
                        rows_mem = basis.R_mem.to(self.device) if basis is not None else None
                        delta_sq = 0.0
                        for w, factor in zip(ad.base.weight.split(256), ad.lora_B.split(256)):
                            delta = factor @ a_eff
                            updated = (w.float() + delta).to(w.dtype)
                            if not torch.isfinite(updated).all():
                                raise FloatingPointError("Nonfinite merged Sleep weights")
                            w.copy_(updated)
                            if basis is not None:
                                delta_sq += float(delta.square().sum().item())
                                if rows_bg.numel():
                                    bg_num_sq += float((delta @ rows_bg.T).square().sum().item())
                                if rows_mem.numel():
                                    mem_num_sq += float((delta @ rows_mem.T).square().sum().item())
                        if basis is not None:
                            bg_den_sq += delta_sq / a_eff.shape[1] * float(basis.R_bg.square().sum().item())
                            mem_den_sq += delta_sq / a_eff.shape[1] * float(basis.R_mem.square().sum().item())

                for mlp, attr, ad, _li, _kind in wrapped_records:
                    setattr(mlp, attr, ad.base)

                # 6. Progressive Zero-Buffer Memory Null-Space Growth (ONLY from self-dreamed rows!)
                next_bases_in, next_bases_dn = self.bases_in, self.bases_dn
                if use_ortho and self.fcfg.k_mem_per_cycle > 0 and dream_pairs:
                    pad_id = (
                        tok.pad_token_id
                        if getattr(tok, "pad_token_id", None) is not None
                        else (tok.eos_token_id if getattr(tok, "eos_token_id", None) is not None else 0)
                    )
                    if isinstance(pad_id, (list, tuple)):
                        pad_id = int(pad_id[0])
                    dream_batches = _pad_dream_id_batches(dream_pairs, pad_id=int(pad_id), bsz=4)
                    dr_in_res, dr_dn_res = _collect_mlp_activation_svds(
                        self.model, dream_batches, k_out=self.fcfg.k_mem_per_cycle, stream_device=torch.device("cpu")
                    )
                    next_bases_in = [copy(basis) for basis in self.bases_in]
                    next_bases_dn = [copy(basis) for basis in self.bases_dn]
                    for li in range(self.n_layers):
                        _vi, s_i, r_i, _, _ = dr_in_res[li]
                        _vd, s_d, r_d, _, _ = dr_dn_res[li]
                        next_bases_in[li].append_cycle_memory(r_i, s_i, mem_basis_weight=self.fcfg.mem_basis_weight)
                        next_bases_dn[li].append_cycle_memory(r_d, s_d, mem_basis_weight=self.fcfg.mem_basis_weight)

                # 7. Recalibrate bg_e2 and WIPE 100% of Wake slots
                new_bg = measure_bg_energy(self.model, wt_bg_ids, bsz=bsz_bg)
                next_cycle_down = snapshot_down_weights_cpu(self.down_mods)
                if not torch.isfinite(new_bg).all():
                    raise FloatingPointError("Nonfinite Sleep calibration")
                if use_ortho:
                    self.validate_null_bases(next_bases_in, next_bases_dn)

                with publication_guard(self):
                    self.bases_in, self.bases_dn = next_bases_in, next_bases_dn
                    self.set_background_energy(new_bg)
                    self.usage_count.zero_()
                    self.stream_e2_sum.zero_()
                    self.cycle_seen = 0
                    self._cycle_start_down_cpu = next_cycle_down
                    self._cycle_touched_cols = [set() for _ in range(self.n_layers)]
                    if prompted:
                        self._past_prompts.extend(self._cycle_prompts)
                        self._cycle_prompts.clear()
                    else:
                        if self.stored_prompt_bytes != 0:
                            raise RuntimeError("Zero-buffer invariant violated after Sleep!")

                    bg_ratio = math.sqrt(bg_num_sq / max(1e-18, bg_den_sq)) if bg_den_sq > 1e-18 else 0.0
                    mem_ratio = math.sqrt(mem_num_sq / max(1e-18, mem_den_sq)) if mem_den_sq > 1e-18 else 0.0
                    mean_rank_in = float(np.mean([b.V_prot.shape[0] for b in self.bases_in])) if use_ortho else 0.0
                    mean_rank_dn = float(np.mean([b.V_prot.shape[0] for b in self.bases_dn])) if use_ortho else 0.0

                    ev: dict[str, Any] = {
                        "cycle": cycle_idx,
                        "arm": self.fcfg.arm_name,
                        "scoring_mode": self.fcfg.scoring_mode,
                        "ortho_sleep": use_ortho,
                        "pool_mode": self.fcfg.pool_mode,
                        "pool_gamma": float(pool_gamma),
                        "pool_cache_hit": bool(pool_cache_hit),
                        "pool_origin_arm": pool_origin_arm,
                        "state_fingerprint": state_fp,
                        "candidate_pool_digest": pool_digest,
                        "selection_digest": sel_stats["selection_digest"],
                        "stored_prompt_bytes": self.stored_prompt_bytes,
                        "sparse_delta_toggle_bytes": sparse_delta_toggle_bytes,
                        "basis_bytes": self.basis_runtime_bytes() if use_ortho else 0,
                        "basis_master_fp32_bytes": self.basis_master_fp32_bytes() if use_ortho else 0,
                        "basis_runtime_bytes": self.basis_runtime_bytes() if use_ortho else 0,
                        "vram_basis_mb": round(vram_basis_bytes / (1024.0 * 1024.0), 2) if use_ortho else 0.0,
                        "basis_runtime_dtype": rt_dtype_name if use_ortho else "none",
                        "bg_ratio": round(bg_ratio, 6),
                        "mem_ratio": round(mem_ratio, 6),
                        "bg_proj_energy_ratio": round(bg_ratio, 6),
                        "mem_proj_energy_ratio": round(mem_ratio, 6),
                        "prot_rank_in": round(mean_rank_in, 1),
                        "prot_rank_down": round(mean_rank_dn, 1),
                        "total_aux_state_bytes": self.aux_state_bytes(),
                        "sleep_setup_aux_state_bytes": storage_before,
                        "n_dreams_requested": int(q_diag.get("n_requested", 0)),
                        "n_unique_questions": int(q_diag.get("n_unique_questions", 0)),
                        "n_scored_dreams": len(scored_dreams),
                        "k_retain_target": int(sel_stats["k_retain_target"]),
                        "n_kept_dreams": len(kept_dreams),
                        "n_unique_retained": int(sel_stats["n_unique_retained"]),
                        "n_padded_for_parity": int(sel_stats["n_padded_for_parity"]),
                        "n_primary_tier": int(sel_stats["n_primary_tier"]),
                        "n_dreams": len(dream_pairs),
                        "expected_opt_steps": int(expected_steps if not prompted else n_opt_steps),
                        "n_opt_steps": int(n_opt_steps),
                        "used_empty_kl_fallback": bool(used_empty_kl_fallback),
                        "match_lr_mode": self.fcfg.match_lr_mode,
                        "w_scale": float(self.w_scale),
                        "lr_scale_factor": float(self.lr_scale_factor),
                        "eff_sleep_lr": float(eff_sleep_lr),
                        "init_a_scale": float(init_a_sc),
                        "t_boundary": self.total_seen,
                        "alpha_q": float(self.fcfg.wake_prompt_loss_weight),
                        "q_wake_steps": int(self.fcfg.q_wake_steps),
                        "n_touched_cols": n_touched_total,
                        "mean_svd_energy_retained": round(float(np.mean(svd_energies)), 4) if svd_energies else 0.0,
                        "mean_surprise_all": sel_stats["mean_surprise_pool"],
                        "mean_surprise_kept": sel_stats["mean_surprise_kept"],
                        "mean_wake_logp_all": sel_stats["mean_wake_logp_pool"],
                        "mean_wake_logp_kept": sel_stats["mean_wake_logp_kept"],
                        "min_surprise_kept": sel_stats["min_surprise_kept"],
                        "min_wake_logp_kept": sel_stats["min_wake_logp_kept"],
                        "dream_loss_first": round(dream_loss_first, 4) if dream_loss_first is not None else 0.0,
                        "dream_loss_last": round(dream_loss_last, 4),
                        "kl_anchor_last": round(kl_loss_last, 5),
                        "dream_sec": dream_sec,
                        "sleep_sec": round(time.time() - t0, 2),
                    }
                    self.sleep_events.append(ev)
            except BaseException:
                with torch.no_grad():
                    for mod, saved in originals:
                        mod.weight.copy_(saved)
                    if commit_started:
                        for down, initial in zip(self.down_mods, self._cycle_start_down_cpu):
                            down.weight.copy_(initial)
                raise
            finally:
                originals.clear()
        except BaseException:
            restore_wake()
            raise
        finally:
            if self.fcfg.grad_ckpt_sleep:
                if hasattr(self.model, "gradient_checkpointing_disable"):
                    try:
                        self.model.gradient_checkpointing_disable()
                    except Exception:
                        pass
                if hasattr(self.model, "disable_input_require_grads"):
                    try:
                        self.model.disable_input_require_grads()
                    except Exception:
                        pass
            for mlp, attr, ad, _li, _kind in wrapped_records:
                setattr(mlp, attr, ad.base)
            wrapped_records.clear()
            trainable_params.clear()
            self.down_mods = [get_down_proj(l) for l in self.layers]
            for p in self.model.parameters():
                p.requires_grad_(False)
                p.grad = None
            self.model.train(was_training)
            gc.collect()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        return dict(ev), scored_dreams, kept_dreams


# ---------------------------------------------------------------------------
# Multi-Cycle Trajectory Runner
# ---------------------------------------------------------------------------
def run_factorial_arm_trajectory(
    model: nn.Module,
    tok,
    stream: list[dict[str, Any]],
    known_items: list[dict[str, Any]],
    mmlu_items: list[dict[str, Any]],
    init_bg_e2: torch.Tensor,
    wt_bg_ids: torch.Tensor,
    wt_val_ids: torch.Tensor,
    base_lp_cache: list[torch.Tensor],
    kl_anchors: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]],
    base_known_f1: float,
    cfg: ControlledFactorialZeroBufConfig,
    sleep_every: int,
    checkpoints: list[int],
    seed: int = 42,
    eval_bsz: int = 24,
    init_bases_in: Optional[list[LayerNullSpaceBasis]] = None,
    init_bases_dn: Optional[list[LayerNullSpaceBasis]] = None,
    pool_cache: Optional[CandidatePoolCache] = None,
    quiet: bool = False,
) -> dict[str, Any]:
    device = next(model.parameters()).device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    ctrl = ControlledFactorialZeroBufController(model, cfg)
    ctrl.set_background_energy(init_bg_e2)
    if ctrl.ortho_enabled:
        if init_bases_in is None or init_bases_dn is None:
            raise RuntimeError(f"Arm {cfg.arm_name} requires pre-calibrated immutable V_bg bases")
        ctrl.set_null_bases(init_bases_in, init_bases_dn)

    span_info = inspect_qa_template_spans(tok)
    unshielded_total = int((~ctrl.hub_shield).sum().item())
    spec = ARM_SPECS[cfg.arm_name]

    traj: dict[str, Any] = {
        "arm": cfg.arm_name,
        "family": spec["family"],
        "scoring_mode": cfg.scoring_mode,
        "ortho_sleep": ctrl.ortho_enabled,
        "zero_buffer": bool(spec["zero_buffer"]),
        "config": asdict(cfg),
        "stored_prompt_bytes": 0,
        "w_scale": float(ctrl.w_scale),
        "lr_scale_factor": float(ctrl.lr_scale_factor),
        "eff_sleep_lr": float(ctrl.eff_sleep_lr),
        "init_a_scale": float(ctrl.adapter_init_a_scale),
        "points": [],
        "sleep_events": [],
    }

    t_start = time.time()
    n_total = len(stream)
    if not quiet:
        print(
            f"\n=== 2x2 Factorial Arm: {cfg.arm_name} (scoring={cfg.scoring_mode}, ortho={ctrl.ortho_enabled}, "
            f"K_retain={cfg.k_retain}, steps/sleep={cfg.expected_opt_steps()}, "
            f"eff_lr={ctrl.eff_sleep_lr:.8f}, init_a_sc={ctrl.adapter_init_a_scale:.6f}, "
            f"pool_mode={cfg.pool_mode}, pool_gamma={cfg.resolved_pool_gamma()}) ===",
            flush=True,
        )

    for idx, item in enumerate(stream, 1):
        p_txt = make_qa_prompt(tok, item["q"])
        inp, ans_lbl, q_lbl, q_start, _q_end, _ans_start = encode_qa_pair_dual(
            tok, item["q"], item["a"], span_info=span_info, device=device
        )
        p_start = min(q_start, max(0, inp.shape[1] - 2))
        st = ctrl.learn_example_dual(
            inp, ans_lbl, q_labels=q_lbl, prompt_start=p_start, prompt_text=p_txt
        )
        if spec["zero_buffer"] and ctrl.stored_prompt_bytes != 0:
            raise RuntimeError(f"Zero-buffer invariant violated during Wake on {cfg.arm_name} at t={idx}")

        if (not quiet) and (idx in (1, 10, 50) or (idx % 100 == 0)):
            u_cyc = int((ctrl.usage_count > 0).sum().item())
            fill_pct = 100.0 * u_cyc / max(1, unshielded_total)
            print(
                f"  [{cfg.arm_name} t={idx:4d}/{n_total}] a_loss {st['loss_before']:.2f}->{st['loss_after']:.2f} "
                f"| q_loss {st['q_loss_before']:.2f}->{st['q_loss_after']:.2f} | fill={fill_pct:5.1f}% "
                f"| buf={ctrl.stored_prompt_bytes}B | dt={time.time() - t_start:.1f}s",
                flush=True,
            )

        if idx in checkpoints:
            ev = eval_sleep_checkpoint(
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
            u_cyc = int((ctrl.usage_count > 0).sum().item())
            u_ever = int((ctrl.total_usage_ever > 0).sum().item())
            ev["unique_slots_cycle"] = u_cyc
            ev["unique_slots_ever"] = u_ever
            ev["cycle_fill_pct"] = round(100.0 * u_cyc / max(1, unshielded_total), 2)
            ev["ever_fill_pct"] = round(100.0 * u_ever / max(1, unshielded_total), 2)
            ev["stored_prompt_bytes"] = ctrl.stored_prompt_bytes
            ev["peak_vram_gb"] = (
                round(float(torch.cuda.max_memory_allocated() / 1e9), 2) if device.type == "cuda" else 0.0
            )
            ev["elapsed_sec"] = round(time.time() - t_start, 1)
            traj["points"].append(ev)
            if not quiet:
                cyc_str = " ".join(f"C{ci+1}={v:.1f}" for ci, (_, v) in enumerate(sorted(ev["cycle_f1s"].items())))
                print(
                    f"  >>> [{cfg.arm_name} t={idx:4d}] NEW={ev['new_f1']:5.1f}% ({cyc_str}) | "
                    f"Known={ev['known_f1']:5.1f}% | MMLU={ev['mmlu_acc']:5.1f}% | "
                    f"PPL={ev['wt_ppl']:.2f} KL={ev['wt_kl']:.5f} | fill={ev['cycle_fill_pct']:5.1f}% | "
                    f"buf={ev['stored_prompt_bytes']}B",
                    flush=True,
                )

        if (idx % sleep_every == 0) and (idx < n_total) and cfg.scoring_mode != "none":
            cyc_items = stream[idx - sleep_every : idx]
            sev, scored_pool, kept_dreams = ctrl.sleep_controlled_factorial(
                tok,
                span_info,
                wt_bg_ids,
                kl_anchors,
                seed=seed,
                bsz_bg=2,
                pool_cache=pool_cache,
            )
            if spec["zero_buffer"]:
                sev["recovery_telemetry"] = compute_kept_recovery_diagnostics(
                    scored_pool, kept_dreams, [x["q"] for x in cyc_items]
                )
            post_c = eval_qa_list(model, tok, cyc_items, q_key="q", bsz=eval_bsz)
            sev["post_sleep_cycle_f1"] = post_c["f1"]
            sev["post_sleep_cycle_em"] = post_c["em"]
            traj["sleep_events"].append(sev)
            if not quiet:
                rec = sev.get("recovery_telemetry", {})
                hit_tag = "CACHE-HIT" if sev["pool_cache_hit"] else "FRESH-POOL"
                ortho_tag = f" | bg={sev['bg_proj_energy_ratio']:.4f}" if sev["ortho_sleep"] else ""
                print(
                    f"  ~~~ [{cfg.arm_name} SLEEP #{sev['cycle']} @ t={idx}] {hit_tag} | buf={sev['stored_prompt_bytes']}B | "
                    f"pool={sev['n_scored_dreams']} kept={sev['n_kept_dreams']}(uniq={sev['n_unique_retained']},pad={sev['n_padded_for_parity']}) "
                    f"steps={sev['n_opt_steps']} lr={sev['eff_sleep_lr']:.7f} | "
                    f"S_kept={sev['mean_surprise_kept']:.2f} lp_kept={sev['mean_wake_logp_kept']:.2f} | "
                    f"J>=0.40={rec.get('kept_pct_jaccard_ge_040', 0.0):.1f}%{ortho_tag} | "
                    f"post_F1={post_c['f1']:.1f}% | {sev['sleep_sec']:.1f}s ~~~",
                    flush=True,
                )

    traj["stored_prompt_bytes"] = ctrl.stored_prompt_bytes
    traj["sparse_delta_toggle_bytes"] = max((ev["sparse_delta_toggle_bytes"] for ev in ctrl.sleep_events), default=0)
    traj["basis_bytes"] = ctrl.basis_runtime_bytes() if ctrl.ortho_enabled else 0
    traj["basis_master_fp32_bytes"] = ctrl.basis_master_fp32_bytes() if ctrl.ortho_enabled else 0
    traj["basis_runtime_bytes"] = ctrl.basis_runtime_bytes() if ctrl.ortho_enabled else 0
    traj["bg_ratio"] = (
        round(float(np.mean([ev["bg_ratio"] for ev in ctrl.sleep_events])), 6)
        if (ctrl.ortho_enabled and ctrl.sleep_events)
        else 0.0
    )
    traj["mem_ratio"] = (
        round(float(np.mean([ev["mem_ratio"] for ev in ctrl.sleep_events])), 6)
        if (ctrl.ortho_enabled and ctrl.sleep_events)
        else 0.0
    )
    traj["total_aux_state_bytes"] = ctrl.aux_state_bytes()
    return traj


# ---------------------------------------------------------------------------
# Strict 2x2 Parity Auditor & Main-Effect / Interaction Decomposition
# ---------------------------------------------------------------------------
def audit_factorial_parity(
    trajectories: dict[str, dict[str, Any]],
    pool_mode: str = "shared_contrastive",
) -> dict[str, Any]:
    """
    Verify every parity invariant across all present zero-buffer factorial arms.
    Also audits `v1_hard_c1` for literal 0 B stored prompts when present.
    """
    present_fact = [a for a in FACTORIAL_ARMS if a in trajectories]
    violations: list[str] = []

    # 1. Literal 0-byte audit across all zero-buffer arms (4 factorial + v1_hard_c1)
    zero_buf_ok = True
    for arm in present_fact + ([a for a in ("v1_hard_c1",) if a in trajectories]):
        tr = trajectories[arm]
        if int(tr.get("stored_prompt_bytes", -1)) != 0:
            zero_buf_ok = False
            violations.append(f"{arm}: trajectory stored_prompt_bytes={tr.get('stored_prompt_bytes')} != 0")
        for pt in tr.get("points", []):
            if int(pt.get("stored_prompt_bytes", -1)) != 0:
                zero_buf_ok = False
                violations.append(f"{arm} t={pt.get('n_seen')}: checkpoint stored_prompt_bytes != 0")
        for sev in tr.get("sleep_events", []):
            if int(sev.get("stored_prompt_bytes", -1)) != 0:
                zero_buf_ok = False
                violations.append(f"{arm} C{sev.get('cycle')}: sleep stored_prompt_bytes != 0")

    prompted_oracle_nonzero = None
    if "prompted_upper" in trajectories:
        pb = int(trajectories["prompted_upper"].get("stored_prompt_bytes", 0))
        prompted_oracle_nonzero = pb > 0

    if not present_fact:
        return {
            "complete_2x2": False,
            "present_factorial_arms": [],
            "zero_prompt_bytes_all": zero_buf_ok,
            "prompted_oracle_nonzero": prompted_oracle_nonzero,
            "eff_sleep_lr_identical": False,
            "init_a_scale_identical": False,
            "k_retain_identical": False,
            "opt_steps_identical": False,
            "gen_budget_identical": False,
            "sleep1_state_fingerprint_identical": False,
            "sleep1_candidate_pool_identical": False,
            "matched_state_pools_identical": False,
            "per_cycle": [],
            "violations": violations + ["No factorial arms present"],
            "passed": False,
        }

    # Check Sleep-count equality across factorial arms
    sleep_counts = {a: len(trajectories[a].get("sleep_events", [])) for a in present_fact}
    if len(set(sleep_counts.values())) != 1:
        violations.append(f"Unequal sleep event counts across factorial arms: {sleep_counts}")
    n_sleeps = min(sleep_counts.values())

    eff_lr_ok = True
    init_a_ok = True
    k_retain_ok = True
    opt_steps_ok = True
    gen_budget_ok = True
    sleep1_fp_ok = True
    sleep1_pool_ok = True
    matched_state_pool_ok = True
    per_cycle_reports: list[dict[str, Any]] = []

    # Also check trajectory-level eff_sleep_lr & init_a_scale
    traj_lrs = [float(trajectories[a]["eff_sleep_lr"]) for a in present_fact]
    if max(traj_lrs) - min(traj_lrs) > 1e-15:
        eff_lr_ok = False
        violations.append(f"Trajectory eff_sleep_lr mismatch: {dict(zip(present_fact, traj_lrs))}")
    traj_init_a = [float(trajectories[a]["init_a_scale"]) for a in present_fact]
    if max(traj_init_a) - min(traj_init_a) > 1e-15:
        init_a_ok = False
        violations.append(f"Trajectory init_a_scale mismatch: {dict(zip(present_fact, traj_init_a))}")

    for ci in range(n_sleeps):
        evs = {a: trajectories[a]["sleep_events"][ci] for a in present_fact}
        lrs = {a: float(e["eff_sleep_lr"]) for a, e in evs.items()}
        inits = {a: float(e["init_a_scale"]) for a, e in evs.items()}
        kept = {a: int(e["n_kept_dreams"]) for a, e in evs.items()}
        k_targets = {a: int(e["k_retain_target"]) for a, e in evs.items()}
        steps = {a: int(e["n_opt_steps"]) for a, e in evs.items()}
        exp_steps = {a: int(e["expected_opt_steps"]) for a, e in evs.items()}
        n_req = {a: int(e["n_dreams_requested"]) for a, e in evs.items()}
        fps = {a: str(e["state_fingerprint"]) for a, e in evs.items()}
        pdigs = {a: str(e["candidate_pool_digest"]) for a, e in evs.items()}
        sdigs = {a: str(e["selection_digest"]) for a, e in evs.items()}

        if max(lrs.values()) - min(lrs.values()) > 1e-15:
            eff_lr_ok = False
            violations.append(f"Cycle {ci+1}: eff_sleep_lr mismatch {lrs}")
        if max(inits.values()) - min(inits.values()) > 1e-15:
            init_a_ok = False
            violations.append(f"Cycle {ci+1}: init_a_scale mismatch {inits}")
        if len(set(kept.values())) != 1 or any(kept[a] != k_targets[a] for a in present_fact):
            # Allow zero-pool edge case only if ALL arms hit identical empty pool and step parity held
            if not (all(v == 0 for v in kept.values()) and len(set(steps.values())) == 1):
                k_retain_ok = False
                violations.append(f"Cycle {ci+1}: n_kept_dreams mismatch kept={kept}, target={k_targets}")
        if len(set(steps.values())) != 1 or any(steps[a] != exp_steps[a] for a in present_fact):
            opt_steps_ok = False
            violations.append(f"Cycle {ci+1}: n_opt_steps mismatch steps={steps}, expected={exp_steps}")
        if len(set(n_req.values())) != 1:
            gen_budget_ok = False
            violations.append(f"Cycle {ci+1}: n_dreams_requested mismatch {n_req}")

        # Any arms with the same state_fingerprint MUST have the exact same candidate_pool_digest
        fp_to_digs: dict[str, set[str]] = {}
        for a in present_fact:
            fp_to_digs.setdefault(fps[a], set()).add(pdigs[a])
        for fp, digs in fp_to_digs.items():
            if len(digs) != 1:
                matched_state_pool_ok = False
                violations.append(f"Cycle {ci+1}: matched state {fp} produced different pools {digs}")

        if ci == 0 and pool_mode in ("shared_contrastive", "shared_free"):
            if len(set(fps.values())) != 1:
                sleep1_fp_ok = False
                violations.append(f"Cycle 1: entry state fingerprints differ under {pool_mode}: {fps}")
            if len(set(pdigs.values())) != 1:
                sleep1_pool_ok = False
                violations.append(f"Cycle 1: candidate pool digests differ under {pool_mode}: {pdigs}")

        per_cycle_reports.append({
            "cycle": ci + 1,
            "eff_sleep_lr": next(iter(lrs.values())),
            "init_a_scale": next(iter(inits.values())),
            "n_dreams_requested": next(iter(n_req.values())),
            "n_kept_dreams": kept,
            "n_opt_steps": steps,
            "n_unique_state_fingerprints": len(set(fps.values())),
            "n_unique_pool_digests": len(set(pdigs.values())),
            "selection_digests": sdigs,
            "pool_cache_hits": {a: bool(evs[a].get("pool_cache_hit", False)) for a in present_fact},
        })

    if n_sleeps == 0:
        sleep1_fp_ok = False
        sleep1_pool_ok = False
        violations.append("No Sleep events recorded across factorial arms")

    passed = (
        zero_buf_ok
        and eff_lr_ok
        and init_a_ok
        and k_retain_ok
        and opt_steps_ok
        and gen_budget_ok
        and matched_state_pool_ok
        and (sleep1_fp_ok and sleep1_pool_ok if pool_mode in ("shared_contrastive", "shared_free") else True)
        and (len(violations) == 0)
    )

    return {
        "complete_2x2": len(present_fact) == 4,
        "present_factorial_arms": present_fact,
        "pool_mode": pool_mode,
        "zero_prompt_bytes_all": zero_buf_ok,
        "prompted_oracle_nonzero": prompted_oracle_nonzero,
        "eff_sleep_lr_identical": eff_lr_ok,
        "init_a_scale_identical": init_a_ok,
        "k_retain_identical": k_retain_ok,
        "opt_steps_identical": opt_steps_ok,
        "gen_budget_identical": gen_budget_ok,
        "sleep1_state_fingerprint_identical": sleep1_fp_ok,
        "sleep1_candidate_pool_identical": sleep1_pool_ok,
        "matched_state_pools_identical": matched_state_pool_ok,
        "per_cycle": per_cycle_reports,
        "violations": violations,
        "passed": passed,
    }


def _extract_endpoint_metrics(traj: dict[str, Any]) -> dict[str, float]:
    pts = traj.get("points", [])
    if not pts:
        return {}
    last = pts[-1]
    cyc_f1s = last.get("cycle_f1s", {})
    sorted_vals = [float(v) for _, v in sorted(cyc_f1s.items())] if cyc_f1s else []
    return {
        "new_f1": float(last.get("new_f1", 0.0)),
        "new_em": float(last.get("new_em", 0.0)),
        "final_cycle_f1": sorted_vals[-1] if sorted_vals else float(last.get("new_f1", 0.0)),
        "min_cycle_f1": min(sorted_vals) if sorted_vals else float(last.get("new_f1", 0.0)),
        "known_f1": float(last.get("known_f1", 0.0)),
        "mmlu_acc": float(last.get("mmlu_acc", 0.0)),
        "wt_ppl": float(last.get("wt_ppl", 0.0)),
        "wt_kl": float(last.get("wt_kl", 0.0)),
    }


def compute_factorial_2x2_effects(trajectories: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """
    Compute exact 2x2 factorial main effects and interaction decomposition across:
      NU = naive_unproj
      NO = naive_ortho
      CU = contrastive_unproj
      CO = contrastive_ortho

    For every metric M:
      contrastive_main_effect = 0.5 * ((CU - NU) + (CO - NO))
      ortho_main_effect       = 0.5 * ((NO - NU) + (CO - CU))
      interaction_effect      = (CO - CU) - (NO - NU)  [== (CO - NO) - (CU - NU)]
    """
    missing = [a for a in FACTORIAL_ARMS if a not in trajectories]
    if missing:
        return {"complete_2x2": False, "missing_arms": missing, "metrics": {}}

    ep = {a: _extract_endpoint_metrics(trajectories[a]) for a in FACTORIAL_ARMS}
    metric_names = ("new_f1", "new_em", "final_cycle_f1", "min_cycle_f1", "known_f1", "mmlu_acc", "wt_ppl", "wt_kl")
    effects: dict[str, dict[str, Any]] = {}
    for m in metric_names:
        nu = ep["naive_unproj"].get(m, 0.0)
        no = ep["naive_ortho"].get(m, 0.0)
        cu = ep["contrastive_unproj"].get(m, 0.0)
        co = ep["contrastive_ortho"].get(m, 0.0)
        c_unproj = cu - nu
        c_ortho = co - no
        o_naive = no - nu
        o_contr = co - cu
        c_main = 0.5 * (c_unproj + c_ortho)
        o_main = 0.5 * (o_naive + o_contr)
        inter = (co - cu) - (no - nu)
        nd = 6 if m == "wt_kl" else 4
        effects[m] = {
            "cells": {
                "naive_unproj": round(nu, nd),
                "naive_ortho": round(no, nd),
                "contrastive_unproj": round(cu, nd),
                "contrastive_ortho": round(co, nd),
            },
            "contrastive_effect_unproj": round(c_unproj, nd),
            "contrastive_effect_ortho": round(c_ortho, nd),
            "contrastive_main_effect": round(c_main, nd),
            "ortho_effect_naive": round(o_naive, nd),
            "ortho_effect_contrastive": round(o_contr, nd),
            "ortho_main_effect": round(o_main, nd),
            "interaction_effect": round(inter, nd),
        }

    # Summarize dream selection contrast on Sleep 1
    sleep1_summary: dict[str, Any] = {}
    if all(trajectories[a].get("sleep_events") for a in FACTORIAL_ARMS):
        s1 = {a: trajectories[a]["sleep_events"][0] for a in FACTORIAL_ARMS}
        sleep1_summary = {
            "pool_digest_by_arm": {a: s1[a]["candidate_pool_digest"] for a in FACTORIAL_ARMS},
            "selection_digest_by_arm": {a: s1[a]["selection_digest"] for a in FACTORIAL_ARMS},
            "naive_vs_contrastive_selections_differ": (
                s1["naive_unproj"]["selection_digest"] != s1["contrastive_unproj"]["selection_digest"]
            ),
            "mean_surprise_kept_by_arm": {a: s1[a]["mean_surprise_kept"] for a in FACTORIAL_ARMS},
            "mean_wake_logp_kept_by_arm": {a: s1[a]["mean_wake_logp_kept"] for a in FACTORIAL_ARMS},
        }

    return {
        "complete_2x2": True,
        "missing_arms": [],
        "metrics": effects,
        "sleep1_selection_summary": sleep1_summary,
    }


# ---------------------------------------------------------------------------
# Fast CPU Self-Test (--self-test)
# ---------------------------------------------------------------------------
def build_cpu_mock_env(seed: int = 42, d: int = 24, d_ff: int = 64, n_layers: int = 3, vocab: int = 96):
    """Build deterministic tiny CPU model, stub tokenizer, synthetic stream, and background tensors."""
    torch.manual_seed(seed)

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
            return out[:256] if out else [4]

        def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
            return self._enc_one(s)

        def decode(self, ids, skip_special_tokens: bool = True) -> str:
            vals = ids.tolist() if isinstance(ids, torch.Tensor) else list(ids)
            chars: list[str] = []
            for v in vals:
                iv = int(v)
                if skip_special_tokens and iv in (0, 1, 2):
                    continue
                if iv == 3:
                    chars.append("\n")
                else:
                    chars.append(chr(97 + ((iv - 4) % 26)))
            return "".join(chars)

        def __call__(
            self,
            text,
            return_tensors=None,
            padding=False,
            truncation=False,
            max_length=256,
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

    class _TinyAttn(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.q_proj = nn.Linear(dim, dim, bias=False)
            self.k_proj = nn.Linear(dim, dim, bias=False)
            self.v_proj = nn.Linear(dim, dim, bias=False)
            self.o_proj = nn.Linear(dim, dim, bias=False)

        def forward(self, x: torch.Tensor, past_kv=None, use_cache: bool = False):
            q = self.q_proj(x).unsqueeze(1)
            k = self.k_proj(x).unsqueeze(1)
            v = self.v_proj(x).unsqueeze(1)
            if past_kv is not None:
                k = torch.cat([past_kv[0], k], dim=2)
                v = torch.cat([past_kv[1], v], dim=2)
                is_c = x.shape[1] > 1
            else:
                is_c = True
            y = F.scaled_dot_product_attention(q, k, v, is_causal=is_c).squeeze(1)
            return self.o_proj(y), ((k, v) if use_cache else None)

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

        def forward(self, x: torch.Tensor, past_kv=None, use_cache: bool = False):
            a_out, new_kv = self.attn(self.norm1(x), past_kv=past_kv, use_cache=use_cache)
            x = x + a_out
            return x + self.mlp(self.norm2(x)), new_kv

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
            past_key_values=None,
            use_cache: bool = False,
        ):
            h = self.model.embed_tokens(input_ids)
            new_past = [] if use_cache else None
            for li, layer in enumerate(self.model.layers):
                pkv = past_key_values[li] if past_key_values is not None else None
                h, nkv = layer(h, past_kv=pkv, use_cache=use_cache)
                if use_cache:
                    new_past.append(nkv)
            logits = self.lm_head(h)
            loss = None
            if labels is not None:
                loss = F.cross_entropy(
                    logits[:, :-1, :].reshape(-1, logits.size(-1)),
                    labels[:, 1:].reshape(-1),
                    ignore_index=-100,
                )
            return types.SimpleNamespace(
                logits=logits, loss=loss, past_key_values=(tuple(new_past) if use_cache else None)
            )

        @torch.no_grad()
        def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 8, **_kw) -> torch.Tensor:
            cur = input_ids
            for _ in range(min(4, max_new_tokens)):
                nxt = self.forward(cur).logits[:, -1, :].argmax(dim=-1, keepdim=True)
                cur = torch.cat([cur, nxt], dim=1)
            return cur

    tok = _StubTok()
    model = _TinyLM()
    # Explicitly perturb down_proj weight RMS away from ref_rms so sqrt(w_scale) ~= 0.90-0.95
    # (mirrors Qwen3-4B's sqrt(w_scale) ~= 0.9518 asymmetry test!)
    with torch.no_grad():
        for layer in model.model.layers:
            layer.mlp.down_proj.weight.mul_(0.30)
    wt_bg = torch.randint(4, vocab - 2, (4, 16))
    wt_val = torch.randint(4, vocab - 2, (4, 16))
    stream = [
        {"q": f"What is capital alpha{i}?", "a": f"city{i}", "aliases": [f"city{i}"]}
        for i in range(6)
    ]
    known_items = [
        {"q": f"What is known beta{i}?", "a": f"val{i}", "aliases": [f"val{i}"]}
        for i in range(4)
    ]
    mmlu_items = [
        {
            "question": f"Pick option {i}?",
            "choices": ["alpha", "beta", "gamma", "delta"],
            "answer": i % 4,
            "subject": "mock",
        }
        for i in range(4)
    ]
    return model, tok, stream, known_items, mmlu_items, wt_bg, wt_val


def self_test_factorial() -> int:
    t0 = time.perf_counter()
    print("=== Controlled 2x2 Zero-Buffer Factorial Ablation Self-Test ===")
    model, tok, stream, known_items, mmlu_items, wt_bg, wt_val = build_cpu_mock_env(seed=42)
    init_bg = measure_bg_energy(model, wt_bg, bsz=2)
    base_lp = cache_base_wt_logprobs(model, wt_val, kl_chunks=4, bsz=2)
    kl_anc = cache_topk_anchor_logprobs(model, wt_bg[:4], top_k_vocab=16)

    # Calibrate immutable t=0 V_bg bases (k_bg=8, k_mem=4, k_max=16)
    chat_prompts = [make_qa_prompt(tok, f"General fact {i}?") for i in range(4)]
    bases_in, bases_dn, _ = build_dual_domain_background_bases(
        model,
        tok,
        wt_bg_ids=wt_bg,
        chat_bg_prompts=chat_prompts,
        k_bg=8,
        k_max=16,
        lambda_null=0.01,
        chat_bg_weight=0.5,
        bsz_wt=2,
        bsz_chat=2,
        generate_chat_answers=False,
        stream_device=torch.device("cpu"),
    )
    snap = snapshot_state(model)

    # Verify non-unity w_scale so LR parity test is nontrivial!
    probe_cfg = ControlledFactorialZeroBufConfig(arm_name="naive_unproj", match_lr_mode="matched_scaled")
    probe_ctrl = ControlledFactorialZeroBufController(model, probe_cfg)
    assert abs(probe_ctrl.lr_scale_factor - 1.0) > 1e-3, (
        f"Expected nontrivial w_scale != 1.0 for LR parity test, got lr_scale={probe_ctrl.lr_scale_factor}"
    )
    print(f"  [PASS 1/5] Nontrivial weight RMS scale confirmed (w_scale={probe_ctrl.w_scale:.4f}, sqrt={probe_ctrl.lr_scale_factor:.6f})")

    # Run all 6 arms (4 factorial cells + v1_hard_c1 + prompted_upper) across 2 cycles (N=6, W=3 -> Sleep @ t=3)
    pool_cache = CandidatePoolCache()
    trajs: dict[str, dict[str, Any]] = {}
    for arm in ALL_VALID_ARMS:
        restore_state(model, snap)
        spec = ARM_SPECS[arm]
        cfg = ControlledFactorialZeroBufConfig(
            mode=spec["base_mode"],
            arm_name=arm,
            scoring_mode=spec["scoring"],
            use_ortho_sleep=bool(spec["use_ortho"]),
            wake_prompt_loss_weight=0.25 if spec["family"] == "factorial_zerobuf" else 0.0,
            q_wake_steps=0,
            top_k=8,
            steps_per_example=2,
            sleep_rank=4,
            sleep_epochs=2,
            sleep_bsz=2,
            sleep_lr=1e-4,
            k_retain=6,
            n_dreams=8,
            dream_bsz=4,
            dream_max_q_tokens=10,
            dream_max_a_tokens=6,
            min_q_chars=3,
            pool_mode="shared_contrastive",
            pool_gamma=1.3,
            match_lr_mode="matched_scaled",
            k_bg=8,
            k_mem_per_cycle=4,
            k_max=16,
            lambda_null=0.01,
            lambda_kl=2.0,
            ascii_question_filter=False,
            multi_starter=True,
            alloc_policy="global" if arm == "v1_hard_c1" else "per_layer",
        )
        trajs[arm] = run_factorial_arm_trajectory(
            model,
            tok,
            stream,
            known_items,
            mmlu_items,
            init_bg,
            wt_bg,
            wt_val,
            base_lp,
            kl_anc,
            base_known_f1=50.0,
            cfg=cfg,
            sleep_every=3,
            checkpoints=[3, 6],
            seed=42,
            eval_bsz=4,
            init_bases_in=bases_in if spec["use_ortho"] else None,
            init_bases_dn=bases_dn if spec["use_ortho"] else None,
            pool_cache=pool_cache,
            quiet=True,
        )

    restore_state(model, snap)
    audit = audit_factorial_parity(trajs, pool_mode="shared_contrastive")
    assert audit["passed"] is True, f"Parity audit failed: {audit['violations']}"
    assert audit["complete_2x2"] is True
    assert audit["zero_prompt_bytes_all"] is True
    assert audit["prompted_oracle_nonzero"] is True
    assert audit["eff_sleep_lr_identical"] is True
    assert audit["init_a_scale_identical"] is True
    assert audit["k_retain_identical"] is True
    assert audit["opt_steps_identical"] is True
    assert audit["sleep1_state_fingerprint_identical"] is True
    assert audit["sleep1_candidate_pool_identical"] is True
    assert pool_cache.hits == 3 and pool_cache.misses == 1, (
        f"Expected 1 fresh Sleep-1 pool + 3 cache hits across 4 factorial arms, got hits={pool_cache.hits}, misses={pool_cache.misses}"
    )
    print(
        f"  [PASS 2/5] Exact 2x2 parity verified (4/4 Sleep-1 pool shared: 1 miss + 3 hits, "
        f"eff_lr={trajs['naive_unproj']['eff_sleep_lr']:.8f} == {trajs['contrastive_ortho']['eff_sleep_lr']:.8f}, "
        f"steps={trajs['naive_unproj']['sleep_events'][0]['n_opt_steps']}, 0B verified)"
    )

    # Verify ortho arms attenuate V_bg energy
    for o_arm in ("naive_ortho", "contrastive_ortho"):
        bg_r = trajs[o_arm]["sleep_events"][0]["bg_proj_energy_ratio"]
        assert bg_r < 0.05, f"Expected ortho attenuation on {o_arm}, got bg_proj={bg_r}"
    print(
        f"  [PASS 3/5] Ortho P_perp attenuation verified "
        f"(naive_ortho bg={trajs['naive_ortho']['bg_ratio']:.5f}, "
        f"contrastive_ortho bg={trajs['contrastive_ortho']['bg_ratio']:.5f})"
    )

    # Verify 2x2 interaction math and JSON serialization
    effects = compute_factorial_2x2_effects(trajs)
    assert effects["complete_2x2"] is True
    assert "new_f1" in effects["metrics"] and "known_f1" in effects["metrics"] and "wt_kl" in effects["metrics"]
    print("  [PASS 4/5] 2x2 main-effect & interaction decomposition verified")

    with tempfile.TemporaryDirectory() as tmpd:
        out_f = Path(tmpd) / "factorial_smoke.json"
        atomic_json_dump(out_f, {"parity_audit": audit, "factorial_2x2_effects": effects, "trajectories": trajs})
        loaded = json.loads(out_f.read_text())
        assert loaded["parity_audit"]["passed"] is True
        for arm in FACTORIAL_ARMS + ("v1_hard_c1",):
            assert loaded["trajectories"][arm]["stored_prompt_bytes"] == 0
        assert loaded["trajectories"]["prompted_upper"]["stored_prompt_bytes"] > 0
    print(f"  [PASS 5/5] Atomic JSON serialization & strict 0 B schema verified in {time.perf_counter() - t0:.2f}s")
    print("=== CONTROLLED 2x2 FACTORIAL SELF-TEST PASS ===")
    return 0


# ---------------------------------------------------------------------------
# Full GPU CLI Entry Point
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Controlled 2x2 Zero-Buffer Factorial Ablation (Scoring x Ortho P_perp)"
    )
    ap.add_argument("--self-test", action="store_true", help="Run fast CPU mock 2x2 factorial parity self-test")
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-1.7B-Instruct")
    ap.add_argument("--workdir", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--n-total", type=int, default=900)
    ap.add_argument("--sleep-every", type=int, default=300)
    ap.add_argument("--checkpoints", default="", help="Comma-separated checkpoints (default: multiples of sleep-every)")
    ap.add_argument(
        "--arms",
        default="all",
        help="Arm preset ('all', 'factorial', 'factorial+wall') or comma list from "
        + ",".join(ALL_VALID_ARMS),
    )
    ap.add_argument(
        "--pool-mode",
        default="shared_contrastive",
        choices=["shared_contrastive", "shared_free", "arm_specific"],
        help="Candidate pool sharing protocol across factorial arms (default: shared_contrastive)",
    )
    ap.add_argument("--pool-gamma", type=float, default=1.3, help="Shared contrastive decoding gamma for candidate pool")
    ap.add_argument("--n-dreams", type=int, default=320, help="Identical candidate pool generation budget per Sleep")
    ap.add_argument("--k-retain", type=int, default=160, help="Exact fixed retained dream count per Sleep across all 4 arms")
    ap.add_argument("--dream-bsz", type=int, default=16)
    ap.add_argument("--dream-max-q-tokens", type=int, default=36)
    ap.add_argument("--dream-max-a-tokens", type=int, default=16)
    ap.add_argument("--tau-plaus", type=float, default=math.log(10.0))
    ap.add_argument("--dream-temp", type=float, default=0.9)
    ap.add_argument("--dream-top-p", type=float, default=0.92)
    ap.add_argument("--rep-penalty", type=float, default=1.15)
    ap.add_argument("--min-wake-logp", type=float, default=-1.2)
    ap.add_argument("--ascii-question-filter", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--multi-starter", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--alpha-q", type=float, default=0.30, help="Dual-Token Wake question loss weight")
    ap.add_argument("--q-wake-steps", type=int, default=0)
    ap.add_argument("--top-k", type=int, default=256)
    ap.add_argument("--step-scale", type=float, default=0.30)
    ap.add_argument("--max-lr", type=float, default=0.75)
    ap.add_argument("--steps-per-example", type=int, default=3)
    ap.add_argument("--sleep-rank", type=int, default=64)
    ap.add_argument("--sleep-epochs", type=int, default=3)
    ap.add_argument("--sleep-bsz", type=int, default=4)
    ap.add_argument("--sleep-lr", type=float, default=1e-4)
    ap.add_argument(
        "--match-lr-mode",
        default="matched_scaled",
        choices=["matched_scaled", "matched_nominal"],
        help="Matched effective LR mode across projected & unprojected arms (default: matched_scaled)",
    )
    ap.add_argument("--lambda-kl", type=float, default=5.0)
    ap.add_argument("--k-bg", type=int, default=256)
    ap.add_argument("--k-mem-per-cycle", type=int, default=32)
    ap.add_argument("--k-max", type=int, default=512)
    ap.add_argument("--lambda-null", type=float, default=0.01)
    ap.add_argument("--chat-bg-weight", type=float, default=0.50)
    ap.add_argument("--mem-basis-weight", type=float, default=1.0)
    ap.add_argument("--basis-dtype", default="auto", choices=["auto", "fp16", "fp32"])
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--eval-bsz", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="", help="Optional explicit JSON output path")
    return ap


def main() -> int:
    ap = build_arg_parser()
    args = ap.parse_args()

    if args.self_test:
        return self_test_factorial()

    arms = resolve_factorial_arms(args.arms)
    need_ortho = any(ARM_SPECS[a]["use_ortho"] for a in arms)

    from transformers import AutoTokenizer

    tag = args.model.replace("/", "_").lower()
    res_dir = Path(args.workdir) / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    bg_path = res_dir / f"bg_sleep_{tag}.pt"
    tqa_cache = str(res_dir / f"tqa_sleep_{tag}_n{max(args.n_total, 1500)}.json")
    if not os.path.exists(tqa_cache):
        tqa_cache = str(res_dir / f"tqa_sleep_{tag}_n{args.n_total}.json")
    out_path = (
        Path(args.out)
        if args.out
        else (res_dir / f"zerobuf_factorial_2x2_{tag}_n{args.n_total}_k{args.k_retain}_s{args.seed}.json")
    )

    if args.checkpoints.strip():
        checkpoints = sorted({int(x) for x in args.checkpoints.split(",") if x.strip() and int(x) <= args.n_total})
    else:
        checkpoints = list(range(args.sleep_every, args.n_total + 1, args.sleep_every))
        if args.n_total not in checkpoints:
            checkpoints.append(args.n_total)

    print(
        f"Loading {args.model} for Controlled 2x2 Zero-Buffer Factorial Ablation "
        f"(N={args.n_total}, W={args.sleep_every}, n_dreams={args.n_dreams}, K_retain={args.k_retain}, "
        f"pool_mode={args.pool_mode}, pool_gamma={args.pool_gamma}, match_lr={args.match_lr_mode}, "
        f"arms={arms}, seed={args.seed})...",
        flush=True,
    )
    tok = AutoTokenizer.from_pretrained(args.model)
    check_answer_prefix(args.model, tok)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = load_causal_lm(args.model, dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    wt_bg_ids = load_wt_chunks(tok, split="train[:4000]", n_chunks=64, seqlen=128)
    wt_val_ids = load_wt_chunks(tok, split="validation", n_chunks=32, seqlen=128)
    if bg_path.exists():
        init_bg_e2 = torch.load(bg_path, map_location="cpu", weights_only=True)["bg_e2"]
    else:
        init_bg_e2 = measure_bg_energy(model, wt_bg_ids, bsz=2)
        torch.save({"bg_e2": init_bg_e2}, bg_path)

    tqa_split = prepare_tqa_split(model, tok, tqa_cache, n_unknown=args.n_total, n_known=150)
    stream = list(tqa_split["unknown"][: args.n_total])
    random.Random(args.seed).shuffle(stream)
    known_items = list(tqa_split["known"])
    mmlu_items = load_stratified_mmlu(per_subject=5)
    base_lp_cache = cache_base_wt_logprobs(model, wt_val_ids, kl_chunks=12, bsz=2)
    kl_anchors = cache_topk_anchor_logprobs(model, wt_bg_ids[:16], top_k_vocab=64)

    init_bases_in: Optional[list[LayerNullSpaceBasis]] = None
    init_bases_dn: Optional[list[LayerNullSpaceBasis]] = None
    if need_ortho:
        t_bg0 = time.time()
        excl_qs = [x["q"] for x in stream] + [x["q"] for x in known_items] + [x["question"] for x in mmlu_items]
        chat_bg_prompts = build_disjoint_chat_bg_prompts(tok, exclude_questions=excl_qs, max_prompts=64)
        init_bases_in, init_bases_dn, _ = build_dual_domain_background_bases(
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
        print(
            f"[ORTHO V_bg] Calibrated immutable dual-domain null-space bases in {time.time() - t_bg0:.1f}s "
            f"(k_bg={args.k_bg}, k_mem={args.k_mem_per_cycle}, k_max={args.k_max}, lam_null={args.lambda_null})",
            flush=True,
        )

    snap = snapshot_state(model)
    base_ev = eval_sleep_checkpoint(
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
        "version": "zerobuf_factorial_2x2_v1",
        "n_total": args.n_total,
        "sleep_every": args.sleep_every,
        "checkpoints": checkpoints,
        "arms": arms,
        "pool_mode": args.pool_mode,
        "pool_gamma": args.pool_gamma,
        "n_dreams": args.n_dreams,
        "k_retain": args.k_retain,
        "expected_opt_steps_per_sleep": int(args.sleep_epochs) * int(math.ceil(args.k_retain / max(1, args.sleep_bsz))),
        "alpha_q": args.alpha_q,
        "q_wake_steps": args.q_wake_steps,
        "top_k": args.top_k,
        "sleep_rank": args.sleep_rank,
        "sleep_epochs": args.sleep_epochs,
        "sleep_bsz": args.sleep_bsz,
        "sleep_lr": args.sleep_lr,
        "match_lr_mode": args.match_lr_mode,
        "lambda_kl": args.lambda_kl,
        "k_bg": args.k_bg,
        "k_mem_per_cycle": args.k_mem_per_cycle,
        "k_max": args.k_max,
        "lambda_null": args.lambda_null,
        "seed": args.seed,
        "base": {
            "known_f1": base_ev["known_f1"],
            "mmlu_acc": base_ev["mmlu_acc"],
            "wt_ppl": base_ev["wt_ppl"],
            "wt_kl": base_ev["wt_kl"],
        },
        "wt_kl_blocks": min(12, len(wt_val_ids)),
        "wt_ppl_blocks": len(wt_val_ids),
        "trajectories": {},
        "parity_audit": {},
        "factorial_2x2_effects": {},
    }
    atomic_json_dump(out_path, results)

    pool_cache = CandidatePoolCache()
    for arm in arms:
        restore_state(model, snap)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        spec = ARM_SPECS[arm]
        is_fact = spec["family"] == "factorial_zerobuf"
        fcfg = ControlledFactorialZeroBufConfig(
            mode=spec["base_mode"],
            arm_name=arm,
            scoring_mode=spec["scoring"],
            k_retain=args.k_retain,
            pool_mode=args.pool_mode,
            pool_gamma=args.pool_gamma,
            match_lr_mode=args.match_lr_mode,
            enforce_step_parity=True,
            wake_prompt_loss_weight=args.alpha_q if is_fact else 0.0,
            q_wake_steps=args.q_wake_steps if is_fact else 0,
            top_k=args.top_k,
            step_scale=args.step_scale,
            max_lr=args.max_lr,
            per_layer_norm=True,
            steps_per_example=args.steps_per_example,
            stop_loss=0.05,
            c_max=1,
            bg_protect_quantile=0.85,
            alloc_policy="global" if arm == "v1_hard_c1" else "per_layer",
            scale_by_weight_rms=True,
            sleep_rank=args.sleep_rank,
            sleep_epochs=args.sleep_epochs,
            sleep_bsz=args.sleep_bsz,
            sleep_lr=args.sleep_lr,
            auto_scale_sleep_lr=(args.match_lr_mode == "matched_scaled"),
            lambda_kl=args.lambda_kl,
            n_dreams=args.n_dreams,
            dream_bsz=args.dream_bsz,
            dream_max_q_tokens=args.dream_max_q_tokens,
            dream_max_a_tokens=args.dream_max_a_tokens,
            gamma=args.pool_gamma if is_fact else 0.0,
            tau_plaus=args.tau_plaus,
            dream_temp=args.dream_temp,
            dream_top_p=args.dream_top_p,
            rep_penalty=args.rep_penalty,
            ascii_question_filter=bool(args.ascii_question_filter),
            multi_starter=bool(args.multi_starter),
            min_wake_logp=args.min_wake_logp,
            use_ortho_sleep=bool(spec["use_ortho"]),
            k_bg=args.k_bg,
            k_mem_per_cycle=args.k_mem_per_cycle,
            k_max=args.k_max,
            lambda_null=args.lambda_null,
            chat_bg_weight=args.chat_bg_weight,
            mem_basis_weight=args.mem_basis_weight,
            basis_dtype=args.basis_dtype,
            grad_ckpt_sleep=bool(args.grad_ckpt),
        )
        traj = run_factorial_arm_trajectory(
            model,
            tok,
            stream,
            known_items,
            mmlu_items,
            init_bg_e2,
            wt_bg_ids,
            wt_val_ids,
            base_lp_cache,
            kl_anchors,
            base_known_f1=base_ev["known_f1"],
            cfg=fcfg,
            sleep_every=args.sleep_every,
            checkpoints=checkpoints,
            seed=args.seed,
            eval_bsz=args.eval_bsz,
            init_bases_in=init_bases_in if spec["use_ortho"] else None,
            init_bases_dn=init_bases_dn if spec["use_ortho"] else None,
            pool_cache=pool_cache,
        )
        results["trajectories"][arm] = traj
        results["parity_audit"] = audit_factorial_parity(results["trajectories"], pool_mode=args.pool_mode)
        results["factorial_2x2_effects"] = compute_factorial_2x2_effects(results["trajectories"])
        results["pool_cache_stats"] = {"hits": pool_cache.hits, "misses": pool_cache.misses}
        atomic_json_dump(out_path, results)

    restore_state(model, snap)
    audit = results["parity_audit"]
    print(
        f"\n=== CONTROLLED 2x2 FACTORIAL COMPLETE -> {out_path} | "
        f"parity_passed={audit.get('passed')} | pool_cache hits={pool_cache.hits}/misses={pool_cache.misses} ===",
        flush=True,
    )
    if not audit.get("passed"):
        print(f"WARNING: Parity violations detected: {audit.get('violations')}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
