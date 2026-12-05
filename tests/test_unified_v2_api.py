#!/usr/bin/env python3
"""
Deterministic Unit & Replay Verification Suite for `wonm_unified_v2.py` (`WONMSleepEngine`)
==========================================================================================

Verifies public API parity across all four WONM v2 breakthroughs plus Theorem 5:
  1. Ortho-Sleep projection (`P_perp` background attenuation, immutable `V_bg`,
     progressive `V_mem` growth, and exact `+0` parameter invariance).
  2. ZeroBuf Wake-Delta Bayes factor / likelihood-ratio logit amplification
     (`contrastive_wake_delta_logits` + `stored_prompt_bytes == 0` end-to-end).
  3. 2-hop REM gating (`gate_recursive_rem_chain` at depth L=2 + CPU `rem_sleep` mode).
  4. 3-hop Theorem 5 / Corollary 5.1 recursive depth-L ancestral-margin gating
     (`tau_ancestral_margin = 1.0` vs `3.0` + exact replay across all archived
     SmolLM2 3-hop runs).
  5. Exact 140/140 replay agreement of `WONMSleepEngine.route_multi_schema_rem`
     against `results/rem_sleep_natural_5schema_smollm2-1.7b_s123.json` (70 probes)
     and `results/rem_sleep_natural_5schema_smollm2-1.7b_s777.json` (70 probes),
     plus synthetic tie-breaking and rejection-precedence tests.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

WONM_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = WONM_DIR / "results"
if str(WONM_DIR) not in sys.path:
    sys.path.insert(0, str(WONM_DIR))

import ortho_sleep_wonm as osw  # noqa: E402
import rem_sleep_2hop as rem2  # noqa: E402
import rem_sleep_natural_multihop as rem_nat  # noqa: E402
import wonm_sleep_v2 as wsv2  # noqa: E402
import wonm_unified_v2 as unified  # noqa: E402
from wonm_unified_v2 import (  # noqa: E402
    DEFAULT_MULTI_SCHEMA_TIE_ORDER,
    WONMSleepEngine,
    WONMUnifiedConfig,
    gate_recursive_rem_chain,
    route_multi_schema_rem,
)
import zerobuf_sleep_wonm as zbuf  # noqa: E402


def _make_small_engine(seed: int = 42, **cfg_overrides: Any) -> tuple[WONMSleepEngine, Any, torch.Tensor]:
    torch.manual_seed(seed)
    model, tok = unified._make_cpu_test_model()
    base_cfg = dict(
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
    base_cfg.update(cfg_overrides)
    cfg = WONMUnifiedConfig(**base_cfg)
    engine = WONMSleepEngine(model, tok, cfg)
    wt_bg = torch.randint(4, model.lm_head.out_features - 2, (4, 16))
    chat_bg = osw.build_disjoint_chat_bg_prompts(tok, exclude_questions=[], max_prompts=6)
    engine.calibrate_background(wt_bg, chat_bg_prompts=chat_bg, kl_top_k=16)
    return engine, tok, wt_bg


# ---------------------------------------------------------------------------
# 1. Ortho-Sleep Null-Space Projection P_perp & Immutable V_bg
# ---------------------------------------------------------------------------
def test_ortho_sleep_projection_algebra_and_engine_invariants() -> None:
    """Verify P_perp strictly suppresses background energy and preserves immutable V_bg."""
    torch.manual_seed(7)
    d_in, d_out, rank, k_bg = 32, 16, 4, 6
    base_lin = nn.Linear(d_in, d_out, bias=False)
    q_mat, _ = torch.linalg.qr(torch.randn(d_in, k_bg))
    v_bg = q_mat.T.contiguous()  # [k_bg, d_in], orthonormal rows
    s_bg = torch.linspace(4.0, 1.5, k_bg)

    # Compare strong null-space projection (lambda_null=0.001) vs weak (lambda_null=10.0)
    def _proj_bg_ratio(lam: float) -> float:
        w_prot = (s_bg.square() / (s_bg.square() + lam)).contiguous()
        torch.manual_seed(11)
        ad = osw._OrthoLowRankLinearAdapter(
            base_lin, rank=rank, V_prot=v_bg, w_prot=w_prot, init_a_scale=1.0
        )
        a_raw = ad.lora_A.detach().clone()
        a_proj = ad.projected_A().detach()
        raw_bg_e = float((a_raw @ v_bg.T).square().sum().item())
        proj_bg_e = float((a_proj @ v_bg.T).square().sum().item())
        return proj_bg_e / max(1e-12, raw_bg_e)

    ratio_tight = _proj_bg_ratio(1e-3)
    ratio_mid = _proj_bg_ratio(1.0)
    ratio_loose = _proj_bg_ratio(10.0)
    assert ratio_tight < 1e-4
    assert ratio_tight < ratio_mid < ratio_loose

    # End-to-end 2-cycle Ortho-Sleep engine test
    engine, _tok, _wt_bg = _make_small_engine(seed=42)
    v_bg_before = [b.V_bg.clone() for b in engine._ortho_ctrl.bases_in]
    rank_in_c0 = [int(b.V_prot.shape[0]) for b in engine._ortho_ctrl.bases_in]

    wake1 = engine.wake_learn([
        {"q": "Which city hosts Kestrel Bio?", "a": "Kyoto"},
        {"q": "Which pact governs Kyoto?", "a": "Cobalt"},
    ])
    assert wake1["param_delta"] == 0
    sl1 = engine.sleep_consolidate(mode="ortho_sleep")
    assert sl1["param_delta"] == 0
    assert sl1["fp64_finite_verified"] is True
    assert sl1["wake_slots_after_sleep"] == 0
    assert sl1["bg_proj_energy_ratio"] < 0.05

    # Cycle 2: V_bg stays bit-exact while progressive V_mem grows
    wake2 = engine.wake_learn([{"q": "Which port exports Boreal Salt?", "a": "Oslo"}])
    assert wake2["param_delta"] == 0
    sl2 = engine.sleep_consolidate(mode="ortho_sleep")
    assert sl2["param_delta"] == 0
    assert sl2["bg_proj_energy_ratio"] < 0.05
    for li, basis in enumerate(engine._ortho_ctrl.bases_in):
        k0 = v_bg_before[li].shape[0]
        assert torch.equal(basis.V_bg, v_bg_before[li])
        assert torch.equal(basis.V_prot[:k0], v_bg_before[li])
        assert int(basis.V_prot.shape[0]) >= rank_in_c0[li]


# ---------------------------------------------------------------------------
# 2. ZeroBuf Wake-Delta Bayes Factor & 0-Byte Buffer Invariant
# ---------------------------------------------------------------------------
def test_zerobuf_wake_delta_bayes_factor_and_zero_bytes() -> None:
    """Verify exact log-Bayes-factor amplification, plausibility masking, and 0B Wake/Sleep."""
    logits_base = torch.tensor([[4.0, 2.0, 1.0, -2.0, -8.0]], dtype=torch.float32)
    # Token 2 receives a strong Wake boost (novel fact), token 4 is implausible gibberish
    logits_wake = torch.tensor([[3.5, 2.0, 3.3, -1.5, -6.0]], dtype=torch.float32)
    gamma = 1.2
    tau_plaus = math.log(10.0)

    z_wake = F.log_softmax(logits_wake, dim=-1)
    z_base = F.log_softmax(logits_base, dim=-1)
    expected_raw = z_wake + gamma * (z_wake - z_base)
    plaus_mask = z_wake >= (z_wake.max(dim=-1, keepdim=True).values - tau_plaus)

    z_dream = zbuf.contrastive_wake_delta_logits(
        logits_wake, logits_base, gamma=gamma, tau_plaus=tau_plaus
    )
    # Plausible tokens match exact Wake-Delta Bayes factor formula
    assert torch.allclose(z_dream[plaus_mask], expected_raw[plaus_mask], atol=1e-6)
    # Implausible token (index 4) is masked to -inf despite positive wake delta (+2.0)
    assert not bool(plaus_mask[0, 4].item())
    assert math.isinf(float(z_dream[0, 4].item())) and float(z_dream[0, 4].item()) < 0
    # Novel boosted token 2 overtakes base-dominant token 0 under gamma=1.2
    assert int(z_wake.argmax(dim=-1).item()) == 0
    assert int(z_dream.argmax(dim=-1).item()) == 2
    # gamma=0 reduces identically to log_softmax(logits_wake)
    z_naive = zbuf.contrastive_wake_delta_logits(logits_wake, logits_base, gamma=0.0, tau_plaus=tau_plaus)
    assert torch.allclose(z_naive, z_wake, atol=1e-6)

    # End-to-end engine ortho_zerobuf check: strictly 0 stored prompt bytes
    engine, _tok, _wt_bg = _make_small_engine(seed=99)
    wk = engine.wake_learn(
        [{"q": "Which observatory tracks Comet Vesper?", "a": "Atacama"}],
        zero_buffer=True,
    )
    assert wk["stored_prompt_bytes"] == 0
    assert engine.stored_prompt_bytes == 0
    sl = engine.sleep_consolidate(mode="ortho_zerobuf")
    assert sl["stored_prompt_bytes"] == 0
    assert sl["param_delta"] == 0
    assert sl["bg_proj_energy_ratio"] < 0.05


# ---------------------------------------------------------------------------
# 3. 2-Hop REM Gating & Engine REM Consolidation
# ---------------------------------------------------------------------------
def test_2hop_rem_gate_parity_and_engine_rem_sleep() -> None:
    """Verify depth-2 gate_recursive_rem_chain matches rem_sleep_2hop and runs in engine."""
    h1_ok = {"text": "Kyoto", "mean_logp": -0.02, "min_margin": 5.5, "first_margin": 4.0, "mean_entropy": 0.05}
    h2_ok = {"text": "Cobalt", "mean_logp": -0.04, "min_margin": 4.8, "first_margin": 4.8, "mean_entropy": 0.12}

    res = WONMSleepEngine.gate_recursive_rem_chain(
        [h1_ok, h2_ok],
        tau_ancestral_margin=1.0,
        min_logp=-0.35,
        min_margin=2.5,
        max_entropy=0.85,
        max_words=3,
    )
    assert res["accepted"] is True
    assert res["rejection_reason"] is None
    assert res["depth"] == 2
    assert rem2.is_confident_rem_chain(h1_ok, h2_ok, min_logp=-0.35, min_margin=2.5, max_entropy=0.85, min_hop1_margin=1.0)

    # Verify every rejection reason at depth L=2
    cases = [
        (dict(h1_ok, mean_logp=float("nan")), h2_ok, "nonfinite_confidence", False),
        (h1_ok, dict(h2_ok, mean_entropy=-0.01), "negative_entropy", False),
        (dict(h1_ok, text=""), h2_ok, "empty_answer", True),
        (h1_ok, dict(h2_ok, text="one two three four"), "answer_too_long", True),
        (h1_ok, dict(h2_ok, text="Unknown"), "invalid_target", True),
        (h1_ok, dict(h2_ok, text="the Kyoto!"), "repeated_bridge", True),
        (dict(h1_ok, first_margin=0.9), h2_ok, "ancestral_first_margin", True),
        (h1_ok, dict(h2_ok, mean_logp=-0.40), "leaf_mean_logp", True),
        (h1_ok, dict(h2_ok, min_margin=2.4), "leaf_min_margin", True),
        (h1_ok, dict(h2_ok, mean_entropy=0.90), "leaf_mean_entropy", True),
    ]
    for c_h1, c_h2, expected_reason, also_in_rem2 in cases:
        out = gate_recursive_rem_chain(
            [c_h1, c_h2],
            tau_ancestral_margin=1.0,
            min_logp=-0.35,
            min_margin=2.5,
            max_entropy=0.85,
            max_words=3,
        )
        assert out["accepted"] is False, f"Expected reject for {expected_reason}"
        assert out["rejection_reason"] == expected_reason
        if also_in_rem2:
            assert not rem2.is_confident_rem_chain(
                c_h1, c_h2, min_logp=-0.35, min_margin=2.5, max_entropy=0.85, min_hop1_margin=1.0
            )

    # End-to-end CPU `rem_sleep` mode check
    engine, _tok, _wt_bg = _make_small_engine(seed=17)
    engine.wake_learn([
        {"q": "Which city hosts Kestrel Bio?", "a": "Kyoto"},
        {"q": "Which pact governs Kyoto?", "a": "Cobalt"},
    ])
    sl = engine.sleep_consolidate(
        mode="rem_sleep",
        rem_probe_templates=(("pact", "Which sovereign pact governs {b}?"),),
        rem_synthesis_templates={"pact": ("Under which sovereign pact does {a} operate?",)},
    )
    assert sl["mode"] == "rem_sleep"
    assert sl["param_delta"] == 0
    assert sl["bg_proj_energy_ratio"] < 0.05
    assert sl["mode_details"]["n_rem_probed"] == 2


# ---------------------------------------------------------------------------
# 4. 3-Hop Theorem 5 / Corollary 5.1 Recursive Ancestral-Margin Gate
# ---------------------------------------------------------------------------
def test_theorem5_corollary51_recursive_ancestral_gate_and_3seed_replay() -> None:
    """
    Verify Corollary 5.1 multi-hop ancestral gating (depth 3 & depth 4, tau=1.0 vs 3.0)
    AND exact 100% replay agreement against all archived 3-hop SmolLM2 runs.
    """
    h1 = {"text": "Kyoto", "mean_logp": -0.02, "min_margin": 6.5, "first_margin": 6.2, "mean_entropy": 0.04}
    h2 = {"text": "Cobalt", "mean_logp": -0.03, "min_margin": 5.8, "first_margin": 2.4, "mean_entropy": 0.07}
    h3 = {"text": "Shekel", "mean_logp": -0.02, "min_margin": 7.1, "first_margin": 7.1, "mean_entropy": 0.05}
    h4 = {"text": "Mint", "mean_logp": -0.01, "min_margin": 6.9, "first_margin": 6.9, "mean_entropy": 0.04}

    # Under loose tau_ancestral_margin=1.0, weak hop-2 margin (2.4) passes
    loose_3 = WONMSleepEngine.gate_recursive_rem_chain([h1, h2, h3], tau_ancestral_margin=1.0)
    assert loose_3["accepted"] is True
    assert loose_3["depth"] == 3
    assert math.isclose(loose_3["min_ancestral_first_margin"], 2.4)

    # Under Theorem 5 Corollary 5.1 default tau_ancestral_margin=3.0, weak hop-2 is rejected
    tight_3 = WONMSleepEngine.gate_recursive_rem_chain([h1, h2, h3], tau_ancestral_margin=3.0)
    assert tight_3["accepted"] is False
    assert tight_3["rejection_reason"] == "ancestral_first_margin"
    assert tight_3["failed_hop_index"] == 1

    # Arbitrary depth L=4: weak hop-2 fails at index 1; lifting hop-2 above 3.0 accepts
    tight_4_fail = WONMSleepEngine.gate_recursive_rem_chain([h1, h2, h3, h4], tau_ancestral_margin=3.0)
    assert tight_4_fail["accepted"] is False
    assert tight_4_fail["failed_hop_index"] == 1
    assert tight_4_fail["depth"] == 4

    h2_strong = dict(h2, first_margin=3.5)
    tight_4_pass = WONMSleepEngine.gate_recursive_rem_chain([h1, h2_strong, h3, h4], tau_ancestral_margin=3.0)
    assert tight_4_pass["accepted"] is True
    assert tight_4_pass["rejection_reason"] is None

    # Exact 315/315 replay across ALL 3 full-telemetry Theorem-5 3-hop seeds (s42, s123, s777)
    archived_3hop = [
        RESULTS_DIR / "rem_sleep_3hop_smollm2-1.7b_thm5_s42.json",
        RESULTS_DIR / "rem_sleep_3hop_smollm2-1.7b_thm5_s123.json",
        RESULTS_DIR / "rem_sleep_3hop_smollm2-1.7b_thm5_s777.json",
    ]
    total_replayed = 0
    for path in archived_3hop:
        assert path.exists(), f"Missing archived 3-hop artifact: {path}"
        data = json.loads(path.read_text(encoding="utf-8"))
        s3 = data["arms"]["rem_sleep_wonm"]["sleep3_event"]["rem_audit"]
        thr = s3["thresholds"]
        rows = s3["probe_rows"]
        assert len(rows) == 105
        for idx, row in enumerate(rows):
            res = WONMSleepEngine.gate_recursive_rem_chain(
                [row["hop2_confidence"], row["hop3_confidence"]],
                tau_ancestral_margin=float(thr["min_hop2_margin"]),
                min_logp=float(thr["min_logp"]),
                min_margin=float(thr["min_margin"]),
                max_entropy=float(thr["max_entropy"]),
                max_words=3,
                answers=[str(row["c_hat"]), str(row["d_hat"])],
            )
            assert res["accepted"] is bool(row["accepted"]), (
                f"3-hop replay mismatch in {path.name} row {idx}: got {res}, expected {row['accepted']}"
            )
            total_replayed += 1
    assert total_replayed == 315


# ---------------------------------------------------------------------------
# 5. Multi-Schema Blind REM Router: Synthetic Tie-Breaks + Exact 140/140 Replay
# ---------------------------------------------------------------------------
def test_multi_schema_rem_tie_breaking_and_rejection_precedence() -> None:
    """Verify every sort-key tie-breaker and rejection reason in route_multi_schema_rem."""
    h1_ok = {"text": "Firth Grids", "mean_logp": -0.01, "min_margin": 8.0, "first_margin": 9.0, "mean_entropy": 0.01}

    # 1. Empty text loses even with lower entropy
    r_empty = route_multi_schema_rem(
        {
            "venture": {"text": "", "mean_logp": -0.01, "min_margin": 9.0, "first_margin": 9.0, "mean_entropy": 0.001},
            "landmark": {"text": "Alloy", "mean_logp": -0.05, "min_margin": 4.0, "first_margin": 4.0, "mean_entropy": 0.20},
        },
        hop1_conf=h1_ok,
        tie_order=DEFAULT_MULTI_SCHEMA_TIE_ORDER,
    )
    assert r_empty["winner_schema"] == "landmark"
    assert r_empty["runner_up_schema"] == "venture"
    assert r_empty["entropy_gap"] is None  # runner-up has empty text
    assert r_empty["accepted"] is True

    # 2. Equal entropy -> higher mean_logp wins
    r_logp = route_multi_schema_rem(
        {
            "botany": {"text": "Moss", "mean_logp": -0.10, "min_margin": 4.0, "first_margin": 4.0, "mean_entropy": 0.10},
            "astronomy": {"text": "NX-404", "mean_logp": -0.04, "min_margin": 4.0, "first_margin": 4.0, "mean_entropy": 0.10},
        },
        hop1_conf=h1_ok,
        tie_order=DEFAULT_MULTI_SCHEMA_TIE_ORDER,
    )
    assert r_logp["winner_schema"] == "astronomy"
    assert r_logp["accepted"] is True

    # 3. Equal entropy & logp -> higher min_margin wins
    r_margin = route_multi_schema_rem(
        {
            "venture": {"text": "Lumen", "mean_logp": -0.05, "min_margin": 3.5, "first_margin": 4.0, "mean_entropy": 0.10},
            "symphony": {"text": "Odeon", "mean_logp": -0.05, "min_margin": 5.2, "first_margin": 4.0, "mean_entropy": 0.10},
        },
        hop1_conf=h1_ok,
        tie_order=DEFAULT_MULTI_SCHEMA_TIE_ORDER,
    )
    assert r_margin["winner_schema"] == "symphony"

    # 4. Exact tie on all metrics -> canonical tie_order breaks tie
    r_order = route_multi_schema_rem(
        {
            "astronomy": {"text": "NX-404", "mean_logp": -0.05, "min_margin": 4.0, "first_margin": 4.0, "mean_entropy": 0.10},
            "landmark": {"text": "Alloy", "mean_logp": -0.05, "min_margin": 4.0, "first_margin": 4.0, "mean_entropy": 0.10},
        },
        hop1_conf=h1_ok,
        tie_order=DEFAULT_MULTI_SCHEMA_TIE_ORDER,
    )
    assert r_order["winner_schema"] == "landmark"
    assert r_order["candidate_scores"]["landmark"]["rank"] == 1
    assert r_order["candidate_scores"]["astronomy"]["rank"] == 2
    assert r_order["candidate_scores"]["astronomy"]["rejection_reason"] == "lower_router_rank"

    # 5. strict_finite=True raises FloatingPointError; default flags nonfinite_confidence
    bad_cand = {"venture": {"text": "Lumen", "mean_logp": float("nan"), "min_margin": 4.0, "first_margin": 4.0, "mean_entropy": 0.10}}
    r_nf = route_multi_schema_rem(bad_cand, hop1_conf=h1_ok)
    assert r_nf["accepted"] is False and r_nf["rejection_reason"] == "nonfinite_confidence"
    with pytest.raises(FloatingPointError):
        route_multi_schema_rem(bad_cand, hop1_conf=h1_ok, strict_finite=True)

    # 6. All gate rejection reasons
    good_c = {"text": "Lumen Array", "mean_logp": -0.05, "min_margin": 5.0, "first_margin": 5.0, "mean_entropy": 0.10}
    gate_checks = [
        (h1_ok, dict(good_c, mean_entropy=-0.01), "negative_entropy"),
        (h1_ok, dict(good_c, text="   "), "empty_answer"),
        (h1_ok, dict(good_c, text="a b c d e"), "answer_too_long"),
        (h1_ok, dict(good_c, text="unassigned"), "invalid_target"),
        (h1_ok, dict(good_c, text="Firth Grids"), "repeated_bridge"),
        (dict(h1_ok, first_margin=0.5), good_c, "hop1_first_margin"),
        (h1_ok, dict(good_c, mean_logp=-0.50), "hop2_mean_logp"),
        (h1_ok, dict(good_c, min_margin=2.0), "hop2_min_margin"),
        (h1_ok, dict(good_c, mean_entropy=0.95), "hop2_mean_entropy"),
    ]
    for c_h1, c_h2, expected_reason in gate_checks:
        out = route_multi_schema_rem({"venture": c_h2}, hop1_conf=c_h1)
        assert out["accepted"] is False
        assert out["rejection_reason"] == expected_reason


def test_exact_140_of_140_replay_on_5schema_s123_and_s777() -> None:
    """
    Exact 140/140 replay agreement of `WONMSleepEngine.route_multi_schema_rem` on
    both full-telemetry 5-schema natural-language blind REM artifacts (s123 & s777).
    """
    seed_files = [
        RESULTS_DIR / "rem_sleep_natural_5schema_smollm2-1.7b_s123.json",
        RESULTS_DIR / "rem_sleep_natural_5schema_smollm2-1.7b_s777.json",
    ]
    total_probes = 0
    matched_probes = 0

    for path in seed_files:
        assert path.exists(), f"Missing 5-schema artifact: {path}"
        data = json.loads(path.read_text(encoding="utf-8"))
        rem_audit = data["arms"]["rem_sleep_wonm"]["sleep_events"][1]["rem_audit"]
        tie_order = list(rem_audit["router_tie_order"])
        probe_rows = rem_audit["probe_rows"]
        assert len(probe_rows) == 70

        for idx, row in enumerate(probe_rows):
            # Strip rank/rejection labels before routing so there is zero leakage
            raw_candidates: dict[str, dict[str, Any]] = {}
            for sid, sc in row["candidate_scores"].items():
                raw_candidates[sid] = {
                    "text": sc["text"],
                    "mean_logp": sc["mean_logp"],
                    "min_margin": sc["min_margin"],
                    "first_margin": sc["first_margin"],
                    "mean_entropy": sc["mean_entropy"],
                }
            thr = row["thresholds"]
            res = WONMSleepEngine.route_multi_schema_rem(
                raw_candidates,
                hop1_conf=row["hop1_confidence"],
                min_logp=float(thr["min_logp"]),
                min_margin=float(thr["min_margin"]),
                max_entropy=float(thr["max_entropy"]),
                min_hop1_margin=float(thr["min_hop1_margin"]),
                tie_order=tie_order,
                strict_finite=True,
            )

            assert res["winner_schema"] == row["winner_schema"], (
                f"{path.name} probe {idx}: winner mismatch {res['winner_schema']} != {row['winner_schema']}"
            )
            assert res["runner_up_schema"] == row["runner_up_schema"], (
                f"{path.name} probe {idx}: runner_up mismatch {res['runner_up_schema']} != {row['runner_up_schema']}"
            )
            assert res["accepted"] is bool(row["accepted"]), (
                f"{path.name} probe {idx}: accepted mismatch {res['accepted']} != {row['accepted']}"
            )
            assert res["rejection_reason"] == row["rejection_reason"], (
                f"{path.name} probe {idx}: rejection mismatch {res['rejection_reason']} != {row['rejection_reason']}"
            )
            if row["entropy_gap"] is None:
                assert res["entropy_gap"] is None
            else:
                assert res["entropy_gap"] is not None
                assert math.isclose(res["entropy_gap"], float(row["entropy_gap"]), rel_tol=1e-12, abs_tol=1e-12)

            # Verify every single schema candidate's rank & rejection codes match bit-for-bit
            for sid, orig_sc in row["candidate_scores"].items():
                got_sc = res["candidate_scores"][sid]
                assert got_sc["rank"] == orig_sc["rank"]
                assert got_sc["gate_rejection_reason"] == orig_sc["gate_rejection_reason"]
                assert got_sc["rejection_reason"] == orig_sc["rejection_reason"]

            total_probes += 1
            matched_probes += 1

    assert total_probes == 140
    assert matched_probes == 140


# ---------------------------------------------------------------------------
# 6. Red-Team P1 Hardening: Span Guards, Thresholds, Nonfinite Wake, LR & RMS Parity
# ---------------------------------------------------------------------------
def test_p1_rem_span_guards_thresholds_unique_ids_and_bridge_requirement() -> None:
    """Verify thinking-tag rejection, finite thresholds, span binding, unique IDs, and bridge requirement."""
    h1_ok = {"text": "Kyoto", "mean_logp": -0.02, "min_margin": 6.0, "first_margin": 5.5, "mean_entropy": 0.05}
    h2_ok = {"text": "Cobalt", "mean_logp": -0.03, "min_margin": 6.2, "first_margin": 4.2, "mean_entropy": 0.06}

    # 1. Opening, closing, and paired thinking tags rejected in BOTH recursive and multi-schema helpers
    for bad_tag in ("<think>Cobalt", "Cobalt</think>", "<think>x</think>Cobalt"):
        r_rec = gate_recursive_rem_chain([h1_ok, dict(h2_ok, text=bad_tag)], tau_ancestral_margin=3.0)
        assert r_rec["accepted"] is False and r_rec["rejection_reason"] == "thinking_tag"
        r_ms = route_multi_schema_rem({"venture": dict(h2_ok, text=bad_tag)}, hop1_conf=h1_ok)
        assert r_ms["accepted"] is False and r_ms["rejection_reason"] == "thinking_tag"

    # 2. Nonfinite thresholds (e.g., NaN ancestor cutoff) raise ValueError
    for kw in (
        {"tau_ancestral_margin": float("nan")},
        {"min_logp": float("inf")},
        {"min_margin": float("nan")},
        {"max_entropy": float("nan")},
    ):
        with pytest.raises(ValueError):
            gate_recursive_rem_chain([dict(h1_ok, first_margin=0.0), h2_ok], **kw)
    with pytest.raises(ValueError):
        route_multi_schema_rem({"venture": h2_ok}, hop1_conf=h1_ok, min_margin=float("nan"))

    # 3. Replacement answers conflicting with decoded span text raise ValueError
    with pytest.raises(ValueError):
        gate_recursive_rem_chain([h1_ok, h2_ok], answers=["Kyoto", "OtherTarget"])

    # 4. Duplicate schema IDs raise ValueError instead of silently overwriting winner
    with pytest.raises(ValueError):
        route_multi_schema_rem(
            [("venture", h2_ok), ("venture", dict(h2_ok, text="Alt", mean_entropy=0.20))],
            hop1_conf=h1_ok,
        )

    # 5. Missing hop1 bridge fails closed unless allow_candidate_only=True is explicit
    r_no_bridge = route_multi_schema_rem({"venture": h2_ok}, hop1_conf=None)
    assert r_no_bridge["accepted"] is False
    assert r_no_bridge["rejection_reason"] == "missing_hop1_bridge"
    assert r_no_bridge["routing_mode"] == "joint_bridge"
    r_cand_only = route_multi_schema_rem({"venture": h2_ok}, hop1_conf=None, allow_candidate_only=True)
    assert r_cand_only["accepted"] is True
    assert r_cand_only["routing_mode"] == "candidate_only"

    # 6. Nonfinite rival cannot be silently ignored
    r_nf_rival = route_multi_schema_rem(
        {
            "venture": h2_ok,
            "landmark": {"text": "Alloy", "mean_logp": -0.05, "min_margin": float("nan"), "first_margin": 4.0, "mean_entropy": 0.1},
        },
        hop1_conf=h1_ok,
        strict_finite=False,
    )
    assert r_nf_rival["accepted"] is False
    assert r_nf_rival["rejection_reason"] == "nonfinite_confidence"
    with pytest.raises(FloatingPointError):
        route_multi_schema_rem(
            {
                "venture": h2_ok,
                "landmark": {"text": "Alloy", "mean_logp": -0.05, "min_margin": float("nan"), "first_margin": 4.0, "mean_entropy": 0.1},
            },
            hop1_conf=h1_ok,
            strict_finite=True,
        )


def test_p1_subject_extractor_budget_nonfinite_wake_lr_and_rms_cutoff(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify 140/140 subject-extractor parity, 12-token budget, nonfinite Wake rollback, unified LR, and RMS cutoff."""
    # 1. Exact subject-extractor parity across all 140 archived 5-schema probes + 12-token default budget
    assert WONMUnifiedConfig().rem_max_new_tokens == 12
    for seed in (123, 777):
        data = json.loads((RESULTS_DIR / f"rem_sleep_natural_5schema_smollm2-1.7b_s{seed}.json").read_text(encoding="utf-8"))
        rows = data["arms"]["rem_sleep_wonm"]["sleep_events"][1]["rem_audit"]["probe_rows"]
        for row in rows:
            q1 = row["q1"]
            nat = rem_nat.extract_subject_from_cycle1_prompt(q1)
            if nat is not None:
                assert unified._extract_subject_generic(q1) == nat
    assert unified._extract_subject_generic("In which city is Kestrel Bio headquartered?") == "Kestrel Bio"

    # 2. Ridge boundary parity with ortho_sleep_wonm.py: finite lambda_null >= 0.0 allowed
    #    (0.0 = exact orthogonal projection), while NaN / +/-inf / negative raise ValueError.
    model, tok = unified._make_cpu_test_model()
    for bad_lam in (float("nan"), float("inf"), float("-inf"), -0.01):
        with pytest.raises(ValueError):
            WONMSleepEngine(model, tok, WONMUnifiedConfig(lambda_null=bad_lam))
    eng_zero, _tok_z, _wt_z = _make_small_engine(seed=54, lambda_null=0.0)
    assert eng_zero.cfg.lambda_null == 0.0
    for basis in eng_zero._ortho_ctrl.bases_in + eng_zero._ortho_ctrl.bases_dn:
        assert torch.equal(basis.w_prot, (basis.S_prot > 0).to(basis.S_prot.dtype))
    eng_zero.wake_learn([{"q": "Which city hosts Kestrel Bio?", "a": "Kyoto"}])
    sl_zero = eng_zero.sleep_consolidate(mode="ortho_sleep")
    assert sl_zero["param_delta"] == 0
    assert sl_zero["bg_proj_energy_ratio"] < 1e-6

    # 3. Nonfinite Wake loss raises BEFORE publishing counters or prompts (atomic rollback)
    engine, _tok, _wt = _make_small_engine(seed=55)
    monkeypatch.setattr(
        engine._ortho_ctrl,
        "learn_example",
        lambda *a, **kw: {"loss_before": float("nan"), "loss_after": float("nan"), "n_claimed": 0},
    )
    with pytest.raises(FloatingPointError):
        engine.wake_learn([{"q": "Which city hosts Kestrel Bio?", "a": "Kyoto"}], zero_buffer=False)
    assert engine.wake_examples_total == 0
    assert engine.stored_prompt_bytes == 0
    assert engine._unlabeled_rem_questions == []

    # 4. Unified resolved LR in ortho_zerobuf when auto_scale_sleep_lr=False
    engine_lr, _tok2, _wt2 = _make_small_engine(seed=66, auto_scale_sleep_lr=False, sleep_lr=2e-4)
    seen_lrs: list[float] = []
    orig_adamw = torch.optim.AdamW

    def _spy_adamw(params, *args, **kwargs):
        if "lr" in kwargs:
            seen_lrs.append(float(kwargs["lr"]))
        return orig_adamw(params, *args, **kwargs)

    monkeypatch.setattr(torch.optim, "AdamW", _spy_adamw)
    engine_lr.wake_learn([{"q": "Which city hosts Kestrel Bio?", "a": "Kyoto"}], zero_buffer=True)
    sl_zb = engine_lr.sleep_consolidate(mode="ortho_zerobuf")
    assert seen_lrs, "Expected AdamW to be invoked during ortho_zerobuf"
    assert math.isclose(seen_lrs[-1], 2e-4, rel_tol=1e-6, abs_tol=1e-12)
    assert math.isclose(sl_zb["optimizer_sleep_lr"], 2e-4, rel_tol=1e-6, abs_tol=1e-12)
    assert math.isclose(sl_zb["eff_sleep_lr"], 2e-4, rel_tol=1e-6, abs_tol=1e-12)
    # Restore AdamW cleanly before next checks
    monkeypatch.undo()

    # 5. Prompt-only Wake allocator & depth-3 config wiring
    engine_po, _tok3, _wt3 = _make_small_engine(seed=77, wake_prompt_only_select=True)
    assert isinstance(engine_po._ortho_ctrl, rem2.PromptOnlyWakeMixin)
    wk_po = engine_po.wake_learn([{"q": "Which city hosts Kestrel Bio?", "a": "Kyoto"}])
    assert wk_po["total_claimed_slots"] > 0
    h1 = {"text": "Kyoto", "mean_logp": -0.02, "min_margin": 6.0, "first_margin": 5.5, "mean_entropy": 0.05}
    h2 = {"text": "Cobalt", "mean_logp": -0.02, "min_margin": 6.0, "first_margin": 2.0, "mean_entropy": 0.05}
    h3 = {"text": "Shekel", "mean_logp": -0.02, "min_margin": 6.0, "first_margin": 6.0, "mean_entropy": 0.05}
    g_cfg = engine_po.gate_recursive_from_config([h1, h2, h3])
    assert g_cfg["accepted"] is False and g_cfg["rejection_reason"] == "ancestral_first_margin"

    # 6. Per-projection RMS cutoff matches ortho_sleep_wonm.py (tiny delta_sq <= 1e-18 skipped -> 0.0)
    engine_rms, tok_r, _wt_r = _make_small_engine(seed=88)
    for b_in, b_dn in zip(engine_rms._ortho_ctrl.bases_in, engine_rms._ortho_ctrl.bases_dn):
        b_in.R_bg = torch.zeros_like(b_in.R_bg)
        b_in.R_bg[0, 0] = 1000.0
        b_dn.R_bg = torch.zeros_like(b_dn.R_bg)
        b_dn.R_bg[0, 0] = 1000.0
    # Zero optimizer step & tiny 1e-10 projected delta -> skipped by delta_sq > 1e-18 cutoff
    orig_proj_a = osw._OrthoLowRankLinearAdapter.projected_A

    def _tiny_a(self_ad):
        with torch.no_grad():
            self_ad.lora_B.zero_()
            self_ad.lora_B[0, 0] = 1.0
        out = torch.zeros_like(self_ad.lora_A)
        out[0, 0] = 1e-10
        return out

    monkeypatch.setattr(osw._OrthoLowRankLinearAdapter, "projected_A", _tiny_a)
    monkeypatch.setattr(torch.optim.AdamW, "step", lambda self_opt, *a, **k: None)
    inp_r, lbl_r, _ = unified._answer_pair(tok_r, wsv2.make_qa_prompt(tok_r, "Which city hosts Kestrel Bio?"), "Kyoto")
    res_tiny = engine_rms._run_ortho_adapter_sleep_on_pairs([(inp_r, lbl_r)], seed=88, epochs=1)
    assert res_tiny["bg_proj_energy_ratio"] == 0.0
    _ = orig_proj_a
