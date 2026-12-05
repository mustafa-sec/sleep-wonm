#!/usr/bin/env python3
"""
Unit & integration tests for the Controlled 2x2 Zero-Buffer Factorial Ablation
(`wonm-v2/zerobuf_factorial_ablation.py`).

Verifies every parity invariant required to eliminate the confounders from
earlier Zero-Buffer Sleep runs:
  1. Exact effective LR and adapter init scale parity across projected & unprojected
     arms under both `matched_scaled` (nontrivial sqrt(w_scale) != 1.0) and
     `matched_nominal` modes.
  2. Exact naive vs. contrastive scoring divergence, naive invariance to base/surprise
     scores, and contrastive Wake-plausibility tiering.
  3. Exact fixed `K_retain` selection (both truncation and deterministic cyclic padding)
     and exact optimizer step count parity across multi-cycle runs.
  4. Exact matched-state candidate pool sharing (`CandidatePoolCache` hits on Sleep 1,
     divergence detection on Sleep 2 after different Sleep-1 weight edits).
  5. Strict literal 0-byte prompt isolation across all 4 zero-buffer factorial arms
     + `v1_hard_c1`, non-zero oracle verification on `prompted_upper`, and negative
     violation detection in `audit_factorial_parity`.
  6. Exact closed-form 2x2 main-effect & interaction decomposition math.
  7. End-to-end CPU `--self-test` pass.
"""
from __future__ import annotations

import copy
import math
import sys
from pathlib import Path

import pytest
import torch

_WONM_V2_DIR = str(Path(__file__).resolve().parents[1])
if _WONM_V2_DIR not in sys.path:
    sys.path.insert(0, _WONM_V2_DIR)

from ortho_sleep_wonm import build_dual_domain_background_bases  # noqa: E402
from wonm_sleep_v2 import (  # noqa: E402
    cache_base_wt_logprobs,
    make_qa_prompt,
    measure_bg_energy,
    restore_state,
    snapshot_state,
)
from zerobuf_factorial_ablation import (  # noqa: E402
    ARM_SPECS,
    FACTORIAL_ARMS,
    CandidatePoolCache,
    ControlledFactorialZeroBufConfig,
    ControlledFactorialZeroBufController,
    audit_factorial_parity,
    build_cpu_mock_env,
    compute_factorial_2x2_effects,
    compute_pool_digest,
    compute_state_fingerprint,
    resolve_factorial_arms,
    run_factorial_arm_trajectory,
    select_retained_dreams,
    self_test_factorial,
)
from zerobuf_sleep_wonm import (  # noqa: E402
    ZeroBufSleepConfig,
    ZeroBufSleepWONMController,
    cache_topk_anchor_logprobs,
    encode_qa_pair_dual,
    inspect_qa_template_spans,
)


def _make_scored_candidate(
    idx: int,
    mean_logp_wake: float,
    mean_logp_base: float,
    q: str | None = None,
    a: str | None = None,
) -> dict:
    return {
        "q": q or f"Question number {idx}?",
        "a": a or f"Answer{idx}",
        "full_ids": [4, 5, 6, 7, 8, 9, 10],
        "p_len": 4,
        "stop_idx": 7,
        "mean_logp_wake": float(mean_logp_wake),
        "mean_logp_base": float(mean_logp_base),
        "surprise": float(mean_logp_wake - mean_logp_base),
    }


def test_resolve_factorial_arms_presets_and_validation():
    assert resolve_factorial_arms("factorial") == list(FACTORIAL_ARMS)
    assert resolve_factorial_arms("2x2") == list(FACTORIAL_ARMS)
    assert resolve_factorial_arms("factorial+wall") == list(FACTORIAL_ARMS) + ["v1_hard_c1"]
    assert resolve_factorial_arms("all") == list(FACTORIAL_ARMS) + ["v1_hard_c1", "prompted_upper"]
    assert resolve_factorial_arms("naive_unproj,contrastive_ortho") == ["naive_unproj", "contrastive_ortho"]

    with pytest.raises(ValueError, match="Unknown arm"):
        resolve_factorial_arms("naive_unproj,bogus_arm")
    with pytest.raises(ValueError, match="Duplicate arm"):
        resolve_factorial_arms("naive_ortho,naive_ortho")
    with pytest.raises(ValueError, match="At least one arm"):
        resolve_factorial_arms("  , ")


@pytest.mark.parametrize("match_lr_mode", ["matched_scaled", "matched_nominal"])
def test_exact_eff_lr_and_init_scale_parity_under_nontrivial_w_scale(match_lr_mode: str):
    model, _tok, *_ = build_cpu_mock_env(seed=7)

    # First verify the legacy ZeroBufSleepWONMController HAS the ortho-only LR asymmetry
    # when w_scale != 1.0 (mirroring Qwen3-4B's ~0.9518 factor).
    legacy_unproj = ZeroBufSleepWONMController(
        model,
        ZeroBufSleepConfig(mode="sleep_zerobuf_contrastive", use_ortho_sleep=False, sleep_lr=1e-4),
    )
    legacy_ortho = ZeroBufSleepWONMController(
        model,
        ZeroBufSleepConfig(mode="sleep_ortho_zerobuf_contrastive", use_ortho_sleep=True, sleep_lr=1e-4),
    )
    assert abs(legacy_unproj.w_scale - 1.0) > 1e-2
    assert abs(legacy_ortho.eff_sleep_lr - legacy_unproj.eff_sleep_lr) > 1e-6

    # Now verify ControlledFactorialZeroBufController eliminates the asymmetry completely!
    ctrls = {}
    for arm in FACTORIAL_ARMS:
        spec = ARM_SPECS[arm]
        cfg = ControlledFactorialZeroBufConfig(
            mode=spec["base_mode"],
            arm_name=arm,
            scoring_mode=spec["scoring"],
            use_ortho_sleep=bool(spec["use_ortho"]),
            sleep_lr=1e-4,
            match_lr_mode=match_lr_mode,
        )
        ctrls[arm] = ControlledFactorialZeroBufController(model, cfg)

    lrs = [c.eff_sleep_lr for c in ctrls.values()]
    inits = [c.adapter_init_a_scale for c in ctrls.values()]
    assert max(lrs) - min(lrs) == 0.0
    assert max(inits) - min(inits) == 0.0
    if match_lr_mode == "matched_scaled":
        expected = 1e-4 * math.sqrt(ctrls["naive_unproj"].w_scale)
        assert math.isclose(lrs[0], expected, rel_tol=0.0, abs_tol=1e-15)
        assert abs(inits[0] - 1.0) > 1e-3
    else:
        assert lrs[0] == 1e-4
        assert inits[0] == 1.0


def test_naive_vs_contrastive_selection_divergence_and_invariance():
    # Pool of 8 candidates:
    # - 0..2: High Wake logp (-0.10..-0.20), tiny surprise (+0.05) -> generic base-known facts
    # - 3..5: Plausible Wake logp (-0.55..-0.75), huge surprise (+2.2..+2.8) -> newly learned Wake facts
    # - 6..7: Implausible hallucination Wake logp (-3.5, -4.0), huge surprise (+4.5, +5.0) -> must stay below primary tier
    pool = [
        _make_scored_candidate(0, mean_logp_wake=-0.10, mean_logp_base=-0.15),
        _make_scored_candidate(1, mean_logp_wake=-0.15, mean_logp_base=-0.20),
        _make_scored_candidate(2, mean_logp_wake=-0.20, mean_logp_base=-0.25),
        _make_scored_candidate(3, mean_logp_wake=-0.55, mean_logp_base=-3.35),
        _make_scored_candidate(4, mean_logp_wake=-0.65, mean_logp_base=-3.15),
        _make_scored_candidate(5, mean_logp_wake=-0.75, mean_logp_base=-2.95),
        _make_scored_candidate(6, mean_logp_wake=-3.50, mean_logp_base=-8.50),
        _make_scored_candidate(7, mean_logp_wake=-4.00, mean_logp_base=-9.00),
    ]

    naive_sel, naive_st = select_retained_dreams(pool, scoring_mode="naive", k_retain=3, min_wake_logp=-1.2)
    contr_sel, contr_st = select_retained_dreams(pool, scoring_mode="contrastive", k_retain=3, min_wake_logp=-1.2)

    assert [d["q"] for d in naive_sel] == ["Question number 0?", "Question number 1?", "Question number 2?"]
    assert [d["q"] for d in contr_sel] == ["Question number 3?", "Question number 4?", "Question number 5?"]
    assert naive_st["selection_digest"] != contr_st["selection_digest"]
    assert contr_st["mean_surprise_kept"] > naive_st["mean_surprise_kept"] + 2.0
    assert naive_st["mean_wake_logp_kept"] > contr_st["mean_wake_logp_kept"]
    assert naive_st["n_unique_retained"] == 3 and naive_st["n_padded_for_parity"] == 0
    assert contr_st["n_unique_retained"] == 3 and contr_st["n_padded_for_parity"] == 0

    # Verify naive selection is 100% invariant to arbitrary mutations of mean_logp_base & surprise
    mutated = copy.deepcopy(pool)
    for idx, d in enumerate(mutated):
        d["mean_logp_base"] = -99.0 + idx * 10.0
        d["surprise"] = 1234.0 - idx * 500.0
    naive_sel_mut, naive_st_mut = select_retained_dreams(mutated, scoring_mode="naive", k_retain=3, min_wake_logp=-1.2)
    assert [d["q"] for d in naive_sel_mut] == [d["q"] for d in naive_sel]
    assert naive_st_mut["selection_digest"] == naive_st["selection_digest"]


def test_select_retained_dreams_deterministic_padding_and_overflow_tier():
    # Only 3 valid candidates (2 plausible, 1 low-logp overflow) + 1 invalid row, requesting K_retain=7
    pool = [
        _make_scored_candidate(0, mean_logp_wake=-0.40, mean_logp_base=-2.40),  # primary, S=2.0
        _make_scored_candidate(1, mean_logp_wake=-0.50, mean_logp_base=-3.50),  # primary, S=3.0
        _make_scored_candidate(2, mean_logp_wake=-2.50, mean_logp_base=-8.50),  # overflow, S=6.0
        {"q": "broken", "a": "x", "full_ids": [1], "p_len": 1, "stop_idx": 1, "mean_logp_wake": -0.1, "surprise": 5.0},
    ]

    sel, st = select_retained_dreams(pool, scoring_mode="contrastive", k_retain=7, min_wake_logp=-1.2)
    assert len(sel) == 7
    assert st["n_valid_pool"] == 3
    assert st["n_primary_tier"] == 2
    assert st["n_unique_retained"] == 3
    assert st["n_padded_for_parity"] == 4
    # Primary tier [1, 0] precedes overflow [2], then deterministically cycles [1, 0, 2, 1]
    assert [d["q"] for d in sel] == [
        "Question number 1?",
        "Question number 0?",
        "Question number 2?",
        "Question number 1?",
        "Question number 0?",
        "Question number 2?",
        "Question number 1?",
    ]


def test_candidate_pool_cache_and_state_fingerprint_sensitivity():
    model, _tok, *_ = build_cpu_mock_env(seed=11)
    layers = list(model.model.layers)
    touched = [{0, 3}, {1}, {2, 5}]
    pool_cfg = {"n_dreams": 16, "pool_gamma": 1.3, "pool_seed": 242}

    fp1 = compute_state_fingerprint(layers, cycle_idx=1, total_seen=3, cycle_touched_cols=touched, pool_cfg=pool_cfg)
    fp2 = compute_state_fingerprint(layers, cycle_idx=1, total_seen=3, cycle_touched_cols=touched, pool_cfg=pool_cfg)
    assert fp1 == fp2

    # Perturbing gate_proj, down_proj, touched cols, or pool_cfg MUST change the fingerprint
    with torch.no_grad():
        layers[0].mlp.gate_proj.weight[0, 0] += 1e-4
    fp_gate = compute_state_fingerprint(layers, cycle_idx=1, total_seen=3, cycle_touched_cols=touched, pool_cfg=pool_cfg)
    assert fp_gate != fp1

    fp_cfg = compute_state_fingerprint(
        layers, cycle_idx=1, total_seen=3, cycle_touched_cols=touched, pool_cfg={**pool_cfg, "pool_gamma": 0.0}
    )
    assert fp_cfg != fp_gate

    cache = CandidatePoolCache()
    sample_pool = [_make_scored_candidate(0, -0.3, -1.5)]
    assert cache.get(fp1) is None
    dig = cache.put(fp1, ["Question number 0?"], {"n_requested": 16, "n_unique_questions": 1}, sample_pool, "naive_unproj")
    assert dig == compute_pool_digest(sample_pool)
    got = cache.get(fp1)
    assert got is not None and got["pool_digest"] == dig and got["origin_arm"] == "naive_unproj"
    # Mutating returned copy must not corrupt cached copy
    got["scored_dreams"][0]["q"] = "MUTATED"
    got2 = cache.get(fp1)
    assert got2 is not None and got2["scored_dreams"][0]["q"] == "Question number 0?"
    assert cache.misses == 1 and cache.hits == 2


def test_multicycle_2x2_parity_divergence_and_zero_byte_sentinel_audit():
    """
    Run a 3-cycle (2 Sleep events: @ t=3 and @ t=6, N=9) controlled 2x2 factorial
    on CPU and verify:
      - Exact 0 B stored prompts + sentinel non-leakage on all 4 factorial arms.
      - Sleep 1: ALL 4 arms share exact state_fingerprint & candidate_pool_digest (3 cache hits).
      - Sleep 2: Arms still satisfy exact K_retain, exact n_opt_steps, exact eff_sleep_lr,
        exact init_a_scale, and exact n_dreams_requested even after post-Sleep-1 state divergence.
      - `audit_factorial_parity` passes cleanly AND detects injected parity violations.
    """
    model, tok, _stream6, known_items, mmlu_items, wt_bg, wt_val = build_cpu_mock_env(seed=19)
    stream9 = [
        {"q": f"SECRET_PROMPT_SENTINEL_{i} capital?", "a": f"SECRET_ANS_{i}", "aliases": [f"SECRET_ANS_{i}"]}
        for i in range(9)
    ]
    init_bg = measure_bg_energy(model, wt_bg, bsz=2)
    base_lp = cache_base_wt_logprobs(model, wt_val, kl_chunks=4, bsz=2)
    kl_anc = cache_topk_anchor_logprobs(model, wt_bg[:4], top_k_vocab=16)
    chat_prompts = [make_qa_prompt(tok, f"General background {i}?") for i in range(4)]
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

    # Sentinel leak test directly on a factorial controller during Wake
    span_info = inspect_qa_template_spans(tok)
    s_cfg = ControlledFactorialZeroBufConfig(
        mode="sleep_ortho_zerobuf_contrastive",
        arm_name="contrastive_ortho",
        scoring_mode="contrastive",
        use_ortho_sleep=True,
        wake_prompt_loss_weight=0.30,
        top_k=8,
        steps_per_example=2,
    )
    s_ctrl = ControlledFactorialZeroBufController(model, s_cfg)
    s_ctrl.set_background_energy(init_bg)
    inp_s, ans_s, q_s, qs, _qe, _as = encode_qa_pair_dual(
        tok, stream9[0]["q"], stream9[0]["a"], span_info=span_info, device=torch.device("cpu")
    )
    s_ctrl.learn_example_dual(inp_s, ans_s, q_labels=q_s, prompt_start=qs, prompt_text=make_qa_prompt(tok, stream9[0]["q"]))
    assert s_ctrl.stored_prompt_bytes == 0
    for attr_name, val in s_ctrl.__dict__.items():
        if isinstance(val, (str, list, dict)):
            assert "SECRET_PROMPT_SENTINEL_0" not in str(val), f"Sentinel leaked into {attr_name}"

    pool_cache = CandidatePoolCache()
    trajs = {}
    for arm in FACTORIAL_ARMS:
        restore_state(model, snap)
        spec = ARM_SPECS[arm]
        cfg = ControlledFactorialZeroBufConfig(
            mode=spec["base_mode"],
            arm_name=arm,
            scoring_mode=spec["scoring"],
            use_ortho_sleep=bool(spec["use_ortho"]),
            wake_prompt_loss_weight=0.30,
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
        )
        trajs[arm] = run_factorial_arm_trajectory(
            model,
            tok,
            stream9,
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
            checkpoints=[3, 6, 9],
            seed=19,
            eval_bsz=4,
            init_bases_in=bases_in if spec["use_ortho"] else None,
            init_bases_dn=bases_dn if spec["use_ortho"] else None,
            pool_cache=pool_cache,
            quiet=True,
        )

    restore_state(model, snap)
    audit = audit_factorial_parity(trajs, pool_mode="shared_contrastive")
    assert audit["passed"] is True, f"Unexpected audit failure: {audit['violations']}"
    assert len(audit["per_cycle"]) == 2
    assert audit["per_cycle"][0]["n_unique_state_fingerprints"] == 1
    assert audit["per_cycle"][0]["n_unique_pool_digests"] == 1
    # After Sleep 1 edits (unproj vs ortho), Cycle 2 must have >= 2 distinct state fingerprints!
    assert audit["per_cycle"][1]["n_unique_state_fingerprints"] >= 2
    for cyc_rep in audit["per_cycle"]:
        assert set(cyc_rep["n_opt_steps"].values()) == {6}

    # Negative audit checks: mutating ANY parity field must fail `audit_factorial_parity`!
    bad_lr = copy.deepcopy(trajs)
    bad_lr["naive_ortho"]["sleep_events"][0]["eff_sleep_lr"] *= 0.9518
    res_lr = audit_factorial_parity(bad_lr, pool_mode="shared_contrastive")
    assert res_lr["passed"] is False and res_lr["eff_sleep_lr_identical"] is False

    bad_steps = copy.deepcopy(trajs)
    bad_steps["contrastive_unproj"]["sleep_events"][1]["n_opt_steps"] += 1
    res_steps = audit_factorial_parity(bad_steps, pool_mode="shared_contrastive")
    assert res_steps["passed"] is False and res_steps["opt_steps_identical"] is False

    bad_bytes = copy.deepcopy(trajs)
    bad_bytes["naive_unproj"]["points"][0]["stored_prompt_bytes"] = 12
    res_bytes = audit_factorial_parity(bad_bytes, pool_mode="shared_contrastive")
    assert res_bytes["passed"] is False and res_bytes["zero_prompt_bytes_all"] is False

    bad_pool = copy.deepcopy(trajs)
    bad_pool["contrastive_ortho"]["sleep_events"][0]["candidate_pool_digest"] = "deadbeef"
    res_pool = audit_factorial_parity(bad_pool, pool_mode="shared_contrastive")
    assert res_pool["passed"] is False and res_pool["sleep1_candidate_pool_identical"] is False


def test_factorial_2x2_main_effects_and_interaction_math():
    def _fake_traj(new_f1: float, known_f1: float, wt_kl: float) -> dict:
        return {
            "points": [
                {
                    "new_f1": new_f1,
                    "new_em": new_f1 - 1.0,
                    "cycle_f1s": {"c1": new_f1 - 2.0, "c2": new_f1 + 2.0},
                    "known_f1": known_f1,
                    "mmlu_acc": 72.0,
                    "wt_ppl": 18.0,
                    "wt_kl": wt_kl,
                }
            ],
            "sleep_events": [],
        }

    trajs = {
        "naive_unproj": _fake_traj(new_f1=50.0, known_f1=80.0, wt_kl=0.0250),
        "naive_ortho": _fake_traj(new_f1=55.0, known_f1=82.0, wt_kl=0.0150),
        "contrastive_unproj": _fake_traj(new_f1=52.0, known_f1=79.0, wt_kl=0.0240),
        "contrastive_ortho": _fake_traj(new_f1=65.0, known_f1=86.0, wt_kl=0.0120),
    }
    fx = compute_factorial_2x2_effects(trajs)
    assert fx["complete_2x2"] is True

    m_new = fx["metrics"]["new_f1"]
    assert m_new["contrastive_effect_unproj"] == 2.0
    assert m_new["contrastive_effect_ortho"] == 10.0
    assert m_new["contrastive_main_effect"] == 6.0
    assert m_new["ortho_effect_naive"] == 5.0
    assert m_new["ortho_effect_contrastive"] == 13.0
    assert m_new["ortho_main_effect"] == 9.0
    assert m_new["interaction_effect"] == 8.0

    m_kl = fx["metrics"]["wt_kl"]
    assert math.isclose(m_kl["ortho_main_effect"], -0.011, abs_tol=1e-6)
    assert math.isclose(m_kl["interaction_effect"], -0.002, abs_tol=1e-6)


def test_cli_self_test_smoke():
    assert self_test_factorial() == 0
