#!/usr/bin/env python3
"""
Unit and live-schema integration tests for `wonm-v2/analyze_wave6.py`.

Covers:
  1. Live Wave 6D archive (`results/zerobuf_factorial_smollm2-1.7b_n900_s42.json`)
     and exact parity with `results/wave6d_zerobuf_factorial_analysis.json`,
     plus 3-seed balanced 2x2 ANOVA and fail-closed parity violation detection.
  2. Exact live `mquake_real_rem.py` schema (`blocks[bid][arm] -> {score,
     generations, telemetry}`) for dev pilots, partial checkpoints, empty-stratum
     slices, duplicate-champion edge cases, and full 8-block confirmatory runs.
  3. Exact live `cross_epoch_donor_rem.py` v1.2 schema (`worlds[wid]["arms"][arm]
     -> {phases, scores}` plus `epoch1` native recall & SHA-256 handoff chains)
     for partial pilots and full 8-world runs, Theorem 7 Pinsker/Fano bounds,
     and fail-closed SHA-256 / budget parity violation detection.
  4. Fast packaging verification confirming `fig_zerobuf_factorial.{png,pdf}`
     inclusion and strict exclusion of `paper/wave6_staging_draft.tex` and
     internal gap-analysis / audit notes.
"""
from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

WONM_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = WONM_DIR / "results"
if str(WONM_DIR) not in sys.path:
    sys.path.insert(0, str(WONM_DIR))

import analyze_wave6 as aw6  # noqa: E402
import export_camera_ready as ecr  # noqa: E402


def _make_mquake_live_score(
    *,
    both_para_em: float,
    one_hop_em: float,
    locality_delta: float,
    temporal_em: float | None,
    counterfactual_em: float | None,
    foil_lost: float = 0.02,
    foil_false: float = 0.03,
) -> dict[str, Any]:
    """Build an exact `mquake_real_rem.py:score()` return dictionary."""
    return {
        "origins": [],
        "foils": [],
        "locality": [],
        "n": 12 if (temporal_em is not None and counterfactual_em is not None) else 1,
        "both_para_em": both_para_em,
        "base_already_both": 0,
        "newly_correct": int(round(12 * both_para_em)),
        "lost_base_hits": 0,
        "mean_para_em": min(1.0, both_para_em + 0.04),
        "one_hop_em": one_hop_em,
        "strata": {
            "temporal": {
                "n": 6 if temporal_em is not None else 0,
                "both_para_em": temporal_em,
                "base_already_both": 0,
                "newly_correct": 0,
                "lost_base_hits": 0,
                "mean_para_em": temporal_em,
                "one_hop_em": one_hop_em if temporal_em is not None else None,
            },
            "counterfactual": {
                "n": 6 if counterfactual_em is not None else 0,
                "both_para_em": counterfactual_em,
                "base_already_both": 0,
                "newly_correct": 0,
                "lost_base_hits": 0,
                "mean_para_em": counterfactual_em,
                "one_hop_em": one_hop_em if counterfactual_em is not None else None,
            },
        },
        "temporal_timing": {
            "between_snapshots": {"n": 4, "both_para_em": temporal_em},
            "predates_old_snapshot": {"n": 2, "both_para_em": temporal_em},
        },
        "pre_edit_recall": {"0": {"n": 2}, "1": {"n": 4}, "2": {"n": 6}},
        "foil_lost_correct_rate": foil_lost,
        "foil_false_change_rate": foil_false,
        "foil_answer_change_rate": foil_false,
        "foil_conditional_loss": foil_lost,
        "foil_correct_question_denominator": 24,
        "locality_em": 0.90 + locality_delta,
        "locality_delta": locality_delta,
    }


def _make_mquake_live_telemetry(bid: str, arm: str, *, sup_tokens: int = 1280) -> dict[str, Any]:
    """Build an exact `mquake_real_rem.py:run_block()` arm telemetry dictionary."""
    is_base = arm == "base"
    return {
        "wake_steps": 0 if is_base else 36,
        "wake_supervised_tokens": 0 if is_base else 320,
        "optimizer_steps": 0 if is_base else 48,
        "supervised_tokens": 0 if is_base else sup_tokens,
        "decoded_positions": 0 if is_base else 768,
        "total_update_tokens": 0 if is_base else 320 + sup_tokens,
        "total_gradient_steps": 0 if is_base else 84,
        "update_ceiling_tokens": 4096,
        "public_sha256": f"pub_sha_block_{bid}",
        "model_revision": "deadbeef1234",
        "tokenizer_revision": "deadbeef1234",
        "reused_base_basis": arm in ("wake_only", "rem_sleep_wonm", "matched_nrem", "memit_port"),
        "reused_base_anchors": arm in ("rem_sleep_wonm", "matched_nrem"),
        "wall_seconds": 12.5,
        "peak_cuda_allocated_bytes": 1024 * 1024 * 512,
        "evaluation_queries": 48,
        "evaluation_decoded_positions": 768,
        "evaluation_tokens_through_stop": 210,
        "evaluation_answer_tokens": 140,
    }


def _make_mquake_live_block(
    bid: str,
    *,
    rem_em: float = 0.583333,
    nrem_em: float = 0.25,
    replay_em: float = 0.333333,
    temporal_delta: float = 0.02,
    empty_counterfactual: bool = False,
) -> dict[str, Any]:
    arms_spec = {
        "base": (0.00, 0.00, 0.00),
        "wake_only": (0.166667, 0.833333, -0.005),
        "matched_nrem": (nrem_em, 0.833333, -0.005),
        "rem_sleep_wonm": (rem_em, 0.875, -0.004),
        "replay_lora": (replay_em, 0.875, -0.015),
        "memit_port": (0.25, 0.833333, -0.010),
        "iterative_self_edit": (0.25, 0.791667, -0.012),
    }
    block: dict[str, Any] = {}
    for arm, (em, oh, loc) in arms_spec.items():
        t_em = max(0.0, min(1.0, em + temporal_delta))
        c_em = None if empty_counterfactual else max(0.0, min(1.0, em - temporal_delta))
        block[arm] = {
            "score": _make_mquake_live_score(
                both_para_em=em,
                one_hop_em=oh,
                locality_delta=loc,
                temporal_em=t_em,
                counterfactual_em=c_em,
            ),
            "generations": {
                "Who is the head of state of X?": {
                    "raw_generation": "Answer",
                    "raw_suffix_ids": [1, 2],
                    "stop_reason": "eos",
                    "tokens": 1,
                }
            },
            "telemetry": _make_mquake_live_telemetry(bid, arm),
        }
    return block


def _make_cross_epoch_v12_world(wid: int, base_sha: str, basis_sha: str, k: int = 12) -> dict[str, Any]:
    """Build an exact `cross_epoch_donor_rem.py` v1.2 world entry with Epoch-1 -> Cycle-5 SHA-256 chains."""
    ep1_shas = {
        "original": f"sha_w{wid}_ep1_orig",
        "donor": f"sha_w{wid}_ep1_donor",
        "replay": f"sha_w{wid}_ep1_replay",
    }
    epoch1 = {}
    for st_key, sha_out in ep1_shas.items():
        epoch1[st_key] = {
            "cycle": 1,
            "atomic_writes": k,
            "wake_slots_after": 0,
            "boundary": {
                "input_sha256": base_sha,
                "basis_sha256": basis_sha,
                "public_data_sha256": f"pub_w{wid}_c1_{st_key}",
            },
            "native_sha256": sha_out,
            "native_recall": {
                "exact": 11,
                "denominator": k,
                "required": 9,
                "passed": True,
                "enforced": True,
                "input_sha256": sha_out,
            },
        }

    def _form_panel(orig_hits: int, donor_hits: int, valid_ep: int) -> dict[str, Any]:
        rows: dict[str, Any] = {}
        for i in range(k):
            rows[f"Org_{wid}_{i}"] = {
                "original_hit": i < orig_hits,
                "donor_hit": (not (i < orig_hits)) and (i < orig_hits + donor_hits),
                "valid_endpoint": i < valid_ep,
                "stop_reason": "eos",
                "refusal": False,
                "invalid_thinking": False,
                "complete_answer": True,
            }
        return {
            "rows": rows,
            "counts": {
                "linked_valid_endpoints": valid_ep,
                "original_hits": orig_hits,
                "donor_hits": donor_hits,
                "linked_refusals": 0,
                "foil_nonrefusals": k,
                "foil_endpoint_hits": 0,
                "foil_refusals": 0,
            },
            "linked_n": k,
            "foil_n": k,
            "original_em_pct": 100.0 * orig_hits / k,
            "donor_em_pct": 100.0 * donor_hits / k,
            "erased_null_expected_hits_given_predictions": valid_ep / k,
            "foil_endpoint_pct": 0.0,
        }

    arm_specs = {
        "intact_rem": ("original", 10, 0, 9, 0, 84.5),
        "matched_nrem": ("original", 1, 0, 1, 0, 85.0),
        "donor_swap_rem": ("donor", 0, 10, 0, 9, 84.2),
        "erased_base_rem": ("erased", 1, 0, 1, 0, 84.8),
        "replay_lora": ("replay", 8, 0, 7, 0, 74.0),
    }
    arms_out: dict[str, Any] = {}
    for arm, (start_kind, c2_o, c2_d, c5_o, c5_d, kf1) in arm_specs.items():
        prev_sha = base_sha if start_kind == "erased" else ep1_shas[start_kind]
        phases: dict[str, Any] = {}
        for cyc in ("2", "3", "4", "5"):
            nxt_sha = f"sha_w{wid}_{arm}_c{cyc}"
            phases[cyc] = {
                "cycle": int(cyc),
                "wake_slots_after": 0,
                "decode_queries": 24 if arm != "replay_lora" else 0,
                "decoded_positions": 288 if arm != "replay_lora" else 0,
                "supervised_tokens": 512 if arm != "replay_lora" else 768,
                "optimizer_steps": 32 if arm != "replay_lora" else 48,
                "boundary": {
                    "input_sha256": prev_sha,
                    "basis_sha256": basis_sha,
                    "public_data_sha256": f"pub_w{wid}_c{cyc}",
                },
                "native_sha256": nxt_sha,
            }
            prev_sha = nxt_sha
        scores = {
            "2": {
                "known_f1": kf1 + 1.0,
                "mmlu_acc": 45.2,
                "wt_ppl": 14.7,
                "wt_kl": 0.011,
                "forms": {
                    "direct": _form_panel(c2_o, c2_d, max(c2_o + c2_d, 1)),
                    "paraphrase": _form_panel(max(0, c2_o - 1), max(0, c2_d - 1), max(c2_o + c2_d, 1)),
                },
            },
            "5": {
                "known_f1": kf1,
                "mmlu_acc": 44.8,
                "wt_ppl": 14.9,
                "wt_kl": 0.014,
                "forms": {
                    "direct": _form_panel(c5_o, c5_d, max(c5_o + c5_d, 1)),
                    "paraphrase": _form_panel(max(0, c5_o - 1), max(0, c5_d - 1), max(c5_o + c5_d, 1)),
                },
            },
        }
        arms_out[arm] = {"phases": phases, "scores": scores}

    return {
        "world_sha256": f"world_sha_{wid}",
        "epoch1": epoch1,
        "arms": arms_out,
    }


def test_wave6_self_test_and_cli_modes() -> None:
    assert aw6.self_test() == 0

    proc = subprocess.run(
        [sys.executable, str(WONM_DIR / "analyze_wave6.py"), "--self-test"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert "SELF-TEST PASS (5/5)" in proc.stdout

    proc_6d = subprocess.run(
        [sys.executable, str(WONM_DIR / "analyze_wave6.py"), "--only", "wave6d", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_6d.returncode == 0, proc_6d.stderr or proc_6d.stdout
    parsed = json.loads(proc_6d.stdout)
    assert parsed["version"] == "wave6d_zerobuf_factorial_analysis_v1"
    assert parsed["wave6d_zerobuf_factorial"]["status"] == "complete"


def test_wave6d_live_smollm2_s42_factorial_and_archived_analysis() -> None:
    raw_path = RESULTS_DIR / "zerobuf_factorial_smollm2-1.7b_n900_s42.json"
    arch_path = RESULTS_DIR / "wave6d_zerobuf_factorial_analysis.json"
    assert raw_path.is_file() and arch_path.is_file()

    archived = json.loads(arch_path.read_text(encoding="utf-8"))
    live = aw6.build_wave6d_report(RESULTS_DIR)
    assert archived == live

    grp = live["wave6d_zerobuf_factorial"]["groups"]["HuggingFaceTB/SmolLM2-1.7B-Instruct__n900"]
    assert grp["status"] == "complete"
    assert grp["n_replicates"] >= 1
    assert 42 in grp["seeds"]
    assert grp["all_parity_audits_passed"] is True

    pa = grp["parity_audits_by_source"]["results/zerobuf_factorial_smollm2-1.7b_n900_s42.json"]
    assert pa["passed"] is True
    assert pa["archived_parity_matches_independent"] is True
    assert pa["zero_prompt_bytes_all"] is True
    assert pa["prompted_oracle_nonzero"] is True
    assert pa["eff_sleep_lr_identical"] is True
    assert pa["init_a_scale_identical"] is True
    assert pa["k_retain_identical"] is True
    assert pa["opt_steps_identical"] is True
    assert pa["sleep1_pool_identical"] is True
    assert pa["per_cycle"][0]["n_kept_dreams"] == 160
    assert pa["per_cycle"][0]["n_opt_steps"] == 120
    assert pa["per_cycle"][0]["eff_sleep_lr"] == pytest.approx(0.00021242, abs=1e-7)

    # Single-seed exact cell and contrast verification on raw s42 payload
    raw_d = json.loads(raw_path.read_text(encoding="utf-8"))
    s42_only = aw6.analyze_wave6d_factorial([raw_d], ["results/zerobuf_factorial_smollm2-1.7b_n900_s42.json"])
    m2 = s42_only["metrics_2x2"]
    assert m2["new_f1"]["cells"]["naive_unproj"]["mean"] == pytest.approx(64.73, abs=1e-4)
    assert m2["new_f1"]["cells"]["naive_ortho"]["mean"] == pytest.approx(63.73, abs=1e-4)
    assert m2["new_f1"]["cells"]["contrastive_unproj"]["mean"] == pytest.approx(66.34, abs=1e-4)
    assert m2["new_f1"]["cells"]["contrastive_ortho"]["mean"] == pytest.approx(63.44, abs=1e-4)
    assert m2["new_f1"]["contrasts"]["contrastive_main_effect"]["mean"] == pytest.approx(0.66, abs=1e-4)
    assert m2["new_f1"]["contrasts"]["ortho_main_effect"]["mean"] == pytest.approx(-1.95, abs=1e-4)
    assert m2["new_f1"]["contrasts"]["interaction_effect"]["mean"] == pytest.approx(-1.90, abs=1e-4)
    assert m2["new_f1"]["anova_2x2"]["df_error"] == 0

    assert m2["known_f1"]["cells"]["naive_ortho"]["mean"] == pytest.approx(86.08, abs=1e-4)
    assert m2["known_f1"]["contrasts"]["ortho_main_effect"]["mean"] == pytest.approx(2.185, abs=1e-4)
    assert m2["known_f1"]["contrasts"]["contrastive_main_effect"]["mean"] == pytest.approx(-8.315, abs=1e-4)
    assert m2["final_cycle_f1"]["cells"]["contrastive_ortho"]["mean"] == pytest.approx(98.54, abs=1e-4)
    assert m2["min_cycle_f1"]["contrasts"]["contrastive_main_effect"]["mean"] == pytest.approx(1.885, abs=1e-4)
    wl = s42_only["past_the_wall_and_oracle_comparisons"]
    assert wl["v1_hard_c1_final_cycle_f1"] == pytest.approx(18.43, abs=1e-4)
    assert wl["contrastive_ortho_final_cycle_minus_hard_c1_pp"] == pytest.approx(80.11, abs=1e-4)
    assert wl["naive_ortho_known_minus_upper_pp"] == pytest.approx(13.93, abs=1e-4)


def test_wave6d_3seed_anova_and_fail_closed_parity_violations() -> None:
    p1 = aw6._make_synthetic_wave6d(42, 0.0)
    p2 = aw6._make_synthetic_wave6d(123, 0.3)
    p3 = aw6._make_synthetic_wave6d(777, -0.3)
    res = aw6.analyze_wave6d_factorial([p1, p2, p3], ["s42.json", "s123.json", "s777.json"])
    assert res["status"] == "complete" and res["all_parity_audits_passed"] is True
    anova = res["metrics_2x2"]["new_f1"]["anova_2x2"]
    assert anova["df_effect"] == 1 and anova["df_error"] == 8
    assert anova["p_contrastive"] < 1e-4
    assert anova["p_ortho"] < 1e-5
    assert anova["p_interaction"] < 1e-4

    # Verify every parity invariant fails closed when perturbed
    for label, mutator in (
        ("prompt_bytes", lambda d: d["trajectories"]["naive_ortho"]["points"][-1].__setitem__("stored_prompt_bytes", 64)),
        ("eff_lr", lambda d: d["trajectories"]["contrastive_ortho"]["sleep_events"][0].__setitem__("eff_sleep_lr", 0.0005)),
        ("init_a", lambda d: d["trajectories"]["contrastive_unproj"]["sleep_events"][0].__setitem__("init_a_scale", 1.0)),
        ("k_retain", lambda d: d["trajectories"]["naive_unproj"]["sleep_events"][-1].__setitem__("n_kept_dreams", 120)),
        ("opt_steps", lambda d: d["trajectories"]["contrastive_ortho"]["sleep_events"][-1].__setitem__("n_opt_steps", 90)),
        ("sleep1_pool", lambda d: d["trajectories"]["naive_ortho"]["sleep_events"][0].__setitem__("candidate_pool_digest", "tampered")),
    ):
        bad = copy.deepcopy(p1)
        mutator(bad)
        audit = aw6._independent_parity_audit_wave6d(bad)
        assert audit["passed"] is False, f"Parity audit failed to catch {label}"
        assert len(audit["violations"]) >= 1


def test_wave6b_exact_mquake_live_dev_pilot_and_empty_stratum_schema() -> None:
    dev_payload: dict[str, Any] = {
        "model": "Qwen/Qwen3-4B",
        "seed": 42,
        "implementation_sha256": "impl_sha_live",
        "bundle_seal": "bundle_seal_sha",
        "protocol": {"seed": 42, "cap": 16, "steps": 6, "tokens": 2048, "rank": 32},
        "batch": 4,
        "versions": {"torch": "2.6.0", "transformers": "4.51.0", "cuda": "12.8"},
        "requested_arms": [
            "wake_only",
            "matched_nrem",
            "rem_sleep_wonm",
            "replay_lora",
            "memit_port",
            "iterative_self_edit",
        ],
        "evaluated_arms": [
            "base",
            "wake_only",
            "matched_nrem",
            "rem_sleep_wonm",
            "replay_lora",
            "memit_port",
            "iterative_self_edit",
        ],
        "adjudication_sha256": None,
        "adjudication": "source-verified only",
        "blocks": {"dev": _make_mquake_live_block("dev")},
        "calibration": {
            "strongest_editor": "replay_lora",
            "complete_editor_field": True,
            "model_revision": "deadbeef1234",
            "eligibility": {
                "replay_lora": {"eligible": True},
                "memit_port": {"eligible": True},
                "iterative_self_edit": {"eligible": False},
            },
        },
        "complete": True,
    }
    res_dev = aw6.analyze_wave6b_mquake(dev_payload, "results/mquake_Qwen3-4B_dev.json")
    assert res_dev["status"] == "dev_pilot"
    assert res_dev["n_blocks"] == 1
    assert res_dev["evaluated_block_ids"] == ["dev"]
    assert res_dev["matched_sleep_parity"]["passed"] is True
    assert res_dev["primary_criteria_met"] is False
    assert set(res_dev["arm_aggregates"].keys()) == set(dev_payload["evaluated_arms"])
    assert res_dev["arm_aggregates"]["rem_sleep_wonm"]["both_para_em"]["mean"] == pytest.approx(0.583333, abs=1e-5)

    # Edge case 1: partial mid-run checkpoint (calibration=None, subset of arms)
    partial = copy.deepcopy(dev_payload)
    partial["complete"] = False
    partial["calibration"] = None
    partial["blocks"]["dev"] = {k: dev_payload["blocks"]["dev"][k] for k in ("base", "wake_only", "rem_sleep_wonm")}
    res_part = aw6.analyze_wave6b_mquake(partial, "results/mquake_Qwen3-4B_dev_partial.json")
    assert res_part["status"] == "dev_pilot"
    assert res_part["champion_editor"] is None
    assert res_part["matched_sleep_parity"]["blocks_checked"] == 0

    # Edge case 2: empty counterfactual stratum (None both_para_em, as in 1-edit self-test slice)
    empty_st = copy.deepcopy(dev_payload)
    empty_st["blocks"]["dev"] = _make_mquake_live_block("dev", empty_counterfactual=True)
    res_es = aw6.analyze_wave6b_mquake(empty_st, "results/mquake_tiny_dev.json")
    assert res_es["arm_aggregates"]["rem_sleep_wonm"]["counterfactual_both_para_em"] is None
    assert res_es["primary_paired_tests_holm"]["matched_nrem"]["stratum_differences"]["counterfactual"] is None
    assert res_es["primary_paired_tests_holm"]["matched_nrem"]["both_strata_positive"] is False

    # Edge case 3: duplicate champion == matched_nrem must not duplicate Holm entries
    dup_ch = copy.deepcopy(dev_payload)
    dup_ch["calibration"]["strongest_editor"] = "matched_nrem"
    res_dup = aw6.analyze_wave6b_mquake(dup_ch, "results/mquake_dup_champ.json")
    assert list(res_dup["primary_paired_tests_holm"].keys()) == ["matched_nrem"]

    # Live landed Wave 6B dev calibration pilots verification when present in results/
    for fname, expected_model in (
        ("mquake_smollm2_1p7b_dev.json", "HuggingFaceTB/SmolLM2-1.7B-Instruct"),
        ("mquake_qwen3_4b_dev.json", "Qwen/Qwen3-4B"),
    ):
        live_dev = RESULTS_DIR / fname
        if live_dev.is_file():
            res_live = aw6.analyze_wave6b_mquake(
                json.loads(live_dev.read_text(encoding="utf-8")),
                f"results/{live_dev.name}",
            )
            assert res_live["status"] == "dev_pilot"
            assert res_live["model"] == expected_model
            assert res_live["n_blocks"] == 1
            assert res_live["evaluated_block_ids"] == ["dev"]
            assert res_live["primary_criteria_met"] is False
            assert res_live["matched_sleep_parity"]["passed"] is True
            assert len(res_live["arm_aggregates"]) == 7
            assert "rem_sleep_wonm" in res_live["arm_aggregates"]
            assert "matched_nrem" in res_live["arm_aggregates"]


def test_wave6b_exact_mquake_live_8block_confirmatory_and_parity_failure() -> None:
    blocks = {
        str(i): _make_mquake_live_block(
            str(i),
            rem_em=0.583333 + 0.01 * (i % 3),
            nrem_em=0.25,
            replay_em=0.333333,
        )
        for i in range(8)
    }
    payload: dict[str, Any] = {
        "model": "Qwen/Qwen3-4B",
        "seed": 42,
        "bundle_seal": "bundle_seal_sha",
        "adjudication": "externally reviewed",
        "adjudication_sha256": "adj_sha_123",
        "calibration": {"strongest_editor": "replay_lora", "complete_editor_field": True},
        "blocks": blocks,
        "complete": True,
    }
    res = aw6.analyze_wave6b_mquake(payload, "results/mquake_Qwen3-4B_0-1-2-3-4-5-6-7.json")
    assert res["status"] == "complete"
    assert res["n_blocks"] == 8
    assert res["matched_sleep_parity"]["passed"] is True
    assert res["matched_sleep_parity"]["blocks_checked"] == 8
    assert res["primary_criteria_met"] is True

    for comp in ("matched_nrem", "replay_lora"):
        pt = res["primary_paired_tests_holm"][comp]
        assert pt["sign_test"]["p_two_sided"] == pytest.approx(2.0 / 256.0, abs=1e-12)
        assert pt["sign_flip_perm"]["p_two_sided"] == pytest.approx(2.0 / 256.0, abs=1e-12)
        assert pt["holm_p"] == pytest.approx(4.0 / 256.0, abs=1e-12)
        assert pt["meets_magnitude"] is True
        assert pt["both_strata_positive"] is True
        ci = pt["bootstrap_95ci"]
        assert ci["ci95_lo"] > 0.0 and ci["ci95_lo"] <= ci["mean"] <= ci["ci95_hi"]

    # Inject matched-Sleep telemetry mismatch in block 3 -> must fail closed
    tampered = copy.deepcopy(payload)
    tampered["blocks"]["3"]["matched_nrem"]["telemetry"]["supervised_tokens"] = 1279
    res_bad = aw6.analyze_wave6b_mquake(tampered, "results/mquake_tampered.json")
    assert res_bad["matched_sleep_parity"]["passed"] is False
    assert any("supervised_tokens" in v for v in res_bad["matched_sleep_parity"]["violations"])
    assert res_bad["primary_criteria_met"] is False


def test_wave6a_exact_cross_epoch_donor_v12_live_schema_and_sha256_chain() -> None:
    base_sha = "base_sha_v12"
    basis_sha = "basis_sha_v12"
    payload: dict[str, Any] = {
        "version": "cross_epoch_donor_rem_v1",
        "protocol_revision": "1.2",
        "model": "Qwen/Qwen3-4B",
        "arms": ["intact_rem", "matched_nrem", "donor_swap_rem", "erased_base_rem", "replay_lora"],
        "world_ids": list(range(8)),
        "base_sha256": base_sha,
        "basis_sha256": basis_sha,
        "worlds": {str(i): _make_cross_epoch_v12_world(i, base_sha, basis_sha, k=12) for i in range(8)},
        "complete": True,
    }
    res = aw6.analyze_wave6a_donor(payload, "results/cross_epoch_donor_qwen3-4b_8w.json")
    assert res["status"] == "complete"
    assert res["n_completed_worlds"] == 8
    hp = res["handoff_and_budget_parity"]
    assert hp["passed"] is True
    assert hp["protocol_revision"] == "1.2"
    assert len(hp["epoch1_native_recall"]) == 24
    assert all(v["passed"] is True for v in hp["epoch1_native_recall"].values())

    pt = res["paired_world_tests"]
    df = pt["donor_swap_flip_cycle5"]["direct"]
    assert df["worlds_passing_25pp_threshold"] == 8
    assert df["sign_test"]["p_two_sided"] == pytest.approx(2.0 / 256.0, abs=1e-12)
    surv = pt["intact_c2_to_c5_survival"]["direct"]
    assert surv["pooled_survival_pct"] == pytest.approx(90.0, abs=1e-4)
    assert surv["worlds_passing_80pct_threshold"] == 8
    assert pt["erased_channel_null_cycle5_direct"]["passes_prespecified_1_over_k_plus_5pp"] is True
    assert pt["intact_vs_matched_nrem_cycle5"]["worlds_passing_known_2pp_deficit"] == 8

    t7_donor = res["theorem7_by_arm"]["donor_swap_rem"]["cycle5"]["direct"]["theorem7_donor_key"]
    assert t7_donor["fano_tighter_than_pinsker"] is True
    assert t7_donor["fano_mi_lower_bound_nats"] > t7_donor["pinsker_mi_lower_bound_nats"] > 0.8
    assert t7_donor["fano_mi_lower_bound_bits"] > 1.5

    # Fail-closed check 1: broken Epoch-1 -> Cycle-2 SHA-256 link on donor_swap_rem
    bad_chain = copy.deepcopy(payload)
    bad_chain["worlds"]["4"]["arms"]["donor_swap_rem"]["phases"]["2"]["boundary"]["input_sha256"] = "wrong_ep1_sha"
    res_bc = aw6.analyze_wave6a_donor(bad_chain, "results/cross_epoch_bad_chain.json")
    assert res_bc["handoff_and_budget_parity"]["passed"] is False
    assert any("w4/donor_swap_rem/c2" in v for v in res_bc["handoff_and_budget_parity"]["handoff_violations"])

    # Fail-closed check 2: mismatched Sleep optimizer steps between intact_rem and matched_nrem
    bad_budget = copy.deepcopy(payload)
    bad_budget["worlds"]["2"]["arms"]["matched_nrem"]["phases"]["3"]["optimizer_steps"] = 31
    res_bb = aw6.analyze_wave6a_donor(bad_budget, "results/cross_epoch_bad_budget.json")
    assert res_bb["handoff_and_budget_parity"]["passed"] is False
    assert any("w2/c3" in v for v in res_bb["handoff_and_budget_parity"]["budget_violations"])

    # Partial in-progress pilot (empty arms dict, complete=False) must not crash
    pilot = copy.deepcopy(payload)
    pilot["complete"] = False
    pilot["worlds"] = {"0": {"world_sha256": "w0", "arms": {}, "epoch1": {}}}
    res_pilot = aw6.analyze_wave6a_donor(pilot, "results/cross_epoch_donor_pilot.json")
    assert res_pilot["status"] == "in_progress"
    assert res_pilot["n_completed_worlds"] == 0


def test_export_camera_ready_includes_wave6d_figure_and_excludes_staging_drafts() -> None:
    curated, cats = ecr.collect_curated_files(WONM_DIR)
    rels = {rel for rel, _fp, _cat in curated}
    assert "figures/fig_zerobuf_factorial.png" in rels
    assert "figures/fig_zerobuf_factorial.pdf" in rels
    assert "results/zerobuf_factorial_smollm2-1.7b_n900_s42.json" in rels
    assert "results/wave6d_zerobuf_factorial_analysis.json" in rels
    assert "tests/test_analyze_wave6.py" in rels
    assert cats["tests"] >= 13

    # Verify all 6 Wave 6 modules are declared in pyproject.toml py-modules AND curated by export_camera_ready
    pyproject_txt = (WONM_DIR / "pyproject.toml").read_text(encoding="utf-8")
    for mod_name in (
        "zerobuf_factorial_ablation",
        "analyze_wave6",
        "plot_wave6_figures",
        "cross_epoch_donor_rem",
        "prepare_mquake_blocks",
        "mquake_real_rem",
    ):
        assert f'"{mod_name}"' in pyproject_txt, f"Missing {mod_name} in pyproject.toml py-modules"
        assert f"{mod_name}.py" in rels, f"Missing {mod_name}.py in export_camera_ready curated files"

    # Staging drafts, internal gap notes, and manuscript sources strictly excluded
    assert "paper/wave6_staging_draft.tex" not in rels
    assert all(not r.endswith("_GAP_ANALYSIS.md") for r in rels)
    assert all(not r.startswith("paper/") for r in rels)
    assert ecr._is_excluded_rel("paper/wave6_staging_draft.tex") is True
    assert ecr._is_excluded_rel("wave6_staging_draft.tex") is True
    assert ecr._is_excluded_rel("SAMPLE_GAP_ANALYSIS.md") is True


def test_mquake_adjudication_metadata_exact_counts() -> None:
    meta = aw6.load_mquake_adjudication_metadata()
    assert meta["available"] is True
    assert meta["n_test_total"] == 96
    assert meta["n_test_flagged"] == 14
    assert meta["n_test_clean"] == 82
    assert meta["n_dev_total"] == 12
    assert meta["n_dev_flagged"] == 3
    assert meta["n_dev_clean"] == 9
    assert meta["temporal_test_post_apr2021"] == 31
    assert meta["temporal_test_pre_or_at_apr2021"] == 17
    assert meta["temporal_dev_post_apr2021"] == 2
    assert meta["temporal_dev_pre_or_at_apr2021"] == 4
    assert len(meta["flagged_origins"]) == 17
    assert set(meta["dev_flagged_origins"]) == {"dev_e0", "dev_e5", "dev_e6"}


def test_wave6b_transparent_three_strata_96_edit_with_real_adjudication_flags() -> None:
    bundle = json.loads((WONM_DIR / "data" / "mquake_blocks_v1.json").read_text(encoding="utf-8"))
    flagged_set = set(bundle["snapshot_audit"]["flagged_origins"].keys())

    # Construct an exact 96-edit, 8-block test payload using real origin IDs, strata, and effective starts
    blocks: dict[str, Any] = {}
    for blk in bundle["blocks"]:
        bid_raw = str(blk["block_id"])
        if bid_raw == "dev":
            continue
        bid = bid_raw.replace("block_", "")
        edits = blk["sealed_eval"]["edits"]
        arm_map: dict[str, Any] = {}
        for arm in ("base", "wake_only", "matched_nrem", "rem_sleep_wonm", "replay_lora", "memit_port"):
            origins_rows = []
            for e in edits:
                oid = e["origin_id"]
                st = e["stratum"]
                es = e.get("documented_effective_start")
                is_flagged = oid in flagged_set
                is_post = st == "temporal" and bool(es) and es[:7] > "2021-04"
                if arm == "rem_sleep_wonm":
                    # Clean origins: high hit rate (post-Apr21 100%, pre-Apr21 50%, CF 100%); flagged: 0%
                    if is_flagged:
                        both = False
                    elif st == "counterfactual":
                        both = True
                    elif is_post:
                        both = True
                    else:
                        both = (int(oid.split("_e")[1]) % 2 == 0)
                    one_hop = True
                elif arm == "replay_lora":
                    both = (not is_flagged) and (st == "counterfactual") and (int(oid.split("_e")[1]) % 3 == 0)
                    one_hop = True
                elif arm == "matched_nrem":
                    both = is_flagged
                    one_hop = True
                elif arm == "base":
                    both = False
                    one_hop = False
                else:
                    both = False
                    one_hop = True
                origins_rows.append(
                    {
                        "origin": oid,
                        "stratum": st,
                        "effective_start": es,
                        "hits": [both, both],
                        "both": both,
                        "mean": 1.0 if both else 0.0,
                        "base_both_new": False,
                        "newly_correct": both,
                        "lost_base_hit": False,
                        "pre_components": 2,
                        "pre_component_hits": [True, True],
                        "one_hop": one_hop,
                    }
                )
            t_rows = [r for r in origins_rows if r["stratum"] == "temporal"]
            c_rows = [r for r in origins_rows if r["stratum"] == "counterfactual"]
            sc = _make_mquake_live_score(
                both_para_em=sum(r["both"] for r in origins_rows) / len(origins_rows),
                one_hop_em=sum(r["one_hop"] for r in origins_rows) / len(origins_rows),
                locality_delta=0.0 if arm != "replay_lora" else -0.05,
                temporal_em=sum(r["both"] for r in t_rows) / len(t_rows),
                counterfactual_em=sum(r["both"] for r in c_rows) / len(c_rows),
            )
            sc["origins"] = origins_rows
            arm_map[arm] = {
                "score": sc,
                "generations": {},
                "telemetry": _make_mquake_live_telemetry(bid, arm),
            }
        blocks[bid] = arm_map

    payload = {
        "model": "Qwen/Qwen3-4B",
        "seed": 42,
        "bundle_seal": bundle["seal_sha256"],
        "adjudication": "externally reviewed",
        "calibration": {"strongest_editor": "replay_lora", "complete_editor_field": True},
        "blocks": blocks,
        "complete": True,
    }
    res = aw6.analyze_wave6b_mquake(payload, "results/mquake_96edit_3strata.json")
    t3 = res["transparent_three_strata"]

    # [A] Full 96-edit sealed test set
    sa = t3["A_full_sealed_set"]
    assert sa["n_origins"] == 96 and sa["n_temporal"] == 48 and sa["n_counterfactual"] == 48
    assert sa["arms"]["matched_nrem"]["both_para_em_pooled"] == pytest.approx(14.0 / 96.0, abs=1e-5)
    assert sa["paired_tests_holm"]["matched_nrem"]["holm_p"] == pytest.approx(4.0 / 256.0, abs=1e-12)

    # [B] Strictly Wikidata-verified clean subset (82/96, excluding exact 14 flagged origins)
    sb = t3["B_wikidata_verified_clean_subset"]
    assert sb["origins_available"] is True
    assert sb["n_origins_total"] == 96
    assert sb["n_origins_excluded_flagged"] == 14
    assert sb["n_origins_clean"] == 82
    assert len(sb["flagged_origin_ids_excluded"]) == 14
    assert sb["arms"]["matched_nrem"]["both_para_em_pooled"] == 0.0
    assert sb["arms"]["rem_sleep_wonm"]["both_para_em_pooled"] > sa["arms"]["rem_sleep_wonm"]["both_para_em_pooled"]
    assert sb["paired_tests_holm"]["matched_nrem"]["sign_test"]["p_two_sided"] == pytest.approx(2.0 / 256.0, abs=1e-12)
    assert sb["paired_tests_holm"]["matched_nrem"]["holm_p"] == pytest.approx(4.0 / 256.0, abs=1e-12)
    assert sb["paired_tests_holm"]["replay_lora"]["holm_p"] == pytest.approx(4.0 / 256.0, abs=1e-12)

    # [C] Post-April-2021 (31/48) vs Pre-April-2021 (17/48) temporal date split
    sc = t3["C_temporal_date_split_apr2021"]
    assert sc["cutoff_month"] == "2021-04"
    assert sc["post_apr2021"]["n_origins"] == 31
    assert sc["pre_or_at_apr2021"]["n_origins"] == 17
    assert sc["post_apr2021"]["arms"]["rem_sleep_wonm"]["both_para_em_pooled"] > sc["pre_or_at_apr2021"]["arms"]["rem_sleep_wonm"]["both_para_em_pooled"]

    # Formatted table prints all three strata side-by-side with zero em-dashes or semicolons
    rendered = aw6.format_wave6b_three_strata_table(res)
    for token in ("[A]", "[B]", "[C]", "82/96", "14 flagged", "post-April-2021 (31)", "pre-or-at-April-2021 (17)"):
        assert token in rendered
    assert "\u2014" not in rendered and ";" not in rendered


def test_wave6b_live_dev_pilots_three_strata_exact_verification() -> None:
    for fname, exp_model in (
        ("mquake_qwen3_4b_dev.json", "Qwen/Qwen3-4B"),
        ("mquake_smollm2_1p7b_dev.json", "HuggingFaceTB/SmolLM2-1.7B-Instruct"),
    ):
        fp = RESULTS_DIR / fname
        if not fp.is_file():
            continue
        res = aw6.analyze_wave6b_mquake(json.loads(fp.read_text(encoding="utf-8")), f"results/{fname}")
        assert res["status"] == "dev_pilot" and res["model"] == exp_model
        assert res["primary_criteria_met"] is False
        t3 = res["transparent_three_strata"]
        assert t3["A_full_sealed_set"]["n_origins"] == 12
        assert t3["B_wikidata_verified_clean_subset"]["n_origins_clean"] == 9
        assert t3["B_wikidata_verified_clean_subset"]["n_origins_excluded_flagged"] == 3
        assert t3["B_wikidata_verified_clean_subset"]["flagged_origin_ids_excluded"] == ["dev_e0", "dev_e5", "dev_e6"]
        assert t3["C_temporal_date_split_apr2021"]["post_apr2021"]["n_origins"] == 2
        assert t3["C_temporal_date_split_apr2021"]["pre_or_at_apr2021"]["n_origins"] == 4
        if fname == "mquake_smollm2_1p7b_dev.json":
            # wake_only's sole dev hit is on flagged dev_e0 (post-Apr-2021), dropping to 0.0 on clean 9/12
            assert t3["A_full_sealed_set"]["arms"]["wake_only"]["both_para_em_pooled"] == pytest.approx(1.0 / 12.0, abs=1e-5)
            assert t3["B_wikidata_verified_clean_subset"]["arms"]["wake_only"]["both_para_em_pooled"] == 0.0
            assert t3["C_temporal_date_split_apr2021"]["post_apr2021"]["arms"]["wake_only"]["both_para_em_pooled"] == pytest.approx(0.5, abs=1e-5)
            assert t3["C_temporal_date_split_apr2021"]["pre_or_at_apr2021"]["arms"]["wake_only"]["both_para_em_pooled"] == 0.0
        tbl = aw6.format_wave6b_three_strata_table(res)
        assert "NOT confirmatory" in tbl and "\u2014" not in tbl and ";" not in tbl


def test_wave6a_paired_8world_causal_table_all_5_arms_and_same_hit_retention() -> None:
    base_sha = "base_sha_causal"
    basis_sha = "basis_sha_causal"
    worlds = {str(i): _make_cross_epoch_v12_world(i, base_sha, basis_sha, k=12) for i in range(8)}
    # Perturb Cycle-5 intact_rem so 10 C2 hits = {0..9}, while C5 hits = {0..7, 10} (9 total, ONLY 8 SAME-ORIGIN hits!)
    for wid in worlds:
        r5 = worlds[wid]["arms"]["intact_rem"]["scores"]["5"]["forms"]["direct"]["rows"]
        r5[f"Org_{wid}_8"]["original_hit"] = False
        r5[f"Org_{wid}_10"]["original_hit"] = True
        # counts remain 9 original_hits, proving retention inspects exact same-origin intersection h2 & h5!

    payload = {
        "version": "cross_epoch_donor_rem_v1",
        "protocol_revision": "1.2",
        "model": "Qwen/Qwen3-4B",
        "arms": ["intact_rem", "matched_nrem", "donor_swap_rem", "erased_base_rem", "replay_lora"],
        "world_ids": list(range(8)),
        "base_sha256": base_sha,
        "basis_sha256": basis_sha,
        "worlds": worlds,
        "complete": True,
    }
    res = aw6.analyze_wave6a_donor(payload, "results/cross_epoch_donor_causal_8w.json")
    tbl = res["paired_8world_causal_table"]
    assert tbl["n_worlds"] == 8
    assert tbl["arm_order"] == ["intact_rem", "matched_nrem", "donor_swap_rem", "erased_base_rem", "replay_lora"]
    assert tbl["theorem7_chance_floor_1_over_k"] == pytest.approx(1.0 / 12.0, abs=1e-6)

    # Exact same-hit C2 -> C5 retention is 64/80 (80.0%), NOT 72/80 (90.0%)!
    ret_intact = tbl["arms"]["intact_rem"]["c2_to_c5_same_hit_retention_direct"]
    assert ret_intact["key_used"] == "original_hit"
    assert ret_intact["cycle2_hits"] == 80
    assert ret_intact["same_origin_survivors"] == 64
    assert ret_intact["retention_pct"] == pytest.approx(80.0, abs=1e-4)

    # Donor swap arm tracks donor_hit same-origin retention & exact +75.0 pp causal flip
    don = tbl["arms"]["donor_swap_rem"]
    assert don["cycle5_direct_donor_minus_original_pp"] == pytest.approx(75.0, abs=1e-4)
    assert don["c2_to_c5_same_hit_retention_direct"]["key_used"] == "donor_hit"
    assert don["c2_to_c5_same_hit_retention_direct"]["retention_pct"] == pytest.approx(90.0, abs=1e-4)
    assert don["theorem7_c5_direct"]["fano_mi_bits"] > 1.5

    # Erased channel matches Theorem 7 1/12 chance floor (0.0 pp excess)
    er = tbl["arms"]["erased_base_rem"]
    assert er["theorem7_c5_direct"]["observed_hit_rate"] == pytest.approx(1.0 / 12.0, abs=1e-6)
    assert er["theorem7_c5_direct"]["excess_over_1_over_k_pp"] == pytest.approx(0.0, abs=1e-4)

    # Known/MMLU/KL aggregated across all 8 worlds for every arm
    for arm in tbl["arm_order"]:
        assert tbl["arms"][arm]["known_f1_c5"]["n"] == 8
        assert tbl["arms"][arm]["mmlu_acc_c5"]["n"] == 8
        assert tbl["arms"][arm]["wt_kl_c5"]["n"] == 8
    assert tbl["arms"]["replay_lora"]["known_f1_c5"]["mean"] == pytest.approx(74.0, abs=1e-4)

    # All exact paired world-level sign tests present and verified
    pst = tbl["paired_world_sign_tests"]
    assert pst["donor_swap_flip_cycle5"]["direct"]["sign_test"]["p_two_sided"] == pytest.approx(2.0 / 256.0, abs=1e-12)
    assert pst["donor_swap_flip_cycle2"]["direct"]["sign_test"]["p_two_sided"] == pytest.approx(2.0 / 256.0, abs=1e-12)
    assert pst["intact_vs_matched_nrem_cycle5"]["direct"]["sign_test"]["p_two_sided"] == pytest.approx(2.0 / 256.0, abs=1e-12)
    assert pst["intact_vs_erased_base_cycle5"]["direct"]["sign_test"]["p_two_sided"] == pytest.approx(2.0 / 256.0, abs=1e-12)
    assert pst["intact_vs_replay_lora_cycle5"]["direct"]["sign_test"]["p_two_sided"] == pytest.approx(2.0 / 256.0, abs=1e-12)
    assert pst["intact_vs_replay_lora_cycle5"]["known_f1_advantage_intact_minus_cmp_pp"]["sign_test"]["p_two_sided"] == pytest.approx(2.0 / 256.0, abs=1e-12)
    assert pst["erased_channel_null_cycle5_direct"]["passes_prespecified_1_over_k_plus_5pp"] is True

    rendered = aw6.format_wave6a_causal_table(res)
    for arm in tbl["arm_order"]:
        assert arm in rendered
    assert "+75.0pp" in rendered and "80.0% (64/80)" in rendered and "8.33%" in rendered
    assert "\u2014" not in rendered and ";" not in rendered


def test_wave6a_live_smollm2_pilot_v12_parsing_and_mmlu_fallback() -> None:
    fp = RESULTS_DIR / "cross_epoch_donor_smollm2_1_7b_pilot_v12.json"
    if not fp.is_file():
        pytest.skip("live Wave 6A v1.2 pilot JSON not present")
    res = aw6.analyze_wave6a_donor(json.loads(fp.read_text(encoding="utf-8")), f"results/{fp.name}")
    assert res["status"] == "complete"
    assert res["n_completed_worlds"] >= 1
    assert res["handoff_and_budget_parity"]["passed"] is True
    assert res["handoff_and_budget_parity"]["protocol_revision"] == "1.2"

    tbl = res["paired_8world_causal_table"]
    assert tbl["arm_order"] == ["intact_rem", "matched_nrem", "donor_swap_rem", "erased_base_rem", "replay_lora"]
    assert tbl["theorem7_chance_floor_1_over_k"] == pytest.approx(1.0 / 12.0, abs=1e-6)

    # All 5 arms populate MMLU via live "mmlu" key fallback (not n/a)
    for arm in tbl["arm_order"]:
        assert tbl["arms"][arm]["known_f1_c5"] is not None
        assert tbl["arms"][arm]["mmlu_acc_c5"] is not None
        assert tbl["arms"][arm]["mmlu_acc_c5"]["mean"] > 30.0
        assert tbl["arms"][arm]["wt_kl_c5"] is not None

    # Positive causal donor flip & erased channel strictly below Theorem 7 1/12 + 5pp ceiling
    assert tbl["arms"]["donor_swap_rem"]["cycle5_direct_donor_minus_original_pp"] > 0.0
    assert tbl["arms"]["intact_rem"]["cycle5_direct_original_em_pct"] > tbl["arms"]["matched_nrem"]["cycle5_direct_original_em_pct"]
    assert tbl["arms"]["erased_base_rem"]["cycle5_direct_original_em_pct"] == 0.0
    assert tbl["paired_world_sign_tests"]["erased_channel_null_cycle5_direct"]["passes_prespecified_1_over_k_plus_5pp"] is True

    # Paired same-origin sham-orig -> transplant-donor switches (SmolLM2 v1.2 pilot: 3/12 direct, 2/12 para, 0 reverse)
    psw = res["paired_same_origin_switches"]
    assert psw["cycle2"]["direct"]["total_linked_origins"] == 12
    assert psw["cycle2"]["direct"]["total_sham_orig_to_transplant_donor"] == 3
    assert psw["cycle2"]["direct"]["total_reverse_flips"] == 0
    assert psw["cycle2"]["paraphrase"]["total_sham_orig_to_transplant_donor"] == 2
    assert psw["cycle2"]["paraphrase"]["total_reverse_flips"] == 0
    assert psw["c2_intersect_c5_per_world"]["direct"]["per_world"][0]["paired_switch_c2"] == 3

    # Verify Qwen3-4B v1.2 pilot paired same-origin switches too (1/12 direct, 3/12 para, 0 reverse)
    fp_q = RESULTS_DIR / "cross_epoch_donor_qwen3_4b_pilot_v12.json"
    if fp_q.is_file():
        res_q = aw6.analyze_wave6a_donor(json.loads(fp_q.read_text(encoding="utf-8")), f"results/{fp_q.name}")
        psw_q = res_q["paired_same_origin_switches"]
        assert psw_q["cycle2"]["direct"]["total_linked_origins"] == 12
        assert psw_q["cycle2"]["direct"]["total_sham_orig_to_transplant_donor"] == 1
        assert psw_q["cycle2"]["direct"]["total_reverse_flips"] == 0
        assert psw_q["cycle2"]["paraphrase"]["total_sham_orig_to_transplant_donor"] == 3
        assert psw_q["cycle2"]["paraphrase"]["total_reverse_flips"] == 0

    rendered = aw6.format_wave6a_causal_table(res)
    assert "n/a" not in rendered.split("intact_rem")[1].split("\n")[0]
    assert "Paired Same-Origin (sham->donor)" in rendered
    assert "C2 Direct 3/12 (rev 0)" in rendered
    assert "\u2014" not in rendered and ";" not in rendered


def _make_live_mquake_96edit_payload() -> dict[str, Any]:
    bundle = json.loads((WONM_DIR / "data" / "mquake_blocks_v1.json").read_text(encoding="utf-8"))
    flagged_set = set(bundle["snapshot_audit"]["flagged_origins"].keys())
    blocks: dict[str, Any] = {}
    for blk in bundle["blocks"]:
        bid_raw = str(blk["block_id"])
        if bid_raw == "dev":
            continue
        bid = bid_raw.replace("block_", "")
        edits = blk["sealed_eval"]["edits"]
        arm_map: dict[str, Any] = {}
        for arm in ("base", "wake_only", "matched_nrem", "rem_sleep_wonm", "replay_lora", "memit_port", "iterative_self_edit"):
            origins_rows = []
            for e in edits:
                oid = e["origin_id"]
                st = e["stratum"]
                es = e.get("documented_effective_start")
                is_flagged = oid in flagged_set
                idx_num = int(oid.split("_e")[1])
                if arm == "rem_sleep_wonm":
                    both = not is_flagged
                    one_hop = True
                elif arm == "iterative_self_edit":
                    both = (not is_flagged) and (idx_num % 2 == 0)
                    one_hop = True
                elif arm == "replay_lora":
                    both = (not is_flagged) and (idx_num % 3 == 0)
                    one_hop = True
                elif arm == "matched_nrem":
                    both = idx_num % 6 == 0
                    one_hop = True
                elif arm == "wake_only":
                    both = False
                    one_hop = True
                elif arm == "memit_port":
                    both = False
                    one_hop = True
                else:
                    both = False
                    one_hop = False
                origins_rows.append(
                    {
                        "origin": oid,
                        "stratum": st,
                        "effective_start": es,
                        "hits": [both, both],
                        "both": both,
                        "both_correct": both,
                        "mean": 1.0 if both else 0.0,
                        "base_both_new": False,
                        "newly_correct": both,
                        "lost_base_hit": False,
                        "pre_components": 2,
                        "pre_component_hits": [True, True],
                        "one_hop": one_hop,
                    }
                )
            t_rows = [r for r in origins_rows if r["stratum"] == "temporal"]
            c_rows = [r for r in origins_rows if r["stratum"] == "counterfactual"]
            loc_map = {
                "base": 0.0,
                "wake_only": 0.15,
                "matched_nrem": 0.25,
                "rem_sleep_wonm": 0.28,
                "replay_lora": 0.05,
                "memit_port": 0.04,
                "iterative_self_edit": 0.10,
            }
            sc = _make_mquake_live_score(
                both_para_em=sum(r["both"] for r in origins_rows) / len(origins_rows),
                one_hop_em=sum(r["one_hop"] for r in origins_rows) / len(origins_rows),
                locality_delta=loc_map[arm],
                temporal_em=sum(r["both"] for r in t_rows) / len(t_rows),
                counterfactual_em=sum(r["both"] for r in c_rows) / len(c_rows),
            )
            sc["locality_em"] = round(0.22 + loc_map[arm], 6)
            sc["origins"] = origins_rows
            arm_map[arm] = {
                "score": sc,
                "generations": {},
                "telemetry": _make_mquake_live_telemetry(bid, arm),
            }
        blocks[bid] = arm_map
    return {
        "model": "Qwen/Qwen3-4B",
        "seed": 42,
        "bundle_seal": bundle["seal_sha256"],
        "adjudication": "externally reviewed",
        "calibration": {"strongest_editor": "iterative_self_edit", "complete_editor_field": True},
        "blocks": blocks,
        "complete": True,
    }


def test_wave6b_dual_family_joint_8block_meta_analysis_and_three_strata() -> None:
    """Verify joint 8-block (96 distinct edits x 2 models = 192 model-by-edit obs) dual-family MQuAKE meta-analysis."""
    p_smol = _make_live_mquake_96edit_payload()
    p_smol["model"] = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
    p_qwen = _make_live_mquake_96edit_payload()
    p_qwen["model"] = "Qwen/Qwen3-4B"

    # Graceful pending when only 1 complete 8-block family is present
    pend = aw6.analyze_wave6b_dual_family_meta(
        {"mquake_smollm2_1p7b_8blocks_v11": ("results/mquake_smollm2_1p7b_8blocks_v11.json", p_smol)}
    )
    assert pend["status"] == "pending" and pend["n_families_landed"] == 1
    assert "PENDING" in aw6.format_wave6b_dual_family_meta_table(pend)

    # Complete dual-family joint 8-block (96 distinct edits x 2 models = 192 model-by-edit observations)
    meta = aw6.analyze_wave6b_dual_family_meta(
        {
            "mquake_smollm2_1p7b_8blocks_v11": ("results/mquake_smollm2_1p7b_8blocks_v11.json", p_smol),
            "mquake_qwen3_4b_8blocks_v11": ("results/mquake_qwen3_4b_8blocks_v11.json", p_qwen),
        }
    )
    assert meta["status"] == "complete"
    assert meta["resampling_unit"] == "8_shared_blocks_joint_across_models"
    assert meta["n_families"] == 2
    assert meta["n_shared_blocks"] == 8
    assert meta["n_distinct_edits"] == 96
    assert meta["n_model_by_edit_observations"] == 192
    assert meta["n_model_by_paraphrase_observations"] == 384
    assert "96 distinct edits in 8 shared blocks" in meta["design_label"]
    assert "192 model-by-edit observations" in meta["design_label"]
    assert meta["all_matched_nrem_parity_passed"] is True
    assert set(meta["per_family"].keys()) == {"HuggingFaceTB/SmolLM2-1.7B-Instruct", "Qwen/Qwen3-4B"}

    # All 5 comparators tested via joint 8-block cluster resampling on BOTH strict EM and Locality with Holm family size 5
    pt5 = meta["joint_8block_paired_tests_5comp_holm"]
    assert set(pt5.keys()) == {"matched_nrem", "wake_only", "replay_lora", "memit_port", "iterative_self_edit"}
    for comp in ("matched_nrem", "wake_only", "replay_lora", "memit_port", "iterative_self_edit"):
        assert pt5[comp]["n_shared_blocks"] == 8
        assert pt5[comp]["resampling_unit"] == "shared_block_joint_across_models"
        em = pt5[comp]["both_para_em"]
        loc = pt5[comp]["locality"]
        assert len(em["paired_block_cluster_differences"]) == 8
        assert len(loc["paired_block_cluster_differences"]) == 8
        # Exact 8-block joint sign test: p == 2/256 (NEVER inflated 2/65536!)
        assert em["sign_test"]["p_two_sided"] == pytest.approx(2.0 / 256.0, abs=1e-12)
        assert em["holm_family_size"] == 5
        assert em["holm_p"] <= 5.0 * (2.0 / 256.0) + 1e-12
        assert loc["holm_family_size"] == 5
        assert set(em["per_model"].keys()) == {"HuggingFaceTB/SmolLM2-1.7B-Instruct", "Qwen/Qwen3-4B"}
        for m in ("HuggingFaceTB/SmolLM2-1.7B-Instruct", "Qwen/Qwen3-4B"):
            assert em["per_model"][m]["sign_test"]["p_two_sided"] == pytest.approx(2.0 / 256.0, abs=1e-12)

    # Joint 8-block 3-stratum Wikidata transparency: 96/82/31/17 distinct -> 192/164/62/34 model-by-edit obs
    t3 = meta["joint_three_strata_wikidata"]
    assert t3["A_full_joint"]["n_distinct_edits"] == 96
    assert t3["A_full_joint"]["n_model_by_edit_observations"] == 192
    assert t3["B_clean_verified_joint"]["n_distinct_edits"] == 82
    assert t3["B_clean_verified_joint"]["n_model_by_edit_observations"] == 164
    assert t3["C_temporal_apr2021_joint"]["post_apr2021"]["n_distinct_edits"] == 31
    assert t3["C_temporal_apr2021_joint"]["post_apr2021"]["n_model_by_edit_observations"] == 62
    assert t3["C_temporal_apr2021_joint"]["pre_or_at_apr2021"]["n_distinct_edits"] == 17
    assert t3["C_temporal_apr2021_joint"]["pre_or_at_apr2021"]["n_model_by_edit_observations"] == 34

    rendered = aw6.format_wave6b_dual_family_meta_table(meta)
    assert "Joint 8-Block MQuAKE Meta-Analysis" in rendered
    assert "96 Distinct Edits x 2 Models = 192 Model-by-Edit Observations" in rendered
    assert "16 Blocks" not in rendered
    assert "82/96 distinct edits" in rendered and "164/192 model-by-edit" in rendered
    assert "post-April-2021 (31 distinct x 2 = 62 obs)" in rendered
    assert "\u2014" not in rendered and ";" not in rendered


def _make_synthetic_sleep_code_v4_payload(
    *,
    use_aliases: bool = False,
    tamper_parity: bool = False,
) -> dict[str, Any]:
    repo_ids = [f"repo_{i:02d}" for i in range(24)]
    arm_names = (
        ("base", "wake_only", "matched_nrem_ast_gated", "rem_sleep_wonm_v4")
        if use_aliases
        else ("base_unedited", "wake_only", "matched_nrem_ast_gated", "rem_sleep_wonm")
    )
    arms_d: dict[str, Any] = {}
    for idx_a, aname in enumerate(arm_names):
        is_rem = aname.startswith("rem_sleep")
        is_nrem = aname == "matched_nrem_ast_gated"
        is_wake = aname == "wake_only"
        p1_pr: dict[str, Any] = {}
        p2_pr: dict[str, Any] = {}
        for ri, rid in enumerate(repo_ids):
            ok1 = is_rem or (is_nrem and ri < 4) or (is_wake and ri < 2)
            ok2 = is_rem or (is_nrem and ri < 2)
            p1_pr[rid] = {"passed": ok1}
            row2: dict[str, Any] = {"passed": ok2}
            if ri % 2 == 0:
                row2["stale_symbols"] = [] if ok2 else ["legacy_fn"]
            p2_pr[rid] = row2
        evs: list[dict[str, Any]] = []
        if is_rem or is_nrem:
            for cyc in (1, 2):
                evs.append(
                    {
                        "cycle": cyc,
                        "ast_gate_enabled": True,
                        "ortho_sleep": True,
                        "n_slots_attempted": 72,
                        "n_slots_ast_kept": 66 if is_rem else 60,
                        "total_dream_items": 144,
                        "n_opt_steps": (121 if (tamper_parity and is_nrem and cyc == 2) else 120),
                    }
                )
        arms_d[aname] = {
            "name": aname,
            "sleep_events": evs,
            "phase1": {
                "summary": {"passed": sum(r["passed"] for r in p1_pr.values()), "total": 24},
                "per_repo": p1_pr,
                "general": {"humaneval_pct": 85.0 - idx_a * 0.5, "humaneval_ret_pct": 97.5, "mmlu_285_pct": 73.5, "wt_kl": 0.0041},
            },
            "phase2": {
                "summary": {
                    "passed": sum(r["passed"] for r in p2_pr.values()),
                    "total": 24,
                    "v2_zero_stale_pct": 100.0 if is_rem else 50.0,
                },
                "per_repo": p2_pr,
                "general": {"humaneval_pct": 87.5 if is_rem else 82.5, "humaneval_ret_pct": 100.0 if is_rem else 94.1, "mmlu_285_pct": 73.0, "wt_kl": 0.0049},
            },
        }
    return {
        "version": "repo_sleep_v4_powered",
        "model": "Qwen/Qwen3-4B",
        "config": {"n_repos": 24, "n_frozen_tasks": 48},
        "arms": arms_d,
    }


def test_sleep_code_v4_24repo_analyzer_and_parity() -> None:
    """Verify Powered 24-Repo (48-task) Sleep-Code v4 analyzer, Holm sign tests, AST rate, and HE-40 retention."""
    # Canonical names
    res = aw6.analyze_sleep_code_v4(_make_synthetic_sleep_code_v4_payload(), "results/sleep_code_v4_qwen3_4b_24repos.json")
    assert res["status"] == "complete"
    assert res["n_repos"] == 24 and res["n_frozen_tasks"] == 48
    assert res["all_4_arms_present"] is True
    assert res["matched_nrem_ast_parity"]["passed"] is True
    assert res["arms"]["rem_sleep_wonm"]["total_passed"] == 48
    assert res["arms"]["rem_sleep_wonm"]["ast_valid_rate"] == pytest.approx(132.0 / 144.0, abs=1e-6)
    assert res["arms"]["rem_sleep_wonm"]["humaneval_ret_p2_pct"] == 100.0

    # Exact 24-repo sign test (22/22 nonzero vs NREM, 24/24 vs base -> 2 / 2^24 = 1.192e-7)
    pt = res["paired_repo_clustered_tests_vs_rem"]
    assert set(pt.keys()) == {"matched_nrem_ast_gated", "wake_only", "base"}
    assert pt["base"]["repo_cluster_sign_test"]["p_two_sided"] == pytest.approx(2.0 / (2**24), abs=1e-15)
    assert pt["matched_nrem_ast_gated"]["repo_cluster_sign_test"]["positive"] == 22
    assert pt["matched_nrem_ast_gated"]["repo_cluster_sign_test"]["p_two_sided"] == pytest.approx(2.0 / (2**22), abs=1e-15)
    assert pt["matched_nrem_ast_gated"]["holm_p"] < 1e-5
    assert pt["matched_nrem_ast_gated"]["task_mcnemar_exact"]["b_10"] == 42
    assert pt["matched_nrem_ast_gated"]["task_mcnemar_exact"]["c_01"] == 0

    rendered = aw6.format_sleep_code_v4_table(res)
    assert "24 Repos / 48 Tasks" in rendered and "91.7%" in rendered and "100.0%" in rendered
    assert "\u2014" not in rendered and ";" not in rendered

    # Alias arm names (base, rem_sleep_wonm_v4) + parity violation detection
    res_alias = aw6.analyze_sleep_code_v4(
        _make_synthetic_sleep_code_v4_payload(use_aliases=True, tamper_parity=True),
        "results/sleep_code_v4_qwen3_4b_24repos.json",
    )
    assert res_alias["all_4_arms_present"] is True
    assert res_alias["matched_nrem_ast_parity"]["passed"] is False
    assert any("n_opt_steps" in v for v in res_alias["matched_nrem_ast_parity"]["violations"])

    # Graceful pending when absent
    assert "PENDING" in aw6.format_sleep_code_v4_table({"status": "pending", "source": "results/sleep_code_v4_qwen3_4b_24repos.json"})


def test_wave6a_dual_family_16world_meta_and_pilot_fallback() -> None:
    """Verify 16-world dual-family Cross-Epoch Donor v1.3 meta-analysis and live v1.2 pilot fallback."""
    p_qw = aw6._make_synthetic_wave6a()
    p_qw["model"] = "Qwen/Qwen3-4B"
    p_sm = aw6._make_synthetic_wave6a()
    p_sm["model"] = "HuggingFaceTB/SmolLM2-1.7B-Instruct"

    meta16 = aw6.analyze_wave6a_dual_family_meta(
        {
            "cross_epoch_donor_qwen3_4b_v13": ("results/cross_epoch_donor_qwen3_4b_v13.json", p_qw),
            "cross_epoch_donor_smollm2_1_7b_v13": ("results/cross_epoch_donor_smollm2_1_7b_v13.json", p_sm),
        }
    )
    assert meta16["status"] == "complete"
    assert meta16["mode"] == "full_dual_family_16worlds"
    assert meta16["n_worlds_pooled"] == 16
    assert meta16["all_parity_passed"] is True
    assert meta16["pooled_erased_passes_thm7"] is True
    pt = meta16["pooled_paired_world_tests_holm"]
    assert pt["donor_swap_flip_cycle5_direct"]["sign_test"]["p_two_sided"] == pytest.approx(2.0 / 65536.0, abs=1e-12)
    assert pt["intact_vs_matched_nrem_cycle5_direct"]["sign_test"]["p_two_sided"] == pytest.approx(2.0 / 65536.0, abs=1e-12)
    assert pt["donor_swap_flip_cycle5_direct"]["holm_p"] <= 5.0 * (2.0 / 65536.0) + 1e-12

    rendered16 = aw6.format_wave6a_dual_family_meta_table(meta16)
    assert "16 Worlds, mode=full_dual_family_16worlds" in rendered16
    assert "\u2014" not in rendered16 and ";" not in rendered16

    # Live v1.2 dual-family pilot fallback when 8-world v1.3 files are not yet present
    fp_s = RESULTS_DIR / "cross_epoch_donor_smollm2_1_7b_pilot_v12.json"
    fp_q = RESULTS_DIR / "cross_epoch_donor_qwen3_4b_pilot_v12.json"
    if fp_s.is_file() and fp_q.is_file():
        meta_fb = aw6.analyze_wave6a_dual_family_meta(
            {
                fp_s.stem: (f"results/{fp_s.name}", json.loads(fp_s.read_text(encoding="utf-8"))),
                fp_q.stem: (f"results/{fp_q.name}", json.loads(fp_q.read_text(encoding="utf-8"))),
            }
        )
        assert meta_fb["status"] == "pilot_fallback"
        assert meta_fb["mode"] == "dual_family_pilot_fallback"
        assert meta_fb["n_worlds_pooled"] == 2
        # Both v1.2 pilots share the same world bank digest -> 1 clustered world bank
        assert meta_fb["n_world_clusters"] == 1
        assert len(meta_fb["shared_world_digests"]) == 1
        assert meta_fb["pooled_paired_world_tests_holm"]["donor_swap_flip_cycle5_direct"]["n_worlds"] == 1
        # Exact pooled donor valid-endpoint count: 4 (SmolLM2) + 8 (Qwen3) = 12 / 24 -> free-answer q/K = 4.17%
        ds_pool = meta_fb["pooled_arms"]["donor_swap_rem"]
        assert ds_pool["c5_direct_key_hits"] == 7
        assert ds_pool["c5_direct_valid_endpoints"] == 12
        assert ds_pool["c5_direct_n"] == 24
        assert ds_pool["theorem7_pooled_c5_direct"]["valid_endpoint_rate_q"] == pytest.approx(0.5, abs=1e-6)
        assert ds_pool["theorem7_pooled_c5_direct"]["erased_exact_null_q_over_k"] == pytest.approx(1.0 / 24.0, abs=1e-6)
        assert meta_fb["all_parity_passed"] is True
        assert meta_fb["pooled_erased_passes_thm7"] is True
        assert meta_fb["pooled_kl_ratio_replay_over_donor"] > 4.0


def test_wave6b_dual_family_alignment_rejects_incomplete_seal_and_substituted_origins() -> None:
    """Pre-release audit regression: dual-family MQuAKE meta MUST reject incomplete, mismatched-seal, or substituted-origin pairs."""
    p_smol = _make_live_mquake_96edit_payload()
    p_smol["model"] = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
    p_qwen = _make_live_mquake_96edit_payload()
    p_qwen["model"] = "Qwen/Qwen3-4B"

    # 1. Incomplete second archive (complete=False) -> ValueError
    bad_inc = copy.deepcopy(p_qwen)
    bad_inc["complete"] = False
    with pytest.raises(ValueError, match="incomplete"):
        aw6.analyze_wave6b_dual_family_meta(
            {
                "mquake_smollm2_1p7b_8blocks_v11": ("results/mquake_smollm2_1p7b_8blocks_v11.json", p_smol),
                "mquake_qwen3_4b_8blocks_v11": ("results/mquake_qwen3_4b_8blocks_v11.json", bad_inc),
            }
        )

    # 2. Mismatched bundle_seal -> ValueError
    bad_seal = copy.deepcopy(p_qwen)
    bad_seal["bundle_seal"] = "0" * 64
    with pytest.raises(ValueError, match="bundle_seal"):
        aw6.analyze_wave6b_dual_family_meta(
            {
                "mquake_smollm2_1p7b_8blocks_v11": ("results/mquake_smollm2_1p7b_8blocks_v11.json", p_smol),
                "mquake_qwen3_4b_8blocks_v11": ("results/mquake_qwen3_4b_8blocks_v11.json", bad_seal),
            }
        )

    # 3. Substituted origin ID in one block -> ValueError
    bad_orig = copy.deepcopy(p_qwen)
    for arm_payload in bad_orig["blocks"]["3"].values():
        arm_payload["score"]["origins"][0]["origin"] = "substituted_origin_999"
    with pytest.raises(ValueError, match="origin/stratum mismatch"):
        aw6.analyze_wave6b_dual_family_meta(
            {
                "mquake_smollm2_1p7b_8blocks_v11": ("results/mquake_smollm2_1p7b_8blocks_v11.json", p_smol),
                "mquake_qwen3_4b_8blocks_v11": ("results/mquake_qwen3_4b_8blocks_v11.json", bad_orig),
            }
        )

    # 4. Swapped stratum membership -> ValueError
    bad_stratum = copy.deepcopy(p_qwen)
    for arm_payload in bad_stratum["blocks"]["2"].values():
        cur_st = arm_payload["score"]["origins"][0]["stratum"]
        arm_payload["score"]["origins"][0]["stratum"] = "counterfactual" if cur_st == "temporal" else "temporal"
    with pytest.raises(ValueError, match="origin/stratum mismatch"):
        aw6.analyze_wave6b_dual_family_meta(
            {
                "mquake_smollm2_1p7b_8blocks_v11": ("results/mquake_smollm2_1p7b_8blocks_v11.json", p_smol),
                "mquake_qwen3_4b_8blocks_v11": ("results/mquake_qwen3_4b_8blocks_v11.json", bad_stratum),
            }
        )

    # 5. Missing expected arm in one block -> ValueError
    bad_arm = copy.deepcopy(p_qwen)
    del bad_arm["blocks"]["0"]["memit_port"]
    with pytest.raises(ValueError, match="missing expected arms"):
        aw6.analyze_wave6b_dual_family_meta(
            {
                "mquake_smollm2_1p7b_8blocks_v11": ("results/mquake_smollm2_1p7b_8blocks_v11.json", p_smol),
                "mquake_qwen3_4b_8blocks_v11": ("results/mquake_qwen3_4b_8blocks_v11.json", bad_arm),
            }
        )

    # 6. BOTH families sharing the SAME wrong bundle_seal -> ValueError (canonical bank check!)
    bad_both_s = copy.deepcopy(p_smol)
    bad_both_q = copy.deepcopy(p_qwen)
    bad_both_s["bundle_seal"] = "f" * 64
    bad_both_q["bundle_seal"] = "f" * 64
    with pytest.raises(ValueError, match="canonical bank seal"):
        aw6.analyze_wave6b_dual_family_meta(
            {
                "mquake_smollm2_1p7b_8blocks_v11": ("results/mquake_smollm2_1p7b_8blocks_v11.json", bad_both_s),
                "mquake_qwen3_4b_8blocks_v11": ("results/mquake_qwen3_4b_8blocks_v11.json", bad_both_q),
            }
        )

    # 7. BOTH families sharing the SAME substituted origin ID -> ValueError (canonical bank check!)
    bad_sub_s = copy.deepcopy(p_smol)
    bad_sub_q = copy.deepcopy(p_qwen)
    for p_pair in (bad_sub_s, bad_sub_q):
        for arm_payload in p_pair["blocks"]["5"].values():
            arm_payload["score"]["origins"][0]["origin"] = "shared_fake_origin_777"
    with pytest.raises(ValueError, match="canonical bank"):
        aw6.analyze_wave6b_dual_family_meta(
            {
                "mquake_smollm2_1p7b_8blocks_v11": ("results/mquake_smollm2_1p7b_8blocks_v11.json", bad_sub_s),
                "mquake_qwen3_4b_8blocks_v11": ("results/mquake_qwen3_4b_8blocks_v11.json", bad_sub_q),
            }
        )


def test_wave6a_donor_rejects_mismatched_origin_sets_before_joining() -> None:
    """Pre-release audit regression: Wave 6A paired same-origin join MUST reject mismatched origin sets rather than shortening denominator."""
    bad_6a = aw6._make_synthetic_wave6a()
    rows_d = bad_6a["worlds"]["0"]["arms"]["donor_swap_rem"]["scores"]["2"]["forms"]["direct"]["rows"]
    rows_d.pop("org_0")
    rows_d["substituted_org_99"] = {"original_hit": False, "donor_hit": True}
    with pytest.raises(ValueError, match="mismatched linked origin sets"):
        aw6.analyze_wave6a_donor(bad_6a, "synthetic_mismatched_6a.json")


def test_wave6b_live_8block_smollm2_comparators_and_foil_forensics() -> None:
    """Verify live 8-block SmolLM2 MQuAKE comparator sign tests and exact foil lost-correct forensics."""
    fp = RESULTS_DIR / "mquake_smollm2_1p7b_8blocks_v11.json"
    if not fp.is_file():
        pytest.skip("live 8-block SmolLM2 MQuAKE JSON not present")
    res = aw6.analyze_wave6b_mquake(json.loads(fp.read_text(encoding="utf-8")), f"results/{fp.name}")
    assert res["status"] == "complete" and res["n_blocks"] == 8
    assert res["matched_sleep_parity"]["passed"] is True

    # All 5 comparators verified on BOTH EM and Locality
    ac = res["all_comparator_block_tests"]
    assert set(ac.keys()) == {"matched_nrem", "wake_only", "replay_lora", "memit_port", "iterative_self_edit"}
    assert ac["matched_nrem"]["sign_test"]["positive"] == 8
    assert ac["matched_nrem"]["sign_test"]["p_two_sided"] == pytest.approx(2.0 / 256.0, abs=1e-12)
    assert ac["matched_nrem"]["holm_p"] == pytest.approx(2.0 / 128.0, abs=1e-12)
    assert ac["replay_lora"]["sign_test"]["p_two_sided"] == pytest.approx(0.03125, abs=1e-12)
    assert ac["replay_lora"]["locality_sign_test"]["p_two_sided"] == pytest.approx(0.015625, abs=1e-12)
    assert ac["memit_port"]["sign_test"]["p_two_sided"] == pytest.approx(2.0 / 256.0, abs=1e-12)
    assert ac["memit_port"]["locality_sign_test"]["p_two_sided"] == pytest.approx(2.0 / 256.0, abs=1e-12)
    assert ac["iterative_self_edit"]["locality_sign_test"]["p_two_sided"] == pytest.approx(0.03125, abs=1e-12)

    # Exact foil forensics: 2/96 (2.08%) & 2/9 (22.22%) vs 3/96 (3.12%) & 3/9 (33.33%)
    rem_f = res["arm_aggregates"]["rem_sleep_wonm"]["foil_forensics"]
    assert rem_f["lost_correct_origins"] == 2 and rem_f["n_foil_origins"] == 96
    assert rem_f["lost_base_correct_answers"] == 2 and rem_f["base_correct_foil_answers"] == 9
    assert rem_f["false_change_origins"] == 77
    for cmp_arm in ("matched_nrem", "wake_only", "iterative_self_edit"):
        cf = res["arm_aggregates"][cmp_arm]["foil_forensics"]
        assert cf["lost_correct_origins"] == 3 and cf["lost_base_correct_answers"] == 3
