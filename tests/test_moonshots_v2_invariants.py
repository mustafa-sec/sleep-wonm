#!/usr/bin/env python3
"""
Fast CPU regression and archived-artifact invariant suite for the WONM v2
extended evaluation scripts and unified drop-in API:

  1. Archived SmolLM2-1.7B N=5,000 (766% capacity) head-to-head invariants
     (`results/ortho_sleep_smollm2-1.7b_n5000_head2head.json`).
  2. Archived Qwen3-4B REM 2-hop entropy separation and unseen paraphrase
     invariants (`results/rem_sleep_2hop_qwen_qwen3-4b_entropy_s42.json`).
  3. Structural, label-blind, and self-test checks for `rem_sleep_3hop.py`.
  4. Structural, zero-leakage, fail-closed AST/signature, coarsened KL, and
     isolated-env checks for `wonm_repo_sleep_v3_2.py`.
  5. Subspace geometry and CPU self-test checks for `mechanistic_weight_audit.py`.
  6. Unified API contract, 4-mode consolidation, +0 parameter invariance,
     and atomic bitwise rollback checks for `wonm_unified_v2.py`.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import sys

import pytest
import torch
import torch.nn.functional as F

WONM_V2_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = WONM_V2_DIR / "results"
if str(WONM_V2_DIR) not in sys.path:
    sys.path.insert(0, str(WONM_V2_DIR))

import analyze_sensitivity_roc as sens_roc  # noqa: E402
import mechanistic_weight_audit as mwa  # noqa: E402
import rem_sleep_3hop as rem3  # noqa: E402
import statistical_significance as stats_sig  # noqa: E402
import wonm_repo_bench_v2 as rb2  # noqa: E402
import wonm_repo_sleep_v3_2 as code32  # noqa: E402
import wonm_unified_v2 as unified  # noqa: E402


def _assert_json_close(a: object, b: object, *, rel_tol: float = 1e-9, abs_tol: float = 1e-12, path: str = "$") -> None:
    """Recursive JSON parity comparison tolerating cross-OS libm/scipy float LSB drift."""
    if isinstance(a, dict) and isinstance(b, dict):
        assert set(a.keys()) == set(b.keys()), f"Key mismatch at {path}: {set(a.keys()) ^ set(b.keys())}"
        for k in a:
            _assert_json_close(a[k], b[k], rel_tol=rel_tol, abs_tol=abs_tol, path=f"{path}.{k}")
        return
    if isinstance(a, list) and isinstance(b, list):
        assert len(a) == len(b), f"Length mismatch at {path}: {len(a)} vs {len(b)}"
        for i, (av, bv) in enumerate(zip(a, b)):
            _assert_json_close(av, bv, rel_tol=rel_tol, abs_tol=abs_tol, path=f"{path}[{i}]")
        return
    if isinstance(a, bool) or isinstance(b, bool):
        assert type(a) is type(b) and a == b, f"Bool mismatch at {path}: {a!r} vs {b!r}"
        return
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        af, bf = float(a), float(b)
        if math.isnan(af) and math.isnan(bf):
            return
        assert math.isclose(af, bf, rel_tol=rel_tol, abs_tol=abs_tol), (
            f"Numeric mismatch at {path}: {a!r} vs {b!r}"
        )
        return
    assert a == b, f"Value mismatch at {path}: {a!r} vs {b!r}"


# ---------------------------------------------------------------------------
# 1. Archived SmolLM2-1.7B N=5,000 (766% Capacity) Head-to-Head Invariants
# ---------------------------------------------------------------------------
def test_archived_smollm2_n5000_head2head_invariants() -> None:
    path = RESULTS_DIR / "ortho_sleep_smollm2-1.7b_n5000_head2head.json"
    assert path.exists(), f"Missing archived artifact: {path}"
    data = json.loads(path.read_text(encoding="utf-8"))

    assert data["n_total"] == 5000
    trajs = data["trajectories"]
    assert "v1_soft_rollover" in trajs and "v2_ortho_sleep_kl" in trajs

    v1_pts = trajs["v1_soft_rollover"]["points"]
    ortho_pts = trajs["v2_ortho_sleep_kl"]["points"]
    assert len(v1_pts) == 10 and len(ortho_pts) == 10

    v1_last = v1_pts[-1]
    ortho_last = ortho_pts[-1]
    assert v1_last["n_seen"] == 5000 and ortho_last["n_seen"] == 5000

    # Ortho-Sleep beats soft rollover on MMLU (+5.97 pp ~ +6.0 pp), Known (+7.21 pp), PPL, and KL (1.47x lower)
    mmlu_gain = float(ortho_last["mmlu_acc"]) - float(v1_last["mmlu_acc"])
    known_gain = float(ortho_last["known_f1"]) - float(v1_last["known_f1"])
    kl_ratio = float(v1_last["wt_kl"]) / max(1e-12, float(ortho_last["wt_kl"]))

    assert mmlu_gain >= 5.9, f"Expected MMLU gain >= +5.9 pp, got {mmlu_gain:+.2f} pp"
    assert known_gain >= 7.0, f"Expected Known-150 gain >= +7.0 pp, got {known_gain:+.2f} pp"
    assert float(ortho_last["wt_ppl"]) < float(v1_last["wt_ppl"])
    assert kl_ratio >= 1.45, f"Expected >= 1.45x lower KL, got {kl_ratio:.3f}x"

    # All 9 orthogonal Sleep cycles enforce strict background projection suppression
    sevs = trajs["v2_ortho_sleep_kl"]["sleep_events"]
    assert len(sevs) == 9
    for ev in sevs:
        assert float(ev["bg_proj_energy_ratio"]) < 0.01


# ---------------------------------------------------------------------------
# 2. Archived Qwen3-4B REM 2-Hop Real Entropy Separation & 0% vs 90% UnseenPara
# ---------------------------------------------------------------------------
def test_archived_qwen3_rem_2hop_entropy_s42_invariants() -> None:
    path = RESULTS_DIR / "rem_sleep_2hop_qwen_qwen3-4b_entropy_s42.json"
    assert path.exists(), f"Missing archived artifact: {path}"
    data = json.loads(path.read_text(encoding="utf-8"))

    assert data.get("sleep2_budget_matched") is True
    arms = data["arms"]
    for req in ("lora_mb8", "v1_wonm_no_sleep", "nrem_sleep_only", "rem_sleep_wonm"):
        assert req in arms

    nrem_splits = arms["nrem_sleep_only"]["final"]["em_by_rem_split"]
    rem_splits = arms["rem_sleep_wonm"]["final"]["em_by_rem_split"]

    # Budget-matched NREM stays at 0% on consolidated multi-hop while REM hits 85% Direct and 90% UnseenPara
    assert float(nrem_splits["rem_consolidated_20"]["ac_direct_em"]) == 0.0
    assert float(nrem_splits["rem_consolidated_20"]["ac_para_direct_em"]) == 0.0
    assert float(rem_splits["rem_consolidated_20"]["ac_direct_em"]) >= 85.0
    assert float(rem_splits["rem_consolidated_20"]["ac_para_direct_em"]) == 90.0
    assert float(rem_splits["rem_heldout_10"]["ac_direct_em"]) == 0.0
    assert float(rem_splits["rem_heldout_10"]["ac_para_direct_em"]) == 0.0

    # Real positive Shannon entropy separation: 129.5x (hard city) and 187.2x (code)
    ra = arms["rem_sleep_wonm"]["sleep2_event"]["rem_audit"]
    assert float(ra["true_chain_recall_pct"]) == 100.0
    assert float(ra["code_false_chain_pct"]) == 0.0
    sep = ra["dist_separation"]
    ent_true = float(sep["true_chains"]["mean_entropy"])
    ent_hard = float(sep["hard_city_distractors"]["mean_entropy"])
    ent_code = float(sep["code_distractors"]["mean_entropy"])

    assert ent_true > 0.0
    assert ent_hard / ent_true >= 125.0, f"Expected >= 125x hard-city separation, got {ent_hard / ent_true:.2f}x"
    assert ent_code / ent_true >= 180.0, f"Expected >= 180x code separation, got {ent_code / ent_true:.2f}x"


def test_archived_qwen3_rem_2hop_entropy_s123_invariants() -> None:
    path = RESULTS_DIR / "rem_sleep_2hop_qwen_qwen3-4b_entropy_s123.json"
    assert path.exists(), f"Missing archived artifact: {path}"
    data = json.loads(path.read_text(encoding="utf-8"))

    assert data.get("sleep2_budget_matched") is True
    arms = data["arms"]
    for baseline in ("lora_mb8", "v1_wonm_no_sleep", "nrem_sleep_only"):
        sp = arms[baseline]["final"]["em_by_rem_split"]["rem_consolidated_20"]
        assert float(sp["ac_direct_em"]) == 0.0
        assert float(sp["ac_para_direct_em"]) == 0.0

    rem_splits = arms["rem_sleep_wonm"]["final"]["em_by_rem_split"]
    assert float(rem_splits["rem_consolidated_20"]["ac_direct_em"]) == 100.0
    assert float(rem_splits["rem_consolidated_20"]["ac_para_direct_em"]) == 100.0
    assert float(rem_splits["rem_heldout_10"]["ac_direct_em"]) == 0.0
    assert float(rem_splits["rem_heldout_10"]["ac_para_direct_em"]) == 0.0

    ra = arms["rem_sleep_wonm"]["sleep2_event"]["rem_audit"]
    assert float(ra["true_chain_recall_pct"]) == 100.0
    assert float(ra["code_false_chain_pct"]) == 0.0
    sep = ra["dist_separation"]
    ent_true = float(sep["true_chains"]["mean_entropy"])
    ent_hard = float(sep["hard_city_distractors"]["mean_entropy"])
    ent_code = float(sep["code_distractors"]["mean_entropy"])
    assert ent_true > 0.0
    assert ent_hard / ent_true >= 85.0
    assert ent_code / ent_true >= 110.0


def test_sensitivity_roc_audit_json_and_recompute_parity() -> None:
    audit_path = RESULTS_DIR / "sensitivity_roc_audit.json"
    assert audit_path.exists(), f"Missing archived audit JSON: {audit_path}"
    archived = json.loads(audit_path.read_text(encoding="utf-8"))
    live = sens_roc.build_full_audit(RESULTS_DIR)

    # Exact empirical parity across archived JSON and live recomputation (tolerating metadata version bumps & cross-OS float LSBs)
    _assert_json_close(
        archived["zerobuf_contrastive_surprise_audit"],
        live["zerobuf_contrastive_surprise_audit"],
        path="$.zerobuf_contrastive_surprise_audit",
    )
    _assert_json_close(
        archived["rem_blind_gate_roc_and_plateau"]["grid_2d_pooled_400"],
        live["rem_blind_gate_roc_and_plateau"]["grid_2d_pooled_400"],
        path="$.rem_blind_gate_roc_and_plateau.grid_2d_pooled_400",
    )

    for payload in (archived, live):
        # (a) Blind REM exact ROC / PR / 2D plateau across 400 real GPU probe rows
        rem = payload["rem_blind_gate_roc_and_plateau"]
        assert rem["n_runs"] == 5 and rem["total_probe_rows"] == 400
        assert rem["gate_exact_parity_verified"] is True
        assert rem["distinct_probe_questions"] == 80
        p400 = rem["pooled_400"]["by_score"]
        assert p400["neg_hop2_entropy"]["auroc"] >= 0.995
        assert p400["neg_hop2_entropy"]["auprc"] >= 0.990
        assert p400["neg_hop2_entropy"]["tpr_at_5pct_fpr"] == 100.0
        assert p400["hop2_min_margin"]["auroc"] >= 0.995
        assert p400["hop2_min_margin"]["auprc"] >= 0.990

        g400 = rem["grid_2d_pooled_400"]
        assert g400["n_grid_cells"] == 35
        assert g400["n_cells_f1_ge_95"] >= 30
        assert g400["default_cell_2_5_0_85"]["f1_pct"] >= 96.0
        assert g400["best_cell"]["f1_pct"] >= 98.0

        # (b) Zero-Buffer contrastive precision/coverage lift & 4.17x Ortho-ZeroBuf KL suppression
        zb_q = payload["zerobuf_contrastive_surprise_audit"]["qwen3_4b_n600"]["comparisons"]
        zb_s = payload["zerobuf_contrastive_surprise_audit"]["smollm2_1_7b_n900"]["comparisons"]
        assert zb_q["all_zerobuf_arms_zero_bytes"] is True
        assert zb_s["all_zerobuf_arms_zero_bytes"] is True
        assert zb_q["gamma1_2_vs_gamma0_cycle2_all_j40_lift"] >= 4.0
        assert zb_q["gamma1_2_vs_gamma0_cycle2_kept_j40_lift"] >= 3.5
        assert zb_q["ortho_zb_vs_upper_kl_suppression_ratio"] >= 4.15
        assert zb_s["gamma1_2_vs_gamma0_cycle2_all_j40_lift"] >= 1.7

        # (c) Quantitative Theorem 1 & Theorem 4 empirical KL scaling fits
        th = payload["theorem1_theorem4_kl_scaling_fits"]
        q5 = th["qwen3_4b_n5000"]
        s3 = th["smollm2_1_7b_n3000"]
        s5 = th["smollm2_1_7b_n5000_head2head"]

        assert q5["slope_reduction_vs_unprojected"] >= 2.6
        assert q5["final_kl_reduction_vs_unprojected"] >= 2.55
        assert q5["v2_ortho_sleep_kl"]["r_squared"] >= 0.95
        assert q5["bg_ratio_below_0_001"] is True

        assert s3["slope_reduction_vs_unprojected"] >= 2.4
        assert s3["final_kl_reduction_vs_unprojected"] >= 2.4
        assert s3["v2_ortho_sleep_kl"]["r_squared"] >= 0.95
        assert s3["bg_ratio_below_0_001"] is True

        assert s5["slope_reduction_vs_v1_soft"] >= 1.45
        assert s5["final_kl_reduction_vs_v1_soft"] >= 1.45
        assert s5["v2_ortho_sleep_kl"]["r_squared"] >= 0.98
        assert s5["bg_ratio_below_0_001"] is True

    for run in (q5, s3, s5):
        ortho = run["v2_ortho_sleep_kl"]
        rollover = run["v1_soft_rollover"]
        assert ortho["completed_sleeps_at_checkpoints"] == list(range(10))
        assert rollover["completed_sleeps_at_checkpoints"] == [0] * 10
        assert rollover["slope_dkl_per_cycle"] is None
        assert ortho["attenuation_at_reference_eigenvalue"] == pytest.approx(1 / 101)
        assert "bg_ratio_below_theorem1_bound" not in run
        assert run["slope_reduction_vs_v1_soft"] == pytest.approx(
            rollover["slope_dkl_per_1k_facts"] / ortho["slope_dkl_per_1k_facts"]
        )


def test_empirical_rank_metrics_against_pair_counts_and_threshold_precision():
    # Include the real archive plus a tie block crossing two FPR budgets.
    rows = []
    for filename, _, _ in sens_roc.REM_FIXED_ENTROPY_FILES:
        arm = json.loads((RESULTS_DIR / filename).read_text())["arms"]["rem_sleep_wonm"]
        rows.extend(arm["sleep2_event"]["rem_audit"]["probe_rows"])
    for pairs in (
        [(int(r["kind"] == "linked"), -r["hop2_confidence"]["mean_entropy"]) for r in rows],
        [(1, 3), (1, 2), (0, 2), (0, 2), (1, 1)] + [(0, 0)] * 98,
        [(0, 0), (1, 0), (1, 0)],
    ):
        labels, scores = zip(*pairs)
        pos = [s for y, s in pairs if y]
        neg = [s for y, s in pairs if not y]
        expected_auc = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))
        expected_ap = sum(sum(p >= t for p in pos) / sum(s >= t for s in scores) for t in pos) / len(pos)
        actual = sens_roc.compute_exact_roc_pr(labels, scores)
        assert actual["auroc"] == pytest.approx(expected_auc)
        assert actual["auprc"] == pytest.approx(expected_ap)
        for cap in (0, 1, 5):
            attainable = [sum(p >= t for p in pos) for t in set(scores)
                          if 100 * sum(n >= t for n in neg) <= cap * len(neg)]
            assert actual[f"tpr_at_{cap}pct_fpr"] == pytest.approx(100 * max([0] + attainable) / len(pos))


def test_statistical_degeneracy_and_irregular_pre_sleep_checkpoints():
    for labels, scores in (([0, 1], [1]), ([2], [0]), ([0, 1], [0, float("nan")])):
        with pytest.raises(ValueError):
            sens_roc.compute_exact_roc_pr(labels, scores)
    assert sens_roc.compute_exact_roc_pr([1], [2])["auprc"] == 1
    assert sens_roc.compute_exact_roc_pr([0], [2])["auroc"] is None
    assert sens_roc.compute_exact_roc_pr([], [])["auprc"] is None
    assert sens_roc._ols_1d([1, 2], [3, 3]) == (0, 3, None)
    with pytest.raises(ValueError):
        sens_roc._ols_1d([3, 3], [1, 2])
    points = [dict(n_seen=n, wt_kl=n / 1000, new_f1=0, known_f1=0, mmlu_acc=0, wt_ppl=1)
              for n in (100, 200, 250)]
    fit = sens_roc._ols_kl_scaling_fit(points, [{"t_boundary": 100}, {"t_boundary": 200}], 100)
    assert fit["completed_sleeps_at_checkpoints"] == [0, 1, 2]
    assert fit["slope_dkl_per_wake_window"] == pytest.approx(0.1)
    assert fit["slope_dkl_per_cycle"] == pytest.approx(0.075)
    assert fit["r_squared"] == pytest.approx(1)


def test_archived_smollm2_rem_3hop_s42_invariants() -> None:
    path = RESULTS_DIR / "rem_sleep_3hop_smollm2-1.7b_s42.json"
    assert path.exists(), f"Missing archived 3-hop REM artifact: {path}"
    data = json.loads(path.read_text(encoding="utf-8"))
    arms = data["arms"]
    for req in ("lora_mb8", "v1_wonm_no_sleep", "nrem_sleep_only", "rem_sleep_wonm"):
        assert req in arms

    # All baselines stay at 0% on consolidated 3-hop A->D Direct & UnseenPara
    for baseline in ("lora_mb8", "v1_wonm_no_sleep", "nrem_sleep_only"):
        sp = arms[baseline]["final"]["em_by_rem_split"]["rem_consolidated_20"]
        assert float(sp["ad_direct_em"]) == 0.0
        assert float(sp["ad_para_direct_em"]) == 0.0
        assert float(sp["ac_direct_em"]) == 0.0

    # Recursive 3-hop REM hits 100% Direct A->D (20/20) and 100% UnseenPara A->D (20/20)
    rem_sp = arms["rem_sleep_wonm"]["final"]["em_by_rem_split"]
    assert float(rem_sp["rem_consolidated_20"]["ad_direct_em"]) == 100.0
    assert float(rem_sp["rem_consolidated_20"]["ad_para_direct_em"]) == 100.0
    assert float(rem_sp["rem_consolidated_20"]["ac_direct_em"]) == 80.0
    assert float(rem_sp["rem_heldout_10"]["ad_direct_em"]) <= 20.0
    assert float(arms["rem_sleep_wonm"]["final"]["wt_kl"]) < 0.015
    assert float(arms["lora_mb8"]["final"]["wt_kl"]) / float(arms["rem_sleep_wonm"]["final"]["wt_kl"]) >= 8.0

    # Sleep-2 (A->B->C) & Sleep-3 (recursive A->C->D) blind gating separation
    ra2 = arms["rem_sleep_wonm"]["sleep2_event"]["rem_audit"]
    assert float(ra2["true_chain_recall_pct"]) == 100.0
    assert float(ra2["joint_precision_pct"]) == 100.0
    assert float(ra2["false_chain_rate_pct"]) == 0.0
    sep2 = ra2["dist_separation"]
    assert float(sep2["hard_city_distractors"]["mean_entropy"]) / float(sep2["true_chains"]["mean_entropy"]) >= 50.0
    assert float(sep2["code_distractors"]["mean_entropy"]) / float(sep2["true_chains"]["mean_entropy"]) >= 65.0

    ra3 = arms["rem_sleep_wonm"]["sleep3_event"]["rem_audit"]
    assert float(ra3["true_chain_recall_pct"]) == 100.0
    sep3 = ra3["dist_separation"]
    e_true3 = float(sep3["true_consolidated_chains"]["mean_entropy"])
    assert e_true3 > 0.0
    assert float(sep3["hard_pact_distractors"]["mean_entropy"]) / e_true3 >= 30.0
    assert float(sep3["hard_city_distractors"]["mean_entropy"]) / e_true3 >= 10.0
    assert float(sep3["code_distractors"]["mean_entropy"]) / e_true3 >= 20.0


def test_statistical_significance_audit_json_and_recompute_parity() -> None:
    audit_path = RESULTS_DIR / "statistical_significance_audit.json"
    assert audit_path.exists(), f"Missing statistical significance audit: {audit_path}"
    archived = json.loads(audit_path.read_text(encoding="utf-8"))
    live = stats_sig.build_statistical_audit(RESULTS_DIR)
    _assert_json_close(archived, live, path="statistical_significance_audit")

    # (a) Breakthrough C 2-hop REM vs NREM (pooled n=100 + 400-row entropy separation)
    bc = archived["breakthrough_c_2hop_rem"]
    assert bc["pooled_n_consolidated"] == 100
    assert bc["pooled_direct_ac_rem_vs_nrem"]["k_treatment"] == 89
    assert bc["pooled_direct_ac_rem_vs_nrem"]["fisher"]["p_two_sided"] < 1e-35
    assert bc["pooled_para_ac_rem_vs_nrem"]["k_treatment"] == 98
    assert bc["pooled_para_ac_rem_vs_nrem"]["fisher"]["p_two_sided"] < 1e-50
    assert bc["per_row_entropy_separation_400"]["true_vs_hard_city"]["p_mann_whitney_two_sided"] < 1e-30
    assert bc["per_row_entropy_separation_400"]["true_vs_code"]["p_mann_whitney_two_sided"] < 1e-30

    # (b) Breakthrough C++ 3-hop REM vs NREM (20/20 vs 0/20 -> exact Fisher p < 1e-11 one-sided)
    bc3 = archived["breakthrough_c_plus_3hop_rem"]
    d_ad = bc3["direct_ad_cons20_rem_vs_nrem"]
    assert d_ad["k_treatment"] == 20 and d_ad["k_control"] == 0
    assert d_ad["fisher"]["p_one_sided_greater"] < 1e-11
    assert d_ad["fisher"]["p_two_sided"] < 2e-11
    assert d_ad["mcnemar"]["p_two_sided"] < 1e-5
    assert bc3["sleep2_rem2_abc_gating"]["fisher_linked_vs_all_unlinked"]["p_two_sided"] < 1e-20
    assert bc3["sleep3_rem3_acd_gating"]["fisher_cons_linked_vs_all_unlinked"]["p_two_sided"] < 1e-10

    # (c) Breakthrough D Schema-Sleep Code v3.1 vs NREM (n=24 paired unseen tasks)
    bd = archived["breakthrough_d_code_schema_v31"]["pooled_24_tasks"]["schema_vs_nrem"]
    assert bd["unseen_pytest_pass"]["k_treatment"] == 6 and bd["unseen_pytest_pass"]["k_control"] == 0
    assert bd["unseen_pytest_pass"]["fisher"]["p_two_sided"] < 0.05
    assert bd["unseen_pytest_pass"]["mcnemar"]["p_two_sided"] < 0.05
    assert bd["import_recall_paired"]["p_perm_two_sided"] < 0.05
    assert bd["symbol_recall_paired"]["p_perm_two_sided"] < 0.005

    # (d) Breakthrough B Zero-Buffer Contrastive vs Naive Free & Ortho-ZeroBuf KL suppression
    bb = archived["breakthrough_b_zerobuf_contrastive"]
    assert bb["pooled_cycle2_all_j40_contrastive_vs_naive"]["p_two_sided"] < 1e-5
    assert bb["pooled_cycle2_kept_j40_contrastive_vs_naive"]["p_two_sided"] < 0.05
    assert bb["qwen3_4b_n600"]["stored_prompt_bytes_zerobuf"] == 0
    assert bb["qwen3_4b_n600"]["kl_summary"]["ortho_zb_vs_upper_kl_ratio"] >= 4.15

    # (e) Breakthrough A Ortho-Sleep vs Unprojected (20 cycles) & Soft-Rollover (30 cycles)
    ba = archived["breakthrough_a_ortho_sleep_30cycles"]
    u20 = ba["pooled_20_cycles_vs_unprojected_svd_kl"]
    v30 = ba["pooled_30_cycles_vs_v1_soft_rollover"]
    assert u20["n_pairs"] == 20 and u20["p_wilcoxon_two_sided"] < 1e-3 and u20["cohens_dz"] >= 1.5
    assert v30["n_pairs"] == 30 and v30["p_wilcoxon_two_sided"] < 1e-5 and v30["cohens_dz"] >= 1.7


# ---------------------------------------------------------------------------
# 3. Recursive 3-Hop REM (`rem_sleep_3hop.py`) Structural & Self-Test Checks
# ---------------------------------------------------------------------------
def test_rem_sleep_3hop_structure_label_blind_and_self_test() -> None:
    ds = rem3.build_rem_3hop_dataset()
    chains = ds["chains"]
    assert len(chains) == 30
    assert len(ds["c1_hard_city"]) == 25
    assert len(ds["c1_code"]) == 25
    assert len(ds["c2_hard_pact"]) == 25
    assert len(ds["c2_code"]) == 25
    assert len(ds["c3_distractors"]) == 50

    # Verify pairwise disjointness across org, city, pact, and currency codes
    orgs = {c["org"] for c in chains}
    cities = {c["city"] for c in chains}
    pacts = {c["pact"] for c in chains}
    currs = {c["curr"] for c in chains}
    assert len(orgs) == len(cities) == len(pacts) == len(currs) == 30
    assert orgs.isdisjoint(cities) and cities.isdisjoint(pacts) and pacts.isdisjoint(currs)

    # Verify 100% label-blind Wake views across all 3 cycles (plain {"q", "a"} views only)
    for hop in ("ab", "bc", "cd"):
        _prompts, plain_items = rem3.wake_schedule_3hop(ds, hop=hop, seed=42)
        assert len(plain_items) == 160
        assert all(set(item.keys()) == {"q", "a"} for item in plain_items)

    # Verify Theorem 5 depth-3 threshold parameters are exposed with backward-compatible defaults
    import inspect
    s3_sig = inspect.signature(rem3.RecursiveREMSleepWONMController.sleep_recursive_rem_svd_kl)
    for param_name in ("rem3_min_logp", "rem3_min_margin", "rem3_max_entropy", "rem3_min_hop2_margin"):
        assert param_name in s3_sig.parameters
        assert s3_sig.parameters[param_name].default is None
    d3_sig = inspect.signature(rem3.RecursiveREMSleepWONMController.discover_rem3_bridges_blind)
    assert "min_hop2_margin" in d3_sig.parameters

    assert rem3.self_test_rem_3hop() == 0


# ---------------------------------------------------------------------------
# 4. Hardened Code Schema Sleep v3.2 (`wonm_repo_sleep_v3_2.py`) Checks
# ---------------------------------------------------------------------------
def test_wonm_repo_sleep_v3_2_zero_leakage_fail_closed_and_kl() -> None:
    # Zero repo-specific identifier leakage in generic templates
    forbidden_terms: set[str] = set()
    for repo in list(rb2.REPOS_V1) + list(rb2.MIGRATIONS_V2):
        rid = str(repo["id"])
        forbidden_terms.add(rid.lower())
        for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_]+", str(repo.get("api_card", ""))):
            if len(tok) >= 7 and tok.lower() not in {
                "dataclass", "exception", "optional", "returns", "default", "mapping",
                "boolean", "integer", "payload", "version", "summary", "records", "results",
                "entries", "queries", "methods", "classes", "modules", "factory", "handler",
                "context", "manager", "storage", "service", "options", "warning", "invalid",
                "missing", "expired", "already", "unknown", "deleted", "created", "updated",
                "applied", "pending", "timeout", "counter", "average", "minimum", "maximum",
            }:
                if "_" in tok or any(c.isupper() for c in tok[1:]):
                    forbidden_terms.add(tok.lower())

    assert len(code32.GENERIC_SCHEMA_TEMPLATES) >= 6
    for tmpl in code32.GENERIC_SCHEMA_TEMPLATES:
        assert "{repo}" in tmpl
        low = tmpl.lower()
        for term in forbidden_terms:
            assert term not in low, f"Repo-specific symbol '{term}' leaked into generic template!"

    # Fail-closed empty API card check
    ok_empty, reason_empty = code32.verify_dream_self_consistency(
        "from demo_pkg.core import Engine\ndef run(): return Engine()\n",
        "demo_pkg",
        "",
    )
    assert not ok_empty and reason_empty == "empty_recalled_api"

    # Signature consistency rejects undeclared keyword argument strictly from recalled API card
    recalled_card = (
        "from demo_pkg.core import Engine\n"
        "class Engine:\n"
        "    def __init__(self, limit: int) -> None: ...\n"
        "    def push(self, key: str) -> bool: ...\n"
    )
    ok_bad_sig, _ = code32.verify_signature_consistency(
        "from demo_pkg.core import Engine\n"
        "def demo():\n"
        "    e = Engine(limit=5)\n"
        "    return e.push(key='a', bogus_arg=99)\n",
        "demo_pkg",
        recalled_card,
    )
    assert not ok_bad_sig

    ok_good_sig, _ = code32.verify_signature_consistency(
        "from demo_pkg.core import Engine\n"
        "def demo():\n"
        "    e = Engine(limit=5)\n"
        "    return e.push(key='a')\n",
        "demo_pkg",
        recalled_card,
    )
    assert ok_good_sig

    # Exact coarsened KL non-negativity (Data Processing Inequality)
    t_logits = torch.tensor([[[3.0, 1.5, 0.2, -1.0, -2.5]]])
    s_logits = torch.tensor([[[1.0, 2.0, 0.5, -0.5, -1.5]]])
    t_lp = F.log_softmax(t_logits, dim=-1)
    top_idx = t_lp.topk(2, dim=-1).indices
    t_coarse = code32.coarsened_log_probs(t_logits, top_idx, has_other=True)
    kl_same = float(code32.exact_coarsened_topk_kl(t_logits, top_idx, t_coarse, has_other=True).item())
    kl_diff = float(code32.exact_coarsened_topk_kl(s_logits, top_idx, t_coarse, has_other=True).item())
    assert abs(kl_same) < 1e-6 and kl_diff > 0.0

    # Isolated subprocess environment strips leaked PYTHONPATH
    env = code32._build_sanitized_subprocess_env(Path("/tmp/isolated_repo_root"))
    assert env["PYTHONPATH"] == str(Path("/tmp/isolated_repo_root"))
    assert env["PYTHONDONTWRITEBYTECODE"] == "1"


# ---------------------------------------------------------------------------
# 5. Mechanistic Weight Audit (`mechanistic_weight_audit.py`) Geometry & Test
# ---------------------------------------------------------------------------
def test_mechanistic_weight_audit_geometry_and_self_test() -> None:
    g = torch.Generator().manual_seed(17)
    d_out, d_in, r_bg, r_upd = 16, 32, 6, 4
    q_all, _ = torch.linalg.qr(torch.randn(d_in, r_bg + r_upd, generator=g, dtype=torch.float64))
    bg = q_all[:, :r_bg].T.contiguous()           # [r_bg, d_in]
    orth_rows = q_all[:, r_bg:].T.contiguous()    # [r_upd, d_in], strictly orthogonal to bg
    b_fac = torch.randn(d_out, r_upd, generator=g, dtype=torch.float64)

    # Strictly orthogonal update -> 0 background energy fraction & 90-degree principal angles
    fg_orth = mwa.factor_geometry(b_fac, orth_rows, bg)
    dg_orth = mwa.dense_geometry(b_fac @ orth_rows, bg, leading_rank=r_upd)
    assert fg_orth["bg_energy_fraction"] < 1e-12
    assert dg_orth["bg_energy_fraction"] < 1e-12
    assert all(ang > 89.9 for ang in fg_orth["principal_angles_deg"])

    # Aligned update lying inside bg span -> 100% background energy fraction & 0-degree principal angles
    aligned_rows = bg[:r_upd].clone()
    fg_al = mwa.factor_geometry(b_fac, aligned_rows, bg)
    assert fg_al["bg_energy_fraction"] > 0.999999
    assert all(ang < 0.1 for ang in fg_al["principal_angles_deg"])

    # Token score diagnostics finiteness ([n_layers, vocab] with (B_id, C_id) targets)
    logits = torch.tensor([[0.1, 4.5, 3.0, 1.0], [0.2, 1.5, 5.0, 2.0]])
    sc = mwa.token_scores(logits, (1, 2), alternative_targets=(3,))
    assert len(sc) == 2
    assert sc[0]["B"]["rank"] == 1 and sc[1]["C"]["rank"] == 1
    assert sc[1]["C"]["margin_vs_other_pacts"] == pytest.approx(3.0)
    assert math.isfinite(sc[1]["C"]["logp"])

    # End-to-end CPU self-test
    mwa.self_test()


# ---------------------------------------------------------------------------
# 6. Drop-In Unified API (`wonm_unified_v2.py`) Contract & Self-Test Checks
# ---------------------------------------------------------------------------
def test_wonm_unified_v2_api_contract_and_self_test() -> None:
    assert unified.VALID_SLEEP_MODES == (
        "ortho_sleep",
        "ortho_zerobuf",
        "rem_sleep",
        "schema_code_sleep",
    )
    assert unified.self_test_unified_api() == 0

@pytest.fixture
def small_engine():
    torch.manual_seed(42)
    model, tok = unified._make_cpu_test_model()
    model.lm_head.weight = model.model.embed_tokens.weight
    cfg = unified.WONMUnifiedConfig(top_k=8, steps_per_example=1, sleep_epochs=1,
                                    k_bg=3, k_mem_per_cycle=2, k_max=6, sleep_rank=2)
    engine = unified.WONMSleepEngine(model, tok, cfg)
    engine.calibrate_background(torch.randint(4, 80, (2, 12)), ["Which city?"], kl_top_k=8)
    return engine


def test_unified_rejects_thaw_and_same_size_rebinding(small_engine):
    e = small_engine
    head = e.model.lm_head
    assert e.verify_parameter_count()["trainable_param_count"] == 0
    head.weight.requires_grad_(True)
    with pytest.raises(RuntimeError, match="trainable="):
        e.verify_parameter_count()
    head.weight.requires_grad_(False)
    proj = e.down_mods[0]
    proj.weight = torch.nn.Parameter(proj.weight.detach().clone(), requires_grad=False)
    with pytest.raises(RuntimeError, match="bindings_match=False"):
        e.verify_parameter_count()


def test_unified_single_token_answer_at_bpe_seam():
    from types import SimpleNamespace

    class MergeTokenizer:
        eos_token_id = 4

        def __call__(self, text, **_):
            tokens = {"prefixA": [1, 2], "B": [3], "prefixAB": [1, 5]}
            return SimpleNamespace(input_ids=tokens[text])

    inputs, labels, boundary = unified._answer_pair(MergeTokenizer(), "prefixA", "B")
    assert boundary == 2
    assert inputs.tolist() == [[1, 2, 3, 4]]
    assert labels.tolist() == [[-100, -100, 3, 4]]


def test_unified_schema_sleep_trains_accepted_code(small_engine, monkeypatch):
    e = small_engine
    e.cfg.code_templates = ["Implement a wrapper for {repo}."]
    e.cfg.code_sleep_epochs = 1
    card = "from demo_pkg.api import build, Result\n# Result(value: int)\n# build(data, /, *, scale=1) -> Result"
    code = "def demo(data):\n    from demo_pkg.api import build\n    return build(data, scale=2).value"
    e.wake_learn({"q": "What does the API expose?", "a": "build"},
                 repo_api_prompts={"demo_pkg": "valid card", "empty_pkg": "empty card"})

    def generate(model, tok, prompts, **kwargs):
        if prompts == ["valid card"]:
            return [card]
        if prompts == ["empty card"]:
            return ["unknown"]
        return [code if "demo_pkg" in p else "build" for p in prompts]

    monkeypatch.setattr(unified.wsv2, "batched_generate", generate)
    event = e.sleep_consolidate("schema_code_sleep")
    assert event["mode_details"] == {"n_repos_probed": 2, "n_empty_recalled_api": 1,
                                     "n_ast_checked": 1, "n_ast_passed": 1}
    assert event["n_dreams"] == 2 and event["n_opt_steps"] > 0
    assert event["param_delta"] == 0
    e.wake_learn({"q": "Which city hosts Kestrel?", "a": "Kyoto"})
    assert e.sleep_consolidate("ortho_sleep")["cycle"] == 2
    assert [ev["cycle"] for ev in e._ortho_ctrl.sleep_events] == [1, 2]
    assert [ev["cycle"] for ev in e._zb_ctrl.sleep_events] == [1, 2]


def test_unified_wake_batch_and_prompt_mode_rollback(small_engine):
    e = small_engine
    item = {"q": "Which city hosts Kestrel?", "a": "Kyoto"}
    e.wake_learn(item, repo_api_prompts={"Kestrel": "Describe its API"})
    stored = e.stored_prompt_bytes
    before = {k: v.clone().view(torch.uint8) for k, v in e.model.state_dict().items()}
    with pytest.raises(KeyError):
        e.wake_learn([item, {"q": "missing answer"}], zero_buffer=True)
    assert e.stored_prompt_bytes == stored and e.wake_examples_total == 1
    assert e._cycle_repo_api_prompts == {"Kestrel": "Describe its API"}
    assert all(torch.equal(before[k], v.view(torch.uint8)) for k, v in e.model.state_dict().items())
    assert e.wake_learn(item, zero_buffer=True)["stored_prompt_bytes"] == 0
    assert not e._unlabeled_rem_questions and not e._cycle_repo_api_prompts


def test_unified_late_fault_restores_delegated_state_and_live_wrapper(small_engine, monkeypatch):
    e = small_engine
    e.wake_learn({"q": "Which city hosts Kestrel?", "a": "Kyoto"})
    ctrl, zb = e._ortho_ctrl, e._zb_ctrl
    before = {k: v.clone().view(torch.uint8) for k, v in e.model.state_dict().items()}
    original_rng = torch.get_rng_state()
    original_basis = ctrl.bases_in[0].V_prot.clone()
    zb.med_bg.fill_(13)  # Detect a rollback that copies the primary over both controllers.
    original_usage = ctrl.usage_count.clone()
    original_modes = [m.training for m in e.model.modules()]
    real_verify = e.verify_parameter_count

    def fail_after_merge():
        if ctrl.sleep_events:
            assert ctrl._past_prompts_seen_total > 0 and ctrl._cohort_probes
            mlp = e.layers[0].mlp
            mlp.up_proj = torch.nn.Sequential(mlp.up_proj)
            e.model.lm_head.weight = torch.nn.Parameter(e.model.lm_head.weight.clone())
            e.tok.padding_side = "left"
            raise RuntimeError("injected post-merge fault")
        return real_verify()

    with monkeypatch.context() as m:
        m.setattr(e, "verify_parameter_count", fail_after_merge)
        with pytest.raises(RuntimeError, match="injected post-merge fault"):
            e.sleep_consolidate()
    assert e.verify_parameter_count()["trainable_param_count"] == 0
    assert e.model.lm_head.weight is e.model.model.embed_tokens.weight
    assert all(torch.equal(before[k], v.view(torch.uint8)) for k, v in e.model.state_dict().items())
    assert not ctrl._cohort_probes and not ctrl.sleep_events and not e.sleep_history
    assert ctrl._cum_dw_fro_sq == 0 and ctrl._past_prompts_seen_total == 0
    assert torch.equal(ctrl.usage_count, original_usage) and torch.all(zb.med_bg == 13)
    assert torch.equal(ctrl.bases_in[0].V_prot, original_basis)
    assert torch.equal(torch.get_rng_state(), original_rng)
    assert [m.training for m in e.model.modules()] == original_modes
    assert e.tok.padding_side == "right"
    assert e.sleep_consolidate()["cycle"] == 1
