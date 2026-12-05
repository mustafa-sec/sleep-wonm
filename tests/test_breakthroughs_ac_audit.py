"""Independent CPU regression & AC-redteam audit tests for Breakthroughs B+, C, and D.

Complements `tests/test_wonm_v2.py` and `tests/test_theory_bounds.py` by exercising
every Area-Chair methodological hardening invariant in:
  - `rem_sleep_2hop.py` (Breakthrough C)
  - `wonm_repo_sleep_v3_1.py` (Breakthrough B+)
  - `zerobuf_sleep_wonm.py` (Breakthrough D)
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

WONM_V2_DIR = Path(__file__).resolve().parent.parent
if str(WONM_V2_DIR) not in sys.path:
    sys.path.insert(0, str(WONM_V2_DIR))

import rem_sleep_2hop as rem2  # noqa: E402
import wonm_repo_sleep_v3_1 as repo31  # noqa: E402
import zerobuf_sleep_wonm as zb  # noqa: E402


# ===========================================================================
# 1. Breakthrough C: Associative REM Sleep 2-Hop (`rem_sleep_2hop.py`)
# ===========================================================================
def test_rem_label_blind_schedule_and_exact_alias_fail_closed_cot() -> None:
    ds = rem2.build_rem_benchmark_dataset()
    c1_qs, c1_views = rem2.wake_schedule(ds, "ab", seed=42)
    _, c2_views = rem2.wake_schedule(ds, "bc", seed=43)

    # Every Wake view must carry strictly {"q", "a"} with zero class/chain tags.
    assert len(c1_qs) == len(ds["chains"]) + len(ds["c1_distractors"])
    assert len(c1_views) == 2 * len(c1_qs)
    for item in c1_views + c2_views:
        assert set(item.keys()) == {"q", "a"}

    # Strict exact alias matching rejects negated or padded wrong strings.
    assert rem2.exact_alias("Cobalt.", ["Cobalt"])
    assert not rem2.exact_alias("Not Cobalt", ["Cobalt"])
    assert not rem2.exact_alias("Kyoto or Cobalt", ["Cobalt"])

    # CoT extractor MUST fail closed (empty string) when 'Answer:' marker is missing,
    # and retain trailing suffix lines so padded wrong outputs fail exact_alias.
    assert rem2.extract_final_cot_answer("Kestrel Bio is in Kyoto, so Cobalt.") == ""
    trailing = rem2.extract_final_cot_answer("Step 1: Kyoto.\nAnswer: Cobalt\nExtra.")
    assert trailing == "Cobalt\nExtra."
    assert not rem2.exact_alias(trailing, ["Cobalt"])
    clean = rem2.extract_final_cot_answer("Step 1: Kyoto.\nAnswer: Cobalt.")
    assert clean == "Cobalt."
    assert rem2.exact_alias(clean, ["Cobalt"])


def test_rem_confidence_gating_and_nonfinite_rejection() -> None:
    good_h1 = {"text": "Kyoto", "mean_logp": -0.05, "min_margin": 3.5, "first_margin": 3.5, "mean_entropy": 0.1}
    good_h2 = {"text": "Cobalt", "mean_logp": -0.10, "min_margin": 3.1, "first_margin": 3.1, "mean_entropy": 0.2}
    assert rem2.is_confident_rem_chain(good_h1, good_h2)

    # Nonfinite confidence scores must always be rejected.
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        bad_h2 = {**good_h2, "mean_logp": bad_val}
        assert not rem2.is_confident_rem_chain(good_h1, bad_h2)

    # Self-echo (B == C) and unknown/empty outputs must be rejected.
    assert not rem2.is_confident_rem_chain(good_h1, {**good_h2, "text": "Kyoto"})
    assert not rem2.is_confident_rem_chain(good_h1, {**good_h2, "text": "Unknown"})


def test_rem_coarsened_kl_dpi_and_zero_grad_identity() -> None:
    # Unequal-tail case where naive truncated top-K sum turns negative,
    # while exact (K+1)-bucket coarsened KL stays nonnegative and <= full KL.
    teacher = torch.tensor([[[4.0, 3.0, 0.2, 0.2, 0.2, 0.2]]], dtype=torch.float64)
    student = torch.tensor([[[3.9, 3.1, -3.0, -3.0, -3.0, -3.0]]], dtype=torch.float64)
    top_idx = teacher.topk(2, dim=-1).indices

    p_full = F.log_softmax(teacher, dim=-1)
    q_full = F.log_softmax(student, dim=-1)
    kl_full = float((p_full.exp() * (p_full - q_full)).sum(-1).item())
    raw_trunc = float((p_full.gather(-1, top_idx).exp() * (p_full.gather(-1, top_idx) - q_full.gather(-1, top_idx))).sum(-1).item())
    assert raw_trunc < 0.0

    p_c = rem2.coarsened_log_probs(teacher, top_idx, has_other=True)
    q_c = rem2.coarsened_log_probs(student, top_idx, has_other=True)
    kl_c = float(F.kl_div(q_c, p_c, log_target=True, reduction="none").sum(-1).item())
    assert 0.0 <= kl_c <= kl_full + 1e-12

    # Exact zero gradient at teacher == student.
    stu_eq = teacher.clone().detach().requires_grad_(True)
    q_eq = rem2.coarsened_log_probs(stu_eq, top_idx, has_other=True)
    kl_eq = F.kl_div(q_eq, p_c.detach(), log_target=True, reduction="none").sum()
    kl_eq.backward()
    assert stu_eq.grad is not None
    assert float(stu_eq.grad.abs().max().item()) < 1e-12


def test_rem_self_test_end_to_end() -> None:
    assert rem2.self_test_rem_sleep() == 0


# ===========================================================================
# 2. Breakthrough B+: Hardened Repo Schema Sleep v3.1 (`wonm_repo_sleep_v3_1.py`)
# ===========================================================================
def test_repo_v3_1_sanitized_env_and_fail_closed_ast() -> None:
    os.environ["WONM_AUDIT_SENTINEL_SECRET"] = "must_not_leak"
    try:
        env = repo31._build_sanitized_subprocess_env(Path("/tmp/fake_repo_root"))
    finally:
        os.environ.pop("WONM_AUDIT_SENTINEL_SECRET", None)

    assert "WONM_AUDIT_SENTINEL_SECRET" not in env
    assert env["PYTHONPATH"] == str(Path("/tmp/fake_repo_root"))
    assert env["PYTHONNOUSERSITE"] == "1"
    assert env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] == "1"
    assert env["PYTHONDONTWRITEBYTECODE"] == "1"

    # Empty recalled API MUST fail closed rather than bypassing symbol checks.
    ok_empty, reason_empty = repo31.verify_dream_self_consistency(
        "from velox_ledger.engine import VaultLedger\n\ndef demo_fn(items):\n    return [item for item in items]\n",
        repo_id="velox_ledger",
        recalled_api="No imports or symbols recalled here.",
    )
    assert not ok_empty
    assert reason_empty == "empty_recalled_api"

    # Undeclared symbol import must fail closed.
    recalled = "from velox_ledger.errors import VaultFrozenError\nfrom velox_ledger.engine import VaultLedger\n"
    ok_bad, reason_bad = repo31.verify_dream_self_consistency(
        "from velox_ledger.errors import FakeHallucinatedError\n\ndef fn(items):\n    return list(items)\n",
        repo_id="velox_ledger",
        recalled_api=recalled,
    )
    assert not ok_bad
    assert "hallucinated" in reason_bad or "undeclared" in reason_bad or "FakeHallucinatedError" in reason_bad


def test_repo_v3_1_boundary_safe_tokens_coarsened_kl_and_balanced_nrem() -> None:
    class _MergeTok:
        eos_token_id = 99
        eos_token = ""

        def __call__(self, text: str, add_special_tokens: bool = False):
            # Simulate a tokenizer where concatenating raw strings merges boundary tokens.
            if text == "AB":
                ids = [77]
            elif text == "A":
                ids = [10, 11]
            elif text == "B":
                ids = [12, 13, 14]
            else:
                ids = [ord(c) % 50 + 1 for c in text]
            return type("E", (), {"input_ids": ids})()

    tok = _MergeTok()
    pair = repo31.build_boundary_safe_pair(tok, "A", "B", max_seq_len=32)
    assert pair is not None
    inp, lbl, p_len = pair
    assert p_len == 2
    assert inp[0].tolist() == [10, 11, 12, 13, 14, 99]
    assert lbl[0].tolist() == [-100, -100, 12, 13, 14, 99]

    # Balanced NREM replication matches exact target budget without dropping items.
    base_items = [("p1", "y1"), ("p2", "y2"), ("p3", "y3")]
    matched = repo31._replicate_balanced(base_items, target_count=10)
    assert len(matched) == 10
    assert matched[:3] == base_items

    # Exact coarsened Top-K + Other KL satisfies DPI and matches full KL when K == V.
    t_logits = torch.tensor([[[3.5, 2.5, 0.1, 0.1, 0.1]]], dtype=torch.float32)
    s_logits = torch.tensor([[[3.4, 2.6, -2.5, -2.5, -2.5]]], dtype=torch.float32)
    top_idx = t_logits.topk(2, dim=-1).indices
    t_lp_full = F.log_softmax(t_logits.double(), dim=-1)
    t_top_lp = t_lp_full.gather(-1, top_idx).float()
    kl_c = float(repo31.exact_coarsened_topk_kl(s_logits, top_idx, t_top_lp).item())
    s_lp_full = F.log_softmax(s_logits.double(), dim=-1)
    kl_f = float((t_lp_full.exp() * (t_lp_full - s_lp_full)).sum(-1).item())
    assert 0.0 <= kl_c <= kl_f + 1e-6


def test_repo_v3_1_self_test_end_to_end() -> None:
    assert repo31.self_test_code_sleep() == 0


# ===========================================================================
# 3. Breakthrough D: Zero-Buffer Contrastive Sleep (`zerobuf_sleep_wonm.py`)
# ===========================================================================
def test_zerobuf_contrastive_invalid_rejection_and_toggle_parity() -> None:
    # Parameter guards must reject negative or nonfinite gamma/tau.
    lw = torch.tensor([[2.0, 1.0, -5.0, -5.0]], dtype=torch.float32)
    lb = torch.tensor([[1.0, 2.0, -5.0, -5.0]], dtype=torch.float32)
    with pytest.raises(ValueError):
        zb.contrastive_wake_delta_logits(lw, lb, gamma=-0.1)
    with pytest.raises(ValueError):
        zb.contrastive_wake_delta_logits(lw, lb, tau_plaus=float("nan"))

    # Nonfinite row MUST become all -inf (no unmasked Wake fallback) and sample_top_p returns -1.
    lw_bad = torch.tensor([[2.0, 1.0, 0.0], [float("nan"), 1.0, 0.0]], dtype=torch.float32)
    lb_bad = torch.tensor([[1.0, 2.0, 0.0], [1.0, 1.0, 0.0]], dtype=torch.float32)
    z = zb.contrastive_wake_delta_logits(lw_bad, lb_bad, gamma=1.2, tau_plaus=math.log(10.0))
    assert torch.isfinite(z[0]).any()
    assert torch.isneginf(z[1]).all()
    sampled = zb.sample_top_p(z, temperature=0.9, top_p=0.92, uniforms=torch.tensor([[0.5], [0.5]]))
    assert int(sampled[0, 0].item()) >= 0
    assert int(sampled[1, 0].item()) == -1

    # SparseDeltaToggle must match materialized W_down edit to float32 precision and restore cleanly.
    torch.manual_seed(7)
    lin = nn.Linear(8, 6, bias=False)
    x = torch.randn(3, 4, 8)
    cols = torch.tensor([1, 4, 6], dtype=torch.long)
    delta = torch.randn(6, 3) * 0.25

    with torch.no_grad():
        base_out = lin(x).clone()
        w_mat = lin.weight.clone()
        w_mat[:, cols] += delta
        mat_out = F.linear(x, w_mat)

    toggle = zb.SparseDeltaToggle([lin], {0: (cols, delta)})
    toggle.install()
    try:
        toggle.enabled = False
        assert torch.equal(lin(x), base_out)
        toggle.enabled = True
        assert torch.allclose(lin(x), mat_out, atol=1e-6, rtol=1e-5)
    finally:
        toggle.remove()
    assert torch.equal(lin(x), base_out)


def test_zerobuf_batch_regrouping_invariance_and_self_test() -> None:
    # Verify recall_and_score_wake_surprise yields identical surprise scores regardless of batch order.
    class _ToyTok:
        eos_token_id = 0
        pad_token_id = 0
        eos_token = ""

        def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
            return [((ord(c) - 32) % 15) + 1 for c in s[:12]] or [1]

        def decode(self, ids, skip_special_tokens: bool = True) -> str:
            return "".join(chr(65 + (int(i) % 26)) for i in ids if int(i) != 0)

        def __call__(self, text, add_special_tokens: bool = False):
            return type("E", (), {"input_ids": self.encode(text)})()

    class _ToyLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(20, 8)
            self.lin = nn.Linear(8, 20, bias=False)

        def forward(self, input_ids: torch.Tensor, attention_mask=None, use_cache: bool = False):
            h = self.emb(input_ids)
            return type("O", (), {"logits": self.lin(h)})()

    torch.manual_seed(11)
    model = _ToyLM()
    tok = _ToyTok()
    cols = torch.tensor([0, 2], dtype=torch.long)
    delta = torch.randn(20, 2) * 0.3
    toggle = zb.SparseDeltaToggle([model.lin], {0: (cols, delta)})
    toggle.install()
    try:
        qs = ["Alpha question", "Beta longer question string", "Gamma?"]
        r1 = zb.recall_and_score_wake_surprise(model, tok, toggle, qs, max_a_tokens=3, gen_bsz=3, score_bsz=3)
        r2 = zb.recall_and_score_wake_surprise(model, tok, toggle, list(reversed(qs)), max_a_tokens=3, gen_bsz=1, score_bsz=1)
        by_q1 = {d["q"]: d["surprise"] for d in r1}
        by_q2 = {d["q"]: d["surprise"] for d in r2}
        assert set(by_q1.keys()) == set(by_q2.keys())
        for q in by_q1:
            assert abs(by_q1[q] - by_q2[q]) < 1e-5
    finally:
        toggle.remove()

    assert zb.self_test_zerobuf() == 0
