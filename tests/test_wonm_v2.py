"""
Unified CPU Unit-Test Suite for WONM v2 (Pillars 1-4 + Sanitize Compliance)
===========================================================================

Covers:
  1. Pillar 2 (`fast_wonm_kernel.py`): `FastDenseWONM` & `FastMoEWONM` exact
     gradient/weight parity (<1e-6 vs reference `DenseWONM`/`MoEWONM`),
     `residual_bypass` zero-body-backward mode, NaN/Inf guards, and exact
     bitwise undo.
  2. Pillar 1 (`wonm_sleep_v2.py`): `SleepWONMController` (`v2_sleep_recal` &
     `v2_sleep_svd_kl`) cycle usage reset, load-bearing core shielding,
     KL-anchored dream consolidation, clean adapter unwrapping, and bitwise undo.
  3. Pillar 3 (`wonm_repo_bench_v2.py`): `RepoScopedFastWONM` atomic views,
     targeted v1 -> v2 per-repo rollback with 0.0 sibling drift, zero prompt
     and Task-B leakage, and isolated real pytest execution.
  4. Pillar 4 (`wonm_sleep_2hop_v2.py`): Cross-Sleep 2-Hop & Knowledge
     Superseding zero-contamination & entity-disjointness guards, strict
     post-'Answer:' CoT extraction, two-cycle smoke, and bitwise restore.
  5. Hygiene: `sanitize_check.py` compliance across `wonm-v2/` Python code
     and release-facing documentation.
"""
from __future__ import annotations

import math
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from typing import Optional

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

WONM_V2_DIR = Path(__file__).resolve().parent.parent
RELEASES_WONM_DIR = WONM_V2_DIR.parent / "releases" / "wonm"
SANITIZE_SCRIPT = RELEASES_WONM_DIR / "scripts" / "sanitize_check.py"

for _p in (str(WONM_V2_DIR), str(RELEASES_WONM_DIR)):
    if Path(_p).is_dir() and _p not in sys.path:
        sys.path.insert(0, _p)


def _require_ref_wonm():
    """Import sibling reference module when present; skip cleanly in standalone bundles."""
    try:
        import wonm as _ref_wonm
        return _ref_wonm
    except ImportError:
        pytest.skip("standalone bundle without sibling reference checkout")


import fast_wonm_kernel as fwk  # noqa: E402
import wonm_sleep_v2 as wsv2  # noqa: E402
import ortho_sleep_wonm as osw  # noqa: E402
import wonm_sleep_moe_v2 as wsmoe  # noqa: E402
import verify_v2_claims as v2c  # noqa: E402
import wonm_repo_bench_v2 as wrb2  # noqa: E402
import wonm_sleep_2hop_v2 as ws2h  # noqa: E402


# ---------------------------------------------------------------------------
# Shared Tiny Synthetic Fixtures (Fast, Deterministic, CPU-Only)
# ---------------------------------------------------------------------------
class _StubTokenizer:
    """Minimal deterministic character tokenizer for fast CPU Sleep/2-Hop tests."""

    def __init__(self, vocab: int = 96):
        self.vocab = vocab
        self.eos_token = "</s>"
        self.eos_token_id = 1
        self.pad_token_id = 0
        self.padding_side = "right"
        self.chat_template = None

    def _enc_one(self, s: str) -> list[int]:
        ids = [2 + (ord(c) % (self.vocab - 4)) for c in s]
        return ids[:256] if ids else [2]

    def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
        return self._enc_one(s)

    def decode(self, ids: torch.Tensor, skip_special_tokens: bool = True) -> str:
        vals = ids.tolist() if isinstance(ids, torch.Tensor) else list(ids)
        chars = [chr(65 + (int(v) % 26)) for v in vals if not skip_special_tokens or int(v) > 1]
        return "".join(chars[:10]) or "A"

    def __call__(
        self,
        text,
        return_tensors: Optional[str] = None,
        padding: bool = False,
        truncation: bool = False,
        max_length: int = 256,
        add_special_tokens: bool = False,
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
        return {"input_ids": torch.tensor(padded, dtype=torch.long)}


class _GeneratableSwiGLULM(fwk.SyntheticSwiGLULM):
    """Extends SyntheticSwiGLULM with greedy `.generate()` for Sleep-WONM dreaming."""

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 6, **_kw) -> torch.Tensor:
        cur = input_ids
        for _ in range(min(4, max_new_tokens)):
            nxt = self.forward(cur).logits[:, -1, :].argmax(dim=-1, keepdim=True)
            cur = torch.cat([cur, nxt], dim=1)
        return cur


def _make_bf16_high_rms_lm(seed: int = 42, vocab: int = 96, d: int = 24, d_ff: int = 48, n_layers: int = 3):
    torch.manual_seed(seed)
    model = _GeneratableSwiGLULM(vocab=vocab, d_model=d, d_ff=d_ff, n_layers=n_layers)
    with torch.no_grad():
        for layer in model.model.layers:
            w = layer.mlp.down_proj.weight
            w.mul_(0.12 / max(float(w.float().pow(2).mean().sqrt().item()), 1e-8))
    return model.to(torch.bfloat16)


# ===========================================================================
# 1. Pillar 2: FastDenseWONM & FastMoEWONM Parity, Bypass, NaN Guard, Undo
# ===========================================================================
@pytest.mark.parametrize("folded", [False, True])
def test_fast_dense_step2_exact_grad_parity(folded: bool) -> None:
    torch.manual_seed(101)
    m_ref = fwk.SyntheticSwiGLULM(vocab=64, d_model=32, d_ff=64, n_layers=4)
    m_fast = fwk.SyntheticSwiGLULM(vocab=64, d_model=32, d_ff=64, n_layers=4)
    m_fast.load_state_dict(m_ref.state_dict())

    for p in m_ref.parameters():
        p.requires_grad_(False)
    for layer in m_ref.model.layers:
        layer.mlp.down_proj.weight.requires_grad_(True)
    for p in m_fast.parameters():
        p.requires_grad_(False)

    wrappers = [fwk.SparseDeltaDenseWrapper(l.mlp.down_proj, layer_idx=li).install() for li, l in enumerate(m_fast.model.layers)]
    cols_by_layer = [torch.tensor([li * 3, li * 3 + 5, li * 3 + 11, li * 3 + 19], dtype=torch.long) for li in range(4)]
    init_deltas = [torch.randn(32, 4) * 0.25 for _ in range(4)]
    params = []

    with torch.no_grad():
        for li in range(4):
            m_ref.model.layers[li].mlp.down_proj.weight.data[:, cols_by_layer[li]] += init_deltas[li]
            if folded:
                m_fast.model.layers[li].mlp.down_proj.weight.data[:, cols_by_layer[li]] += init_deltas[li]
                gs = nn.Parameter(torch.empty_like(init_deltas[li]))
                wrappers[li].active_folded = (cols_by_layer[li], gs)
                params.append(gs)
            else:
                dp = nn.Parameter(init_deltas[li].clone())
                wrappers[li].active_delta = (cols_by_layer[li], dp)
                params.append(dp)

    x = torch.randint(0, 64, (2, 12))
    y = x.clone()
    y[:, :5] = -100

    out_ref = m_ref(x, labels=y)
    out_ref.loss.backward()
    out_fast = m_fast(x, labels=y)
    out_fast.loss.backward()

    assert float((out_ref.logits - out_fast.logits).abs().max().item()) < 1e-6
    for p in m_fast.parameters():
        assert p.grad is None

    for li in range(4):
        g_ref = m_ref.model.layers[li].mlp.down_proj.weight.grad[:, cols_by_layer[li]]
        assert float((g_ref - params[li].grad).abs().max().item()) < 1e-6

    for w in wrappers:
        w.uninstall()


@pytest.mark.parametrize("alloc_policy", ["per_layer", "global"])
@pytest.mark.parametrize("per_layer_norm", [True, False])
@pytest.mark.parametrize("fuse_pass0_step1", [True, False])
def test_fast_dense_end_to_end_parity_ckpt_and_bitwise_undo(
    alloc_policy: str, per_layer_norm: bool, fuse_pass0_step1: bool
) -> None:
    ref_wonm = _require_ref_wonm()
    seed = 200 + (1 if alloc_policy == "global" else 0) + (2 if per_layer_norm else 0) + (4 if fuse_pass0_step1 else 0)
    torch.manual_seed(seed)
    m_d = fwk.SyntheticSwiGLULM(vocab=64, d_model=24, d_ff=48, n_layers=6)
    m_f = fwk.SyntheticSwiGLULM(vocab=64, d_model=24, d_ff=48, n_layers=6)
    m_f.load_state_dict(m_d.state_dict())
    base_sd = {k: v.clone() for k, v in m_d.state_dict().items()}

    ref_cfg = ref_wonm.WONMConfig(
        top_k=18,
        step_scale=0.30,
        max_lr=0.75,
        per_layer_norm=per_layer_norm,
        steps_per_example=3,
        c_max=1,
        bg_protect_quantile=0.80,
        alloc_policy=alloc_policy,
        scale_by_weight_rms=True,
        ref_weight_rms=0.025,
        surprise_gate=True,
    )
    fast_cfg = fwk.WONMConfig(**ref_cfg.__dict__, fuse_pass0_step1=fuse_pass0_step1)

    c_ref = ref_wonm.DenseWONM(m_d, ref_cfg)
    c_fast = fwk.FastDenseWONM(m_f, fast_cfg)

    bg_batches = [torch.randint(0, 64, (2, 12)) for _ in range(2)]
    assert float((c_ref.calibrate_background(bg_batches) - c_fast.calibrate_background(bg_batches)).abs().max().item()) < 1e-6

    for _ in range(3):
        x = torch.randint(0, 64, (1, 12))
        y = x.clone()
        y[:, :6] = -100
        ir = c_ref.learn_example(x, y, prompt_start=1, prompt_end=6)
        ifast = c_fast.learn_example(x, y, prompt_start=1, prompt_end=6)
        assert ir["n_claimed"] == ifast["n_claimed"] == 18
        assert abs(ir["loss_after"] - ifast["loss_after"]) < 1e-5
        for p in m_f.parameters():
            assert p.grad is None

    for pvs in (True, False):
        raw_x = torch.randint(0, 64, (1, 12))
        raw_y = raw_x.clone()
        raw_y[:, :2] = -100
        qa_x = torch.randint(0, 64, (1, 12))
        qa_y = qa_x.clone()
        qa_y[:, :6] = -100
        views = [(raw_x, raw_y, 0, None, True), (qa_x, qa_y, 1, 6, False)]
        vr = c_ref.learn_views(views, per_view_steps=pvs)
        vf = c_fast.learn_views(views, per_view_steps=pvs)
        assert vr["n_claimed"] == vf["n_claimed"] == 18
        assert abs(vr["loss_after"] - vf["loss_after"]) < 1e-5

    assert torch.equal(c_ref.usage_count, c_fast.usage_count)
    assert c_ref.n_clipped_steps == c_fast.n_clipped_steps
    for (k, pr), (_, pf) in zip(m_d.state_dict().items(), m_f.state_dict().items()):
        assert float((pr - pf).abs().max().item()) < 1e-6, f"Weight mismatch on {k}"

    probe = torch.randint(0, 64, (2, 10))
    with torch.no_grad():
        lr, lf = m_d(probe).logits, m_f(probe).logits
        rel = float((lr - lf).abs().max().item()) / max(1.0, float(lr.abs().max().item()))
    assert rel < 1e-6

    with tempfile.TemporaryDirectory() as tmpd:
        ckpt = Path(tmpd) / "dense_deltas.pt"
        c_fast.save_deltas(ckpt)
        m_rel = fwk.SyntheticSwiGLULM(vocab=64, d_model=24, d_ff=48, n_layers=6)
        m_rel.load_state_dict(base_sd)
        c_rel = ref_wonm.DenseWONM(m_rel, ref_cfg)
        c_rel.load_deltas(ckpt)
        with torch.no_grad():
            assert float((m_rel(probe).logits - lf).abs().max().item()) < 1e-6

    c_fast.restore_original_weights()
    for name, p in m_f.state_dict().items():
        assert torch.equal(p, base_sd[name]), f"Bitwise undo failed on {name}"
    c_fast.remove_wrappers()


@pytest.mark.parametrize("fuse_pass0_step1", [True, False])
def test_fast_dense_residual_bypass_drops_loss_zero_body_grad_and_undo(fuse_pass0_step1: bool) -> None:
    torch.manual_seed(301)
    m = fwk.SyntheticSwiGLULM(vocab=64, d_model=24, d_ff=48, n_layers=4)
    orig_sd = {k: v.clone() for k, v in m.state_dict().items()}
    ctrl = fwk.FastDenseWONM(
        m,
        fwk.WONMConfig(
            top_k=16,
            step_scale=0.30,
            steps_per_example=4,
            backward_mode="residual_bypass",
            fuse_pass0_step1=fuse_pass0_step1,
            compute_loss_after=True,
        ),
    )
    ctrl.calibrate_background([torch.randint(0, 64, (2, 10)) for _ in range(2)])
    x = torch.randint(0, 64, (1, 10))
    y = x.clone()
    y[:, :5] = -100
    info = ctrl.learn_example(x, y)
    assert info["n_claimed"] == 16
    assert math.isfinite(info["loss_after"]) and info["loss_after"] < info["loss_before"]
    for p in m.parameters():
        assert p.grad is None

    ctrl.restore_original_weights()
    for k, p in m.state_dict().items():
        assert torch.equal(p, orig_sd[k])
    ctrl.remove_wrappers()


def test_fast_dense_nan_guard_was_training_and_kernel_nonfinite_zero_write() -> None:
    torch.manual_seed(404)
    m = fwk.SyntheticSwiGLULM(vocab=64, d_model=16, d_ff=32, n_layers=6)
    m.eval()
    ctrl = fwk.FastDenseWONM(m, fwk.WONMConfig(top_k=3, alloc_policy="mid_band"))
    ctrl.calibrate_background([torch.randint(0, 64, (2, 10)) for _ in range(2)])

    x = torch.randint(0, 64, (1, 10))
    # All-masked labels produce NaN loss -> MUST lock 0 slots and preserve eval() mode
    nan_info = ctrl.learn_example(x, torch.full_like(x, -100))
    assert not math.isfinite(nan_info["loss_before"])
    assert nan_info["n_claimed"] == 0 and ctrl.n_seen == 0 and int(ctrl.usage_count.sum().item()) == 0
    assert m.training is False

    # Direct kernel NaN & Inf guard: zero mutation to weight and FP32 delta
    w = torch.randn(32, 64)
    w_before = w.clone()
    cols = torch.tensor([1, 5, 17, 42], dtype=torch.long)
    orig = w[:, cols].float().clone()
    delta = torch.zeros_like(orig)
    c_flag = torch.zeros(1, dtype=torch.int32)
    n2_slot = torch.zeros(1, dtype=torch.float32)

    for bad_val in (float("nan"), float("inf"), float("-inf")):
        bad_g = torch.randn_like(orig)
        bad_g[0, 0] = bad_val
        fwk.triton_wonm_sparse_sgd_scatter(w, cols, orig, delta, bad_g, 0.3, 0.75, c_flag, n2_slot, use_triton=True)
        assert torch.equal(w, w_before)
        assert float(delta.abs().max().item()) == 0.0

    # GeGLU tanh formula used in Triton kernel matches PyTorch F.gelu(..., approximate="tanh")
    xg = torch.linspace(-10.0, 10.0, 2001)
    zg = 0.7978845608028654 * (xg + 0.044715 * xg.pow(3))
    gelu_kernel_math = 0.5 * xg * (1.0 + (2.0 * torch.sigmoid(2.0 * zg) - 1.0))
    assert float((gelu_kernel_math - F.gelu(xg, approximate="tanh")).abs().max().item()) < 1e-6
    ctrl.remove_wrappers()


@pytest.mark.parametrize("layout", ["out_in", "in_out"])
@pytest.mark.parametrize("act", ["silu", "gelu_tanh"])
def test_fast_moe_step2_exact_grad_parity(layout: str, act: str) -> None:
    torch.manual_seed(505 + (1 if layout == "in_out" else 0) + (2 if act == "gelu_tanh" else 0))
    m_ref = fwk.SyntheticMoELM(vocab=48, d_model=24, d_ff=32, n_layers=2, num_experts=6, top_k_e=2, layout=layout, act=act)
    m_fast = fwk.SyntheticMoELM(vocab=48, d_model=24, d_ff=32, n_layers=2, num_experts=6, top_k_e=2, layout=layout, act=act)
    m_fast.load_state_dict(m_ref.state_dict())

    for p in m_ref.parameters():
        p.requires_grad_(False)
    for lyr in m_ref.model.layers:
        lyr.experts.down_proj.requires_grad_(True)
    for p in m_fast.parameters():
        p.requires_grad_(False)

    wrappers = [fwk.FastSparseMoEWrapper(l.experts, layer_idx=li).install() for li, l in enumerate(m_fast.model.layers)]
    se_list = [torch.tensor([0, 0, 2, 4], dtype=torch.long), torch.tensor([1, 3, 3, 5], dtype=torch.long)]
    sc_list = [torch.tensor([1, 7, 3, 12], dtype=torch.long), torch.tensor([2, 5, 9, 14], dtype=torch.long)]
    gslots = []

    with torch.no_grad():
        for li in range(2):
            d_init = torch.randn(24, 4) * 0.20
            for mod_m in (m_ref, m_fast):
                dp = mod_m.model.layers[li].experts.down_proj.data
                if layout == "out_in":
                    dp[se_list[li], :, sc_list[li]] += d_init.T
                else:
                    dp[se_list[li], sc_list[li], :] += d_init.T
            gs = nn.Parameter(torch.empty_like(d_init))
            wrappers[li].active_folded = (se_list[li], sc_list[li], gs)
            gslots.append(gs)

    x = torch.randint(0, 48, (2, 10))
    y = x.clone()
    y[:, :4] = -100
    o_ref = m_ref(x, labels=y)
    o_ref.loss.backward()
    o_fast = m_fast(x, labels=y)
    o_fast.loss.backward()

    assert float((o_ref.logits - o_fast.logits).abs().max().item()) < 1e-6
    for p in m_fast.parameters():
        assert p.grad is None
    for li in range(2):
        g_full = m_ref.model.layers[li].experts.down_proj.grad
        g_ref = g_full[se_list[li], :, sc_list[li]].T if layout == "out_in" else g_full[se_list[li], sc_list[li], :].T
        assert float((g_ref - gslots[li].grad).abs().max().item()) < 1e-6
    for w in wrappers:
        w.uninstall()


@pytest.mark.parametrize("layout", ["out_in", "in_out"])
@pytest.mark.parametrize("per_layer_norm", [True, False])
def test_fast_moe_end_to_end_parity_nan_guard_ckpt_and_bitwise_undo(layout: str, per_layer_norm: bool) -> None:
    ref_wonm = _require_ref_wonm()
    torch.manual_seed(606 + (1 if layout == "in_out" else 0) + (2 if per_layer_norm else 0))
    m_ref = fwk.SyntheticMoELM(vocab=48, d_model=24, d_ff=24, n_layers=3, num_experts=6, top_k_e=2, layout=layout, act="silu")
    m_fast = fwk.SyntheticMoELM(vocab=48, d_model=24, d_ff=24, n_layers=3, num_experts=6, top_k_e=2, layout=layout, act="silu")
    m_fast.load_state_dict(m_ref.state_dict())
    base_sd = {k: v.clone() for k, v in m_ref.state_dict().items()}

    rcfg = ref_wonm.WONMConfig(
        top_k=12,
        step_scale=0.30,
        max_lr=0.75,
        per_layer_norm=per_layer_norm,
        steps_per_example=3,
        c_max=1,
        bg_protect_quantile=0.80,
        alloc_policy="global",
    )
    c_ref = ref_wonm.MoEWONM(m_ref, rcfg)
    c_fast = fwk.FastMoEWONM(m_fast, fwk.WONMConfig(**rcfg.__dict__, fuse_pass0_step1=True))

    bg = [torch.randint(0, 48, (2, 10)) for _ in range(2)]
    assert float((c_ref.calibrate_background(bg) - c_fast.calibrate_background(bg)).abs().max().item()) < 1e-6

    # All-masked NaN guard locks 0 slots
    x_nan = torch.randint(0, 48, (1, 10))
    nan_out = c_fast.learn_example(x_nan, torch.full_like(x_nan, -100))
    assert not math.isfinite(nan_out["loss_before"]) and nan_out["n_claimed"] == 0 and c_fast.n_seen == 0

    for _ in range(3):
        x = torch.randint(0, 48, (1, 10))
        y = x.clone()
        y[:, :5] = -100
        ir = c_ref.learn_example(x, y)
        ifm = c_fast.learn_example(x, y)
        assert ir["n_claimed"] == ifm["n_claimed"]
        assert abs(ir["loss_after"] - ifm["loss_after"]) < 1e-5
        for p in m_fast.parameters():
            assert p.grad is None

    assert torch.equal(c_ref.usage_count, c_fast.usage_count)
    for (k, pr), (_, pf) in zip(m_ref.state_dict().items(), m_fast.state_dict().items()):
        assert float((pr - pf).abs().max().item()) < 1e-6, f"MoE weight mismatch on {k}"

    with tempfile.TemporaryDirectory() as tmpd:
        ckpt = Path(tmpd) / "moe_deltas.pt"
        c_fast.save_deltas(ckpt)
        m_rel = fwk.SyntheticMoELM(vocab=48, d_model=24, d_ff=24, n_layers=3, num_experts=6, top_k_e=2, layout=layout, act="silu")
        m_rel.load_state_dict(base_sd)
        c_rel = ref_wonm.MoEWONM(m_rel, rcfg)
        c_rel.load_deltas(ckpt)
        probe = torch.randint(0, 48, (2, 8))
        with torch.no_grad():
            assert float((m_rel(probe).logits - m_fast(probe).logits).abs().max().item()) < 1e-6
        c_rel.remove_wrappers()

    c_fast.restore_original_weights()
    for k, p in m_fast.state_dict().items():
        assert torch.equal(p, base_sd[k])
    c_ref.remove_wrappers()
    c_fast.remove_wrappers()


# ===========================================================================
# 2. Pillar 1: Sleep-WONM (v2_sleep_recal & v2_sleep_svd_kl)
# ===========================================================================
def test_sleep_recal_cycle_reset_core_shield_and_bitwise_undo() -> None:
    model = _make_bf16_high_rms_lm(seed=71, vocab=96, d=24, d_ff=48, n_layers=3)
    snap = wsv2.snapshot_state(model)
    wt_bg = torch.randint(2, 94, (4, 16))
    wt_val = torch.randint(2, 94, (4, 16))
    init_bg = wsv2.measure_bg_energy(model, wt_bg, bsz=2)
    base_lp = wsv2.cache_base_wt_logprobs(model, wt_val, kl_chunks=4, bsz=2)

    cfg = wsv2.SleepWONMConfig(
        mode="v2_sleep_recal",
        top_k=9,
        step_scale=0.30,
        max_lr=0.80,
        steps_per_example=3,
        c_max=1,
        alloc_policy="per_layer",
        recal_hard_quantile=0.85,
    )
    ctrl = wsv2.SleepWONMController(model, cfg)
    ctrl.set_background_energy(init_bg)

    # Cycle 1 Wake: 4 facts
    for i in range(4):
        x = torch.randint(2, 94, (1, 14))
        y = x.clone()
        y[:, :7] = -100
        info = ctrl.learn_example(x, y, prompt_start=0, prompt_text=f"Question {i}: ")
        assert info["n_claimed"] == 9 and info["loss_after"] < info["loss_before"]

    assert int((ctrl.usage_count > 0).sum().item()) == 36
    assert ctrl.cycle_seen == 4 and ctrl.total_seen == 4

    # Sleep Recalibration
    ev = ctrl.sleep_recal(wt_bg, bsz=2)
    assert ev["kind"] == "recal" and ev["cycle"] == 1
    assert ev["prev_cycle_claimed"] == 36
    assert ev["core_locked_cols"] > 0 and ev["freed_low_delta_cols"] > 0
    assert int(ctrl.usage_count.sum().item()) == 0
    assert float(ctrl.stream_e2_sum.abs().sum().item()) == 0.0
    assert ctrl.cycle_seen == 0 and ctrl.total_seen == 4
    assert float(ctrl.mem_e2.sum().item()) > 0.0 and torch.isfinite(ctrl.mem_e2).all()
    assert float(ctrl.delta_load.max().item()) > 0.0 and torch.isfinite(ctrl.delta_load).all()

    # Cycle 2 Wake after reset claims fresh slots cleanly
    x2 = torch.randint(2, 94, (1, 14))
    y2 = x2.clone()
    y2[:, :7] = -100
    info2 = ctrl.learn_example(x2, y2, prompt_start=0)
    assert info2["n_claimed"] == 9 and ctrl.cycle_seen == 1 and ctrl.total_seen == 5

    # Exact bitwise restore & near-zero base self-KL
    wsv2.restore_state(model, snap)
    for k, p in model.state_dict().items():
        assert torch.equal(p, snap[k])
    _ppl, kl_after_undo = wsv2.eval_wt_ppl_and_kl(model, wt_val, base_lp, bsz=2)
    assert kl_after_undo < 1e-3


def test_sleep_svd_kl_cycle_reset_kl_anchor_unwrap_and_bitwise_undo() -> None:
    model = _make_bf16_high_rms_lm(seed=72, vocab=96, d=24, d_ff=48, n_layers=3)
    tok = _StubTokenizer(vocab=96)
    snap = wsv2.snapshot_state(model)
    wt_bg = torch.randint(2, 94, (4, 16))
    wt_val = torch.randint(2, 94, (4, 16))
    init_bg = wsv2.measure_bg_energy(model, wt_bg, bsz=2)
    base_lp = wsv2.cache_base_wt_logprobs(model, wt_val, kl_chunks=4, bsz=2)
    kl_anchors = wsv2.cache_topk_anchor_logprobs(model, wt_bg, top_k_vocab=16)
    assert len(kl_anchors) == 4

    def _run_cycle_with_lambda(lam: float) -> tuple[dict, float]:
        wsv2.restore_state(model, snap)
        cfg = wsv2.SleepWONMConfig(
            mode="v2_sleep_svd_kl",
            top_k=9,
            step_scale=0.30,
            max_lr=0.80,
            steps_per_example=2,
            c_max=1,
            alloc_policy="per_layer",
            sleep_rank=4,
            sleep_epochs=2,
            sleep_bsz=2,
            sleep_lr=5e-3,
            lambda_kl=lam,
            dream_max_new_tokens=4,
        )
        ctrl = wsv2.SleepWONMController(model, cfg)
        ctrl.set_background_energy(init_bg)
        torch.manual_seed(777)
        for i in range(4):
            p_str = f"Q: Synthetic prompt fact {i}?\nA: "
            p_ids = tok.encode(p_str)
            f_ids = tok.encode(p_str + f"Ans{i}</s>")
            inp = torch.tensor([f_ids], dtype=torch.long)
            lbl = inp.clone()
            lbl[:, : len(p_ids)] = -100
            info = ctrl.learn_example(inp, lbl, prompt_start=0, prompt_text=p_str)
            assert info["n_claimed"] == 9

        ev = ctrl.sleep_svd_kl(tok, wt_bg, kl_anchors, seed=42, bsz_bg=2)
        assert ev["kind"] == "svd_kl" and ev["n_dreams"] == 4 and ev["n_opt_steps"] > 0
        assert 0.0 < ev["mean_svd_energy_retained"] <= 1.0001
        assert math.isfinite(ev["kl_anchor_last"]) and ev["kl_anchor_last"] >= 0.0
        # Full hippocampal reset
        assert int(ctrl.usage_count.sum().item()) == 0
        assert float(ctrl.stream_e2_sum.abs().sum().item()) == 0.0
        assert ctrl.cycle_seen == 0 and ctrl.total_seen == 4
        # Zero leftover _LowRankLinearAdapter wrappers and all params frozen + finite
        for layer in model.model.layers:
            assert type(layer.mlp.down_proj) is nn.Linear
            assert type(layer.mlp.gate_proj) is nn.Linear
            assert type(layer.mlp.up_proj) is nn.Linear
        for p in model.parameters():
            assert p.requires_grad is False
            assert torch.isfinite(p.float()).all()
        _ppl, wt_kl = wsv2.eval_wt_ppl_and_kl(model, wt_val, base_lp, bsz=2)
        assert math.isfinite(wt_kl) and wt_kl >= 0.0
        return ev, wt_kl

    ev_no_kl, kl_unanchored = _run_cycle_with_lambda(0.0)
    ev_with_kl, kl_anchored = _run_cycle_with_lambda(5.0)
    assert ev_no_kl["kl_anchor_last"] == 0.0
    assert ev_with_kl["kl_anchor_last"] >= 0.0
    assert kl_anchored <= kl_unanchored + 1e-2

    # Exact bitwise restore back to base checkpoint
    wsv2.restore_state(model, snap)
    for k, p in model.state_dict().items():
        assert torch.equal(p, snap[k])
    _ppl_u, kl_undo = wsv2.eval_wt_ppl_and_kl(model, wt_val, base_lp, bsz=2)
    assert kl_undo < 1e-3


# ===========================================================================
# 3. Pillar 3: RepoScopedFastWONM Atomic Views & Targeted v1->v2 Rollback
# ===========================================================================
def test_repo_scoped_atomic_views_and_targeted_v1_v2_rollback_zero_sibling_drift() -> None:
    torch.manual_seed(808)
    model = fwk.SyntheticSwiGLULM(vocab=64, d_model=16, d_ff=48, n_layers=3)
    orig_sd = {k: v.clone() for k, v in model.state_dict().items()}
    ctrl = wrb2.make_repo_scoped_wonm(
        model,
        fwk.WONMConfig(top_k=6, step_scale=0.35, steps_per_example=3, alloc_policy="per_layer"),
    )
    ctrl.calibrate_background([torch.randint(0, 64, (2, 10)) for _ in range(2)])

    # Phase 1: Teach 3 atomic views for repo_a and 3 atomic views for sibling repo_b
    for rid in ("repo_a", "repo_b"):
        for _ in range(3):
            x = torch.randint(0, 64, (1, 10))
            y = x.clone()
            y[:, :4] = -100
            info = ctrl.learn_repo_view(rid, x, y, prompt_start=0, prompt_end=4)
            assert info["n_claimed"] == 6 and info["loss_after"] < info["loss_before"]

    assert len(ctrl.repo_slots["repo_a"]) == 18
    assert len(ctrl.repo_slots["repo_b"]) == 18
    assert not (ctrl.repo_slots["repo_a"] & ctrl.repo_slots["repo_b"])

    repo_a_slots = set(ctrl.repo_slots["repo_a"])
    repo_b_slots = set(ctrl.repo_slots["repo_b"])
    repo_b_snapshot = {
        (li, col): model.model.layers[li].mlp.down_proj.weight.data[:, col].clone()
        for li, col in repo_b_slots
    }

    # Phase 2: Targeted rollback of repo_a v1 ONLY -> 0.0 sibling drift on repo_b!
    n_restored = ctrl.rollback_repo("repo_a")
    assert n_restored == 18
    assert "repo_a" not in ctrl.repo_slots

    for li, col in repo_a_slots:
        orig_col = orig_sd[f"model.layers.{li}.mlp.down_proj.weight"][:, col]
        assert torch.equal(model.model.layers[li].mlp.down_proj.weight.data[:, col], orig_col)
        assert int(ctrl.usage_count[li, col].item()) == 0

    for (li, col), col_b in repo_b_snapshot.items():
        assert torch.equal(model.model.layers[li].mlp.down_proj.weight.data[:, col], col_b)
        assert int(ctrl.usage_count[li, col].item()) == 1

    # Re-teach repo_a v2 into fresh/reclaimed slots -> repo_b STILL bit-for-bit untouched!
    for _ in range(2):
        x_v2 = torch.randint(0, 64, (1, 10))
        y_v2 = x_v2.clone()
        y_v2[:, :4] = -100
        info_v2 = ctrl.learn_repo_view("repo_a", x_v2, y_v2, prompt_start=0, prompt_end=4)
        assert info_v2["n_claimed"] == 6 and info_v2["loss_after"] < info_v2["loss_before"]

    assert not (ctrl.repo_slots["repo_a"] & repo_b_slots)
    for (li, col), col_b in repo_b_snapshot.items():
        assert torch.equal(model.model.layers[li].mlp.down_proj.weight.data[:, col], col_b)

    # Full bitwise rollback
    ctrl.restore_original_weights()
    for k, p in model.state_dict().items():
        assert torch.equal(p, orig_sd[k])
    ctrl.remove_wrappers()


def test_repo_bench_zero_leakage_stale_symbols_and_isolated_pytest() -> None:
    assert len(wrb2.REPOS_V1) == 6 and len(wrb2.MIGRATIONS_V2) == 2

    for phase, specs in (("v1", wrb2.REPOS_V1), ("v2", wrb2.MIGRATIONS_V2)):
        for spec in specs:
            ep_low = spec["eval_prompt"].lower()
            tp_low = spec["train_prompt"].lower()
            tp2_low = spec.get("train_prompt_2", "").lower()
            assert len(spec["atomic_views"]) >= 1
            av_ans_joined = "\n".join(a for _q, a in spec["atomic_views"])
            for tok in spec["forbidden_leak_tokens"]:
                assert tok.lower() not in ep_low, f"Leak in {phase} {spec['id']} eval_prompt: {tok}"
                assert tok.lower() not in tp_low, f"Leak in {phase} {spec['id']} train_prompt: {tok}"
                assert tok.lower() not in tp2_low, f"Leak in {phase} {spec['id']} train_prompt_2: {tok}"
                for q_txt, _a_txt in spec["atomic_views"]:
                    assert tok.lower() not in q_txt.lower()
                assert tok in spec["doc"] and tok in av_ans_joined
            assert spec["eval_fn"] not in spec["doc"]
            assert spec["eval_fn"] not in spec["train_gold"]
            assert spec["eval_fn"] not in spec.get("train_gold_2", "")
            assert spec["eval_fn"] not in av_ans_joined

    # Real isolated pytest on representative v1 repo & v2 breaking migration
    r0 = wrb2.REPOS_V1[0]
    ok_gold, out_gold = wrb2.run_repo_pytest(r0["files"], r0["eval_gold"], r0["eval_pytest"])
    assert ok_gold, out_gold
    ok_stub, out_stub = wrb2.run_repo_pytest(r0["files"], "# empty\n", r0["eval_pytest"])
    assert not ok_stub
    assert wrb2.classify_pytest_failure("# empty\n", "# empty\n", ok_stub, out_stub) == "import_err"

    m0 = wrb2.MIGRATIONS_V2[0]
    ok_v2, out_v2 = wrb2.run_repo_pytest(m0["files"], m0["eval_gold"], m0["eval_pytest"])
    assert ok_v2, out_v2
    assert not wrb2.has_stale_symbols(m0["eval_gold"], m0["stale_v1_symbols"])
    assert len(wrb2.has_stale_symbols(m0["stale_v1_solution"], m0["stale_v1_symbols"])) > 0
    ok_stale, _ = wrb2.run_repo_pytest(m0["files"], m0["stale_v1_solution"], m0["eval_pytest"])
    assert not ok_stale

    assert wrb2.extract_python_code("<think>chain</think>\n```python\nx = 1\n```") == "x = 1"
    assert wrb2.extract_python_code("<think>unclosed") == ""
    assert wrb2.classify_pytest_failure("<think>unclosed", "", False, "") == "think_truncated"


# ===========================================================================
# 4. Pillar 4: Cross-Sleep 2-Hop & Superseding Zero-Contamination Guards
# ===========================================================================
def test_sleep_2hop_zero_contamination_and_entity_disjointness() -> None:
    ta = ws2h.build_track_a_dataset()
    tb = ws2h.build_track_b_dataset()

    assert len(ta["chains"]) == 30 and len(ta["distractors"]) == 100
    assert len(tb["all_items"]) == 30 and len(tb["superseded"]) == 15 and len(tb["siblings"]) == 15
    assert len(tb["distractors"]) == 50

    orgs = {c["org"].lower() for c in ta["chains"]}
    cities = {c["city"].lower() for c in ta["chains"]}
    nations = {c["nation"].lower() for c in ta["chains"]}
    facs = {x["facility"].lower() for x in tb["all_items"]}

    assert len(orgs) == 30 and len(cities) == 30 and len(nations) == 30 and len(facs) == 30
    assert not (orgs & cities) and not (cities & nations) and not (orgs & nations)
    assert not (orgs & facs) and not (cities & facs) and not (nations & facs)

    # Zero prompt leakage across A->B, B->C, and A->C questions
    for c in ta["chains"]:
        assert c["nation"].lower() not in c["q_ab"].lower()
        assert c["org"].lower() not in c["q_bc"].lower()
        assert c["city"].lower() not in c["q_ac"].lower()

    # Zero Track A entity overlap in distractors
    dist_blob = " ".join(d["q"].lower() + " " + d["a"].lower() for d in ta["distractors"] + tb["distractors"])
    for ent in orgs | cities | nations | facs:
        assert ent not in dist_blob, f"Entity '{ent}' leaked into distractors"

    # Track B superseded v1 vs v2 MUST have strictly 0.0 token overlap
    for x in tb["superseded"]:
        t1 = set(wsv2.normalize_answer(x["v1"]).split())
        t2 = set(wsv2.normalize_answer(x["v2"]).split())
        assert not (t1 & t2), f"v1/v2 overlap: {x['v1']} vs {x['v2']}"
        assert wsv2.token_f1(x["v1"], x["aliases_v2"])[0] == 0.0
    for x in tb["siblings"]:
        assert x["v1"] == x["v2"] and x["superseded"] is False


def test_sleep_2hop_strict_cot_extractor_and_two_cycle_smoke() -> None:
    # Closes scratchpad loophole: wrong entity in CoT, right entity after Answer:
    deceptive = "Could be Thalassian Republic, wait no. Answer: Nordvale Federation"
    assert ws2h.extract_final_cot_answer(deceptive) == "Nordvale Federation"
    assert ws2h.contains_answer(ws2h.extract_final_cot_answer(deceptive), ["Thalassian Republic"]) == 0.0

    valid = "<think>Check bridge.</think>Vaelor Photonics is in Port Halcyon. Answer: Thalassian Republic"
    assert ws2h.extract_final_cot_answer(valid) == "Thalassian Republic"
    assert ws2h.contains_answer(ws2h.extract_final_cot_answer(valid), ["Thalassian Republic"]) == 1.0

    # End-to-end 2-cycle smoke on Track A + Track B across Sleep-WONM & No-Sleep + bitwise undo
    model = _make_bf16_high_rms_lm(seed=91, vocab=96, d=24, d_ff=48, n_layers=3)
    tok = _StubTokenizer(vocab=96)
    snap = wsv2.snapshot_state(model)
    wt_bg = torch.randint(2, 94, (4, 16))
    wt_val = torch.randint(2, 94, (4, 16))
    init_bg = wsv2.measure_bg_energy(model, wt_bg, bsz=2)
    base_lp = wsv2.cache_base_wt_logprobs(model, wt_val, kl_chunks=4, bsz=2)
    kl_anc = wsv2.cache_topk_anchor_logprobs(model, wt_bg, top_k_vocab=16)
    mmlu_tiny = [{"subject": "s", "question": "Q", "choices": ["a", "b", "c", "d"], "answer": 0}]

    ta = ws2h.build_track_a_dataset()
    tb = ws2h.build_track_b_dataset()
    chains_s = ta["chains"][:2]
    dist_s = ta["distractors"][:2]
    ta_c1 = [{"q": c["q_ab"], "a": c["a_ab"]} for c in chains_s] + [{"q": d["q"], "a": d["a"]} for d in dist_s]
    ta_c2 = [{"q": c["q_bc"], "a": c["a_bc"]} for c in chains_s]
    tb_sup_s, tb_sib_s = tb["superseded"][:2], tb["siblings"][:2]
    tb_c1 = [{"q": x["q"], "a": x["v1"]} for x in tb_sup_s + tb_sib_s]
    tb_c2 = [{"q": x["q"], "a": x["v2"]} for x in tb_sup_s]

    for arm in ("v2_sleep_svd_kl", "v1_wonm_no_sleep"):
        cfg = wsv2.SleepWONMConfig(
            mode="v2_sleep_svd_kl" if arm == "v2_sleep_svd_kl" else "v1_hard_c1",
            top_k=9,
            step_scale=0.30,
            max_lr=0.80,
            steps_per_example=2,
            c_max=1,
            alloc_policy="per_layer",
            sleep_rank=4,
            sleep_epochs=1,
            sleep_bsz=2,
            sleep_lr=2e-4,
            lambda_kl=5.0,
            dream_max_new_tokens=4,
        )
        wsv2.restore_state(model, snap)
        res_a = ws2h.run_wonm_arm_two_cycles(model, tok, arm, ta_c1, ta_c2, init_bg, wt_bg, kl_anc, cfg, seed=42)
        ev_a = ws2h.eval_track_a(model, tok, chains_s, dist_s, mmlu_tiny, wt_val, base_lp, eval_bsz=4)
        assert math.isfinite(ev_a["wt_kl"]) and ev_a["wt_kl"] >= 0.0
        if arm == "v2_sleep_svd_kl":
            assert res_a["sleep_event"] is not None and res_a["usage_after_cycle2"] == len(ta_c2) * 9
        else:
            assert res_a["sleep_event"] is None and res_a["usage_after_cycle2"] == (len(ta_c1) + len(ta_c2)) * 9

        wsv2.restore_state(model, snap)
        ws2h.run_wonm_arm_two_cycles(model, tok, arm, tb_c1, tb_c2, init_bg, wt_bg, kl_anc, cfg, seed=42)
        ev_b = ws2h.eval_track_b(model, tok, tb_sup_s, tb_sib_s, mmlu_tiny, wt_val, base_lp, eval_bsz=4)
        assert abs((ev_b["stale_v1_echo_pct"] + ev_b["zero_stale_v1_pct"]) - 100.0) < 1e-6

    wsv2.restore_state(model, snap)
    for k, p in model.state_dict().items():
        assert torch.equal(p, snap[k])


# ===========================================================================
# 5. Breakthrough A: Progressive Null-Space Orthogonal Sleep (`ortho_sleep_wonm.py`)
# ===========================================================================
def test_ortho_sleep_streaming_gram_svd_exact_and_fp16_right_projection() -> None:
    torch.manual_seed(123)
    # Construct rank-10 activation matrix streamed across 5 chunks -> StreamingGramSVD must match exact SVD
    u_true = torch.randn(80, 10)
    v_true = torch.randn(10, 48)
    x_all = u_true @ v_true
    acc = osw.StreamingGramSVD(d=48, r_buf=16, device=torch.device("cpu"))
    for i in range(0, 80, 16):
        acc.update(x_all[i : i + 16])
    v_s, s_s, r_s, mean_e, cap = acc.finalize(k_out=10)

    _u_ref, s_ref, vh_ref = torch.linalg.svd(x_all / math.sqrt(80.0), full_matrices=False)
    assert v_s.shape == (10, 48)
    assert float((s_s - s_ref[:10]).abs().max().item()) < 1e-4
    assert float((v_s @ v_s.T - torch.eye(10)).abs().max().item()) < 1e-5
    assert abs(cap - 1.0) < 1e-4 and mean_e > 0.0
    # Subspace projection matrices V^T V must match exact SVD subspace to < 1e-5
    p_s = v_s.T @ v_s
    p_ref = vh_ref[:10].T @ vh_ref[:10]
    assert float((p_s - p_ref).abs().max().item()) < 1e-5

    # Verify custom autograd _RightNullProjectFn in BOTH FP32 and FP16 basis storage
    w = torch.linspace(0.999, 0.95, 10, dtype=torch.float32)
    B = torch.randn(12, 4)
    X = torch.randn(6, 48)
    P_exact = torch.eye(48) - (v_s.T * w.unsqueeze(0)) @ v_s
    for b_dtype, rel_tol in ((torch.float32, 1e-6), (torch.float16, 1e-3)):
        A_ref = torch.randn(4, 48, requires_grad=True)
        A_fn = A_ref.detach().clone().requires_grad_(True)
        loss_ref = (B @ (A_ref @ P_exact) @ X.T).pow(2).mean()
        loss_fn = (B @ osw.right_project_null(A_fn, v_s.to(b_dtype), w) @ X.T).pow(2).mean()
        loss_ref.backward()
        loss_fn.backward()
        rel_err = float((A_ref.grad - A_fn.grad).abs().max().item()) / max(
            1e-12, float(A_ref.grad.abs().max().item())
        )
        assert rel_err < rel_tol, f"dtype={b_dtype} rel_err={rel_err}"


def test_ortho_sleep_dual_domain_disjointness_and_orthogonality_under_005() -> None:
    torch.manual_seed(55)
    tok = _StubTokenizer(vocab=96)
    excluded_q = osw._GENERIC_CHAT_BG_PROMPTS[0]
    prompts = osw.build_disjoint_chat_bg_prompts(tok, exclude_questions=[excluded_q], max_prompts=10)
    assert len(prompts) == 10
    assert all(excluded_q.lower() not in p.lower() for p in prompts)

    # Verify FP16 basis storage preserves < 0.05 perturbation ratio on protected subspace
    model, tok_v = osw._build_tiny_verify_model_and_tok(
        vocab=96, d=48, d_ff=96, n_layers=2, target_rms=0.05, dtype=torch.float32
    )
    wt_bg = torch.randint(2, 18, (2, 8))
    ch_prompts = osw.build_disjoint_chat_bg_prompts(tok_v, max_prompts=1)
    b_in, b_dn, ch_anc = osw.build_dual_domain_background_bases(
        model, tok_v, wt_bg, ch_prompts, k_bg=36, k_max=44, lambda_null=0.005, bsz_wt=2, bsz_chat=1
    )
    cfg = osw.OrthoSleepWONMConfig(
        mode="v2_ortho_sleep_kl",
        top_k=8,
        sleep_rank=4,
        sleep_epochs=1,
        sleep_bsz=2,
        sleep_lr=2e-4,
        lambda_kl=1.0,
        lambda_null=0.005,
        k_bg=36,
        k_mem_per_cycle=4,
        k_max=44,
        dream_max_new_tokens=4,
        basis_dtype="fp16",
        enable_rollback_snapshot=True,
    )
    ctrl = osw.OrthoSleepWONMController(model, cfg)
    ctrl.set_background_energy(wsv2.measure_bg_energy(model, wt_bg, bsz=2))
    ctrl.set_null_bases(b_in, b_dn)
    kl_anc = wsv2.cache_topk_anchor_logprobs(model, wt_bg, top_k_vocab=16)
    for i in range(4):
        q = f"Disjoint test fact {i}?"
        inp, lbl, _ = wsv2.encode_qa_pair(tok_v, q, f"VAL{i}", device=torch.device("cpu"))
        ctrl.learn_example(inp, lbl, prompt_start=4, prompt_text=wsv2.make_qa_prompt(tok_v, q))
    ev = ctrl.sleep_ortho_kl(tok_v, wt_bg, kl_anc, chat_kl_anchors=ch_anc, seed=42, bsz_bg=2)
    assert ev["bg_proj_energy_ratio"] < 0.05
    for layer in model.model.layers:
        assert isinstance(layer.mlp.down_proj, nn.Linear)
        assert isinstance(layer.mlp.gate_proj, nn.Linear)
        assert isinstance(layer.mlp.up_proj, nn.Linear)


def test_ortho_sleep_progressive_growth_cap_and_bitwise_rollback() -> None:
    torch.manual_seed(77)
    model, tok = osw._build_tiny_verify_model_and_tok(
        vocab=96, d=48, d_ff=96, n_layers=2, target_rms=0.10, dtype=torch.bfloat16
    )
    snap_t0 = wsv2.snapshot_state(model)
    wt_bg = torch.randint(2, 20, (3, 10))
    ch_prompts = osw.build_disjoint_chat_bg_prompts(tok, max_prompts=2)
    b_in, b_dn, ch_anc = osw.build_dual_domain_background_bases(
        model, tok, wt_bg, ch_prompts, k_bg=16, k_max=22, lambda_null=0.01, bsz_wt=3, bsz_chat=2
    )
    cfg = osw.OrthoSleepWONMConfig(
        mode="v2_ortho_sleep_kl",
        top_k=8,
        sleep_rank=4,
        sleep_epochs=1,
        sleep_bsz=2,
        sleep_lr=2e-4,
        lambda_kl=5.0,
        lambda_null=0.01,
        k_bg=16,
        k_mem_per_cycle=4,
        k_max=22,
        dream_max_new_tokens=4,
        basis_dtype="fp32",
        enable_rollback_snapshot=True,
    )
    ctrl = osw.OrthoSleepWONMController(model, cfg)
    ctrl.set_background_energy(wsv2.measure_bg_energy(model, wt_bg, bsz=2))
    ctrl.set_null_bases(b_in, b_dn)
    kl_anc = wsv2.cache_topk_anchor_logprobs(model, wt_bg, top_k_vocab=16)

    # Cycle 1 Wake + Sleep
    for i in range(4):
        q = f"Cycle1 query {i}?"
        inp, lbl, _ = wsv2.encode_qa_pair(tok, q, f"A{i}", device=torch.device("cpu"))
        ctrl.learn_example(inp, lbl, prompt_start=4, prompt_text=wsv2.make_qa_prompt(tok, q))
    ev1 = ctrl.sleep_ortho_kl(tok, wt_bg, kl_anc, chat_kl_anchors=ch_anc, seed=42, bsz_bg=2)
    snap_after_c1 = wsv2.snapshot_state(model)
    rank_c1 = ctrl.bases_dn[0].V_prot.shape[0]
    assert rank_c1 == 20 and ev1["bg_proj_energy_ratio"] < 0.05

    # Cycle 2 Wake + Sleep (hits k_max=22 cap cleanly without evicting V_bg)
    for i in range(4):
        q = f"Cycle2 query {i}?"
        inp, lbl, _ = wsv2.encode_qa_pair(tok, q, f"B{i}", device=torch.device("cpu"))
        ctrl.learn_example(inp, lbl, prompt_start=4, prompt_text=wsv2.make_qa_prompt(tok, q))
    ev2 = ctrl.sleep_ortho_kl(tok, wt_bg, kl_anc, chat_kl_anchors=ch_anc, seed=42, bsz_bg=2)
    assert ctrl.bases_dn[0].V_prot.shape[0] <= 22
    assert ctrl.bases_dn[0].V_bg.shape[0] == 16
    assert ev2["bg_proj_energy_ratio"] < 0.05 and ev2["mem_proj_energy_ratio"] < 0.05

    # Exact bitwise rollback_last_cycle() restores Cycle 1 post-sleep state
    ctrl.rollback_last_cycle()
    for name, p in model.state_dict().items():
        assert torch.equal(p, snap_after_c1[name]), f"rollback_last_cycle mismatch on {name}"
    assert ctrl.bases_dn[0].V_prot.shape[0] == rank_c1 and len(ctrl.sleep_events) == 1

    # Exact bitwise rollback_all() restores immutable t = 0 state
    ctrl.rollback_all()
    for name, p in model.state_dict().items():
        assert torch.equal(p, snap_t0[name]), f"rollback_all mismatch on {name}"
    assert ctrl.bases_dn[0].V_prot.shape[0] == 16 and len(ctrl.sleep_events) == 0


def test_ortho_sleep_ac_immutable_bg_block_saturation_and_aligned_drift() -> None:
    torch.manual_seed(201)
    d, k_bg, k_max = 64, 16, 24
    x_bg = torch.randn(40, d)
    v_bg, s_bg, r_bg = osw.gram_svd_rows(x_bg / math.sqrt(40.0), k_out=k_bg)
    basis = osw.build_layer_null_basis_from_domains(
        (v_bg, s_bg, r_bg, float((x_bg.pow(2).sum() / 40.0).item()), 1.0),
        None,
        d=d,
        k_bg=k_bg,
        k_max=k_max,
        lambda_null=0.005,
        chat_bg_weight=0.0,
    )
    v_bg_orig = basis.V_bg.clone()
    w_bg_orig = basis.w_prot.clone()

    # Append 10 independent cohorts (10 * 4 = 40 > k_max - k_bg = 8) to saturate memory sketch cap
    cohort_qs: list[torch.Tensor] = []
    for _ in range(10):
        q_raw = torch.randn(4, d)
        vq, sq, rq = osw.gram_svd_rows(q_raw, k_out=4)
        cohort_qs.append(vq)
        rk = basis.append_cycle_memory(rq, sq, mem_basis_weight=1.0)
        assert rk <= k_max
        # Immutable V_bg block and its ridge weights MUST remain bit-for-bit identical across all 10 cycles!
        assert torch.equal(basis.V_prot[:k_bg], v_bg_orig)
        assert torch.equal(basis.w_prot[:k_bg], w_bg_orig)
        if rk > k_bg:
            cross = float((basis.V_prot[:k_bg] @ basis.V_prot[k_bg:].T).abs().max().item())
            assert cross < 1e-5

    # Audit FP32 vs FP16 runtime dtype separately + repeated aligned updates cumulative drift on V_bg
    bg_aud = basis.cohort_out_of_span_and_op_norm(v_bg_orig[:8], runtime_dtype=torch.float16)
    assert bg_aud["oos_frac"] < 1e-6
    assert bg_aud["op_P_Q_fp32"] < 0.05 and bg_aud["op_P_Q_runtime"] < 0.05
    # Verify older cohort OOS is honestly reported (> 0 once saturated!)
    old_aud = basis.cohort_out_of_span_and_op_norm(cohort_qs[0], runtime_dtype=torch.float16)
    assert 0.0 <= old_aud["oos_frac"] <= 1.0 and old_aud["op_P_Q_fp32"] >= 0.0

    # Repeated aligned updates pushed directly along V_bg must remain suppressed cumulatively
    cum_proj = torch.zeros((12, d), dtype=torch.float32)
    cum_raw = torch.zeros((12, d), dtype=torch.float32)
    aligned_step = torch.randn(12, 8) @ v_bg_orig[:8]
    for _ in range(10):
        cum_raw = cum_raw + aligned_step
        cum_proj = cum_proj + osw.right_project_null(aligned_step, basis.V_prot, basis.w_prot)
    cum_drift_ratio = float((cum_proj @ v_bg_orig[:8].T).norm() / (cum_raw @ v_bg_orig[:8].T).norm())
    assert cum_drift_ratio < 0.02, f"Cumulative aligned drift too large: {cum_drift_ratio}"


def test_ortho_sleep_ac_atomic_fault_injection_and_zero_past_prompt_cap() -> None:
    torch.manual_seed(202)
    model, tok = osw._build_tiny_verify_model_and_tok(
        vocab=96, d=32, d_ff=64, n_layers=2, target_rms=0.08, dtype=torch.float32
    )
    wt_bg = torch.randint(2, 20, (3, 10))
    ch_prompts = osw.build_disjoint_chat_bg_prompts(tok, max_prompts=2)
    b_in, b_dn, ch_anc = osw.build_dual_domain_background_bases(
        model, tok, wt_bg, ch_prompts, k_bg=12, k_max=18, lambda_null=0.01, bsz_wt=3, bsz_chat=2
    )
    kl_anc = osw.cache_coarsened_kl_anchors(model, [wt_bg[i] for i in range(3)], top_k_vocab=16)

    # Zero-past-history bounded-storage arm (max_past_prompt_history = 0)
    cfg = osw.OrthoSleepWONMConfig(
        mode="v2_ortho_sleep_kl",
        top_k=8,
        sleep_rank=4,
        sleep_epochs=1,
        sleep_bsz=2,
        sleep_lr=2e-4,
        lambda_kl=2.0,
        lambda_null=0.01,
        k_bg=12,
        k_mem_per_cycle=3,
        k_max=18,
        max_past_prompt_history=0,
        dream_max_new_tokens=4,
        basis_dtype="fp32",
        enable_rollback_snapshot=True,
    )
    ctrl = osw.OrthoSleepWONMController(model, cfg)
    ctrl.set_background_energy(wsv2.measure_bg_energy(model, wt_bg, bsz=2))
    ctrl.set_null_bases(b_in, b_dn)
    for i in range(4):
        q = f"Fault test query {i}?"
        inp, lbl, _ = wsv2.encode_qa_pair(tok, q, f"ANS{i}", device=torch.device("cpu"))
        ctrl.learn_example(inp, lbl, prompt_start=4, prompt_text=wsv2.make_qa_prompt(tok, q))

    woken_snap = wsv2.snapshot_state(model)
    for stage in ("after_wrap", "after_opt_step"):
        raised = False
        try:
            def _boom(st: str, tgt: str = stage) -> None:
                if st == tgt:
                    raise RuntimeError(f"boom:{st}")
            ctrl.sleep_ortho_kl(tok, wt_bg, kl_anc, chat_kl_anchors=ch_anc, seed=42, _fault_hook=_boom)
        except RuntimeError as exc:
            assert stage in str(exc)
            raised = True
        assert raised
        for layer in model.model.layers:
            assert isinstance(layer.mlp.down_proj, nn.Linear)
            assert isinstance(layer.mlp.gate_proj, nn.Linear)
            assert isinstance(layer.mlp.up_proj, nn.Linear)
        for name, p in model.state_dict().items():
            assert torch.equal(p, woken_snap[name]), f"Non-atomic state drift on {name} at {stage}"
        assert len(ctrl.sleep_events) == 0

    # Normal commit succeeds cleanly and keeps past_prompt_count == 0 & explicit storage keys present
    ev = ctrl.sleep_ortho_kl(tok, wt_bg, kl_anc, chat_kl_anchors=ch_anc, seed=42)
    assert ev["storage"]["past_prompt_count"] == 0 and ev["storage"]["past_prompt_bytes"] == 0
    assert ev["storage"]["cycle_prompt_count"] == 0 and ev["storage"]["cycle_prompt_bytes"] == 0
    assert ev["prompt_buffer_bytes"] == 0 and ev["basis_bytes"] > 0 and ev["occupied_slots"] > 0
    assert "bg_out_of_span_leakage" in ev and "mem_c1_out_of_span_leakage" in ev


def test_ortho_sleep_ac_coarsened_kl_dpi_and_unequal_tail_zero_grad_regression() -> None:
    torch.manual_seed(203)
    # 1. Exact DPI check across normal and extreme-peaked distributions (zero cancellation / zero NaN)
    for scale in (1.0, 12.0):
        z_t = scale * torch.randn(2, 6, 32)
        z_s = z_t + 0.4 * torch.randn(2, 6, 32)
        log_p = F.log_softmax(z_t, dim=-1)
        top_lp, top_ix = torch.topk(log_p, k=8, dim=-1)
        log_p_other = torch.logsumexp(log_p.scatter(-1, top_ix, float("-inf")), dim=-1)
        kl_full = float(osw.exact_full_vocab_kl(z_s, log_p).item())
        kl_crs_t, t_mass = osw.coarsened_topk_kl(z_s, top_ix, top_lp, log_p_other)
        kl_crs = float(kl_crs_t.item())
        assert math.isfinite(kl_crs) and math.isfinite(kl_full)
        assert -1e-6 <= kl_crs <= kl_full + 1e-5
        assert 0.0 <= t_mass <= 1.0

    # 2. Unequal-tail zero-gradient regression fixture:
    # Old truncated-clamped KL collapses to exact 0.0 with exact 0.0 grad while coarsened KL is > 0.5 with strong grad
    p = torch.tensor([[[0.30, 0.30, 0.08, 0.08, 0.08, 0.08, 0.04, 0.04]]], dtype=torch.float32)
    lp = p.log()
    top_lp, top_ix = torch.topk(lp, k=2, dim=-1)
    lp_other = torch.logsumexp(lp.scatter(-1, top_ix, float("-inf")), dim=-1)
    q_old = torch.tensor([[[0.49, 0.49, 0.004, 0.004, 0.004, 0.004, 0.002, 0.002]]]).log().requires_grad_(True)
    q_new = q_old.detach().clone().requires_grad_(True)

    old_kl = (top_lp.exp() * (top_lp - F.log_softmax(q_old, dim=-1).gather(-1, top_ix))).sum(dim=-1).clamp(min=0.0).mean()
    old_kl.backward()
    assert float(old_kl.item()) == 0.0 and float(q_old.grad.abs().max().item()) == 0.0

    new_kl, tail_m = osw.coarsened_topk_kl(q_new, top_ix, top_lp, lp_other)
    new_kl.backward()
    assert float(new_kl.item()) > 0.50 and float(q_new.grad.abs().max().item()) > 0.10
    assert abs(tail_m - 0.40) < 1e-5


def test_ortho_sleep_verify_end_to_end() -> None:
    assert osw.run_verify(device_spec="cpu") == 0


# ===========================================================================
# 5b. MoE Sleep-WONM (`wonm_sleep_moe_v2.py`) + Optional `--ortho-sleep`
# ===========================================================================
def test_moe_sleep_ortho_defaults_and_shared_input_grouping() -> None:
    cfg = wsmoe.SleepMoEWONMConfig()
    assert cfg.ortho_sleep is False
    assert cfg.lambda_null == pytest.approx(0.01)
    assert cfg.k_bg == 128
    assert cfg.k_mem_per_cycle == 24
    assert cfg.k_max == 256

    # Synthetic 1-layer hybrid neocortex (attn + shared MLP): 7 linears -> 4 unique input groups
    attn = nn.Module()
    attn.q_proj = nn.Linear(16, 16, bias=False)
    attn.k_proj = nn.Linear(16, 8, bias=False)
    attn.v_proj = nn.Linear(16, 8, bias=False)
    attn.o_proj = nn.Linear(16, 16, bias=False)
    mlp = nn.Module()
    mlp.gate_proj = nn.Linear(16, 32, bias=False)
    mlp.up_proj = nn.Linear(16, 32, bias=False)
    mlp.down_proj = nn.Linear(32, 16, bias=False)

    targets = [
        ("layer_0.self_attn.q_proj", attn, "q_proj", attn.q_proj),
        ("layer_0.self_attn.k_proj", attn, "k_proj", attn.k_proj),
        ("layer_0.self_attn.v_proj", attn, "v_proj", attn.v_proj),
        ("layer_0.self_attn.o_proj", attn, "o_proj", attn.o_proj),
        ("layer_0.mlp.gate_proj", mlp, "gate_proj", mlp.gate_proj),
        ("layer_0.mlp.up_proj", mlp, "up_proj", mlp.up_proj),
        ("layer_0.mlp.down_proj", mlp, "down_proj", mlp.down_proj),
    ]
    t2g, reps = wsmoe.group_sleep_linear_targets(targets)
    assert len(reps) == 4
    assert t2g["layer_0.self_attn.q_proj"] == t2g["layer_0.self_attn.k_proj"] == t2g["layer_0.self_attn.v_proj"]
    assert t2g["layer_0.self_attn.o_proj"] != t2g["layer_0.self_attn.q_proj"]
    assert t2g["layer_0.mlp.gate_proj"] == t2g["layer_0.mlp.up_proj"]
    assert t2g["layer_0.mlp.down_proj"] != t2g["layer_0.mlp.gate_proj"]


def test_moe_sleep_ortho_and_atomic_merge_self_test_end_to_end() -> None:
    assert wsmoe.self_test_moe_sleep() == 0


def test_verify_v2_claims_self_test_and_strict_workspace_audit() -> None:
    assert v2c.run_self_test() == 0
    rep = v2c.AuditReport()
    loaded = v2c.audit_all_result_jsons(rep, WONM_V2_DIR / "results")
    assert len(loaded) >= 28
    causal = v2c.audit_base_kl_and_causal_invariants(rep, loaded)
    assert "smollm2_3seed_new_f1" in causal and "gemma4_26b_moe" in causal and "qwen3_30b_moe" in causal
    status_rows = v2c.build_status_matrix(loaded)
    md_tables = v2c.generate_verified_tables_md(loaded, status_rows, causal)
    assert "## Table 1A:" in md_tables and "## Table 4A:" in md_tables
    report_path = WONM_V2_DIR / "V2_PRELIMINARY_REPORT.md"
    if report_path.exists():
        v2c.audit_v2_report(rep, report_path, loaded)
        v2c.audit_figures_and_hygiene(
            rep, WONM_V2_DIR, report_path, check_sanitize=False
        )
        assert rep.checks_passed >= 1200
    assert rep.count("ERROR") == 0, f"Claims verifier errors: {rep.findings}"
    assert rep.count("WARN") == 0, f"Claims verifier warnings: {rep.findings}"


# ===========================================================================
# 6. Sanitize Compliance Across wonm-v2/
# ===========================================================================
def test_sanitize_check_wonm_v2_python_and_release_docs() -> None:
    if not SANITIZE_SCRIPT.exists():
        pytest.skip("standalone bundle without sibling reference checkout")

    # All Python modules and tests inside wonm-v2/ must have ZERO sanitizer violations
    py_targets = sorted(
        p for p in WONM_V2_DIR.rglob("*.py")
        if "__pycache__" not in p.parts
    )
    assert len(py_targets) >= 5, f"Expected >= 5 Python files in wonm-v2, found {len(py_targets)}"

    cmd_py = [sys.executable, str(SANITIZE_SCRIPT), *[str(p) for p in py_targets]]
    res_py = subprocess.run(cmd_py, capture_output=True, text=True, check=False)
    assert res_py.returncode == 0, f"Sanitizer violations in wonm-v2 Python files:\n{res_py.stdout}\n{res_py.stderr}"

    # Release-facing research plan must have ZERO violations
    plan_doc = WONM_V2_DIR / "V2_RESEARCH_PLAN.md"
    if plan_doc.exists():
        res_plan = subprocess.run([sys.executable, str(SANITIZE_SCRIPT), str(plan_doc)], capture_output=True, text=True, check=False)
        assert res_plan.returncode == 0, f"Sanitizer violations in V2_RESEARCH_PLAN.md:\n{res_plan.stdout}"

    # Release-facing preliminary report must also pass sanitize_check with ZERO violations
    report_doc = WONM_V2_DIR / "V2_PRELIMINARY_REPORT.md"
    if report_doc.exists():
        res_rep = subprocess.run([sys.executable, str(SANITIZE_SCRIPT), str(report_doc)], capture_output=True, text=True, check=False)
        assert res_rep.returncode == 0, f"Sanitizer violations in V2_PRELIMINARY_REPORT.md:\n{res_rep.stdout}"
