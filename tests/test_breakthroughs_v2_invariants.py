#!/usr/bin/env python3
"""
Fast CPU regression & archived-artifact invariant suite for WONM v2 Breakthroughs A-D.

Covers:
  - Breakthrough A (`ortho_sleep_wonm.py`):
      immutable V_bg protection under V_mem compression, ridge projector P_perp spectral
      contractivity (||P_perp||_2 <= 1) and null-space shrinkage (||V_bg P_perp||_2 <= lam/(1+lam)),
      coarsened top-K + other-mass KL non-negativity (DPI >= 0), and archived Qwen3-4B N=5,000
      + SmolLM2-1.7B N=3,000 invariants (bg_proj_ratio < 0.01, KL_ortho < KL_unproj).
  - Breakthrough B (`zerobuf_sleep_wonm.py`):
      literal stored_prompt_bytes == 0 in code and archived Qwen3-4B N=600 + SmolLM2-1.7B N=900,
      per-row stop trimming, batching independence, and CPU atomic partial-merge rollback.
  - Breakthrough C (`rem_sleep_2hop.py`):
      strictly positive & monotone Shannon entropy (catching unparenthesized clamp regressions),
      100% label-blind Wake schedule & uniform top_k, rem_consolidated_20 vs rem_heldout_10
      disjointness, and archived 3-seed SmolLM2-1.7B real entropy separation
      (hard_city_entropy > 10 * true_chain_entropy, code_entropy > 20 * true_chain_entropy).
  - Breakthrough D (`wonm_repo_sleep_v3_1.py`):
      zero repo-specific token leakage in the 8 generic code-dream templates, fail-closed
      empty_recalled_api AST gate, equalized Phase 1/2 Wake step counts, and archived Qwen3-4B
      + SmolLM2-1.7B invariants (schema_sleep_code unseen pass rate > nrem_sleep_code).
"""
from __future__ import annotations

import ast
import inspect
import json
import math
import sys
import types
from pathlib import Path
from typing import Any, Optional

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

V2_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = V2_DIR / "results"
if str(V2_DIR) not in sys.path:
    sys.path.insert(0, str(V2_DIR))

import ortho_sleep_wonm as ortho_mod
import rem_sleep_2hop as rem_mod
import wonm_repo_sleep_v3_1 as repo_v31
import zerobuf_sleep_wonm as zbuf_mod
from wonm_sleep_v2 import (
    _LowRankLinearAdapter,
    measure_bg_energy,
    snapshot_state,
)


def _load_result(filename: str) -> dict[str, Any]:
    path = RESULTS_DIR / filename
    assert path.exists(), f"Missing archived result artifact: {path.name}"
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Lightweight CPU Stubs (Zero Downloads, Zero GPU)
# ---------------------------------------------------------------------------
class _StubCharTok:
    eos_token = "</s>"
    eos_token_id = 1
    bos_token_id = 2
    pad_token_id = 0
    padding_side = "right"
    chat_template = None

    def __init__(self, vocab: int = 96):
        self.vocab = vocab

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
                out.append(4 + (ord(s[i]) % (self.vocab - 6)))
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
    def __init__(self, d: int):
        super().__init__()
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ):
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
        self.norm1 = nn.RMSNorm(d)
        self.attn = _TinyAttn(d)
        self.norm2 = nn.RMSNorm(d)
        self.mlp = _TinyMLP(d, d_ff)

    def forward(self, x: torch.Tensor, past_kv=None, use_cache: bool = False):
        a_out, new_kv = self.attn(self.norm1(x), past_kv=past_kv, use_cache=use_cache)
        x = x + a_out
        return x + self.mlp(self.norm2(x)), new_kv


class _TinyLM(nn.Module):
    def __init__(self, vocab: int = 96, d: int = 24, d_ff: int = 64, n_layers: int = 3):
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
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 6, **_kw) -> torch.Tensor:
        cur = input_ids
        for _ in range(min(4, max_new_tokens)):
            nxt = self.forward(cur).logits[:, -1, :].argmax(dim=-1, keepdim=True)
            cur = torch.cat([cur, nxt], dim=1)
        return cur


# ===========================================================================
# BREAKTHROUGH A: Ortho-Sleep-WONM Mathematical & Archived-Artifact Invariants
# ===========================================================================
def test_breakthrough_a_immutable_vbg_and_ridge_projector_contractivity():
    torch.manual_seed(17)
    d, k_bg, k_max = 32, 8, 14
    lam = 0.02

    # Construct orthonormal V_bg with unit singular values (med_s2_bg == 1.0)
    q_bg, _ = torch.linalg.qr(torch.randn(d, k_bg), mode="reduced")
    V_bg = q_bg.T.contiguous()
    S_bg = torch.ones(k_bg, dtype=torch.float32)
    R_bg = V_bg.clone()

    basis = ortho_mod.LayerNullSpaceBasis(
        d=d,
        k_bg=k_bg,
        k_max=k_max,
        lambda_null=lam,
        V_bg=V_bg.clone(),
        S_bg=S_bg.clone(),
        R_bg=R_bg.clone(),
        med_s2_bg=1.0,
        bg_capture_frac=1.0,
        V_mem=torch.empty((0, d), dtype=torch.float32),
        S_mem=torch.empty((0,), dtype=torch.float32),
        R_mem=torch.empty((0, d), dtype=torch.float32),
        V_prot=torch.empty((0, d), dtype=torch.float32),
        S_prot=torch.empty((0,), dtype=torch.float32),
        w_prot=torch.empty((0,), dtype=torch.float32),
    )
    basis._recompute_combined()

    # Append 5 consecutive cycles exceeding k_max - k_bg to force V_mem compression
    prev_p_norm_on_probe: Optional[float] = None
    probe_x = torch.randn(16, d)
    for cyc in range(5):
        M_cyc = torch.randn(6, d)
        _vc, s_c, r_c = ortho_mod.gram_svd_rows(M_cyc, k_out=4)
        rank = basis.append_cycle_memory(r_c, s_c, mem_basis_weight=1.0)
        assert k_bg <= rank <= k_max

        # 1. Immutable V_bg block stays bitwise unrotated in rows [0 : k_bg]
        assert torch.equal(basis.V_prot[:k_bg], V_bg)

        # 2. V_mem complement is strictly orthogonal to immutable V_bg and rows are orthonormal
        if rank > k_bg:
            cross_err = float((basis.V_prot[k_bg:] @ V_bg.T).abs().max().item())
            assert cross_err < 1e-5, f"Cycle {cyc}: V_mem leaked into V_bg ({cross_err:.2e})"
        gram = basis.V_prot @ basis.V_prot.T
        ortho_err = float((gram - torch.eye(rank)).abs().max().item())
        assert ortho_err < 1e-5, f"Cycle {cyc}: V_prot not orthonormal ({ortho_err:.2e})"

        # 3. Spectral contractivity ||P_perp||_2 <= 1 and exact ridge shrinkage ||V_bg P_perp||_2 <= lam/(1+lam)
        P_perp = torch.eye(d) - (basis.V_prot.T * basis.w_prot.unsqueeze(0)) @ basis.V_prot
        eigvals = torch.linalg.eigvalsh(0.5 * (P_perp + P_perp.T))
        assert float(eigvals.min().item()) >= -1e-6
        assert float(eigvals.max().item()) <= 1.0 + 1e-6
        op_norm = float(torch.linalg.svdvals(P_perp)[0].item())
        assert op_norm <= 1.0 + 1e-6

        bg_shrink = float(torch.linalg.svdvals(V_bg @ P_perp)[0].item())
        bound = lam / (1.0 + lam)
        assert bg_shrink <= bound + 1e-5, f"Expected ||V_bg P_perp||_2 <= {bound:.5f}, got {bg_shrink:.5f}"

        # 4. Compare explicit P_perp multiplication against autograd right_project_null
        A = torch.randn(5, d)
        A_proj = ortho_mod.right_project_null(A, basis.V_prot, basis.w_prot)
        assert float((A_proj - (A @ P_perp)).abs().max().item()) < 1e-5

        # First cycle must strictly contract general probe norm compared to unprojected
        cur_p_norm = float((probe_x @ P_perp).norm().item())
        assert cur_p_norm <= float(probe_x.norm().item()) + 1e-5
        if prev_p_norm_on_probe is None:
            prev_p_norm_on_probe = cur_p_norm


def test_breakthrough_a_coarsened_kl_dpi_nonnegative_and_identity_zero():
    # Unequal-tail fixture where truncated top-K KL is strictly negative, while coarsened KL >= 0 <= full KL
    base_logits = torch.tensor([[[1.4, 1.1, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3]]])
    stu_logits = torch.tensor([[[3.2, 2.7, -2.5, -2.5, -2.5, -2.5, -2.5, -2.5]]], requires_grad=True)

    p_lp = F.log_softmax(base_logits, dim=-1)
    q_lp = F.log_softmax(stu_logits, dim=-1)
    kl_full = float(ortho_mod.exact_full_vocab_kl(stu_logits, p_lp).item())

    top_lp, top_idx = torch.topk(p_lp, k=2, dim=-1)
    masked = p_lp.scatter(-1, top_idx, float("-inf"))
    log_p_other = torch.logsumexp(masked, dim=-1)

    raw_trunc = float((top_lp.exp() * (top_lp - q_lp.gather(-1, top_idx))).sum(dim=-1).mean().item())
    kl_coarse, tail_mass = ortho_mod.coarsened_topk_kl(stu_logits, top_idx, top_lp, log_p_other)
    kl_coarse.backward()

    assert raw_trunc < 0.0
    assert tail_mass > 0.2
    assert 0.0 < float(kl_coarse.item()) <= kl_full + 1e-6
    assert float(stu_logits.grad.abs().max().item()) > 1e-4

    # Identity fixture: KL == 0 and gradient == 0
    id_logits = base_logits.clone().detach().requires_grad_(True)
    kl_id, _ = ortho_mod.coarsened_topk_kl(id_logits, top_idx, top_lp, log_p_other)
    kl_id.backward()
    assert abs(float(kl_id.item())) < 1e-6
    assert float(id_logits.grad.abs().max().item()) < 1e-6


def test_breakthrough_a_archived_ortho_artifacts_invariants():
    # 1. Qwen3-4B N=5,000 Ortho-Sleep vs Unprojected Sleep-WONM
    qwen_ortho = _load_result("wonm_ortho_sleep_v2_qwen_qwen3-4b_n5000_kl5.json")
    qwen_unproj = _load_result("wonm_sleep_v2_qwen_qwen3-4b_n5000_kl5.json")

    tr_o = qwen_ortho["trajectories"]["v2_ortho_sleep_kl"]
    tr_u = qwen_unproj["trajectories"]["v2_sleep_svd_kl"]
    assert len(tr_o["sleep_events"]) == 9
    for sev in tr_o["sleep_events"]:
        assert 0.0 < sev["bg_proj_energy_ratio"] < 0.01
        assert sev["prot_rank_in"] <= qwen_ortho["k_max"]
        assert sev["prot_rank_down"] <= qwen_ortho["k_max"]
        assert sev["basis_bytes"] > 0

    kl_o = tr_o["points"][-1]["wt_kl"]
    kl_u = tr_u["points"][-1]["wt_kl"]
    assert kl_o < kl_u, f"Expected Qwen3-4B KL_ortho ({kl_o}) < KL_unproj ({kl_u})"
    assert tr_o["points"][-1]["known_f1"] > tr_u["points"][-1]["known_f1"]

    # 2. SmolLM2-1.7B N=3,000 Ortho-Sleep vs Unprojected Sleep-WONM
    smol_ortho = _load_result("ortho_sleep_smollm2-1.7b_n3000.json")
    smol_unproj = _load_result("wonm_sleep_v2_smollm2-1.7b_n3000_w300_kl10_slr3e-4.json")

    tr_so = smol_ortho["trajectories"]["v2_ortho_sleep_kl"]
    tr_su = smol_unproj["trajectories"]["v2_sleep_svd_kl"]
    assert len(tr_so["sleep_events"]) == 9
    for sev in tr_so["sleep_events"]:
        assert 0.0 < sev["bg_proj_energy_ratio"] < 0.01
        assert sev["prot_rank_in"] <= smol_ortho["k_max"]
        assert sev["prot_rank_down"] <= smol_ortho["k_max"]
        assert sev["basis_bytes"] > 0

    assert tr_so["points"][-1]["wt_kl"] < tr_su["points"][-1]["wt_kl"]
    assert tr_so["points"][-1]["known_f1"] > tr_su["points"][-1]["known_f1"]


# ===========================================================================
# BREAKTHROUGH B: True Zero-Buffer & Ortho-ZeroBuf-Sleep Invariants
# ===========================================================================
def test_breakthrough_b_zero_stored_prompts_stop_trim_batching_and_atomic_rollback():
    torch.manual_seed(42)
    tok = _StubCharTok(vocab=96)
    span_info = zbuf_mod.inspect_qa_template_spans(tok)
    model = _TinyLM(vocab=96, d=24, d_ff=64, n_layers=3)
    wt_bg = torch.randint(4, 94, (4, 16))
    init_bg = measure_bg_energy(model, wt_bg, bsz=2)
    anchors = rem_mod.cache_topk_anchor_logprobs(model, wt_bg, top_k_vocab=16)

    # 1. Literal stored_prompt_bytes == 0 across all zero-buffer modes
    sentinel_q = "ZEROBUF_SECRET_SENTINEL_404"
    sentinel_a = "ZEROBUF_SECRET_ANS_505"
    inp_s, ans_s, q_s, qs, qe, ans_st = zbuf_mod.encode_qa_pair_dual(
        tok, sentinel_q, sentinel_a, span_info, device=torch.device("cpu")
    )
    assert qs > 0 and qe > qs and qe <= ans_st
    assert ((ans_s != -100) & (q_s != -100)).sum().item() == 0

    for mode in ("v1_hard_c1", "sleep_naive_free", "sleep_zerobuf_contrastive", "sleep_ortho_zerobuf_contrastive"):
        cfg = zbuf_mod.ZeroBufSleepConfig(
            mode=mode,
            use_ortho_sleep=(mode == "sleep_ortho_zerobuf_contrastive"),
            wake_prompt_loss_weight=0.25 if mode != "v1_hard_c1" else 0.0,
            top_k=9,
            steps_per_example=1,
            sleep_rank=4,
        )
        ctrl = zbuf_mod.ZeroBufSleepWONMController(model, cfg)
        ctrl.set_background_energy(init_bg)
        ctrl.learn_example_dual(
            inp_s, ans_s, q_labels=q_s, prompt_start=qs, prompt_text=zbuf_mod.make_qa_prompt(tok, sentinel_q)
        )
        assert ctrl.stored_prompt_bytes == 0
        assert len(ctrl._cycle_prompts) == 0 and len(ctrl._past_prompts) == 0
        for attr, val in ctrl.__dict__.items():
            if isinstance(val, (str, list)):
                assert sentinel_q not in str(val) and sentinel_a not in str(val), f"Leaked into {attr}"

    # 2. Batching independence in contrastive question dreaming & per-row stop trimming
    q_args = (model, tok, zbuf_mod.SparseDeltaToggle([], {}), span_info)
    q_opts = {"n_dreams": 5, "max_q_tokens": 4, "min_q_chars": 1, "seed": 42}
    assert zbuf_mod.dream_questions_contrastive(*q_args, bsz=1, **q_opts) == zbuf_mod.dream_questions_contrastive(
        *q_args, bsz=3, **q_opts
    )

    class _StopTrimOracle(nn.Module):
        def __init__(self):
            super().__init__()
            self.stub = nn.Parameter(torch.zeros(()))

        def forward(self, input_ids, **kwargs):
            logits = torch.zeros((*input_ids.shape, 96))
            logits[..., 5] = 10.0
            logits[..., 3] = (input_ids == 5).float() * 20.0
            logits[..., 0] = torch.where(input_ids == 3, float("nan"), 0.0)
            return types.SimpleNamespace(logits=logits)

    class _StopTok(_StubCharTok):
        def __call__(self, text, **kwargs):
            return types.SimpleNamespace(input_ids=[8] * (2 if text == "short" else 3))

    oracle = _StopTrimOracle()
    r_args = (oracle, _StopTok(), zbuf_mod.SparseDeltaToggle([], {}), ["short", "long"])
    rec_b2 = zbuf_mod.recall_and_score_wake_surprise(*r_args, max_a_tokens=4, gen_bsz=2, formatted_prompts=True)
    rec_b1 = zbuf_mod.recall_and_score_wake_surprise(*r_args, max_a_tokens=4, gen_bsz=1, formatted_prompts=True)
    assert rec_b2 == rec_b1 and len(rec_b2) == 2
    assert all(d["stop_idx"] == d["p_len"] + 1 and d["full_ids"][-1] == 5 for d in rec_b2)

    # 3. CPU-backed atomic partial-merge rollback for Ortho-ZeroBuf-Sleep
    chat_bg = ortho_mod.build_disjoint_chat_bg_prompts(tok, exclude_questions=[sentinel_q], max_prompts=6)
    b_in, b_dn, _ = ortho_mod.build_dual_domain_background_bases(
        model, tok, wt_bg_ids=wt_bg, chat_bg_prompts=chat_bg, k_bg=6, k_max=10, lambda_null=0.01, bsz_wt=2, bsz_chat=3
    )
    cfg_of = zbuf_mod.ZeroBufSleepConfig(
        mode="sleep_ortho_zerobuf_contrastive",
        use_ortho_sleep=True,
        wake_prompt_loss_weight=0.25,
        top_k=9,
        steps_per_example=2,
        sleep_rank=4,
        sleep_epochs=1,
        sleep_bsz=2,
        lambda_kl=5.0,
        n_dreams=0,
        k_bg=6,
        k_mem_per_cycle=4,
        k_max=10,
        lambda_null=0.01,
        basis_dtype="fp32",
    )
    ctrl_of = zbuf_mod.ZeroBufSleepWONMController(model, cfg_of)
    ctrl_of.set_background_energy(init_bg)
    ctrl_of.set_null_bases(b_in, b_dn)
    ctrl_of.learn_example_dual(inp_s, ans_s, q_labels=q_s, prompt_start=qs, prompt_text=None)

    pre_state = snapshot_state(model)
    pre_vprot = [b.V_prot.clone() for b in ctrl_of.bases_in]
    orig_step = torch.optim.AdamW.step
    calls = 0

    def _boom_step(opt, *a, **kw):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("injected atomic rollback fault")
        return orig_step(opt, *a, **kw)

    torch.optim.AdamW.step = _boom_step
    try:
        with pytest.raises(RuntimeError, match="injected atomic rollback fault"):
            ctrl_of.sleep_zerobuf_contrastive(tok, span_info, wt_bg, anchors)
    finally:
        torch.optim.AdamW.step = orig_step

    assert calls == 2 and not ctrl_of.sleep_events
    assert all(torch.equal(pre_state[k], t) for k, t in model.state_dict().items())
    assert all(torch.equal(pre_vprot[i], ctrl_of.bases_in[i].V_prot) for i in range(len(pre_vprot)))
    assert not any(
        isinstance(m, (_LowRankLinearAdapter, ortho_mod._OrthoLowRankLinearAdapter)) for m in model.modules()
    )


def test_breakthrough_b_archived_zerobuf_artifacts_invariants():
    for fname in ("zerobuf_ortho_qwen3-4b_n600.json", "zerobuf_sleep_smollm2-1.7b_n900_w300.json"):
        data = _load_result(fname)
        trajs = data["trajectories"]
        for zb_arm in ("v1_hard_c1", "sleep_naive_free", "sleep_zerobuf_contrastive", "sleep_ortho_zerobuf_contrastive"):
            assert zb_arm in trajs, f"Missing {zb_arm} in {fname}"
            tr = trajs[zb_arm]
            assert tr["stored_prompt_bytes"] == 0, f"{fname} {zb_arm} stored_prompt_bytes != 0"
            for pt in tr["points"]:
                assert pt["stored_prompt_bytes"] == 0
            for sev in tr["sleep_events"]:
                assert sev["stored_prompt_bytes"] == 0

        assert trajs["sleep_prompted_upper"]["stored_prompt_bytes"] > 0

        ortho_tr = trajs["sleep_ortho_zerobuf_contrastive"]
        assert ortho_tr["ortho_sleep"] is True
        assert 0.0 < ortho_tr["bg_ratio"] < 0.01
        assert ortho_tr["basis_bytes"] > 0
        for sev in ortho_tr["sleep_events"]:
            assert 0.0 < sev["bg_ratio"] < 0.01
            assert sev["basis_bytes"] > 0
            assert sev["sparse_delta_toggle_bytes"] > 0


# ===========================================================================
# BREAKTHROUGH C: Associative REM Sleep 2-Hop Invariants
# ===========================================================================
def test_breakthrough_c_entropy_positive_monotone_and_label_blind_wake():
    # 1. Catch any `-(probs * log_p).sum().clamp(0)` operator-precedence regression!
    vocab = 32
    tok = _StubCharTok(vocab=vocab)

    class _FixedLogitLM(nn.Module):
        def __init__(self, row_logits: torch.Tensor):
            super().__init__()
            self.stub = nn.Parameter(torch.zeros(()))
            self.register_buffer("row_logits", row_logits)

        def forward(self, input_ids: torch.Tensor, attention_mask=None, use_cache: bool = False):
            b, t = input_ids.shape
            out = torch.zeros((b, t, self.row_logits.shape[-1]), dtype=torch.float32)
            out[:, -1, :] = self.row_logits[:b]
            return types.SimpleNamespace(logits=out)

    sharp = torch.full((vocab,), -6.0)
    sharp[6] = 4.0
    moderate = torch.full((vocab,), -1.5)
    moderate[6] = 1.0
    moderate[7] = 0.5
    uniform = torch.zeros((vocab,))
    # Put non-stop token slightly ahead in uniform? Use exact uniform (argmax=0 is stop_id=0, so shift index 6 by 1e-4)
    near_uniform = torch.zeros((vocab,))
    near_uniform[6] = 1e-4

    lm = _FixedLogitLM(torch.stack([sharp, moderate, near_uniform], dim=0))
    confs = rem_mod.generate_with_confidence(lm, tok, ["p1", "p2", "p3"], max_new_tokens=1, bsz=3)
    h_sharp, h_mod, h_unif = [c["mean_entropy"] for c in confs]

    assert h_sharp > 0.0, f"Entropy collapsed to 0 (clamp precedence regression): {h_sharp}"
    assert h_sharp < h_mod < h_unif, f"Entropy not strictly monotone: {h_sharp}, {h_mod}, {h_unif}"
    assert abs(h_unif - math.log(vocab)) < 1e-3, f"Uniform entropy mismatch: {h_unif} vs {math.log(vocab)}"

    # 2. 100% label-blind Wake schedule & uniform top_k across chains and distractors
    ds = rem_mod.build_rem_benchmark_dataset()
    q1, views1 = rem_mod.wake_schedule(ds, "ab", seed=42)
    q2, views2 = rem_mod.wake_schedule(ds, "bc", seed=42)
    assert len(q1) == 80 and len(views1) == 160
    assert len(q2) == 80 and len(views2) == 160
    for v in views1 + views2:
        assert set(v.keys()) == {"q", "a"}, f"Metadata leaked into Wake view: {v.keys()}"

    main_src = inspect.getsource(rem_mod.main)
    assert "is_chain" not in main_src, "Wake loop must not branch on item['is_chain']!"
    assert "primary_c1" not in main_src, "Wake loop must use uniform view sampling!"


def test_breakthrough_c_holdout_disjointness_and_3seed_entropy_separation():
    ds = rem_mod.build_rem_benchmark_dataset()
    all_chain_qs = {c["q_ab"] for c in ds["chains"]}
    assert len(all_chain_qs) == 30

    seed_files = (
        "rem_sleep_2hop_smollm2-1.7b.json",
        "rem_sleep_2hop_smollm2-1.7b_s123.json",
        "rem_sleep_2hop_smollm2-1.7b_s777.json",
    )
    for fname in seed_files:
        data = _load_result(fname)
        heldout_qs = set(data["config"]["rem_heldout_questions"])
        assert len(heldout_qs) == 10
        assert heldout_qs.issubset(all_chain_qs)
        consolidated_qs = all_chain_qs - heldout_qs
        assert len(consolidated_qs) == 20 and heldout_qs.isdisjoint(consolidated_qs)

        rem_arm = data["arms"]["rem_sleep_wonm"]
        splits = rem_arm["final"]["em_by_rem_split"]
        assert splits["all_30"]["n"] == 30
        assert splits["rem_consolidated_20"]["n"] == 20
        assert splits["rem_heldout_10"]["n"] == 10

        ra = rem_arm["sleep2_event"]["rem_audit"]
        assert ra["n_linked_with_rem_dreams"] == 20
        assert ra["n_linked_heldout_accepted"] == 10
        for row in ra["probe_rows"]:
            if row["heldout"]:
                assert row["rem_dream_rows"] == 0, f"{fname}: held-out chain received REM dream rows!"

        # Real entropy separation on 3-seed SmolLM2-1.7B runs
        sep = ra["dist_separation"]
        h_true = sep["true_chains"]["mean_entropy"]
        h_hard = sep["hard_city_distractors"]["mean_entropy"]
        h_code = sep["code_distractors"]["mean_entropy"]
        assert h_true > 0.0, f"{fname}: true_chains entropy must be strictly positive"
        assert h_hard > 10.0 * h_true, f"{fname}: hard_city entropy ({h_hard}) <= 10x true ({h_true})"
        assert h_code > 20.0 * h_true, f"{fname}: code entropy ({h_code}) <= 20x true ({h_true})"
        assert ra["true_chain_recall_pct"] >= 95.0
        assert ra["false_chain_rate_pct"] <= 10.0


# ===========================================================================
# BREAKTHROUGH D: Hardened Code-Schema-Sleep (v3.1) Invariants
# ===========================================================================
def test_breakthrough_d_zero_template_leakage_fail_closed_gate_and_wake_parity():
    # 1. Zero repo-specific token leakage in the 8 generic code-dream templates & paraphrases
    assert len(repo_v31.GENERIC_SCHEMA_TEMPLATES) == 8
    for specs in (repo_v31.REPOS_V1, repo_v31.MIGRATIONS_V2):
        for spec in specs:
            rid = spec["id"]
            rendered = [t.format(repo=rid) for t in repo_v31.GENERIC_SCHEMA_TEMPLATES] + [
                q.format(repo=rid) for q in repo_v31.API_PARAPHRASE_QUESTIONS
            ]
            for txt in rendered:
                low = txt.lower()
                assert rid in txt
                assert spec["eval_fn"].lower() not in low
                for forb in spec["forbidden_leak_tokens"]:
                    assert forb.lower() not in low

    # 2. Fail-closed empty_recalled_api gate & hallucination rejection
    v1_velox = repo_v31.REPOS_V1[0]
    ok_empty, why_empty = repo_v31.verify_dream_self_consistency(
        v1_velox["train_gold"], "velox_ledger", "Plain prose with zero imports."
    )
    assert (not ok_empty) and why_empty == "empty_recalled_api"

    good_api = v1_velox["atomic_views"][0][1]
    ok_good, why_good = repo_v31.verify_dream_self_consistency(v1_velox["train_gold"], "velox_ledger", good_api)
    assert ok_good and why_good == "ok"

    bad_sym = "from velox_ledger.errors import FakeSymbolError\ndef f(x):\n    return x\n"
    ok_bad, why_bad = repo_v31.verify_dream_self_consistency(bad_sym, "velox_ledger", good_api)
    assert (not ok_bad) and why_bad.startswith("hallucinated_sym:")

    # 3. Equalized Phase 1 & Phase 2 Wake step counts (AST/source check: uniform helper, zero Phase-2 boost)
    src_gpu = inspect.getsource(repo_v31.run_gpu_benchmark)
    assert "_make_uniform_wake_cfg" in src_gpu
    assert src_gpu.count("_make_uniform_wake_cfg()") >= 2
    assert "max(args.wonm_steps" not in src_gpu
    assert "min(args.stop_loss" not in src_gpu


def test_breakthrough_d_archived_repo_sleep_v31_invariants():
    for fname, check_phase2 in (
        ("repo_sleep_v3_1_qwen_qwen3-4b_linux.json", True),
        ("repo_sleep_v3_1_smollm2-1.7b.json", False),
    ):
        data = _load_result(fname)
        assert data["version"] == "repo_sleep_v3.1_hardened"
        assert data["config"]["wonm_steps"] == 16
        assert data["config"]["stop_loss"] == 0.012

        by_name = {r["name"]: r for r in data["runs"]}
        assert {"schema_sleep_code", "nrem_sleep_code", "wake_only_wonm"}.issubset(by_name.keys())

        schema_r = by_name["schema_sleep_code"]
        nrem_r = by_name["nrem_sleep_code"]

        # Schema Sleep strictly outperforms compute-matched NREM Sleep on unseen multi-file coding
        assert schema_r["phase1_v1"]["v1_unseen_pct"] > nrem_r["phase1_v1"]["v1_unseen_pct"]
        assert (
            schema_r["phase1_v1"]["cross_file_import_recall_pct"]
            > nrem_r["phase1_v1"]["cross_file_import_recall_pct"]
        )

        # Verify NREM matched per-epoch dream items cleanly
        for s_ev, n_ev in zip(schema_r["sleep_events"], nrem_r["sleep_events"]):
            assert n_ev["total_dream_items"] == s_ev["total_dream_items"]
            assert n_ev["nrem_matched_target_items"] == s_ev["total_dream_items"]

        if check_phase2:
            assert schema_r["phase2_v2"]["v2_migration_pct"] > nrem_r["phase2_v2"]["v2_migration_pct"]
            assert schema_r["phase2_v2"]["sibling_ret_pct"] > nrem_r["phase2_v2"]["sibling_ret_pct"]
