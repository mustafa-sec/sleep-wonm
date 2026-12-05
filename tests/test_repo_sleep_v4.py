"""Comprehensive unit, execution, parity, statistical, and hygiene tests for Powered Sleep-Code v4."""
from __future__ import annotations

import ast
import copy
import hashlib
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

WONM_DIR = Path(__file__).resolve().parent.parent
if str(WONM_DIR) not in sys.path:
    sys.path.insert(0, str(WONM_DIR))

import wonm_repo_sleep_v4 as v4  # noqa: E402
from fast_wonm_kernel import SyntheticSwiGLULM, WONMConfig  # noqa: E402
from rem_sleep_2hop import cache_topk_anchor_logprobs  # noqa: E402
from wonm_repo_bench_v2 import has_stale_symbols, make_repo_scoped_wonm  # noqa: E402
from wonm_repo_sleep_v3_2 import _build_background_bases  # noqa: E402
from wonm_sleep_v2 import _LowRankLinearAdapter, get_decoder_layers, get_mlp_projections, snapshot_down_weights_cpu  # noqa: E402


def _ast_skeleton_hash(src: str) -> str:
    """Hash the AST node-type + identifier-count skeleton of a Python module to verify domain diversity."""
    tree = ast.parse(src)
    tokens: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            tokens.append(f"CLS:{len(node.body)}")
        elif isinstance(node, ast.FunctionDef):
            tokens.append(f"FN:{len(node.args.args)}:{len(node.body)}")
        elif isinstance(node, (ast.Raise, ast.Try, ast.While, ast.For, ast.If)):
            tokens.append(type(node).__name__)
    return hashlib.sha256("|".join(tokens).encode("utf-8")).hexdigest()


def test_v4_24_repos_disjointness_diversity_and_zero_leakage() -> None:
    assert len(v4.REPOS_V4) == 24
    audit = v4.audit_v4_disjointness_and_zero_leak(v4.REPOS_V4)
    assert audit["n_repos"] == 24
    assert audit["n_unique_domains"] == 24
    assert audit["n_unique_eval_tasks"] == 48
    assert audit["shared_symbols"] == 0
    assert audit["zero_leakage_verified"] is True

    # Exact 12 breaking v2 migration repos + 12 post-migration unseen sibling repos
    mig = [r for r in v4.REPOS_V4 if r["phase2_role"] == "v2_migration"]
    sib = [r for r in v4.REPOS_V4 if r["phase2_role"] == "v1_sibling_unseen"]
    assert len(mig) == 12 and len(sib) == 12

    # Pilot & full selection checks
    pilot4 = v4.select_v4_repos(4)
    assert len(pilot4) == 4
    assert sum(1 for r in pilot4 if r["phase2_role"] == "v2_migration") == 2
    assert sum(1 for r in pilot4 if r["phase2_role"] == "v1_sibling_unseen") == 2
    for bad_n in (0, 1, 3, 5, 25, 26):
        with pytest.raises(ValueError):
            v4.select_v4_repos(bad_n)

    # Every repo has 4 files, and core engine modules are genuinely diverse (not cloned templates)
    core_hashes = set()
    for spec in v4.REPOS_V4:
        assert len(spec["files"]) == 4
        rid = spec["id"]
        core_files = [
            content for path, content in spec["files"].items()
            if not path.endswith(("__init__.py", "errors.py", "faults.py", "rejections.py", "conflicts.py", "exceptions.py", "violations.py", "denials.py", "alerts.py", "shortages.py"))
        ]
        assert len(core_files) >= 2
        core_hashes.add(_ast_skeleton_hash("\n".join(core_files)))
    assert len(core_hashes) >= 20, f"Expected high structural diversity across 24 repos, got {len(core_hashes)}"


def test_v4_frozen_test_sha256_seal_determinism_and_tamper_detection() -> None:
    seal1 = v4.compute_frozen_test_seal(v4.REPOS_V4)
    seal2 = v4.compute_frozen_test_seal(v4.REPOS_V4)
    assert seal1 == seal2
    assert seal1["n_repos"] == 24 and seal1["n_frozen_tasks"] == 48
    assert len(seal1["bundle_sha256"]) == 64
    assert v4.verify_frozen_test_seal(v4.REPOS_V4, seal1) is True

    # Mutating a single character in a frozen unseen test must invalidate the seal
    tampered_repos = copy.deepcopy(v4.REPOS_V4)
    tampered_repos[7]["eval_v2_pytest"] += "\n# tamper\n"
    assert v4.verify_frozen_test_seal(tampered_repos, seal1) is False

    # Mutating a single character in a repo source file must invalidate the seal
    tampered_src = copy.deepcopy(v4.REPOS_V4)
    first_key = next(iter(tampered_src[0]["v2_files"]))
    tampered_src[0]["v2_files"][first_key] += "\n"
    assert v4.verify_frozen_test_seal(tampered_src, seal1) is False


def test_v4_all_48_frozen_unseen_gold_and_12_breaking_v2_migrations_pytest() -> None:
    for spec in v4.REPOS_V4:
        rid = spec["id"]
        ok1, err1 = v4.run_repo_pytest_sanitized(spec["files"], spec["eval_v1_gold"], spec["eval_v1_pytest"])
        assert ok1, f"Phase 1 frozen unseen pytest failed for {rid}: {err1}"

        files2 = spec["v2_files"] if spec["phase2_role"] == "v2_migration" else spec["files"]
        ok2, err2 = v4.run_repo_pytest_sanitized(files2, spec["eval_v2_gold"], spec["eval_v2_pytest"])
        assert ok2, f"Phase 2 frozen unseen pytest failed for {rid}: {err2}"

        if spec["phase2_role"] == "v2_migration":
            # Stale v1 solution MUST fail against v2 codebase & flag stale_v1_symbols
            ok_old, _ = v4.run_repo_pytest_sanitized(spec["v2_files"], spec["eval_v1_gold"], spec["eval_v2_pytest"])
            assert not ok_old, f"Breaking v2 test unexpectedly passed on v1 gold for {rid}"
            stale = has_stale_symbols(spec["eval_v1_gold"], spec["stale_v1_symbols"])
            assert len(stale) > 0, f"Expected stale v1 symbols for {rid}"


def test_v4_all_72_seen_pr_gold_solutions_pytest_and_ast() -> None:
    checked = 0
    for spec in v4.REPOS_V4:
        rid = spec["id"]
        api_v1 = spec["atomic_views"][0][1]
        for g_key, p_key in (("train_gold", "train_pytest"), ("train2_gold", "train2_pytest")):
            ok_py, err_py = v4.run_repo_pytest_sanitized(spec["files"], spec[g_key], spec[p_key])
            assert ok_py, f"Seen v1 pytest failed for {rid}.{g_key}: {err_py}"
            ok_ast, why_ast, _ = v4.verify_dream_v4_ast_and_think(spec[g_key], rid, api_v1)
            assert ok_ast and why_ast == "ok", f"AST gate rejected {rid}.{g_key}: {why_ast}"
            checked += 1
        if spec["phase2_role"] == "v2_migration":
            api_v2 = spec["v2_atomic_views"][0][1]
            for g_key, p_key in (("v2_train_gold", "v2_train_pytest"), ("v2_train2_gold", "v2_train2_pytest")):
                ok_py, err_py = v4.run_repo_pytest_sanitized(spec["v2_files"], spec[g_key], spec[p_key])
                assert ok_py, f"Seen v2 pytest failed for {rid}.{g_key}: {err_py}"
                ok_ast, why_ast, _ = v4.verify_dream_v4_ast_and_think(spec[g_key], rid, api_v2)
                assert ok_ast and why_ast == "ok", f"AST gate rejected {rid}.{g_key}: {why_ast}"
                checked += 1
    assert checked == 72


def test_v4_qwen3_dual_eos_think_rejection_and_err_tail_sanitization() -> None:
    # Qwen3 dual-EOS extraction
    class _QwenTok:
        eos_token_id = 151645
        unk_token_id = 0

        def convert_tokens_to_ids(self, tok_str: str) -> int:
            return {"<|im_end|>": 151645, "<|endoftext|>": 151643}.get(tok_str, 0)

    gen_cfg = type("G", (), {"eos_token_id": [151645, 151643]})()
    mdl = type("M", (), {"generation_config": gen_cfg, "config": None})()
    assert v4.resolve_eos_token_ids(mdl, _QwenTok()) == [151645, 151643]

    # <think> tag rejection in BOTH dream AST gate and failure classifier
    spec0 = v4.REPOS_V4[0]
    api0 = spec0["atomic_views"][0][1]
    raw_think = "<think>let me reason</think>\n```python\n" + spec0["eval_v1_gold"] + "\n```"
    ok_t, why_t, code_t = v4.verify_dream_v4_ast_and_think(raw_think, spec0["id"], api0)
    assert (not ok_t) and why_t == "thinking_tag_leak" and code_t == ""
    assert v4.classify_v4_failure(raw_think, spec0["eval_v1_gold"], False, "AssertionError") == "thinking_tag_leak"

    # Private path scrubbing in err_tail across macOS, Linux, Windows, and temp sandboxes
    mac_root = "/" + "Users/alice/secret_proj/wonm_v4_iso_xyz"
    lin_path = "/" + "home/bob/work/file.py"
    win_path = "C:" + "\\" + "Users" + "\\" + "charlie" + "\\" + "code" + "\\" + "run.py"
    noisy = (
        f'File "{mac_root}/test_eval.py", line 4\n'
        f'File "{lin_path}", line 9\n'
        f'File "{win_path}", line 2\n'
        'AssertionError: mismatch'
    )
    scrubbed = v4.sanitize_err_tail(noisy, sandbox_root=Path(mac_root))
    for forbidden in ("alice", "bob", "charlie", "/" + "Users/", "/" + "home/", "C:" + "\\" + "Users", "wonm_v4_iso_"):
        assert forbidden not in scrubbed
    assert "AssertionError: mismatch" in scrubbed

    # Minimal env canary check
    os.environ["WONM_V4_TEST_SECRET"] = "DO_NOT_LEAK"
    try:
        ok_env, err_env = v4.run_repo_pytest_sanitized(
            {},
            "y = 2\n",
            "import os\ndef test_no_leak():\n    assert 'WONM_V4_TEST_SECRET' not in os.environ\n",
        )
        assert ok_env, err_env
    finally:
        os.environ.pop("WONM_V4_TEST_SECRET", None)


def test_v4_sleep_inputs_information_isolation() -> None:
    allowed = {
        "id", "phase2_role", "atomic_views", "train_prompt", "train2_prompt",
        "v2_atomic_views", "v2_train_prompt", "v2_train2_prompt",
    }

    class _StrictProxy(dict):
        def __getitem__(self, key):
            assert key in allowed, f"Sleep accessed forbidden key {key!r}"
            return super().__getitem__(key)

    proxies = [_StrictProxy(r) for r in v4.REPOS_V4[:4]]
    p1 = v4._v4_sleep_inputs(proxies, phase="v1")
    p2 = v4._v4_sleep_inputs(proxies, phase="v2")
    assert len(p1) == 4 and len(p2) == 4
    for row in p1 + p2:
        assert set(row.keys()) == {"id", "api_question", "train_prompt", "train2_prompt"}
        assert isinstance(row["api_question"], str)


def _build_cpu_fixture():
    torch.manual_seed(29)
    syn = SyntheticSwiGLULM(vocab=64, d_model=16, d_ff=48, n_layers=3)
    wt_bg = torch.randint(0, 64, (4, 12))
    cfg = WONMConfig(top_k=6, step_scale=0.35, steps_per_example=2, alloc_policy="per_layer")
    bases = _build_background_bases(syn, wt_bg, rank=4)
    kl_ancs = cache_topk_anchor_logprobs(syn, wt_bg[:2], top_k_vocab=16)

    def _syn_gen(self, input_ids: torch.Tensor, max_new_tokens: int = 4, **_kw) -> torch.Tensor:
        suffix = input_ids.new_tensor([2, 1]).expand(input_ids.shape[0], -1)
        return torch.cat([input_ids, suffix], dim=1)

    syn.generate = _syn_gen.__get__(syn, type(syn))
    return syn, wt_bg, cfg, bases, kl_ancs


class _MockSeqTok:
    eos_token = "</s>"
    eos_token_id = 1
    pad_token_id = 0
    padding_side = "right"
    chat_template = None

    def __init__(self, replies: list[str]):
        self._it = iter(replies)

    def _enc(self, s: str) -> list[int]:
        return [2 + (ord(c) % 60) for c in s[:48]] or [2]

    def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
        return self._enc(s)

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        return next(self._it) if len(ids) else ""

    def __call__(self, text, return_tensors=None, padding=False, truncation=False, max_length=64, add_special_tokens=False):
        if isinstance(text, str):
            ids = self._enc(text)[:max_length]
            if return_tensors == "pt":
                return {"input_ids": torch.tensor([ids], dtype=torch.long)}
            return type("E", (), {"input_ids": ids})()
        seqs = [self._enc(t)[:max_length] for t in text]
        ml = max(len(s) for s in seqs)
        pad = [[0] * (ml - len(s)) + s for s in seqs]
        return type("B", (dict,), {"to": lambda self, dev: self})({"input_ids": torch.tensor(pad, dtype=torch.long)})


def test_v4_exact_rem_vs_matched_nrem_ast_gated_parity_and_isolation() -> None:
    syn, wt_bg, cfg, bases, kl_ancs = _build_cpu_fixture()
    base_sd = {k: v.detach().clone() for k, v in syn.state_dict().items()}
    spec0 = v4.REPOS_V4[0]
    card0 = spec0["atomic_views"][0][1]
    good0 = spec0["eval_v1_gold"]
    x_ce = torch.randint(0, 64, (1, 16))
    y_ce = x_ce.clone()
    y_ce[:, :6] = -100

    # Arm 1: rem_sleep_wonm (novel generic cross-file templates + AST gate + Ortho P_perp)
    ctrl_r = make_repo_scoped_wonm(syn, cfg)
    ctrl_r.calibrate_background([wt_bg[i : i + 2] for i in range(0, 4, 2)])
    snap_r = snapshot_down_weights_cpu([get_mlp_projections(l)[2] for l in get_decoder_layers(syn)])
    ctrl_r.learn_repo_view(spec0["id"], x_ce, y_ce, prompt_start=0, prompt_end=6)
    tok_r = _MockSeqTok([card0, good0, good0, "<think>hidden</think>", good0, good0])
    ev_rem = v4.run_v4_sleep_consolidation(
        syn, tok_r, ctrl_r, snap_r, v4._v4_sleep_inputs([spec0], phase="v1"), [],
        wt_bg, kl_ancs, mode="rem_sleep_wonm", sleep_rank=4, sleep_epochs=3, sleep_bsz=2,
        sleep_lr=1e-2, lambda_kl=2.0, n_templates_active=2, dream_candidates=2,
        ortho_bases=bases, max_api_tokens=4, max_dream_tokens=4,
    )

    # Arm 2: matched_nrem_ast_gated (Wake-seen prompts ONLY + EXACT same AST gate + Ortho P_perp + steps!)
    syn.load_state_dict(base_sd)
    ctrl_n = make_repo_scoped_wonm(syn, cfg)
    ctrl_n.calibrate_background([wt_bg[i : i + 2] for i in range(0, 4, 2)])
    snap_n = snapshot_down_weights_cpu([get_mlp_projections(l)[2] for l in get_decoder_layers(syn)])
    ctrl_n.learn_repo_view(spec0["id"], x_ce, y_ce, prompt_start=0, prompt_end=6)
    bad_syntax = "def broken_candidate_fn(items):\n    return (len(items) + 1\n"
    tok_n = _MockSeqTok([card0, good0, good0, bad_syntax, good0, good0])
    ev_nrem = v4.run_v4_sleep_consolidation(
        syn, tok_n, ctrl_n, snap_n, v4._v4_sleep_inputs([spec0], phase="v1"), [],
        wt_bg, kl_ancs, mode="matched_nrem_ast_gated", sleep_rank=4, sleep_epochs=3, sleep_bsz=2,
        sleep_lr=1e-2, lambda_kl=2.0, n_templates_active=2, dream_candidates=2,
        matched_target_dream_items=ev_rem["total_dream_items"],
        ortho_bases=bases, max_api_tokens=4, max_dream_tokens=4,
    )

    assert ev_rem["ast_gate_enabled"] is True and ev_nrem["ast_gate_enabled"] is True
    assert ev_rem["ortho_sleep"] is True and ev_nrem["ortho_sleep"] is True
    assert ev_rem["dream_source"] == "generic_cross_file_rem"
    assert ev_nrem["dream_source"] == "wake_seen_nrem_only"
    assert ev_rem["reject_reasons"] == {"thinking_tag_leak": 1}
    assert ev_nrem["reject_reasons"] == {"syntax_err": 1}
    assert ev_nrem["n_slots_attempted"] == ev_rem["n_slots_attempted"] == 2
    assert ev_nrem["total_dream_items"] == ev_rem["total_dream_items"]
    assert ev_nrem["n_opt_steps"] == ev_rem["n_opt_steps"] > 0
    assert int((ctrl_r.usage_count > 0).sum().item()) == 0
    assert int((ctrl_n.usage_count > 0).sum().item()) == 0
    for mod in syn.modules():
        assert not isinstance(mod, _LowRankLinearAdapter)


def test_v4_atomic_sleep_rollback_on_optimizer_and_calibration_faults() -> None:
    syn, wt_bg, cfg, bases, kl_ancs = _build_cpu_fixture()
    spec0 = v4.REPOS_V4[0]
    card0 = spec0["atomic_views"][0][1]
    good0 = spec0["eval_v1_gold"]
    x_ce = torch.randint(0, 64, (1, 16))
    y_ce = x_ce.clone()
    y_ce[:, :6] = -100

    ctrl = make_repo_scoped_wonm(syn, cfg)
    ctrl.calibrate_background([wt_bg[i : i + 2] for i in range(0, 4, 2)])
    down_snap = snapshot_down_weights_cpu([get_mlp_projections(l)[2] for l in get_decoder_layers(syn)])
    ctrl.learn_repo_view(spec0["id"], x_ce, y_ce, prompt_start=0, prompt_end=6)
    post_wake_sd = {k: v.detach().clone() for k, v in syn.state_dict().items()}

    # Fault 1: mid-optimizer failure
    tok1 = _MockSeqTok([card0, good0, good0, good0, good0])
    with pytest.raises(RuntimeError, match="Injected fault"):
        v4.run_v4_sleep_consolidation(
            syn, tok1, ctrl, down_snap, v4._v4_sleep_inputs([spec0], phase="v1"), [],
            wt_bg, kl_ancs, mode="rem_sleep_wonm", sleep_rank=4, sleep_epochs=2, sleep_bsz=2,
            sleep_lr=1e-2, lambda_kl=2.0, n_templates_active=2, ortho_bases=bases,
            max_api_tokens=4, max_dream_tokens=4, _fault_inject_after_step=1,
        )
    assert all(torch.equal(p, post_wake_sd[k]) for k, p in syn.state_dict().items())
    assert int(ctrl.usage_count.sum().item()) > 0

    # Fault 2: post-merge background calibration failure
    tok2 = _MockSeqTok([card0, good0, good0, good0, good0])
    with patch.object(v4, "measure_bg_energy", side_effect=RuntimeError("post_merge_boom")):
        with pytest.raises(RuntimeError, match="post_merge_boom"):
            v4.run_v4_sleep_consolidation(
                syn, tok2, ctrl, down_snap, v4._v4_sleep_inputs([spec0], phase="v1"), [],
                wt_bg, kl_ancs, mode="matched_nrem_ast_gated", sleep_rank=4, sleep_epochs=1, sleep_bsz=2,
                sleep_lr=1e-2, lambda_kl=2.0, n_templates_active=2, ortho_bases=bases,
                max_api_tokens=4, max_dream_tokens=4,
            )
    assert all(torch.equal(p, post_wake_sd[k]) for k, p in syn.state_dict().items())
    assert int(ctrl.usage_count.sum().item()) > 0
    for mod in syn.modules():
        assert not isinstance(mod, _LowRankLinearAdapter)


def test_v4_paired_24repo_statistics_sign_test_mcnemar_and_bootstrap() -> None:
    roles = {r["id"]: r["phase2_role"] for r in v4.REPOS_V4}
    rids = sorted(roles.keys())

    # Case 1: 24/24 unanimous repo wins -> p = 2 / 2^24 = 1.19209e-7
    unanimous = {
        "rem_sleep_wonm": {r: {"task1": True, "task2": True} for r in rids},
        "matched_nrem_ast_gated": {r: {"task1": False, "task2": False} for r in rids},
    }
    st1 = v4.compute_paired_v4_statistics(unanimous, roles, n_boot=3000, seed=42)
    c1 = st1["paired_comparisons"]["rem_sleep_wonm_vs_matched_nrem_ast_gated"]
    assert c1["repo_clustered_sign_test"]["p_two_sided"] == pytest.approx(2.0 / (2**24), abs=1e-15)
    assert c1["repo_clustered_sign_test"]["p_two_sided"] < 1e-6
    assert c1["task_level_mcnemar_all"]["a_only"] == 48 and c1["task_level_mcnemar_all"]["b_only"] == 0
    assert c1["task_level_mcnemar_v2_migration"]["a_only"] == 12
    assert c1["task_level_mcnemar_sibling_unseen"]["a_only"] == 12

    # Case 2: 21/24 repos favor REM, 0 favor NREM, 3 ties -> p = 2 / 2^21 = 9.5367e-7 < 1e-4
    rem21 = {r: {"task1": True, "task2": True} for r in rids}
    nrem21 = {r: {"task1": (i >= 21), "task2": (i >= 21)} for i, r in enumerate(rids)}
    st2 = v4.compute_paired_v4_statistics({"rem_sleep_wonm": rem21, "matched_nrem_ast_gated": nrem21}, roles, n_boot=3000, seed=42)
    c2 = st2["paired_comparisons"]["rem_sleep_wonm_vs_matched_nrem_ast_gated"]
    assert c2["repo_clustered_sign_test"]["repos_favor_ref"] == 21
    assert c2["repo_clustered_sign_test"]["repos_tied"] == 3
    assert c2["repo_clustered_sign_test"]["p_two_sided"] == pytest.approx(2.0 / (2**21), abs=1e-15)
    assert c2["repo_clustered_sign_test"]["p_two_sided"] < 1e-4
    assert c2["repo_cluster_bootstrap_95ci_pp"]["ci95_low"] > 60.0

    # Case 3: 22 repos favor REM vs 2 favor NREM -> p = 2*(1+24+276)/2^24 = 3.588e-5 < 1e-4
    assert v4.exact_binomial_two_sided_p(22, 24) == pytest.approx(2.0 * (1 + 24 + 276) / (2**24), abs=1e-15)
    assert v4.exact_binomial_two_sided_p(22, 24) < 1e-4


def test_v4_cli_self_test_and_zero_sanitizer_violations() -> None:
    proc = subprocess.run(
        [sys.executable, str(WONM_DIR / "wonm_repo_sleep_v4.py"), "--self-test"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert "POWERED SLEEP-CODE v4 SELF-TEST PASS (7/7)" in proc.stdout

    san_script = WONM_DIR.parent / "releases" / "wonm" / "scripts" / "sanitize_check.py"
    if san_script.is_file():
        sproc = subprocess.run(
            [
                sys.executable,
                str(san_script),
                str(WONM_DIR / "wonm_repo_sleep_v4.py"),
                str(WONM_DIR / "tests" / "test_repo_sleep_v4.py"),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert sproc.returncode == 0, sproc.stderr or sproc.stdout
        assert "0 violation(s)" in sproc.stdout


@pytest.mark.parametrize("stop", [151643, 151645, 0])
def test_qwen_generated_special_tags_remain_visible_only_before_stop(stop):
    model, _, _, _, _ = _build_cpu_fixture()
    model.generation_config = type("Config", (), {"eos_token_id": [151645, 151643]})()

    class SpecialTok(_MockSeqTok):
        eos_token_id = 151645

        def decode(self, ids, skip_special_tokens=True):
            vocab = {12: "return", 13: "<think>", 14: "</think>"}
            return "".join(vocab[i] for i in ids if not skip_special_tokens or i == 12)

    tok = SpecialTok([])
    def generate(input_ids, **kwargs):
        assert set(kwargs["eos_token_id"]) == {151643, 151645}
        return torch.cat([input_ids, input_ids.new_tensor([[13, 12, stop, 14], [12, stop, 13, 14]])], dim=1)

    model.generate = generate
    lengths, caps = [], []
    assert v4._generate_v4_code_texts(model, tok, ["a", "b"], 4, 2, token_counts=lengths, hit_limits=caps) == [
        "<think>return", "return",
    ]
    assert lengths == [3, 2] and caps == [False, False]
    with patch.object(model, "generate", side_effect=TypeError("decode failed")) as gen:
        with pytest.raises(TypeError, match="decode failed"):
            v4._generate_v4_code_texts(model, tok, ["a"], 4, 1)
        gen.assert_called_once()
    assert tok.padding_side == "right"


@pytest.mark.parametrize(("prefix", "suffix", "cap", "reason"), [
    ("<think>plan</think>\n", "", False, "thinking_tag_leak"),
    ("", "\n</think>", False, "thinking_tag_leak"),
    ("```python\n", "", False, "unclosed_code_fence"),
    ("", "", True, "generation_length_limit"),
])
def test_frozen_grader_and_dream_gate_reject_before_extraction(prefix, suffix, cap, reason):
    spec = v4.REPOS_V4[0]
    raw = prefix + spec["eval_v1_gold"] + suffix
    with patch.object(v4, "run_repo_pytest_sanitized", side_effect=AssertionError("invalid output executed")):
        assert v4._grade_v4_candidate(raw, cap, {}, "") == ("", False, reason)
    assert v4.verify_dream_v4_ast_and_think(
        raw, spec["id"], spec["atomic_views"][0][1], hit_limit=cap,
    ) == (False, reason, "")


def test_capped_complete_fence_and_path_free_grading():
    spec = v4.REPOS_V4[0]
    raw = "```python\n" + spec["eval_v1_gold"].strip() + "\n```"
    assert v4.verify_dream_v4_ast_and_think(raw, spec["id"], spec["atomic_views"][0][1], hit_limit=True)[0]
    with patch.object(v4, "run_repo_pytest_sanitized", return_value=(False, "AssertionError at clipped/private cache/module.py")):
        code, passed, reason = v4._grade_v4_candidate(raw, True, {}, "")
    assert code == spec["eval_v1_gold"].strip() and not passed and reason == "assert_fail"
    ok, _ = v4.run_repo_pytest_sanitized({}, "x=1", "import pytest\ndef test_frozen():\n    pytest.skip()")
    assert not ok


@pytest.mark.parametrize("field", ["train_prompt", "train2_gold", "v2_train_prompt", "atomic_views"])
def test_training_surface_rejects_foreign_frozen_task(field):
    repos = copy.deepcopy(v4.REPOS_V4[:2])
    name = repos[1]["eval_v2_fn"]
    if field == "atomic_views":
        q, a = repos[0][field][0]
        repos[0][field][0] = (q, a + " " + name)
    else:
        repos[0][field] += "\n" + name
    with pytest.raises(AssertionError, match="Frozen function"):
        v4.audit_v4_disjointness_and_zero_leak(repos)


def test_foreign_repository_in_training_or_blind_dream_fails_closed():
    specs = copy.deepcopy(v4.REPOS_V4[:2])
    rid = specs[0]["id"]
    other = specs[1]["id"]
    specs[0]["train_prompt"] += " " + other
    with pytest.raises(AssertionError, match="Foreign repository"):
        v4.audit_v4_disjointness_and_zero_leak(specs)
    raw = "import " + other + "\n" + specs[0]["train_gold"]
    assert v4.verify_dream_v4_ast_and_think(
        raw, rid, specs[0]["atomic_views"][0][1], foreign_packages=frozenset([other]),
    )[:2] == (False, "foreign_repository")


def test_nrem_row_matching_is_repository_local():
    rows = [("a", i) for i in range(6)] + [("b", 9)]
    matched = v4._match_repo_rows(rows, {"a": 1, "b": 3}, 4, v4.random.Random(1))
    assert sorted(row[0] for row in matched) == ["a", "b", "b", "b"]
    assert all(row in rows for row in matched)
    with pytest.raises(RuntimeError, match="No admitted NREM rows"):
        v4._match_repo_rows(rows[:6], {"a": 1, "b": 3}, 4, v4.random.Random(1))


def test_missing_paired_task_is_never_imputed_as_failure():
    with pytest.raises(ValueError, match="explicit Boolean"):
        v4.compute_paired_v4_statistics({"wake_only": {"a": {"task1": False}}}, {"a": "v2_migration"})


@pytest.mark.parametrize("mode", ["rem_sleep_wonm", "matched_nrem_ast_gated"])
def test_one_token_over_budget_retries_and_invalid_recall_never_enters_teacher(mode):
    model, bg, cfg, bases, anchors = _build_cpu_fixture()
    repo = v4.REPOS_V4[0]
    ctrl = make_repo_scoped_wonm(model, cfg)
    ctrl.calibrate_background([bg])
    baseline = snapshot_down_weights_cpu(ctrl.down_mods)
    clean = repo["train_gold"].strip()
    card = repo["atomic_views"][0][1]
    over = clean + "\n# one_extra_token"
    retained_prompts = []

    class BudgetTok(_MockSeqTok):
        def _enc(self, text):
            # Four prompt positions plus five target positions and EOS fit exactly.
            if text.startswith("```python"):
                return [3] * (6 if "one_extra_token" in text else 5)
            return [4] * 4

    tok = BudgetTok([card, "<think>RECALL_SENTINEL</think>\n" + clean, clean, over, clean])
    make_teacher = v4._make_teacher_schema_prompt
    def capture(*args, **kwargs):
        result = make_teacher(*args, **kwargs)
        retained_prompts.append(result)
        return result

    with patch.object(v4, "_make_teacher_schema_prompt", side_effect=capture):
        event = v4.run_v4_sleep_consolidation(
            model, tok, ctrl, baseline, v4._v4_sleep_inputs([repo], phase="v1"), [], bg, anchors,
            mode=mode, sleep_rank=4, sleep_epochs=1, sleep_bsz=2, n_templates_active=1,
            dream_candidates=2, ortho_bases=bases, max_seq_len=10,
        )
    assert retained_prompts and all("RECALL_SENTINEL" not in p for p in retained_prompts)
    assert event["recall_diagnostics"][0]["recall_rejections"]["pr1"] == "thinking_tag_leak"
    first, retry = event["candidate_decisions"][0]["candidates"]
    assert first["ast_passed"] and first["rejection_reason"] == "complete_target_over_budget"
    assert first["training_target"]["original_supervised_tokens"] == 7
    assert first["training_target"]["retained_supervised_tokens"] == 0
    assert retry["accepted"] and retry["training_target"]["retained_supervised_tokens"] == 6


def test_publication_fault_restores_entry_controller_and_post_wake_weights():
    model, bg, cfg, bases, anchors = _build_cpu_fixture()
    repo = v4.REPOS_V4[0]
    ctrl = make_repo_scoped_wonm(model, cfg)
    ctrl.calibrate_background([bg])
    baseline = snapshot_down_weights_cpu(ctrl.down_mods)
    x = bg[:1]
    y = x.clone()
    y[:, :6] = -100
    ctrl.learn_repo_view(repo["id"], x, y, prompt_start=0, prompt_end=6)
    assert any(not torch.equal(w, m.weight) for w, m in zip(baseline, ctrl.down_mods))
    weights = {k: val.clone() for k, val in model.state_dict().items()}
    bindings = {k: getattr(ctrl, k) for k in (
        "down_mods", "bg_e2", "med_bg", "hub_shield", "usage_count", "_undo_ledger", "repo_slots",
    )}
    forwards = [w.mod.forward for w in ctrl.wrappers]
    modes = [m.training for m in model.modules()]
    real_update = ctrl.set_background_energy
    def fail_after_update(energy):
        real_update(energy)
        raise RuntimeError("publication fault")

    card, clean = repo["atomic_views"][0][1], repo["train_gold"]
    with patch.object(ctrl, "set_background_energy", side_effect=fail_after_update), pytest.raises(RuntimeError, match="publication fault"):
        v4.run_v4_sleep_consolidation(
            model, _MockSeqTok([card, clean, clean, clean]), ctrl, baseline,
            v4._v4_sleep_inputs([repo], phase="v1"), [], bg, anchors, sleep_epochs=1,
            sleep_rank=4, sleep_bsz=2, n_templates_active=1, ortho_bases=bases,
        )
    assert all(torch.equal(val, weights[k]) for k, val in model.state_dict().items())
    assert all(getattr(ctrl, k) is value for k, value in bindings.items())
    assert all(w._installed and w.mod.forward is f for w, f in zip(ctrl.wrappers, forwards))
    assert [m.training for m in model.modules()] == modes
