"""CPU regressions for the coding Sleep transaction and its measurement protocol."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import wonm_repo_sleep_v3_2 as run
from fast_wonm_kernel import SyntheticSwiGLULM, WONMConfig


CARD = "from demo_pkg.api import build\n# build(data)"
VALID = "from demo_pkg.api import build\ndef demo(data):\n    return build(data)"
REPO = dict(id="demo_pkg", api_question="api", train_prompt="one", train2_prompt="two")


class CharTok:
    eos_token = "~"
    eos_token_id = 1
    pad_token_id = 0
    padding_side = "right"

    def encode(self, text, **kwargs):
        return [1 if c == "~" else 2 + ord(c) % 60 for c in text]

    def __call__(self, text, **kwargs):
        if isinstance(text, str):
            return SimpleNamespace(input_ids=self.encode(text))
        class Batch(dict):
            def to(self, device):
                return self
        return Batch(input_ids=torch.tensor([self.encode(t) for t in text]))

    def decode(self, ids, **kwargs):
        return str(ids.tolist())


@pytest.fixture
def experiment(monkeypatch):
    torch.manual_seed(91)
    model = SyntheticSwiGLULM(vocab=64, d_model=8, d_ff=24, n_layers=2)
    ctrl = run.make_repo_scoped_wonm(model, WONMConfig(top_k=4, steps_per_example=2, alloc_policy="per_layer"))
    bg = torch.randint(2, 64, (2, 7))
    ctrl.calibrate_background([bg])
    base = run.snapshot_down_weights_cpu(ctrl.down_mods)
    ctrl.learn_repo_view("demo_pkg", bg[:1], bg[:1], prompt_start=0, prompt_end=3)
    assert len(ctrl._undo_ledger) and any(not torch.equal(m.weight, b) for m, b in zip(ctrl.down_mods, base))
    model.eval()
    model.model.layers[0].train()
    tok = CharTok()
    monkeypatch.setattr(run, "_make_atomic_qa_prompt", lambda tok, q: "a")
    monkeypatch.setattr(run, "_make_repo_code_prompt", lambda tok, q: "q")
    monkeypatch.setattr(run, "_make_teacher_schema_prompt", lambda *args, **kw: "teacher")

    def outputs(model, tok, prompts, max_new, bsz, *, sample_seed=None, token_counts, **kw):
        texts = []
        for prompt in prompts:
            if prompt == "teacher":
                raw = VALID.replace("def demo(", "def demox(") if sample_seed is None else VALID
            else:
                raw = CARD if prompt == "a" else "simple answer"
            token_counts.append(len(tok.encode(raw)) + 1)
            texts.append(raw)
        return texts

    monkeypatch.setattr(run, "_generate_code_texts", outputs)
    return SimpleNamespace(model=model, tok=tok, ctrl=ctrl, base=base, bg=bg)


def consolidate(e, **options):
    kw = dict(sleep_rank=2, sleep_epochs=1, lambda_kl=0.0, sleep_stop_loss=0.0,
              n_templates_active=1, n_templates_sibling=0, sleep_bsz=3, dream_candidates=3)
    kw.update(options)
    return run.run_code_sleep_consolidation(e.model, e.tok, e.ctrl, e.base, [REPO], [], e.bg, [], **kw)


@pytest.mark.parametrize("stage", ["candidate", "optimizer", "calibration", "publication", "no_steps", "no_change"])
def test_transaction_restores_entry_and_retries(experiment, monkeypatch, stage):
    e = experiment
    ctrl = e.ctrl
    # Signed zero is a bitwise difference invisible to abs(delta) and its norm.
    col = next(i for i in range(e.base[0].size(1)) if (0, i) not in ctrl._undo_ledger)
    e.base[0][0, col] = 0.
    with torch.no_grad():
        ctrl.down_mods[0].weight[0, col] = -0.
    p = next(e.model.parameters())
    p.requires_grad_(True)
    p.grad = torch.ones_like(p)
    orig_grad = p.grad
    state = {k: v.clone() for k, v in e.model.state_dict().items()}
    modes = {mod: mod.training for mod in e.model.modules()}
    bindings = [(w, w.mod.forward, w._installed) for w in ctrl.wrappers]
    keys = ("down_mods", "bg_e2", "med_bg", "hub_shield", "usage_count", "_undo_ledger", "repo_slots")
    refs = {k: getattr(ctrl, k) for k in keys}
    usage = ctrl.usage_count.clone()
    ledger = {k: v.clone() for k, v in ctrl._undo_ledger.items()}
    ownership = {k: set(v) for k, v in ctrl.repo_slots.items()}
    rng = torch.get_rng_state()
    with monkeypatch.context() as inject:
        kw = {}
        if stage == "candidate":
            original = run._generate_code_texts
            def bad_candidate(model, tok, prompts, *args, **kwargs):
                if "teacher" in prompts:
                    assert all(not w._installed for w in ctrl.wrappers)
                    raise RuntimeError("candidate fault")
                return original(model, tok, prompts, *args, **kwargs)
            inject.setattr(run, "_generate_code_texts", bad_candidate)
        elif stage == "optimizer":
            kw["_fault_inject_after_step"] = 1
        elif stage == "publication":
            original = ctrl.set_background_energy
            def bad_publish(new):
                original(new)
                raise RuntimeError("publication fault")
            inject.setattr(ctrl, "set_background_energy", bad_publish)
        elif stage == "calibration":
            def bad_calibration(*args, **kwargs):
                raise RuntimeError("calibration fault")
            inject.setattr(run, "measure_bg_energy", bad_calibration)
        elif stage == "no_steps":
            kw["sleep_epochs"] = 0
        else:
            inject.setattr(torch.optim.AdamW, "step", lambda *args: None)
        with pytest.raises(RuntimeError, match="fault|zero optimizer steps|all factors unchanged"):
            consolidate(e, **kw)
    assert dict(e.model.state_dict()).keys() == state.keys()
    for key, value in e.model.state_dict().items():
        assert torch.equal(value.view(torch.uint8), state[key].view(torch.uint8)), key
    assert all(w.mod.forward is forward and w._installed == installed for w, forward, installed in bindings)
    assert all(getattr(ctrl, k) is v for k, v in refs.items())
    assert all(mod.training == training for mod, training in modes.items())
    assert p.requires_grad and p.grad is orig_grad
    assert torch.equal(usage, ctrl.usage_count) and ctrl.repo_slots == ownership
    assert ledger.keys() == ctrl._undo_ledger.keys()
    assert all(torch.equal(v, ctrl._undo_ledger[k]) for k, v in ledger.items())
    assert torch.equal(rng, torch.get_rng_state())
    assert consolidate(e)["n_opt_steps"] > 0
    assert not ctrl.usage_count.any() and not ctrl.repo_slots and not ctrl._undo_ledger


def test_complete_target_retry_and_budget(experiment):
    e = experiment
    target = "```python\n" + VALID + "\n```"
    budget = len("q" + target + "~")
    event = consolidate(e, max_seq_len=budget)
    first, second = event["schema_dream_tasks"][0]["candidates"]
    assert first["ast_passed"] and first["rejection_reason"] == "complete_target_over_budget"
    assert first["prompt_tokens"] + first["original_supervised_tokens"] == budget + 1
    assert first["retained_supervised_tokens"] == 0
    assert second["accepted"] and second["retained_supervised_tokens"] == budget - 1
    assert first["seed"] is None and second["seed"] == run._candidate_seed(42, 1, "demo_pkg", 0, 1)
    _, labels, plen = run.build_boundary_safe_pair(e.tok, "q", target, budget)
    assert labels[0, plen:].tolist() == e.tok.encode(target) + [1]
    # Three direct recalls, two paraphrases, one admitted schema.
    b = event["phase_budget"]
    assert b["dream_rows_by_repo_per_epoch"] == {"demo_pkg": 6}
    assert (b["attempted_decodes"], b["recall_decodes"], b["schema_decodes"]) == (5, 3, 2)
    assert b["generated_tokens"] == sum(len(x) + 1 for x in (CARD, "simple answer", "simple answer",
                                                              first["raw_generation"], second["raw_generation"]))
    expected = 3 * (len(CARD) + 1) + 2 * (len("simple answer") + 1) + len(target) + 1
    assert b["supervised_token_exposures"] == b["supervised_tokens_per_epoch"] == expected
    assert b["optimizer_steps"] == 2 and b["elapsed_s"] > 0
    matched = consolidate(e, mode="nrem_sleep_code", nrem_target_dream_items=6, max_seq_len=budget)
    n = matched["phase_budget"]
    assert n["dream_rows_by_repo_per_epoch"] == b["dream_rows_by_repo_per_epoch"]
    assert n["optimizer_steps"] == b["optimizer_steps"] and n["attempted_decodes"] == 3
    assert n["supervised_token_exposures"] != expected


def test_wake_overflow_and_explicit_seed_only(experiment):
    tok = experiment.tok
    tok.eos_token = "alternative spelling"
    _, labels, plen = run.build_boundary_safe_pair(tok, "p", "x", max_seq_len=3)
    assert labels[0, plen:].tolist() == tok.encode("x") + [tok.eos_token_id]
    spec = dict(REPO, atomic_views=[("prompt", CARD)], train_gold=VALID, train2_gold=VALID)
    with pytest.raises(ValueError, match="complete_target_over_budget"):
        run._wake_views(experiment.tok, spec, 10)
    assert len(run._wake_views(experiment.tok, spec)) == 3
    with pytest.raises(ValueError, match="requires zero"):
        consolidate(experiment, seed_only=True)
    event = consolidate(experiment, sleep_epochs=0, seed_only=True)
    assert event["seed_only"] and event["n_opt_steps"] == event["phase_budget"]["supervised_token_exposures"] == 0


def test_root_reexport_qualified_and_unresolved():
    root = VALID.replace("demo_pkg.api", "demo_pkg")
    with_root = CARD + "\nfrom demo_pkg import build"
    assert run.verify_signature_consistency(root, "demo_pkg", with_root) == (True, "ok")
    assert not run.verify_signature_consistency(root, "demo_pkg", CARD)[0]
    qualified = VALID.replace("from demo_pkg.api import build", "import demo_pkg.api as api").replace(
        "return build(", "return api.build(")
    assert run.verify_signature_consistency(qualified, "demo_pkg", CARD) == (True, "ok")
    assert not run.verify_signature_consistency(qualified.replace("api.build", "api.ghost"), "demo_pkg", CARD)[0]
    assert run.verify_signature_consistency(VALID.replace("demo_pkg.api", ".api"), "demo_pkg", CARD)[1] == "relative_import"
    mixed = VALID.replace("return build(data)", "import math\n    math.sin(0)\n    client.missing()\n    return build(data)")
    coverage = {}
    assert run.verify_signature_consistency(mixed, "demo_pkg", CARD, coverage=coverage) == (True, "ok")
    assert coverage == dict(verified_repo_calls=1, unresolved_receiver_calls=1, coverage="partial")
    via_root_module = qualified.replace("import demo_pkg.api as api", "from demo_pkg import api")
    module_card = CARD + "\nfrom demo_pkg import api"
    assert run.verify_signature_consistency(via_root_module, "demo_pkg", module_card)[0]
    assert not run.verify_signature_consistency(via_root_module.replace("api.build", "api.ghost"),
                                                "demo_pkg", module_card)[0]


@pytest.mark.parametrize("defect", ["empty", "width", "nan", "zero_rank", "dependent", "missing_layer"])
def test_invalid_sketch_fails_before_training(experiment, monkeypatch, defect):
    import ortho_sleep_wonm
    e = experiment
    def sketch(width):
        basis, values = torch.eye(width)[:2], torch.tensor([2., 1.])
        return basis, values, basis, 10., 0.5
    groups = [[sketch(w) for _ in e.ctrl.down_mods] for w in (8, 24)]
    basis, values, *_ = groups[0][0]
    if defect == "missing_layer":
        groups[0].pop()
    else:
        if defect == "empty":
            basis, values = basis[:0], values[:0]
        elif defect == "width":
            basis = basis[:, :-1]
        elif defect == "nan":
            values[0] = torch.nan
        elif defect == "zero_rank":
            values.zero_()
        else:
            basis[1] = basis[0]
        groups[0][0] = (basis, values, basis, 10., 0.5)
    monkeypatch.setattr(ortho_sleep_wonm, "_collect_mlp_activation_svds", lambda *args, **kw: groups)
    with pytest.raises(ValueError):
        run._build_background_bases(e.model, e.bg)


def test_actual_ortho_calibration_and_wake_scale(experiment):
    e = experiment
    stats = []
    bases = run._build_background_bases(e.model, e.bg, rank=2, ridge=0.02, diagnostics=stats)
    assert len(stats) == 4
    for row in stats:
        assert row["domain"] in ("gate_up", "down") and 0 < row["captured_fraction"] <= 1
        assert row["input_width"] == (8 if row["domain"] == "gate_up" else 24)
        assert row["rank"] == 2 and row["ridge"] == 0.02 and row["captured_energy"] > 0
    assert consolidate(e, ortho_bases=bases)["ortho_sleep"]
    settings = run._wake_settings(e.ctrl)
    assert settings["effective_step_scale"] == e.ctrl.cfg.step_scale * e.ctrl.w_scale
    assert settings["effective_max_lr"] == e.ctrl.cfg.max_lr * e.ctrl.w_scale


def test_validation_kl_normalizes_the_fp16_teacher():
    torch.manual_seed(8)
    logits = torch.randn(2, 12, 33)
    cached = logits.log_softmax(-1).half()
    assert (cached.float().exp().sum(-1) - 1).abs().max() > 1e-5
    floor = run._validation_kl(cached, logits)
    assert 0 < floor.mean() < 1.e-6
    student = logits + 0.4 * torch.randn_like(logits)
    expected = torch.distributions.kl_divergence(torch.distributions.Categorical(logits=cached.double()),
                                                  torch.distributions.Categorical(logits=student.double()))
    torch.testing.assert_close(run._validation_kl(cached, student), expected, rtol=1e-12, atol=1e-14)
    torch.testing.assert_close(run._validation_kl(cached, cached.double()), torch.zeros_like(floor))
    masked = torch.tensor([[0., -torch.inf]])
    assert run._validation_kl(masked.half(), masked).item() == 0


def test_decode_counts_stop_at_eos_before_batch_padding(experiment, monkeypatch):
    # Use the actual decoder by undoing the fixture's generation replacement.
    monkeypatch.undo()
    e = experiment
    suffix = torch.tensor([[5, 1, 0], [4, 3, 2]])
    e.model.generate = lambda input_ids, **kw: torch.cat((input_ids, suffix), dim=1)
    stats = []
    run._generate_code_texts(e.model, e.tok, ["x", "y"], 3, 2, token_counts=stats)
    assert stats == [2, 3]


def test_atomic_file_replacement_and_distinct_defaults(tmp_path, monkeypatch):
    args = SimpleNamespace(out="", model="Qwen/Qwen3-4B", seed=42, workdir=tmp_path)
    path = run._result_path(args)
    assert path != run._result_path(args)
    args.out = str(tmp_path / "explicit.json")
    path = run._result_path(args)
    assert path == Path(args.out)
    run._save_results(path, {"stage": "v1_sleep_complete", "raw": "candidate"})
    initial = path.read_bytes()
    with pytest.raises(ValueError):
        run._save_results(path, {"bad": float("nan")})
    assert path.read_bytes() == initial
    with monkeypatch.context() as inject:
        def fail(src, dst):
            raise OSError("interrupted before rename")
        inject.setattr(run.os, "replace", fail)
        with pytest.raises(OSError):
            run._save_results(path, {"stage": "v2"})
    assert path.read_bytes() == initial and list(tmp_path.iterdir()) == [path]
    run._save_results(path, {"stage": "complete"})
    assert json.loads(path.read_text()) == {"stage": "complete"}


def test_two_phase_runner_checkpoints_and_metric_denominators(experiment, monkeypatch, tmp_path):
    """Run the benchmark orchestration offline with one synthetic migration."""
    e = experiment
    e.ctrl.remove_wrappers()
    class BenchmarkTok(CharTok):
        def __call__(self, text, return_tensors=None, **kwargs):
            if isinstance(text, str) and return_tensors == "pt":
                return SimpleNamespace(input_ids=torch.tensor([self.encode(text)]))
            return super().__call__(text, **kwargs)

    tok = BenchmarkTok()
    tokenizer_factory = SimpleNamespace(from_pretrained=lambda _: tok)
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=tokenizer_factory))
    def load(name, *args, **kwargs):
        return [{"text": "background " * 1000}] if "wikitext" in name else []
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=load))
    monkeypatch.setattr(run, "_load_causal_lm", lambda *args, **kw: e.model)
    monkeypatch.setattr(e.model, "gradient_checkpointing_enable", lambda **kw: None, raising=False)
    monkeypatch.setattr(e.model, "gradient_checkpointing_disable", lambda: None, raising=False)
    repo = dict(REPO, atomic_views=[("a", CARD)], train_gold=VALID, train2_gold=VALID,
                eval_prompt="held out", eval_pytest="hidden", train_pytest="seen", train2_pytest="seen",
                files={}, required_imports=[], required_symbols=[], stale_v1_symbols=[])
    monkeypatch.setattr(run, "REPOS_V1", [repo])
    monkeypatch.setattr(run, "MIGRATIONS_V2", [dict(repo)])
    monkeypatch.setattr(run, "GENERIC_SCHEMA_TEMPLATES", ["Using {repo}"])
    monkeypatch.setattr(run, "run_repo_pytest_isolated", lambda *args: (False, "fixture"))
    def generate(model, tok, prompts, max_new, bsz, token_counts=None, **kw):
        texts = [CARD if p == "a" else VALID for p in prompts]
        if token_counts is not None:
            token_counts.extend(len(t) + 1 for t in texts)
        return texts
    monkeypatch.setattr(run, "_generate_code_texts", generate)
    path = tmp_path / "phases.json"
    snapshots = []
    save = run._save_results
    def capture(dest, archive):
        save(dest, archive)
        snapshots.append(json.loads(dest.read_text()))
    monkeypatch.setattr(run, "_save_results", capture)
    args = SimpleNamespace(model="synthetic", workdir=tmp_path, out=str(path), n_humaneval=0,
                           methods="schema_sleep_code,nrem_sleep_code", view_k=2, wonm_steps=1,
                           wonm_scale=0.3, wonm_max_lr=0.5, stop_loss=0.0, sleep_rank=2,
                           sleep_epochs=1, dream_candidates=3, ortho_sleep=True, sleep_bsz=3,
                           sleep_lr=0.01, lambda_kl=0., sleep_targets="mlp", seed_only=False,
                           max_api_tokens=64, max_dream_tokens=64, max_train_tokens=256, seed=42)
    assert run.run_gpu_benchmark(args) == 0
    phases = ["v1_wake_complete", "v1_sleep_complete", "v1_evaluated", "v2_wake_complete", "v2_sleep_complete"]
    assert [s["in_progress"]["stage"] for s in snapshots if "in_progress" in s] == phases * 2
    first_sleep = snapshots[2]["in_progress"]["sleep_events"][0]
    assert first_sleep["schema_dream_tasks"][0]["candidates"][0]["raw_generation"] == VALID
    final = snapshots[-1]
    assert "in_progress" not in final and len(final["runs"]) == 2
    assert len(final["config"]["ortho_calibration"]) == 4
    assert final["wt_kl_unedited_floor"] == final["base"]["wt_kl_unrounded"] > 0
    for arm in final["runs"]:
        assert set(arm["wake_settings"]) == {"v1", "v2"}
        for phase in ("phase1_v1", "phase2_v2"):
            ev = arm[phase]
            assert (ev["wt_kl_blocks"], ev["wt_ppl_blocks"]) == (12, 32)
            assert (ev["wt_kl_tokens"], ev["wt_ppl_tokens"]) == (1524, 4064)
    for s, n in zip(*(arm["sleep_events"] for arm in final["runs"]), strict=True):
        assert s["n_opt_steps"] == n["n_opt_steps"] and s["total_dream_items"] == n["total_dream_items"]
        assert s["phase_budget"]["attempted_decodes"] > n["phase_budget"]["attempted_decodes"]
