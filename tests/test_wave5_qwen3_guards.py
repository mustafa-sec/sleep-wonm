"""CPU regressions for Wave 5 generation, isolation, commits and archive replay."""
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mechanistic_weight_audit as mech
import ortho_sleep_wonm as ortho
import rem_sleep_2hop as rem
import rem_sleep_3hop as depth
import rem_sleep_natural_multihop as natural
import zerobuf_sleep_wonm as zero


class StopTokenizer:
    eos_token_id = 151645
    pad_token_id = 151643
    padding_side = "right"

    def encode(self, prompt, **kwargs):
        return [10] if prompt == "short" else [8, 11]

    def __call__(self, prompts, **kwargs):
        seq = [self.encode(p) for p in prompts]
        width = max(map(len, seq))
        return {"input_ids": torch.tensor([[self.pad_token_id] * (width - len(x)) + x for x in seq]),
                "attention_mask": torch.tensor([[0] * (width - len(x)) + [1] * len(x) for x in seq])}

    def decode(self, ids, **kwargs):
        return "".join({20: "blue", 21: "red", 22: " green", 23: "\n", 24: "junk"}.get(i, "")
                       for i in ids)


class StopModel(torch.nn.Module):
    generation_config = SimpleNamespace(eos_token_id=[151645, 151643])

    def __init__(self, alternate):
        super().__init__()
        self.stub = torch.nn.Parameter(torch.zeros(()))
        self.alternate = alternate

    def forward(self, input_ids, **kwargs):
        # Next-token distribution is independent of padding and absolute position.
        logits = torch.zeros(*input_ids.shape, 151646)
        for last, token in {10: 20, 20: self.alternate, 11: 21, 21: 22, 22: 151645}.items():
            logits[..., token] += (input_ids == last) * (15 if token < 100 else 35)
        return SimpleNamespace(logits=logits)


@pytest.mark.parametrize("alternate,reason", [(151643, "eos"), (151645, "eos"), (23, "newline")])
@pytest.mark.parametrize("decoder", [rem.generate_with_confidence, depth.generate_with_confidence])
def test_batched_stops_exclude_terminator(decoder, alternate, reason):
    model, tok = StopModel(alternate), StopTokenizer()
    prompts = ["short", "long"]
    outputs = decoder(model, tok, prompts, max_new_tokens=4, bsz=2)
    individual = [decoder(model, tok, [p], max_new_tokens=4, bsz=1)[0] for p in prompts]
    assert [o["text"] for o in outputs] == ["blue", "red green"]
    for batched, single in zip(outputs, individual, strict=True):
        # The parallel FP32 entropy sum over 151646 tokens can differ by two
        # ULPs at this fixture's entropy. All other fields must match exactly.
        assert batched == {**single, "mean_entropy": pytest.approx(
            single["mean_entropy"], rel=0.0, abs=torch.finfo(torch.float32).eps)}
    assert outputs[0]["stop_reason"] == reason and outputs[0]["raw_suffix_ids"] == [20, alternate]
    assert outputs[1]["raw_suffix_ids"] == [21, 22, 151645]
    assert outputs[0]["mean_logp"] == pytest.approx(outputs[1]["mean_logp"], abs=1e-6)
    assert tok.padding_side == "right"
    assert rem.decoded_suffix(tok, [20, 151643, 24, 151645], rem.generation_stop_ids(model, tok)) == {
        "raw_generation": "blue", "raw_suffix_ids": [20, 151643], "stop_reason": "eos"}


@pytest.mark.parametrize("text,expected", [
    ("<think>Answer: red</think> Answer: blue", "blue"),
    ("<think>Answer: blue</think>", ""), ("<think>Answer: blue", ""),
    ("</think>Answer: blue", ""), ("<think >hidden</think> Answer: blue", ""),
    ("<think><think>x</think></think> Answer: blue", ""),
    ("Answer: blue\nActually red", "blue\nActually red"),
    ("Answer: red\nAnswer: blue", "red\nAnswer: blue"),
])
def test_cot_whole_answer_and_tag_structure(text, expected):
    for extract in [rem.extract_final_cot_answer, natural.extract_strict_cot_answer]:
        assert extract(text) == expected


def confidence(text):
    return dict(text=text, first_margin=8., min_margin=8., mean_logp=-.01, mean_entropy=.01)


@pytest.mark.parametrize("tag", ["<think>", "</think>", "<think>red</think>"])
def test_direct_targets_reject_thinking_tags(tag):
    for first, second in [(tag, "blue"), ("bridge", tag)]:
        assert not rem.is_confident_rem_chain(confidence(first), confidence(second))
        assert natural._chain_rejection_reason(confidence(first), confidence(second)) == "thinking_tag"


def test_qwen_prompt_fails_closed_on_fallback():
    tok = SimpleNamespace(chat_template=None)
    with pytest.raises(ValueError, match="non-thinking"):
        rem.check_answer_prefix("Qwen/Qwen3-4B", tok)
    tok.chat_template = "test"
    tok.apply_chat_template = lambda msgs, **kw: "<think>\n</think>\n" if not kw["enable_thinking"] else "open"
    rem.check_answer_prefix("Qwen/Qwen3-4B", tok)


def test_duplicate_effective_arm_table():
    names = ["sleep_zerobuf_contrastive", "sleep_ortho_zerobuf_contrastive"]
    with pytest.raises(ValueError, match="Duplicate effective"):
        zero.resolve_arms(names, .30, 0, 1.3, True)
    rows = zero.resolve_arms(names, .30, 0, 1.3, False)
    assert list(rows) == names and [x["ortho"] for x in rows.values()] == [False, True]
    assert rows[names[0]] == dict(family="free", alpha_q=.3, q_wake_steps=0, gamma=1.3, ortho=False)


def test_native_bf16_column_swap():
    linear = torch.nn.Linear(8, 4, bias=False, dtype=torch.bfloat16)
    index = torch.tensor([0, 3, 6])
    x = torch.randn(3, 8).bfloat16()
    start = linear.weight.detach().clone()
    wake = start.clone()
    wake[:, index] += .125
    toggle = zero.NativeColumnToggle([linear], {0: (index, start[:, index], wake[:, index])})
    for flag in [True, False, True]:
        toggle.enabled = flag
        expected = wake if flag else start
        assert torch.equal(linear.weight, expected)
        assert torch.equal(linear(x), torch.nn.functional.linear(x, expected))
    toggle.remove()
    assert torch.equal(linear.weight, start)


@pytest.fixture
def tiny():
    torch.manual_seed(42)
    model, tok = ortho._build_tiny_verify_model_and_tok(d=8, d_ff=12, n_layers=3, dtype=torch.float32)
    model.eval()
    wt = torch.randint(2, 92, (2, 8))
    return model, tok, wt, rem.measure_bg_energy(model, wt)


def bindings(model):
    return {k: id(v) for k, v in model.named_modules()}


def check_restored(model, state, native):
    assert bindings(model) == native
    assert state.keys() == model.state_dict().keys()
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in state.items())


def train_wake(ctrl, tok):
    for i in range(2):
        item = f"Where is City{i}?"
        ids, labels, _ = rem.encode_qa_pair(tok, item, "Blue", ctrl.device)
        ctrl.learn_example(ids, labels, 0, rem.make_qa_prompt(tok, item))


def test_twohop_failed_second_step_never_merges(tiny, monkeypatch):
    model, tok, wt, bg = tiny
    ctrl = rem.REMSleepWONMController(model, rem.SleepWONMConfig(top_k=4, steps_per_example=1,
                                      sleep_rank=2, sleep_epochs=2, sleep_bsz=1))
    ctrl.set_background_energy(bg)
    train_wake(ctrl, tok)
    state, native = rem.snapshot_state(model), bindings(model)
    usage = ctrl.usage_count.clone()
    step = torch.optim.AdamW.step
    calls = []
    def fail(opt, *args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("second optimizer step")
        return step(opt, *args, **kwargs)
    monkeypatch.setattr(torch.optim.AdamW, "step", fail)
    monkeypatch.setattr(rem._LowRankLinearAdapter, "merge_into_base",
                        lambda *_: pytest.fail("merged after failed optimizer"))
    with pytest.raises(RuntimeError, match="second optimizer"):
        ctrl.sleep_rem_svd_kl(tok, wt, [], enable_rem=False)
    check_restored(model, state, native)
    assert len(calls) == 2 and not ctrl.sleep_events and torch.equal(ctrl.usage_count, usage)


def test_natural_middle_merge_rollback(tiny, monkeypatch):
    model, tok, wt, _ = tiny
    state, native = rem.snapshot_state(model), bindings(model)
    merge = natural._LowRankLinearAdapter.merge_into_base
    calls = []
    def fail(ad):
        base = merge(ad)
        calls.append(1)
        if len(calls) == 5:
            raise RuntimeError("middle merge")
        return base
    monkeypatch.setattr(natural._LowRankLinearAdapter, "merge_into_base", fail)
    with pytest.raises(RuntimeError, match="middle merge"):
        natural.run_lora_mb8_arm(model, tok, [{"q": "where?", "a": "here"}], [], {}, [], [],
                                 wt, [], 0., rank=2, epochs_per_cycle=1, entry_snapshot=state)
    assert len(calls) == 5
    check_restored(model, state, native)


def test_dense_svd_fault_at_fourth_native_merge(tiny, monkeypatch):
    model, tok, wt, energy = tiny
    learn = mech.learn_edges
    entry = {}
    def wake_and_capture(*args):
        learn(*args)
        entry.update(state=rem.snapshot_state(model), native=bindings(model))
    monkeypatch.setattr(mech, "learn_edges", wake_and_capture)
    dense = mech.dense_geometry
    calls = []
    def fail(*args):
        calls.append(1)
        if len(calls) == 4:
            raise RuntimeError("dense measurement")
        return dense(*args)
    monkeypatch.setattr(mech, "dense_geometry", fail)
    with pytest.raises(RuntimeError, match="dense measurement"):
        mech.run_weights(model, tok, wt, energy, [{"q": "where?", "a": "here"}],
                         SimpleNamespace(epochs=1, sleep_lr=.001, lambda_null=.01,
                                         bg_rank=2, seed=42, dense_spectrum=True))
    assert len(calls) == 4
    check_restored(model, entry["state"], entry["native"])


def test_recursive_labels_and_eligible_denominator(tiny):
    model, _, _, _ = tiny
    ctrl = depth.RecursiveREMSleepWONMController(model, rem.SleepWONMConfig())
    ds = depth.build_rem_3hop_dataset()
    chains = ds["chains"] = ds["chains"][:3]
    accepted, decisions = ctrl._freeze_routes(
        [(c["q_ab"], c["org"]) for c in chains], [confidence(c["pact"]) for c in chains],
        [confidence(c["curr"]) for c in chains], ("c_hat", "d_hat"), {})
    from copy import deepcopy
    frozen = deepcopy(accepted)
    held = {chains[2]["q_ab"]}
    stats = ctrl.score_rem3(decisions, ds, held)
    assert stats["joint_exact_eligible_recall"] == 1 and stats["n_eligible_linked"] == 2
    missing = {**decisions, "rows": decisions["rows"][1:]}
    assert ctrl.score_rem3(missing, ds, held)["joint_exact_eligible_recall"] == .5
    permuted = deepcopy(ds)
    permuted["chains"][0]["aliases_cd"] = ["wrong"]
    assert ctrl.score_rem3(decisions, permuted, held)["joint_exact_eligible_recall"] == .5
    assert ctrl.score_rem3(decisions, None, held)["joint_exact_eligible_recall"] is None
    assert accepted == frozen and not ctrl._rem2_accepted_origins


@pytest.mark.parametrize("fault", ["serialize", "replace"])
def test_atomic_json_failure_keeps_previous_archive(tmp_path, monkeypatch, fault):
    path = tmp_path / "archive.json"
    rem.atomic_json_dump(path, {"phase": 1})
    if fault == "replace":
        def fail(*args):
            raise OSError("replace")
        monkeypatch.setattr(rem.os, "replace", fail)
    with pytest.raises((ValueError, OSError)):
        rem.atomic_json_dump(path, {"phase": 2 if fault == "replace" else float("nan")})
    assert json.loads(path.read_text()) == {"phase": 1}
    assert list(tmp_path.iterdir()) == [path]
    assert zero.atomic_json_dump is natural.atomic_json_dump is depth.atomic_json_dump is rem.atomic_json_dump


def owns_text(obj, needle, seen=None):
    seen = set() if seen is None else seen
    if isinstance(obj, str):
        return needle in obj
    if id(obj) in seen or isinstance(obj, torch.Tensor):
        return False
    seen.add(id(obj))
    if isinstance(obj, dict):
        values = (*obj.keys(), *obj.values())
    elif isinstance(obj, (list, tuple, set)):
        values = obj
    elif hasattr(obj, "__dict__") and not isinstance(obj, type):
        values = vars(obj).values()
    else:
        return False
    return any(owns_text(value, needle, seen) for value in values)


def test_two_sleep_controller_sentinel_and_external_archive(tiny, monkeypatch):
    model, tok, wt, bg = tiny
    instances = []
    class Observed(zero.ZeroBufSleepWONMController):
        def __init__(self, *args):
            super().__init__(*args)
            instances.append(self)
    monkeypatch.setattr(zero, "ZeroBufSleepWONMController", Observed)
    sentinel = "ORIGIN-SENTINEL"
    stream = [dict(q=f"{sentinel} {i}?", a="blue", aliases=["blue"]) for i in range(3)]
    # Deterministic generated payload makes the external nearest-question join nonempty.
    monkeypatch.setattr(zero, "dream_questions_contrastive",
                        lambda *a, **kw: (["Generated?"], {"n_requested": 1, "n_unique_questions": 1}))
    monkeypatch.setattr(zero, "recall_and_score_wake_surprise", lambda *a, **kw: [
        dict(q="Generated?", a="X", full_ids=[3, 4, 5], p_len=2, stop_idx=3,
             surprise=1., mean_logp_wake=-.01, mean_logp_base=-1.01)])
    cfg = zero.ZeroBufSleepConfig(mode="sleep_zerobuf_contrastive", top_k=3, steps_per_example=1,
                                  sleep_rank=2, sleep_epochs=1, lambda_kl=0., min_surprise=0.)
    traj = zero.run_zerobuf_trajectory(model, tok, stream, [], [], bg, wt, wt, [], [], 1., cfg, 1, [])
    assert len(instances[0].sleep_events) == len(traj["sleep_events"]) == 2
    assert not owns_text(instances[0], sentinel)
    for i, event in enumerate(traj["sleep_events"]):
        assert event["recovery_telemetry"]["top5_examples"][0]["closest_true_q"] == stream[i]["q"]
        assert "recovery_telemetry" not in instances[0].sleep_events[i]


def basis(width):
    direction = torch.eye(width)[:2]
    return ortho.build_layer_null_basis_from_domains(
        (direction, torch.ones(2), direction, 2., 1.), None, width, 2, 4, .01)


@pytest.mark.parametrize("ridge", [float("nan"), float("inf"), -float("inf"), -0.01])
@pytest.mark.parametrize("rank", [0, 2])
def test_ortho_basis_rejects_invalid_ridge_at_construction(ridge, rank):
    rows = torch.eye(4)[:rank]
    sketch = (rows, torch.ones(rank), rows, float(rank), 1.0)
    with pytest.raises(ValueError, match="lambda_null"):
        ortho.build_layer_null_basis_from_domains(sketch, None, 4, 2, 4, ridge)


@pytest.mark.parametrize("spectrum", [[], [0.0], [2.0, 1e-30, 0.0]])
def test_zero_ridge_projects_exactly_on_observed_support(spectrum):
    values = torch.tensor(spectrum, dtype=torch.float32)
    rows = torch.eye(4)[:len(values)]
    sketch = (rows, values, rows * values[:, None], float(values.square().sum()), 1.0)
    b = ortho.build_layer_null_basis_from_domains(sketch, None, 4, len(values), 4, 0.0)
    expected = torch.tensor([int(s > 0) for s in spectrum], dtype=values.dtype)
    assert torch.equal(b.w_prot, expected)
    projection = torch.eye(4) - b.V_prot.T @ (b.w_prot[:, None] * b.V_prot)
    assert torch.equal(projection @ projection, projection)
    assert torch.equal(projection.diag(), torch.cat((1 - expected, torch.ones(4 - len(values)))))


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1.0])
def test_zero_ridge_rejects_invalid_spectrum(bad):
    b = basis(4)
    b.lambda_null = 0.0
    with pytest.raises(ValueError, match="Singular values"):
        b._compute_ridge_weights(torch.tensor([bad]))


@pytest.mark.parametrize("ridge", [1e-100, 0.25, 1e100])
def test_ortho_ridge_filter_at_zero_and_positive_singular_values(ridge):
    b = basis(4)
    b.lambda_null = ridge
    b.med_s2_bg = 4.0
    s = torch.tensor([0.0, 1.0, 2.0])
    expected = [x / (x + 4.0 * ridge) for x in (0.0, 1.0, 4.0)]
    assert torch.equal(b._compute_ridge_weights(s), torch.tensor(expected, dtype=s.dtype))


@pytest.mark.parametrize("use_ortho,auto_scale,rms,scaled", [
    (True, False, True, False), (True, True, True, True),
    (True, True, False, False), (False, True, True, False),
])
def test_zerobuf_sleep_event_matches_actual_adamw_step(tiny, monkeypatch, use_ortho, auto_scale, rms, scaled):
    model, tok, wt, bg = tiny
    cfg = zero.ZeroBufSleepConfig(use_ortho_sleep=use_ortho, auto_scale_sleep_lr=auto_scale,
                                  scale_by_weight_rms=rms, n_dreams=0, sleep_rank=2,
                                  sleep_epochs=1, sleep_lr=0.000200012345, lambda_kl=1.0)
    ctrl = zero.ZeroBufSleepWONMController(model, cfg)
    ctrl.set_background_energy(bg)
    ctrl.w_scale = 2.9
    if use_ortho:
        ctrl.set_null_bases([basis(8) for _ in ctrl.layers], [basis(12) for _ in ctrl.layers])
    observed = []
    original_step = torch.optim.AdamW.step

    def record_step(optimizer, *args, **kwargs):
        observed.extend(group["lr"] for group in optimizer.param_groups)
        return original_step(optimizer, *args, **kwargs)

    monkeypatch.setattr(torch.optim.AdamW, "step", record_step)
    anchors = rem.cache_topk_anchor_logprobs(model, wt[:1], 4)
    event, _ = ctrl.sleep_zerobuf_contrastive(tok, zero.inspect_qa_template_spans(tok), wt, anchors)
    expected = cfg.sleep_lr * math.sqrt(2.9) if scaled else cfg.sleep_lr
    assert event["n_opt_steps"] == 1
    assert observed == [expected]
    assert ctrl.eff_sleep_lr == event["eff_sleep_lr"] == ctrl.sleep_events[-1]["eff_sleep_lr"] == expected


@pytest.mark.parametrize("bad", ["width", "spectrum", "zero", "empty_projection", "count"])
def test_zero_basis_refused_before_install(tiny, bad):
    model, _, _, _ = tiny
    ctrl = zero.ZeroBufSleepWONMController(model, zero.ZeroBufSleepConfig())
    inputs, down = [basis(8) for _ in ctrl.layers], [basis(12) for _ in ctrl.layers]
    ctrl.set_null_bases(inputs, down)
    initial = ctrl.bases_dn
    if bad == "width":
        down[-1] = basis(11)
    elif bad == "spectrum":
        down[-1].S_prot[0] = float("nan")
    elif bad == "zero":
        down[-1].S_bg.zero_()
    elif bad == "empty_projection":
        down[-1].V_prot.zero_()
    else:
        inputs.pop()
    with pytest.raises(ValueError):
        ctrl.set_null_bases(inputs, down)
    assert ctrl.bases_dn is initial


@pytest.mark.parametrize("runner", ["zero", "depth"])
def test_publication_fault_restores_post_wake_and_parent_ledger(tiny, monkeypatch, runner):
    model, tok, wt, bg = tiny
    if runner == "zero":
        cfg = zero.ZeroBufSleepConfig(mode="sleep_ortho_zerobuf_contrastive", top_k=3, sleep_rank=2,
                                      steps_per_example=1, sleep_epochs=1, n_dreams=0, lambda_kl=1.)
        ctrl = zero.ZeroBufSleepWONMController(model, cfg)
        ctrl.set_null_bases([basis(8) for _ in ctrl.layers], [basis(12) for _ in ctrl.layers])
        old_bases = ctrl.bases_dn
    else:
        cfg = rem.SleepWONMConfig(top_k=3, sleep_rank=2, sleep_epochs=1, steps_per_example=1)
        ctrl = depth.RecursiveREMSleepWONMController(model, cfg)
    ctrl.set_background_energy(bg)
    span = zero.inspect_qa_template_spans(tok)
    if runner == "zero":
        for idx in range(2):
            ids, labels, q_labels, start, _, _ = zero.encode_qa_pair_dual(tok, f"City {idx}?", "Blue",
                                                                         span, ctrl.device)
            ctrl.learn_example_dual(ids, labels, q_labels, start)
    else:
        train_wake(ctrl, tok)
        ctrl.record_unlabeled_question(1, "In which city is X headquartered?")
        monkeypatch.setattr(depth, "generate_with_confidence", lambda m, t, prompts, **kw:
                            [confidence("Pact" if "sovereign" in p else "Blue") for p in prompts])
        ctrl._rem2_accepted_origins = {"previous"}
        ctrl.probe_batch = 1
    entry = rem.snapshot_state(model)
    native = bindings(model)
    usage = ctrl.usage_count.clone()
    old_bg, old_shield = ctrl.bg_e2.clone(), ctrl.hub_shield.clone()
    def fail(values):
        ctrl.hub_shield.logical_not_()
        ctrl.bg_e2.add_(1)
        ctrl.usage_count.zero_()
        raise RuntimeError("publication fault")
    monkeypatch.setattr(ctrl, "set_background_energy", fail)
    anchors = rem.cache_topk_anchor_logprobs(model, wt, 4)
    with pytest.raises(RuntimeError, match="publication fault"):
        if runner == "zero":
            ctrl.sleep_zerobuf_contrastive(tok, span, wt, anchors)
        else:
            ctrl.sleep_recursive_rem_svd_kl(tok, wt, anchors, rem_stage="rem2_abc", enable_rem=True)
    check_restored(model, entry, native)
    assert torch.equal(usage, ctrl.usage_count) and torch.equal(old_shield, ctrl.hub_shield)
    assert torch.equal(old_bg, ctrl.bg_e2) and not ctrl.sleep_events
    if runner == "zero":
        assert ctrl.bases_dn is old_bases
    else:
        assert ctrl._rem2_accepted_origins == {"previous"}


def test_prompt_only_allocation_invariant_to_answer(tiny):
    model, tok, _, bg = tiny
    cfg = rem.SleepWONMConfig(top_k=4, steps_per_example=1)
    state = rem.snapshot_state(model)
    energy = []
    for answer in ["blue", "a totally different answer"]:
        rem.restore_state(model, state)
        ctrl = depth.RecursiveREMSleepWONMController(model, cfg)
        ctrl.set_background_energy(bg)
        ids, labels, _ = rem.encode_qa_pair(tok, "Where?", answer, ctrl.device)
        ctrl.learn_example(ids, labels, 0)
        energy.append((ctrl.stream_e2_sum.clone(), ctrl.usage_count.clone()))
    assert all(torch.allclose(a, b, atol=1e-7) for a, b in zip(*energy, strict=True))


def test_recursive_all_origins_and_forms(tiny, monkeypatch):
    model, tok, wt, _ = tiny
    ds = depth.build_rem_3hop_dataset()
    ds.update({k: [] for k in ("c1_distractors", "c2_distractors", "c3_distractors")})
    alias_lists = ["aliases_ab", "aliases_bc", "aliases_cd", "aliases_ac", "aliases_ac",
                   "aliases_ad", "aliases_ad", "aliases_ad"]
    calls = []
    def generate(model, tok, prompts, limit, bsz):
        key = alias_lists[len(calls)]
        cot = len(calls) == 7
        calls.append(limit)
        return [dict(raw_generation=("Answer: " if cot else "") + c[key][0],
                     raw_suffix_ids=[i, 151645], stop_reason="eos") for i, c in enumerate(ds["chains"])]
    monkeypatch.setattr(depth, "decode_answer_rows", generate)
    held = {c["q_ab"] for c in ds["chains"][:10]}
    report = depth.eval_rem_3hop(model, tok, ds, [], wt, [], heldout_questions=held)
    rows = report["raw_generations"]
    assert len(rows) == len({r["q1"] for r in rows}) == 30
    assert sum(r["heldout"] for r in rows) == 10
    for i, row in enumerate(rows):
        for form in ("ab", "bc", "cd", "ac_direct", "ac_paraphrase", "ad_direct", "ad_paraphrase", "ad_cot"):
            assert row[form]["exact_match"] and row[form]["raw_suffix_ids"] == [i, 151645]
    assert report["em_by_rem_split"]["rem_consolidated_20"]["ad_cot_strict_em"] == 100


def test_public_config_and_distinct_threshold_outputs(monkeypatch):
    from collections import defaultdict
    fields = defaultdict(lambda: 1, model="/private/checkpoints/model", workdir="/private/work",
                         out="/private/arch.json", arms="rem_sleep_wonm")
    class Args:
        def __getattr__(self, key):
            return fields[key]
    config = natural.public_run_config(Args())
    assert config["model"] == "model" and config["probe_batch"] == 1
    assert "private" not in json.dumps(config) and not {"workdir", "out"} & config.keys()
    path = Path("audit.json")
    assert rem.threshold_output(path, (1., 2.), (1., 2.)) == path
    assert rem.threshold_output(path, (1., 3.), (1., 2.)) != path


@pytest.mark.parametrize("bad", ["loss", "gradient"])
def test_lora_nonfinite_aborts_before_merge(tiny, monkeypatch, bad):
    model, tok, _, _ = tiny
    calls = []
    class Adapter(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.factor = torch.nn.Parameter(torch.ones(()))
        def forward(self, **kwargs):
            if bad == "gradient":
                self.factor.register_hook(lambda g: g * float("nan"))
            loss = self.factor * (float("nan") if bad == "loss" else 1.)
            return SimpleNamespace(loss=loss)
        def merge_and_unload(self, **kwargs):
            pytest.fail("Nonfinite update merged")
        def unload(self):
            calls.append("unload")
    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(
        LoraConfig=lambda **kw: kw, get_peft_model=lambda *args: Adapter()))
    steps = []
    with pytest.raises((FloatingPointError, RuntimeError), match="(?i)non.?finite"):
        rem.run_lora_cycle(model, tok, [dict(q="where?", a="blue")], epochs=1, completed_steps=steps)
    assert calls == ["unload"] and not steps


def test_duplicate_cli_rejected_before_model_loading(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", ["zerobuf", "--workdir", str(tmp_path), "--ortho-sleep",
                                      "--alpha-q", "0.30", "--gamma", "1.3", "--q-wake-steps", "0"])
    monkeypatch.setattr(zero, "load_causal_lm", lambda *_a, **_kw: pytest.fail("loaded weights"))
    with pytest.raises(ValueError, match="Duplicate effective arms"):
        zero.main()
    assert not (tmp_path / "results").exists()


@pytest.mark.parametrize("module,controller,method,count", [
    (rem, rem.REMSleepWONMController, "sleep_rem_svd_kl", "n_nrem_dreams"),
    (depth, depth.RecursiveREMSleepWONMController, "sleep_recursive_rem_svd_kl", "n_nrem_generated"),
    (natural, natural.NaturalMultiSchemaREMController, "sleep_natural_rem_svd_kl", "n_nrem_base"),
])
def test_nrem_rejects_thinking_before_first_line_cleanup(tiny, monkeypatch, module, controller, method, count):
    model, tok, wt, bg = tiny
    ctrl = controller(model, rem.SleepWONMConfig(top_k=3, sleep_rank=2, sleep_epochs=1, steps_per_example=1))
    ctrl.set_background_energy(bg)
    train_wake(ctrl, tok)
    monkeypatch.setattr(module, "batched_generate", lambda *args, **kw: ["blue\n<think>reason", "green"])
    event = getattr(ctrl, method)(tok, wt, [], enable_rem=False)
    assert event[count] == 1 and event["n_opt_steps"] == 1


@pytest.mark.parametrize("module,controller,method,discover,extra", [
    (depth, depth.RecursiveREMSleepWONMController, "sleep_recursive_rem_svd_kl", "discover_rem3_bridges_blind",
     {"rem_stage": "rem3_acd"}),
    (natural, natural.NaturalMultiSchemaREMController, "sleep_natural_rem_svd_kl",
     "discover_multischema_rem_bridges_blind", {}),
])
def test_probe_batch_reaches_discovery_and_early_fault_restores_mode(
        tiny, monkeypatch, module, controller, method, discover, extra):
    model, tok, wt, _ = tiny
    ctrl = controller(model, rem.SleepWONMConfig())
    ctrl.probe_batch = 7
    model.train()
    model.model.layers[0].eval()
    before = [m.training for m in model.modules()]
    def fail(tok, **kwargs):
        assert kwargs["bsz"] == 7
        model.eval()
        raise RuntimeError("probe failure")
    monkeypatch.setattr(ctrl, discover, fail)
    with pytest.raises(RuntimeError, match="probe failure"):
        getattr(ctrl, method)(tok, wt, [], enable_rem=True, **extra)
    assert [m.training for m in model.modules()] == before


def test_mechanistic_readout_fault_restores_branch_entry(tiny, monkeypatch):
    model, tok, wt, bg = tiny
    ds = rem.build_rem_benchmark_dataset()
    entry, reads = {}, []
    monkeypatch.setattr(mech.rem, "wake_schedule", lambda *args: ([], []))
    monkeypatch.setattr(mech, "probes_for", lambda *args: [])
    def sleep(ctrl, *args, **kw):
        with torch.no_grad():
            next(model.parameters()).add_(.5)
        return {}
    monkeypatch.setattr(rem.REMSleepWONMController, "sleep_rem_svd_kl", sleep)
    def read(*args):
        reads.append(1)
        if len(reads) == 1:
            entry.update(weights=rem.snapshot_state(model), native=bindings(model))
            return []
        assert not torch.equal(next(model.parameters()), next(iter(entry["weights"].values())))
        raise RuntimeError("layer readout")
    monkeypatch.setattr(mech, "read_stage", read)
    with pytest.raises(RuntimeError, match="layer readout"):
        mech.run_rem(model, tok, wt, bg, ds, SimpleNamespace(epochs=1, sleep_lr=.001, seed=42))
    check_restored(model, entry["weights"], entry["native"])


def test_tokenizer_cannot_hide_thinking_or_drop_model_only_stop():
    class Tokenizer(StopTokenizer):
        def decode(self, ids, skip_special_tokens=True):
            return ("blue" if skip_special_tokens else "<think>Answer: blue") if ids else ""
    tok = Tokenizer()
    model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=[151645, 99]))
    stops = rem.generation_stop_ids(model, tok)
    assert {151645, 151643, 99} <= stops
    raw = rem.decoded_suffix(tok, [20, 99, 24], stops)
    assert raw["raw_suffix_ids"] == [20, 99]
    assert rem.has_thinking_tag(raw["raw_generation"])
    assert not rem.extract_final_cot_answer(raw["raw_generation"])
