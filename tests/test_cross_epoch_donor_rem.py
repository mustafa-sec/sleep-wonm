"""Wave 6A causal design, GPU-independent accounting and process-boundary regressions."""

import json
import os
import random
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cross_epoch_donor_rem as wave


def test_sealed_bank_roundtrip_and_derangements(tmp_path):
    p = tmp_path / "private.json"
    original = wave.world_bank(p)
    assert wave.world_bank(p) == original
    assert p.stat().st_mode & 0o077 == 0
    assert len({name for w in original for name in w["candidates"]}) == 8 * 24
    for w in original:
        for a, b in w["original"].items():
            assert w["donor"][a] != b and b in dict(w["bc"])
    original[0]["donor"] = original[0]["original"]
    with pytest.raises(ValueError):
        wave.validate_world(original[0])


def test_confirmatory_run_rejects_pilot_names_before_loading_weights(
    tmp_path, monkeypatch
):
    worlds = wave.world_bank(None)
    assert all(wave._pilot_name_overlap(w) == 0 for w in worlds)
    fresh = list(worlds[0]["candidates"])
    pilot, _ = wave._name_pools(0, pilot=True)
    renamed = dict(zip(fresh, [s.lower() for s in pilot], strict=True))
    w = worlds[0]
    w.update(
        candidates=[renamed[s] for s in fresh],
        decoys=[renamed[s] for s in w["decoys"]],
        original={renamed[s]: b for s, b in w["original"].items()},
        donor={renamed[s]: b for s, b in w["donor"].items()},
    )
    wave.validate_world(w)
    assert wave._pilot_name_overlap(w) == 24
    monkeypatch.setattr(wave, "world_bank", lambda _: worlds)
    out = tmp_path / "eight.json"
    with pytest.raises(SystemExit) as error:
        wave.main(["--worlds", "8", "--out", str(out)])
    assert error.value.code == 2 and not out.exists()


def test_alias_filter_disjoint_questions_and_shortfall():
    worlds = wave.world_bank(None)
    name = worlds[0]["candidates"][0].upper()
    row = lambda q, a, aliases: {"q": q, "a": a, "aliases": aliases}
    source = {
        "known": [row("First?", "ok", [])],
        "unknown": [
            row("first!", "dup", []),
            row("Alias?", "safe", [name + "."]),
            row(name + "?", "x", []),
            row("Keep?", "done", []),
        ],
    }
    stream, known = wave.disjoint_trivia(source, worlds, 1, 1)
    assert [r["q"] for r in stream + known] == ["Keep?", "First?"]
    with pytest.raises(ValueError, match="exhausted"):
        wave.disjoint_trivia(source, worlds, 2, 1)


def test_full_answer_budget_no_partial_targets():
    def row(n, label):
        return torch.arange(n + 3)[None, :], torch.tensor([[-100] * 3 + [1] * n]), label

    r = wave.token_plan(
        [row(5, "REM")], [row(3, "atom"), row(7, "other")], 26, 3, random.Random(9)
    )
    assert len(r) == 3 and all(r)
    assert sum(int((y != -100).sum()) for batch in r for _, y, _ in batch) == 26
    assert [kind for batch in r for _, _, kind in batch].count("REM") == 1
    with pytest.raises(ValueError, match="unreachable"):
        wave.token_plan([], [row(6, "atom")], 13, 2, random.Random(0))


def test_wrong_key_and_thinking_never_score():
    w = wave.new_world(0)

    def make(a):
        return dict(w["bc"])[w["donor"][a]] if a in w["donor"] else "unknown"

    rows = {
        a: {"raw_generation": make(a), "stop_reason": "eos"} for a in w["candidates"]
    }
    a, b = list(w["donor"])[:2]
    rows[a]["raw_generation"] = "<think>x</think>" + make(a)
    rows[b]["stop_reason"] = "length"
    result = wave.score_world({"forms": {"direct": rows}}, w)["forms"]["direct"]
    assert (
        result["counts"]["donor_hits"] == 10 and result["counts"]["original_hits"] == 0
    )
    assert result["counts"]["foil_refusals"] == 12


def test_reject_unexpected_worker_inputs():
    w = wave.new_world(0)
    req = {
        "model": "tiny",
        "mode": "rem",
        "cycle": 2,
        "batch": 1,
        "candidates": w["candidates"],
        "atoms": [(wave.hop2(b), c) for b, c in w["bc"]],
        "trivia": [("a", "b"), ("c", "d")],
    }
    wave.verify_train_request(req)
    # Verify real window sizes separately from the short CPU training fixture.
    stream = [(f"Unrelated question {i}?", f"answer {i}") for i in range(1000)]
    for cycle in range(2, 6):
        window = stream[(cycle - 2) * 250 : (cycle - 1) * 250]
        real = {**req, "model": wave.MODELS[1], "cycle": cycle, "trivia": window}
        if cycle > 2:
            real.update(atoms=[], candidates=[])
        wave.verify_train_request(real)
        with pytest.raises(ValueError, match="unrelated writes"):
            wave.verify_train_request({**real, "trivia": window[:-1]})
    for extra in ("original", "donor", "seed", "epoch1_ids", "known", "score", "out"):
        with pytest.raises(ValueError):
            wave.verify_train_request(dict(req, **{extra: []}))
    req["atoms"][0] = (wave.hop1(w["candidates"][0]), "bad")
    with pytest.raises(ValueError):
        wave.verify_train_request(req)


@pytest.mark.parametrize("terminal", [151643, 151645])
def test_qwen_dual_eos_and_post_stop_work(terminal):
    class Tok:
        pad_token_id = 151643
        eos_token_id = 151645
        padding_side = "right"

        def __call__(self, texts, **kwargs):
            return {
                "input_ids": torch.ones((len(texts), 2), dtype=torch.long),
                "attention_mask": torch.ones((len(texts), 2), dtype=torch.long),
            }

        def decode(self, ids, skip_special_tokens=True):
            return "".join({2: "A", 3: "<think>", 4: "tail"}.get(i, "?") for i in ids)

    class Decoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(()))
            self.generation_config = SimpleNamespace(eos_token_id=[151645, 151643])

        def generate(self, input_ids, **kwargs):
            assert kwargs["eos_token_id"] == [] and kwargs["max_new_tokens"] == 3
            suffix = torch.tensor([[2, terminal, 4], [3, terminal, 4]])
            scores = []
            for ids in suffix.T:
                s = torch.full((2, 151646), -30.0)
                s.scatter_(1, ids[:, None], 0.0)
                scores.append(s)
            return SimpleNamespace(
                sequences=torch.cat((input_ids, suffix), 1), logits=scores
            )

    out = wave.fixed_probes(Decoder(), Tok(), ["q", "s"], 3, 2, False)
    assert out[0]["text"] == "A" and out[0]["raw_suffix_ids"] == [2, terminal]
    assert out[1]["text"] == "" and out[1]["stop_reason"] == "thinking_tag"


def test_full_five_arm_study_on_cpu(tmp_path, monkeypatch):
    monkeypatch.setenv("WAVE6_PRIVATE_SENTINEL", "do not inherit")
    worlds = wave.world_bank(None)
    out = tmp_path / "result.json"
    result = wave.execute(
        SimpleNamespace(model="tiny", ridge=0.0, batch=4, trivia_cache=None),
        worlds,
        [0],
        list(wave.ARMS),
        out,
        tmp_path,
    )
    assert json.loads(out.read_text())["complete"]
    assert result["protocol_revision"] == "1.3"
    assert result["gate"]["min_hop1_margin"] == 3.0
    record = result["worlds"]["0"]
    for entry in record["epoch1"].values():
        check = entry["native_recall"]
        assert check["pid"] != entry["boundary"]["pid"]
        assert check["input_sha256"] == entry["native_sha256"]
        assert len(check["predictions"]) == 24 and len(check["hits"]) == 12
        assert not check["enforced"]  # random tiny LM only
    orig = record["epoch1"]["original"]["native_sha256"]
    donor = record["epoch1"]["donor"]["native_sha256"]
    assert orig != donor
    assert set(record["criteria"]) >= {
        "donor_switch_pass",
        "em_gain_pass",
        "survival_pass",
        "known_pass",
    }
    for arm, run in record["arms"].items():
        phases = run["phases"]
        if arm in ("intact_rem", "matched_nrem", "donor_swap_rem"):
            key = "donor" if arm == "donor_swap_rem" else "original"
            assert run["native_readback"] == {
                "candidate_count": 24,
                "changed_origins": [],
                "linked_exact": record["epoch1"][key]["native_recall"]["exact"],
            }
        if arm != "replay_lora":
            event = phases["2"]
            assert event["required_atomic_rows"] == event["atomic_writes"] == 14
            assert event["bridge_writes"] == len(event["bridge_atomic_reads"]) == 12
            assert event["trivia_writes"] == len(event["trivia_steps_per_write"]) == 2
            assert event["wake_steps"] == event["bridge_wake_steps"] + event["trivia_wake_steps"]
        first = phases["2"]["boundary"]
        assert (
            first["input_sha256"]
            == {
                "intact_rem": orig,
                "matched_nrem": orig,
                "donor_swap_rem": donor,
                "erased_base_rem": result["base_sha256"],
                "replay_lora": record["epoch1"]["replay"]["native_sha256"],
            }[arm]
        )
        for c in range(2, 6):
            e = phases[str(c)]
            b = e["boundary"]
            assert b["pid"] != os.getpid() and b["coordinator_pid"] == os.getpid()
            assert b["files"] == ["basis.pt", "input.pt"]
            assert "keys" not in b["payload_keys"] and e["wake_slots_after"] == 0
            if c > 2:
                assert b["input_sha256"] == phases[str(c - 1)]["native_sha256"]
            assert e["atomic_writes"] == (14 if c == 2 else 2)
        for observation in run["scores"].values():
            assert observation["known_n"] == 3 and observation["mmlu_n"] == 1
            assert observation["ppl_tokens"] == observation["kl_tokens"] == 22
            for form in observation["forms"].values():
                assert (
                    len(form["rows"]) == 24 and form["linked_n"] == form["foil_n"] == 12
                )
    for c in range(2, 6):
        assert (
            len(
                {
                    tuple(
                        record["arms"][a]["phases"][str(c)][key]
                        for key in (
                            "decoded_positions",
                            "supervised_tokens",
                            "optimizer_steps",
                        )
                    )
                    for a in wave.ARMS
                    if a != "replay_lora"
                }
            )
            == 1
        )
    private_free = [
        record["arms"][a]["phases"]["2"]["boundary"]["payload_sha256"]
        for a in ("intact_rem", "donor_swap_rem", "erased_base_rem")
    ]
    assert len(set(private_free)) == 1


def test_tiny_merge_fault_cannot_publish_weights(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model, _ = wave.load_model("tiny")
    keys = set(model.state_dict())
    keys.remove(next(iter(keys)))
    with pytest.raises(RuntimeError):
        wave.save_native(model, keys, "output.pt")
    assert not Path("output.pt").exists()


def test_accepted_blind_rows_are_trained_only_by_rem(monkeypatch):
    w = wave.new_world(0)
    facts = [(wave.hop2(b), c) for b, c in w["bc"]] + [
        ("Color?", "sun"),
        ("Shade?", "red"),
    ]

    def confident(model, tok, questions, limit, batch, tiny):
        return [
            {
                "text": "b" if q.startswith("In what city") else "c",
                "tokens": 1,
                "stop_reason": "eos",
                "mean_logp": -0.01,
                "min_margin": 8,
                "first_margin": 8,
                "mean_entropy": 0.1,
            }
            for q in questions
        ]

    monkeypatch.setattr(wave, "fixed_probes", confident)
    arms = {}
    for mode in ("nrem", "rem"):
        model, tok = wave.load_model("tiny")
        basis = wave.background(model, tok, True, 0)
        anchors = wave.base_anchors(model, tok, True)
        arms[mode] = wave.phase(
            model, tok, basis, anchors, mode, 2, facts, w["candidates"], True, 4
        )
    assert arms["rem"]["rem_dream_rows"] == 24 * 18
    for row in arms["rem"]["probe_rows"]:
        assert row["rem_rows"] == 18
        assert len(set(row["rem_training_questions"])) == 3
    assert all(row["rem_rows"] == 0 for row in arms["nrem"]["probe_rows"])
    assert arms["nrem"].get("rem_dream_rows", 0) == 0
    for key in (
        "accepted_blind_chains",
        "decoded_positions",
        "supervised_tokens",
        "optimizer_steps",
        "wake_slots_after",
    ):
        assert arms["rem"][key] == arms["nrem"][key]
    assert arms["nrem"]["accepted_blind_chains"] == 24


def test_native_write_fault_preserves_committed_checkpoint(tmp_path, monkeypatch):
    model, _ = wave.load_model("tiny")
    dest = tmp_path / "output.pt"
    keys = set(model.state_dict())
    wave.save_native(model, keys, dest)
    before = dest.read_bytes()

    def fault(state, f):
        f.write(b"partial")
        raise OSError("full disk")

    monkeypatch.setattr(torch, "save", fault)
    with pytest.raises(OSError, match="full disk"):
        wave.save_native(model, keys, dest)
    assert dest.read_bytes() == before and list(tmp_path.iterdir()) == [dest]


def test_child_launch_excludes_parent_environment_and_private_arguments(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("WAVE6_PRIVATE_SENTINEL", "sealed answer")
    monkeypatch.setenv("PYTHONPATH", "secret directory")
    weights = tmp_path / "sensitive-filename.pt"
    weights.write_bytes(b"native")

    def inspect(argv, *, cwd, env, input, close_fds, text, check):
        assert close_fds and text and check and "-E" in argv
        assert argv[-2:] == ["--worker", "train"]
        assert not {"WAVE6_PRIVATE_SENTINEL", "PYTHONPATH"}.intersection(env)
        assert "sealed answer" not in str((argv, env, input))
        assert sorted(p.name for p in cwd.iterdir()) == ["input.pt"]
        wave.rem.atomic_json_dump(cwd / "report.json", {"ok": True})

    monkeypatch.setattr(wave.subprocess, "run", inspect)
    _, report = wave.invoke(tmp_path, "train", {"cycle": 2}, {"input.pt": weights})
    assert report["ok"]


def test_complete_rem_rows_are_packed_jointly():
    def row(n, kind):
        return (
            torch.ones((1, n + 1), dtype=torch.long),
            torch.tensor([[-100] + [1] * n]),
            kind,
        )

    plan = wave.token_plan(
        [row(3, "rem_dream")] * 2, [row(2, "atomic_filler")], 10, 2, random.Random(0)
    )
    assert sum(r[2] == "rem_dream" for b in plan for r in b) == 2


def test_pilot_gate_applies_to_the_weakest_bridge_token():
    leaf = dict(
        text="Leaf",
        stop_reason="eos",
        mean_logp=-0.01,
        first_margin=6.0,
        min_margin=5.0,
        mean_entropy=0.1,
    )
    bridge = {**leaf, "text": "Bridge", "first_margin": 4.1875, "min_margin": 1.75}
    # This observed decoy margin pair passes the shared first-token-only gate.
    assert wave.rem.is_confident_rem_chain(bridge, leaf, **wave.GATES)
    assert not wave._accept_chain(bridge, leaf)
    assert wave._accept_chain({**bridge, "min_margin": 3.0}, leaf)
    assert not wave._accept_chain({**bridge, "min_margin": 2.999}, leaf)
    assert not wave._accept_chain(
        {**bridge, "min_margin": 3.0}, {**leaf, "min_margin": 1.0}
    )


def test_production_sleep_schedule_and_realized_training_surfaces(monkeypatch):
    world = wave.new_world(0)
    names = world["candidates"]
    bc = [(wave.hop2(b), c) for b, c in world["bc"]]
    filler = [(f"Fact {i}?", f"Value {i}") for i in range(250)]

    def ctrl():
        return SimpleNamespace(usage_count=torch.ones(1), actual_steps=1)

    def reads(model, tok, questions, limit, batch, tiny):
        return [dict(text="Atom", tokens=1, stop_reason="eos") for _ in questions]

    def staged(model, tok, basis, relations, trivia, public, tiny, batch):
        blind = [
            dict(
                origin=a,
                accepted=i < 11,
                hop1=dict(tokens=1, stop_reason="eos"),
                hop2=dict(tokens=1, text=f"Pact {i}", stop_reason="eos"),
            )
            for i, a in enumerate(public)
        ]
        return (
            ctrl(),
            1,
            blind,
            reads(None, None, relations + trivia, 12, batch, tiny),
            {},
        )

    seen = []

    def fit(model, tok, adapters, batches, lr, anchors, batchsize):
        assert all(batches)
        rows = [row for batch in batches for row in batch]
        seen.append((lr, Counter(pair for pair, _, k in rows if k == "rem_dream")))
        return dict(
            optimizer_steps=len(batches),
            supervised_tokens=sum(int(y.ne(-100).sum()) for _, y, _ in rows),
            **Counter(k + "_rows" for _, _, k in rows),
        )

    monkeypatch.setattr(
        wave, "encoded", lambda tok, q, a, k: ((q, a), torch.tensor([[-100, 7, 2]]), k)
    )
    monkeypatch.setattr(wave, "fixed_probes", reads)
    monkeypatch.setattr(wave, "_staged_cycle2", staged)
    monkeypatch.setattr(wave, "do_wake", lambda *args: (ctrl(), 1))
    monkeypatch.setattr(wave, "attach_adapters", lambda *a: [])
    monkeypatch.setattr(wave, "fit_merge", fit)
    budget = {}
    for cycle in range(1, 6):
        modes = ("rem", "nrem") if cycle == 2 else ("nrem",)
        for mode in modes:
            event = wave.phase(
                None,
                None,
                {},
                [],
                mode,
                cycle,
                bc if cycle <= 2 else [],
                names if cycle == 2 else [],
                False,
                1,
                trivia=filler if cycle > 1 else [],
            )
            lr, pairs = seen[-1]
            assert event["optimizer_steps"] == (140 if cycle == 1 else 160)
            assert event["effective_sleep_lr"] == lr == (1e-4 if cycle == 1 else 1.5e-4)
            assert event["supervised_tokens"] == event["complete_target_budget"]
            if cycle == 2:
                budget[mode] = event["supervised_tokens"]
                assert event["required_atomic_rows"] == 262
            if mode == "rem":
                expected = {
                    (q, f"Pact {i}"): 6
                    for i, a in enumerate(names[:11])
                    for q in wave.rem_questions(a)
                }
                assert pairs == expected and sum(pairs.values()) == 198
                train = {wave.norm(q) for q, _ in pairs}
                assert train.isdisjoint(
                    wave.norm(wave.probe(a, f))
                    for a in names
                    for f in ("direct", "paraphrase")
                )
            else:
                assert not pairs
    assert budget["rem"] == budget["nrem"]


def test_step_reservation_keeps_the_exact_fill_feasible():
    def row(n, kind):
        return None, torch.ones(1, n), kind

    fillers = [row(2, "atomic_filler"), row(20, "atomic_dream")]
    batches = wave.token_plan([fillers[1]] * 16, fillers, 320, 160, random.Random(5))
    assert len(batches) == 160 and all(len(b) == 1 for b in batches)


def test_full_vocabulary_validation_has_zero_base_floor_and_detects_edit():
    model, tok = wave.load_model("tiny")
    wt = wave.wt_blocks(tok, True)
    with torch.no_grad():
        ref = [model(b).logits[:, :-1].clone() for b in wt.split(1)]
        ppl, kl = wave.measure_validation(model, wt, ref)
        assert ppl > 1 and kl == 0
        model.lm_head.weight[0].add_(0.7)
        assert wave.measure_validation(model, wt, ref)[1] > 0


def test_world_names_disjoint_short_varied_initials_and_zero_prefix_collision():
    worlds = wave.world_bank(None)
    all_names = []
    for wid, w in enumerate(worlds):
        cands = list(w["candidates"])
        bridges = [b for b, _ in w["bc"]]
        targets = [c for _, c in w["bc"]]
        entities = cands + bridges + targets
        assert len(entities) == 4 * wave.K == 48
        assert all(len(x) == 5 and x.isalpha() and x[0].isupper() and x[1:].islower() for x in entities)
        # All 24 candidates (origins + decoys) have 24 distinct starting letters
        assert len({x[0] for x in cands}) == 2 * wave.K == 24
        # All 24 endpoints (bridges + targets) have 24 distinct starting letters
        assert len({x[0] for x in bridges + targets}) == 2 * wave.K == 24
        # Zero starting-letter collision within origins, decoys, bridges, or targets
        assert len({x[0] for x in w["original"]}) == wave.K == 12
        assert len({x[0] for x in w["decoys"]}) == wave.K == 12
        assert len({x[0] for x in bridges}) == wave.K == 12
        assert len({x[0] for x in targets}) == wave.K == 12
        # All 48 entities in each world have 48 distinct 2-letter prefixes
        assert len({x[:2].lower() for x in entities}) == 48
        all_names.extend(entities)
    assert len(all_names) == 384 and len({x.lower() for x in all_names}) == 384
    pilot = set().union(*wave._name_pools(0, pilot=True))
    assert len(pilot) == 48 and pilot.isdisjoint(all_names)
    with pytest.raises(ValueError):
        wave.new_world(8)


def test_cycle2_native_and_bridge_reads_precede_all_250_unrelated_writes(monkeypatch):
    world = wave.new_world(0)
    names = world["candidates"]
    bridges = [(wave.hop2(b), c) for b, c in world["bc"]]
    trivia = [(f"Trivia question {i}?", f"Trivia answer {i}") for i in range(250)]
    ctrl = SimpleNamespace(cfg=SimpleNamespace(steps_per_example=3))
    calls = []
    guesses = [f"Unobserved{i}" for i in range(len(names))]

    def wake(model, tok, basis, facts, tiny):
        assert facts == [] and calls == [("read", [wave.hop1(a) for a in names])]
        return ctrl, 0

    def write(controller, model, tok, facts, counts):
        assert controller is ctrl
        cap = controller.cfg.steps_per_example
        calls.append(("write", facts, cap))
        counts.extend([cap] * len(facts))
        return 2 * cap * len(facts)

    def read(model, tok, questions, limit, batch, tiny):
        calls.append(("read", questions))
        if len(calls) == 1:
            answers = guesses
        elif len(calls) == 3:
            answers = ["Blind terminal"] * len(names)
        else:
            answers = [dict(bridges + trivia)[q] for q in questions]
        return [
            dict(
                text=a,
                tokens=1,
                stop_reason="eos",
                mean_logp=-0.01,
                min_margin=8.0,
                first_margin=8.0,
                mean_entropy=0.01,
            )
            for a in answers
        ]

    monkeypatch.setattr(wave, "do_wake", wake)
    monkeypatch.setattr(wave, "_write_atoms", write)
    monkeypatch.setattr(wave, "fixed_probes", read)
    used, tokens, blind, atomic, log = wave._staged_cycle2(
        None, None, None, bridges, trivia, names, False, 8
    )
    assert calls == [
        ("read", [wave.hop1(a) for a in names]),
        ("write", bridges, 8),
        ("read", [wave.hop2(b) for b in guesses]),
        ("read", [q for q, _ in bridges]),
        ("write", trivia, 3),
        ("read", [q for q, _ in trivia]),
    ]
    assert used is ctrl and tokens == 2 * (96 + 750)
    assert log["bridge_wake_steps"] == 96 and log["trivia_wake_steps"] == 750
    assert log["bridge_atomic_hits"] == 12 and len(atomic) == 262
    assert len(blind) == 24 and all(
        r["hop2"]["text"] == "Blind terminal" for r in blind
    )


@pytest.mark.parametrize("online", [False, True])
def test_epoch1_balances_complete_atomic_labels_at_140_steps(online):
    labels = [torch.tensor([[-100] + [i] * (i % 4 + 2)]) for i in range(12)]
    atomic = [(None, y, str(i)) for i, y in enumerate(labels)]
    batches, budget = wave._epoch1_rehearsal(atomic, False, random.Random(42), online)
    rows = [r for batch in batches for r in batch]
    assert len(batches) == 140 and all(batches)
    assert len({sum(r[2] == source[2] for r in rows) for source in atomic}) == 1
    assert budget >= 1680 and budget == sum(int((r[1] != -100).sum()) for r in rows)


def test_native_gate_checks_checkpoint_and_key_and_requires_ten_terminated_answers():
    w = wave.new_world(0)
    rows = {
        a: dict(text=w["donor"].get(a, "unknown"), stop_reason="eos")
        for a in w["candidates"]
    }
    a, b, c = list(w["donor"])[:3]
    rows[a]["stop_reason"] = "length"
    rows[b]["text"] += "<think>"
    raw = dict(input_sha256="native", predictions=rows)

    def score(key, sha="native"):
        return wave._handoff_report(raw, w[key], w["candidates"], sha, fixture=False)

    assert score("donor")["exact"] == 10 and score("donor")["passed"]
    assert score("original")["exact"] == 0
    rows[c]["text"] += " extra"
    assert score("donor")["exact"] == 9 and not score("donor")["passed"]
    with pytest.raises(RuntimeError, match="weights or origins"):
        score("donor", "different")


def test_production_gate_persists_failure_before_any_cycle2_training(
    tmp_path, monkeypatch
):
    w = wave.new_world(0)
    calls = []

    def invoke(root, role, req, inputs=None):
        calls.append(role)
        if role == "prepare":
            for name in ("base.pt", "basis.pt"):
                (root / name).write_bytes(name.encode())
            data = {
                k: [dict(q=f"{k} {i}?", a=f"{k} answer {i}") for i in range(n)]
                for k, n in (("known", 150), ("unknown", 1000))
            }
            return root, dict(trivia=data, mmlu=[], rank=[])
        if role == "score":
            return root, {}
        if role == "train":
            assert req["cycle"] == 1
            (root / "output.pt").write_bytes(b"merged native")
            return root, dict(
                boundary=dict(
                    input_sha256=wave.file_hash(inputs["input.pt"]),
                    basis_sha256=wave.file_hash(inputs["basis.pt"]),
                    payload_sha256=wave.digest(req),
                    coordinator_pid=os.getpid(),
                )
            )
        assert role == "handoff" and set(inputs) == {"input.pt"}
        assert set(req) == {"model", "batch", "candidates"}
        subset = dict(list(w["original"].items())[:9])
        return root, dict(
            input_sha256=wave.file_hash(inputs["input.pt"]),
            predictions={
                a: dict(text=subset.get(a, "unknown"), stop_reason="eos")
                for a in req["candidates"]
            },
        )

    monkeypatch.setattr(wave, "invoke", invoke)
    monkeypatch.setattr(wave, "score_world", lambda *args: {})
    args = SimpleNamespace(model=wave.MODELS[0], ridge=0.0, batch=4, trivia_cache=None)
    out = tmp_path / "audit.json"
    with pytest.raises(RuntimeError, match="9/12 below 10/12"):
        wave.execute(args, [w], [0], ["intact_rem"], out, tmp_path)
    audit = json.loads(out.read_text())
    assert calls == ["prepare", "score", "train", "handoff"]
    assert not audit["complete"] and audit["status"] == "failed_epoch1_native_recall"
    assert audit["worlds"]["0"]["epoch1"]["original"]["native_recall"]["exact"] == 9
    assert audit["worlds"]["0"]["arms"] == {}
