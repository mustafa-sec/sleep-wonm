"""Wave 6B invariants. All inference here uses CPU fixtures or recorded protocol inputs."""

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mquake_real_rem as run
import prepare_mquake_blocks as prep


@pytest.fixture(scope="module")
def bundle():
    return json.loads(prep.DEFAULT_OUT_PATH.read_text())


def response(text, reason="eos", entropy=0.15):
    return dict(
        text=text,
        stop_reason=reason,
        mean_entropy=entropy,
        min_margin=3.1,
        mean_logp=-0.1,
    )


def reseal(b):
    b["seal_sha256"] = prep.digest({k: v for k, v in b.items() if k != "seal_sha256"})


def test_official_data_and_components(bundle):
    prep.verify_sealed_blocks(bundle)
    blocks = bundle["blocks"]
    assert len(blocks) == 9
    ids, aliases = set(), set()
    for b in blocks:
        ev = b["sealed_eval"]
        assert Counter(e["stratum"] for e in ev["edits"]) == {
            "temporal": 6,
            "counterfactual": 6,
        }
        assert len(ev["foils"]) == len(ev["locality"]) == 12
        assert all(
            e["source_split"] == "MQuAKE-Remastered-CF3k"
            for e in ev["edits"]
            if e["stratum"] == "counterfactual"
        )
        for e in ev["edits"]:
            assert all(len(v) == 3 for v in e["orig_triples"] + e["new_triples"])
            assert len(e["eval_paraphrases"]) == 2
        for row in ev["edits"] + ev["foils"] + ev["locality"]:
            assert ids.isdisjoint(row["qids"]) and aliases.isdisjoint(
                row["all_alias_norms"]
            )
            ids.update(row["qids"])
            aliases.update(row["all_alias_norms"])
        for e, f in zip(ev["edits"], ev["foils"], strict=True):
            assert set(f["shared_p31"]) == set(
                bundle["wikidata_p31"][e["subject_qid"]]
            ) & set(bundle["wikidata_p31"][f["subject_qid"]])
            assert f["shared_p31"]
    dev = prep.eval_templates(blocks[0]["sealed_eval"])
    assert all(
        dev.isdisjoint(prep.eval_templates(b["sealed_eval"])) for b in blocks[1:]
    )
    assert sum(x["selected_edits"] for x in bundle["attrition"].values()) == 108


@pytest.mark.parametrize(
    "change", ["route", "gold", "hash", "template", "type", "component"]
)
def test_tampering_fails_even_if_resigned(bundle, change):
    b = deepcopy(bundle)
    block = b["blocks"][1]
    pub, seal = block["public_input"], block["sealed_eval"]
    if change == "route":
        pub["candidate_subjects"][0] = {"subject": "Name", "rel1_id": "P27"}
    elif change == "gold":
        pub["allowed_bridge_facts"][0]["aliases"] = ["secret"]
    elif change == "hash":
        block["public_input_sha256"] = "0" * 64
    elif change == "template":
        dev = b["blocks"][0]["sealed_eval"]["edits"][0]
        seal["edits"][0]["eval_paraphrases"][0] = dev["eval_paraphrases"][0].replace(
            dev["subject"], seal["edits"][0]["subject"]
        )
    elif change == "type":
        seal["foils"][0]["shared_p31"] = []
    else:
        seal["edits"][0]["qids"].append(
            b["blocks"][0]["sealed_eval"]["edits"][0]["qids"][0]
        )
    reseal(b)
    with pytest.raises(ValueError):
        prep.verify_sealed_blocks(b)


def test_scorer_fields_cannot_change_editor_payload(bundle):
    ev = deepcopy(bundle["blocks"][1]["sealed_eval"])
    expected = prep.public_view(ev, 17)
    for e in ev["edits"]:
        e["new_answer_aliases"] = ["SECRETSENTINEL"]
        e["eval_paraphrases"] = ["PRIVATEQUESTION", "ANOTHERQUESTION"]
    for key in ev:
        if key != "foils":
            ev[key].reverse()
    assert prep.public_view(ev, 17) == expected
    assert "SECRET" not in json.dumps(expected) and "PRIVATE" not in json.dumps(
        expected
    )
    prep.validate_public(expected)


@pytest.mark.parametrize(
    "text,end,accepted",
    [
        ("São Paulo", "eos", True),
        ("SAO PAULO.", "newline", True),
        ("サンパウロ", "eos", True),
        ("I think São Paulo", "eos", False),
        ("São Paulo and Lyon", "eos", False),
        ("<think>x</think>São Paulo", "eos", False),
        ("</THINK>São Paulo", "eos", False),
        ("<think São Paulo", "eos", False),
        ("São Paulo", "length", False),
        ("São Paulo", "mixed_boundary", False),
        ("unknown", "eos", False),
        ("São Paulo\nbecause", "eos", False),
    ],
)
def test_exact_full_answer(text, end, accepted):
    assert (
        run.hit(response(text, end), ["São Paulo", "サンパウロ", "unknown"]) is accepted
    )


def test_qwen_stop_ids():
    tok = SimpleNamespace(eos_token_id=151645, pad_token_id=151643)
    model = SimpleNamespace(
        generation_config=SimpleNamespace(eos_token_id=[151643, 151645])
    )
    assert run.ce.rem.generation_stop_ids(model, tok) == {151643, 151645}


def test_route_uses_predictions_and_rejects_uncertainty():
    vocab = {k: prep._relation_info(k) for k in ("P19", "P27")}
    batches = []

    def gen(qs):
        batches.append(qs)
        if len(batches) == 1:
            return [
                response("Bridge"),
                response("Wrong", entropy=0.7),
                response("<think>"),
                response("unknown"),
            ]
        return [response("Leaf"), response("Leaf", entropy=0.8)] * 2

    dreams, rows = run.route(["Real", "Decoy"], vocab, gen, run.Protocol())
    assert len(dreams) == 1 and dreams[0][1] == "Leaf"
    assert rows[0]["first_winner"] == "P19" and not rows[1]["accepted"]
    assert (
        any("Bridge" in q for q in batches[1])
        and len(batches[0]) == len(batches[1]) == 4
    )


@pytest.mark.parametrize(
    "alternative, accepted", [(None, False), (0.9, False), (0.3, True)]
)
def test_second_hop_excludes_both_normalized_echoes_before_selection(
    alternative, accepted
):
    vocab = {k: prep._relation_info(k) for k in ("P19", "P27", "P57", "P69")}
    second = [response("the BRÍDGE!", entropy=0.001), response("Órigin.", entropy=0.02)]
    second += [
        response("unknown")
        if alternative is None
        else response("Leaf", entropy=alternative)
    ] * 2
    generated = iter([[response("Bridge")] + [response("unknown")] * 3, second])
    dreams, [audit] = run.route(
        ["The Origin"], vocab, lambda q: next(generated), run.Protocol()
    )
    assert audit["second_echo_exclusions"] == {
        "P19": "bridge_echo",
        "P27": "subject_echo",
    }
    assert audit["second_winner"] == (None if alternative is None else "P57")
    assert set(audit["second"]) == set(vocab)
    assert audit["accepted"] is accepted and len(dreams) == int(accepted)
    assert len(set(audit["dream_questions"])) == 3 * int(accepted)


def test_non_echo_router_replays_archived_development_generations(bundle):
    archive = Path(run.__file__).parent / "results/mquake_smollm2_1p7b_dev.json"
    if not archive.exists():
        pytest.skip("Original development pilot is not bundled")
    block = bundle["blocks"][0]
    public = block["public_input"]
    recorded = json.loads(archive.read_text())["blocks"]["dev"]["rem_sleep_wonm"][
        "telemetry"
    ]["router"]
    keys = sorted(public["relation_vocabulary"])
    assert public["candidate_subjects"] == [r["subject"] for r in recorded]
    batches = iter(
        [[r[hop][k] for r in recorded for k in keys] for hop in ("first", "second")]
    )
    _, revised = run.route(
        public["candidate_subjects"],
        public["relation_vocabulary"],
        lambda _: next(batches),
        run.Protocol(),
    )
    assert [r["first_winner"] for r in revised] == [r["first_winner"] for r in recorded]
    # Join dev-only scoring aliases after blind selection. Include every foil in the denominator.
    edits = {e["subject"]: e for e in block["sealed_eval"]["edits"]}

    def counts(rows):
        correct = foils = 0
        for row in rows:
            if not row["accepted"]:
                continue
            if (e := edits.get(row["subject"])) is None:
                foils += 1
            else:
                correct += run.hit(
                    row["first"][row["first_winner"]], e["hop1_aliases"]
                ) and run.hit(
                    row["second"][row["second_winner"]], e["new_answer_aliases"]
                )
        return sum(r["accepted"] for r in rows), correct, foils

    assert counts(recorded) == (7, 6, 1)
    assert counts(revised) == (10, 9, 1)


def test_contrastive_router_prioritizes_credible_edit_lift_at_both_hops():
    keys = ("P19", "P27", "P57", "P69")
    vocab = {k: prep._relation_info(k) for k in keys}

    def shifted(text, h, delta):
        return dict(response(text, entropy=h), delta_logp_wake=delta)

    left = [
        shifted("Old bridge", 0.001, 0),
        shifted("New bridge", 0.32, 2),
        shifted("Uncertain", 0.95, 12),
        shifted("Slightly shifted", 0.11, 0.1),
    ]
    right = [
        shifted("Stadium", 0.0001, -0.01),
        shifted("New bridge", 0.01, 13),
        shifted("Edited leaf", 0.26, 3),
        shifted("Other leaf", 0.1, 0.1),
    ]

    def routed(left, right):
        banks = iter([left, right])
        _, [row] = run.route(
            ["Origin"], vocab, lambda _: next(banks), run.Protocol(), contrastive=True
        )
        return row

    row = routed(left, right)
    assert row["accepted"] and (row["first_winner"], row["second_winner"]) == (
        "P27",
        "P57",
    )
    assert row["second_echo_exclusions"] == {"P27": "bridge_echo"}
    # A truly unedited connector remains retrievable. Ties fall back to confidence and PID.
    neutral = [dict(x, delta_logp_wake=0.0) for x in right]
    assert routed(left, neutral)["second_winner"] == "P19"
    with pytest.raises(FloatingPointError, match="contrast"):
        routed(left, [dict(right[0], delta_logp_wake=float("nan")), *right[1:]])


def test_contrast_scores_same_emitted_spans_excluding_stops_and_restores(monkeypatch):
    import torch

    class Transition(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.table = torch.nn.Parameter(torch.zeros(6, 6))

        def forward(self, input_ids, attention_mask, use_cache):
            return SimpleNamespace(logits=self.table[input_ids])

    class Tokenizer:
        pad_token_id = 0

        def __call__(self, q, add_special_tokens):
            return SimpleNamespace(input_ids=([4, 1] if q == "long" else [1]))

    model, tok = Transition(), Tokenizer()
    monkeypatch.setattr(run.ce.wake, "make_qa_prompt", lambda _, q: q)
    cols = torch.tensor([2, 3])
    reference = [(model.table, cols, model.table.detach().index_select(1, cols))]
    with torch.no_grad():
        model.table[1, 2] = 3
        model.table[2, 3] = 2
    active = model.table.detach().clone()

    def gen(text, ids):
        return dict(response(text), tokens=len(ids) - 1, raw_suffix_ids=ids)

    rows = [
        gen("surface", [2, 3, 151645]),
        gen("other", [2, 151643]),
        gen("unknown", [0, 151645]),
    ]
    assert run.score_edit_delta(
        model, tok, ["short", "long", "short"], rows, reference, 2
    ) == (2, 3)
    lp = active.log_softmax(-1)
    assert rows[0]["mean_logp_wake"] == pytest.approx(
        ((lp[1, 2] + lp[2, 3]) / 2).item()
    )
    assert rows[1]["mean_logp_wake"] == pytest.approx(lp[1, 2].item())
    assert rows[0]["mean_logp_base"] == pytest.approx(-run.math.log(6))
    assert rows[0]["delta_logp_wake"] > 0 and rows[2]["delta_logp_wake"] is None
    assert torch.equal(model.table, active)
    with pytest.raises(RuntimeError, match="scoring fault"):
        with run.reference_active(reference):
            assert model.table.count_nonzero() == 0
            raise RuntimeError("scoring fault")
    assert torch.equal(model.table, active)
    empty = []
    run.score_edit_delta(model, tok, ["short"], rows[:1], empty, 1)
    assert rows[0]["delta_logp_wake"] == 0.0


@pytest.mark.parametrize("sparse", [True, False])
def test_native_edit_reference_round_trip_bf16(sparse):
    import torch

    model, _ = run.ce.load_model("tiny")
    model.to(torch.bfloat16)
    mlp = run.ce.wake.get_decoder_layers(model)[0].mlp
    before = {k: v.clone() for k, v in model.state_dict().items()}
    ctrl = None
    if sparse:
        ctrl = SimpleNamespace(
            down_mods=[mlp.down_proj],
            _cycle_start_down_cpu=[mlp.down_proj.weight.detach().clone()],
            _cycle_touched_cols=[{1, 5}],
        )
    ref = run.edit_reference(model, ctrl)
    with torch.no_grad():
        if sparse:
            mlp.down_proj.weight[:, [1, 5]] += 1
        else:
            for name in ("gate_proj", "up_proj", "down_proj"):
                getattr(mlp, name).weight.add_(1)
    after = {k: v.clone() for k, v in model.state_dict().items()}
    for _ in range(2):
        with run.reference_active(ref):
            assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
        assert all(torch.equal(v, after[k]) for k, v in model.state_dict().items())


def test_scoring_counts_all_questions_and_pre_edit_strata(bundle):
    ev = bundle["blocks"][0]["sealed_eval"]
    questions = {
        q
        for e in ev["edits"]
        for q in e["eval_paraphrases"]
        + [e["edit_fact"]["question"], e["orig_hop1_question"], e["orig_hop2_question"]]
    }
    questions.update(q for f in ev["foils"] for q in f["eval_questions"])
    questions.update(l["question"] for l in ev["locality"])
    base = {q: response("") for q in questions}
    for f in ev["foils"]:
        for q in f["eval_questions"]:
            base[q] = response(f["orig_answer"])
    edited = deepcopy(base)
    for i, e in enumerate(ev["edits"]):
        for q in e["eval_paraphrases"][: (1 if i == 0 else 2)]:
            edited[q] = response(e["new_answer"])
    edited[ev["foils"][0]["eval_questions"][0]] = response("Different entity")
    metrics = run.score(ev, edited, base)
    assert (
        metrics["n"] == 12
        and metrics["both_para_em"] == 11 / 12
        and metrics["mean_para_em"] == 23 / 24
    )
    assert (
        metrics["foil_false_change_rate"] == 1 / 12
        and metrics["foil_conditional_loss"] == 1 / 24
    )
    assert metrics["pre_edit_recall"]["0"]["n"] == 12


def test_clustered_inference_and_validation():
    def cell(x, atom=0.75):
        return {
            "score": {
                "one_hop_em": atom,
                "both_para_em": x,
                "strata": {
                    k: {"both_para_em": x} for k in ("temporal", "counterfactual")
                },
            }
        }

    b = {a: cell(0.0) for a in run.ARMS}
    b.update(
        rem_sleep_wonm=cell(0.5),
        base=cell(0.0, 0.0),
        memit_port=cell(0.9, 0.25),
        iterative_self_edit=cell(0.4, 0.75),
    )
    for arm in run.TUNABLE_EDITORS:
        b[arm]["telemetry"] = {
            "dev_atomic_trials": [
                {
                    "schedule": run.editor_schedules(run.Protocol())[0],
                    "one_hop_em": b[arm]["score"]["one_hop_em"],
                }
            ]
        }
    cal = run.freeze(b, "tiny", "digest", run.Protocol())
    assert (
        cal["strongest_editor"] == "iterative_self_edit"
        and not cal["eligibility"]["memit_port"]["eligible"]
    )
    results = run.inference([b] * 8, cal["strongest_editor"])
    for r in results.values():
        assert r["sign_p"] == 2 / 256 and r["holm_p"] == 4 / 256
        assert r["percentile_95"] == pytest.approx([r["mean"]] * 2)
    assert run.sign_p([0, 0]) == 1


def test_cpu_end_to_end():
    run.self_test()


def test_complete_target_budget_preserves_maximum_joint_count():
    import random
    import torch

    def row(n, kind):
        labels = torch.arange(n).reshape(1, -1)
        return labels, labels, kind

    fillers = [row(4, "atomic_filler")]
    joints = [row(3, "rem_dream"), row(5, "rem_dream"), row(3, "rem_dream")]
    batches, indices = run.complete_batches(joints, fillers, 16, 4, random.Random(1))
    assert len(indices) == 2 and indices in ([0, 1], [1, 2])
    assert all(batches) and len(batches) == 4
    assert sum(run.token_cost(r) for b in batches for r in b) == 16
    with pytest.raises(ValueError, match="pack complete"):
        run.complete_batches([], fillers, 7, 1, random.Random(1))


def test_complete_repeated_dreams_and_matched_atomic_filler():
    import torch

    def row(identifier, cost, kind):
        ids = torch.full((1, cost), identifier)
        return (ids, ids.clone(), kind)

    groups = [[row(10 * g + f, 2, "rem_dream") for f in range(3)] for g in (1, 2)]
    atoms = [row(1, 2, "atomic_filler")]
    for budget, expected in ((64, [9, 9]), (34, [9, 8]), (32, [8, 8])):
        rem, doses = run.consolidation_batches(
            groups, [], atoms, budget, 8, 9, random.Random(11), min_copies=8
        )
        nrem, _ = run.consolidation_batches(
            [], [], atoms, budget, 8, 9, random.Random(11), min_copies=8
        )
        assert sorted(doses, reverse=True) == expected
        for batches in (rem, nrem):
            assert len(batches) == 8 and all(batches)
            assert sum(run.token_cost(r) for batch in batches for r in batch) == budget
        if budget == 64:
            assert Counter(
                int(ids[0, 0])
                for batch in rem
                for ids, _, kind in batch
                if kind == "rem_dream"
            ) == {10: 3, 11: 3, 12: 3, 20: 3, 21: 3, 22: 3}
    with pytest.raises(ValueError, match="Required"):
        run.consolidation_batches(
            groups, [], atoms, 30, 8, 9, random.Random(11), min_copies=8
        )


def test_online_replay_controls_atom_exposure_and_exact_budget():
    import torch

    atomic = [(i, torch.arange(1 + i % 7), "atomic_filler") for i in range(36)]
    for passes, steps in [(15, 128), (9, 76), (15, 192), (9, 115)]:
        batches = run.online_atomic_batches(atomic, passes, steps, random.Random(11))
        assert len(batches) == steps and all(batches)
        assert Counter(r[0] for b in batches for r in b) == {
            i: passes for i in range(36)
        }
        assert (
            sum(run.token_cost(r) for b in batches for r in b)
            == sum(map(run.token_cost, atomic)) * passes
        )
        for idx, b in enumerate(batches[:9]):
            assert all(r[0] < 4 * (idx + 1) for r in b)


def test_subject_last_lookup_uses_offsets_in_user_turn():
    class Tokenizer:
        chat_template = None

        def __call__(self, text, **kwargs):
            import re

            return SimpleNamespace(
                offset_mapping=[m.span() for m in re.finditer(r"\S+", text)]
            )

    tok = Tokenizer()
    q = "Where was Alexander Fleming born?"
    pos = run.subject_position(tok, q, "Alexander Fleming")
    prompt = run.ce.rem.make_qa_prompt(tok, q)
    left, right = tok(prompt).offset_mapping[pos]
    assert prompt[left:right] == "Fleming"
    with pytest.raises(ValueError, match="unambiguous"):
        run.subject_position(tok, "Is Alex really Alex?", "Alex")


def test_conditional_foil_loss_and_changed_wrong_answer_are_distinct(bundle):
    source = bundle["blocks"][0]["sealed_eval"]
    ev = {k: rows[:1] for k, rows in source.items()}
    q = ev["foils"][0]["eval_questions"][1]
    from collections import defaultdict

    before = defaultdict(lambda: response("one wrong entity"))
    after = defaultdict(
        lambda: response("one wrong entity"), {q: response("another wrong entity")}
    )
    s = run.score(ev, after, before)
    assert s["foil_false_change_rate"] == 1 and s["foil_lost_correct_rate"] == 0
    assert s["foil_conditional_loss"] is None
    assert run.aggregate_scores([s, s])["n"] == 2


def test_training_payload_same_for_every_arm_and_matched_compute(bundle, monkeypatch):
    ev = {k: rows[:1] for k, rows in bundle["blocks"][0]["sealed_eval"].items()}
    public = prep.public_view(ev, 1)
    original = run.train
    calls = []
    fit = run.ce.fit_merge
    actual_lrs = {}

    def observed_fit(model, tok, adapters, batches, lr, anchors, batch):
        actual_lrs[calls[-1]] = lr
        return fit(model, tok, adapters, batches, lr, anchors, batch)

    monkeypatch.setattr(run.ce, "fit_merge", observed_fit)

    # Make one valid public chain reach the real scorer, planner, optimizer and merge.
    first = public["candidate_subjects"][0]
    relation = next(iter(public["relation_vocabulary"].values()))["probe_template"]
    bank = {relation.format(s=first): "Bridge", relation.format(s="Bridge"): "Leaf"}

    def probes(model, tok, questions, cap, batch, tiny):
        rows = []
        for q in questions:
            text = bank.get(q, "unknown")
            ids = tok(text, add_special_tokens=False).input_ids
            rows.append(
                dict(
                    response(text),
                    raw_suffix_ids=[*ids, tok.eos_token_id],
                    tokens=len(ids),
                )
            )
        return rows

    monkeypatch.setattr(run.ce, "fixed_probes", probes)

    def checked(model, tok, pub, arm, *args):
        assert pub is public and set(pub) == {
            "changed_atomic_facts",
            "allowed_bridge_facts",
            "candidate_subjects",
            "relation_vocabulary",
        }
        calls.append(arm)
        return original(model, tok, pub, arm, *args)

    monkeypatch.setattr(run, "train", checked)
    names = ("rem_sleep_wonm", "matched_nrem", "replay_lora")
    out = run.run_block(
        {"public_input": public, "sealed_eval": ev},
        names,
        "tiny",
        run.Protocol(cap=12, steps=4, tokens=350, rank=2),
        1,
    )
    assert calls == ["base", *names]
    stats = {a: r["telemetry"] for a, r in out.items()}
    for a in names:
        assert actual_lrs[a] == stats[a]["effective_lr"]
        assert actual_lrs[a] == stats[a]["nominal_lr"] * stats[a]["w_scale"] ** 0.5
    rem, nrem = stats[names[0]], stats[names[1]]
    assert rem["rem_dream_rows"] == 9 and nrem.get("rem_dream_rows", 0) == 0
    assert [r["trained_rows"] for r in rem["router"] if r["accepted"]] == [9]
    assert rem["contrastive_scored_spans"] == nrem["contrastive_scored_spans"] == 2
    assert (
        rem["contrastive_reference"]
        == nrem["contrastive_reference"]
        == "wake_slots_off"
    )
    assert len({s["update_ceiling_tokens"] for s in stats.values()}) == 1
    assert (
        stats["replay_lora"]["total_update_tokens"]
        == stats["replay_lora"]["update_ceiling_tokens"]
    )
    for k in (
        "total_update_tokens",
        "total_gradient_steps",
        "decode_queries",
        "decoded_positions",
        "update_ceiling_tokens",
        "public_sha256",
    ):
        assert stats[names[0]][k] == stats[names[1]][k]


def test_sealed_test_requires_development_and_review(bundle, tmp_path):
    args = SimpleNamespace(
        seed=run.Protocol().seed,
        data=prep.DEFAULT_OUT_PATH,
        model=run.MODELS[0],
        blocks="0",
        arms="base",
        batch=1,
        calibration=None,
        adjudications=None,
        exploratory=False,
        out=tmp_path / "unused.json",
    )
    with pytest.raises(ValueError, match="adjudications"):
        run.execute(args)
    args.exploratory = True
    with pytest.raises(ValueError, match="dev output"):
        run.execute(args)
    with pytest.raises(ValueError, match="origin set"):
        run.check_adjudications(
            {"bundle_seal": bundle["seal_sha256"], "origins": {}}, bundle
        )
    assert not args.out.exists()


def review_fixture(bundle):
    # Explicitly synthetic attestations, populated with the actual pinned revision IDs.
    def records(edges):
        evidence = {
            key + "s": sorted({e[key] for e in edges if e[key]})
            for key in ("wikidata_revision", "wikipedia_revision")
        }
        return [
            dict(
                reviewer=name, verified=True, both_paraphrases_verified=True, **evidence
            )
            for name in ("first fixture", "second fixture")
        ]

    return dict(
        bundle_seal=bundle["seal_sha256"],
        origins={
            origin: records(edges)
            for origin, edges in bundle["snapshot_audit"]["edges"].items()
        },
    )


def test_attestation_requires_distinct_people_pinned_revisions_and_all_origins(bundle):
    doc = review_fixture(bundle)
    assert run.check_adjudications(doc, bundle) == prep.digest(doc)
    reviewers = next(iter(doc["origins"].values()))
    for key, bad in (
        ("reviewer", " FIRST FIXTURE "),
        ("wikidata_revisions", [3, 4]),
        ("wikidata_revisions", [3, 3]),
        ("wikipedia_revisions", ["unknown"]),
        ("both_paraphrases_verified", False),
    ):
        prior = reviewers[1][key]
        reviewers[1][key] = bad
        with pytest.raises(ValueError):
            run.check_adjudications(doc, bundle)
        reviewers[1][key] = prior


def test_foil_correction_does_not_count_as_false_change(bundle):
    from collections import defaultdict

    ev = {k: v[:1] for k, v in bundle["blocks"][0]["sealed_eval"].items()}
    before = defaultdict(lambda: response("incorrect entity"))
    after = defaultdict(lambda: response("incorrect entity"))
    f = ev["foils"][0]
    for question in f["eval_questions"]:
        after[question] = response(f["orig_answer_aliases"][0])
    result = run.score(ev, after, before)
    assert (
        result["foil_answer_change_rate"] == 1 and result["foil_false_change_rate"] == 0
    )
    assert run.aggregate_scores([result])["foil_false_change_rate"] == 0


def test_dated_targets_are_balanced_and_checked_against_the_statement(bundle):
    counts = []
    for b in bundle["blocks"][1:]:
        t = [e for e in b["sealed_eval"]["edits"] if e["stratum"] == "temporal"]
        assert len(t) == 6
        for e in t:
            term = prep.effective_term(
                e["new_triples"][e["edited_hop"]], bundle["wikidata_terms"]["rows"]
            )
            assert term and term["start"].startswith(e["documented_effective_start"])
        counts.append(sum(e["documented_effective_start"][:7] > "2021-04" for e in t))
    assert set(counts) == {3, 4} and sum(counts) == 31
    b = deepcopy(bundle)
    e = next(
        e for e in b["blocks"][1]["sealed_eval"]["edits"] if e["stratum"] == "temporal"
    )
    e["documented_effective_start"] = "2022-02-29"
    reseal(b)
    with pytest.raises(ValueError, match="temporal start"):
        prep.verify_production(b)


def test_unverified_upstream_alias_cannot_earn_credit(bundle):
    e = next(
        e
        for b in bundle["blocks"]
        for e in b["sealed_eval"]["edits"]
        if e["new_answer_qid"] == "Q8044708"
    )
    assert run.hit(response("Xiomara Castro"), e["new_answer_aliases"])
    assert not run.hit(response("Villain"), e["new_answer_aliases"])
    assert len(bundle["scoring_names"]["wikidata"]) == 555


def test_relation_vocabulary_rederivable_without_any_sealed_path(bundle):
    for b in bundle["blocks"]:
        ev = deepcopy(b["sealed_eval"])
        original = prep.public_view(ev, 9)
        for row in ev["edits"] + ev["foils"]:
            row["relation_pair"] = ["private-predicate", "private-predicate"]
        assert prep.public_view(ev, 9) == original
        atoms = original["allowed_bridge_facts"] + original["changed_atomic_facts"]
        assert set(original["relation_vocabulary"]) == {r["relation_id"] for r in atoms}


def test_dev_freeze_then_all_eight_blocks_and_multiplicity(
    bundle, tmp_path, monkeypatch
):
    """Exercise CLI orchestration and atomic reports. The torch self-test covers real updates."""
    from collections import defaultdict

    monkeypatch.setattr(run, "runtime_versions", lambda: {"torch": "test"})

    trial_log = []

    def deterministic_arms(
        block, arms, model, cfg, batch, on_arm=None, *, schedules=None
    ):
        ev = block["sealed_eval"]
        results = {}
        before = defaultdict(lambda: response(""))
        for f in ev["foils"]:
            for q in f["eval_questions"]:
                before[q] = response(f["orig_answer"])
        for l in ev["locality"]:
            before[l["question"]] = response(l["answer_aliases"][0])
        for arm in dict.fromkeys(("base", *arms)):
            schedule = (schedules or {}).get(arm, run.editor_schedules(cfg)[0])
            trial_log.append((block["block_id"], arm, schedule))
            outputs = before.copy()
            for i, e in enumerate(ev["edits"]):
                if arm != "base" and (
                    arm != "replay_lora" or i == 0 or schedule["steps"] == 192
                ):
                    outputs[e["edit_fact"]["question"]] = response(
                        e["edit_fact"]["answer"]
                    )
                if arm == "rem_sleep_wonm" or (arm == "memit_port" and i in (1, 7)):
                    for q in e["eval_paraphrases"]:
                        outputs[q] = response(e["new_answer"])
            results[arm] = {
                "telemetry": {
                    "model_revision": "fixed",
                    "optimizer_steps": schedule["steps"],
                    "total_update_tokens": 2745,
                    "update_ceiling_tokens": 2745,
                    "effective_lr": schedule["editor_lr"],
                    "wall_seconds": 1.0,
                },
                "score": run.score(ev, outputs, before),
            }
            if on_arm:
                on_arm(results)
        return results

    monkeypatch.setattr(run, "run_block", deterministic_arms)
    args = SimpleNamespace(
        seed=6013,
        data=prep.DEFAULT_OUT_PATH,
        model=run.MODELS[0],
        blocks="dev",
        arms=",".join(run.ARMS),
        batch=1,
        calibration=None,
        adjudications=None,
        exploratory=False,
        out=tmp_path / "dev.json",
    )
    dev = run.execute(args)
    assert dev["seed"] == dev["calibration"]["protocol"]["seed"] == 6013
    assert dev["complete"] and dev["calibration"]["strongest_editor"] == "memit_port"
    assert dev["calibration"]["attempted_configurations_per_arm"]["replay_lora"] == 2
    assert (
        dev["calibration"]["attempted_configurations_per_arm"]["iterative_self_edit"]
        == 1
    )
    locked = run.editor_schedules(run.Protocol())[1]
    assert dev["calibration"]["selected_editor_schedules"]["replay_lora"] == locked
    assert [
        sum(t["atomic_hits_by_origin"].values())
        for t in dev["blocks"]["dev"]["replay_lora"]["telemetry"]["dev_atomic_trials"]
    ] == [1, 12]
    review = review_fixture(bundle)
    args.adjudications = tmp_path / "review.json"
    args.adjudications.write_text(json.dumps(review))
    args.blocks = "0,1,2,3,4,5,6,7"
    args.calibration = args.out
    args.out = tmp_path / "final.json"
    full = run.execute(args)
    assert [s for b, a, s in trial_log if b != "dev" and a == "replay_lora"] == [
        locked
    ] * 8
    assert (
        json.loads(args.out.read_text()) == full
        and full["primary_criteria_met"]
        and full["full_primary_design"]
    )
    assert (
        full["aggregate"]["rem_sleep_wonm"]["n"] == 96
        and full["aggregate"]["rem_sleep_wonm"]["newly_correct"] == 96
    )
    assert full["adjudication_sha256"] == prep.digest(review)
    assert full["paired_tests"]["memit_port"]["holm_p"] == 2 / 128
    args.out = tmp_path / "wrong.json"
    args.batch = 2
    with pytest.raises(ValueError, match="frozen protocol"):
        run.execute(args)
    assert not args.out.exists()
    args.batch = 1
    args.seed += 1
    with pytest.raises(ValueError, match="frozen protocol"):
        run.execute(args)


def test_rowwise_attrition_accounts_for_every_upstream_case(bundle):
    for name, ledger in bundle["attrition"].items():
        decisions = bundle["case_ids_by_edit_outcome"][name]
        ids = [x for group in decisions.values() for x in group]
        assert len(ids) == len(set(ids)) == ledger["raw"]
        assert len(decisions["selected_edits"]) == ledger["selected_edits"]
        assert len(decisions["eligible_unselected"]) == ledger["eligible_unselected"]
    windows = bundle["attrition"]["MQuAKE-Remastered-T"]["between_snapshot_starts"]
    assert windows == dict(
        eligible_rows=1001,
        distinct_changes=48,
        distinct_subjects=42,
        distinct_new_targets=42,
    )


def test_every_grading_template_is_unseen_by_all_editors(bundle):
    blocks = bundle["blocks"]
    public = {
        prep.template_family(s)
        for b in blocks
        for s in prep.public_templates(b["public_input"])
    }
    dev = {
        prep.template_family(s) for s in prep.eval_templates(blocks[0]["sealed_eval"])
    }
    for block in blocks:
        sealed = block["sealed_eval"]
        surfaces = {prep.template_family(s) for s in prep.eval_templates(sealed)}
        assert surfaces.isdisjoint(public)
        if block["block_id"] != "dev":
            assert surfaces.isdisjoint(dev)
        for e in sealed["edits"]:
            q1, q2 = e["eval_paraphrases"]
            assert q1 in e["upstream_paraphrases"]
            assert q2 == prep.second_paraphrase(e, block["block_id"] == "dev")


def test_historical_claims_are_bound_to_origins_dates_and_graph(bundle):
    audit = bundle["snapshot_audit"]
    assert audit["coverage"]["factual_edge_checks"] == 54 * 4 + 54 * 3
    records = deepcopy(audit["edges"])
    first = next(iter(records.values()))
    first[0]["wikidata_timestamp"] = "2024-01-01T00:00:00Z"
    with pytest.raises(ValueError, match="postdates"):
        prep.archive_history(bundle, records)
    first.reverse()
    with pytest.raises(ValueError, match="different factual edges"):
        prep.archive_history(bundle, records)
    b = dict(bundle)
    del b["snapshot_audit"]
    reseal(b)
    with pytest.raises(ValueError, match="Missing historical"):
        prep.verify_production(b)


def test_default_benchmark_rejects_a_resigned_provenance_change(bundle):
    altered = deepcopy(bundle)
    altered["provenance"]["independent_adjudication"] = "complete"
    reseal(altered)
    with pytest.raises(ValueError, match="Frozen official experiment seal"):
        prep.verify_production(altered)
