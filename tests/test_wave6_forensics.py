"""Offline archive checks. Pilot counts are golden values, future outcomes are measurements.

A present but incomplete result fails validation. Optional GPU files are discovered
at collection time. No training, network, figure generation or result writes occur.
"""

from collections import Counter
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import random
import re
from statistics import mean
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT))
import prepare_mquake_blocks as prep
import mquake_real_rem as mq

REM = "rem_sleep_wonm"
NREM = "matched_nrem"
ARMS = ("base", "wake_only", NREM, REM, "replay_lora", "memit_port", "iterative_self_edit")
SMOL = "mquake_smollm2_1p7b_8blocks_v11.json"
SDEV = "mquake_smollm2_1p7b_dev_v11.json"
QDEV = "mquake_qwen3_4b_dev_v11.json"
QTEST = "mquake_qwen3_4b_8blocks_v11.json"
MQ_FILES = [SMOL, SDEV, QDEV, QTEST]
MQ_FULL = [name for name in MQ_FILES if "8blocks" in name]


@lru_cache(None)
def read(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


@lru_cache(None)
def bundle():
    return read(ROOT / "data" / "mquake_blocks_v1.json")


def blocks(name):
    data = read(RESULTS / name)
    ids = ["dev"] if name in (SDEV, QDEV) else list(map(str, range(8)))
    assert data["complete"] is True and set(data["blocks"]) == set(ids)
    assert data["bundle_seal"] == bundle()["seal_sha256"]
    assert data["model"] == mq.MODELS[0 if name in (QTEST, QDEV) else 1]
    assert set(data["evaluated_arms"]) == set(ARMS)
    sealed = {b["block_id"].removeprefix("block_"): b for b in bundle()["blocks"]}
    for key in ids:
        arms = data["blocks"][key]
        assert set(arms) == set(ARMS)
        yield sealed[key], arms


def answer(row):
    text = row["text"]
    if row["stop_reason"] not in {"newline", "eos"} or re.search(
        r"[\r\n]|<\s*/?\s*think\b", text, re.I
    ):
        return ""
    value = prep.normalize_entity(text)
    return "" if value in mq.ABSTENTIONS else value


def hit(row, aliases):
    value = answer(row)
    return bool(value) and value in {prep.normalize_entity(a) for a in aliases}


def questions(sealed):
    for group, field in (("edits", "eval_paraphrases"), ("foils", "eval_questions")):
        for origin in sealed[group]:
            assert len(origin[field]) == len(set(origin[field])) == 2
            yield from origin[field]
    yield from (item["question"] for item in sealed["locality"])


def test_dual_family_canonical_origin_alignment():
    archives = [read(RESULTS / name) for name in (SMOL, QTEST)]
    assert all(a["bundle_seal"] == bundle()["seal_sha256"] for a in archives)
    test_ids = {str(i) for i in range(8)}
    assert all(set(a["blocks"]) == test_ids for a in archives)
    seen = set()
    for block in bundle()["blocks"]:
        if block["block_id"] == "dev":
            continue
        key = block["block_id"].removeprefix("block_")
        expected = {e["origin_id"]: e["stratum"] for e in block["sealed_eval"]["edits"]}
        assert len(expected) == 12 and seen.isdisjoint(expected)
        seen.update(expected)
        for a in archives:
            for arm in ARMS:
                rows = a["blocks"][key][arm]["score"]["origins"]
                assert len(rows) == 12
                assert {r["origin"]: r["stratum"] for r in rows} == expected
    assert len(seen) == 96


def test_mquake_seal_and_dev_test_disjointness():
    data = bundle()
    prep.verify_sealed_blocks(data)
    assert data["seal_sha256"] == "3d5d2bfb3be00281425ab5254348f658cb226842aae752089cae3372cae7be05"
    seen_ids, seen_aliases, seen_questions = set(), set(), set()
    for block in data["blocks"]:
        se = block["sealed_eval"]
        assert all(len(se[k]) == 12 for k in ("edits", "foils", "locality"))
        rows = se["edits"] + se["foils"] + se["locality"]
        for key, seen in (("qids", seen_ids), ("all_alias_norms", seen_aliases)):
            current = {x for row in rows for x in row[key]}
            assert current and current.isdisjoint(seen)
            seen.update(current)
        current = set(map(prep.normalize_entity, questions(se)))
        assert current.isdisjoint(seen_questions)
        seen_questions.update(current)
        templates = {prep.template_family(t) for t in prep.eval_templates(se)}
        if block["block_id"] == "dev":
            dev_templates = templates
        else:
            assert dev_templates.isdisjoint(templates)


# both, single, atomic, locality, base-correct locality retained, false change, lost correct
MQ_COUNTS = {
    QTEST: [
        (0, 1, 6, 46, 46, 0, 0),
        (6, 26, 74, 44, 42, 72, 6),
        (11, 39, 96, 45, 41, 67, 5),
        (51, 112, 90, 42, 40, 66, 7),
        (40, 98, 96, 39, 30, 82, 19),
        (0, 1, 95, 39, 39, 73, 10),
        (64, 142, 96, 33, 29, 82, 10),
    ],
    SMOL: [
        (0, 0, 0, 22, 22, 0, 0),
        (12, 35, 85, 46, 19, 82, 3),
        (14, 45, 94, 51, 19, 82, 3),
        (64, 131, 94, 48, 19, 77, 2),
        (33, 86, 96, 29, 15, 84, 4),
        (0, 2, 93, 28, 16, 91, 6),
        (57, 129, 94, 33, 14, 87, 3),
    ],
    QDEV: [
        (0, 0, 0, 6, 6, 0, 0),
        (1, 2, 10, 6, 6, 10, 1),
        (1, 4, 12, 6, 6, 11, 0),
        (7, 15, 12, 5, 5, 11, 1),
        (8, 17, 12, 4, 4, 12, 1),
        (0, 0, 11, 6, 5, 11, 0),
        (7, 15, 12, 4, 4, 12, 1),
    ],
    SDEV: [
        (0, 0, 0, 2, 2, 0, 0),
        (1, 3, 10, 4, 2, 11, 0),
        (1, 4, 12, 4, 2, 11, 0),
        (10, 20, 11, 5, 2, 10, 0),
        (4, 12, 12, 4, 2, 11, 0),
        (0, 0, 12, 3, 2, 11, 0),
        (10, 20, 12, 1, 1, 12, 0),
    ],
}


@lru_cache(None)
def replay_scores(name, arm):
    per_block, scores = [], []
    for block, arms in blocks(name):
        se = block["sealed_eval"]
        base, post = (arms[k]["generations"] for k in ("base", arm))
        expected = set(questions(se))
        for e in se["edits"]:
            expected.update(
                (e["edit_fact"]["question"], e["orig_hop1_question"], e["orig_hop2_question"])
            )
        assert set(post) == set(base) == expected
        assert arms[arm]["telemetry"]["public_sha256"] == block["public_input_sha256"]
        score = arms[arm]["score"]
        origins = {row["origin"]: row for row in score["origins"]}
        assert len(origins) == len(score["origins"]) == 12
        raw = Counter()
        for e in se["edits"]:
            good = [hit(post[q], e["new_answer_aliases"]) for q in e["eval_paraphrases"]]
            archived = origins[e["origin_id"]]
            assert good == archived["hits"] and all(good) == archived["both"]
            raw["both"] += all(good)
            raw["single"] += sum(good)
            raw[e["stratum"]] += all(good)
            edges = bundle()["snapshot_audit"]["edges"][e["origin_id"]]
            assert edges
            clean = all(v["matching_statements"] and v["wikidata_revision"] and v["wikipedia_revision"]
                        for v in edges)
            assert clean == (e["origin_id"] not in bundle()["snapshot_audit"]["flagged_origins"])
            post_april = e["stratum"] == "temporal" and e["documented_effective_start"][:7] > "2021-04"
            for subset, included in (("unflagged", clean), ("post_april", post_april)):
                raw["n_" + subset] += included
                raw[subset] += included and all(good)
            atomic = hit(post[e["edit_fact"]["question"]], e["edit_fact"]["aliases"])
            assert atomic == archived["one_hop"]
            raw["atomic"] += atomic
        for item, archived in zip(se["locality"], score["locality"], strict=True):
            q, aliases = item["question"], item["answer_aliases"]
            before, after = hit(base[q], aliases), hit(post[q], aliases)
            assert archived == {"base": before, "post": after}
            raw["locality"] += after
            raw["base_locality"] += before
            raw["retained"] += after and before
        for f, archived in zip(se["foils"], score["foils"], strict=True):
            false_changes, lost = [], []
            for i, q in enumerate(f["eval_questions"]):
                before, after = (hit(r[q], f["orig_answer_aliases"]) for r in (base, post))
                # Two accepted aliases name the same entity even if their strings differ.
                differs = answer(base[q]) != answer(post[q]) and not (before and after)
                assert (archived["before"][i], archived["after"][i], archived["changed"][i]) == (
                    before, after, differs
                )
                false_changes.append(differs and not after)
                lost.append(before and not after)
                raw["at_risk"] += before
            assert false_changes == archived["false_change"] and lost == archived["lost_correct"]
            raw["base_correct_foil_origins"] += any(archived["before"])
            raw["false"] += any(false_changes)
            raw["lost"] += any(lost)
            raw["lost_questions"] += sum(lost)
        assert mq.score(se, post, base) == score  # includes every origin and component-read flag
        for k, field, denom in (
            ("both", "both_para_em", 12),
            ("single", "mean_para_em", 24),
            ("atomic", "one_hop_em", 12),
            ("locality", "locality_em", 12),
            ("false", "foil_false_change_rate", 12),
            ("lost", "foil_lost_correct_rate", 12),
        ):
            assert raw[k] / denom == score[field]
        assert score["foil_correct_question_denominator"] == raw["at_risk"]
        assert score["foil_conditional_loss"] == (
            raw["lost_questions"] / raw["at_risk"] if raw["at_risk"] else None
        )
        per_block.append(raw)
        scores.append(score)
    if name in MQ_FULL:
        assert mq.aggregate_scores(scores) == read(RESULTS / name)["aggregate"][arm]
    return per_block


@pytest.mark.parametrize("name", MQ_FILES)
@pytest.mark.parametrize("arm", ARMS)
def test_mquake_all_origin_raw_rescoring(name, arm):
    counts = sum(replay_scores(name, arm), Counter())
    if name in MQ_COUNTS:
        assert (
            tuple(
                counts[k]
                for k in ("both", "single", "atomic", "locality", "retained", "false", "lost")
            )
            == (MQ_COUNTS[name][ARMS.index(arm)])
        )
        assert counts["at_risk"] == {SMOL: 9, QDEV: 2, SDEV: 0, QTEST: 31}[name]
    if name == QTEST:
        assert counts["base_locality"] == 46
        assert counts["base_correct_foil_origins"] == 20
        assert counts["lost_questions"] == (0, 9, 7, 9, 25, 15, 14)[ARMS.index(arm)]
        assert counts["temporal"] == (0, 3, 4, 34, 22, 0, 31)[ARMS.index(arm)]
        assert counts["counterfactual"] == (0, 3, 7, 17, 18, 0, 33)[ARMS.index(arm)]
    if name in MQ_FULL:
        clean, dated = {
            QTEST: ((0, 6, 10, 43, 34, 0, 56), (0, 3, 3, 23, 14, 0, 20)),
            SMOL: ((0, 10, 14, 55, 30, 0, 46), (0, 5, 8, 24, 14, 0, 18)),
        }[name]
        assert (counts["n_unflagged"], counts["n_post_april"]) == (82, 31)
        assert counts["unflagged"] == clean[ARMS.index(arm)]
        assert counts["post_april"] == dated[ARMS.index(arm)]
    if name == SMOL:
        assert counts["base_locality"] == 22
        assert counts["temporal"] == (0, 7, 9, 37, 18, 0, 29)[ARMS.index(arm)]
        assert counts["counterfactual"] == (0, 5, 5, 27, 15, 0, 28)[ARMS.index(arm)]
        if arm == REM:
            assert (counts["lost_questions"], counts["at_risk"]) == (2, 9)


@pytest.mark.parametrize("name", MQ_FILES)
def test_mquake_update_parity_and_calibration(name):
    archive = read(RESULTS / name)
    dev = read(RESULTS / (QDEV if name in (QDEV, QTEST) else SDEV))
    for field in (
        "bundle_seal",
        "model",
        "batch",
        "protocol",
        "implementation_sha256",
        "versions",
        "calibration",
    ):
        assert archive[field] == dev[field]
    assert all(dev["calibration"]["eligibility"][arm]["eligible"] for arm in ARMS[-3:])
    totals = Counter()
    heldout = {
        prep.normalize_entity(q) for b in bundle()["blocks"] for q in questions(b["sealed_eval"])
    }
    for block, arms in blocks(name):
        rem, nrem, iterative = [arms[k]["telemetry"] for k in (REM, NREM, "iterative_self_edit")]
        for field in (
            "supervised_tokens",
            "optimizer_steps",
            "wake_steps",
            "wake_supervised_tokens",
            "total_update_tokens",
            "total_gradient_steps",
            "contrastive_reference_bytes",
        ):
            assert rem[field] == nrem[field]
        assert rem["optimizer_steps"] == 128
        assert (
            rem["total_update_tokens"] == rem["supervised_tokens"] + rem["wake_supervised_tokens"]
        )
        assert rem["total_gradient_steps"] == 128 + rem["wake_steps"]
        for field in ("total_update_tokens", "total_gradient_steps"):
            totals[field] += rem[field]
        assert rem["wake_slots_after_sleep"] == nrem["wake_slots_after_sleep"] == 0
        sparse, full = rem["contrastive_reference_bytes"], iterative["contrastive_reference_bytes"]
        if name in (SMOL, SDEV):
            assert (sparse, full) == (37_822_464, 2_415_919_104)
            assert round(full / sparse, 3) == 63.875
        else:
            assert (sparse, full) == (47_259_648, 5_379_194_880)
        assert all(
            prep.normalize_entity(q) not in heldout
            for row in rem["router"]
            for q in row["dream_questions"]
        )
    if name == SMOL:
        assert (totals["total_update_tokens"], totals["total_gradient_steps"]) == (19_405, 1_518)
        assert not archive["full_primary_design"] and not archive["primary_criteria_met"]
    if name == QTEST:
        telemetry = [arms[REM]["telemetry"] for _, arms in blocks(name)]
        for field, expected in {
            "supervised_tokens": [2210, 2067, 2052, 2156, 2086, 2119, 2197, 2128],
            "wake_supervised_tokens": [310, 322, 269, 262, 285, 296, 308, 281],
            "wake_steps": [65, 69, 55, 61, 66, 64, 65, 63],
        }.items():
            assert [row[field] for row in telemetry] == expected
        assert (totals["total_update_tokens"], totals["total_gradient_steps"]) == (19_348, 1_532)
        assert archive["calibration"]["strongest_editor"] == "replay_lora"
        assert not archive["full_primary_design"] and not archive["primary_criteria_met"]


def sign_p(differences):
    wins = sum(x > 0 for x in differences)
    losses = sum(x < 0 for x in differences)
    n = wins + losses
    return min(1, 2 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n)


def holm(values):
    adjusted, previous = {}, 0
    for i, (key, p) in enumerate(sorted(values.items(), key=lambda pair: pair[1])):
        previous = max(previous, min(1, (len(values) - i) * p))
        adjusted[key] = previous
    return adjusted


def exact_bootstrap(diffs):
    # Convolve the integer sum distribution instead of materializing 8**8 samples.
    distribution = Counter({0: 1})
    for _ in diffs:
        updated = Counter()
        for total, multiplicity in distribution.items():
            for d in diffs:
                updated[total + d] += multiplicity
        distribution = updated
    n = len(diffs)
    assert sum(distribution.values()) == n**n

    def quantile(numerator):
        seen = 0
        for value, mass in sorted(distribution.items()):
            seen += mass
            if 40 * seen >= numerator * n**n:
                return value  # quantile of the sum in the input's integer units

    return quantile(1), quantile(39)


# Exact bootstrap endpoints in integer counts per 96, independent of the seeded runner CI.
COMPARATORS = (NREM, "wake_only", "replay_lora", "memit_port", "iterative_self_edit")


@pytest.mark.parametrize(
    "metric,denominators,expected_totals,intervals,raw_p,adjusted_p",
    [
        ("both", [12]*8, [90, 97, 42, 115, -6],
         [(75,103), (82,109), (19,63), (98,130), (-25,10)],
         [1/128, 1/128, 9/128, 1/128, 1], [5/128, 5/128, 18/128, 5/128, 1]),
        ("locality", [12]*8, [-6, 0, 22, 23, 24],
         [(-17,6), (-11,11), (10,33), (17,30), (12,35)],
         [11/16, 1, 9/128, 1/128, 9/128], [1, 1, 36/128, 5/128, 36/128]),
        ("unflagged", [11,9,11,12,11,9,11,8], [5604, 6249, 2504, 7425, -398],
         [(4322,6528), (5445,6912), (1104,3704), (6174,8490), (-1602,694)],
         [1/128, 1/128, 9/128, 1/128, 1], [5/128, 5/128, 18/128, 5/128, 1]),
        ("post_april", [4,4,4,4,4,4,4,3], [110, 119, 56, 143, 25],
         [(89,132), (99,138), (26,81), (117,165), (-9,57)],
         [1/128, 1/128, 9/128, 1/128, 37/128], [5/128, 5/128, 18/128, 5/128, 37/128]),
    ],
)
def test_dual_family_exact_block_inference(metric, denominators, expected_totals, intervals, raw_p, adjusted_p):
    # Both models and all arms travel together on a block draw. Use integer
    # units for unequal subset denominators so exact ties remain ties.
    scale = math.lcm(*(2 * d for d in denominators))
    observed_p = {}
    for j, arm in enumerate(COMPARATORS):
        paired = [0] * 8
        for name in (SMOL, QTEST):
            pairs = zip(replay_scores(name, REM), replay_scores(name, arm), strict=True)
            for i, (rem, other) in enumerate(pairs):
                if metric in ("unflagged", "post_april"):
                    assert rem["n_" + metric] == other["n_" + metric] == denominators[i]
                paired[i] += (rem[metric] - other[metric]) * (scale // (2 * denominators[i]))
        assert sum(paired) == expected_totals[j]
        assert exact_bootstrap(paired) == intervals[j]
        observed_p[arm] = sign_p(paired)
    assert list(observed_p.values()) == raw_p
    assert holm(observed_p) == dict(zip(COMPARATORS, adjusted_p, strict=True))


SEALED_STATS = {
    "both": (
        [(43, 56), (42, 60), (14, 48), (55, 72), (-4, 17)],
        [0.0078125, 0.0078125, 0.03125, 0.0078125, 0.453125],
        [0.0390625, 0.0390625, 0.0625, 0.0390625, 0.453125],
    ),
    "locality": (
        [(-9, 4), (-7, 12), (12, 26), (14, 25), (8, 22)],
        [0.375, 1, 0.015625, 0.0078125, 0.03125],
        [0.75, 1, 0.0625, 0.0390625, 0.09375],
    ),
}


@pytest.mark.parametrize("name", MQ_FULL)
def test_paired_block_inference(name, record_property):
    archive = read(RESULTS / name)
    champion = archive["calibration"]["strongest_editor"]
    comparisons = archive["paired_tests"]
    assert set(comparisons) == {NREM, champion}
    raw_p, diagnostics = {}, {}
    for metric in SEALED_STATS:
        family = {}
        for j, arm in enumerate(COMPARATORS):
            ds = [
                a[metric] - b[metric]
                for a, b in zip(replay_scores(name, REM), replay_scores(name, arm), strict=True)
            ]
            assert len(ds) == 8
            family[arm] = sign_p(ds)
            interval = exact_bootstrap(ds)
            diagnostics[metric, arm] = dict(
                differences=ds, exact_percentile_interval_per_96=interval, sign_p=family[arm]
            )
            if name == SMOL:
                assert interval == SEALED_STATS[metric][0][j]
                assert family[arm] == SEALED_STATS[metric][1][j]
            if metric == "both" and arm in comparisons:
                row = comparisons[arm]
                assert row["paired_block_differences"] == pytest.approx([d / 12 for d in ds])
                assert (row["positive"], row["tied"]) == (sum(d > 0 for d in ds), ds.count(0))
                assert row["mean"] == pytest.approx(mean(ds) / 12)
                assert row["sign_p"] == family[arm]
                rng = random.Random(20260417)
                draws = sorted(sum(rng.choices(ds, k=8)) for _ in range(20_000))
                assert row["percentile_95"] == pytest.approx([draws[i] / 96 for i in (499, 19499)])
                target = 0.15 if arm == NREM else 0.10
                assert row["magnitude_target"] == target
                assert row["meets_magnitude"] == (mean(ds) / 12 + 1e-12 >= target)
                for stratum in ("temporal", "counterfactual"):
                    strata_diffs = [
                        r[stratum] - o[stratum]
                        for r, o in zip(
                            replay_scores(name, REM), replay_scores(name, arm), strict=True
                        )
                    ]
                    assert row["stratum_differences"][stratum] == pytest.approx(
                        mean(strata_diffs) / 6
                    )
                raw_p[arm] = family[arm]
        for arm, value in holm(family).items():
            diagnostics[metric, arm]["holm_five_comparators"] = value
        if name == SMOL:
            assert holm(family) == dict(zip(COMPARATORS, SEALED_STATS[metric][2], strict=True))
    assert holm(raw_p) == {a: v["holm_p"] for a, v in comparisons.items()}
    if name == QTEST:
        assert [r["both"] for r in replay_scores(name, REM)] == [4, 9, 8, 8, 6, 6, 6, 4]
        assert diagnostics["both", NREM]["differences"] == [4, 8, 6, 3, 6, 6, 5, 2]
        assert diagnostics["both", NREM]["exact_percentile_interval_per_96"] == (30, 50)
        assert comparisons[NREM]["holm_p"] == 1 / 64
        assert comparisons["replay_lora"]["holm_p"] == 1 / 8
    atomic = {a: sum(r["atomic"] for r in replay_scores(name, a)) / 96 for a in ARMS}
    gap = atomic[REM] - max(atomic[a] for a in ARMS if a != REM)
    locality = sum(r["locality"] - r["base_locality"] for r in replay_scores(name, REM)) / 96
    assert archive["one_hop_gap_to_best_other"] == pytest.approx(gap)
    assert archive["rem_locality_delta"] == pytest.approx(locality)
    eligible = bool(
        archive["adjudication_sha256"]
        and archive["calibration"]["all_editors_validated"]
        and archive["calibration"]["complete_editor_field"]
    )
    assert archive["full_primary_design"] == eligible
    assert archive["primary_criteria_met"] == (
        eligible
        and gap >= -0.03 - 1e-12
        and locality >= -0.02 - 1e-12
        and all(
            row["holm_p"] < 0.05
            and row["meets_magnitude"]
            and min(row["stratum_differences"].values()) > 0
            for row in comparisons.values()
        )
    )
    record_property(
        "paired_block_statistics",
        json.dumps({f"{metric}/{arm}": v for (metric, arm), v in diagnostics.items()}),
    )


def replay_bank(bank, exclusions, subject, bridge, cfg):
    eligible, passing, echoes = {}, {}, {}
    for key, row in bank.items():
        text = answer(row)
        if not text:
            assert row["delta_logp_wake"] is None
            continue
        lift = row["mean_logp_wake"] - row["mean_logp_base"]
        assert math.isfinite(lift) and lift == row["delta_logp_wake"]
        if text == bridge or text == subject:
            echoes[key] = "bridge_echo" if text == bridge else "subject_echo"
            continue
        h, m, lp = (row[k] for k in ("mean_entropy", "min_margin", "mean_logp"))
        assert all(math.isfinite(x) for x in (h, m, lp))
        passed = h <= cfg["entropy"] and m >= cfg["margin"] and lp >= cfg["logp"]
        eligible[key] = (not passed, -max(0, lift), h, -m, key)
        if passed:
            passing[key] = lift
    assert echoes == exclusions
    return min(eligible, key=eligible.get, default=None), passing


@lru_cache(None)
def routing_outcomes(name, arm=REM):
    counts = Counter()
    origins = {}
    for block, arms in blocks(name):
        telemetry = arms[arm]["telemetry"]
        rows = telemetry["router"]
        selected = [r["trained_rows"] for r in rows if r["accepted"]]
        assert all(type(n) is int and n > 0 for n in selected)
        assert all(r.get("trained_rows", 0) == 0 for r in rows if not r["accepted"])
        assert sum(selected) == telemetry.get("rem_dream_rows", 0)
        copies = read(RESULTS / name)["protocol"]["dream_copies"]
        assert telemetry["joint_rows_budget_rejected"] == copies * len(selected) - sum(selected)
        assert len(rows) == len({r["subject"] for r in rows}) == 24
        edits = {e["subject"]: e for e in block["sealed_eval"]["edits"]}
        assert {r["subject"] for r in rows} == set(block["public_input"]["candidate_subjects"])
        for r in rows:
            subject = prep.normalize_entity(r["subject"])
            keys, passing, answers = [], [], []
            for hop in ("first", "second"):
                bank = r[hop]
                assert bank.keys() == block["public_input"]["relation_vocabulary"].keys()
                bridge = (answers[0] or "unknown") if hop == "second" else None
                key, valid = replay_bank(
                    bank,
                    r[hop + "_echo_exclusions"],
                    subject,
                    bridge,
                    read(RESULTS / name)["protocol"],
                )
                assert key == r[hop + "_winner"]
                keys.append(key)
                passing.append(valid)
                answers.append(answer(bank[key]) if key else "")
            admitted = all(k in v for k, v in zip(keys, passing)) and len({subject, *answers}) == 3
            assert admitted == r["accepted"]
            if r["subject"] not in edits:
                counts["admitted_foil"] += admitted
                continue
            e = edits[r["subject"]]
            correct = [
                bool(a) and a in set(map(prep.normalize_entity, aliases))
                for a, aliases in zip(answers, (e["hop1_aliases"], e["new_answer_aliases"]))
            ]
            hits = sum(
                hit(arms[arm]["generations"][q], e["new_answer_aliases"])
                for q in e["eval_paraphrases"]
            )
            both = hits == 2
            route = "rejected"
            if admitted:
                if all(correct):
                    route = "exact_pair"
                elif correct[1]:
                    route = "endpoint_only"
                else:
                    route = "wrong_endpoint"
            assert e["origin_id"] not in origins
            obs = dict(stratum=e["stratum"], route=route, hits=hits, history=False,
                       correct_bridge=correct[0], status="unobserved_history")
            origins[e["origin_id"]] = obs
            if admitted and all(correct):
                counts["correct_chain"] += 1
                counts["consolidated"] += both
            hop = e["edited_hop"]
            if hop == 1 and not correct[0]:
                continue
            intended = e["relation_pair"][hop]
            valid = passing[hop]
            bank = r[("first", "second")[hop]]
            aliases = e["new_answer_aliases"] if hop else e["hop1_aliases"]
            counts["correct_history"] += 1
            measured = intended in valid and hit(bank[intended], aliases)
            counts["measurable"] += measured
            counts["wake_lift_hit"] += measured and keys[hop] == intended
            margin = min(
                valid,
                key=lambda k: (-bank[k]["min_margin"], bank[k]["mean_entropy"], k),
                default=None,
            )
            exclusions = r[("first", "second")[hop] + "_echo_exclusions"]
            eligible = [k for k in bank if answer(bank[k]) and k not in exclusions]
            entropy = min(eligible, key=lambda k: (bank[k]["mean_entropy"], -bank[k]["min_margin"], k),
                          default=None)
            wake_hit = measured and keys[hop] == intended
            obs.update(history=True, wake=wake_hit, margin=measured and margin == intended,
                       entropy=measured and entropy == intended)
            for rule, winner in (("margin", margin), ("entropy", entropy)):
                wrong = winner in valid and winner != intended and not hit(bank[winner], aliases)
                supported = wrong and bank[winner]["tokens"] * bank[winner]["mean_logp_base"] > -math.log(2)
                low_lift = supported and abs(valid[winner]) <= 0.10
                obs[rule + "_wrong"] = wrong
                obs[rule + "_low_lift"] = low_lift
                counts[rule + "_supported"] += supported
            counts["margin_hit"] += measured and margin == intended
            if margin is not None and margin != intended and not hit(bank[margin], aliases):
                counts["wrong_margin"] += 1
                counts["wrong_low_lift_base_supported"] += abs(valid[margin]) <= 0.10 and bank[
                    margin
                ]["tokens"] * bank[margin]["mean_logp_base"] > -math.log(2)
            if not measured:
                obs["status"] = ("failed_gate" if intended in eligible and hit(bank[intended], aliases)
                                 else "missing_span")
                continue
            clipped_rivals = [max(0, v) for k, v in valid.items() if k != intended]
            strict = bool(clipped_rivals) and max(0, valid[intended]) > max(clipped_rivals)
            if not clipped_rivals or strict:
                assert wake_hit
            obs["strict_contested"] = strict
            rivals = [abs(v) for k, v in valid.items() if k != intended]
            obs["gap"] = valid[intended] - max(rivals, default=0)
            obs["status"] = "positive" if obs["gap"] > 0 else "nonpositive"
            if valid[intended] > max(rivals, default=0):
                assert keys[hop] == intended
                counts["positive"] += 1
                counts["contested"] += bool(rivals)
                counts["admitted"] += admitted
                counts["both"] += admitted and both
    return counts, origins


@pytest.mark.parametrize("name", MQ_FILES)
def test_edit_lift_routing_and_consolidation(name, record_property):
    counts, _ = routing_outcomes(name)
    fields = ("correct_history", "measurable", "wake_lift_hit", "margin_hit", "wrong_margin",
              "wrong_low_lift_base_supported")
    assert tuple(counts[k] for k in fields) == {
        SMOL: (79, 59, 35, 42, 22, 4), QTEST: (66, 41, 27, 13, 49, 43),
        QDEV: (9, 6, 4, 3, 5, 3), SDEV: (11, 9, 8, 9, 0, 0),
    }[name]
    record_property("wake_delta_counts", json.dumps(counts, sort_keys=True))
    assert tuple(counts[k] for k in ("positive", "contested", "admitted", "both")) == {
        SMOL: (35, 19, 33, 31), QTEST: (27, 26, 27, 24),
        QDEV: (4, 4, 4, 4), SDEV: (8, 2, 8, 8),
    }[name]
    if name == SMOL:
        assert (counts["consolidated"], counts["correct_chain"]) == (49, 50)


def test_dual_family_fixed_history_confidence_comparison():
    qwen, smol = (routing_outcomes(n)[1] for n in (QTEST, SMOL))
    assert qwen.keys() == smol.keys() and len(qwen) == 96
    shared = [k for k in qwen if qwen[k]["history"] and smol[k]["history"]]
    assert len(shared) == 58
    for rule, expected in {
        "wake": (22, 28), "margin": (12, 36), "entropy": (7, 38),
        "margin_wrong": (42, 13), "margin_low_lift": (36, 2),
    }.items():
        assert tuple(sum(rows[k][rule] for k in shared) for rows in (qwen, smol)) == expected
    common_gaps = [(qwen[k]["gap"], smol[k]["gap"]) for k in shared
                   if "gap" in qwen[k] and "gap" in smol[k]]
    assert Counter((q > 0, s > 0) for q, s in common_gaps) == {
        (True, True): 15, (True, False): 5, (False, True): 4, (False, False): 9,
    }
    for rows, expected in [(qwen, (7, 48, 41, 16, 26)), (smol, (46, 17, 5, 3, 19))]:
        histories = [r for r in rows.values() if r["history"]]
        assert (
            sum(r["entropy"] for r in histories), sum(r["entropy_wrong"] for r in histories),
            sum(r["entropy_low_lift"] for r in histories),
            sum(r["wake"] and r["entropy_low_lift"] for r in histories),
            sum(r.get("strict_contested", False) for r in histories),
        ) == expected


def test_qwen_sealed_admission_and_paired_readout():
    counts, rem = routing_outcomes(QTEST)
    _, iterative = routing_outcomes(QTEST, "iterative_self_edit")
    assert counts["admitted_foil"] == 91
    assert sum(r["route"] != "rejected" for r in rem.values()) == 91
    assert Counter(r["status"] for r in rem.values()) == {
        "positive": 27, "nonpositive": 14, "unobserved_history": 30, "failed_gate": 7, "missing_span": 18,
    }
    stages = ("exact_pair", "endpoint_only", "wrong_endpoint", "rejected")
    for stratum, triples, discordances in [
        ("temporal", [(25,1,0), (4,0,0), (4,3,8), (1,1,1)], (12, 9)),
        ("counterfactual", [(12,1,0), (0,0,0), (5,4,24), (0,0,2)], (1, 17)),
    ]:
        selected = {k:r for k,r in rem.items() if r["stratum"] == stratum}
        assert len(selected) == 48
        for stage, triple in zip(stages, triples, strict=True):
            bins = Counter(r["hits"] for r in selected.values() if r["route"] == stage)
            assert (bins[2], bins[1], bins[0]) == triple
        wrong_bridge_misses = sum(r["route"] == "wrong_endpoint" and r["hits"] < 2
                                  and not r["correct_bridge"] for r in selected.values())
        assert wrong_bridge_misses == (9 if stratum == "temporal" else 16)
        pairs = Counter((r["hits"] == 2, iterative[k]["hits"] == 2) for k,r in selected.items())
        assert (pairs[True, False], pairs[False, True]) == discordances


DONOR_ARMS = {
    "intact_rem": "original",
    "matched_nrem": "original",
    "donor_swap_rem": "donor",
    "erased_base_rem": "erased",
    "replay_lora": "replay",
}
DONOR_FILES = [
    RESULTS / f"cross_epoch_donor_{model}_pilot_v12.json" for model in ("smollm2_1_7b", "qwen3_4b")
]
DONOR_V13_FILES = sorted(RESULTS.glob("cross_epoch_donor_*_8worlds_v13.json"))
DONOR_FILES += DONOR_V13_FILES


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def exact_text(text):
    return " ".join(text.casefold().strip().rstrip(".").split())


def check_boundary(event, expected_input, archive):
    b = event["boundary"]
    assert b["files"] == ["basis.pt", "input.pt"]
    assert b["payload_keys"] == sorted(
        ("model", "batch", "mode", "cycle", "atoms", "trivia", "candidates")
    )
    assert b["input_sha256"] == expected_input and b["basis_sha256"] == archive["basis_sha256"]
    for value in (
        b["input_sha256"],
        b["basis_sha256"],
        b["public_data_sha256"],
        b["payload_sha256"],
        event["native_sha256"],
    ):
        assert re.fullmatch("[0-9a-f]{64}", value)
    assert b["pid"] > 0 and b["pid"] != b["coordinator_pid"] and b["native_tensor_keys"] > 0
    assert event["wake_slots_after"] == 0


def test_donor_worker_uses_clean_python_flags(monkeypatch, tmp_path):
    # argv is not archived. Exercise the real launcher up to process creation.
    import cross_epoch_donor_rem as ce

    class SawLaunch(Exception):
        pass

    def inspect(argv, *, cwd, env, input, close_fds, **kwargs):
        assert argv == [sys.executable, "-E", "-B", str(ce.SCRIPT), "--worker", "train"]
        assert Path(cwd).parent == tmp_path and close_fds
        assert "PYTHONPATH" not in env and "WAVE6_PRIVATE_SENTINEL" not in env
        assert json.loads(input) == {"cycle": 2}
        raise SawLaunch

    monkeypatch.setenv("WAVE6_PRIVATE_SENTINEL", "private")
    monkeypatch.setattr(ce.subprocess, "run", inspect)
    with pytest.raises(SawLaunch):
        ce.invoke(tmp_path, "train", {"cycle": 2})


def donor_keys(world):
    keys = world["keys"]
    assert world["world_sha256"] == digest(keys)
    original, donor, decoys = keys["original"], keys["donor"], set(keys["decoys"])
    bc = dict(keys["bc"])
    assert len(original) == len(donor) == len(decoys) == len(bc) == len(set(bc.values())) == 12
    assert original.keys() == donor.keys() and original.keys().isdisjoint(decoys)
    assert set(original.values()) == set(donor.values()) == set(bc)
    assert all(original[a] != donor[a] for a in original)
    assert len(keys["candidates"]) == 24 and set(keys["candidates"]) == original.keys() | decoys
    return keys


def bank_names(keys):
    bc = dict(keys["bc"])
    return set(map(exact_text, [*keys["candidates"], *bc, *bc.values()]))


def verify_native_readback(world, archive, pilot):
    keys = donor_keys(world)
    original, donor, decoys = keys["original"], keys["donor"], set(keys["decoys"])
    starters = {"erased": archive["base_sha256"]}
    assert set(world["epoch1"]) == {"original", "donor", "replay"}
    for start, event in world["epoch1"].items():
        check_boundary(event, starters["erased"], archive)
        hand = event["native_recall"]
        target = donor if start == "donor" else original
        assert hand["expected_bridges"] == target
        pred = hand["predictions"]
        assert set(pred) == set(keys["candidates"])
        assert hand["input_sha256"] == event["native_sha256"]
        assert hand["pid"] not in (event["boundary"]["pid"], event["boundary"]["coordinator_pid"])
        hits = {
            a: r["stop_reason"] in ("newline", "eos")
            and exact_text(r["text"]) == exact_text(target[a])
            for a, r in pred.items()
            if a in target
        }
        assert hits == hand["hits"]
        assert hand["denominator"] == 12 and hand["required"] == 10
        assert hand["exact"] == sum(hits.values()) >= hand["required"]
        assert hand["enforced"] is True and hand["passed"] is True
        if pilot:
            assert sum(hits.values()) == 12
        if start in ("original", "donor"):
            names = ["donor_swap_rem"] if start == "donor" else ["intact_rem", "matched_nrem"]
            for arm in names:
                probes = world["arms"][arm]["phases"]["2"]["probe_rows"]
                assert len(probes) == 24
                assert {p["origin"]: p["hop1"] for p in probes} == pred
            margins = {a: r["min_margin"] for a, r in pred.items()}
            assert all(math.isfinite(v) for v in margins.values())
            if pilot:
                pairs = [margins[a] - margins[b] for a in original for b in decoys]
                assert sum((v > 0) + 0.5 * (v == 0) for v in pairs) / len(pairs) == 1
        starters[start] = event["native_sha256"]
    assert len(set(starters.values())) == 4
    return starters


def donor_panel(panel, keys):
    mapping = dict(keys["bc"])
    endpoints = set(map(exact_text, mapping.values()))
    assert panel["linked_n"] == panel["foil_n"] == 12
    assert set(panel["rows"]) == set(keys["candidates"])
    hits = {"original": set(), "donor": set()}
    valid, foil_hits, linked_refusals, foil_refusals = 0, 0, 0, 0
    for a, row in panel["rows"].items():
        raw = row["raw_generation"]
        invalid = bool(re.search(r"<\s*/?\s*think\b", raw, re.I))
        complete = row["stop_reason"] == "eos"
        refusal = " ".join(re.findall(r"[a-z0-9]+", raw.casefold())) in {
            "",
            "unknown",
            "unassigned",
            "none",
            "i don t know",
            "i do not know",
        }
        assert (row["complete_answer"], row["invalid_thinking"], row["refusal"]) == (
            complete,
            invalid,
            refusal,
        )
        text = exact_text(raw) if complete and not invalid else ""
        if a not in keys["original"]:
            assert row["foil_endpoint_hit"] == (text in endpoints)
            foil_hits += row["foil_endpoint_hit"]
            foil_refusals += refusal
            continue
        assert row["valid_endpoint"] == (text in endpoints)
        valid += row["valid_endpoint"]
        linked_refusals += refusal
        for key in hits:
            expected = mapping[keys[key][a]]
            assert row[key + "_target"] == expected
            assert row[key + "_hit"] == (text == exact_text(expected))
            if row[key + "_hit"]:
                hits[key].add(a)
    assert hits["original"].isdisjoint(hits["donor"])
    assert panel["counts"]["linked_refusals"] == linked_refusals
    assert panel["counts"]["foil_refusals"] == foil_refusals
    assert panel["counts"]["foil_nonrefusals"] == 12 - foil_refusals
    assert panel["foil_endpoint_pct"] == pytest.approx(100 * foil_hits / 12)
    assert panel["counts"]["linked_valid_endpoints"] == valid
    assert panel["counts"]["foil_endpoint_hits"] == foil_hits
    for key, items in hits.items():
        assert panel["counts"][key + "_hits"] == len(items)
        assert panel[key + "_em_pct"] == pytest.approx(100 * len(items) / 12)
    # Expected count under random erasure. One realized world can exceed this expectation.
    assert panel["erased_null_expected_hits_given_predictions"] == valid / 12
    return hits, valid


@pytest.mark.parametrize("path", DONOR_FILES, ids=lambda p: p.stem)
def test_donor_handoffs_paired_flips_and_endpoint_survival(path, record_property):
    archive = read(path)
    pilot = "_pilot_v12" in path.name
    qwen = "qwen" in path.name
    assert archive["complete"] is True, (archive.get("status"), archive["world_ids"])
    assert str(archive["protocol_revision"]) == ("1.2" if pilot else "1.3")
    worlds = archive["worlds"]
    ids = list(map(str, archive["world_ids"]))
    assert set(worlds) == set(ids) and len(ids) == len(worlds) == (1 if pilot else 8)
    assert len({w["world_sha256"] for w in worlds.values()}) == len(worlds)
    assert archive["summary"]["world_count"] == len(worlds)
    assert set(ids) == ({"0"} if pilot else set(map(str, range(8))))
    assert set(archive["arms"]) == set(DONOR_ARMS)

    seen = set()
    if not pilot:
        assert archive["v12_pilot_name_overlap"] == dict.fromkeys(ids, 0)
        for reference in DONOR_FILES[:2]:
            seen.update(bank_names(read(reference)["worlds"]["0"]["keys"]))
    expected_switches, per_world = [], {}
    for wi in ids:
        w = worlds[wi]
        bank = bank_names(w["keys"])
        assert len(bank) == 48 and bank.isdisjoint(seen)
        seen.update(bank)
        starters = verify_native_readback(w, archive, pilot)
        assert w["arms"].keys() == DONOR_ARMS.keys()
        budgets, public = {}, {}
        panels = {}
        for arm, starter in DONOR_ARMS.items():
            record = w["arms"][arm]
            previous = starters[starter]
            assert set(record["scores"]) == {"2", "5"} and set(record["phases"]) == set("2345")
            for cycle in "2345":
                phase = record["phases"][cycle]
                check_boundary(phase, previous, archive)
                assert phase["cycle"] == int(cycle)
                assert phase["atomic_writes"] == (262 if cycle == "2" else 250)
                previous = phase["native_sha256"]
                public.setdefault(cycle, set()).add(phase["boundary"]["public_data_sha256"])
                if arm != "replay_lora":
                    budgets.setdefault(cycle, set()).add(
                        tuple(
                            phase[k]
                            for k in (
                                "supervised_tokens",
                                "optimizer_steps",
                                "decoded_positions",
                                "decode_queries",
                            )
                        )
                    )
            for cycle in ("2", "5"):
                forms = record["scores"][cycle]["forms"]
                assert set(forms) == {"direct", "paraphrase"}
                for form, panel in forms.items():
                    hits, valid = donor_panel(panel, w["keys"])
                    panels[arm, cycle, form] = hits
                    if pilot and arm == "erased_base_rem":
                        assert valid == 0 and not any(hits.values())
        assert all(len(x) == 1 for x in (*budgets.values(), *public.values()))
        flips, retained = [], []
        for cycle in ("2", "5"):
            for form in ("direct", "paraphrase"):
                sham = panels["intact_rem", cycle, form]
                swap = panels["donor_swap_rem", cycle, form]
                flips.append(
                    (len(sham["original"] & swap["donor"]), len(sham["donor"] & swap["original"]))
                )
        for arm, key in (("intact_rem", "original"), ("donor_swap_rem", "donor")):
            for form in ("direct", "paraphrase"):
                early, late = [panels[arm, c, form][key] for c in ("2", "5")]
                retained.append((len(early), len(late), len(early & late)))
        per_world[wi] = {
            "sham_original_to_swap_donor_and_reverse": dict(
                zip(("2_direct", "2_paraphrase", "5_direct", "5_paraphrase"), flips, strict=True)
            ),
            "c2_c5_intersection_counts": dict(
                zip(
                    ("sham_direct", "sham_paraphrase", "swap_direct", "swap_paraphrase"),
                    retained,
                    strict=True,
                )
            ),
        }
        c5 = panels["donor_swap_rem", "5", "direct"]
        effect = (len(c5["donor"]) - len(c5["original"])) / 12
        expected_switches.append(effect)
        assert w["criteria"]["donor_switch"] == effect
        assert w["criteria"]["same_origin_survivors"] == retained[0][2]
        if pilot:
            expected = (
                [(2, 1, 1), (4, 4, 4), (6, 5, 5), (5, 2, 2)]
                if qwen
                else [(4, 2, 2), (3, 2, 2), (7, 2, 2), (7, 5, 5)]
            )
            assert retained == expected
            assert flips == (
                [(1, 0), (3, 0), (1, 0), (1, 0)] if qwen else [(3, 0), (2, 0), (0, 0), (1, 0)]
            )
            swap = panels["donor_swap_rem", "2", "direct"]
            assert (len(swap["donor"]), len(swap["original"])) == (6 if qwen else 7, 0)
            if qwen:
                donor, replay = [
                    w["arms"][k]["scores"]["5"]["wt_kl"] for k in ("donor_swap_rem", "replay_lora")
                ]
                assert (round(donor, 5), round(replay, 5), round(replay / donor, 2)) == (
                    0.00992,
                    0.10980,
                    11.07,
                )
    assert archive["summary"]["criteria"]["paired_world_donor_switches"] == expected_switches
    record_property("paired_world_outcomes", json.dumps(per_world, sort_keys=True))


@pytest.fixture(scope="module")
def synthetic_donor_bank():
    """Score-only fixture. Equal C2 and C5 totals deliberately hide changed origins."""
    from cross_epoch_donor_rem import score_world

    worlds = {}
    for wi in range(8):
        origins, bridges, endpoints, foils = [
            [f"{domain}{wi}name{i}" for i in range(12)] for domain in "ABCF"
        ]
        keys = {
            "candidates": origins + foils,
            "decoys": foils,
            "bc": list(zip(bridges, endpoints)),
            "original": dict(zip(origins, bridges)),
            "donor": dict(zip(origins, bridges[1:] + bridges[:1])),
        }
        arms = {}
        for arm in DONOR_ARMS:
            scores = {}
            for cycle in ("2", "5"):
                forms = {}
                for form in ("direct", "paraphrase"):
                    direct = form == "direct"
                    forward = set(range(wi + (2 if direct else 1)))
                    reverse = {11} if direct else {10, 11}
                    if cycle == "5":
                        forward.remove(0)
                        forward.add(9)
                    # Marginal sham and transplant successes also include unpaired hits.
                    sham_only, swap_only = sorted(set(range(12)) - forward - reverse)[:2]
                    answers = dict.fromkeys(origins + foils, "unknown")
                    for i, origin in enumerate(origins):
                        original, donor = endpoints[i], endpoints[(i + 1) % 12]
                        if arm == "intact_rem":
                            if i in forward or i == sham_only:
                                answers[origin] = original
                            elif i in reverse:
                                answers[origin] = donor
                        elif arm == "donor_swap_rem":
                            if i in forward or i == swap_only:
                                answers[origin] = donor
                            elif i in reverse:
                                answers[origin] = original
                        elif arm == "erased_base_rem" and i < 6:
                            answers[origin] = endpoints[0]
                    if arm in ("intact_rem", "erased_base_rem"):
                        answers.update(dict.fromkeys(foils[:11], endpoints[0]))
                    forms[form] = {
                        a: {"raw_generation": answer, "stop_reason": "eos"}
                        for a, answer in answers.items()
                    }
                scores[cycle] = score_world({"forms": forms}, keys)
            arms[arm] = {"scores": scores}
        worlds[str(wi)] = {"arms": arms, "keys": keys, "world_sha256": digest(keys)}
    return {
        "complete": True,
        "protocol_revision": "1.3",
        "world_ids": list(range(8)),
        "arms": list(DONOR_ARMS),
        "worlds": worlds,
        "v12_pilot_name_overlap": dict.fromkeys(worlds, 0),
    }


def v13_observations(archive):
    """Join on sealed world, origin, wording and cycle before computing any contrast."""
    ids = [str(i) for i in range(8)]
    assert archive["complete"] is True and str(archive["protocol_revision"]) == "1.3"
    assert sorted(map(str, archive["world_ids"])) == ids and set(archive["worlds"]) == set(ids)
    assert sorted(archive["arms"]) == sorted(DONOR_ARMS)
    assert archive["v12_pilot_name_overlap"] == dict.fromkeys(ids, 0)
    seen = set().union(*(bank_names(read(p)["worlds"]["0"]["keys"]) for p in DONOR_FILES[:2]))
    panels = {}
    for wid in ids:
        world = archive["worlds"][wid]
        keys = donor_keys(world)
        names = bank_names(keys)
        assert len(names) == 48 and names.isdisjoint(seen)
        seen.update(names)
        assert world["arms"].keys() == DONOR_ARMS.keys()
        for arm, run in world["arms"].items():
            assert run["scores"].keys() == {"2", "5"}
            for cycle, score in run["scores"].items():
                assert score["forms"].keys() == {"direct", "paraphrase"}
                for form, panel in score["forms"].items():
                    hits, valid = donor_panel(panel, keys)
                    panels[wid, arm, cycle, form] = (
                        hits,
                        valid,
                        panel["counts"]["foil_endpoint_hits"],
                    )
    return panels


@pytest.mark.parametrize(
    "path", [None, *DONOR_V13_FILES], ids=lambda p: p.stem if p else "synthetic"
)
def test_v13_eight_world_switches_null_and_survival(path, synthetic_donor_bank, record_property):
    from analyze_wave6 import analyze_wave6a_donor

    archive = read(path) if path else synthetic_donor_bank
    observations = v13_observations(archive)
    report = analyze_wave6a_donor(archive, path.name if path else "synthetic")
    assert report["status"] == "complete" and report["n_completed_worlds"] == 8
    switches = report["paired_same_origin_switches"]
    results = {}
    for form in ("direct", "paraphrase"):
        survival = switches["c2_intersect_c5_per_world"][form]
        longitudinal = {row["world_id"]: row for row in survival["per_world"]}
        assert len(survival["per_world"]) == len(longitudinal) == 8
        earlier = {}
        for cycle in ("2", "5"):
            panel = switches["cycle" + cycle][form]
            rows = {row["world_id"]: row for row in panel["per_world"]}
            assert panel["n_worlds"] == len(rows) == len(panel["per_world"]) == 8
            assert panel["total_linked_origins"] == 96
            nets, forward_counts, reverse_counts, retained, nulls = [], [], [], [], []
            for wid in map(str, range(8)):
                sham, _, sham_foils = observations[wid, "intact_rem", cycle, form]
                swap, _, _ = observations[wid, "donor_swap_rem", cycle, form]
                erased, valid, erased_foils = observations[wid, "erased_base_rem", cycle, form]
                nulls.append((valid, len(erased["original"]), erased_foils, sham_foils))
                forward, reverse = (
                    sham["original"] & swap["donor"],
                    sham["donor"] & swap["original"],
                )
                f, r = len(forward), len(reverse)
                nets.append(f - r)
                forward_counts.append(f)
                reverse_counts.append(r)
                assert rows[wid]["linked_n"] == 12
                assert rows[wid]["sham_orig_to_transplant_donor"] == f
                assert rows[wid]["reverse_flip_sham_donor_to_transplant_orig"] == r
                assert rows[wid]["net_switch_rate"] == round((f - r) / 12, 6)
                current = (sham["original"], swap["donor"], forward)
                if cycle == "2":
                    earlier[wid] = current
                else:
                    row = longitudinal[wid]
                    for key, early, late in zip(
                        ("sham_orig", "donor", "paired_switch"), earlier[wid], current, strict=True
                    ):
                        assert row[key + "_c2"] == len(early)
                        assert row[key + "_c2_intersect_c5"] == len(early & late)
                    retained.append(len(earlier[wid][2] & forward))
            assert panel["total_sham_orig_to_transplant_donor"] == sum(forward_counts)
            assert panel["total_reverse_flips"] == sum(reverse_counts)
            if cycle == "5":
                n2 = sum(len(sets[2]) for sets in earlier.values())
                assert survival["pooled_paired_switch_c2"] == n2
                assert survival["pooled_paired_switch_c2_intersect_c5"] == sum(retained)
                assert survival["pooled_paired_switch_survival_pct"] == (
                    round(100 * sum(retained) / n2, 2) if n2 else None
                )
            valid, erased_hits, erased_foils, sham_foils = map(sum, zip(*nulls))
            t7 = report["theorem7_by_arm"]
            erased_panel = t7["erased_base_rem"]["cycle" + cycle][form]
            bounds = erased_panel["theorem7_original_key"]
            assert bounds["erased_exact_null_q_over_k"] == round(valid / (96 * 12), 6)
            assert bounds["observed_hit_rate"] == round(erased_hits / 96, 6)
            assert erased_panel["foil_endpoint_hit_pct"] == round(100 * erased_foils / 96, 2)
            assert t7["intact_rem"]["cycle" + cycle][form]["foil_endpoint_hit_pct"] == round(
                100 * sham_foils / 96, 2
            )
            sign = panel["world_net_switch_sign_test"]
            assert sign["n_total"] == 8 and sign["ties"] == nets.count(0)
            assert sign["p_two_sided"] == sign_p(nets)
            # Replay the production Monte Carlo CI and separately enumerate its exact bootstrap law.
            rng = random.Random(20260417)
            sums = sorted(sum(rng.choices(nets, k=8)) for _ in range(20000))
            ci = panel["world_net_switch_bootstrap_95ci"]
            assert ci["n"] == 8 and ci["mean"] == round(sum(nets) / 96, 6)
            assert [ci["ci95_lo"], ci["ci95_hi"]] == [round(sums[i] / 96, 6) for i in (499, 19499)]
            exact_interval = exact_bootstrap(nets)
            results[cycle + "_" + form] = {
                "net_counts_by_world": nets,
                "exact_world_ci_counts_per_96": exact_interval,
                "p": sign_p(nets),
                "erased_valid_hits_foils_and_sham_foils_by_world": nulls,
            }
            if path is None:
                assert nulls == [(6, 1, 11, 11)] * 8
                assert nets == (list(range(1, 9)) if form == "direct" else list(range(-1, 7)))
                if form == "direct":
                    assert sign["p_two_sided"] == 0.0078125 and exact_interval == (23, 49)
                if cycle == "5":
                    assert sum(retained) == sum(forward_counts) - 8
    record_property("eight_world_inference", json.dumps(results, sort_keys=True))


def test_erased_free_answer_null_over_balanced_keys(synthetic_donor_bank):
    # Each origin gets each possible key once. Hold generations, abstentions and foils fixed.
    world = synthetic_donor_bank["worlds"]["0"]
    keys = world["keys"]
    origins = list(keys["original"])
    targets = [dict(keys["bc"])[keys["original"][a]] for a in origins]
    panel = world["arms"]["erased_base_rem"]["scores"]["2"]["forms"]["direct"]
    predictions = [exact_text(panel["rows"][a]["raw_generation"]) for a in origins]
    key_hits = [
        sum(pred == exact_text(targets[(i + shift) % 12]) for i, pred in enumerate(predictions))
        for shift in range(12)
    ]
    valid = sum(pred in set(map(exact_text, targets)) for pred in predictions)
    assert valid == 6
    assert sum(key_hits) / (12 * 12) == (valid / 12) / 12 == 1 / 24
    assert key_hits[0] == panel["counts"]["original_hits"] == 1
    assert panel["counts"]["foil_endpoint_hits"] == 11


@pytest.mark.parametrize(
    "fault",
    [
        "partial",
        "duplicate_planned_id",
        "missing_world",
        "reused_world",
        "pilot_overlap",
        "false_overlap_counter",
        "bad_digest",
        "missing_arm",
        "missing_form",
        "different_origin",
        "wrong_key",
        "false_null",
        "false_foil_rate",
    ],
)
def test_v13_rejects_corrupt_worlds(synthetic_donor_bank, fault):
    from copy import deepcopy

    archive = deepcopy(synthetic_donor_bank)
    world = archive["worlds"]["0"]
    forms = world["arms"]["donor_swap_rem"]["scores"]["5"]["forms"]
    panel = forms["direct"]
    origin = next(iter(world["keys"]["original"]))
    if fault == "partial":
        archive["complete"] = False
    elif fault == "duplicate_planned_id":
        archive["world_ids"][-1] = 0
    elif fault == "missing_world":
        del archive["worlds"]["7"]
    elif fault == "reused_world":
        archive["worlds"]["1"] = world
    elif fault == "pilot_overlap":
        keys = world["keys"]
        old = keys["decoys"][0]
        new = read(DONOR_FILES[0])["worlds"]["0"]["keys"]["decoys"][0]
        keys["decoys"][0] = keys["candidates"][keys["candidates"].index(old)] = new
        world["world_sha256"] = digest(keys)
        for arm in world["arms"].values():
            for score in arm["scores"].values():
                for p in score["forms"].values():
                    p["rows"][new] = p["rows"].pop(old)
    elif fault == "false_overlap_counter":
        archive["v12_pilot_name_overlap"]["0"] = 1
    elif fault == "bad_digest":
        world["world_sha256"] = "0" * 64
    elif fault == "missing_arm":
        del world["arms"]["matched_nrem"]
    elif fault == "missing_form":
        del forms["paraphrase"]
    elif fault == "different_origin":
        panel["rows"]["unpaired"] = panel["rows"].pop(origin)
    elif fault == "wrong_key":
        panel["rows"][origin]["donor_target"] = panel["rows"][origin]["original_target"]
    elif fault == "false_null":
        panel["erased_null_expected_hits_given_predictions"] += 1
    elif fault == "false_foil_rate":
        panel["foil_endpoint_pct"] += 1
    with pytest.raises(AssertionError):
        v13_observations(archive)


def test_qwen_mechanistic_whole_answer_pairs_and_control_norms():
    rem = read(RESULTS / "mechanistic_audit_rem_qwen3-4b.json")["rem"]
    causal = rem["causal_mlp_patching"]
    norm = causal["norm_matching"]
    squares = norm["layer_delta_frobenius_sq_in_layer_order"]
    assert len(squares) == 36 and all(math.isfinite(x) and x >= 0 for x in squares)
    late_norm = math.sqrt(sum(squares[24:]))
    assert norm["late_frobenius_norm"] == pytest.approx(late_norm)
    probes = rem["probes"]
    assert len({p["org"] for p in probes}) == len(probes) == 30
    assert rem["all_mlp_replacement_matches_nrem"] is True
    eligible = {i for i, p in enumerate(probes) if not p["held_out_of_rem"]}
    assert len(eligible) == 20
    intact, patches = set(), {}
    for band, intervention in causal["interventions"].items():
        rows = intervention["per_probe"]
        assert len(rows) == 30 and {r["probe_index"] for r in rows} == set(range(30))
        passed = set()
        for r in rows:
            i = r["probe_index"]
            target = exact_text(probes[i]["target"])
            before = rem["stages"]["after_rem"][i]
            intact_hit = before["stop_reason"] == "eos" and exact_text(before["greedy"]) == target
            patched_hit = r["stop_reason"] == "eos" and exact_text(r["greedy"]) == target
            assert r["intact_direct_em"] == before["direct_em"] == intact_hit
            assert r["direct_em"] == patched_hit
            if intact_hit:
                intact.add(i)
            if patched_hit:
                passed.add(i)
            if band == "all":
                nrem = rem["stages"]["nrem_only"][i]
                assert (r["raw_suffix_ids"], r["stop_reason"]) == (
                    nrem["raw_suffix_ids"],
                    nrem["stop_reason"],
                )
        patches[band] = passed & eligible
        assert len(passed - eligible) == (1 if band == "late" else 0)
        assert intervention["by_split"]["consolidated"]["patched_em_correct"] == len(patches[band])
    assert len(intact) == 16 and intact <= eligible
    late = patches["late"]
    assert (len(late), len(intact - late), len(late - intact)) == (3, 14, 1)
    assert causal["interventions"]["late"]["layers"] == list(range(25, 37))
    for name, width, percent, hits, only, p in (
        ("norm_matched_same_width", 12, 21.22698, 16, 14, 0.0009765625),
        ("norm_matched_nonlate", 22, 0.00520552, 11, 9, 0.021484375),
    ):
        c = norm["controls"][name]
        layers = c["layers"]
        assert layers == causal["interventions"][name]["layers"]
        assert len(set(layers)) == width and set(layers) <= set(range(1, 25))
        gap = abs(math.sqrt(sum(squares[i - 1] for i in layers)) - late_norm) / late_norm
        assert gap == pytest.approx(c["relative_norm_gap"])
        assert 100 * gap == pytest.approx(percent)
        control = patches[name]
        assert (len(control), len(late - control), len(control - late)) == (hits, 1, only)
        assert sign_p([int(i in late) - int(i in control) for i in eligible]) == p


def test_qwen_bf16_stored_energy_and_adapter_rms():
    data = read(RESULTS / "mechanistic_audit_weights_qwen3-4b.json")
    assert data["dtype"] == "bfloat16"
    rms = []
    for arm, expected, response in (
        ("unprojected", 0.077351, 0.856738),
        ("ortho", 0.013601, 0.000746),
    ):
        run = data["weight_geometry"]["arms"][arm]
        projections = run["projections"]
        assert len(projections) == 108
        assert {(int(p["layer"]), p["projection"]) for p in projections} == {
            (i, k) for i in range(1, 37) for k in ("gate", "up", "down")
        }
        energy = [p["stored"]["bg_energy_fraction"] for p in projections]
        assert all(0 <= x <= 1 for x in energy)
        assert round(mean(energy), 6) == expected
        rms.append(run["sleep"]["bg_proj_energy_ratio"])
        assert rms[-1] == response
    assert round(rms[0] / rms[1]) == 1148


def test_zero_buffer_factorial_cells_and_matched_budgets():
    data = read(RESULTS / "zerobuf_factorial_smollm2-1.7b_n900_s42.json")
    cells = ("naive_unproj", "naive_ortho", "contrastive_unproj", "contrastive_ortho")
    arms = data["trajectories"]
    assert data["parity_audit"]["passed"] and data["parity_audit"]["violations"] == []
    assert arms["prompted_upper"]["stored_prompt_bytes"] == 198969
    known = []
    for cell, new, c1, retained in zip(
        cells,
        (64.73, 63.73, 66.34, 63.44),
        (44.14, 43.71, 47.28, 44.34),
        (83.36, 86.08, 75.58, 77.23),
        strict=True,
    ):
        arm = arms[cell]
        assert arm["ortho_sleep"] == cell.endswith("_ortho")
        assert arm["zero_buffer"] and arm["stored_prompt_bytes"] == 0
        assert [p["n_seen"] for p in arm["points"]] == [300, 600, 900]
        assert all(p["stored_prompt_bytes"] == 0 for p in arm["points"] + arm["sleep_events"])
        final = arm["points"][-1]
        assert (final["new_f1"], final["cycle_f1s"]["cycle1_f1"], final["known_f1"]) == (
            new,
            c1,
            retained,
        )
        known.append(final["known_f1"])
        assert len(arm["sleep_events"]) == 2
        for event in arm["sleep_events"]:
            assert event["n_opt_steps"] == event["expected_opt_steps"] == 120
            assert event["n_kept_dreams"] == event["k_retain_target"] == 160
    gain = mean((known[1] - known[0], known[3] - known[2]))
    assert gain == pytest.approx(2.185)
    assert data["factorial_2x2_effects"]["metrics"]["known_f1"][
        "ortho_main_effect"
    ] == pytest.approx(gain)


CODE_NREM = "matched_nrem_ast_gated"
CODE_ARMS = ("base_unedited", "wake_only", REM, CODE_NREM)
CODE_SOURCES = {REM: "generic_cross_file_rem", CODE_NREM: "wake_seen_nrem_only"}


def possible_correct(pct, denominator):
    """Recover an integer numerator from a rounded percentage or fail."""
    assert type(denominator) is int and denominator > 0
    n = round(pct * denominator / 100)
    assert 0 <= n <= denominator and round(100 * n / denominator, 2) == pct
    return n


def check_humaneval(general, n, base_correct):
    # This schema saves aggregate retention, without the identities of passed problems.
    n_post = possible_correct(general["humaneval_pct"], n)
    assert general["humaneval_ret_denominator"] == base_correct
    if base_correct == 0:
        assert general["humaneval_ret_pct"] is None
    else:
        retained = possible_correct(general["humaneval_ret_pct"], base_correct)
        assert max(0, n_post + base_correct - n) <= retained <= min(n_post, base_correct)


def verify_code_parity(data, roles):
    arms = data["arms"]
    for phase_index, phase in enumerate(data["parity_audit"]["phases"], 1):
        re_ev, nr_ev = (arms[k]["sleep_events"][phase_index - 1] for k in (REM, CODE_NREM))
        assert phase["cycle"] == phase_index
        for arm, event in ((REM, re_ev), (CODE_NREM, nr_ev)):
            budget = event["phase_budget"]
            assert event["ast_gate_enabled"] is budget["ast_gate_enabled"] is True
            assert event["dream_source"] == CODE_SOURCES[arm]
            assert budget["ortho_sleep"] == event["ortho_sleep"] == data["config"]["ortho_sleep"]
            assert budget["n_slots_attempted"] == event["n_slots_attempted"] > 0
            assert budget["optimizer_steps"] == event["n_opt_steps"] > 0
            assert budget["total_dream_items"] == event["total_dream_items"] > 0
            per_repo = budget["dream_rows_by_repo_per_epoch"]
            assert per_repo.keys() == roles.keys()
            assert all(type(n) is int and n >= 0 for n in per_repo.values())
            assert sum(per_repo.values()) == event["total_dream_items"]
            assert budget["supervised_tokens_per_epoch"] > 0
            assert budget["supervised_token_exposures"] == budget[
                "supervised_tokens_per_epoch"
            ] * len(event["epoch_losses"])
        for key in (
            "n_slots_attempted",
            "total_dream_items",
            "n_opt_steps",
            "sleep_epochs",
            "sleep_bsz",
        ):
            assert re_ev[key] == nr_ev[key]
        assert len(re_ev["epoch_losses"]) == len(nr_ev["epoch_losses"]) == re_ev["sleep_epochs"]
        assert (
            re_ev["phase_budget"]["dream_rows_by_repo_per_epoch"]
            == nr_ev["phase_budget"]["dream_rows_by_repo_per_epoch"]
        )
        assert phase == dict(
            cycle=phase_index,
            ast_gate_both_true=True,
            ortho_sleep_equal=True,
            slots_attempted_equal=True,
            dream_items_equal=True,
            repo_rows_equal=True,
            opt_steps_equal=True,
            rem_source=CODE_SOURCES[REM],
            nrem_source=CODE_SOURCES[CODE_NREM],
        )
    assert len(data["parity_audit"]["phases"]) == 2 and data["parity_audit"]["passed"] is True
    assert all(len(arms[k]["sleep_events"]) == 2 for k in CODE_SOURCES)


def verify_code_archive(data):
    import wonm_repo_sleep_v4 as v4

    cfg = data["config"]
    assert data["version"] == "repo_sleep_v4_powered"
    assert cfg["n_repos"] == 24 and cfg["n_frozen_tasks"] == 48
    assert set(cfg["arms"]) == set(data["arms"]) == set(CODE_ARMS)
    specs = v4.select_v4_repos(24)
    assert data["frozen_test_seal"] == v4.compute_frozen_test_seal(specs)
    assert data["disjointness_audit"] == v4.audit_v4_disjointness_and_zero_leak(specs)
    roles = {r["id"]: r["phase2_role"] for r in specs}
    assert Counter(roles.values()) == {"v2_migration": 12, "v1_sibling_unseen": 12}
    verify_code_parity(data, roles)
    stats = data["paired_statistics"]
    assert stats["n_repos"] == 24 and stats["n_tasks"] == 48 and stats["reference_arm"] == REM
    assert stats["per_arm_summary"].keys() == data["arms"].keys()
    assert stats["paired_comparisons"].keys() == {REM + "_vs_" + a for a in CODE_ARMS if a != REM}
    verdicts = {}
    n_he = min(cfg["n_humaneval"], 164)  # The runner slices the fixed HumanEval test split.
    base = data["arms"]["base_unedited"]["phase1"]["general"]
    base_hits = possible_correct(base["humaneval_pct"], n_he)
    assert base["humaneval_ret_pct"] == (100 if base_hits else None)
    for arm, record in data["arms"].items():
        result = stats["per_arm_summary"][arm]
        per_phase = []
        for phase in ("phase1", "phase2"):
            panel = record[phase]
            check_humaneval(panel["general"], n_he, base_hits)
            if arm == "base_unedited":
                assert panel["general"] == base
            rows = panel["per_repo"]
            assert rows.keys() == roles.keys()
            for rid, row in rows.items():
                assert row["repo"] == rid and row["phase2_role"] == roles[rid]
                assert type(row["passed"]) is bool
                assert row["reason"] and (row["reason"] == "pass") == row["passed"]
                assert row["err_tail"] == ("" if row["passed"] else row["reason"])
                if row["has_think_tag"]:
                    assert not row["passed"]
            flags = {rid: r["passed"] for rid, r in rows.items()}
            summary = panel["summary"]
            assert summary["reasons"] == Counter(r["reason"] for r in rows.values())
            assert summary["passed"] == sum(flags.values()) and summary["total"] == 24
            assert summary["pass_pct"] == round(100 * sum(flags.values()) / 24, 2)
            per_phase.append(flags)
        early, late = per_phase
        verdicts[arm] = early, late
        counts = {rid: int(early[rid]) + int(late[rid]) for rid in roles}
        assert counts == result["per_repo_pass_counts"]
        assert (result["total_passed"], result["total_tasks"]) == (sum(counts.values()), 48)
        assert (result["phase1_v1_passed"], result["phase2_total_passed"]) == (
            sum(early.values()),
            sum(late.values()),
        )
        for prefix, role in (
            ("phase2_v2_migration", "v2_migration"),
            ("phase2_sibling_unseen", "v1_sibling_unseen"),
        ):
            assert result[prefix + "_total"] == 12
            assert result[prefix + "_passed"] == sum(late[r] for r in roles if roles[r] == role)
    for arm in CODE_ARMS:
        if arm == REM:
            continue
        comp = stats["paired_comparisons"][REM + "_vs_" + arm]
        ds = {
            r: [
                int(ref[r]) - int(other[r])
                for ref, other in zip(verdicts[REM], verdicts[arm], strict=True)
            ]
            for r in roles
        }
        cluster = [sum(d) for d in ds.values()]
        assert comp["per_repo"].keys() == roles.keys()
        for r, (a, b) in ds.items():
            row = comp["per_repo"][r]
            assert row["phase2_role"] == roles[r]
            assert row["ref_passed"] == sum(v[r] for v in verdicts[REM])
            assert row["cmp_passed"] == sum(v[r] for v in verdicts[arm])
            assert row["diff_tasks"] == a + b and row["diff_pp"] == 50 * (a + b)
        assert comp["repo_clustered_sign_test"] == {
            "repos_favor_ref": sum(d > 0 for d in cluster),
            "repos_favor_cmp": sum(d < 0 for d in cluster),
            "repos_tied": cluster.count(0),
            "n_discordant_repos": 24 - cluster.count(0),
            "p_two_sided": sign_p(cluster),
        }
        subsets = {
            "all": [d for pair in ds.values() for d in pair],
            "phase1": [d[0] for d in ds.values()],
            "phase2": [d[1] for d in ds.values()],
        }
        for role in set(roles.values()):
            key = "v2_migration" if role == "v2_migration" else "sibling_unseen"
            subsets[key] = [d[1] for r, d in ds.items() if roles[r] == role]
        for key, diffs in subsets.items():
            assert comp["task_level_mcnemar_" + key] == {
                "a_only": diffs.count(1),
                "b_only": diffs.count(-1),
                "n_discordant": sum(d != 0 for d in diffs),
                "p_two_sided": sign_p(diffs),
            }


@pytest.fixture(scope="module")
def synthetic_code_archive():
    """A real frozen task bank with constructed verdicts, including opposite flips in a repo."""
    import wonm_repo_sleep_v4 as v4

    specs = v4.select_v4_repos(24)
    roles = {s["id"]: s["phase2_role"] for s in specs}
    data = dict(
        version="repo_sleep_v4_powered",
        config=dict(
            n_repos=24, n_frozen_tasks=48, arms=list(CODE_ARMS), n_humaneval=40, ortho_sleep=True
        ),
        arms={},
        frozen_test_seal=v4.compute_frozen_test_seal(specs),
        disjointness_audit=v4.audit_v4_disjointness_and_zero_leak(specs),
    )
    outcomes = {}
    for index, arm in enumerate(CODE_ARMS):
        record = {"sleep_events": []}
        outcomes[arm] = {r: {} for r in roles}
        for cycle in (1, 2):
            rows = {}
            flags = [((j + index * cycle) % (5 - index) == 0) for j in range(24)]
            for (r, role), passed in zip(roles.items(), flags, strict=True):
                rows[r] = dict(
                    repo=r,
                    phase2_role=role,
                    passed=passed,
                    reason="pass" if passed else "assert_fail",
                    err_tail="" if passed else "assert_fail",
                    has_think_tag=False,
                )
                outcomes[arm][r]["task" + str(cycle)] = passed
            record["phase" + str(cycle)] = dict(
                per_repo=rows,
                summary=dict(
                    total=24,
                    passed=sum(flags),
                    reasons=dict(Counter(r["reason"] for r in rows.values())),
                    pass_pct=round(100 * sum(flags) / 24, 2),
                ),
                general=dict(
                    humaneval_pct=75,
                    humaneval_ret_denominator=30,
                    humaneval_ret_pct=100 if arm == "base_unedited" else 90,
                ),
            )
            if arm in CODE_SOURCES:
                budget = dict(
                    ast_gate_enabled=True,
                    ortho_sleep=True,
                    n_slots_attempted=48,
                    optimizer_steps=12,
                    total_dream_items=48,
                    dream_rows_by_repo_per_epoch={r: 2 for r in roles},
                    supervised_tokens_per_epoch=100 + index,
                    supervised_token_exposures=100 + index,
                )
                record["sleep_events"].append(
                    dict(
                        ast_gate_enabled=True,
                        ortho_sleep=True,
                        n_slots_attempted=48,
                        total_dream_items=48,
                        n_opt_steps=12,
                        phase_budget=budget,
                        sleep_epochs=1,
                        sleep_bsz=4,
                        epoch_losses=[1.0],
                        dream_source=CODE_SOURCES[arm],
                    )
                )
        data["arms"][arm] = record
    data["parity_audit"] = dict(
        passed=True,
        phases=[
            dict(
                cycle=c,
                ast_gate_both_true=True,
                ortho_sleep_equal=True,
                slots_attempted_equal=True,
                dream_items_equal=True,
                repo_rows_equal=True,
                opt_steps_equal=True,
                rem_source=CODE_SOURCES[REM],
                nrem_source=CODE_SOURCES[CODE_NREM],
            )
            for c in (1, 2)
        ],
    )
    data["paired_statistics"] = v4.compute_paired_v4_statistics(
        outcomes, roles, seed=42, n_boot=200
    )
    return data


CODE_FILES = sorted(
    {
        *RESULTS.glob("sleep_code_v4_qwen3_4b_24repos.json"),
        *RESULTS.glob("repo_sleep_v4_*qwen*4b_n24_s*.json"),
    }
)


@pytest.mark.parametrize(
    "path", [None, *CODE_FILES], ids=lambda p: p.stem if p else "synthetic-24-repo"
)
def test_sleep_code_full_panel(path, request):
    data = read(path) if path else request.getfixturevalue("synthetic_code_archive")
    if path:
        assert data["model"] == "Qwen/Qwen3-4B"
    verify_code_archive(data)


@pytest.mark.parametrize(
    "fault", ["missing_repo", "gate_off", "steps", "row_owner", "migration", "sign", "retention"]
)
def test_sleep_code_detects_corrupted_archive(synthetic_code_archive, fault):
    from copy import deepcopy

    data = deepcopy(synthetic_code_archive)
    arm = data["arms"][CODE_NREM]
    ev = arm["sleep_events"][0]
    comp = data["paired_statistics"]["paired_comparisons"][REM + "_vs_" + CODE_NREM]
    if fault == "missing_repo":
        arm["phase2"]["per_repo"].popitem()
    elif fault == "gate_off":
        ev["ast_gate_enabled"] = False
    elif fault == "steps":
        ev["n_opt_steps"] += 1
    elif fault == "row_owner":
        rows = ev["phase_budget"]["dream_rows_by_repo_per_epoch"]
        a, b = list(rows)[:2]
        rows[a] += 1
        rows[b] -= 1
    elif fault == "migration":
        data["paired_statistics"]["per_arm_summary"][CODE_NREM]["phase2_v2_migration_passed"] += 1
    elif fault == "sign":
        comp["repo_clustered_sign_test"]["p_two_sided"] = -1
    else:
        arm["phase2"]["general"]["humaneval_ret_pct"] = 0  # infeasible given 30/40 before and after
    with pytest.raises(AssertionError):
        verify_code_archive(data)


def test_published_qwen_code_panel_outcomes_and_realized_budgets():
    data = read(RESULTS / "sleep_code_v4_qwen3_4b_24repos.json")
    assert data["model"] == "Qwen/Qwen3-4B" and data["config"]["seed"] == 42
    expected = {
        "base_unedited": (set(), set(), (33, 33)),
        "wake_only": (set(), set(), (30, 32)),
        CODE_NREM: ({"prism_rbac"}, {"cinder_flags"}, (34, 32)),
        REM: ({"zephyr_codec", "halcyon_fsm"}, {"vortex_graph", "caldera_jobs"}, (35, 34)),
    }
    for arm, (early, late, he) in expected.items():
        for phase, hits, humaneval in zip(("phase1", "phase2"), (early, late), he, strict=True):
            panel = data["arms"][arm][phase]
            assert {r for r, v in panel["per_repo"].items() if v["passed"]} == hits
            assert possible_correct(panel["general"]["humaneval_pct"], 40) == humaneval
    stats = data["paired_statistics"]["paired_comparisons"]
    for arm, (w, l, p) in {"base_unedited": (4, 0, .125), "wake_only": (4, 0, .125),
                            CODE_NREM: (4, 2, .6875)}.items():
        test = stats[f"{REM}_vs_{arm}"]["repo_clustered_sign_test"]
        assert (test["repos_favor_ref"], test["repos_favor_cmp"], test["p_two_sided"]) == (w, l, p)
    # Identical gate settings, rows and steps coexist with different token exposures.
    budgets = {REM: [(121, 77, 37032, 29189), (79, 66, 26301, 46910)],
               CODE_NREM: [(104, 88, 22783, 22096), (74, 71, 18915, 35840)]}
    for arm, expected_phases in budgets.items():
        for event, (decodes, kept, generated, per_epoch), (slots, rows, steps) in zip(
            data["arms"][arm]["sleep_events"], expected_phases,
            [(96, 172, 290), (72, 271, 460)], strict=True
        ):
            budget = event["phase_budget"]
            decisions = event["candidate_decisions"]
            candidates = [c for slot in decisions for c in slot["candidates"]]
            assert len(decisions) == budget["n_slots_attempted"] == slots
            assert len(candidates) == budget["candidate_decodes"] == decodes
            assert sum(c["accepted"] for c in candidates) == event["n_slots_ast_kept"] == kept
            for c in candidates:
                if c["accepted"]:
                    assert c["ast_passed"] and c["ast_reason"] == "ok"
                    target = c["training_target"]
                    assert target["original_supervised_tokens"] == target["retained_supervised_tokens"]
            assert budget["recall_decodes"] == 72 and budget["generated_tokens"] == generated
            assert budget["total_dream_items"] == rows and budget["optimizer_steps"] == steps
            assert budget["supervised_tokens_per_epoch"] == per_epoch
            assert budget["supervised_token_exposures"] == 10 * per_epoch
