"""Read-only forensic replay of the published core results, using archived precision."""
import json
import math
import re
import statistics as st
import string
from collections import Counter
from functools import lru_cache
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
TABLES = (ROOT / "VERIFIED_TABLES.md").read_text().splitlines()
SEEDS = (42, 123, 777)
ORTHO = "v2_ortho_sleep_kl"
ROLL = "v1_soft_rollover"
REM = "rem_sleep_wonm"
NREM = "nrem_sleep_only"
Q10 = "wonm_ortho_sleep_v2_qwen_qwen3-4b_n10000_tuned.json"


@lru_cache(None)
def archive(name):
    return json.loads((RESULTS / name).read_text())


def runs(name):
    return archive(name)["trajectories"]


def final(name, arm):
    return runs(name)[arm]["points"][-1]


def seed_file(prefix, seed):
    return prefix + ("" if seed == 42 else f"_s{seed}") + ".json"


def cl_file(n, seed):
    return seed_file(f"baselines_cl_head2head_smollm2-1.7b_n{n}", seed)


def smol5(seed):
    return seed_file("ortho_sleep_smollm2-1.7b_n5000_head2head", seed)


def summary(label):
    line, = [s for s in TABLES if s.startswith(f"- `{label}`: `")]
    return json.loads(line.split("`: `", 1)[1].removesuffix("`"))


def table_row(*needles):
    row, = [s for s in TABLES if s.startswith("|") and all(k in s for k in needles)]
    return [cell.strip() for cell in row.strip("|").split("|")][1:]


def numbers(cell):
    return re.findall(r"(?<![A-Za-z\d])[-+]?\d+(?:\.\d+)?", cell.replace(",", ""))


def compare_cells(cells, expected):
    printed = [n for cell in cells for n in numbers(cell)]
    assert len(printed) == len(expected), (printed, expected)
    for literal, value in zip(printed, expected):
        decimals = len(literal.partition(".")[2])
        # Older tables round some intermediate values before aggregation.
        candidates = value if isinstance(value, tuple) else (value,)
        assert min(abs(float(literal) - v) for v in candidates) <= 0.5 * 10**-decimals + 1e-12, (literal, value)


def seq(points, step, horizon):
    assert [p["n_seen"] for p in points] == list(range(step, horizon + 1, step))


def hm(p):
    return st.harmonic_mean([p["new_f1"], p["known_f1"]])


@pytest.mark.parametrize("name", [Q10] + [smol5(s) for s in SEEDS])
def test_ortho_dense_endpoint_rows(name):
    d = archive(name)
    assert set(runs(name)) == {ORTHO, ROLL}
    for arm, run in runs(name).items():
        seq(run["points"], 500, d["n_total"])
        p = final(name, arm)
        values = [p["n_seen"], p["new_f1"], p["cycle_f1s"]["cycle1_f1"], p["known_f1"],
                  -p["known_forget_pct"], p["mmlu_acc"], p["wt_ppl"], p["wt_kl"], p["cycle_fill_pct"]]
        if arm == ORTHO:
            assert len(run["sleep_events"]) == d["n_total"] // 500 - 1
            last = run["sleep_events"][-1]
            values.extend([last["bg_proj_energy_ratio"], last["mem_proj_energy_ratio"]])
        compare_cells(table_row(name, arm), values)


def test_qwen_capacity_slopes_and_base():
    d = archive(Q10)
    points = runs(Q10)[ORTHO]["points"]
    roll = runs(Q10)[ROLL]["points"]
    # Integer eligible slots per layer under the recorded 0.85 allocation quantile.
    slots = 36 * int(9728 * runs(Q10)[ORTHO]["config"]["bg_protect_quantile"])
    s = summary("ortho_sleep_qwen3_4b_n10000")
    assert round(100 * d["n_total"] * d["top_k"] / slots, 2) == s["raw_cap_pct"]
    assert {p["cycle_fill_pct"] for p in points} == {42.95}
    assert [p[-1]["cycle_f1s"]["cycle20_f1"] for p in (points, roll)] == [97.40, 8.16]
    for series, expected in [(points, 0.001555), (roll, 0.001488)]:
        slope = st.linear_regression(range(1, 21), [p["wt_kl"] for p in series]).slope
        assert round(slope, 6) == expected
    p, r = points[-1], roll[-1]
    assert round(p["mmlu_acc"] - d["base"]["mmlu_acc"], 2) == 2.11
    assert (p["wt_ppl"], d["base"]["wt_ppl"], r["wt_ppl"]) == (19.661, 19.967, 20.098)
    assert (p["wt_kl"], r["wt_kl"]) == (0.03487, 0.03239)
    assert r["unique_slots_cycle"] - roll[-2]["unique_slots_cycle"] == 5625
    assert max(e["bg_proj_energy_ratio"] for e in runs(Q10)[ORTHO]["sleep_events"]) == 0.001177


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("n", [1000, 2000])
def test_cl_checkpoints_and_published_endpoints(n, seed):
    name = cl_file(n, seed)
    d = archive(name)
    assert d["seed"] == seed
    assert len(runs(name)) == (5 if n == 1000 else 3)
    assert len({archive(cl_file(n, s))["stream_sha256"] for s in SEEDS}) == 3
    for arm, run in runs(name).items():
        p = final(name, arm)
        checkpoints = [v for v in run["points"] if v["n_seen"] % 250 == 0]
        seq(checkpoints, 250, n)
        compare_cells(table_row(name, arm), [n, p["new_f1"], p["cycle_f1s"]["cycle1_f1"],
                      p["cycle_f1s"][f"cycle{n // 250}_f1"], p["known_f1"], p["mmlu_acc"],
                      p["wt_ppl"], p["wt_kl"], p["peak_vram_gb"]])
        if arm != ORTHO:
            for p, o in zip(checkpoints, runs(name)[ORTHO]["points"], strict=True):
                assert hm(o) > hm(p)
                if n == 1000:
                    replay_leads = arm == "replay_lora" and seed != 42 and p["n_seen"] <= 500
                    assert (o["new_f1"] < p["new_f1"] if replay_leads else o["new_f1"] > p["new_f1"])
                else:
                    assert o["known_f1"] > p["known_f1"]
                    assert o["wt_ppl"] < p["wt_ppl"] and o["wt_kl"] < p["wt_kl"]


@pytest.mark.parametrize("n", [1000, 2000])
def test_cl_all_arm_seed_statistics(n):
    published = summary(f"baselines_cl_smollm2_n{n}_3seed")["arms"]
    assert set(published) == set(runs(cl_file(n, 42)))
    for arm, targets in published.items():
        values = {}
        for seed in SEEDS:
            p = final(cl_file(n, seed), arm)
            fields = {"c1": p["cycle_f1s"]["cycle1_f1"], "mmlu": p["mmlu_acc"], "hm": hm(p),
                      f"c{n // 250}": p["cycle_f1s"][f"cycle{n // 250}_f1"]}
            for short, long in [("new", "new_f1"), ("known", "known_f1"), ("ppl", "wt_ppl"), ("kl", "wt_kl")]:
                fields[short if n == 1000 else long] = p[long]
            if n == 2000:
                fields["min_cohort"] = min(p["cycle_f1s"].values())
            for key, val in fields.items():
                values.setdefault(key, []).append(val)
        calculated = {}
        for key, vals in values.items():
            digits = 5 if key.endswith("kl") else 3 if key.endswith("ppl") else 2
            for stat, func in [("mean", st.mean), ("sd", st.stdev)]:
                calculated[f"{key}_{stat}"] = round(func(vals), digits)
        assert calculated == targets


def test_5000_sweep():
    s = summary("ortho_sleep_smollm2_n5000_3seed")
    for arm, prefix in [(ORTHO, "ortho"), (ROLL, "rollover")]:
        for field, tag in [("new_f1", "new"), ("known_f1", "known"), ("mmlu_acc", "mmlu"),
                           ("wt_ppl", "ppl"), ("wt_kl", "kl")]:
            vals = [final(smol5(seed), arm)[field] for seed in SEEDS]
            assert round(st.mean(vals), 5 if tag == "kl" else 3 if tag == "ppl" else 2) == s[f"{prefix}_{tag}_mean"]
            if f"{prefix}_{tag}_sd" in s:
                assert round(st.stdev(vals), 5 if tag == "kl" else 3 if tag == "ppl" else 2) == s[f"{prefix}_{tag}_sd"]
    def sample(arm, field):
        return [final(smol5(seed), arm)[field] for seed in SEEDS]
    assert round(st.mean(sample(ROLL, "wt_kl")) / st.mean(sample(ORTHO, "wt_kl")), 3) == 1.427
    assert round(st.stdev(sample(ROLL, "new_f1")) / st.stdev(sample(ORTHO, "new_f1")), 2) == 3.70
    assert final(smol5(777), ORTHO)["mmlu_acc"] == archive(smol5(777))["base"]["mmlu_acc"]
    for seed in SEEDS:
        arms = runs(smol5(seed))
        for o, r in zip(arms[ORTHO]["points"], arms[ROLL]["points"], strict=True):
            assert o["wt_ppl"] < r["wt_ppl"] and o["wt_kl"] < r["wt_kl"]


def test_moe_four_arms_and_projection():
    prefix = "wonm_sleep_moe_v2_gemma4-26b-a4b_n500_"
    for mode, label in [("stress", "Raw-WT"), ("chat_kl", "(Chat-KL)"), ("chat_ortho", "--ortho-sleep")]:
        name = prefix + mode + ".json"
        d = archive(name)
        assert d["n_layers"] * d["num_experts"] * d["d_ff"] == d["total_slots"] == 30 * 128 * 704
        for arm, run in runs(name).items():
            p = final(name, arm)
            slots = run["writable_slots"]
            for point in run["points"]:
                for count, pct in [("unique_slots_cycle", "cycle_fill_pct"), ("unique_slots_ever", "ever_fill_pct")]:
                    assert round(100 * point[count] / slots, 2) == point[pct]
            selector = ("Gemma-4-26B", arm) if "hard" in arm else (label, arm)
            compare_cells(table_row(*selector), [500, 100 * 500 * d["top_k"] / slots, p["new_f1"],
                          p["new_em"], p["cycle_f1s"]["cycle4_f1"], p["known_f1"],
                          -p["known_forget_pct"], p["mmlu_acc"], p["wt_kl"], p["cycle_fill_pct"], p["ever_fill_pct"]])
    arm = "v2_sleep_moe_kl"
    ortho, chat = [final(prefix + s + ".json", arm) for s in ("chat_ortho", "chat_kl")]
    assert round(chat["wt_kl"] / ortho["wt_kl"], 3) == 1.404
    assert round(ortho["known_f1"] - chat["known_f1"], 2) == 5.40
    cal = d["ortho_calibration"]
    assert (cal["n_targets"], cal["n_groups"], cal["mean_bg_capture_frac"]) == (205, 120, 0.9117)
    events = runs(name)[arm]["sleep_events"]
    assert all(e["bg_proj_energy_ratio"] <= 0.000002 and e["mem_proj_energy_ratio"] <= 0.000004 for e in events)
    assert [(e["stored_bg_proj_energy_ratio"], e["stored_mem_proj_energy_ratio"]) for e in events] == [
        (0.070898, 0), (0.074291, 0.254892), (0.067168, 0.233706)]


def normalized(text):
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text.lower().translate(
        str.maketrans("", "", string.punctuation))).split())


def alias(text, aliases):
    def clean(value):
        return " ".join(value.casefold().strip().rstrip(".").split())
    return bool(clean(text)) and clean(text) in {clean(a) for a in aliases}


def gate(h1, h2, g, width):
    b, c = h1["text"].strip(), h2["text"].strip()
    scores = ("min_margin", "first_margin", "mean_entropy", "mean_logp")
    return (all(math.isfinite(h[k]) for k in scores for h in (h1, h2))
            and not re.search(r"</?think\b", b + " " + c, re.I)
            and 0 < len(b.split()) <= width and 0 < len(c.split()) <= width
            and normalized(c) not in {"", "unknown", "none", "na", "n a", "null", "unassigned", normalized(b)}
            and h1["first_margin"] >= g.get("min_hop2_margin", g.get("min_hop1_margin"))
            and h2["mean_logp"] >= g["min_logp"] and h2["min_margin"] >= g["min_margin"]
            and 0 <= h2["mean_entropy"] <= g["max_entropy"])


def pct(n, d):
    return round(100 * n / d, 2)


def cot_tail(text, multiline):
    visible = re.sub(r"<think>[^<>]*?</think>", " ", text, flags=re.S | re.I)
    if re.search(r"</?think\b", visible, re.I):
        return ""
    marker = re.search(r"\banswer[ \t]*:[ \t]*", visible, re.I)
    tail = visible[marker.end():] if marker else ""
    return "" if not multiline and tail.startswith(("\n", "\r")) else tail.strip()


THREE_HOP = [
    ("smollm2-1.7b_s42", "smollm2_s42", 20, 20, 0, 20, 40, 14),
    ("smollm2-1.7b_thm5_s42", "thm5_s42", 16, 16, 0, 16, 17, 0),
    ("smollm2-1.7b_thm5_s123", "thm5_s123", 16, 16, 1, 16, 21, 4),
    ("smollm2-1.7b_thm5_s777", "thm5_s777", 12, 12, 0, 12, 15, 1),
    ("qwen_qwen3-4b_thm5_s42", "qwen_thm5_s42", 17, 16, 0, 17, 21, 2),
]


@pytest.mark.parametrize("suffix,label,direct,para,nrem,joint,admitted,false", THREE_HOP)
def test_recursive_rem(suffix, label, direct, para, nrem, joint, admitted, false):
    arms = archive(f"rem_sleep_3hop_{suffix}.json")["arms"]
    a = arms[REM]
    table = summary(f"rem_sleep_3hop_{label}")
    for i in (1, 2, 3):
        k = f"sleep{i}_event"
        assert a[k]["n_opt_steps"] == arms[NREM][k]["n_opt_steps"]
        if f"s{i}_steps" in table:
            assert a[k]["n_opt_steps"] == table[f"s{i}_steps"]
    v = a["sleep3_event"]["rem_audit"]
    rows = v["probe_rows"]
    assert len({r["q1"] for r in rows}) == len(rows) == 105
    assert Counter(r["kind"] for r in rows) == {"linked": 30, "hard_city": 25, "hard_pact": 25, "code": 25}
    for r in rows:
        assert r["joint_exact"] == (r["c_exact"] and r["d_exact"])
        if "thresholds" in v:
            h1 = dict(r["hop2_confidence"], text=r["c_hat"])
            h2 = dict(r["hop3_confidence"], text=r["d_hat"])
            assert gate(h1, h2, v["thresholds"], 3) == r["accepted"]
        if r["heldout"] or not r["accepted"]:
            assert r["rem_dream_rows"] == 0
    yes = [r for r in rows if r["accepted"]]
    assert len(yes) == v["n_accepted"] == admitted
    assert sum(r["joint_exact"] for r in yes) == v["n_joint_exact_accepted"] == joint
    assert sum(r["kind"] != "linked" for r in yes) == false
    assert pct(false, 75) == v["false_chain_rate_pct"] == table["s3_fcr_pct"]
    assert pct(joint, admitted) == v["joint_precision_pct"] == table["s3_precision_pct"]
    if "thm5" in suffix:
        assert all(r["kind"] in {"linked", "hard_city"} for r in yes)
        for kind, category in [("linked", "true_consolidated_chains"), ("hard_pact", "hard_pact_distractors"),
                               ("code", "code_distractors"), ("hard_city", "hard_city_distractors")]:
            subset = [r["hop3_confidence"] for r in rows if r["kind"] == kind and not r["heldout"]]
            for raw, printed in [("mean_entropy", "mean_entropy"), ("min_margin", "mean_margin"), ("mean_logp", "mean_logp")]:
                assert round(st.mean(r[raw] for r in subset), 4) == v["dist_separation"][category][printed]
    else:
        assert sum(r["rem_dream_rows"] for r in yes if r["kind"] != "linked") == 84
        assert sum(r["rem_dream_rows"] for r in yes) == 204
    for arm, hits in [(REM, (direct, para)), (NREM, (nrem, nrem))]:
        f = arms[arm]["final"]
        split = f["em_by_rem_split"]["rem_consolidated_20"]
        assert [split[k] for k in ("ad_direct_em", "ad_para_direct_em")] == [pct(h, 20) for h in hits]
    for k in ("wt_kl", "wt_ppl", "mmlu_285_pct", "ac_direct_em"):
        if k in table:
            assert a["final"][k] == table[k]
    for arm in arms.values():
        f = arm["final"]
        if "raw_generations" in f:
            rows = f["raw_generations"]
            assert len({r["q1"] for r in rows}) == 30
            for r in rows:
                for form in ("ab", "bc", "cd", "ac_direct", "ac_paraphrase", "ad_direct", "ad_paraphrase", "ad_cot"):
                    out = r[form]
                    raw = out["raw_generation"]
                    answer = cot_tail(raw, False) if form == "ad_cot" else raw
                    assert alias(answer, out["gold_aliases"]) == out["exact_match"]
            for group, held in [("rem_consolidated_20", False), ("rem_heldout_10", True), ("all_30", None)]:
                selected = [r for r in rows if held is None or r["heldout"] == held]
                for form, k in [("ad_direct", "ad_direct_em"), ("ad_paraphrase", "ad_para_direct_em")]:
                    assert pct(sum(r[form]["exact_match"] for r in selected), len(selected)) == f["em_by_rem_split"][group][k]


NATURAL = [
    ("smollm2-1.7b_s42", "smollm2_s42", 8, 8, 0, 4, 4),
    ("smollm2-1.7b_s123", "smollm2_s123", 14, 14, 1, 9, 8),
    ("smollm2-1.7b_s777", "smollm2_s777", 13, 13, 2, 9, 7),
    ("qwen_qwen3-4b_s42", "qwen_s42", 3, 2, 0, 3, 2),
]


@pytest.mark.parametrize("suffix,label,linked,joint,false,direct,para", NATURAL)
def test_natural_competitive_router_and_em(suffix, label, linked, joint, false, direct, para):
    arms = archive(f"rem_sleep_natural_5schema_{suffix}.json")["arms"]
    a = arms[REM]
    ev = a["sleep_events"]
    assert [e["n_opt_steps"] for e in ev] == [e["n_opt_steps"] for e in arms[NREM]["sleep_events"]]
    v = ev[-1]["rem_audit"]
    table = summary(f"rem_sleep_natural_5schema_{label}")
    assert (v["n_true_probed"], v["n_probed"], v["n_code_probed"]) == (20, 70, 25)
    assert (v["n_true_accepted"], v["n_true_joint_exact"], v["n_accepted"]) == (linked, joint, linked + false)
    assert pct(joint, 20) == v["rem_recall_pct"] == table["rem_recall_pct"]
    assert pct(joint, linked + false) == v["rem_precision_pct"] == table["rem_precision_pct"]
    assert pct(false, 50) == v["false_chain_rate_pct"] == table["false_chain_rate_pct"]
    assert v["n_code_false"] == 0
    if "probe_rows" in v:
        order = v["router_tie_order"]
        rows = v["probe_rows"]
        assert len({r["q1"] for r in rows}) == 70
        accepted = Counter()
        for row in rows:
            cs = row["candidate_scores"]
            assert set(cs) == set(order) and len(cs) == 5
            ranked = sorted(order, key=lambda k: (not cs[k]["text"].strip(), cs[k]["mean_entropy"],
                            -cs[k]["mean_logp"], -cs[k]["min_margin"], order.index(k)))
            assert ranked[:2] == [row["winner_schema"], row["runner_up_schema"]]
            w = cs[ranked[0]]
            yes = gate(row["hop1_confidence"], w, row["thresholds"], 4)
            assert yes == row["accepted"]
            if yes:
                accepted[row["kind"]] += 1
                if (ranked[0] == row["gold_schema"] and alias(w["text"], row["gold_target_aliases"])
                        and alias(row["hop1_confidence"]["text"], row["gold_bridge_aliases"])):
                    accepted["joint"] += 1
        assert (accepted["linked"], accepted["joint"], accepted["hard_same_schema"], accepted["code"]) == (linked, joint, false, 0)
    assert a["eval"]["direct_ac_em"]["rem_eligible_20"] == pct(direct, 20)
    assert a["eval"]["unseen_para_ac_em"]["rem_eligible_20"] == pct(para, 20)
    for arm in arms.values():
        f = arm["eval"]
        if "raw_generations" not in f:
            assert label == "smollm2_s42"
            continue
        rows = f["raw_generations"]
        assert len({r["chain_id"] for r in rows}) == 30
        for form, metric in [("direct", "direct_ac_em"), ("paraphrase", "unseen_para_ac_em"), ("cot", "cot_ac_em")]:
            for r in rows:
                raw = r[form]["raw_generation"]
                answer = cot_tail(raw, True) if form == "cot" else raw
                assert alias(answer, r["gold_aliases"]) == r[form]["exact_match"]
            for split in ("all_30", "rem_eligible_20", "rem_heldout_10", "rem_consolidated"):
                selected = [r for r in rows if split == "all_30" or r["rem_split"] == split
                            or (split == "rem_consolidated" and r["synthesized"])]
                if selected:
                    assert pct(sum(r[form]["exact_match"] for r in selected), len(selected)) == f[metric][split]


# Track the single-arm archive separately from the three-arm run.
CODE_RUNS = [
    ("repo_sleep_v3_qwen_qwen3-4b.json", [(0, 2, 0), (0, 0, 0)]),
    ("repo_sleep_v3_1_qwen_qwen3-4b.json", [(2, 0, 0)]),
    ("repo_sleep_v3_1_qwen_qwen3-4b_linux.json", [(2, 1, 2), (0, 0, 0), (1, 0, 0)]),
    ("repo_sleep_v3_1_smollm2-1.7b.json", [(1, 0, 0), (0, 0, 0), (0, 0, 0)]),
    ("repo_sleep_v3_2_qwen_qwen3-4b.json", [(4, 1, 1), (1, 0, 0), (1, 0, 0)]),
    ("repo_sleep_v3_2_smollm2-1.7b.json", [(0, 0, 0), (0, 0, 0), (0, 0, 0)]),
]


@pytest.mark.parametrize("name,counts", CODE_RUNS)
def test_code_task_counts_and_humaneval(name, counts):
    d = archive(name)
    for r, expected in zip(d["runs"], counts, strict=True):
        a, b = r["phase1_v1"], r["phase2_v2"]
        groups = [a["v1_unseen_details"], b["v2_migration_details"], b["sibling_details"]]
        assert [len(g) for g in groups] == [6, 2, 4]
        hits = tuple(sum(i["passed"] for i in group) for group in groups)
        assert hits == expected
        assert [round(100 * h / len(g), 1) for g, h in zip(groups, hits)] == [
            a["v1_unseen_pct"], b["v2_migration_pct"], b["sibling_ret_pct"]]
        raw_seen = sum(i["passed"] for i in a["v1_seen_details"])
        # The archive averages percentages rounded separately in the two six-item groups.
        assert a["v1_seen_pct"] == round((a["v1_seen_a1_pct"] + a["v1_seen_a2_pct"]) / 2, 1)
        assert round(a["v1_seen_pct"] * 12 / 100) == raw_seen
        for phase in (a, b):
            if "humaneval_details" in phase:
                base = {row["task_id"] for row in d["base"]["humaneval_details"] if row["passed"]}
                rows = phase["humaneval_details"]
                correct = {row["task_id"] for row in rows if row["passed"]}
                assert len({row["task_id"] for row in rows}) == 40
                assert pct(len(correct), 40) == phase["humaneval_pct"]
                assert round(100 * len(base & correct) / len(base), 1) == phase["humaneval_ret_pct"]
        if len(d["runs"]) == 1:
            assert b["humaneval_pct"] == b["humaneval_ret_pct"] == 0
            continue
        cells = table_row(d["version"], d["model"].split("/")[-1], r["name"])
        fields = [(a["v1_seen_pct"], 100 * raw_seen / len(a["v1_seen_details"])), a["v1_unseen_pct"], b["v2_seen_pct"], b["v2_migration_pct"]]
        if "tot" in cells[3]:
            fields.extend([hits[1] + hits[2], 6])
        totals = {"velox_ledger": 3, "kestrel_dag": 4}
        exact_imports = st.mean(100 * round(r["import_recall_pct"] * totals[r["repo"]] / 100) / totals[r["repo"]]
                                for r in b["v2_migration_details"])
        fields.extend([(b["v2_migration_import_recall_pct"], exact_imports), b["v2_zero_stale_pct"], b["humaneval_pct"],
                       b["mmlu_285_pct"], b["wt_kl"]])
        compare_cells(cells, fields)
    if "_2_" in name:
        schema, control = d["runs"][:2]
        for x, y in zip(schema["sleep_events"], control["sleep_events"], strict=True):
            assert (x["total_dream_items"], x["n_opt_steps"]) == (y["total_dream_items"], y["n_opt_steps"])


def test_kernel_v2_table():
    paths = sorted(RESULTS.glob("fast_kernel_bench_v2_qwen3-4b_*.json"))
    assert len(paths) == 2
    data = sorted([archive(p.name) for p in paths], key=lambda d: d["triton_available"])
    assert [d["triton_available"] for d in data] == [False, True]
    modes = [("dense_wonm", "(ref)"), ("fast_dense_wonm", "(exact)"),
             ("fast_dense_wonm_stream", "(exact stream)"), ("fast_dense_wonm_residual_bypass", "(residual-bypass)"),
             ("moe_wonm_ref", "(3D ref)"), ("fast_moe_wonm", "(v2 fused 3D)")]
    for mode, label in modes:
        moa = mode in {"moe_wonm_ref", "fast_moe_wonm"}
        cells = table_row(label, "WONM")
        overhead = []
        for i, d in enumerate(data):
            bench = d["moe_bench"] if moa else d
            p = bench[mode]
            t = p["ms_per_fact"]
            reference = "moe_wonm_ref" if moa else "dense_wonm"
            compare_cells([cells[i]], [t, bench[reference]["ms_per_fact"] / t])
            overhead.append(p["overhead_vram_mb"])
            if not moa:
                shape = d["shape"]
                dense = 2 * shape["n_layers"] * shape["d_model"] * shape["d_ff"]
                sparse = 4 * shape["top_k"] * shape["d_model"]
                assert dense / sparse == d["grad_buf_reduction_x"] == 684
                mb = (dense if mode == reference else sparse) / 1e6
                assert abs(p["grad_buf_mb"] - mb) <= 0.0005
                compare_cells([cells[2]], [(p["grad_buf_mb"], mb)] + ([] if mode == reference else [dense / sparse]))
        compare_cells([cells[3]], overhead)


def check_published(label, measured):
    for field, target in summary(label).items():
        value = measured[field]
        candidates = value if isinstance(value, tuple) else (value,)
        assert any(v == pytest.approx(target, abs=1e-10, rel=0) for v in candidates), (label, field, target, value)


def recursive_metrics(name):
    d = archive(name)
    arms = d["arms"]
    rem = arms[REM]
    f = rem["final"]
    audits = [rem[f"sleep{i}_event"]["rem_audit"] for i in (2, 3)]
    out = {k: f[k] for k in ("ac_direct_em", "mmlu_285_pct", "wt_ppl", "wt_kl")}
    for i, audit in zip((2, 3), audits):
        rows = audit["probe_rows"]
        eligible = [r for r in rows if r["kind"] == "linked" and (i == 2 or not r["heldout"])]
        distractors = [r for r in rows if r["kind"] != "linked"]
        passed = [r for r in rows if r["accepted"]]
        out[f"s{i}_recall_pct"] = pct(sum(r["accepted"] for r in eligible), len(eligible))
        out[f"s{i}_precision_pct"] = pct(sum(r["joint_exact"] for r in passed), len(passed))
        out[f"s{i}_fcr_pct"] = pct(sum(r["accepted"] for r in distractors), len(distractors))
    for arm, prefix in [(REM, ""), (NREM, "nrem_"), ("v1_wonm_no_sleep", "wake_"), ("lora_mb8", "lora_")]:
        ev = arms[arm]["final"]
        for split, key in [("c20", "rem_consolidated_20"), ("all30", "all_30"), ("h10", "rem_heldout_10")]:
            for form, metric in [("direct", "ad_direct_em"), ("para", "ad_para_direct_em")]:
                out[f"{prefix}{split}_ad_{form}"] = ev["em_by_rem_split"][key][metric]
        for k in ("wt_kl", "wt_ppl", "mmlu_285_pct"):
            out[prefix + k] = ev[k]
    out["nrem_atomic_em"] = arms[NREM]["final"]["ab_em"]
    if "qwen" in name:
        assert all(arms[NREM]["final"][m] == out["nrem_atomic_em"] for m in ("bc_em", "cd_em"))
    # Document precision of the stored percentages separately from item-count arithmetic.
    base_score = d["base"]["mmlu_285_pct"]
    delta_pp = round(f["mmlu_285_pct"] - base_score, 2)
    item_delta = pct(round(285 * f["mmlu_285_pct"] / 100) - round(285 * base_score / 100), 285)
    out["mmlu_delta_pp"] = (delta_pp, item_delta)
    for i in (1, 2, 3):
        out[f"s{i}_steps"] = rem[f"sleep{i}_event"]["n_opt_steps"]
    v = audits[-1]
    for k in ("hard_city", "hard_pact", "code"):
        count = sum(r["accepted"] and r["kind"] == k for r in v["probe_rows"])
        out[f"s3_{k}_fcr_pct"] = pct(count, 25)
    for short, field in [("true", "true_consolidated_chains"), ("pact", "hard_pact_distractors"), ("code", "code_distractors")]:
        h = v["dist_separation"][field]["mean_entropy"]
        out[f"s3_ent_{short}"] = out[f"s3_{short}_entropy"] = h
        out[f"s3_ent_{short}_vs_true_x"] = round(h / out["s3_ent_true"], 1)
    out["s3_n_false"] = sum(r["accepted"] and r["kind"] != "linked" for r in v["probe_rows"])
    return out


@pytest.mark.parametrize("suffix,label", [v[:2] for v in THREE_HOP])
def test_recursive_published_summaries(suffix, label):
    check_published(f"rem_sleep_3hop_{label}", recursive_metrics(f"rem_sleep_3hop_{suffix}.json"))


def natural_metrics(name):
    d = archive(name)
    arms = d["arms"]
    rem = arms[REM]
    s1, s2 = rem["sleep_events"]
    v = s2["rem_audit"]
    out = dict(v, n_schemas=len(d["schemas"]), sleep_lr=d["config"]["sleep_lr"],
               s1_steps=s1["n_opt_steps"], s2_steps=s2["n_opt_steps"], sleep2_steps_matched=s2["n_opt_steps"])
    for arm, short in [(REM, "rem"), (NREM, "nrem"), ("lora_mb8", "lora"), ("v1_wonm_no_sleep", "wake")]:
        f = arms[arm]["eval"]
        for field, metric in [("known_f1", "known_f1"), ("mmlu", "mmlu_acc"), ("wt_kl", "wt_kl"),
                              ("wt_ppl", "wt_ppl"), ("hop1_ab", "hop1_ab_em"), ("hop2_bc", "hop2_bc_em")]:
            out[f"{field}_{short}"] = f[metric]
        for form, raw in [("direct", "direct_ac_em"), ("dir", "direct_ac_em"), ("para", "unseen_para_ac_em")]:
            prefix = "" if arm == REM else short + "_"
            for split, label in [("rem_eligible_20", "elig20"), ("rem_heldout_10", "held10"),
                                 ("rem_consolidated", f"cons{v['n_true_accepted']}")]:
                out[f"{prefix}{label}_{form}_em"] = f[raw][split]
    out["nrem_all30_em"] = arms[NREM]["eval"]["direct_ac_em"]["all_30"]
    if "probe_rows" in v:
        for form in ("direct", "paraphrase"):
            def verdicts(arm):
                return {r["q1"]: r[form]["exact_match"] for r in arms[arm]["eval"]["raw_generations"]
                        if r["rem_split"] == "rem_eligible_20"}
            x, y = verdicts(REM), verdicts(NREM)
            assert x.keys() == y.keys()
            wins = sum(x[k] and not y[k] for k in x)
            losses = sum(y[k] and not x[k] for k in x)
            n = wins + losses
            p = min(1, 2 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n)
            out[f"elig20_{'para' if form == 'paraphrase' else form}_mcnemar_p"] = p
    return out


@pytest.mark.parametrize("suffix,label", [v[:2] for v in NATURAL])
def test_natural_published_summaries(suffix, label):
    check_published(f"rem_sleep_natural_5schema_{label}", natural_metrics(f"rem_sleep_natural_5schema_{suffix}.json"))


def test_natural_seed_summary():
    ms = [natural_metrics(f"rem_sleep_natural_5schema_smollm2-1.7b_s{seed}.json") for seed in SEEDS]
    names = {"recall": "rem_recall_pct", "precision": "rem_precision_pct", "fcr": "false_chain_rate_pct",
             "code_fcr": "code_false_pct", "lora_known": "known_f1_lora"}
    out = {"n_seeds": len(ms), "seeds": list(SEEDS)}
    for key in summary("rem_sleep_natural_5schema_3seed"):
        if key in out:
            continue
        tag, stat = key.rsplit("_", 1)
        field = names.get(tag, tag + ("_em" if "elig20" in tag else ""))
        vals = [m[field] for m in ms]
        out[key] = round((st.mean if stat == "mean" else st.stdev)(vals), 5 if tag == "wt_kl_rem" else 2)
    assert out == summary("rem_sleep_natural_5schema_3seed")


def test_seed_group_denominators_and_margin_grid():
    shared = []
    rows = []
    samples = []
    for s in SEEDS:
        name = f"rem_sleep_3hop_smollm2-1.7b_thm5_s{s}.json"
        data = archive(name)["arms"][REM]["sleep3_event"]["rem_audit"]["probe_rows"]
        shared.append({(r["q1"], r["kind"]) for r in data})
        rows.extend(data)
        samples.append(recursive_metrics(name))
    assert shared[0] == shared[1] == shared[2]
    d = summary("rem_sleep_3hop_thm5_3seed")
    yes = [r for r in rows if r["accepted"]]
    assert f"{sum(r['joint_exact'] for r in yes)}/{len(yes)}" == d["pooled_exact_over_accepted"]
    false = [r for r in rows if r["kind"] != "linked"]
    assert f"{sum(r['accepted'] for r in false)}/{len(false)}" == d["pooled_false_over_unlinked"]
    assert not any(r["accepted"] for r in false if r["kind"] in ("code", "hard_pact"))
    for key, metric in [("c20_ad_direct", "c20_ad_direct"), ("c20_ad_para", "c20_ad_para"),
                        ("nrem_c20_ad_direct", "nrem_c20_ad_direct"), ("s3_fcr", "s3_fcr_pct"),
                        ("s3_precision", "s3_precision_pct"), ("mmlu", "mmlu_285_pct"), ("wt_kl", "wt_kl")]:
        vals = [s[metric] for s in samples]
        for stat, fn in [("mean", st.mean), ("sd", st.stdev)]:
            assert round(fn(vals), 5 if key == "wt_kl" else 2) == d[f"{key}_{stat}"]
    grid = archive("theorem5_depth3_ablation.json")
    axes = grid["depth3_per_origin_roc_and_plateau"]["plateau_2d_at_recorded_hop2"]
    assert (len(axes["tau_M3_grid"]), len(axes["tau_H3_grid"])) == (7, 6)
    for ancestral, expected in [(1.0, 0), (3.0, 39)]:
        cells = 0
        for margin in axes["tau_M3_grid"]:
            for entropy in axes["tau_H3_grid"]:
                thresholds = dict(min_logp=axes["fixed_min_logp"], min_margin=margin,
                                  max_entropy=entropy, min_hop2_margin=ancestral)
                hits = sum(gate(dict(r["hop2_confidence"], text=r["c_hat"]),
                                dict(r["hop3_confidence"], text=r["d_hat"]), thresholds, 3) for r in false)
                cells += hits / len(false) <= 0.05
        assert cells == expected
    assert f"{cells}/42" == d["pooled_cells_fcr_le_5"]



def test_checkpoint_ranking_and_pre_rounding_contrasts():
    def mean(n, arm, measure):
        return st.mean(measure(final(cl_file(n, s), arm)) for s in SEEDS)

    kl = lambda p: p["wt_kl"]
    c1 = lambda p: p["cycle_f1s"]["cycle1_f1"]
    worst = lambda p: min(p["cycle_f1s"].values())
    assert round(mean(1000, "o_lora", kl) / mean(1000, ORTHO, kl), 2) == 34.01
    assert round(mean(2000, ORTHO, c1) - mean(2000, "replay_lora", c1), 2) == 22.49
    assert round(mean(2000, ORTHO, worst) - mean(2000, "o_lora", worst), 2) == 29.20
    wins = Counter()
    for seed in SEEDS:
        by_arm = runs(cl_file(1000, seed))
        for t in range(250, 1001, 250):
            snapshots = {a: next(p for p in tr["points"] if p["n_seen"] == t) for a, tr in by_arm.items()}
            top = max(p["new_f1"] for p in snapshots.values())
            first, = [a for a, p in snapshots.items() if p["new_f1"] == top]
            wins[first] += 1
    assert wins == {ORTHO: 8, "replay_lora": 4}


def test_qwen_pre_sleep_bridges_and_final_retention_are_different_populations():
    arms = archive("rem_sleep_natural_5schema_qwen_qwen3-4b_s42.json")["arms"]
    rows = arms[REM]["sleep_events"][-1]["rem_audit"]["probe_rows"]
    linked = [r for r in rows if r["kind"] == "linked"]
    assert len(linked) == 20
    assert sum(alias(r["hop1_confidence"]["text"], r["gold_bridge_aliases"]) for r in linked) == 3
    for arm in (REM, NREM, "lora_mb8"):
        assert len(arms[arm]["eval"]["raw_generations"]) == 30
        assert arms[arm]["eval"]["hop1_ab_em"] == pct(5, 30)


def test_tight_gate_repeated_origins_and_heldout_wording():
    from itertools import combinations

    populations = []
    for s in SEEDS:
        arms = archive(f"rem_sleep_3hop_smollm2-1.7b_thm5_s{s}.json")["arms"]
        rows = arms[REM]["sleep3_event"]["rem_audit"]["probe_rows"]
        populations.append({r["q1"] for r in rows if r["kind"] == "linked" and not r["heldout"]})
    assert all(len(p) == 20 for p in populations)
    assert [len(a & b) for a, b in combinations(populations, 2)] == [14, 14, 13]
    assert (len(set.union(*populations)), len(set.intersection(*populations))) == (29, 10)
    for arm, expected in [(REM, [10, 0]), (NREM, [10, 10]), ("v1_wonm_no_sleep", [10, 0])]:
        held = arms[arm]["final"]["em_by_rem_split"]["rem_heldout_10"]
        assert [held["ad_direct_em"], held["ad_para_direct_em"]] == expected


@pytest.mark.parametrize("suffix,hits,delta", [("s42", 132, 1.05), ("thm5_s777", 134, 1.75)])
def test_mmlu_change_from_285_items(suffix, hits, delta):
    d = archive(f"rem_sleep_3hop_smollm2-1.7b_{suffix}.json")
    assert d["base"]["mmlu_285_pct"] == pct(129, 285)
    assert d["arms"][REM]["final"]["mmlu_285_pct"] == pct(hits, 285)
    assert pct(hits - 129, 285) == delta


def test_kernel_v2_exact_bytes_and_moe_shape():
    for path in sorted(RESULTS.glob("fast_kernel_bench_v2_qwen3-4b_*.json")):
        d = archive(path.name)
        cfg = d["shape"]
        native = 2 * cfg["n_layers"] * cfg["d_model"] * cfg["d_ff"]
        sparse = 4 * cfg["d_model"] * cfg["top_k"]
        assert (native, sparse, round(native / 1e6, 2)) == (1793064960, 2621440, 1793.06)
        toy = d["moe_bench"]["shape"]
        assert (toy["n_layers"], toy["d_model"], toy["num_experts"]) == (4, 256, 16)


def test_code_import_recall_round_once():
    from fractions import Fraction

    sizes = dict(velox_ledger=3, kestrel_dag=4, aegis_rbac=4, prism_frame=3,
                 chrono_rollup=4, quarry_flags=5)

    def recall(rows):
        fractions = []
        for row in rows:
            n = sizes[row["repo"]]
            hits = round(n * row["import_recall_pct"] / 100)
            assert round(100 * hits / n, 1) == row["import_recall_pct"]
            fractions.append(Fraction(hits, n))
        return 100 * st.mean(fractions)

    for name, arm, rounded in [
        (CODE_RUNS[3][0], "schema_sleep_code", 58.3),
        (CODE_RUNS[4][0], "nrem_sleep_code", 54.2),
        (CODE_RUNS[0][0], "nrem_sleep_code", 33.3),
    ]:
        result, = [r for r in archive(name)["runs"] if r["name"] == arm]
        assert round(float(recall(result["phase2_v2"]["v2_migration_details"])), 1) == rounded
    schema, nrem, wake = archive(CODE_RUNS[3][0])["runs"]
    assert round(float(recall(schema["phase1_v1"]["v1_unseen_details"])
                       - recall(nrem["phase1_v1"]["v1_unseen_details"])), 1) == 22.2
    assert round(float(recall(schema["phase2_v2"]["sibling_details"])
                       / recall(wake["phase2_v2"]["sibling_details"])), 2) == 5.85



@pytest.mark.parametrize("seed,expected", [(123, (0.8705, 0.8560, 0.8565)), (777, (0.8690, 0.9215, 0.8410))])
def test_natural_auroc_from_all_cross_class_pairs(seed, expected):
    name = f"rem_sleep_natural_5schema_smollm2-1.7b_s{seed}.json"
    rows = archive(name)["arms"][REM]["sleep_events"][-1]["rem_audit"]["probe_rows"]
    for score, target in zip((lambda r: -r["winner_entropy"], lambda r: r["winner_margin"],
                              lambda r: r["winner_margin"] - r["runner_up_margin"]), expected):
        positives = [score(r) for r in rows if r["kind"] == "linked"]
        negatives = [score(r) for r in rows if r["kind"] != "linked"]
        assert len(positives) * len(negatives) == 1000
        assert st.mean((a > b) + 0.5 * (a == b) for a in positives for b in negatives) == target


def test_gemma_published_deltas():
    prefix = "wonm_sleep_moe_v2_gemma4-26b-a4b_n500_"
    a, b, raw = (archive(prefix + mode + ".json") for mode in ("chat_ortho", "chat_kl", "stress"))
    arm = "v2_sleep_moe_kl"
    x, y, z = (d["trajectories"][arm]["points"][-1] for d in (a, b, raw))
    hard = raw["trajectories"]["v1_moe_hard_c1"]["points"][-1]["new_f1"]
    events = a["trajectories"][arm]["sleep_events"]
    first_a, first_b = (d["trajectories"][arm]["points"][0] for d in (a, b))
    assert (a["kl_anchor_mode"], b["kl_anchor_mode"]) == ("chat", "chat")
    check_published("gemma4_26b_moe_chat_ortho", dict(x, **{
        "n_neocortex_targets": a["trajectories"][arm]["n_neocortex_targets"],
        "n_layers": a["n_layers"], "num_experts": a["num_experts"],
        "c1_f1": x["cycle_f1s"]["cycle1_f1"], "c4_f1": x["cycle_f1s"]["cycle4_f1"],
        "new_vs_raw_pp": x["new_f1"] - z["new_f1"], "new_vs_chat_pp": x["new_f1"] - y["new_f1"],
        "known_vs_chat_pp": x["known_f1"] - y["known_f1"], "mmlu_vs_chat_pp": x["mmlu_acc"] - y["mmlu_acc"],
        "chat_unproj_wt_kl": y["wt_kl"], "chat_kl_reduction_x": round(y["wt_kl"] / x["wt_kl"], 2),
        "base_chat_ppl_ortho": a["base"]["wt_ppl"], "base_chat_ppl_unproj": b["base"]["wt_ppl"],
        "last_stored_bg_ratio": events[-1]["stored_bg_proj_energy_ratio"],
        "last_stored_mem_ratio": events[-1]["stored_mem_proj_energy_ratio"],
        "max_adapter_bg_ratio": max(e["bg_proj_energy_ratio"] for e in events),
        "max_adapter_mem_ratio": max(e["mem_proj_energy_ratio"] for e in events),
        "pre_sleep1_vram_gb": first_a["peak_vram_gb"], "chat_unproj_pre_sleep1_vram_gb": first_b["peak_vram_gb"],
        "peak_vram_diff_vs_chat_gb": y["peak_vram_gb"] - x["peak_vram_gb"]}))
    on, off, wt = (p["new_f1"] for p in (x, y, z))
    check_published("gemma4_26b_moe", dict(v1_new_f1=hard, raw_wt_sleep_new_f1=wt, raw_vs_v1_pp=wt-hard,
                    chat_kl_sleep_new_f1=off, chat_vs_raw_pp=off-wt, chat_vs_v1_pp=off-hard,
                    chat_ortho_new_f1=on, chat_ortho_vs_raw_pp=on-wt, chat_ortho_vs_chat_pp=on-off))


def test_qwen_10000_published_deltas():
    d = archive(Q10)
    v = {}
    for arm, tag in ((ORTHO, "ortho"), (ROLL, "rollover")):
        p = final(Q10, arm)
        for key in ("new_f1", "new_em", "known_f1", "wt_ppl", "wt_kl", "cycle_fill_pct", "ever_fill_pct", "peak_vram_gb"):
            v[tag + "_" + key] = p[key]
        v[tag + "_mmlu"] = p["mmlu_acc"]
        for cycle in (1, 20):
            v[f"{tag}_c{cycle}_f1"] = p["cycle_f1s"][f"cycle{cycle}_f1"]
    o, r = (final(Q10, a) for a in (ORTHO, ROLL))
    events = runs(Q10)[ORTHO]["sleep_events"]
    v.update(n_seen=o["n_seen"], raw_cap_pct=round(100 * o["n_seen"] * d["top_k"] / (36 * int(9728 * 0.85)), 2),
             ortho_last_bg_rms=events[-1]["bg_proj_energy_ratio"],
             ortho_max_bg_rms=max(e["bg_proj_energy_ratio"] for e in events),
             ortho_mmlu_delta_vs_base_pp=o["mmlu_acc"] - d["base"]["mmlu_acc"],
             c20_ratio_x=round(v["ortho_c20_f1"] / v["rollover_c20_f1"], 2),
             c20_delta_pp=v["ortho_c20_f1"] - v["rollover_c20_f1"],
             new_ratio_x=round(o["new_f1"] / r["new_f1"], 2), new_delta_pp=o["new_f1"] - r["new_f1"],
             known_delta_pp=o["known_f1"] - r["known_f1"], mmlu_delta_pp=o["mmlu_acc"] - r["mmlu_acc"])
    check_published("ortho_sleep_qwen3_4b_n10000", v)


@pytest.mark.parametrize("n", [1000, 2000])
def test_head_to_head_seed42_summary_and_2000_table(n):
    v = {}
    labels = {ORTHO: "ortho", "replay_lora": "replay", "o_lora": "olora",
              "seq_mlp_edit": "memit", "ewc_online": "ewc"}
    for arm in runs(cl_file(n, 42)):
        p = final(cl_file(n, 42), arm)
        label = labels[arm]
        for k in ("new_f1", "known_f1", "wt_ppl", "wt_kl"):
            v[f"{label}_{k}"] = p[k]
        v[f"{label}_mmlu"] = p["mmlu_acc"]
        for cohort, score in p["cycle_f1s"].items():
            v[label + "_" + cohort.replace("cycle", "c")] = score
        v[label + "_min_cohort_f1"] = min(p["cycle_f1s"].values())
        v[f"kl_cut_vs_{label}_x"] = round(p["wt_kl"] / final(cl_file(n, 42), ORTHO)["wt_kl"], 2)
        if n == 2000:
            t = summary("baselines_cl_smollm2_n2000_3seed")["arms"][arm]
            cells = table_row(f"| `{arm}` |", "+/-")
            order = ("new_f1", "c1", "min_cohort", "known_f1", "hm", "mmlu", "wt_ppl", "wt_kl")
            compare_cells(cells, [t[f"{field}_{stat}"] for field in order for stat in ("mean", "sd")])
    check_published(f"baselines_cl_smollm2_n{n}", v)



@pytest.mark.parametrize("index,label", [(4, "qwen3_4b"), (5, "smollm2")])
def test_code_v32_published_metrics(index, label):
    arms = archive(CODE_RUNS[index][0])["runs"]
    values = {}
    for prefix, arm in zip(("", "nrem_", "wake_"), arms, strict=True):
        a, b = arm["phase1_v1"], arm["phase2_v2"]
        fields = {}
        for phase, p in [("p1", a), ("p2", b)]:
            for short, key in [("humaneval_pct", "humaneval_pct"), ("mmlu_pct", "mmlu_285_pct"), ("wt_kl", "wt_kl")]:
                fields[f"{phase}_{short}"] = p[key]
                if phase == "p2":
                    fields[short] = p[key]
        hits, migrated, siblings = (sum(r["passed"] for r in rows) for rows in
                                    (a["v1_unseen_details"], b["v2_migration_details"], b["sibling_details"]))
        fields.update(p1_unseen_passed=hits, p1_unseen_pct=round(100*hits/6, 1), p1_seen_pct=a["v1_seen_pct"],
                      p1_imp_rec=a["cross_file_import_recall_pct"], p1_sym_rec=a["v1_unseen_symbol_recall_pct"],
                      p1_imp_err=a["v1_unseen_reasons"].get("import_err", 0),
                      p2_v2_mig_passed=migrated, p2_v2_mig_pct=pct(migrated, 2),
                      p2_v2_imp_rec=b["v2_migration_import_recall_pct"], p2_unseen_passed=migrated+siblings,
                      p2_v2_seen_pct=b["v2_seen_pct"], v2_seen_pct=b["v2_seen_pct"], p2_sib_seen_pct=b["sibling_seen_ret_pct"],
                      p2_zero_stale_pct=pct(sum(not r["stale_symbols"] for r in b["v2_migration_details"]), 2),
                      p2_sib_unseen_passed=siblings, p2_sib_unseen_pct=pct(siblings, 4),
                      p2_sib_imp_err=b["sibling_reasons"].get("import_err", 0), pooled_passed=hits+migrated+siblings)
        for metric in ("imp", "sym"):
            val = b["sibling_import_recall_pct" if metric == "imp" else "sibling_symbol_recall_pct"]
            fields[f"sib_{metric}_rec"] = fields[f"p2_sib_{metric}_rec"] = val
        values.update({prefix+k: v for k, v in fields.items()})
    for i, e in enumerate(arms[0]["sleep_events"], 1):
        values[f"c{i}_rows"] = e["total_dream_items"]
        values[f"c{i}_steps"] = e["n_opt_steps"]
    if label == "qwen3_4b":
        for control in ("wake_", "nrem_"):
            assert values[control+"pooled_passed"] == 1
        values.update(pooled_unseen_passed=values["pooled_passed"], pooled_unseen_pct=pct(values["pooled_passed"], 12),
                      pooled_ratio_vs_controls_x=values["pooled_passed"] / values["nrem_pooled_passed"],
                      p2_kl_cut_vs_v31_x=round(archive(CODE_RUNS[2][0])["runs"][0]["phase2_v2"]["wt_kl"]
                                               / values["p2_wt_kl"], 2))
    check_published("repo_schema_sleep_v3_2_" + label, values)



def test_seed42_depth3_auc_grid_and_paired_distractor_outcomes():
    def rows(suffix):
        return archive("rem_sleep_3hop_smollm2-1.7b_" + suffix + ".json")["arms"][REM]["sleep3_event"]["rem_audit"]["probe_rows"]

    loose, tight = rows("s42"), rows("thm5_s42")
    positives = [r for r in tight if r["kind"] == "linked" and not r["heldout"]]
    negatives = [r for r in tight if r["kind"] != "linked"]
    assert (len(positives), len(negatives)) == (20, 75)
    s = summary("theorem5_ancestral_margin_ablation")

    def lower_margin(r):
        return min(r["hop2_confidence"]["first_margin"], r["hop3_confidence"]["min_margin"])

    for field, score in [
        ("auroc_joint_min_margin", lower_margin),
        ("auroc_theorem5_composite", lambda r: lower_margin(r) - 2 * r["hop3_confidence"]["mean_entropy"]),
        ("auroc_leaf_neg_entropy", lambda r: -r["hop3_confidence"]["mean_entropy"]),
    ]:
        pairs = ((score(p), score(n)) for p in positives for n in negatives)
        assert round(st.mean((p > n) + 0.5 * (p == n) for p, n in pairs), 4) == s[field]

    by_name = {r["q1"]: r["accepted"] for r in loose if r["kind"] != "linked"}
    assert {r["q1"] for r in negatives} == by_name.keys()
    flips = Counter((by_name[r["q1"]], r["accepted"]) for r in negatives)
    assert flips == {(True, False): 14, (False, False): 61}
    assert 2 / 2**14 == s["mcnemar_fcr_p"]
    assert 2 * math.comb(75, 14) / math.comb(150, 14) == pytest.approx(s["fisher_fcr_p"], abs=1e-15)
    depth = archive("theorem5_depth3_ablation.json")["depth3_per_origin_roc_and_plateau"]
    for name, tag in (("plateau_2d_at_recorded_hop2", "3_0"), ("plateau_2d_at_legacy_hop2_1_0", "1_0")):
        grid = depth[name]
        zero = 0
        for cell in grid["cells"]:
            thresholds = dict(min_logp=grid["fixed_min_logp"], min_margin=cell["tau_M3"],
                              max_entropy=cell["tau_H3"], min_hop2_margin=cell["tau_hop2"])
            keep = [r for r in tight if gate(dict(r["hop2_confidence"], text=r["c_hat"]),
                                             dict(r["hop3_confidence"], text=r["d_hat"]), thresholds, 3)]
            assert len(keep) == cell["n_accepted"]
            n_false = sum(r["kind"] != "linked" for r in keep)
            assert n_false == cell["n_false_unlinked"]
            assert pct(sum(r["joint_exact"] for r in keep), len(keep)) == cell["joint_precision_pct"]
            zero += n_false == 0
        assert f"{zero}/{len(grid['cells'])}" == s["cells_zero_fcr_hop2_" + tag]

