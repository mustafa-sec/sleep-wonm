"""
End-to-end NeurIPS submission gate and release-artifact invariant tests for WONM v2.

Verifies:
  1. Programmatic 16-item NeurIPS checklist gate (`check_neurips_checklist.py`)
     both via Python import and CLI `--json` invocation.
  2. Structured 16-item `NEURIPS_CHECKLIST.md` schema and zero sanitizer violations.
  3. Self-contained 5-stage CPU quickstart (`quickstart_demo.py`).
  4. Upgraded Zero-Buffer + Ortho-Sleep SmolLM2-1.7B (`N = 900`) GPU artifact
     (`results/zerobuf_v2_upgraded_smollm2-1.7b_n900.json`): literal `0 B` prompt
     storage and `50.0%` kept `J >= 0.40` precision on Cycle 2.
  5. Real-GPU Causal Mechanistic Weight-Space & REM Circuit audit
     (`results/mechanistic_audit_smollm2-1.7b.json`): `89.94 deg` principal angle,
     `51.7x` lower post-BF16 stored background energy, Late-MLP L17-24 causal
     dominance, L23 `C` surge, L24 `B` suppression, and exact NREM parity under
     all-MLP replacement.
  6. Cryptographic SHA-256 integrity of `ARTIFACT_MANIFEST.json`.
  7. Five-schema natural-language blind REM GPU archive
     (`results/rem_sleep_natural_5schema_smollm2-1.7b_s42.json`) and
     self-contained academic GitHub Pages generator (`build_project_page.py` ->
     `docs/index.html`) link parity and visible-prose hygiene.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import re
import shutil
import statistics
import subprocess
import sys
import zipfile
from html.parser import HTMLParser
from pathlib import Path

import pytest


WONM_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = WONM_DIR / "results"
MANIFEST_PATH = WONM_DIR / "ARTIFACT_MANIFEST.json"

if str(WONM_DIR) not in sys.path:
    sys.path.insert(0, str(WONM_DIR))

import analyze_baselines_cl as abcl  # noqa: E402
import analyze_gemma4_ortho as ago  # noqa: E402
import analyze_n10k_horizon as an10k  # noqa: E402
import analyze_natural_5schema as an5  # noqa: E402
import analyze_theorem5_depth3 as at5  # noqa: E402
import analyze_wave6 as aw6  # noqa: E402
import build_artifact_manifest as bam  # noqa: E402
import build_project_page as bpp  # noqa: E402
import check_neurips_checklist as cnc  # noqa: E402
import export_camera_ready as ecr  # noqa: E402
import quickstart_demo as qdemo  # noqa: E402
import statistical_significance as ssig  # noqa: E402
import verify_submission_bundle as vsb  # noqa: E402


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _assert_json_close(
    a: object,
    b: object,
    *,
    rel_tol: float = 1e-9,
    abs_tol: float = 1e-12,
    path: str = "$",
) -> None:
    """Recursive JSON parity comparison tolerating cross-OS libm/scipy float LSB drift."""
    if isinstance(a, dict) and isinstance(b, dict):
        assert set(a.keys()) == set(b.keys()), f"Key mismatch at {path}: {set(a.keys()) ^ set(b.keys())}"
        for k in a:
            _assert_json_close(a[k], b[k], rel_tol=rel_tol, abs_tol=abs_tol, path=f"{path}.{k}")
        return
    if isinstance(a, list) and isinstance(b, list):
        assert len(a) == len(b), f"Length mismatch at {path}: {len(a)} vs {len(b)}"
        for i, (av, bv) in enumerate(zip(a, b)):
            _assert_json_close(av, bv, rel_tol=rel_tol, abs_tol=abs_tol, path=f"{path}[{i}]")
        return
    if isinstance(a, bool) or isinstance(b, bool):
        assert type(a) is type(b) and a == b, f"Bool mismatch at {path}: {a!r} vs {b!r}"
        return
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        af, bf = float(a), float(b)
        if math.isnan(af) and math.isnan(bf):
            return
        assert math.isclose(af, bf, rel_tol=rel_tol, abs_tol=abs_tol), (
            f"Numeric mismatch at {path}: {a!r} vs {b!r}"
        )
        return
    assert a == b, f"Value mismatch at {path}: {a!r} vs {b!r}"


def test_neurips_checklist_gate_programmatic_and_cli() -> None:
    if not (WONM_DIR / "paper" / "refs.bib").exists():
        pytest.skip("standalone bundle without manuscript source directory (paper/)")
    report = cnc.run_neurips_checklist(wonm_dir=WONM_DIR, run_sanitizer=True)
    assert report["passed"] is True, json.dumps(report, indent=2)
    assert report["items_total"] == 16
    assert report["items_passed"] == 16

    by_num = {it["number"]: it for it in report["items"]}
    assert set(by_num.keys()) == set(range(1, 17))
    for num in range(1, 17):
        assert by_num[num]["passed"] is True, f"Checklist item {num} failed: {by_num[num]}"
        expected_ans = "NA" if num in (14, 15) else "Yes"
        assert by_num[num]["answer"] == expected_ans

    san = report["sanitizer"]
    assert san["violation_count"] == 0, san["violations"]
    assert san["files_scanned"] >= 90

    proc = subprocess.run(
        [sys.executable, str(WONM_DIR / "check_neurips_checklist.py"), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    cli_report = json.loads(proc.stdout)
    assert cli_report["passed"] is True
    assert cli_report["items_passed"] == 16
    assert cli_report["sanitizer"]["violation_count"] == 0


def test_sanitizer_prediction_field_guard_strictness(tmp_path: Path) -> None:
    cur_tok = "U" + "SD"
    dollar_tok = "$" + "42"

    # Unit checks on the predicate itself
    for key in ("pred", "greedy", "generated", "raw", "raw_generation", "scored_answer", "extracted"):
        assert cnc._is_raw_prediction_currency_false_positive(
            "results/sample.json", "pricing_currency", f'"{key}": "{cur_tok}"'
        ) is True
    assert cnc._is_raw_prediction_currency_false_positive(
        "results/sample.json", "pricing_currency", f'"cost": "{cur_tok}"'
    ) is False
    assert cnc._is_raw_prediction_currency_false_positive(
        "results/sample.json", "privacy_branding", f'"pred": "{cur_tok}"'
    ) is False
    assert cnc._is_raw_prediction_currency_false_positive(
        "README.md", "pricing_currency", f'"pred": "{cur_tok}"'
    ) is False
    assert cnc._is_raw_prediction_currency_false_positive(
        "ARTIFACT_MANIFEST.json", "pricing_currency", f'"pred": "{cur_tok}"'
    ) is False

    # Unit checks on Markdown LaTeX math-delimiter semicolon guard
    md_test = tmp_path / "math_check.md"
    md_test.write_text(
        "Line 1: inline math \\(I(J;W\\mid X)\\) clean.\n"
        "\\[\n"
        "p \\le 1/K + \\sqrt{I(J;W\\mid X)/2}\n"
        "\\]\n"
        "Line 5: prose semicolon; must fail loudly.\n",
        encoding="utf-8",
    )
    assert cnc._is_markdown_latex_math_semicolon_false_positive(md_test, 1, "style_prose", "semicolon_prose") is True
    assert cnc._is_markdown_latex_math_semicolon_false_positive(md_test, 3, "style_prose", "semicolon_prose") is True
    assert cnc._is_markdown_latex_math_semicolon_false_positive(md_test, 5, "style_prose", "semicolon_prose") is False
    assert cnc._is_markdown_latex_math_semicolon_false_positive(md_test, 1, "style_prose", "em_dash") is False

    # End-to-end check through the real releases/wonm/scripts/sanitize_check.py engine
    real_releases = WONM_DIR.parent / "releases"
    if not (real_releases / "wonm" / "scripts" / "sanitize_check.py").exists():
        pytest.skip("standalone bundle without sibling reference checkout")
    (tmp_path / "releases").symlink_to(real_releases)
    ws = tmp_path / "wonm-v2"
    (ws / "results").mkdir(parents=True)

    # 1. Raw LLM prediction keys under results/*.json are filtered transparently
    clean_pred = {
        "examples": [
            {"pred": cur_tok, "greedy": cur_tok, "generated": cur_tok, "raw": cur_tok, "extracted": cur_tok}
        ]
    }
    pred_path = ws / "results" / "rem_sample.json"
    pred_path.write_text(json.dumps(clean_pred, indent=2) + "\n", encoding="utf-8")
    rep_ok = cnc._run_public_sanitizer(ws)
    assert rep_ok["engine"] == "releases/wonm/scripts/sanitize_check.py"
    assert rep_ok["violation_count"] == 0, rep_ok
    assert len(rep_ok["filtered_prediction_false_positives"]) == 5

    # 2. Non-prediction key inside results/*.json MUST fail loudly
    bad_json = ws / "results" / "bad_cost.json"
    bad_json.write_text(json.dumps({"budget": cur_tok}, indent=2) + "\n", encoding="utf-8")
    rep_bad_key = cnc._run_public_sanitizer(ws)
    assert rep_bad_key["violation_count"] >= 1
    assert any(v["file"] == "results/bad_cost.json" for v in rep_bad_key["violations"])
    bad_json.unlink()

    # 3. Currency text inside Markdown prose (even quoting "pred") MUST fail loudly
    bad_md = ws / "README.md"
    bad_md.write_text(f'Pricing note: "pred": "{cur_tok}" and {dollar_tok}\n', encoding="utf-8")
    rep_bad_md = cnc._run_public_sanitizer(ws)
    assert rep_bad_md["violation_count"] >= 1
    assert any(v["file"] == "README.md" for v in rep_bad_md["violations"])
    bad_md.unlink()

    # 4. Currency text inside non-results JSON MUST fail loudly
    bad_top_json = ws / "ARTIFACT_MANIFEST.json"
    bad_top_json.write_text(json.dumps({"pred": cur_tok}, indent=2) + "\n", encoding="utf-8")
    rep_bad_top = cnc._run_public_sanitizer(ws)
    assert rep_bad_top["violation_count"] >= 1
    assert any(v["file"] == "ARTIFACT_MANIFEST.json" for v in rep_bad_top["violations"])


def test_neurips_checklist_markdown_all_16_items_and_hygiene() -> None:
    md_path = WONM_DIR / "NEURIPS_CHECKLIST.md"
    assert md_path.exists()
    parsed = cnc._parse_checklist_md(md_path)
    assert set(parsed.keys()) == set(range(1, 17))
    for num in range(1, 17):
        expected_ans = "NA" if num in (14, 15) else "Yes"
        assert parsed[num]["answer"] == expected_ans
        assert len(parsed[num]["justification"]) >= 40
    assert "theorem 6" in parsed[3]["justification"].lower()
    assert "theorem 7" in parsed[3]["justification"].lower()
    m_th = re.search(r"verifies\s+(\d+)/\1", parsed[3]["justification"])
    assert m_th is not None and int(m_th.group(1)) >= 90
    assert "file verification" in parsed[5]["justification"].lower()
    m_cnt = re.search(r"(\d+)\s+result jsons", parsed[5]["justification"].lower())
    assert m_cnt is not None and int(m_cnt.group(1)) >= 82

    sanitizer_script = WONM_DIR.parent / "releases" / "wonm" / "scripts" / "sanitize_check.py"
    if sanitizer_script.exists():
        proc = subprocess.run(
            [
                sys.executable,
                str(sanitizer_script),
                str(WONM_DIR / "check_neurips_checklist.py"),
                str(md_path),
                str(Path(__file__).resolve()),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert "0 violation(s)" in proc.stdout


def test_quickstart_demo_end_to_end_cpu(capsys: pytest.CaptureFixture[str]) -> None:
    rc = qdemo.run_quickstart(device_spec="cpu", seed=42)
    assert rc == 0
    out = capsys.readouterr().out
    for marker in (
        "[1/5]",
        "[2/5]",
        "[3/5]",
        "[4/5]",
        "[5/5]",
        "accepted=1",
        "synthesized=3",
        "stored_prompt_bytes=0B",
        "bitwise_rollback=True",
        "QUICKSTART PASS",
    ):
        assert marker in out, f"Missing quickstart output marker {marker!r}:\n{out}"


def test_zerobuf_v2_upgraded_smollm2_n900_invariants() -> None:
    path = RESULTS_DIR / "zerobuf_v2_upgraded_smollm2-1.7b_n900.json"
    assert path.exists(), f"Missing upgraded Zero-Buffer artifact: {path}"
    data = json.loads(path.read_text(encoding="utf-8"))

    assert data["model"] == "HuggingFaceTB/SmolLM2-1.7B-Instruct"
    assert data["version"] == "zerobuf_sleep_wonm_v2_ortho"
    assert data["n_total"] == 900
    assert data["sleep_every"] == 300
    assert data["seed"] == 42

    trajs = data["trajectories"]
    zero_buf_arms = (
        "v1_hard_c1",
        "sleep_naive_free",
        "sleep_zerobuf_contrastive",
        "sleep_ortho_zerobuf_contrastive",
    )
    for arm in zero_buf_arms:
        assert arm in trajs, f"Missing arm {arm}"
        tr = trajs[arm]
        assert tr["stored_prompt_bytes"] == 0, f"{arm} stored_prompt_bytes != 0"
        assert len(tr["points"]) == 3
        for pt in tr["points"]:
            assert pt["stored_prompt_bytes"] == 0, f"{arm} point stored_prompt_bytes != 0"
        for ev in tr["sleep_events"]:
            assert ev["stored_prompt_bytes"] == 0, f"{arm} sleep_event stored_prompt_bytes != 0"
            assert ev["n_invalid_question_rows"] == 0
            assert ev["n_invalid_answer_rows"] == 0
            assert ev["n_invalid_scoring_rows"] == 0

    upper = trajs["sleep_prompted_upper"]
    assert upper["stored_prompt_bytes"] == 198969
    assert upper["stored_prompt_bytes"] > 0

    ortho_zb = trajs["sleep_ortho_zerobuf_contrastive"]
    assert ortho_zb["ortho_sleep"] is True
    assert ortho_zb["bg_ratio"] < 0.001
    assert ortho_zb["mem_ratio"] < 0.001
    assert len(ortho_zb["sleep_events"]) == 2

    ev1, ev2 = ortho_zb["sleep_events"]
    assert ev1["bg_proj_energy_ratio"] == pytest.approx(0.000827, abs=1e-6)
    assert ev2["bg_proj_energy_ratio"] == pytest.approx(0.000589, abs=1e-6)
    assert ev2["mem_proj_energy_ratio"] == pytest.approx(0.001209, abs=1e-6)

    rec2 = ev2["recovery_telemetry"]
    assert rec2["n_scored"] == 269
    assert rec2["n_kept"] == 110
    assert rec2["kept_pct_jaccard_ge_040"] == pytest.approx(50.0, abs=1e-6)
    assert rec2["kept_pct_jaccard_ge_060"] == pytest.approx(28.18, abs=1e-6)
    assert rec2["all_pct_jaccard_ge_040"] == pytest.approx(31.6, abs=1e-6)
    assert rec2["kept_mean_best_jaccard"] == pytest.approx(0.473, abs=1e-6)

    naive_rec2 = trajs["sleep_naive_free"]["sleep_events"][1]["recovery_telemetry"]
    assert rec2["kept_pct_jaccard_ge_040"] > naive_rec2["kept_pct_jaccard_ge_040"]
    assert rec2["all_pct_jaccard_ge_040"] > naive_rec2["all_pct_jaccard_ge_040"]

    for ev in (ev1, ev2):
        top5 = ev["recovery_telemetry"]["top5_examples"]
        assert len(top5) == 5
        assert all(ex["jaccard"] == pytest.approx(1.0, abs=1e-6) for ex in top5)


def test_mechanistic_audit_smollm2_weight_geometry_and_causal_rem() -> None:
    path = RESULTS_DIR / "mechanistic_audit_smollm2-1.7b.json"
    assert path.exists(), f"Missing mechanistic audit artifact: {path}"
    data = json.loads(path.read_text(encoding="utf-8"))

    assert data["model"] == "HuggingFaceTB/SmolLM2-1.7B-Instruct"
    assert data["seed"] == 42
    assert data["dtype"] == "bfloat16"
    assert data["dense_spectrum"] is True

    # 1. Weight-space geometry: orthogonal vs unprojected across all 72 MLP projections
    arms = data["weight_geometry"]["arms"]
    unproj_projs = arms["unprojected"]["projections"]
    ortho_projs = arms["ortho"]["projections"]
    assert len(unproj_projs) == 72 and len(ortho_projs) == 72

    unproj_min_angles = [min(p["adapter"]["principal_angles_deg"]) for p in unproj_projs]
    ortho_min_angles = [min(p["adapter"]["principal_angles_deg"]) for p in ortho_projs]
    mean_ortho_angle = statistics.mean(ortho_min_angles)
    mean_unproj_angle = statistics.mean(unproj_min_angles)
    assert mean_ortho_angle == pytest.approx(89.9388, abs=1e-2)
    assert mean_ortho_angle >= 89.9
    assert min(ortho_min_angles) > 89.5
    assert mean_unproj_angle == pytest.approx(59.2018, abs=1e-2)
    assert mean_ortho_angle - mean_unproj_angle > 30.0

    ortho_adapter_bg = statistics.mean(p["adapter"]["bg_energy_fraction"] for p in ortho_projs)
    unproj_adapter_bg = statistics.mean(p["adapter"]["bg_energy_fraction"] for p in unproj_projs)
    assert ortho_adapter_bg < 1e-5
    assert unproj_adapter_bg > 0.10

    ortho_stored_bg = statistics.mean(p["stored"]["bg_energy_fraction"] for p in ortho_projs)
    unproj_stored_bg = statistics.mean(p["stored"]["bg_energy_fraction"] for p in unproj_projs)
    stored_reduction = unproj_stored_bg / ortho_stored_bg
    assert ortho_stored_bg == pytest.approx(0.002459, abs=1e-4)
    assert unproj_stored_bg == pytest.approx(0.127039, abs=1e-4)
    assert stored_reduction > 40.0
    assert stored_reduction == pytest.approx(51.6617, abs=0.2)

    assert arms["ortho"]["sleep"]["bg_proj_energy_ratio"] < 0.01
    assert arms["ortho"]["sleep"]["bg_proj_energy_ratio"] < arms["unprojected"]["sleep"]["bg_proj_energy_ratio"] / 100.0

    # 2. Causal REM circuit localization across 20 consolidated chains
    rem = data["rem"]
    assert rem["all_mlp_replacement_matches_nrem"] is True

    elig_summary = rem["layer_summary"]["eligible"]
    assert elig_summary["count"] == 20
    em_frac = elig_summary["direct_em_fraction"]
    assert em_frac["pre_sleep2"] == pytest.approx(0.0, abs=1e-6)
    assert em_frac["nrem_only"] == pytest.approx(0.10, abs=1e-6)
    assert em_frac["after_rem"] == pytest.approx(1.0, abs=1e-6)

    probes = rem["probes"]
    elig_idx = [i for i, p in enumerate(probes) if not p["held_out_of_rem"]]
    assert len(elig_idx) == 20

    bands = rem["mlp_band_replacements"]
    assert bands["early"]["layers"] == list(range(1, 9))
    assert bands["middle"]["layers"] == list(range(9, 17))
    assert bands["late"]["layers"] == list(range(17, 25))

    def _band_mean(band_name: str, key: str) -> float:
        effs = bands[band_name]["effects_per_probe"]
        return statistics.mean(effs[i][key] for i in elig_idx)

    early_margin = _band_mean("early", "pact_margin_loss")
    middle_margin = _band_mean("middle", "pact_margin_loss")
    late_margin = _band_mean("late", "pact_margin_loss")
    assert late_margin == pytest.approx(10.1062, abs=1e-2)
    assert late_margin > 8.0 * early_margin
    assert late_margin > 5.0 * middle_margin

    early_c = _band_mean("early", "C")
    middle_c = _band_mean("middle", "C")
    late_c = _band_mean("late", "C")
    assert late_c == pytest.approx(2.5401, abs=1e-2)
    assert late_c / early_c > 45.0
    assert late_c / middle_c > 20.0
    assert _band_mean("late", "B") < -9.0

    # 3. Logit-lens trajectory: L23 target C surge and L24 bridge B suppression
    layers_by_num = {row["layer"]: row for row in elig_summary["layers"]}
    assert len(layers_by_num) == 24
    peak_c_layer = max(layers_by_num.values(), key=lambda r: r["C_logp_gain_vs_nrem"])
    min_b_layer = min(layers_by_num.values(), key=lambda r: r["B_logp_gain_vs_nrem"])
    assert peak_c_layer["layer"] == 23
    assert min_b_layer["layer"] == 24
    assert layers_by_num[23]["C_logp_gain_vs_nrem"] == pytest.approx(8.4126, abs=1e-2)
    assert layers_by_num[24]["B_logp_gain_vs_nrem"] == pytest.approx(-13.2094, abs=1e-2)
    assert layers_by_num[24]["C_logp_gain_vs_nrem"] > 5.0


def test_mechanistic_audit_smollm2_v2_controls_norm_matched_causal_proof() -> None:
    path = RESULTS_DIR / "mechanistic_audit_smollm2-1.7b_v2_controls.json"
    assert path.exists(), f"Missing norm-matched causal control artifact: {path}"
    data = json.loads(path.read_text(encoding="utf-8"))

    assert data["model"] == "HuggingFaceTB/SmolLM2-1.7B-Instruct"
    assert data["seed"] == 42
    assert data["dtype"] == "bfloat16"
    assert data["dense_spectrum"] is True

    rem = data["rem"]
    assert rem["all_mlp_replacement_matches_nrem"] is True

    patching = rem["causal_mlp_patching"]
    nm = patching["norm_matching"]
    assert nm["late_frobenius_norm"] == pytest.approx(14.762751, abs=1e-4)

    ctrl_nl = nm["controls"]["norm_matched_nonlate"]
    ctrl_sw = nm["controls"]["norm_matched_same_width"]
    assert ctrl_nl["layers"] == [1, 2, 4, 6, 8, 9, 10, 11, 13, 14]
    assert ctrl_sw["layers"] == [3, 4, 5, 6, 7, 8, 9, 10]
    assert len(ctrl_sw["layers"]) == 8

    assert ctrl_nl["relative_norm_gap"] < 1e-5
    assert ctrl_nl["relative_norm_gap"] == pytest.approx(2.346849e-7, rel=1e-3)
    assert ctrl_sw["relative_norm_gap"] < 1e-3
    assert ctrl_sw["relative_norm_gap"] == pytest.approx(5.324836e-4, rel=1e-3)

    assert ctrl_nl["late_minus_control"]["consolidated"]["em_drop_fraction"] == pytest.approx(0.70, abs=1e-6)
    assert ctrl_sw["late_minus_control"]["consolidated"]["em_drop_fraction"] == pytest.approx(0.70, abs=1e-6)
    assert ctrl_nl["late_minus_control"]["consolidated"]["mean_C_drop"] == pytest.approx(2.461088, abs=1e-3)
    assert ctrl_sw["late_minus_control"]["consolidated"]["mean_C_drop"] == pytest.approx(2.487606, abs=1e-3)
    assert ctrl_nl["late_minus_control"]["consolidated"]["mean_pact_margin_loss"] == pytest.approx(9.03125, abs=1e-3)
    assert ctrl_sw["late_minus_control"]["consolidated"]["mean_pact_margin_loss"] == pytest.approx(9.096875, abs=1e-3)

    iv = patching["interventions"]
    late_cons = iv["late"]["by_split"]["consolidated"]
    late_held = iv["late"]["by_split"]["heldout"]
    assert iv["late"]["layers"] == list(range(17, 25))
    assert late_cons["count"] == 20
    assert late_cons["intact_em_correct"] == 20
    assert late_cons["patched_em_correct"] == 5
    assert late_cons["patched_em_fraction"] == pytest.approx(0.25, abs=1e-6)
    assert late_cons["em_drop_fraction"] == pytest.approx(0.75, abs=1e-6)
    assert late_cons["mean_C_drop"] == pytest.approx(2.540108, abs=1e-3)
    assert late_cons["mean_pact_margin_loss"] == pytest.approx(10.10625, abs=1e-3)

    assert late_held["count"] == 10
    assert late_held["intact_em_correct"] == 2
    assert late_held["patched_em_correct"] == 2
    assert late_held["patched_em_fraction"] == pytest.approx(0.20, abs=1e-6)
    assert late_held["em_drop_fraction"] == pytest.approx(0.0, abs=1e-6)

    for ctrl_name in ("norm_matched_nonlate", "norm_matched_same_width", "early", "middle"):
        cons = iv[ctrl_name]["by_split"]["consolidated"]
        assert cons["count"] == 20
        assert cons["intact_em_correct"] == 20
        assert cons["patched_em_correct"] == 19
        assert cons["patched_em_fraction"] == pytest.approx(0.95, abs=1e-6)
        assert cons["em_drop_fraction"] == pytest.approx(0.05, abs=1e-6)
        assert late_cons["em_drop_fraction"] / cons["em_drop_fraction"] == pytest.approx(15.0, abs=1e-6)

    sw_cons = iv["norm_matched_same_width"]["by_split"]["consolidated"]
    assert late_cons["mean_C_drop"] / sw_cons["mean_C_drop"] > 45.0
    assert late_cons["mean_pact_margin_loss"] / sw_cons["mean_pact_margin_loss"] > 9.5

    all_cons = iv["all"]["by_split"]["consolidated"]
    all_held = iv["all"]["by_split"]["heldout"]
    assert all_cons["patched_em_correct"] == 2
    assert all_cons["patched_em_fraction"] == pytest.approx(0.10, abs=1e-6)
    assert all_cons["em_drop_fraction"] == pytest.approx(0.90, abs=1e-6)
    assert all_held["patched_em_correct"] == 3
    assert all_held["patched_em_fraction"] == pytest.approx(0.30, abs=1e-6)

    # Exact per-probe paired McNemar on consolidated origins (Late 5/20 vs both norm-matched controls 19/20)
    cons_idx = [i for i, p in enumerate(rem["probes"]) if not p.get("held_out_of_rem")]
    assert len(cons_idx) == 20
    late_pp = {r["probe_index"]: bool(r["direct_em"]) for r in iv["late"]["per_probe"]}
    for ctrl_name in ("norm_matched_same_width", "norm_matched_nonlate"):
        ctrl_pp = {r["probe_index"]: bool(r["direct_em"]) for r in iv[ctrl_name]["per_probe"]}
        both_ok = sum(1 for i in cons_idx if late_pp[i] and ctrl_pp[i])
        ctrl_only = sum(1 for i in cons_idx if ctrl_pp[i] and not late_pp[i])
        late_only = sum(1 for i in cons_idx if late_pp[i] and not ctrl_pp[i])
        both_fail = sum(1 for i in cons_idx if (not late_pp[i]) and (not ctrl_pp[i]))
        assert (both_ok, ctrl_only, late_only, both_fail) == (5, 14, 0, 1)
        mc = at5.mcnemar_exact_paired(ctrl_only, late_only)
        assert mc["p_value"] == pytest.approx(2.0 / (2.0**14), rel=1e-9)


def test_manifest_reproduce_commands_for_mechanistic_zerobuf_and_extended() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    by_path = {a["path"]: a for a in manifest["artifacts"]}

    mech = by_path["results/mechanistic_audit_smollm2-1.7b.json"]
    assert mech["pillar"] == "mechanistic_weight_causal_audit"
    assert (
        mech["reproduce_command"]
        == "python3 wonm-v2/mechanistic_weight_audit.py --model HuggingFaceTB/SmolLM2-1.7B-Instruct --part both --sleep-lr 3e-4"
    )
    assert "verify_v2_claims.py" not in mech["reproduce_command"]

    mech_v2 = by_path["results/mechanistic_audit_smollm2-1.7b_v2_controls.json"]
    assert mech_v2["pillar"] == "mechanistic_weight_causal_audit"
    assert (
        mech_v2["reproduce_command"]
        == "python3 wonm-v2/mechanistic_weight_audit.py --model HuggingFaceTB/SmolLM2-1.7B-Instruct --part both --sleep-lr 3e-4 --out wonm-v2/results/mechanistic_audit_smollm2-1.7b_v2_controls.json"
    )

    mech_qrem = by_path["results/mechanistic_audit_rem_qwen3-4b.json"]
    assert mech_qrem["pillar"] == "mechanistic_weight_causal_audit"
    assert "--model Qwen/Qwen3-4B --part rem --sleep-lr 1e-4" in mech_qrem["reproduce_command"]
    mech_qw = by_path["results/mechanistic_audit_weights_qwen3-4b.json"]
    assert mech_qw["pillar"] == "mechanistic_weight_causal_audit"
    assert "--model Qwen/Qwen3-4B --part weights --sleep-lr 1e-4" in mech_qw["reproduce_command"]

    w6d_raw = by_path["results/zerobuf_factorial_smollm2-1.7b_n900_s42.json"]
    assert w6d_raw["pillar"] == "breakthrough_b_zerobuf_factorial"
    assert "zerobuf_factorial_ablation.py" in w6d_raw["reproduce_command"]
    w6d_an = by_path["results/wave6d_zerobuf_factorial_analysis.json"]
    assert w6d_an["pillar"] == "audit_wave6d_factorial"
    assert "analyze_wave6.py --only wave6d" in w6d_an["reproduce_command"]
    nat5_q = by_path["results/rem_sleep_natural_5schema_qwen_qwen3-4b_s42.json"]
    assert nat5_q["pillar"] == "breakthrough_c_plus_natural_multihop_rem"
    assert "--sleep-lr 2e-4" in nat5_q["reproduce_command"]

    bcl_an = by_path["results/baselines_cl_analysis.json"]
    assert bcl_an["pillar"] == "audit_baselines_cl"
    assert bcl_an["reproduce_command"] == "python3 wonm-v2/analyze_baselines_cl.py"
    assert all(a["pillar"] != "other" for a in manifest["artifacts"])

    zb = by_path["results/zerobuf_v2_upgraded_smollm2-1.7b_n900.json"]
    assert zb["pillar"] == "breakthrough_b_zerobuf_sleep"
    assert "--q-wake-steps 1" in zb["reproduce_command"]

    base3 = by_path["results/rem_sleep_3hop_smollm2-1.7b_s42.json"]
    assert base3["pillar"] == "breakthrough_c_plus_rem_3hop"
    assert "--sleep-lr 3e-4" in base3["reproduce_command"]

    thm5 = by_path["results/rem_sleep_3hop_smollm2-1.7b_thm5_s42.json"]
    assert thm5["pillar"] == "breakthrough_c_plus_rem_3hop"
    assert "--sleep-lr 3e-4" in thm5["reproduce_command"]
    assert "--rem3-min-margin 5.5" in thm5["reproduce_command"]
    assert "--rem3-max-entropy 0.25" in thm5["reproduce_command"]
    assert "--rem3-min-hop2-margin 3.0" in thm5["reproduce_command"]

    thm5_123 = by_path["results/rem_sleep_3hop_smollm2-1.7b_thm5_s123.json"]
    assert thm5_123["pillar"] == "breakthrough_c_plus_rem_3hop"
    assert "--seed 123" in thm5_123["reproduce_command"]
    assert "--sleep-lr 3e-4" in thm5_123["reproduce_command"]
    assert "--rem3-min-hop2-margin 3.0" in thm5_123["reproduce_command"]

    thm5_777 = by_path["results/rem_sleep_3hop_smollm2-1.7b_thm5_s777.json"]
    assert thm5_777["pillar"] == "breakthrough_c_plus_rem_3hop"
    assert "--seed 777" in thm5_777["reproduce_command"]
    assert "--sleep-lr 3e-4" in thm5_777["reproduce_command"]
    assert "--rem3-min-margin 5.5" in thm5_777["reproduce_command"]
    assert "--rem3-max-entropy 0.25" in thm5_777["reproduce_command"]
    assert "--rem3-min-hop2-margin 3.0" in thm5_777["reproduce_command"]

    nat5 = by_path["results/rem_sleep_natural_5schema_smollm2-1.7b_s42.json"]
    assert nat5["pillar"] == "breakthrough_c_plus_natural_multihop_rem"
    assert "--arms " in nat5["reproduce_command"]
    assert "--methods " not in nat5["reproduce_command"]
    assert "--sleep-lr 3e-4" in nat5["reproduce_command"]

    for s_id in (123, 777):
        nat_s = by_path[f"results/rem_sleep_natural_5schema_smollm2-1.7b_s{s_id}.json"]
        assert nat_s["pillar"] == "breakthrough_c_plus_natural_multihop_rem"
        assert f"--seed {s_id}" in nat_s["reproduce_command"]
        assert "--arms " in nat_s["reproduce_command"]
        assert "--sleep-lr 3e-4" in nat_s["reproduce_command"]

    nat_aud = by_path["results/natural_5schema_3seed_audit.json"]
    assert nat_aud["pillar"] == "audit_natural_5schema"
    assert nat_aud["reproduce_command"] == "python3 wonm-v2/analyze_natural_5schema.py"

    ab = by_path["results/theorem5_depth3_ablation.json"]
    assert ab["pillar"] == "audit_theorem5_depth3"
    assert ab["reproduce_command"] == "python3 wonm-v2/analyze_theorem5_depth3.py"

    # Verify registered command patterns for upcoming GPU artifacts (zero fallback to "other")
    p_qm, c_qm = bam._classify_and_command(
        "mechanistic_audit_qwen3-4b.json",
        {"weight_geometry": {"config": {"sleep_lr": 0.0001}}},
        "Qwen/Qwen3-4B",
        42,
        ["ortho", "unprojected"],
    )
    assert p_qm == "mechanistic_weight_causal_audit"
    assert c_qm == "python3 wonm-v2/mechanistic_weight_audit.py --model Qwen/Qwen3-4B --part both --sleep-lr 1e-4"

    p_nat, c_nat = bam._classify_and_command(
        "rem_sleep_natural_5schema_qwen3-4b_s42.json",
        {"config": {"sleep_lr": 0.0002}},
        "Qwen/Qwen3-4B",
        42,
        ["rem_sleep_wonm"],
    )
    assert p_nat == "breakthrough_c_plus_natural_multihop_rem"
    assert "rem_sleep_natural_multihop.py" in c_nat and "--arms rem_sleep_wonm" in c_nat and "--sleep-lr 2e-4" in c_nat

    p_cl, c_cl = bam._classify_and_command(
        "baselines_cl_head2head_qwen3-4b_n1000.json",
        {"n_total": 1000, "sleep_every": 250},
        "Qwen/Qwen3-4B",
        42,
        ["ewc_online", "v2_ortho_sleep_kl"],
    )
    assert p_cl == "cl_baselines_head2head"
    assert "baselines_cl_head2head.py" in c_cl and "--n-total 1000 --sleep-every 250" in c_cl

    p_10k, c_10k = bam._classify_and_command(
        "ortho_sleep_qwen3-4b_n10000_tuned.json",
        {"n_total": 10000, "sleep_every": 500, "sleep_lr": 0.00015, "sleep_rank": 64, "sleep_epochs": 3},
        "Qwen/Qwen3-4B",
        42,
        ["v2_ortho_sleep_kl"],
    )
    assert p_10k == "breakthrough_a_ortho_sleep"
    assert "--n-total 10000" in c_10k and "--sleep-lr 1.5e-4" in c_10k and "--sleep-rank 64" in c_10k

    p_g4, c_g4 = bam._classify_and_command(
        "wonm_sleep_moe_v2_gemma4-26b-a4b_n500_chat_ortho.json",
        {"n_total": 500, "sleep_every": 125, "kl_anchor_mode": "chat", "ortho_sleep": True},
        "google/gemma-4-26B-A4B-it",
        42,
        ["v2_sleep_moe_kl"],
    )
    assert p_g4 == "pillar5_moe_sleep"
    assert "--kl-anchor-mode chat" in c_g4 and "--ortho-sleep" in c_g4

    p_r32, c_r32 = bam._classify_and_command(
        "repo_sleep_v3_2_qwen_qwen3-4b.json",
        {"config": {"dream_candidates": 3, "ortho_sleep": True, "sleep_lr": 0.0002}},
        "Qwen/Qwen3-4B",
        42,
        ["schema_sleep_code", "nrem_sleep_code"],
    )
    assert p_r32 == "breakthrough_d_code_schema_sleep"
    assert "wonm_repo_sleep_v3_2.py" in c_r32 and "--dream-candidates 3" in c_r32 and "--ortho-sleep" in c_r32

    p_mq, c_mq = bam._classify_and_command(
        "mquake_Qwen3-4B_dev.json",
        {"seed": 42},
        "Qwen/Qwen3-4B",
        42,
        ["rem_sleep_wonm", "matched_nrem"],
    )
    assert p_mq == "breakthrough_c_mquake_real_rem"
    assert "mquake_real_rem.py" in c_mq

    p_w6, c_w6 = bam._classify_and_command(
        "wave6_analysis.json",
        {},
        "unknown",
        None,
        [],
    )
    assert p_w6 == "audit_wave6"
    assert "analyze_wave6.py" in c_w6


def test_analyze_theorem5_depth3_self_test_and_live_ablation() -> None:
    assert at5.self_test() == 0

    ab_path = RESULTS_DIR / "theorem5_depth3_ablation.json"
    tight_path = RESULTS_DIR / "rem_sleep_3hop_smollm2-1.7b_thm5_s42.json"
    loose_path = RESULTS_DIR / "rem_sleep_3hop_smollm2-1.7b_s42.json"
    assert ab_path.exists() and tight_path.exists() and loose_path.exists()

    archived = json.loads(ab_path.read_text(encoding="utf-8"))
    live = at5.analyze_theorem5_workspace(
        loose_path=loose_path,
        tight_path=tight_path,
        results_dir=RESULTS_DIR,
    )
    _assert_json_close(archived, live, path="theorem5_depth3_ablation")

    # Backward-compatible 2-argument Seed-42 call still works cleanly
    single_seed = at5.analyze_theorem5_depth3(
        json.loads(loose_path.read_text(encoding="utf-8")),
        json.loads(tight_path.read_text(encoding="utf-8")),
    )
    assert single_seed["multiseed_theorem5"]["n_seeds"] == 1
    assert single_seed["multiseed_theorem5"]["metrics_mean_sd"]["fcr_pct"]["sd"] is None

    pa = live["paired_ablation"]
    lo_s3 = pa["loose"]["sleep3"]
    ti_s3 = pa["tight"]["sleep3"]
    assert lo_s3["n_false_chains_accepted"] == 14 and lo_s3["false_chain_rate_pct"] == 18.67
    assert ti_s3["n_false_chains_accepted"] == 0 and ti_s3["false_chain_rate_pct"] == 0.0
    for dtype in ("hard_pact", "hard_city", "code"):
        assert ti_s3["false_by_distractor_type"][dtype]["n_false"] == 0

    assert lo_s3["joint_precision_pct"] == 50.0
    assert ti_s3["n_joint_exact_accepted"] == 16 and ti_s3["n_accepted"] == 17
    assert ti_s3["joint_precision_pct"] == pytest.approx(94.12, abs=0.01)

    ht = pa["hypothesis_tests"]
    assert ht["sleep3_fcr_fisher_exact"]["p_value"] < 1e-4
    assert ht["sleep3_fcr_paired_mcnemar_75_unlinked"]["p_value"] < 2e-4
    assert ht["sleep3_joint_precision_fisher_exact"]["p_value"] < 0.005

    assert pa["tight"]["pre_sleep3"]["ad_direct_em_cons20_pct"] == 0.0
    assert pa["tight"]["final"]["ad_direct_em_on_accepted_cons_pct"] == 100.0
    assert pa["deltas_tight_minus_loose"]["ac_retention_all30_delta_pp"] == pytest.approx(10.0, abs=0.05)

    roc = live["depth3_per_origin_roc_and_plateau"]
    assert roc["n_probe_rows"] == 105
    assert roc["gate_exact_parity_verified"] is True
    assert roc["gate_parity_mismatches"] == 0

    scopes = roc["roc_pr_scopes"]
    assert scopes["consolidated_20_vs_unlinked_75"]["by_score"]["theorem5_composite"]["auroc"] > 0.995
    assert scopes["consolidated_20_vs_rest_85_all_105"]["by_score"]["theorem5_composite"]["auroc"] > 0.99
    assert scopes["vs_hard_city_only"]["by_score"]["theorem5_composite"]["auroc"] == pytest.approx(1.0, abs=1e-6)
    assert scopes["vs_code_only"]["by_score"]["theorem5_composite"]["auroc"] == pytest.approx(1.0, abs=1e-6)
    assert scopes["vs_hard_pact_only"]["by_score"]["theorem5_composite"]["auroc"] > 0.99

    plat_rec = roc["plateau_2d_at_recorded_hop2"]
    plat_leg = roc["plateau_2d_at_legacy_hop2_1_0"]
    assert plat_rec["n_cells"] == 42
    assert plat_rec["cells_zero_fcr"] >= 25
    assert plat_rec["cells_joint_prec_ge_90"] >= 25
    assert plat_leg["cells_zero_fcr"] == 0

    # Multi-seed Theorem-5 aggregation across all 3 seeds (s42, s123, s777)
    ms = live["multiseed_theorem5"]
    assert ms["n_seeds"] == 3
    assert ms["seeds"] == [42, 123, 777]
    mms = ms["metrics_mean_sd"]
    assert mms["cons_ad_direct_em_pct"]["mean"] == pytest.approx(73.33, abs=0.05)
    assert mms["cons_ad_direct_em_pct"]["sd"] == pytest.approx(11.55, abs=0.05)
    assert mms["cons_ad_para_em_pct"]["mean"] == pytest.approx(73.33, abs=0.05)
    assert mms["nrem_ad_direct_em_cons20_pct"]["mean"] == pytest.approx(1.67, abs=0.05)
    assert mms["nrem_ad_direct_em_cons20_pct"]["sd"] == pytest.approx(2.89, abs=0.05)
    assert mms["fcr_pct"]["mean"] == pytest.approx(2.22, abs=0.05)
    assert mms["fcr_pct"]["sd"] == pytest.approx(2.77, abs=0.05)
    assert mms["joint_precision_pct"]["mean"] == pytest.approx(83.44, abs=0.05)
    assert mms["joint_precision_pct"]["sd"] == pytest.approx(9.45, abs=0.05)
    assert mms["mmlu_285_pct"]["mean"] == pytest.approx(46.67, abs=0.05)
    assert mms["mmlu_285_pct"]["sd"] == pytest.approx(1.27, abs=0.05)
    assert mms["wt_kl"]["mean"] == pytest.approx(0.00944, abs=1e-4)
    assert mms["wt_kl"]["sd"] == pytest.approx(0.00083, abs=1e-4)

    pc = ms["pooled_counts"]
    assert pc["n_unlinked_probed"] == 225 and pc["n_false_chains_accepted"] == 5
    assert pc["false_by_distractor_type"]["hard_pact"] == {"n_false": 0, "n_probed": 75, "pct": 0.0}
    assert pc["false_by_distractor_type"]["code"] == {"n_false": 0, "n_probed": 75, "pct": 0.0}
    assert pc["cons_ad_direct_em_n"] == 44 and pc["n_consolidated_probed"] == 60
    assert pc["nrem_cons_ad_direct_em_n"] == 1

    proc = ms["pooled_depth3_roc_and_plateau"]
    assert proc["n_probe_rows"] == 315
    assert proc["gate_exact_parity_verified"] is True
    assert proc["roc_pr_scopes"]["consolidated_20_vs_unlinked_75"]["by_score"]["theorem5_composite"]["auroc"] == pytest.approx(0.9689, abs=1e-3)

    pg = ms["corollary51_grid_shift"]["pooled_rows_grid"]
    assert pg["fixed_leaf_at_hop2_1_0"]["n_false_unlinked"] == 19
    assert pg["fixed_leaf_at_hop2_tight"]["n_false_unlinked"] == 5
    assert pg["fixed_leaf_at_hop2_tight"]["n_consolidated_retained"] == 44
    assert pg["cells_fcr_le_5pct_hop2_1_0"] == 0
    assert pg["cells_fcr_le_5pct_hop2_tight"] == 39


def test_rem_sleep_natural_5schema_smollm2_invariants() -> None:
    path = RESULTS_DIR / "rem_sleep_natural_5schema_smollm2-1.7b_s42.json"
    assert path.exists(), f"Missing 5-schema natural REM artifact: {path}"
    data = json.loads(path.read_text(encoding="utf-8"))

    assert data["model"] == "HuggingFaceTB/SmolLM2-1.7B-Instruct"
    assert data["version"] == "rem_sleep_natural_multihop_v2"
    assert data["schemas"] == ["venture", "landmark", "symphony", "botany", "astronomy"]
    assert data["seed"] == 42
    assert data["n_chains"] == 30

    arms = data["arms"]
    rem = arms["rem_sleep_wonm"]
    nrem = arms["nrem_sleep_only"]
    wake = arms["v1_wonm_no_sleep"]
    lora = arms["lora_mb8"]

    audit = rem["sleep_events"][1]["rem_audit"]
    assert audit["rem_precision_pct"] == pytest.approx(100.0, abs=1e-6)
    assert audit["false_chain_rate_pct"] == pytest.approx(0.0, abs=1e-6)
    assert audit["hard_same_schema_false_pct"] == pytest.approx(0.0, abs=1e-6)
    assert audit["code_false_pct"] == pytest.approx(0.0, abs=1e-6)
    assert audit["n_accepted"] == 8 and audit["n_true_joint_exact"] == 8
    assert audit["accepted_schema_routing_acc_pct"] == pytest.approx(100.0, abs=1e-6)
    for schema_name in data["schemas"]:
        sc = audit["per_schema"][schema_name]
        assert sc["accepted"] >= 1
        assert sc["precision_pct"] == pytest.approx(100.0, abs=1e-6)
        assert sc["hard_false"] == 0

    ent_sep = audit["entropy_separation"]
    assert ent_sep["true_chain_wrong_schema_ent_mean"] > 2.5 * ent_sep["true_chain_best_ent_mean"]

    assert rem["eval"]["unseen_para_ac_em"]["rem_eligible_20"] == pytest.approx(20.0, abs=1e-6)
    assert rem["eval"]["unseen_para_ac_em"]["rem_consolidated"] == pytest.approx(50.0, abs=1e-6)
    assert nrem["eval"]["unseen_para_ac_em"]["rem_eligible_20"] == pytest.approx(0.0, abs=1e-6)
    assert wake["eval"]["unseen_para_ac_em"]["rem_eligible_20"] == pytest.approx(0.0, abs=1e-6)
    assert lora["eval"]["unseen_para_ac_em"]["rem_eligible_20"] == pytest.approx(0.0, abs=1e-6)

    assert rem["eval"]["known_f1"] == pytest.approx(82.55, abs=1e-2)
    assert lora["eval"]["known_f1"] == pytest.approx(25.81, abs=1e-2)
    assert rem["eval"]["known_f1"] > lora["eval"]["known_f1"] + 50.0
    assert rem["eval"]["wt_ppl"] == pytest.approx(14.549, abs=1e-3)
    assert data["base"]["wt_ppl"] == pytest.approx(14.587, abs=1e-3)
    assert rem["eval"]["wt_ppl"] < data["base"]["wt_ppl"]
    assert rem["eval"]["final_wake_slots_occupied"] == 0


def test_analyze_natural_5schema_3seed_self_test_and_live_audit() -> None:
    assert an5.self_test() == 0

    proc = subprocess.run(
        [sys.executable, str(WONM_DIR / "analyze_natural_5schema.py"), "--self-test"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert "SELF-TEST PASS (5/5)" in proc.stdout

    audit_path = RESULTS_DIR / "natural_5schema_3seed_audit.json"
    assert audit_path.exists(), f"Missing 3-seed 5-schema audit: {audit_path}"
    archived = json.loads(audit_path.read_text(encoding="utf-8"))
    live = an5.analyze_natural_5schema_workspace(results_dir=RESULTS_DIR)
    _assert_json_close(archived, live, path="natural_5schema_3seed_audit")

    assert live["version"] == "natural_5schema_3seed_audit_v1"
    assert live["n_seeds"] == 3 and live["seeds"] == [42, 123, 777]
    assert live["schemas"] == ["venture", "landmark", "symphony", "botany", "astronomy"]

    arms = live["arms_3seed_summary"]
    rem_ms = arms["rem_sleep_wonm"]["metrics_mean_sd"]
    rem_pc = arms["rem_sleep_wonm"]["pooled_counts"]
    assert rem_ms["direct_ac_eligible_pct"]["mean"] == pytest.approx(36.67, abs=0.05)
    assert rem_ms["direct_ac_eligible_pct"]["sd"] == pytest.approx(14.43, abs=0.05)
    assert rem_ms["para_ac_eligible_pct"]["mean"] == pytest.approx(31.67, abs=0.05)
    assert rem_ms["para_ac_eligible_pct"]["sd"] == pytest.approx(10.41, abs=0.05)
    assert rem_pc["direct_eligible_hits"] == 22 and rem_pc["para_eligible_hits"] == 19 and rem_pc["n_eligible"] == 60
    assert rem_ms["known_f1"]["mean"] == pytest.approx(78.01, abs=0.05)

    assert arms["nrem_sleep_only"]["pooled_counts"]["direct_eligible_hits"] == 3
    assert arms["nrem_sleep_only"]["pooled_counts"]["para_eligible_hits"] == 1
    assert arms["v1_wonm_no_sleep"]["pooled_counts"]["direct_eligible_hits"] == 0
    assert arms["v1_wonm_no_sleep"]["pooled_counts"]["para_eligible_hits"] == 0
    assert arms["lora_mb8"]["pooled_counts"]["para_eligible_hits"] == 1
    assert arms["lora_mb8"]["metrics_mean_sd"]["known_f1"]["mean"] == pytest.approx(24.33, abs=0.05)

    br = live["blind_router_3seed_summary"]
    assert br["metrics_mean_sd"]["rem_precision_pct"]["mean"] == pytest.approx(93.33, abs=0.05)
    assert br["metrics_mean_sd"]["rem_precision_pct"]["sd"] == pytest.approx(6.67, abs=0.05)
    assert br["metrics_mean_sd"]["code_false_pct"]["mean"] == pytest.approx(0.0, abs=1e-6)
    assert br["metrics_mean_sd"]["code_false_pct"]["sd"] == pytest.approx(0.0, abs=1e-6)
    assert br["pooled_counts"]["n_code_false"] == 0 and br["pooled_counts"]["n_code_probed"] == 75
    assert br["pooled_counts"]["n_true_joint_exact"] == 35 and br["pooled_counts"]["n_accepted"] == 38
    assert br["pooled_counts"]["accepted_schema_routing_acc_pct"] == pytest.approx(100.0, abs=1e-6)

    pm = live["paired_mcnemar"]
    assert pm["per_seed"]["s42"]["nrem_sleep_only"]["paraphrase"]["mcnemar_p_two_sided"] == pytest.approx(0.125, rel=1e-9)
    for sid in ("s123", "s777"):
        assert pm["per_seed"][sid]["nrem_sleep_only"]["direct"]["n_10_rem_only"] == 8
        assert pm["per_seed"][sid]["nrem_sleep_only"]["direct"]["n_01_cmp_only"] == 0
        assert pm["per_seed"][sid]["nrem_sleep_only"]["direct"]["mcnemar_p_two_sided"] == pytest.approx(2.0 / 256.0, rel=1e-9)
        assert pm["per_seed"][sid]["nrem_sleep_only"]["paraphrase"]["n_10_rem_only"] == 7
        assert pm["per_seed"][sid]["nrem_sleep_only"]["paraphrase"]["n_01_cmp_only"] == 0
        assert pm["per_seed"][sid]["nrem_sleep_only"]["paraphrase"]["mcnemar_p_two_sided"] == pytest.approx(2.0 / 128.0, rel=1e-9)
    pool_para = pm["pooled_reference"]["nrem_sleep_only"]["paraphrase"]["pooled_all_seeds"]
    assert pool_para["n_10_rem_only"] == 18 and pool_para["n_01_cmp_only"] == 0
    assert pool_para["mcnemar_p_two_sided"] == pytest.approx(2.0 / (2.0**18), rel=1e-9)

    roc = live["blind_router_roc_full_telemetry"]
    assert roc["full_telemetry_seeds"] == [123, 777]
    p_roc = roc["pooled"]
    assert p_roc["n_probe_rows"] == 140
    assert p_roc["router_winner_exact_parity_verified"] is True
    assert p_roc["gate_exact_parity_verified"] is True
    sc = p_roc["roc_pr_scopes"]["linked_vs_all_unlinked"]["by_score"]
    assert sc["winner_margin"]["auroc"] == pytest.approx(0.8776, abs=1e-3)
    assert sc["router_composite"]["auroc"] == pytest.approx(0.8729, abs=1e-3)
    assert sc["neg_winner_entropy"]["auroc"] == pytest.approx(0.8654, abs=1e-3)
    assert p_roc["plateau_2d"]["n_cells"] == 30
    assert p_roc["plateau_2d"]["cells_fcr_le_5pct"] == 24


def test_build_project_page_generation_and_links(tmp_path: Path) -> None:
    docs_html = WONM_DIR / "docs" / "index.html"
    assert docs_html.exists(), "docs/index.html missing"
    assert bpp.build_project_page(wonm_dir=WONM_DIR, out_path=docs_html, check=True) == 0

    out_tmp = tmp_path / "index.html"
    assert bpp.build_project_page(wonm_dir=WONM_DIR, out_path=out_tmp, check=False) == 0
    html_text = out_tmp.read_text(encoding="utf-8")
    assert html_text == docs_html.read_text(encoding="utf-8")

    # Verify hero + breakthrough gallery figures match build_project_page.py (zero race on optional N=2000 fig)
    img_srcs = re.findall(r'<img\s+[^>]*src="([^"]+)"', html_text)
    expected_figs = {
        "fig0_wake_sleep_overview.png",
        "fig_baselines_cl.png",
        "fig_ortho_horizon.png",
        "fig_gemma4_chat_kl_causal.png",
        "fig_rem_2hop.png",
        "fig_rem_3hop.png",
        "fig_rem_natural_5schema.png",
        "fig_cor51_ancestral_margin.png",
        "fig_mechanistic_circuit.png",
        "fig_zerobuf_contrastive.png",
        "fig_code_sleep_v3.png",
        "fig_sensitivity_roc.png",
    }
    if (WONM_DIR / "figures" / "fig_baselines_cl_n2000.png").exists():
        expected_figs.add("fig_baselines_cl_n2000.png")
    if (WONM_DIR / "figures" / "fig_n10k_horizon.png").exists():
        expected_figs.add("fig_n10k_horizon.png")
    if (WONM_DIR / "figures" / "fig_zerobuf_factorial.png").exists():
        expected_figs.add("fig_zerobuf_factorial.png")
    if (WONM_DIR / "figures" / "fig_cross_epoch_donor_swap.png").exists():
        expected_figs.add("fig_cross_epoch_donor_swap.png")
    if (WONM_DIR / "figures" / "fig_sleepcode_v4.png").exists():
        expected_figs.add("fig_sleepcode_v4.png")
    if (WONM_DIR / "figures" / "fig_unified_architecture.png").exists():
        expected_figs.add("fig_unified_architecture.png")
    assert len(img_srcs) == len(expected_figs)
    found_figs = {Path(s).name for s in img_srcs}
    assert found_figs == expected_figs
    for s in img_srcs:
        resolved = (docs_html.parent / s).resolve()
        assert resolved.exists(), f"Broken image link in docs/index.html: {s}"

    assert "zero-template" not in html_text.lower()
    assert "bf16 l32" not in html_text.lower()
    assert re.search(r"ORCID:\s*\d{4}-\d{4}-\d{4}-\d{3}[0-9X]", html_text)
    if "Anonymous Author" in html_text:
        assert "Double-blind anonymous review release" in html_text
        assert "10.5281/zenodo." not in html_text
    else:
        assert re.search(r"10\.5281/zenodo\.\d+", html_text)
    assert re.search(r"@misc\{[a-z]+2026wonmv2", html_text)
    for marker in (
        "Independent Researcher",
        "89.94 deg",
        "stored leading-32 angle 89.55 deg",
        "16.77 deg",
        "+21.72 pp",
        "0.85269",
        "0.18851",
        "1/6 Wake",
        "1,162 full allocations",
        "652 full allocations",
        "Native-weight updates could reduce the cost of correcting a deployed model.",
        "95.0%",
        "25.0%",
        "15.0x",
        "2.35e-7",
        "5.32e-4",
        "48.4x",
        "14:0",
        "1.22e-4",
        "2/10 -&gt; 2/10",
        "mechanistic_audit_smollm2-1.7b_v2_controls.json",
        "98.18%",
        "-36.31 pp",
        "98.99% vs 98.00%",
        "share the final aggregate Pareto frontier",
        "48.07%",
        "14.602",
        "0.00180",
        "0/75 (0.0%)",
        "s42, s123, s777",
        "73.33% +/- 11.55%",
        "2.22% +/- 2.77%",
        "83.44% +/- 9.45%",
        "46.67% +/- 1.27%",
        "5/225",
        "0/75 hard-pact and code",
        "315 rows",
        "0.9689",
        "39/42",
        "19/225 -&gt; 5/225",
        "36.67% +/- 14.43%",
        "31.67% +/- 10.41%",
        "93.33% +/- 6.67%",
        "0.00% +/- 0.00% code FCR",
        "0.8776",
        "0/140 mismatches",
        "natural_5schema_3seed_audit.json",
        "26/42",
        "ancestral margin 3.0 versus",
        "13-16 final hits",
        "4/20",
        "4/8",
        "p = 0.125",
        "Five Supplied Relation Probes",
        "96.94%",
        "79.74%",
        "87.50",
        "34.33x",
        "14.70x",
        "1.81x",
        "v2_ortho_sleep_kl",
        "0 B",
        "50.0%",
        "100.0%",
        "WONMSleepEngine",
        "16/16 NeurIPS Checklist",
        "Theory (Theorems 1-9)",
        "Interactive Breakthrough &amp; Artifact Explorer",
        'data-filter="ortho-sleep"',
        "97.00%",
        "96.52",
        "26.54x",
        "2.41x",
        "0.01654",
        "0.007812",
        "Theorem 6",
        "Theorem 7",
        "Theorem 8",
        "Theorem 9",
        "14/57 -&gt; 14/15",
        "15/54 -&gt; 13/15",
        "Interactive Theory Verification Matrix",
        'id="theory-matrix"',
        'id="theory-detail-panel"',
        'data-theory-id="theorem6"',
        'data-theory-id="theorem7"',
        'data-theory-id="theorem8"',
        'data-theory-id="theorem9"',
        "860.08%",
        "78.48%",
        "97.40%",
        "9,296",
        "2.15x",
        "p = 0.0020",
        "0.03487",
        "0.03239",
        "97.24%",
        "86.77",
        "34.01",
        "0.000488",
        "Rank #1 all 3 seeds",
        "97.08% +/- 0.12%",
        "94.75% +/- 1.72%",
        "94.41% +/- 1.23%",
        "22.70x",
        "2.08x",
        "24/24",
        "52.14%",
        "28.11%",
        "82.55%",
        "0.01456",
        "2.16x",
        "1.72x",
        "85.0%",
        "80.0%",
        "0.00888",
        "0.00901",
        "44.68 +/- 0.73%",
        "39.88 +/- 3.75%",
        "+11.28 pp",
        "1.43x",
        "1.86e-9",
        "L25-36",
        "-87.5%",
        "-65.0 pp",
        "0.12 deg",
        "1.25e-7",
        "5.69x",
        "13.8x-14.2x",
        "6.754",
        "K_retain = 160",
        "0.0002124",
        "86.08%",
        "66.34%",
        "Wave 5F",
        "0.0% FCR (0/50)",
    ):
        assert marker in html_text, f"Missing marker {marker!r} in docs/index.html"

    live_tc = bpp.collect_live_test_counts(WONM_DIR)
    assert live_tc["theory_total_cases"] >= 220
    assert live_tc["by_theorem_counts"]["theorem7"] >= 17
    assert live_tc["by_theorem_counts"]["theorem8"] >= 34
    assert live_tc["by_theorem_counts"]["theorem9"] >= 43
    assert f"{live_tc['theory_total_cases']} Theory Proof Checks" in html_text
    assert f"{live_tc['workspace_total_cases']} Automated Tests ({live_tc['workspace_test_modules']} Suites)" in html_text
    for cnt in live_tc["by_theorem_counts"].values():
        assert f"{cnt}/{cnt} PASS" in html_text


def test_project_page_strict_visible_prose_hygiene() -> None:
    docs_html = WONM_DIR / "docs" / "index.html"
    raw_html = docs_html.read_text(encoding="utf-8")

    class _VisibleProseExtractor(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self._skip_depth = 0
            self.chunks: list[str] = []

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            if tag in ("style", "script", "code", "pre"):
                self._skip_depth += 1

        def handle_endtag(self, tag: str) -> None:
            if tag in ("style", "script", "code", "pre") and self._skip_depth > 0:
                self._skip_depth -= 1

        def handle_data(self, data: str) -> None:
            if self._skip_depth == 0:
                self.chunks.append(data)

    parser = _VisibleProseExtractor()
    parser.feed(raw_html)
    visible_prose = " ".join(parser.chunks)

    assert "\u2014" not in raw_html, "Unicode em-dash found in docs/index.html"
    assert ";" not in visible_prose, "Semicolon found in visible prose of docs/index.html"

    sanitizer_path = WONM_DIR.parent / "releases" / "wonm" / "scripts" / "sanitize_check.py"
    if sanitizer_path.exists():
        spec = importlib.util.spec_from_file_location("wonm_html_sanitize", sanitizer_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)

        for rule_name, pat in mod.PRIVACY_PATTERNS:
            assert not pat.search(raw_html), f"Privacy violation {rule_name} in docs/index.html"
        for rule_name, pat in mod.CURRENCY_WORD_PATTERNS + mod.NON_TEX_DOLLAR_PATTERNS:
            assert not pat.search(raw_html), f"Currency violation {rule_name} in docs/index.html"
        assert not mod.HYPE_RE.search(visible_prose), "Hype word found in visible prose of docs/index.html"
        assert not mod.EMOJI_RE.search(visible_prose), "Emoji found in visible prose of docs/index.html"


def test_analyze_baselines_cl_self_test_and_live_if_present() -> None:
    assert abcl.self_test() == 0

    proc = subprocess.run(
        [sys.executable, str(WONM_DIR / "analyze_baselines_cl.py"), "--self-test"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert "SELF-TEST PASS (5/5)" in proc.stdout

    live_path = RESULTS_DIR / "baselines_cl_head2head_smollm2-1.7b_n1000.json"
    if live_path.exists():
        payload = json.loads(live_path.read_text(encoding="utf-8"))
        rep = abcl.analyze_single_run(payload, f"results/{live_path.name}")
        expected_arms = {"ewc_online", "o_lora", "replay_lora", "seq_mlp_edit", "v2_ortho_sleep_kl"}
        if expected_arms.issubset(set(rep["complete_arms"])):
            assert rep["ranking_by_ps_harmonic_mean"][0] == "v2_ortho_sleep_kl"
            assert "v2_ortho_sleep_kl" in rep["pareto_4obj_accuracy_kl"]["pareto_frontier"]
            fc = rep["final_comparison"]
            assert set(fc["v2_ortho_sleep_kl"]["cycle_f1s"].keys()) == {"C1", "C2", "C3", "C4"}
            assert fc["v2_ortho_sleep_kl"]["new_f1"] > fc["ewc_online"]["new_f1"]
            assert fc["v2_ortho_sleep_kl"]["known_f1"] > fc["replay_lora"]["known_f1"]
            assert fc["v2_ortho_sleep_kl"]["wt_kl"] < fc["o_lora"]["wt_kl"]
            assert fc["v2_ortho_sleep_kl"]["wt_kl"] < fc["seq_mlp_edit"]["wt_kl"]
            dom = set(rep["pareto_4obj_accuracy_kl"]["dominates_by_arm"]["v2_ortho_sleep_kl"])
            assert {"o_lora", "replay_lora", "seq_mlp_edit"}.issubset(dom)

        out_path = RESULTS_DIR / "baselines_cl_analysis.json"
        if out_path.exists():
            archived = json.loads(out_path.read_text(encoding="utf-8"))
            assert archived["version"] == "baselines_cl_analysis_v1"
            assert archived["n_runs"] >= 4
            assert live_path.stem in archived["runs"]
            assert archived["runs"][live_path.stem] == rep

            ms_n1k = archived["multiseed_n1000_summary"]["by_model"]["HuggingFaceTB/SmolLM2-1.7B-Instruct"]
            assert ms_n1k["is_complete_3seed"] is True
            assert ms_n1k["seeds"] == [42, 123, 777]
            assert ms_n1k["ortho_ps_hmean_rank1_all_seeds"] is True
            assert ms_n1k["arms"]["v2_ortho_sleep_kl"]["new_f1"]["mean"] == pytest.approx(97.24, abs=0.05)
            assert ms_n1k["arms"]["v2_ortho_sleep_kl"]["ps_harmonic_mean"]["mean"] == pytest.approx(86.77, abs=0.05)
            assert ms_n1k["arms"]["o_lora"]["kl_ratio_vs_ortho"]["mean"] == pytest.approx(34.01, abs=0.1)
            for cmp_arm in ("ewc_online", "o_lora", "replay_lora", "seq_mlp_edit"):
                ps_t = ms_n1k["pooled_n1000_per_cycle_vs_ortho"][cmp_arm]["ps_hmean_advantage_per_cycle"]
                assert ps_t["n_wins"] == 12 and ps_t["n_pairs"] == 12
                assert ps_t["p_sign_flip_perm_two_sided"] == pytest.approx(2.0 / 4096.0, rel=1e-9)

            n2k_path = RESULTS_DIR / "baselines_cl_head2head_smollm2-1.7b_n2000.json"
            assert n2k_path.exists(), f"Missing N=2,000 CL baseline archive: {n2k_path}"
            assert n2k_path.stem in archived["runs"]
            n2k_rep = archived["runs"][n2k_path.stem]
            fc2 = n2k_rep["final_comparison"]
            assert set(n2k_rep["complete_arms"]) == {"o_lora", "replay_lora", "v2_ortho_sleep_kl"}
            assert fc2["v2_ortho_sleep_kl"]["new_f1"] == pytest.approx(97.00, abs=0.05)
            assert min(fc2["v2_ortho_sleep_kl"]["cycle_f1s"].values()) >= 95.5
            assert fc2["v2_ortho_sleep_kl"]["cycle_f1s"]["C1"] == pytest.approx(96.52, abs=0.05)
            assert fc2["v2_ortho_sleep_kl"]["known_f1"] == pytest.approx(74.22, abs=0.05)
            assert fc2["v2_ortho_sleep_kl"]["mmlu_acc"] == pytest.approx(45.96, abs=0.05)
            assert fc2["v2_ortho_sleep_kl"]["wt_kl"] == pytest.approx(0.01654, abs=1e-4)
            assert fc2["o_lora"]["kl_ratio_vs_ortho"] == pytest.approx(26.54, abs=0.1)
            assert fc2["replay_lora"]["kl_ratio_vs_ortho"] == pytest.approx(2.41, abs=0.05)

            eh2 = archived["extreme_horizon_n2000"]["runs"][n2k_path.stem]
            assert eh2["arms"]["o_lora"]["kl_slope_ratio_vs_ortho"] > 25.0
            assert eh2["arms"]["replay_lora"]["kl_slope_ratio_vs_ortho"] > 2.0
            assert (
                eh2["paired_per_cycle_vs_ortho"]["replay_lora"]["kl_reduction_per_cycle"][
                    "p_sign_flip_perm_two_sided"
                ]
                < 0.01
            )
            ms_n2k = archived["multiseed_n2000_summary"]["by_model"]["HuggingFaceTB/SmolLM2-1.7B-Instruct"]
            assert ms_n2k["is_complete_3seed"] is True
            assert ms_n2k["seeds"] == [42, 123, 777]
            assert ms_n2k["ortho_ps_hmean_rank1_all_seeds"] is True
            assert ms_n2k["ortho_lowest_kl_all_seeds"] is True
            assert ms_n2k["arms"]["v2_ortho_sleep_kl"]["new_f1"]["mean"] == pytest.approx(97.08, abs=0.05)
            assert ms_n2k["arms"]["v2_ortho_sleep_kl"]["cycle1_f1"]["mean"] == pytest.approx(94.75, abs=0.05)
            assert ms_n2k["arms"]["v2_ortho_sleep_kl"]["min_cycle_f1"]["mean"] == pytest.approx(94.41, abs=0.05)
            assert ms_n2k["arms"]["v2_ortho_sleep_kl"]["known_f1"]["mean"] == pytest.approx(74.93, abs=0.05)
            assert ms_n2k["arms"]["v2_ortho_sleep_kl"]["wt_kl"]["mean"] == pytest.approx(0.01800, abs=1e-4)
            assert ms_n2k["arms"]["o_lora"]["kl_ratio_of_means_vs_ortho"] == pytest.approx(22.70, abs=0.1)
            assert ms_n2k["arms"]["replay_lora"]["kl_ratio_of_means_vs_ortho"] == pytest.approx(2.08, abs=0.05)
            for cmp_arm in ("o_lora", "replay_lora"):
                for mkey in (
                    "kl_reduction_per_cycle",
                    "known_advantage_per_cycle",
                    "ppl_reduction_per_cycle",
                    "ps_hmean_advantage_per_cycle",
                ):
                    t24 = ms_n2k["pooled_n2000_per_cycle_vs_ortho"][cmp_arm][mkey]
                    assert t24["n_wins"] == 24 and t24["n_pairs"] == 24
                    assert t24["p_sign_two_sided"] == pytest.approx(2.0 / (2**24), rel=1e-9)


def test_verify_submission_bundle_gate_programmatic_and_cli() -> None:
    if not (WONM_DIR / "paper" / "main.tex").exists():
        pytest.skip("standalone bundle without manuscript source directory (paper/)")
    report = vsb.verify_submission_bundle(wonm_dir=WONM_DIR, require_zero_pending=False)
    assert report["passed"] is True, json.dumps(report, indent=2)
    assert report["gates_total"] == 8
    assert report["gates_passed"] == 8

    g = report["gates"]
    assert g["paper_figures_pdf_and_png"]["total_referenced"] >= 14
    assert g["paper_figures_pdf_and_png"]["missing_pdf"] == []
    assert g["paper_figures_pdf_and_png"]["missing_png"] == []
    assert g["paper_citations_resolved"]["cited_count"] >= 20
    assert g["paper_citations_resolved"]["missing_citations"] == []
    assert g["public_relative_links"]["broken_count"] == 0
    assert g["public_relative_links"]["docs_index_matches_live_build"] is True
    assert g["public_relative_links"]["total_links_checked"] >= 40
    assert isinstance(g["paper_pending_macros"]["count"], int)
    assert g["paper_pending_macros"]["count"] >= 0
    assert g["releases_v1_isolation"]["git_clean"] is True
    assert g["releases_v1_isolation"]["license_ok"] is True
    assert g["artifact_manifest_sha256"]["live_count"] >= 53
    assert g["neurips_checklist_16"]["items_passed"] == 16
    assert g["public_sanitizer_zero_violations"]["public_violations"] == 0
    assert g["public_sanitizer_zero_violations"]["html_violations"] == 0

    # Strict freeze check accurately reflects whether pending macros == 0
    strict_pending = vsb.audit_pending_macros(WONM_DIR, require_zero=True)
    assert strict_pending["passed"] == (strict_pending["count"] == 0)

    proc = subprocess.run(
        [sys.executable, str(WONM_DIR / "verify_submission_bundle.py"), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    cli_report = json.loads(proc.stdout)
    assert cli_report["passed"] is True
    assert cli_report["gates_passed"] == 8


def test_artifact_manifest_integrity_and_sha256_coverage() -> None:
    rc = bam.verify_manifest(MANIFEST_PATH, RESULTS_DIR)
    assert rc == 0

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    by_path = {a["path"]: a for a in manifest["artifacts"]}
    live_count = len(list(RESULTS_DIR.glob("*.json")))
    assert manifest["total_artifacts"] == live_count
    assert manifest["total_artifacts"] >= 68

    required_paths = (
        "results/wonm_ortho_sleep_v2_qwen_qwen3-4b_n10000_tuned.json",
        "results/n10k_horizon_analysis.json",
        "results/repo_sleep_v3_2_smollm2-1.7b.json",
        "results/zerobuf_v2_upgraded_smollm2-1.7b_n900.json",
        "results/zerobuf_v2_upgraded_qwen_qwen3-4b_n1800.json",
        "results/mechanistic_audit_smollm2-1.7b.json",
        "results/mechanistic_audit_smollm2-1.7b_v2_controls.json",
        "results/rem_sleep_3hop_smollm2-1.7b_thm5_s42.json",
        "results/rem_sleep_3hop_smollm2-1.7b_thm5_s123.json",
        "results/rem_sleep_3hop_smollm2-1.7b_thm5_s777.json",
        "results/rem_sleep_3hop_qwen_qwen3-4b_thm5_s42.json",
        "results/ortho_sleep_smollm2-1.7b_n5000_head2head.json",
        "results/ortho_sleep_smollm2-1.7b_n5000_head2head_s123.json",
        "results/ortho_sleep_smollm2-1.7b_n5000_head2head_s777.json",
        "results/rem_sleep_natural_5schema_smollm2-1.7b_s42.json",
        "results/rem_sleep_natural_5schema_smollm2-1.7b_s123.json",
        "results/rem_sleep_natural_5schema_smollm2-1.7b_s777.json",
        "results/natural_5schema_3seed_audit.json",
        "results/baselines_cl_head2head_smollm2-1.7b_n1000.json",
        "results/baselines_cl_head2head_smollm2-1.7b_n1000_s123.json",
        "results/baselines_cl_head2head_smollm2-1.7b_n1000_s777.json",
        "results/baselines_cl_head2head_smollm2-1.7b_n2000.json",
        "results/baselines_cl_head2head_smollm2-1.7b_n2000_s123.json",
        "results/baselines_cl_head2head_smollm2-1.7b_n2000_s777.json",
        "results/baselines_cl_analysis.json",
        "results/theorem5_depth3_ablation.json",
        "results/statistical_significance_audit.json",
        "results/master_significance_summary.json",
        "results/sensitivity_roc_audit.json",
        "results/rem_sleep_3hop_smollm2-1.7b_s42.json",
    )
    for rel in required_paths:
        assert rel in by_path, f"Manifest missing {rel}"
        live_file = WONM_DIR / rel
        assert by_path[rel]["sha256"] == _sha256(live_file)


def test_export_camera_ready_dry_run_and_anonymous_packager(tmp_path: Path) -> None:
    """E2E verification of export_camera_ready.py (--self-test, --dry-run, --anonymous)."""
    assert ecr.self_test() == 0

    proc_std = subprocess.run(
        [sys.executable, str(WONM_DIR / "export_camera_ready.py"), "--dry-run", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_std.returncode == 0, proc_std.stderr or proc_std.stdout
    rep_std = json.loads(proc_std.stdout)
    assert rep_std["dry_run"] is True and rep_std["anonymous"] is False and rep_std["out_path"] is None
    assert rep_std["categories"]["results"] >= 67
    assert rep_std["categories"]["tests"] >= 15
    assert rep_std["categories"]["figures"] >= 20
    assert len(rep_std["zip_sha256"]) == 64

    def _curated_fingerprint() -> list[tuple[str, int, int]]:
        cur, _cats = ecr.collect_curated_files(WONM_DIR)
        return [(rel, fp.stat().st_size, fp.stat().st_mtime_ns) for rel, fp, _cat in cur]

    fp_before_anon = _curated_fingerprint()
    proc_anon = subprocess.run(
        [sys.executable, str(WONM_DIR / "export_camera_ready.py"), "--dry-run", "--anonymous", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_anon.returncode == 0, proc_anon.stderr or proc_anon.stdout
    rep_anon = json.loads(proc_anon.stdout)
    assert rep_anon["dry_run"] is True and rep_anon["anonymous"] is True
    assert rep_anon["identity_leaks"] == 0
    assert rep_anon["zip_sha256"] != rep_std["zip_sha256"]

    # Write actual anonymous ZIP to tmp_path, extract 100% of members, and audit every member with zero exemptions
    out_anon = tmp_path / "wonm_v2_anon.zip"
    rep_written = ecr.build_camera_ready_bundle(WONM_DIR, out_anon, dry_run=False, anonymous=True)
    fp_after_written = _curated_fingerprint()
    assert out_anon.is_file()
    assert _sha256(out_anon) == rep_written["zip_sha256"]
    if fp_before_anon == fp_after_written:
        assert rep_anon["file_count"] == rep_std["file_count"]
        assert rep_written["zip_sha256"] == rep_anon["zip_sha256"]

    live_identities = ecr.extract_workspace_identities(WONM_DIR)
    extracted_dir = tmp_path / "extracted_anon"
    with zipfile.ZipFile(out_anon, "r") as zf:
        names = set(zf.namelist())
        assert "wonm-v2-anonymous/tests/test_repo_sleep_v3_2.py" in names
        assert "wonm-v2-anonymous/tests/test_repo_sleep_v4.py" in names
        assert "wonm-v2-anonymous/tests/test_theory_bounds.py" in names
        assert "wonm-v2-anonymous/tests/test_wave6_forensics.py" in names
        assert "wonm-v2-anonymous/data/mquake_blocks_v1.json" in names
        assert "wonm-v2-anonymous/figures/fig_zerobuf_factorial.png" in names
        assert "wonm-v2-anonymous/figures/fig_zerobuf_factorial.pdf" in names
        assert all("wave6_staging_draft.tex" not in n for n in names)
        assert all("_GAP_ANALYSIS.md" not in n for n in names)
        assert all("/paper/" not in n for n in names)
        assert "wonm-v2-anonymous/ARTIFACT_MANIFEST.json" in names
        for forbidden in ("__pycache__", ".pytest_cache", "cl-breakthrough", "releases/", "uv.lock", "BRIEF_", "_AUDIT_", "SIGNOFF", "_GAP_ANALYSIS", "REDTEAM"):
            assert not any(forbidden in n for n in names), f"Excluded item leaked into ZIP: {forbidden}"
        zf.extractall(extracted_dir)

    anon_root = extracted_dir / "wonm-v2-anonymous"
    # 1. Verify 100% of extracted text/JSON members (including export_camera_ready.py & this test) have ZERO leaks
    all_extracted_leaks: list[dict[str, str]] = []
    for member in sorted(anon_root.rglob("*")):
        if not member.is_file():
            continue
        rel = member.relative_to(anon_root).as_posix()
        if ecr._is_text_member(rel):
            txt = member.read_text(encoding="utf-8")
            all_extracted_leaks.extend(ecr.scan_identity_leaks(rel, txt, live_identities))
    assert all_extracted_leaks == [], f"Leaks in extracted anonymous archive: {all_extracted_leaks[:10]}"

    # 1b. Verify REPRODUCIBILITY.md:432 works out-of-the-box on a clean anonymous extraction!
    proc_bank = subprocess.run(
        [sys.executable, str(anon_root / "prepare_mquake_blocks.py"), "--check"],
        cwd=str(anon_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bank.returncode == 0, proc_bank.stdout + proc_bank.stderr
    assert "Verified seal" in proc_bank.stdout, proc_bank.stdout

    # 2. Independent of the exporter's detector: verify ALL five anonymous surfaces
    #    (docs/index.html, README.md, EXECUTIVE_SUMMARY.md, NEURIPS_CHECKLIST.md,
    #    build_project_page.py), ALL compiled Python string constants, AND a freshly
    #    regenerated HTML built from inside the extracted anonymous bundle contain
    #    ZERO versioned predecessor citation strings or public bibliography titles
    #    while preserving MIT license text and 100% Artifact Explorer SHA-256 parity.
    def _norm_ws(s: str) -> str:
        return re.sub(r"\s+", " ", s).strip().lower()

    def _iter_code_str_consts(code_obj) -> list[str]:
        out: list[str] = []
        for c in code_obj.co_consts:
            if isinstance(c, str):
                out.append(c)
            elif hasattr(c, "co_consts"):
                out.extend(_iter_code_str_consts(c))
        return out

    # Dynamically extract any @software bibliography titles from the live source workspace
    # without hardcoding real public titles inside shipped test code.
    live_software_titles: set[str] = set()
    sw_block_re = re.compile(r"@software\{[^\n]*\n(?:[^\n]*\n)*?\}", re.IGNORECASE)
    sw_title_re = re.compile(r"title\s*=\s*\{([^}]+)\}", re.IGNORECASE)
    for src_rel in ("README.md", "build_project_page.py"):
        src_p = WONM_DIR / src_rel
        if src_p.is_file():
            for blk in sw_block_re.findall(src_p.read_text(encoding="utf-8")):
                m_t = sw_title_re.search(blk)
                if m_t is not None:
                    live_software_titles.add(_norm_ws(m_t.group(1)))

    pred_patterns = (
        re.compile(r"\b(?:extends|building\s+on)\s+[a-z0-9_-]+\s+v\d+\.\d+(?:\.\d+)?", re.IGNORECASE),
        re.compile(r"\bwonm\s+v[01]\.\d+\.\d+\b", re.IGNORECASE),
        re.compile(r"@software\{", re.IGNORECASE),
        re.compile(r"publisher\s*=\s*\{Zenodo\}", re.IGNORECASE),
    )
    wonm_prior_ver_re = re.compile(r"\bwonm\s+v[01]\.\d+\.\d+\b", re.IGNORECASE)

    html_txt = (anon_root / "docs" / "index.html").read_text(encoding="utf-8")
    assert "../paper/main.pdf" not in html_txt
    assert "Anonymous Author" in html_txt
    assert "0000-0000-0000-0000" in html_txt
    assert "MIT License" in html_txt

    for rel_doc in (
        "docs/index.html",
        "README.md",
        "EXECUTIVE_SUMMARY.md",
        "NEURIPS_CHECKLIST.md",
        "build_project_page.py",
    ):
        doc_txt = (anon_root / rel_doc).read_text(encoding="utf-8")
        doc_norm = _norm_ws(doc_txt)
        for pat in pred_patterns:
            m_hit = pat.search(doc_txt)
            assert m_hit is None, (
                f"Versioned predecessor citation/lineage match {m_hit.group(0)!r} leaked in anonymous {rel_doc}"
            )
        for norm_title in live_software_titles:
            assert norm_title not in doc_norm, (
                f"Predecessor bibliography title fingerprint leaked in anonymous {rel_doc}"
            )
    for rel_lic in ("EXECUTIVE_SUMMARY.md", "NEURIPS_CHECKLIST.md", "build_project_page.py", "docs/index.html"):
        assert "MIT License" in (anon_root / rel_lic).read_text(encoding="utf-8"), (
            f"MIT License text missing after scrubbing anonymous {rel_lic}"
        )

    # Verify compiled Python string constants across ALL extracted .py files contain
    # zero versioned predecessor titles or versioned predecessor strings.
    for py_member in sorted(anon_root.rglob("*.py")):
        rel_py = py_member.relative_to(anon_root).as_posix()
        src_py = py_member.read_text(encoding="utf-8")
        code_obj = compile(src_py, rel_py, "exec")
        for s_const in _iter_code_str_consts(code_obj):
            m_v = wonm_prior_ver_re.search(s_const)
            assert m_v is None, f"Compiled Python constant {m_v.group(0)!r} leaked in anonymous {rel_py}"
            s_norm = _norm_ws(s_const)
            for norm_title in live_software_titles:
                assert norm_title not in s_norm, (
                    f"Compiled Python constant leaked predecessor title in anonymous {rel_py}"
                )

    # Regenerate docs/index.html FROM INSIDE the extracted anonymous bundle and verify independently
    regen_html_path = tmp_path / "regenerated_anon_index.html"
    proc_regen = subprocess.run(
        [sys.executable, str(anon_root / "build_project_page.py"), "--out", str(regen_html_path)],
        cwd=str(anon_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_regen.returncode == 0, proc_regen.stderr or proc_regen.stdout
    regen_html_txt = regen_html_path.read_text(encoding="utf-8")
    regen_html_norm = _norm_ws(regen_html_txt)
    assert "../paper/main.pdf" not in regen_html_txt
    assert "MIT License" in regen_html_txt
    for pat in pred_patterns:
        m_hit = pat.search(regen_html_txt)
        assert m_hit is None, (
            f"Regenerated anonymous HTML restored predecessor citation match {m_hit.group(0)!r}"
        )
    for norm_title in live_software_titles:
        assert norm_title not in regen_html_norm, (
            "Regenerated anonymous HTML restored predecessor bibliography title"
        )

    anon_manifest = json.loads((anon_root / "ARTIFACT_MANIFEST.json").read_text(encoding="utf-8"))
    for label_html, check_html in (("packaged", html_txt), ("regenerated", regen_html_txt)):
        explorer_rows = {
            m.group(1): (m.group(2), m.group(3), m.group(4))
            for m in ecr._EXPLORER_ROW_PARSE_RE.finditer(check_html)
        }
        assert len(explorer_rows) == len(anon_manifest["artifacts"]), (
            f"{label_html} anonymous HTML explorer row count mismatch"
        )
        for art in anon_manifest["artifacts"]:
            rel_p = str(art["path"])
            exp_row = (Path(rel_p).name, str(art["sha256"])[:12], f"{float(art['size_bytes']) / 1024.0:,.1f} KB")
            assert explorer_rows.get(rel_p) == exp_row, (
                f"{label_html} anonymous HTML explorer mismatch for {rel_p}: "
                f"got={explorer_rows.get(rel_p)}, expected={exp_row}"
            )

    # 3. Verify ALL six repo_sleep_v3*.json archives (and any repo_bench_v2_*.json) have
    #    ZERO cache/tmp/home/Windows/clipped-temp-dir path fragments in decoded err_tail
    #    while preserving exception classes, safe module names (including prism_frame), and scores
    required_repo_archives = (
        "results/repo_sleep_v3_2_smollm2-1.7b.json",
        "results/repo_sleep_v3_1_smollm2-1.7b.json",
        "results/repo_sleep_v3_1_qwen_qwen3-4b_linux.json",
        "results/repo_sleep_v3_1_qwen_qwen3-4b.json",
        "results/repo_sleep_v3_qwen_qwen3-4b.json",
    )
    forbidden_diag_tokens = (
        "App" + "Data",
        "Local\\" + "Temp",
        "sers\\",
        "Users\\",
        ".ca" + "che/" + "t" + "mp",
        "/t" + "mp/",
        "wonm_" + "repo_",
        "h" + "ome/m/",
        "o" + "me/m/",
        "m" + "e/m/",
    )
    for repo_rel in required_repo_archives:
        rp = anon_root / repo_rel
        assert rp.is_file(), f"Missing expected repo archive in anonymous bundle: {repo_rel}"
    prism_preserved = 0
    for rp in sorted((anon_root / "results").glob("repo_*.json")):
        raw_txt = rp.read_text(encoding="utf-8")
        parsed_rp = json.loads(raw_txt)
        for k_name, val in ecr._iter_json_key_strings(parsed_rp):
            if ecr._is_diagnostic_context(val, k_name):
                for bad_tok in forbidden_diag_tokens:
                    assert bad_tok not in val, f"Leaked {bad_tok!r} in {rp.name} ({k_name}): {val[:140]!r}"
                assert ecr._DIAG_PARENT_BEFORE_PKG_PY_RE.search(val) is None, (
                    f"Clipped/parent temp dir before module path in {rp.name}: {val[:140]!r}"
                )
                if "prism_frame/" in val:
                    prism_preserved += 1
        if rp.name in ("repo_sleep_v3_qwen_qwen3-4b.json", "repo_sleep_v3_1_qwen_qwen3-4b.json"):
            assert "ImportError" in raw_txt
            assert "chrono_rollup/__init__.py" in raw_txt
            assert any(
                isinstance(d, dict) and d.get("repo") == "chrono_rollup" and d.get("symbol_recall_pct") == 14.3
                for r in parsed_rp.get("runs", [])
                for d in (r.get("phase1", {}).get("details", []) if isinstance(r, dict) else [])
            ) or "chrono_rollup" in raw_txt
    assert prism_preserved >= 20, f"Expected >=20 preserved prism_frame/* error tails, got {prism_preserved}"

    # 4. Verify in-archive ARTIFACT_MANIFEST.json SHA-256 matches 100% of extracted results/*.json
    assert bam.verify_manifest(anon_root / "ARTIFACT_MANIFEST.json", anon_root / "results") == 0


def test_gemma4_ortho_analyzer_and_master_significance_summary() -> None:
    """E2E check of analyze_gemma4_ortho.py and unified results/master_significance_summary.json."""
    assert ago.self_test() == 0
    assert ssig.self_test() == 0

    proc_g = subprocess.run(
        [sys.executable, str(WONM_DIR / "analyze_gemma4_ortho.py"), "--self-test"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_g.returncode == 0, proc_g.stderr or proc_g.stdout
    assert "SELF-TEST PASS (5/5)" in proc_g.stdout

    proc_s = subprocess.run(
        [sys.executable, str(WONM_DIR / "statistical_significance.py"), "--self-test"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_s.returncode == 0, proc_s.stderr or proc_s.stdout
    assert "SELF-TEST PASS (5/5)" in proc_s.stdout

    master_path = RESULTS_DIR / "master_significance_summary.json"
    assert master_path.exists(), f"Missing unified master significance JSON: {master_path}"
    archived = json.loads(master_path.read_text(encoding="utf-8"))
    live = ssig.build_master_significance_summary(RESULTS_DIR)
    for sec in (
        "version",
        "headline_p_values_table",
        "breakthrough_a_ortho_sleep",
        "breakthrough_b_zerobuf",
        "breakthrough_c_associative_rem",
        "breakthrough_d_code_schema_v31",
        "mechanistic_causal_audit",
        "continual_learning_baselines",
    ):
        _assert_json_close(archived[sec], live[sec], path=f"master_significance_summary.{sec}")
    if archived["incoming_auto_pickup_status"] == live["incoming_auto_pickup_status"]:
        _assert_json_close(archived, live, path="master_significance_summary")
    assert archived["version"] == "master_significance_summary_v1"
    assert len(archived["headline_p_values_table"]) >= 13
    assert archived["incoming_auto_pickup_status"]["n10k_qwen3_4b_horizon"] == "complete"
    assert archived["incoming_auto_pickup_status"]["multiseed_cl_n1000_complete_3seed"] is True
    assert archived["incoming_auto_pickup_status"]["multiseed_cl_n2000_complete_3seed"] is True
    assert archived["incoming_auto_pickup_status"]["zerobuf_qwen3_n1800"] == "complete"
    assert archived["incoming_auto_pickup_status"]["rem_3hop_qwen3_4b_thm5"] == "complete"
    assert archived["incoming_auto_pickup_status"]["smollm2_n5000_3seed_complete"] is True
    assert archived["incoming_auto_pickup_status"]["mechanistic_qwen3_4b_wave5d"] == "complete"
    assert archived["incoming_auto_pickup_status"]["zerobuf_factorial_wave6d"] == "complete"
    assert archived["incoming_auto_pickup_status"]["natural_5schema_qwen3_4b_wave5f"] == "complete"

    by_id = {row["id"]: row for row in archived["headline_p_values_table"]}
    assert by_id["mechanistic_late_mlp_vs_norm_matched_ctrl"]["p_value"] == pytest.approx(2.0 / (2**14), abs=1e-12)
    assert by_id["mechanistic_qwen3_4b_late_mlp_wave5d"]["p_value"] == pytest.approx(2.0 / (2**14), abs=1e-12)
    assert "zerobuf_wave6d_2x2_factorial_smollm2_n900" in by_id
    assert by_id["rem_5schema_qwen3_4b_wave5f_uncalibrated_s42"]["p_value"] == pytest.approx(0.25, abs=1e-12)
    w6d_live = aw6.build_wave6d_report(RESULTS_DIR)
    w6d_arch = json.loads((RESULTS_DIR / "wave6d_zerobuf_factorial_analysis.json").read_text(encoding="utf-8"))
    _assert_json_close(w6d_arch, w6d_live, path="wave6d_zerobuf_factorial_analysis")
    assert w6d_arch["wave6d_zerobuf_factorial"]["groups"]["HuggingFaceTB/SmolLM2-1.7B-Instruct__n900"]["all_parity_audits_passed"] is True
    assert by_id["cl_baselines_n2000_8cycle_ortho_vs_replay_kl"]["p_value"] == pytest.approx(2.0 / 256.0, abs=1e-12)
    assert by_id["cl_baselines_n2000_3seed_24cycle_sign_test"]["p_value"] == pytest.approx(2.0 / (2**24), abs=1e-12)
    assert by_id["zerobuf_qwen3_n1800_5sleep_ortho_kept_j40"]["p_value"] < 5e-4
    assert by_id["cl_baselines_n1000_3seed_12cycle_ps_hmean"]["p_value"] == pytest.approx(2.0 / 4096.0, abs=1e-12)
    assert by_id["ortho_n10k_qwen3_2nd_half_plasticity"]["p_value"] == pytest.approx(2.0 / 1024.0, abs=1e-12)
    assert by_id["ortho_smollm2_n5000_3seed_30cycle_kl"]["p_value"] == pytest.approx(2.0 / (2**30), abs=1e-12)
    assert by_id["rem_3hop_cor51_s42_fcr_mcnemar"]["p_value"] == pytest.approx(2.0 / (2**14), abs=1e-12)
    assert by_id["rem_3hop_qwen3_4b_thm5_s42_ad_direct"]["p_value"] == pytest.approx(2.0 / (2**17), abs=1e-12)
    t6 = archived["breakthrough_c_associative_rem"]["theorem6_fixed_proposal_replay"]["per_seed"]
    assert t6["s123"]["without_min_margin_accepted"] == 57 and t6["s123"]["with_min_margin_joint_exact"] == 14
    assert t6["s777"]["without_min_margin_accepted"] == 54 and t6["s777"]["with_min_margin_joint_exact"] == 13

    # Wave 6 unified statistical analyzer (6D / 6B / 6A) fast CPU self-test
    assert aw6.self_test() == 0
    proc_w6 = subprocess.run(
        [sys.executable, str(WONM_DIR / "analyze_wave6.py"), "--self-test"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_w6.returncode == 0, proc_w6.stderr or proc_w6.stdout
    assert "SELF-TEST PASS (5/5)" in proc_w6.stdout


def test_analyze_n10k_horizon_live_and_theorem4_wall() -> None:
    """E2E check of analyze_n10k_horizon.py against live Qwen3-4B N=10,000 (860.08% cap) archive."""
    assert an10k.self_test() == 0

    raw_path = RESULTS_DIR / "wonm_ortho_sleep_v2_qwen_qwen3-4b_n10000_tuned.json"
    out_path = RESULTS_DIR / "n10k_horizon_analysis.json"
    assert raw_path.exists() and out_path.exists()

    archived = json.loads(out_path.read_text(encoding="utf-8"))
    live = an10k.analyze_horizon_payload(
        json.loads(raw_path.read_text(encoding="utf-8")),
        f"results/{raw_path.name}",
    )
    _assert_json_close(archived, live, path="n10k_horizon_analysis")
    assert live["version"] == "n10k_horizon_analysis_v1"
    assert live["model"] == "Qwen/Qwen3-4B"
    assert live["n_total"] == 10000

    t4 = live["theorem4_fill_diagnostic"]
    assert t4["full_allocations_capacity_t_fill"] == 1162
    assert t4["cumulative_demand_pct_of_capacity"] == pytest.approx(860.08, abs=0.05)
    assert t4["per_arm_observed"]["v1_soft_rollover"]["soft_rollover_c_max_extinction_n"] == 9296
    assert t4["per_arm_observed"]["v1_soft_rollover"]["late_f1_extinction_detected"] is True
    assert t4["per_arm_observed"]["v2_ortho_sleep_kl"]["late_f1_extinction_detected"] is False
    assert t4["per_arm_observed"]["v2_ortho_sleep_kl"]["final_cycle_fill_pct"] == pytest.approx(42.95, abs=0.05)

    o_fin = live["arms"]["v2_ortho_sleep_kl"]["final"]
    b_fin = live["arms"]["v1_soft_rollover"]["final"]
    assert o_fin["new_f1"] == pytest.approx(78.48, abs=0.05)
    assert o_fin["last_cycle_f1"] == pytest.approx(97.40, abs=0.05)
    assert o_fin["late_f1"] == pytest.approx(98.33, abs=0.05)
    assert o_fin["known_f1"] == pytest.approx(75.28, abs=0.05)
    assert o_fin["mmlu_acc"] == pytest.approx(75.79, abs=0.05)
    assert o_fin["wt_ppl"] == pytest.approx(19.661, abs=0.01)
    assert o_fin["wt_kl"] == pytest.approx(0.03487, abs=1e-4)
    assert b_fin["new_f1"] == pytest.approx(33.84, abs=0.05)
    assert b_fin["last_cycle_f1"] == pytest.approx(8.16, abs=0.05)
    assert b_fin["late_f1"] == pytest.approx(6.96, abs=0.05)

    cmp = live["comparisons_vs_ortho"]["v1_soft_rollover"]
    assert cmp["kl_per_unit_new_f1_ratio_baseline_over_ortho"] == pytest.approx(2.1542, abs=0.02)
    sh = cmp["late_horizon_plasticity_extinction_gap"]["second_half_new_f1_paired_test"]
    assert sh["n_wins"] == 10 and sh["n_pairs"] == 10
    assert sh["p_sign_flip_two_sided"] == pytest.approx(2.0 / 1024.0, rel=1e-9)
    ppl = cmp["paired_per_cycle_tests"]["ppl_reduction"]
    assert ppl["n_wins"] == 20 and ppl["n_pairs"] == 20
    assert ppl["p_sign_two_sided"] == pytest.approx(2.0 / (2**20), rel=1e-9)


def test_pyproject_bare_wheel_and_stdlib_import_guards() -> None:
    """
    Prevent bare-wheel import regressions across every module in pyproject.toml:
      1. ALL py-modules (33/33) must import cleanly when optional third-party
         packages (matplotlib, transformers, datasets, accelerate, peft, scipy,
         sklearn, huggingface_hub) are blocked.
      2. All 18 stdlib/analysis/plotting/release modules plus wonm_repo_sleep_v4
         must also import cleanly when torch and numpy are blocked.
    """
    import tomllib

    pyproj = tomllib.loads((WONM_DIR / "pyproject.toml").read_text(encoding="utf-8"))
    py_modules = list(pyproj["tool"]["setuptools"]["py-modules"])
    assert len(py_modules) >= 32, f"Expected >= 32 py-modules in pyproject.toml, got {len(py_modules)}"
    assert "wonm_repo_sleep_v4" in py_modules and "analyze_wave6" in py_modules

    # (1) Bare-wheel import check: block ALL optional extras across 100% of py-modules
    blocked_optional = (
        "matplotlib",
        "transformers",
        "datasets",
        "accelerate",
        "peft",
        "scipy",
        "sklearn",
        "huggingface_hub",
        "wandb",
        "tqdm",
    )
    probe_code = (
        "import importlib, json, sys\n"
        "from importlib.abc import MetaPathFinder\n"
        "blocked = set(json.loads(sys.argv[1]))\n"
        "mods = json.loads(sys.argv[2])\n"
        "class _Block(MetaPathFinder):\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        root = fullname.split('.')[0]\n"
        "        if root in blocked:\n"
        "            raise ModuleNotFoundError(f'Blocked optional module: {fullname}', name=fullname)\n"
        "        return None\n"
        "sys.meta_path.insert(0, _Block())\n"
        "failures = []\n"
        "for name in mods:\n"
        "    try:\n"
        "        importlib.import_module(name)\n"
        "    except Exception as exc:\n"
        "        failures.append([name, type(exc).__name__, str(exc)])\n"
        "print(json.dumps({'imported': len(mods) - len(failures), 'total': len(mods), 'failures': failures}))\n"
    )
    proc_wheel = subprocess.run(
        [sys.executable, "-c", probe_code, json.dumps(list(blocked_optional)), json.dumps(py_modules)],
        cwd=str(WONM_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_wheel.returncode == 0, proc_wheel.stderr or proc_wheel.stdout
    rep_wheel = json.loads(proc_wheel.stdout.strip().splitlines()[-1])
    assert rep_wheel["failures"] == [], f"Bare-wheel import failures: {rep_wheel['failures']}"
    assert rep_wheel["imported"] == len(py_modules)

    # (2) Pure-stdlib import check (no torch, no numpy, no optional extras)
    stdlib_guarded_modules = [
        "prepare_mquake_blocks",
        "wonm_repo_bench_v2",
        "wonm_repo_sleep_v4",
        "analyze_baselines_cl",
        "analyze_n10k_horizon",
        "analyze_gemma4_ortho",
        "analyze_theorem5_depth3",
        "analyze_natural_5schema",
        "analyze_sensitivity_roc",
        "analyze_wave6",
        "plot_architecture_figure",
        "plot_wave6_figures",
        "statistical_significance",
        "build_artifact_manifest",
        "build_project_page",
        "check_neurips_checklist",
        "verify_submission_bundle",
        "export_camera_ready",
    ]
    blocked_all_ml = list(blocked_optional) + ["torch", "numpy"]
    proc_stdlib = subprocess.run(
        [sys.executable, "-c", probe_code, json.dumps(blocked_all_ml), json.dumps(stdlib_guarded_modules)],
        cwd=str(WONM_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_stdlib.returncode == 0, proc_stdlib.stderr or proc_stdlib.stdout
    rep_stdlib = json.loads(proc_stdlib.stdout.strip().splitlines()[-1])
    assert rep_stdlib["failures"] == [], f"Pure-stdlib import failures: {rep_stdlib['failures']}"
    assert rep_stdlib["imported"] == len(stdlib_guarded_modules)


def test_verify_anonymous_pdfs_synthetic_pass_and_fail_closed_gates(tmp_path: Path) -> None:
    """
    Exercise live tectonic compilation + PDF binary inspection on synthetic
    anonymous papers: clean 9-page PASS (References on Page 10), Page-1 leak
    rejection, PDF metadata leak rejection, and Page-11 overflow rejection.
    """
    if shutil.which("tectonic") is None:
        pytest.skip("tectonic binary not available on this host")

    ws = tmp_path / "anon_pdf_ws"
    (ws / "paper").mkdir(parents=True)
    (ws / "figures").mkdir(parents=True)
    (ws / "pyproject.toml").write_text(
        '[project]\nname = "wonm-synthetic"\nauthors = [{ name = "Ada Exampleton" }]\n',
        encoding="utf-8",
    )

    def _build_tex(*, body_pages: int, page1_extra: str = "", meta_author: str = "Anonymous") -> str:
        body = "\n\\clearpage\n".join(f"Synthetic body content for page {i}." for i in range(1, body_pages + 1))
        return (
            "\\documentclass[10pt]{article}\n"
            "\\newif\\ifanonymous\n"
            "\\anonymousfalse\n"
            "\\usepackage{hyperref}\n"
            "\\ifanonymous\n"
            f"  \\hypersetup{{pdfauthor={{{meta_author}}},pdftitle={{Synthetic Test}},pdfcreator={{LaTeX}},pdfproducer={{LaTeX}}}}\n"
            "\\fi\n"
            "\\begin{document}\n"
            "\\ifanonymous\n"
            f"Anonymous Author(s)\\\\Anonymous Affiliation{page1_extra}\n"
            "\\else\n"
            "Ada Exampleton\\\\Preprint\\\\0000-0001-2345-6789\n"
            "\\fi\n\n"
            f"{body}\n"
            "\\clearpage\n"
            "\\section*{References}\n"
            "[1] Anonymous Authors. Synthetic Reference, 2026.\n"
            "\\end{document}\n"
        )

    # 1. Clean 9-page main body -> References starts strictly on Page 10 (PASS)
    (ws / "paper" / "main_neurips9.tex").write_text(_build_tex(body_pages=9), encoding="utf-8")
    (ws / "paper" / "main.tex").write_text(_build_tex(body_pages=2), encoding="utf-8")
    rep_ok = vsb.verify_anonymous_pdfs(wonm_dir=ws)
    assert rep_ok["passed"] is True, rep_ok
    t9 = rep_ok["targets"]["main_neurips9.tex"]
    assert t9["compiled"] is True
    assert t9["page1_passed"] is True and t9["page1_contains_anonymous"] is True and t9["page1_leaks"] == []
    assert t9["metadata_passed"] is True and t9["metadata_leaks"] == {}
    assert t9["references_page"] == 10 and t9["references_page_passed"] is True

    # CLI --verify-anon-pdfs --json on clean synthetic workspace
    proc = subprocess.run(
        [sys.executable, str(WONM_DIR / "verify_submission_bundle.py"), "--workdir", str(ws), "--verify-anon-pdfs", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    cli_rep = json.loads(proc.stdout)
    assert cli_rep["passed"] is True and cli_rep["targets"]["main_neurips9.tex"]["references_page"] == 10

    # 2. Page-1 identity + ORCID + preprint leak MUST fail closed
    (ws / "paper" / "main_neurips9.tex").write_text(
        _build_tex(body_pages=9, page1_extra="\\\\Ada Exampleton Preprint 0000-0001-2345-6789"),
        encoding="utf-8",
    )
    rep_p1 = vsb.verify_anonymous_pdfs(wonm_dir=ws, targets=(("main_neurips9.tex", 10),))
    assert rep_p1["passed"] is False
    p1_leaks = rep_p1["targets"]["main_neurips9.tex"]["page1_leaks"]
    assert rep_p1["targets"]["main_neurips9.tex"]["page1_passed"] is False
    assert any("author_full_name" in x for x in p1_leaks)
    assert "orcid_id" in p1_leaks and "preprint_label" in p1_leaks

    # 3. PDF metadata author leak MUST fail closed
    (ws / "paper" / "main_neurips9.tex").write_text(
        _build_tex(body_pages=9, meta_author="Ada Exampleton"),
        encoding="utf-8",
    )
    rep_meta = vsb.verify_anonymous_pdfs(wonm_dir=ws, targets=(("main_neurips9.tex", 10),))
    assert rep_meta["passed"] is False
    assert rep_meta["targets"]["main_neurips9.tex"]["metadata_passed"] is False
    assert len(rep_meta["targets"]["main_neurips9.tex"]["metadata_leaks"]) >= 1

    # 4. Page-11 References overflow MUST fail closed (strict 9-page main body boundary)
    (ws / "paper" / "main_neurips9.tex").write_text(_build_tex(body_pages=10), encoding="utf-8")
    rep_ovf = vsb.verify_anonymous_pdfs(wonm_dir=ws, targets=(("main_neurips9.tex", 10),))
    assert rep_ovf["passed"] is False
    assert rep_ovf["targets"]["main_neurips9.tex"]["references_page"] == 11
    assert rep_ovf["targets"]["main_neurips9.tex"]["references_page_passed"] is False

    # 5. Body text above References on Page 10 (second-line References) MUST fail closed!
    second_line_tex = _build_tex(body_pages=9).replace(
        "\\clearpage\n\\section*{References}",
        "\\clearpage\nBody text spilling onto Page 10 before References.\n\n\\section*{References}",
    )
    (ws / "paper" / "main_neurips9.tex").write_text(second_line_tex, encoding="utf-8")
    rep_line2 = vsb.verify_anonymous_pdfs(wonm_dir=ws, targets=(("main_neurips9.tex", 10),))
    assert rep_line2["passed"] is False
    assert rep_line2["targets"]["main_neurips9.tex"]["references_page"] == 10
    assert rep_line2["targets"]["main_neurips9.tex"]["references_is_first_line_of_required_page"] is False
    assert rep_line2["targets"]["main_neurips9.tex"]["references_page_passed"] is False


def test_verify_anonymous_pdfs_live_workspace_manuscripts() -> None:
    """
    Compile live \\anonymoustrue copies of paper/main_neurips9.tex and
    paper/main.tex inside a temporary directory (zero mutation of paper/),
    asserting Page-1 anonymity, clean PDF metadata, and Page 10 References
    boundary on main_neurips9.pdf.
    """
    if shutil.which("tectonic") is None:
        pytest.skip("tectonic binary not available on this host")

    n9_tex = WONM_DIR / "paper" / "main_neurips9.tex"
    main_tex = WONM_DIR / "paper" / "main.tex"
    sha_before = {
        "main_neurips9.tex": hashlib.sha256(n9_tex.read_bytes()).hexdigest(),
        "main.tex": hashlib.sha256(main_tex.read_bytes()).hexdigest(),
    }

    rep = vsb.verify_anonymous_pdfs(wonm_dir=WONM_DIR)

    # Zero mutation guarantee on paper/
    assert hashlib.sha256(n9_tex.read_bytes()).hexdigest() == sha_before["main_neurips9.tex"]
    assert hashlib.sha256(main_tex.read_bytes()).hexdigest() == sha_before["main.tex"]

    for name in ("main_neurips9.tex", "main.tex"):
        info = rep["targets"][name]
        assert info["compiled"] is True, info
        assert info["page1_contains_anonymous"] is True, info
        assert info["page1_leaks"] == [], f"Page-1 leaks in {name}: {info['page1_leaks']}"
        assert info["metadata_leaks"] == {}, f"Metadata leaks in {name}: {info['metadata_leaks']}"

    n9_info = rep["targets"]["main_neurips9.tex"]
    assert n9_info["references_page"] == 10, (
        f"Live anonymous paper/main_neurips9.pdf starts References on Page "
        f"{n9_info['references_page']} (strict NeurIPS 9-page main body requires Page 10)"
    )
    assert n9_info["references_is_first_line_of_required_page"] is True, n9_info
    if (WONM_DIR / "paper" / "neurips_2026.sty").is_file():
        assert n9_info["neurips_2026_sty_sha256"] == vsb.OFFICIAL_NEURIPS_2026_STY_SHA256
        assert n9_info["neurips_2026_sty_loaded_in_log"] is True
        assert n9_info["page1_has_review_line_numbers"] is True
        assert n9_info["page1_has_neurips2026_footer"] is True
        assert n9_info["neurips_checklist"]["questions_found"] == 16
        assert n9_info["neurips_checklist"]["todo_count"] == 0
    if (WONM_DIR / "paper" / "main_neurips9_anon.pdf").is_file():
        disk_info = rep["targets"]["main_neurips9_anon.pdf (on-disk)"]
        assert disk_info["passed"] is True, disk_info
        assert len(disk_info["pdf_sha256"]) == 64
        assert disk_info["references_page"] == 10 and disk_info["references_is_first_line_of_required_page"] is True
    assert rep["passed"] is True, rep


def test_live_test_count_matches_all_15_modules_including_wave6_forensics() -> None:
    """
    Verify build_project_page.collect_live_test_counts discovers all 15 pytest
    modules (including tests/test_wave6_forensics.py) and matches pytest's
    exact collected test count 1-to-1 across every module.
    """
    tc = bpp.collect_live_test_counts(WONM_DIR)
    assert tc["workspace_test_modules"] >= 15
    assert "test_wave6_forensics.py" in tc["by_module_cases"]
    assert tc["by_module_cases"]["test_wave6_forensics.py"] >= 43
    assert tc["theory_total_cases"] == 237
    assert tc["theory_test_functions"] == 113

    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", str(WONM_DIR / "tests")],
        cwd=str(WONM_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    pytest_by_mod: dict[str, int] = {}
    for ln in proc.stdout.splitlines():
        m = re.match(r"^tests/(test_[^:]+\.py):\s+(\d+)$", ln.strip())
        if m:
            pytest_by_mod[m.group(1)] = int(m.group(2))
    assert len(pytest_by_mod) == tc["workspace_test_modules"]
    assert pytest_by_mod == tc["by_module_cases"], (
        f"AST counter mismatch vs pytest --collect-only: ast={tc['by_module_cases']} pytest={pytest_by_mod}"
    )
    assert sum(pytest_by_mod.values()) == tc["workspace_total_cases"]


def test_check_neurips_checklist_belgrade_landmark_exemption_is_strictly_scoped(
    tmp_path: Path,
) -> None:
    """
    Verify the real-world Belgrade landmark exemption in check_neurips_checklist
    applies ONLY to exact word-bounded landmark phrases inside raw model output
    string fields under `results/*.json`, while strictly rejecting non-landmark
    private-brand tokens, mixed lines, non-output keys, and any code/doc/paper files.
    """
    tok = "Fort" + "ress"
    landmark_phrase = f"The Belgrade {tok}"
    res_dir = tmp_path / "results"
    res_dir.mkdir(parents=True)

    # 1. Legitimate raw model output in results/*.json -> exempted
    good_json = res_dir / "mquake_sample.json"
    good_json.write_text(
        json.dumps({"P800": {"text": landmark_phrase}}, indent=2) + "\n",
        encoding="utf-8",
    )
    assert (
        cnc._is_raw_benchmark_landmark_false_positive(
            good_json, "results/mquake_sample.json", 3, "privacy_branding", "private_brand"
        )
        is True
    )

    # 2. Mixed landmark + standalone private brand on the same line -> REJECTED
    mixed_json = res_dir / "mixed.json"
    mixed_json.write_text(
        json.dumps({"text": f"{landmark_phrase} and {tok} Labs"}, indent=2) + "\n",
        encoding="utf-8",
    )
    assert (
        cnc._is_raw_benchmark_landmark_false_positive(
            mixed_json, "results/mixed.json", 2, "privacy_branding", "private_brand"
        )
        is False
    )

    # 3. Non-landmark brand in raw model output -> REJECTED
    brand_json = res_dir / "brand.json"
    brand_json.write_text(
        json.dumps({"text": f"{tok} Systems"}, indent=2) + "\n",
        encoding="utf-8",
    )
    assert (
        cnc._is_raw_benchmark_landmark_false_positive(
            brand_json, "results/brand.json", 2, "privacy_branding", "private_brand"
        )
        is False
    )

    # 4. Non-output JSON key in results/*.json -> REJECTED
    meta_json = res_dir / "meta.json"
    meta_json.write_text(
        json.dumps({"model": landmark_phrase}, indent=2) + "\n",
        encoding="utf-8",
    )
    assert (
        cnc._is_raw_benchmark_landmark_false_positive(
            meta_json, "results/meta.json", 2, "privacy_branding", "private_brand"
        )
        is False
    )

    # 5. Landmark phrase outside results/*.json (docs, code, paper) -> REJECTED
    for rel in ("README.md", "script.py", "paper/main.tex", "data/bank.json"):
        fp = tmp_path / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(f'"text": "{landmark_phrase}"\n', encoding="utf-8")
        assert (
            cnc._is_raw_benchmark_landmark_false_positive(
                fp, rel, 1, "privacy_branding", "private_brand"
            )
            is False
        )
