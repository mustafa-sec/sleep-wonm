#!/usr/bin/env python3
"""
WONM v2 Powered Sleep-Code v4: 24-Repository Continual Software Engineering Benchmark
(`wonm_repo_sleep_v4.py`)
=====================================================================================

Statistical-power expansion of Sleep-Code v3.2 from 6 repositories / 12 tasks to
24 disjoint, domain-diverse multi-file Python repositories x 2 frozen
unseen real-execution pytest tasks = 48 unseen tasks:

  - Phase 1 (All 24 repos, v1): 24 frozen unseen cross-file synthesis pytest tasks.
  - Phase 2 (Dual continual test across all 24 repos):
      * 12 migrated repositories (even indices): breaking v1 -> v2 API migrations
        tested on 12 frozen unseen v2 pytest tasks + static zero-stale v1 checks.
      * 12 unmigrated sibling repositories (odd indices): zero Phase-2 Wake replay,
        tested on 12 brand-new frozen post-migration unseen pytest tasks.
  - All 48 unseen prompts, pytest suites, and repo source trees are frozen and
    SHA-256 sealed BEFORE any model generation or Sleep dream synthesis.

Four rigorous parity-matched arms:
  1. `base_unedited`          : untouched base checkpoint (zero-leak baseline ~0%).
  2. `wake_only`              : sparse orthogonal Wake only (with v1 rollback on migrated repos).
  3. `matched_nrem_ast_gated` : EXACT same AST + signature + attribute + <think> gate,
                                exact same Ortho-Sleep P_perp projector, exact same
                                candidate retry cap, exact same dream-row budget, and
                                exact same optimizer steps as REM, rehearsing ONLY
                                Wake-seen prompts (isolating cross-file REM synthesis
                                cleanly from AST filtering and projection!).
  4. `rem_sleep_wonm`         : cross-file REM synthesis on generic repo-agnostic
                                templates + fail-closed AST/signature gate + Ortho-Sleep
                                P_perp + exact coarsened (K+1)-bucket KL + atomic rollback.

Paired statistics for the 24 repository clusters sharing one training run per arm:
  - Repository-level paired two-sided exact binomial sign test (up to p = 1.19e-7 at 24/24)
  - Task-level paired two-sided exact McNemar test across 48 tasks (plus Phase 1 / Phase 2 / v2 / sibling)
  - Repo-cluster block-bootstrap 95% confidence intervals (B = 10,000, resampling whole repos)

Usage:
  python3 wonm_repo_sleep_v4.py --self-test
  python3 wonm_repo_sleep_v4.py --model Qwen/Qwen3-4B --n-repos 4 --workdir .
  python3 wonm_repo_sleep_v4.py --model Qwen/Qwen3-4B --n-repos 24 --workdir .
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from contextlib import ExitStack, nullcontext
import gc
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path
from typing import Any, Optional, Sequence
from xml.etree import ElementTree

try:
    import numpy as np  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional for bare stdlib wheel import
    np = None  # type: ignore[assignment]

_MISSING_ML_IMPORT_ERROR: Optional[ImportError] = None
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError as _torch_err:  # pragma: no cover - optional for bare stdlib wheel import
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _MISSING_ML_IMPORT_ERROR = _torch_err

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

try:
    from rem_sleep_2hop import cache_topk_anchor_logprobs, coarsened_log_probs, has_thinking_tag  # noqa: E402
    from wonm_repo_bench_v2 import (  # noqa: E402
        _apply_chat,
        _load_causal_lm,
        _make_atomic_qa_prompt,
        _make_he_prompt,
        _make_repo_code_prompt,
        _tally_reasons,
        classify_pytest_failure,
        compute_cross_file_import_recall,
        extract_python_code,
        has_stale_symbols,
        make_repo_scoped_wonm,
    )
    from wonm_repo_sleep_v3_2 import (  # noqa: E402
        API_PARAPHRASE_QUESTIONS,
        GENERIC_SCHEMA_TEMPLATES,
        _build_background_bases,
        _build_sanitized_subprocess_env,
        _candidate_seed,
        _fast_masked_ce_loss,
        _get_target_linear_specs,
        _make_teacher_schema_prompt,
        _replicate_balanced,
        _save_results,
        _validate_directions,
        _validation_metrics,
        _wake_settings,
        _wake_svd_seed,
        build_boundary_safe_pair,
        exact_coarsened_topk_kl,
        extract_declared_symbols_from_recalled_api,
        run_humaneval_test_isolated,
        verify_signature_consistency,
    )
    from wonm_sleep_v2 import (  # noqa: E402
        _LowRankLinearAdapter,
        get_decoder_layers,
        get_mlp_projections,
        measure_bg_energy,
        snapshot_down_weights_cpu,
    )
except ImportError as _dep_err:  # pragma: no cover - optional for bare stdlib wheel import
    if _MISSING_ML_IMPORT_ERROR is None:
        _MISSING_ML_IMPORT_ERROR = _dep_err


def _require_numpy() -> Any:
    """Return the numpy module or raise a clear ImportError when absent."""
    if np is None:
        raise ImportError(
            "numpy is required for this operation in wonm_repo_sleep_v4.py "
            "(install with `pip install numpy`)."
        )
    return np


def _require_ml_runtime() -> None:
    """Ensure PyTorch and sibling WONM runtime modules are available before execution."""
    if _MISSING_ML_IMPORT_ERROR is not None or torch is None:
        raise ImportError(
            "PyTorch and WONM runtime dependencies are required to run "
            "wonm_repo_sleep_v4.py benchmarks or self-tests."
        ) from _MISSING_ML_IMPORT_ERROR


def _no_grad_decorator() -> Any:
    """Return torch.no_grad() when PyTorch is loaded, or a no-op decorator for bare import."""
    if torch is not None:
        return torch.no_grad()
    return lambda fn: fn


V4_CANONICAL_ARMS: tuple[str, ...] = (
    "base_unedited",
    "rem_sleep_wonm",
    "matched_nrem_ast_gated",
    "wake_only",
)

# Regexes to scrub any private host paths from subprocess pytest tracebacks
_PRIVATE_PATH_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"/Users/[^/\s'\"]+(?:/[^\s'\":\)\]]*)?"),
    re.compile(r"/home/[^/\s'\"]+(?:/[^\s'\":\)\]]*)?"),
    re.compile(r"[A-Za-z]:\\Users\\[^\\\s'\"]+(?:\\[^\s'\":\)\]]*)?"),
    re.compile(r"/(?:private/)?(?:var/folders|tmp)/[^\s'\":\)\]]+"),
)


def sanitize_err_tail(raw_err: str, sandbox_root: Optional[Path] = None, max_chars: int = 260) -> str:
    """Scrub temp sandbox and host user paths so err_tail never leaks private paths."""
    if not raw_err:
        return ""
    cleaned = str(raw_err)
    if sandbox_root is not None:
        for variant in {str(sandbox_root), str(sandbox_root.resolve())}:
            if variant:
                cleaned = cleaned.replace(variant, "<sandbox>")
    for pat in _PRIVATE_PATH_PATTERNS:
        cleaned = pat.sub("<sandbox>", cleaned)
    return cleaned[-max_chars:]


def resolve_eos_token_ids(model: Any, tok: Any) -> list[int]:
    """Collect all valid EOS token IDs (handles Qwen3 dual-EOS [<|im_end|>, <|endoftext|>])."""
    seen: list[int] = []

    def _add(val: Any) -> None:
        if val is None:
            return
        if isinstance(val, (list, tuple, set)):
            for item in val:
                _add(item)
            return
        try:
            iv = int(val)
        except (TypeError, ValueError):
            return
        if iv >= 0 and iv not in seen:
            seen.append(iv)

    gen_cfg = getattr(model, "generation_config", None)
    if gen_cfg is not None:
        _add(getattr(gen_cfg, "eos_token_id", None))
    cfg = getattr(model, "config", None)
    if cfg is not None:
        _add(getattr(cfg, "eos_token_id", None))
    _add(getattr(tok, "eos_token_id", None))
    for special in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>"):
        if hasattr(tok, "convert_tokens_to_ids"):
            try:
                tid = tok.convert_tokens_to_ids(special)
                unk = getattr(tok, "unk_token_id", None)
                if isinstance(tid, int) and tid >= 0 and tid != unk:
                    _add(tid)
            except Exception:
                pass
    return seen


def _generation_rejection(raw: str, hit_limit: bool = False) -> Optional[str]:
    """A closed code fence provides a complete target even on the last token."""
    if has_thinking_tag(raw):
        return "thinking_tag_leak"
    fences = re.findall(r"^[ \t]*```[^\n]*$", raw, flags=re.MULTILINE)
    if fences and (len(fences) % 2 or fences[-1].strip() != "```"):
        return "unclosed_code_fence"
    if hit_limit and not fences:
        return "generation_length_limit"
    return None


def verify_dream_v4_ast_and_think(
    raw_generation: str,
    repo_id: str,
    recalled_api: str,
    *,
    coverage: Optional[dict[str, Any]] = None,
    hit_limit: bool = False,
    foreign_packages: frozenset[str] = frozenset(),
) -> tuple[bool, str, str]:
    """
    Fail-closed v4 dream gate:
      1. Rejects any Qwen3 `<think>` / `</think>` leakage BEFORE code extraction.
      2. Extracts Python code block cleanly.
      3. Runs full v3.2 AST + submodule import + callable signature + attribute verifier.
    Returns `(passed, reason, extracted_code)`.
    """
    issue = _generation_rejection(raw_generation or "", hit_limit)
    if issue is None and foreign_packages.intersection(re.findall(r"\w+", raw_generation or "")):
        issue = "foreign_repository"
    if issue:
        if coverage is not None:
            coverage.update(verified_repo_calls=0, unresolved_receiver_calls=0, coverage="unverified")
        return False, issue, ""
    code = extract_python_code((raw_generation or "").strip(), preserve_leading_indent=False)
    ok, why = verify_signature_consistency(code, repo_id, recalled_api, coverage=coverage)
    return ok, why, code


def run_repo_pytest_sanitized(
    repo_files: dict[str, str],
    candidate_code: str,
    pytest_source: str,
    timeout_sec: float = 8.0,
) -> tuple[bool, str]:
    """Run pytest in an isolated minimal-env temp directory and scrub any private paths."""
    with tempfile.TemporaryDirectory(prefix="wonm_v4_iso_") as tmpd:
        root = Path(tmpd)
        for rel_path, content in repo_files.items():
            full = root / rel_path
            full.parent.mkdir(parents=True, exist_ok=True)
            full.write_text(content, encoding="utf-8")
        (root / "solution.py").write_text(candidate_code, encoding="utf-8")
        (root / "test_eval.py").write_text(pytest_source, encoding="utf-8")

        env = _build_sanitized_subprocess_env(root)
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "--tb=short", "--junitxml=verdict.xml", "test_eval.py"],
                cwd=str(root),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            ok = proc.returncode == 0
            if ok:
                # A clean process exit can also mean a skip. Require the actual frozen cases.
                expected = {n.name for n in ast.parse(pytest_source).body
                            if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")}
                cases = ElementTree.parse(root / "verdict.xml").findall(".//testcase")
                ok = bool(expected) and {c.get("name") for c in cases} == expected and all(
                    c.find("skipped") is None and c.find("failure") is None and c.find("error") is None
                    for c in cases
                )
            out = (proc.stdout + "\n" + proc.stderr).strip()
            return ok, sanitize_err_tail(out, sandbox_root=root, max_chars=1200)
        except subprocess.TimeoutExpired:
            return False, "TIMEOUT"
        except Exception as exc:
            return False, sanitize_err_tail(f"EXEC_ERR: {exc}", sandbox_root=root, max_chars=400)


def classify_v4_failure(raw_out: str, code: str, ok: bool, pytest_out: str) -> str:
    """Failure classifier extending v3.2 with explicit Qwen3 `<think>` tag detection."""
    if has_thinking_tag(raw_out or ""):
        return "thinking_tag_leak"
    return classify_pytest_failure(raw_out, code, ok, pytest_out)


def _grade_v4_candidate(raw, hit_limit, files_map, pytest_source):
    issue = _generation_rejection(raw, hit_limit)
    if issue:
        return "", False, issue
    code = extract_python_code(raw, preserve_leading_indent=False)
    ok, detail = run_repo_pytest_sanitized(files_map, code, pytest_source)
    return code, ok, classify_v4_failure(raw, code, ok, detail)


# ---------------------------------------------------------------------------
# Frozen Test SHA-256 Sealing (Locked BEFORE Any Dream Generation!)
# ---------------------------------------------------------------------------
def compute_frozen_test_seal(repos: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute canonical SHA-256 hashes over all frozen unseen prompts, tests, and repo trees."""
    per_repo: dict[str, dict[str, str]] = {}
    master_h = hashlib.sha256()
    for spec in repos:
        rid = spec["id"]
        v1_files_blob = json.dumps(sorted(spec["files"].items()), separators=(",", ":"), ensure_ascii=True)
        v2_files_blob = json.dumps(
            sorted((spec.get("v2_files") or spec["files"]).items()), separators=(",", ":"), ensure_ascii=True
        )
        t1_blob = json.dumps(
            {
                "repo": rid,
                "phase": "phase1_v1_unseen",
                "fn": spec["eval_v1_fn"],
                "prompt": spec["eval_v1_prompt"],
                "pytest": spec["eval_v1_pytest"],
                "files_sha256": hashlib.sha256(v1_files_blob.encode("utf-8")).hexdigest(),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        t2_blob = json.dumps(
            {
                "repo": rid,
                "phase": f"phase2_{spec['phase2_role']}",
                "fn": spec["eval_v2_fn"],
                "prompt": spec["eval_v2_prompt"],
                "pytest": spec["eval_v2_pytest"],
                "files_sha256": hashlib.sha256(v2_files_blob.encode("utf-8")).hexdigest(),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        h1 = hashlib.sha256(t1_blob.encode("utf-8")).hexdigest()
        h2 = hashlib.sha256(t2_blob.encode("utf-8")).hexdigest()
        per_repo[rid] = {
            "phase2_role": spec["phase2_role"],
            "task1_sha256": h1,
            "task2_sha256": h2,
        }
        master_h.update(f"{rid}:{h1}:{h2}\n".encode("utf-8"))
    return {
        "n_repos": len(repos),
        "n_frozen_tasks": 2 * len(repos),
        "bundle_sha256": master_h.hexdigest(),
        "per_repo": per_repo,
    }


def verify_frozen_test_seal(repos: Sequence[dict[str, Any]], expected_seal: dict[str, Any]) -> bool:
    """Return True iff every repo source tree and frozen unseen test still matches expected_seal."""
    current = compute_frozen_test_seal(repos)
    return current["bundle_sha256"] == expected_seal.get("bundle_sha256") and current["per_repo"] == expected_seal.get("per_repo")


# ---------------------------------------------------------------------------
# Exact Paired Repository-Level Sign Test, Task-Level McNemar, & Block-Bootstrap
# ---------------------------------------------------------------------------
def exact_binomial_two_sided_p(k_pos: int, n_nz: int) -> float:
    """Exact two-sided binomial sign-test p-value under H0: p = 0.5."""
    if n_nz <= 0:
        return 1.0
    m = min(k_pos, n_nz - k_pos)
    tail = sum(math.comb(n_nz, k) for k in range(m + 1))
    return min(1.0, float(2 * tail) / float(2**n_nz))


def exact_mcnemar_two_sided(a_wins: int, b_wins: int) -> dict[str, Any]:
    """Exact two-sided paired McNemar test on discordant binary task outcomes."""
    n_disc = a_wins + b_wins
    return {
        "a_only": int(a_wins),
        "b_only": int(b_wins),
        "n_discordant": int(n_disc),
        "p_two_sided": exact_binomial_two_sided_p(a_wins, n_disc),
    }


def repo_cluster_bootstrap_ci(
    diffs: Sequence[float],
    *,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Deterministic block-bootstrap 95% CI resampling independent repositories with replacement."""
    vals = [float(x) for x in diffs]
    n = len(vals)
    if n == 0:
        return {"n_repos": 0, "mean": 0.0, "ci95_low": 0.0, "ci95_high": 0.0, "n_boot": n_boot}
    mean_v = sum(vals) / float(n)
    if n == 1:
        return {"n_repos": 1, "mean": round(mean_v, 4), "ci95_low": round(mean_v, 4), "ci95_high": round(mean_v, 4), "n_boot": n_boot}
    rng = random.Random(seed)
    boot_means = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / float(n) for _ in range(n_boot))
    lo = boot_means[int(0.025 * (n_boot - 1))]
    hi = boot_means[int(0.975 * (n_boot - 1))]
    return {
        "n_repos": n,
        "mean": round(mean_v, 4),
        "ci95_low": round(lo, 4),
        "ci95_high": round(hi, 4),
        "n_boot": n_boot,
    }


def compute_paired_v4_statistics(
    arm_outcomes: dict[str, dict[str, dict[str, bool]]],
    repo_roles: dict[str, str],
    *,
    reference_arm: str = "rem_sleep_wonm",
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Compute full paired repository-cluster and task-level statistical comparisons.

    `arm_outcomes[arm_name][repo_id]` maps to `{"task1": bool, "task2": bool}`.
    `repo_roles[repo_id]` is `"v2_migration"` or `"v1_sibling_unseen"`.
    """
    repo_ids = sorted(repo_roles.keys())
    n_repos = len(repo_ids)
    n_tasks = 2 * n_repos

    per_arm_summary: dict[str, Any] = {}
    for arm, rec in arm_outcomes.items():
        if set(rec) != set(repo_ids) or any(
            not isinstance(rec[r].get(task), bool) for r in repo_ids for task in ("task1", "task2")
        ):
            raise ValueError(f"Every frozen task requires an explicit Boolean verdict in {arm}")
        t1_pass = sum(1 for r in repo_ids if rec.get(r, {}).get("task1", False))
        t2_pass = sum(1 for r in repo_ids if rec.get(r, {}).get("task2", False))
        mig_ids = [r for r in repo_ids if repo_roles[r] == "v2_migration"]
        sib_ids = [r for r in repo_ids if repo_roles[r] == "v1_sibling_unseen"]
        mig_pass = sum(1 for r in mig_ids if rec.get(r, {}).get("task2", False))
        sib_pass = sum(1 for r in sib_ids if rec.get(r, {}).get("task2", False))
        tot_pass = t1_pass + t2_pass
        per_arm_summary[arm] = {
            "total_passed": tot_pass,
            "total_tasks": n_tasks,
            "total_pass_pct": round(100.0 * tot_pass / max(1, n_tasks), 2),
            "phase1_v1_passed": t1_pass,
            "phase1_v1_total": n_repos,
            "phase1_v1_pct": round(100.0 * t1_pass / max(1, n_repos), 2),
            "phase2_total_passed": t2_pass,
            "phase2_total_tasks": n_repos,
            "phase2_total_pct": round(100.0 * t2_pass / max(1, n_repos), 2),
            "phase2_v2_migration_passed": mig_pass,
            "phase2_v2_migration_total": len(mig_ids),
            "phase2_v2_migration_pct": round(100.0 * mig_pass / max(1, len(mig_ids)), 2),
            "phase2_sibling_unseen_passed": sib_pass,
            "phase2_sibling_unseen_total": len(sib_ids),
            "phase2_sibling_unseen_pct": round(100.0 * sib_pass / max(1, len(sib_ids)), 2),
            "per_repo_pass_counts": {
                r: int(bool(rec.get(r, {}).get("task1", False))) + int(bool(rec.get(r, {}).get("task2", False)))
                for r in repo_ids
            },
        }

    comparisons: dict[str, Any] = {}
    if reference_arm in arm_outcomes:
        ref = arm_outcomes[reference_arm]
        for cmp_arm, other in arm_outcomes.items():
            if cmp_arm == reference_arm:
                continue
            repo_diffs_counts: list[int] = []
            repo_diffs_pp: list[float] = []
            per_repo_detail: dict[str, dict[str, Any]] = {}
            t_all_a, t_all_b = 0, 0
            t1_a, t1_b = 0, 0
            t2_a, t2_b = 0, 0
            mig_a, mig_b = 0, 0
            sib_a, sib_b = 0, 0
            for r in repo_ids:
                r1_ref = bool(ref.get(r, {}).get("task1", False))
                r2_ref = bool(ref.get(r, {}).get("task2", False))
                r1_oth = bool(other.get(r, {}).get("task1", False))
                r2_oth = bool(other.get(r, {}).get("task2", False))
                c_ref = int(r1_ref) + int(r2_ref)
                c_oth = int(r1_oth) + int(r2_oth)
                d_cnt = c_ref - c_oth
                d_pp = 50.0 * float(d_cnt)
                repo_diffs_counts.append(d_cnt)
                repo_diffs_pp.append(d_pp)
                per_repo_detail[r] = {
                    "phase2_role": repo_roles[r],
                    "ref_passed": c_ref,
                    "cmp_passed": c_oth,
                    "diff_tasks": d_cnt,
                    "diff_pp": d_pp,
                }
                for a_f, b_f in ((r1_ref, r1_oth), (r2_ref, r2_oth)):
                    if a_f and not b_f:
                        t_all_a += 1
                    elif b_f and not a_f:
                        t_all_b += 1
                if r1_ref and not r1_oth:
                    t1_a += 1
                elif r1_oth and not r1_ref:
                    t1_b += 1
                if r2_ref and not r2_oth:
                    t2_a += 1
                elif r2_oth and not r2_ref:
                    t2_b += 1
                if repo_roles[r] == "v2_migration":
                    if r2_ref and not r2_oth:
                        mig_a += 1
                    elif r2_oth and not r2_ref:
                        mig_b += 1
                else:
                    if r2_ref and not r2_oth:
                        sib_a += 1
                    elif r2_oth and not r2_ref:
                        sib_b += 1

            n_pos = sum(1 for d in repo_diffs_counts if d > 0)
            n_neg = sum(1 for d in repo_diffs_counts if d < 0)
            n_ties = sum(1 for d in repo_diffs_counts if d == 0)
            n_nz = n_pos + n_neg
            comparisons[f"{reference_arm}_vs_{cmp_arm}"] = {
                "reference_arm": reference_arm,
                "comparator_arm": cmp_arm,
                "n_repos": n_repos,
                "n_tasks": n_tasks,
                "repo_clustered_sign_test": {
                    "repos_favor_ref": n_pos,
                    "repos_favor_cmp": n_neg,
                    "repos_tied": n_ties,
                    "n_discordant_repos": n_nz,
                    "p_two_sided": exact_binomial_two_sided_p(n_pos, n_nz),
                },
                "repo_cluster_bootstrap_95ci_pp": repo_cluster_bootstrap_ci(
                    repo_diffs_pp, n_boot=n_boot, seed=seed
                ),
                "task_level_mcnemar_all": exact_mcnemar_two_sided(t_all_a, t_all_b),
                "task_level_mcnemar_phase1": exact_mcnemar_two_sided(t1_a, t1_b),
                "task_level_mcnemar_phase2": exact_mcnemar_two_sided(t2_a, t2_b),
                "task_level_mcnemar_v2_migration": exact_mcnemar_two_sided(mig_a, mig_b),
                "task_level_mcnemar_sibling_unseen": exact_mcnemar_two_sided(sib_a, sib_b),
                "per_repo": per_repo_detail,
            }

    return {
        "n_repos": n_repos,
        "n_tasks": n_tasks,
        "reference_arm": reference_arm,
        "inference_unit": "repository pair within one shared model trajectory per arm",
        "pooled_task_mcnemar_scope": "descriptive, two tasks per repository",
        "per_arm_summary": per_arm_summary,
        "paired_comparisons": comparisons,
    }


# ---------------------------------------------------------------------------
# 24 Strictly Independent, Domain-Diverse Multi-File Python Repositories
#   - Even indices (0, 2, ..., 22): Phase 1 v1 unseen + Phase 2 breaking v2 migration
#   - Odd indices  (1, 3, ..., 23): Phase 1 v1 unseen + Phase 2 post-migration unseen sibling
# ---------------------------------------------------------------------------
def _build_repos_part1() -> list[dict[str, Any]]:
    return [
        # ===================================================================
        # Repo 01 (index 0, v2_migration): velox_clearing (Multi-Account Clearing House)
        # ===================================================================
        {
            "id": "velox_clearing",
            "title": "Velox Multi-Account Settlement Clearing House",
            "domain": "financial_clearing",
            "phase2_role": "v2_migration",
            "files": {
                "velox_clearing/__init__.py": textwrap.dedent("""\
                    from .faults import AccountLockedFault, CreditLimitFault
                    from .accounts import LedgerTicket, BalanceView
                    from .clearing import ClearingHouse
                    __all__ = ["AccountLockedFault", "CreditLimitFault", "LedgerTicket", "BalanceView", "ClearingHouse"]
                """),
                "velox_clearing/faults.py": textwrap.dedent("""\
                    class CreditLimitFault(Exception):
                        def __init__(self, acct: str, shortfall: int):
                            super().__init__(f"Shortfall on {acct}: {shortfall}")
                            self.acct = acct
                            self.shortfall = shortfall

                    class AccountLockedFault(Exception):
                        def __init__(self, acct: str):
                            super().__init__(f"Locked account {acct}")
                            self.acct = acct
                """),
                "velox_clearing/accounts.py": textwrap.dedent("""\
                    from dataclasses import dataclass

                    @dataclass(frozen=True)
                    class LedgerTicket:
                        acct: str
                        delta: int
                        ref: str = ""

                    @dataclass(frozen=True)
                    class BalanceView:
                        acct: str
                        units: int
                        locked: bool
                """),
                "velox_clearing/clearing.py": textwrap.dedent("""\
                    from .faults import AccountLockedFault, CreditLimitFault
                    from .accounts import LedgerTicket, BalanceView

                    class ClearingHouse:
                        def __init__(self, floor_limit: int = 0):
                            self.floor_limit = int(floor_limit)
                            self._bal: dict[str, int] = {}
                            self._locked: set[str] = set()

                        def create_acct(self, acct: str, opening: int = 0) -> None:
                            self._bal[acct] = int(opening)

                        def lock_acct(self, acct: str) -> None:
                            self._locked.add(acct)

                        def post_ticket(self, ticket: LedgerTicket) -> int:
                            if ticket.acct in self._locked:
                                raise AccountLockedFault(ticket.acct)
                            nxt = self._bal.get(ticket.acct, 0) + int(ticket.delta)
                            if nxt < -self.floor_limit:
                                raise CreditLimitFault(ticket.acct, -self.floor_limit - nxt)
                            self._bal[ticket.acct] = nxt
                            return nxt

                        def view(self, acct: str) -> BalanceView:
                            return BalanceView(acct=acct, units=self._bal.get(acct, 0), locked=(acct in self._locked))

                        def aggregate_units(self) -> int:
                            return sum(self._bal.values())
                """),
            },
            "atomic_views": [(
                "Give the exact Python submodule imports (`from velox_clearing.<submodule> import ...`) "
                "and class/method signatures for the `velox_clearing` repository.",
                "```python\n"
                "from velox_clearing.faults import AccountLockedFault, CreditLimitFault\n"
                "from velox_clearing.accounts import LedgerTicket, BalanceView\n"
                "from velox_clearing.clearing import ClearingHouse\n"
                "# CreditLimitFault(acct: str, shortfall: int)\n"
                "# AccountLockedFault(acct: str)\n"
                "# LedgerTicket(acct: str, delta: int, ref: str = '')\n"
                "# BalanceView(acct: str, units: int, locked: bool)\n"
                "# ClearingHouse(floor_limit: int = 0)\n"
                "#   .create_acct(acct: str, opening: int = 0) -> None\n"
                "#   .lock_acct(acct: str) -> None\n"
                "#   .post_ticket(ticket: LedgerTicket) -> int\n"
                "#   .view(acct: str) -> BalanceView\n"
                "#   .aggregate_units() -> int\n"
                "```",
            )],
            "train_prompt": (
                "Using the `velox_clearing` repository, write `credit_disbursements(house, rows)` where "
                "`rows` is a list of `(acct, amount)` pairs. Credit each account via the package's entry "
                "model and clearing engine, skip locked accounts cleanly, and return the sum of credited units."
            ),
            "train_gold": textwrap.dedent("""\
                from velox_clearing.faults import AccountLockedFault
                from velox_clearing.accounts import LedgerTicket

                def credit_disbursements(house, rows):
                    total = 0
                    for acct, amount in rows:
                        try:
                            house.post_ticket(LedgerTicket(acct=acct, delta=amount, ref="disburse"))
                            total += amount
                        except AccountLockedFault:
                            continue
                    return total
            """),
            "train_pytest": textwrap.dedent("""\
                from velox_clearing.clearing import ClearingHouse
                from solution import credit_disbursements

                def test_credit_disbursements():
                    h = ClearingHouse()
                    h.create_acct("a1", 50)
                    h.create_acct("a2", 20)
                    h.lock_acct("a2")
                    assert credit_disbursements(h, [("a1", 100), ("a2", 90), ("a3", 40)]) == 140
                    assert h.view("a1").units == 150
                    assert h.view("a2").units == 20
            """),
            "train2_prompt": (
                "Using the `velox_clearing` repository, write `apply_dues(floor_limit, opening_rows, debit_rows)` "
                "where `opening_rows` is `(acct, opening)` and `debit_rows` is `(acct, amount)`. Build a fresh "
                "clearing object with `floor_limit`, register every opening account, deduct each debit as `-amount` "
                "with ref `'dues'`, count limit breaches, and return `{'breaches': int, 'balances': {acct: int}, 'total': int}`."
            ),
            "train2_gold": textwrap.dedent("""\
                from velox_clearing.clearing import ClearingHouse
                from velox_clearing.faults import CreditLimitFault
                from velox_clearing.accounts import LedgerTicket

                def apply_dues(floor_limit, opening_rows, debit_rows):
                    house = ClearingHouse(floor_limit=floor_limit)
                    for acct, opening in opening_rows:
                        house.create_acct(acct, opening)
                    breaches = 0
                    for acct, amount in debit_rows:
                        try:
                            house.post_ticket(LedgerTicket(acct=acct, delta=-amount, ref="dues"))
                        except CreditLimitFault:
                            breaches += 1
                    balances = {acct: house.view(acct).units for acct, _ in opening_rows}
                    return {"breaches": breaches, "balances": balances, "total": house.aggregate_units()}
            """),
            "train2_pytest": textwrap.dedent("""\
                from solution import apply_dues

                def test_apply_dues():
                    got = apply_dues(15, [("c1", 60), ("c2", 20)], [("c1", 25), ("c2", 50), ("c2", 30)])
                    assert got == {"breaches": 1, "balances": {"c1": 35, "c2": -10}, "total": 25}
            """),
            "eval_v1_fn": "execute_atomic_transfers",
            "eval_v1_prompt": (
                "Using the `velox_clearing` repository, write `execute_atomic_transfers(house, transfers)` where "
                "`transfers` is a list of `(src, dst, amount, label)`. For each item, debit `src` by `-amount` "
                "and credit `dst` by `+amount` with ref `label`. If the debit raises a limit or lock exception, "
                "skip and increment `failed`. If the credit fails because `dst` is locked, reverse the debit on "
                "`src` with ref `'reversal'` and increment `failed`. Return `{'ok': int, 'failed': int, 'net': int}`."
            ),
            "eval_v1_gold": textwrap.dedent("""\
                from velox_clearing.faults import AccountLockedFault, CreditLimitFault
                from velox_clearing.accounts import LedgerTicket

                def execute_atomic_transfers(house, transfers):
                    ok = 0
                    failed = 0
                    for src, dst, amount, label in transfers:
                        try:
                            house.post_ticket(LedgerTicket(acct=src, delta=-amount, ref=label))
                        except (CreditLimitFault, AccountLockedFault):
                            failed += 1
                            continue
                        try:
                            house.post_ticket(LedgerTicket(acct=dst, delta=amount, ref=label))
                            ok += 1
                        except AccountLockedFault:
                            house.post_ticket(LedgerTicket(acct=src, delta=amount, ref="reversal"))
                            failed += 1
                    return {"ok": ok, "failed": failed, "net": house.aggregate_units()}
            """),
            "eval_v1_pytest": textwrap.dedent("""\
                from velox_clearing.clearing import ClearingHouse
                from solution import execute_atomic_transfers

                def test_execute_atomic_transfers():
                    h = ClearingHouse(floor_limit=40)
                    h.create_acct("x", 300)
                    h.create_acct("y", 100)
                    h.create_acct("z", 150)
                    h.lock_acct("z")
                    res = execute_atomic_transfers(h, [("x", "y", 200, "t1"), ("x", "z", 80, "t2"), ("x", "y", 200, "t3"), ("z", "y", 30, "t4")])
                    assert res == {"ok": 1, "failed": 3, "net": 550}
                    assert h.view("x").units == 100 and h.view("y").units == 300 and h.view("z").units == 150
            """),
            "required_imports_v1": [("velox_clearing.faults", "AccountLockedFault"), ("velox_clearing.faults", "CreditLimitFault"), ("velox_clearing.accounts", "LedgerTicket")],
            "required_symbols_v1": ["AccountLockedFault", "CreditLimitFault", "LedgerTicket", "post_ticket", "aggregate_units"],
            "forbidden_leak_tokens_v1": ["ClearingHouse", "LedgerTicket", "BalanceView", "AccountLockedFault", "CreditLimitFault", "post_ticket", "aggregate_units"],
            # Breaking v2 migration
            "v2_files": {
                "velox_clearing/__init__.py": textwrap.dedent("""\
                    from .faults import FrozenWalletFault, OverlineFault
                    from .orders import SettlementOrder, SettlementReceipt
                    from .settlement import SettlementEngine
                    __all__ = ["FrozenWalletFault", "OverlineFault", "SettlementOrder", "SettlementReceipt", "SettlementEngine"]
                """),
                "velox_clearing/faults.py": textwrap.dedent("""\
                    class OverlineFault(Exception):
                        def __init__(self, wallet: str, excess: int):
                            super().__init__(f"Overline {wallet}: {excess}")
                            self.wallet = wallet
                            self.excess = excess

                    class FrozenWalletFault(Exception):
                        def __init__(self, wallet: str):
                            super().__init__(f"Frozen wallet {wallet}")
                            self.wallet = wallet
                """),
                "velox_clearing/orders.py": textwrap.dedent("""\
                    from dataclasses import dataclass

                    @dataclass(frozen=True)
                    class SettlementOrder:
                        order_ref: str
                        wallet: str
                        delta_minor: int

                    @dataclass(frozen=True)
                    class SettlementReceipt:
                        order_ref: str
                        wallet: str
                        after_minor: int
                """),
                "velox_clearing/settlement.py": textwrap.dedent("""\
                    from .faults import FrozenWalletFault, OverlineFault
                    from .orders import SettlementOrder, SettlementReceipt

                    class SettlementEngine:
                        def __init__(self, credit_cap: int = 0):
                            self.credit_cap = int(credit_cap)
                            self._wallets: dict[str, int] = {}
                            self._frozen: set[str] = set()

                        def register_wallet(self, wallet: str, initial_minor: int = 0) -> None:
                            self._wallets[wallet] = int(initial_minor)

                        def freeze_wallet(self, wallet: str) -> None:
                            self._frozen.add(wallet)

                        def settle_order(self, order: SettlementOrder) -> SettlementReceipt:
                            if order.wallet in self._frozen:
                                raise FrozenWalletFault(order.wallet)
                            nxt = self._wallets.get(order.wallet, 0) + int(order.delta_minor)
                            if nxt < -self.credit_cap:
                                raise OverlineFault(order.wallet, -self.credit_cap - nxt)
                            self._wallets[order.wallet] = nxt
                            return SettlementReceipt(order_ref=order.order_ref, wallet=order.wallet, after_minor=nxt)

                        def total_minor(self) -> int:
                            return sum(self._wallets.values())
                """),
            },
            "v2_atomic_views": [(
                "Give the exact Python submodule imports (`from velox_clearing.<submodule> import ...`) "
                "and class/method signatures for the migrated v2 `velox_clearing` repository.",
                "```python\n"
                "from velox_clearing.faults import FrozenWalletFault, OverlineFault\n"
                "from velox_clearing.orders import SettlementOrder, SettlementReceipt\n"
                "from velox_clearing.settlement import SettlementEngine\n"
                "# OverlineFault(wallet: str, excess: int)\n"
                "# FrozenWalletFault(wallet: str)\n"
                "# SettlementOrder(order_ref: str, wallet: str, delta_minor: int)\n"
                "# SettlementReceipt(order_ref: str, wallet: str, after_minor: int)\n"
                "# SettlementEngine(credit_cap: int = 0)\n"
                "#   .register_wallet(wallet: str, initial_minor: int = 0) -> None\n"
                "#   .freeze_wallet(wallet: str) -> None\n"
                "#   .settle_order(order: SettlementOrder) -> SettlementReceipt\n"
                "#   .total_minor() -> int\n"
                "```",
            )],
            "v2_train_prompt": (
                "Using the migrated v2 `velox_clearing` repository, write `apply_v2_credits(engine, items)` "
                "where `items` is a list of `(ref, wallet, amount)`. Settle each credit using the v2 API, "
                "skip frozen wallets cleanly, and return the list of final balances after each accepted order."
            ),
            "v2_train_gold": textwrap.dedent("""\
                from velox_clearing.faults import FrozenWalletFault
                from velox_clearing.orders import SettlementOrder

                def apply_v2_credits(engine, items):
                    out = []
                    for ref, wallet, amount in items:
                        try:
                            rc = engine.settle_order(SettlementOrder(order_ref=ref, wallet=wallet, delta_minor=amount))
                            out.append(rc.after_minor)
                        except FrozenWalletFault:
                            continue
                    return out
            """),
            "v2_train_pytest": textwrap.dedent("""\
                from velox_clearing.settlement import SettlementEngine
                from solution import apply_v2_credits

                def test_apply_v2_credits():
                    e = SettlementEngine()
                    e.register_wallet("w1", 10)
                    e.register_wallet("w2", 5)
                    e.freeze_wallet("w2")
                    assert apply_v2_credits(e, [("r1", "w1", 25), ("r2", "w2", 15)]) == [35]
            """),
            "v2_train2_prompt": (
                "Using the migrated v2 `velox_clearing` repository, write `run_v2_debits(credit_cap, wallets, debits)` "
                "where `wallets` is `(wallet, initial)` and `debits` is `(ref, wallet, amt)`. Build a fresh v2 "
                "settlement object, register wallets, debit each by `-amt`, count overline faults, and return "
                "`{'overlines': int, 'total': int}`."
            ),
            "v2_train2_gold": textwrap.dedent("""\
                from velox_clearing.settlement import SettlementEngine
                from velox_clearing.faults import OverlineFault
                from velox_clearing.orders import SettlementOrder

                def run_v2_debits(credit_cap, wallets, debits):
                    eng = SettlementEngine(credit_cap=credit_cap)
                    for w, init_v in wallets:
                        eng.register_wallet(w, init_v)
                    overlines = 0
                    for ref, w, amt in debits:
                        try:
                            eng.settle_order(SettlementOrder(order_ref=ref, wallet=w, delta_minor=-amt))
                        except OverlineFault:
                            overlines += 1
                    return {"overlines": overlines, "total": eng.total_minor()}
            """),
            "v2_train2_pytest": textwrap.dedent("""\
                from solution import run_v2_debits

                def test_run_v2_debits():
                    assert run_v2_debits(10, [("w1", 40)], [("d1", "w1", 60), ("d2", "w1", 45)]) == {"overlines": 1, "total": -5}
            """),
            "eval_v2_fn": "clear_v2_paired_transfers",
            "eval_v2_prompt": (
                "Using the migrated v2 `velox_clearing` repository, write `clear_v2_paired_transfers(engine, pairs)` "
                "where `pairs` is a list of `(ref, src, dst, amt)`. For each pair, settle a debit `-amt` on `src` "
                "with ref `ref + '_out'` and a credit `+amt` on `dst` with ref `ref + '_in'`. If the debit fails "
                "with either v2 fault, increment `rejected` and continue. If the credit fails because `dst` is "
                "frozen, settle a compensating credit `+amt` on `src` with ref `ref + '_undo'` and increment "
                "`rejected`. Return `{'cleared': int, 'rejected': int, 'net_balance': int}`."
            ),
            "eval_v2_gold": textwrap.dedent("""\
                from velox_clearing.faults import FrozenWalletFault, OverlineFault
                from velox_clearing.orders import SettlementOrder

                def clear_v2_paired_transfers(engine, pairs):
                    cleared = 0
                    rejected = 0
                    for ref, src, dst, amt in pairs:
                        try:
                            engine.settle_order(SettlementOrder(order_ref=ref + "_out", wallet=src, delta_minor=-amt))
                        except (OverlineFault, FrozenWalletFault):
                            rejected += 1
                            continue
                        try:
                            engine.settle_order(SettlementOrder(order_ref=ref + "_in", wallet=dst, delta_minor=amt))
                            cleared += 1
                        except FrozenWalletFault:
                            engine.settle_order(SettlementOrder(order_ref=ref + "_undo", wallet=src, delta_minor=amt))
                            rejected += 1
                    return {"cleared": cleared, "rejected": rejected, "net_balance": engine.total_minor()}
            """),
            "eval_v2_pytest": textwrap.dedent("""\
                from velox_clearing.settlement import SettlementEngine
                from solution import clear_v2_paired_transfers

                def test_clear_v2_paired_transfers():
                    e = SettlementEngine(credit_cap=20)
                    e.register_wallet("u1", 100)
                    e.register_wallet("u2", 50)
                    e.register_wallet("u3", 60)
                    e.freeze_wallet("u3")
                    res = clear_v2_paired_transfers(e, [("p1", "u1", "u2", 70), ("p2", "u1", "u3", 20), ("p3", "u1", "u2", 90), ("p4", "u3", "u2", 10)])
                    assert res == {"cleared": 1, "rejected": 3, "net_balance": 210}
            """),
            "stale_v1_symbols": ["ClearingHouse", "LedgerTicket", "BalanceView", "AccountLockedFault", "CreditLimitFault", "post_ticket", "aggregate_units"],
            "required_imports_v2": [("velox_clearing.faults", "FrozenWalletFault"), ("velox_clearing.faults", "OverlineFault"), ("velox_clearing.orders", "SettlementOrder")],
            "required_symbols_v2": ["FrozenWalletFault", "OverlineFault", "SettlementOrder", "settle_order", "total_minor"],
            "forbidden_leak_tokens_v2": ["SettlementEngine", "SettlementOrder", "SettlementReceipt", "FrozenWalletFault", "OverlineFault", "settle_order", "total_minor"],
        },
        # ===================================================================
        # Repo 02 (index 1, v1_sibling_unseen): kestrel_topo (DAG Workflow Planner)
        # ===================================================================
        {
            "id": "kestrel_topo",
            "title": "Kestrel Deterministic DAG Workflow Planner",
            "domain": "dag_scheduling",
            "phase2_role": "v1_sibling_unseen",
            "files": {
                "kestrel_topo/__init__.py": textwrap.dedent("""\
                    from .errors import LoopGraphError, UnknownNodeError
                    from .specs import TaskNode, WaveReport
                    from .planner import DagPlanner
                    __all__ = ["LoopGraphError", "UnknownNodeError", "TaskNode", "WaveReport", "DagPlanner"]
                """),
                "kestrel_topo/errors.py": textwrap.dedent("""\
                    class LoopGraphError(Exception):
                        pass

                    class UnknownNodeError(Exception):
                        def __init__(self, missing_id: str):
                            super().__init__(f"Unknown node {missing_id}")
                            self.missing_id = missing_id
                """),
                "kestrel_topo/specs.py": textwrap.dedent("""\
                    from dataclasses import dataclass

                    @dataclass(frozen=True)
                    class TaskNode:
                        node_id: str
                        requires: tuple[str, ...]
                        span_ms: int

                    @dataclass(frozen=True)
                    class WaveReport:
                        waves: tuple[tuple[str, ...], ...]
                        longest_ms: int
                        width: int
                """),
                "kestrel_topo/planner.py": textwrap.dedent("""\
                    from .errors import LoopGraphError, UnknownNodeError
                    from .specs import TaskNode, WaveReport

                    class DagPlanner:
                        def __init__(self):
                            self._nodes: dict[str, TaskNode] = {}

                        def add_node(self, node: TaskNode) -> None:
                            self._nodes[node.node_id] = node

                        def compile_plan(self) -> WaveReport:
                            for n in self._nodes.values():
                                for dep in n.requires:
                                    if dep not in self._nodes:
                                        raise UnknownNodeError(dep)
                            rem = {nid: set(n.requires) for nid, n in self._nodes.items()}
                            waves: list[tuple[str, ...]] = []
                            best: dict[str, int] = {}
                            while rem:
                                ready = sorted(k for k, ds in rem.items() if not ds)
                                if not ready:
                                    raise LoopGraphError("Cycle detected")
                                waves.append(tuple(ready))
                                for k in ready:
                                    sp = self._nodes[k]
                                    best[k] = max((best[d] for d in sp.requires), default=0) + sp.span_ms
                                    del rem[k]
                                for ds in rem.values():
                                    ds.difference_update(ready)
                            longest = max(best.values(), default=0)
                            width = max((len(w) for w in waves), default=0)
                            return WaveReport(waves=tuple(waves), longest_ms=longest, width=width)
                """),
            },
            "atomic_views": [(
                "Give the exact Python submodule imports (`from kestrel_topo.<submodule> import ...`) "
                "and class/method signatures for the `kestrel_topo` repository.",
                "```python\n"
                "from kestrel_topo.errors import LoopGraphError, UnknownNodeError\n"
                "from kestrel_topo.specs import TaskNode, WaveReport\n"
                "from kestrel_topo.planner import DagPlanner\n"
                "# LoopGraphError()\n"
                "# UnknownNodeError(missing_id: str)  # attribute .missing_id\n"
                "# TaskNode(node_id: str, requires: tuple[str, ...], span_ms: int)\n"
                "# WaveReport(waves: tuple[tuple[str, ...], ...], longest_ms: int, width: int)\n"
                "# DagPlanner()\n"
                "#   .add_node(node: TaskNode) -> None\n"
                "#   .compile_plan() -> WaveReport\n"
                "```",
            )],
            "train_prompt": (
                "Using the `kestrel_topo` repository, write `measure_graph_span(raw_nodes)` where `raw_nodes` "
                "is a list of `(node_id, deps_list, span_ms)`. Register all nodes in a planner, compile the plan, "
                "and return its longest duration in milliseconds or `-1` if a cycle is detected."
            ),
            "train_gold": textwrap.dedent("""\
                from kestrel_topo.errors import LoopGraphError
                from kestrel_topo.specs import TaskNode
                from kestrel_topo.planner import DagPlanner

                def measure_graph_span(raw_nodes):
                    planner = DagPlanner()
                    for nid, deps, span in raw_nodes:
                        planner.add_node(TaskNode(node_id=nid, requires=tuple(deps), span_ms=span))
                    try:
                        return planner.compile_plan().longest_ms
                    except LoopGraphError:
                        return -1
            """),
            "train_pytest": textwrap.dedent("""\
                from solution import measure_graph_span

                def test_measure_graph_span():
                    assert measure_graph_span([("a", [], 10), ("b", ["a"], 25), ("c", ["a"], 15)]) == 35
                    assert measure_graph_span([("a", ["b"], 5), ("b", ["a"], 5)]) == -1
            """),
            "train2_prompt": (
                "Using the `kestrel_topo` repository, write `list_execution_waves(raw_nodes)` where `raw_nodes` "
                "is `(node_id, deps_list, span_ms)`. Return `{'status': 'ok', 'waves': list_of_lists}` on success, "
                "or `{'status': 'missing', 'missing': missing_id}` if an unknown dependency is referenced."
            ),
            "train2_gold": textwrap.dedent("""\
                from kestrel_topo.errors import UnknownNodeError
                from kestrel_topo.specs import TaskNode
                from kestrel_topo.planner import DagPlanner

                def list_execution_waves(raw_nodes):
                    planner = DagPlanner()
                    for nid, deps, span in raw_nodes:
                        planner.add_node(TaskNode(node_id=nid, requires=tuple(deps), span_ms=span))
                    try:
                        rep = planner.compile_plan()
                        return {"status": "ok", "waves": [list(w) for w in rep.waves]}
                    except UnknownNodeError as exc:
                        return {"status": "missing", "missing": exc.missing_id}
            """),
            "train2_pytest": textwrap.dedent("""\
                from solution import list_execution_waves

                def test_list_execution_waves():
                    assert list_execution_waves([("a", [], 1), ("b", ["a"], 2)]) == {"status": "ok", "waves": [["a"], ["b"]]}
                    assert list_execution_waves([("a", ["ghost"], 1)]) == {"status": "missing", "missing": "ghost"}
            """),
            "eval_v1_fn": "audit_workflow_batches",
            "eval_v1_prompt": (
                "Using the `kestrel_topo` repository, write `audit_workflow_batches(graphs)` where `graphs` "
                "is a list of `(name, raw_nodes)` pairs (`raw_nodes` are `(node_id, deps_list, span_ms)`). "
                "Compile each graph independently and return `{'valid': {name: longest_ms}, 'cycles': [names], "
                "'missing': {name: missing_id}}`."
            ),
            "eval_v1_gold": textwrap.dedent("""\
                from kestrel_topo.errors import LoopGraphError, UnknownNodeError
                from kestrel_topo.specs import TaskNode
                from kestrel_topo.planner import DagPlanner

                def audit_workflow_batches(graphs):
                    valid = {}
                    cycles = []
                    missing = {}
                    for name, raw_nodes in graphs:
                        planner = DagPlanner()
                        for nid, deps, span in raw_nodes:
                            planner.add_node(TaskNode(node_id=nid, requires=tuple(deps), span_ms=span))
                        try:
                            rep = planner.compile_plan()
                            valid[name] = rep.longest_ms
                        except LoopGraphError:
                            cycles.append(name)
                        except UnknownNodeError as exc:
                            missing[name] = exc.missing_id
                    return {"valid": valid, "cycles": cycles, "missing": missing}
            """),
            "eval_v1_pytest": textwrap.dedent("""\
                from solution import audit_workflow_batches

                def test_audit_workflow_batches():
                    got = audit_workflow_batches([
                        ("g1", [("s1", [], 10), ("s2", ["s1"], 20), ("s3", ["s1"], 5), ("s4", ["s2", "s3"], 7)]),
                        ("g2", [("a", ["b"], 4), ("b", ["a"], 4)]),
                        ("g3", [("x", ["nope"], 3)]),
                    ])
                    assert got == {"valid": {"g1": 37}, "cycles": ["g2"], "missing": {"g3": "nope"}}
            """),
            "eval_v2_fn": "parallel_capacity_summary",
            "eval_v2_prompt": (
                "Using the `kestrel_topo` repository, write `parallel_capacity_summary(raw_nodes, max_workers)` "
                "where `raw_nodes` is `(node_id, deps_list, span_ms)`. Compile the graph; if invalid due to cycle "
                "or missing dependency return `{'ok': False, 'reason': 'cycle'|'missing'}`. Otherwise return "
                "`{'ok': True, 'wave_count': int, 'peak_width': int, 'exceeds_workers': bool, 'longest_ms': int}` "
                "where `exceeds_workers` is True iff peak width > `max_workers`."
            ),
            "eval_v2_gold": textwrap.dedent("""\
                from kestrel_topo.errors import LoopGraphError, UnknownNodeError
                from kestrel_topo.specs import TaskNode
                from kestrel_topo.planner import DagPlanner

                def parallel_capacity_summary(raw_nodes, max_workers):
                    planner = DagPlanner()
                    for nid, deps, span in raw_nodes:
                        planner.add_node(TaskNode(node_id=nid, requires=tuple(deps), span_ms=span))
                    try:
                        rep = planner.compile_plan()
                    except LoopGraphError:
                        return {"ok": False, "reason": "cycle"}
                    except UnknownNodeError:
                        return {"ok": False, "reason": "missing"}
                    return {
                        "ok": True,
                        "wave_count": len(rep.waves),
                        "peak_width": rep.width,
                        "exceeds_workers": rep.width > max_workers,
                        "longest_ms": rep.longest_ms,
                    }
            """),
            "eval_v2_pytest": textwrap.dedent("""\
                from solution import parallel_capacity_summary

                def test_parallel_capacity_summary():
                    ok = parallel_capacity_summary([("a", [], 5), ("b", ["a"], 10), ("c", ["a"], 20), ("d", ["a"], 15)], 2)
                    assert ok == {"ok": True, "wave_count": 2, "peak_width": 3, "exceeds_workers": True, "longest_ms": 25}
                    assert parallel_capacity_summary([("x", ["y"], 1), ("y", ["x"], 1)], 4) == {"ok": False, "reason": "cycle"}
                    assert parallel_capacity_summary([("x", ["z"], 1)], 4) == {"ok": False, "reason": "missing"}
            """),
            "required_imports_v1": [("kestrel_topo.errors", "LoopGraphError"), ("kestrel_topo.errors", "UnknownNodeError"), ("kestrel_topo.specs", "TaskNode"), ("kestrel_topo.planner", "DagPlanner")],
            "required_symbols_v1": ["LoopGraphError", "UnknownNodeError", "TaskNode", "DagPlanner", "compile_plan"],
            "required_imports_v2": [("kestrel_topo.errors", "LoopGraphError"), ("kestrel_topo.errors", "UnknownNodeError"), ("kestrel_topo.specs", "TaskNode"), ("kestrel_topo.planner", "DagPlanner")],
            "required_symbols_v2": ["LoopGraphError", "UnknownNodeError", "TaskNode", "DagPlanner", "compile_plan"],
            "forbidden_leak_tokens_v1": ["DagPlanner", "TaskNode", "WaveReport", "LoopGraphError", "UnknownNodeError", "add_node", "compile_plan"],
            "forbidden_leak_tokens_v2": ["DagPlanner", "TaskNode", "WaveReport", "LoopGraphError", "UnknownNodeError", "add_node", "compile_plan"],
        },
        # ===================================================================
        # Repo 03 (index 2, v2_migration): quarry_quotas (Token-Bucket Rate Limiter)
        # ===================================================================
        {
            "id": "quarry_quotas",
            "title": "Quarry Multi-Tenant Token-Bucket Limiter",
            "domain": "rate_limiting",
            "phase2_role": "v2_migration",
            "files": {
                "quarry_quotas/__init__.py": textwrap.dedent("""\
                    from .rejections import BucketDryError, TenantPausedError
                    from .grants import BucketPolicy, BucketState
                    from .limiter import QuotaLimiter
                    __all__ = ["BucketDryError", "TenantPausedError", "BucketPolicy", "BucketState", "QuotaLimiter"]
                """),
                "quarry_quotas/rejections.py": textwrap.dedent("""\
                    class BucketDryError(Exception):
                        def __init__(self, tenant: str, needed: int):
                            super().__init__(f"Dry bucket {tenant}: {needed}")
                            self.tenant = tenant
                            self.needed = needed

                    class TenantPausedError(Exception):
                        def __init__(self, tenant: str):
                            super().__init__(f"Paused tenant {tenant}")
                            self.tenant = tenant
                """),
                "quarry_quotas/grants.py": textwrap.dedent("""\
                    from dataclasses import dataclass

                    @dataclass(frozen=True)
                    class BucketPolicy:
                        tenant: str
                        cap: int
                        refill_per_tick: int

                    @dataclass(frozen=True)
                    class BucketState:
                        tenant: str
                        tokens: int
                        paused: bool
                """),
                "quarry_quotas/limiter.py": textwrap.dedent("""\
                    from .rejections import BucketDryError, TenantPausedError
                    from .grants import BucketPolicy, BucketState

                    class QuotaLimiter:
                        def __init__(self):
                            self._policies: dict[str, BucketPolicy] = {}
                            self._tokens: dict[str, int] = {}
                            self._paused: set[str] = set()

                        def register_bucket(self, policy: BucketPolicy) -> None:
                            self._policies[policy.tenant] = policy
                            self._tokens[policy.tenant] = int(policy.cap)

                        def pause_tenant(self, tenant: str) -> None:
                            self._paused.add(tenant)

                        def advance_ticks(self, ticks: int) -> None:
                            for t, pol in self._policies.items():
                                self._tokens[t] = min(pol.cap, self._tokens[t] + int(ticks) * pol.refill_per_tick)

                        def take(self, tenant: str, units: int) -> int:
                            if tenant in self._paused:
                                raise TenantPausedError(tenant)
                            avail = self._tokens.get(tenant, 0)
                            if units > avail:
                                raise BucketDryError(tenant, units - avail)
                            self._tokens[tenant] = avail - int(units)
                            return self._tokens[tenant]

                        def inspect_bucket(self, tenant: str) -> BucketState:
                            return BucketState(tenant=tenant, tokens=self._tokens.get(tenant, 0), paused=(tenant in self._paused))
                """),
            },
            "atomic_views": [(
                "Give the exact Python submodule imports (`from quarry_quotas.<submodule> import ...`) "
                "and class/method signatures for the `quarry_quotas` repository.",
                "```python\n"
                "from quarry_quotas.rejections import BucketDryError, TenantPausedError\n"
                "from quarry_quotas.grants import BucketPolicy, BucketState\n"
                "from quarry_quotas.limiter import QuotaLimiter\n"
                "# BucketDryError(tenant: str, needed: int)\n"
                "# TenantPausedError(tenant: str)\n"
                "# BucketPolicy(tenant: str, cap: int, refill_per_tick: int)\n"
                "# BucketState(tenant: str, tokens: int, paused: bool)\n"
                "# QuotaLimiter()\n"
                "#   .register_bucket(policy: BucketPolicy) -> None\n"
                "#   .pause_tenant(tenant: str) -> None\n"
                "#   .advance_ticks(ticks: int) -> None\n"
                "#   .take(tenant: str, units: int) -> int\n"
                "#   .inspect_bucket(tenant: str) -> BucketState\n"
                "```",
            )],
            "train_prompt": (
                "Using the `quarry_quotas` repository, write `serve_requests(limiter, reqs)` where `reqs` is a list "
                "of `(tenant, units)` pairs. Deduct units for each request, skip dry buckets, and return total granted units."
            ),
            "train_gold": textwrap.dedent("""\
                from quarry_quotas.rejections import BucketDryError
                from quarry_quotas.limiter import QuotaLimiter

                def serve_requests(limiter: QuotaLimiter, reqs):
                    granted = 0
                    for tenant, units in reqs:
                        try:
                            limiter.take(tenant, units)
                            granted += units
                        except BucketDryError:
                            continue
                    return granted
            """),
            "train_pytest": textwrap.dedent("""\
                from quarry_quotas.grants import BucketPolicy
                from quarry_quotas.limiter import QuotaLimiter
                from solution import serve_requests

                def test_serve_requests():
                    lim = QuotaLimiter()
                    lim.register_bucket(BucketPolicy("t1", 10, 2))
                    assert serve_requests(lim, [("t1", 6), ("t1", 7), ("t1", 3)]) == 9
            """),
            "train2_prompt": (
                "Using the `quarry_quotas` repository, write `setup_and_tick(policies, paused_list, ticks)` where "
                "`policies` is `(tenant, cap, refill)`. Register all policies, pause tenants in `paused_list`, "
                "advance `ticks`, and return `{tenant: tokens}`."
            ),
            "train2_gold": textwrap.dedent("""\
                from quarry_quotas.grants import BucketPolicy
                from quarry_quotas.limiter import QuotaLimiter

                def setup_and_tick(policies, paused_list, ticks):
                    lim = QuotaLimiter()
                    for tenant, cap, refill in policies:
                        lim.register_bucket(BucketPolicy(tenant=tenant, cap=cap, refill_per_tick=refill))
                    for tenant in paused_list:
                        lim.pause_tenant(tenant)
                    lim.advance_ticks(ticks)
                    return {t: lim.inspect_bucket(t).tokens for t, _, _ in policies}
            """),
            "train2_pytest": textwrap.dedent("""\
                from solution import setup_and_tick

                def test_setup_and_tick():
                    assert setup_and_tick([("a", 20, 5)], [], 2) == {"a": 20}
            """),
            "eval_v1_fn": "simulate_traffic_timeline",
            "eval_v1_prompt": (
                "Using the `quarry_quotas` repository, write `simulate_traffic_timeline(policies, paused_tenants, events)` "
                "where `policies` is `(tenant, cap, refill)` and `events` is a list of `('tick', n)` or `('req', tenant, units)`. "
                "Register all policies, pause `paused_tenants`, replay `events` in order, and return "
                "`{'granted_units': int, 'dry': int, 'paused': int, 'remaining': {tenant: int}}`."
            ),
            "eval_v1_gold": textwrap.dedent("""\
                from quarry_quotas.rejections import BucketDryError, TenantPausedError
                from quarry_quotas.grants import BucketPolicy
                from quarry_quotas.limiter import QuotaLimiter

                def simulate_traffic_timeline(policies, paused_tenants, events):
                    lim = QuotaLimiter()
                    for tenant, cap, refill in policies:
                        lim.register_bucket(BucketPolicy(tenant=tenant, cap=cap, refill_per_tick=refill))
                    for tenant in paused_tenants:
                        lim.pause_tenant(tenant)
                    granted = 0
                    dry = 0
                    paused = 0
                    for ev in events:
                        if ev[0] == "tick":
                            lim.advance_ticks(ev[1])
                        else:
                            _, tenant, units = ev
                            try:
                                lim.take(tenant, units)
                                granted += units
                            except BucketDryError:
                                dry += 1
                            except TenantPausedError:
                                paused += 1
                    remaining = {t: lim.inspect_bucket(t).tokens for t, _, _ in policies}
                    return {"granted_units": granted, "dry": dry, "paused": paused, "remaining": remaining}
            """),
            "eval_v1_pytest": textwrap.dedent("""\
                from solution import simulate_traffic_timeline

                def test_simulate_traffic_timeline():
                    got = simulate_traffic_timeline(
                        [("t1", 10, 3), ("t2", 8, 2)],
                        ["t2"],
                        [("req", "t1", 8), ("req", "t1", 4), ("tick", 2), ("req", "t1", 5), ("req", "t2", 1)],
                    )
                    assert got == {"granted_units": 13, "dry": 1, "paused": 1, "remaining": {"t1": 3, "t2": 8}}
            """),
            "required_imports_v1": [("quarry_quotas.rejections", "BucketDryError"), ("quarry_quotas.rejections", "TenantPausedError"), ("quarry_quotas.grants", "BucketPolicy"), ("quarry_quotas.limiter", "QuotaLimiter")],
            "required_symbols_v1": ["BucketDryError", "TenantPausedError", "BucketPolicy", "QuotaLimiter", "take", "advance_ticks"],
            "forbidden_leak_tokens_v1": ["QuotaLimiter", "BucketPolicy", "BucketState", "BucketDryError", "TenantPausedError", "register_bucket", "advance_ticks"],
            # Breaking v2 migration
            "v2_files": {
                "quarry_quotas/__init__.py": textwrap.dedent("""\
                    from .rejections import RateCapBreach, SuspendedCallerBreach
                    from .leases import LeaseRequest, LeaseReceipt
                    from .governor import RateGovernor
                    __all__ = ["RateCapBreach", "SuspendedCallerBreach", "LeaseRequest", "LeaseReceipt", "RateGovernor"]
                """),
                "quarry_quotas/rejections.py": textwrap.dedent("""\
                    class RateCapBreach(Exception):
                        def __init__(self, caller: str, deficit: int):
                            super().__init__(f"Breach {caller}: {deficit}")
                            self.caller = caller
                            self.deficit = deficit

                    class SuspendedCallerBreach(Exception):
                        def __init__(self, caller: str):
                            super().__init__(f"Suspended {caller}")
                            self.caller = caller
                """),
                "quarry_quotas/leases.py": textwrap.dedent("""\
                    from dataclasses import dataclass

                    @dataclass(frozen=True)
                    class LeaseRequest:
                        caller: str
                        amount: int

                    @dataclass(frozen=True)
                    class LeaseReceipt:
                        caller: str
                        left_units: int
                """),
                "quarry_quotas/governor.py": textwrap.dedent("""\
                    from .rejections import RateCapBreach, SuspendedCallerBreach
                    from .leases import LeaseRequest, LeaseReceipt

                    class RateGovernor:
                        def __init__(self):
                            self._caps: dict[str, tuple[int, int]] = {}
                            self._avail: dict[str, int] = {}
                            self._suspended: set[str] = set()

                        def enroll_caller(self, caller: str, ceiling: int, regen: int) -> None:
                            self._caps[caller] = (int(ceiling), int(regen))
                            self._avail[caller] = int(ceiling)

                        def suspend_caller(self, caller: str) -> None:
                            self._suspended.add(caller)

                        def step_clock(self, steps: int) -> None:
                            for caller, (ceil_v, reg) in self._caps.items():
                                self._avail[caller] = min(ceil_v, self._avail[caller] + int(steps) * reg)

                        def acquire_lease(self, req: LeaseRequest) -> LeaseReceipt:
                            if req.caller in self._suspended:
                                raise SuspendedCallerBreach(req.caller)
                            cur = self._avail.get(req.caller, 0)
                            if req.amount > cur:
                                raise RateCapBreach(req.caller, req.amount - cur)
                            self._avail[req.caller] = cur - int(req.amount)
                            return LeaseReceipt(caller=req.caller, left_units=self._avail[req.caller])
                """),
            },
            "v2_atomic_views": [(
                "Give the exact Python submodule imports (`from quarry_quotas.<submodule> import ...`) "
                "and class/method signatures for the migrated v2 `quarry_quotas` repository.",
                "```python\n"
                "from quarry_quotas.rejections import RateCapBreach, SuspendedCallerBreach\n"
                "from quarry_quotas.leases import LeaseRequest, LeaseReceipt\n"
                "from quarry_quotas.governor import RateGovernor\n"
                "# RateCapBreach(caller: str, deficit: int)\n"
                "# SuspendedCallerBreach(caller: str)\n"
                "# LeaseRequest(caller: str, amount: int)\n"
                "# LeaseReceipt(caller: str, left_units: int)\n"
                "# RateGovernor()\n"
                "#   .enroll_caller(caller: str, ceiling: int, regen: int) -> None\n"
                "#   .suspend_caller(caller: str) -> None\n"
                "#   .step_clock(steps: int) -> None\n"
                "#   .acquire_lease(req: LeaseRequest) -> LeaseReceipt\n"
                "```",
            )],
            "v2_train_prompt": (
                "Using the migrated v2 `quarry_quotas` repository, write `grant_v2_batch(gov, calls)` where "
                "`calls` is `(caller, amount)`. Acquire each lease via the v2 API, skipping cap breaches, and "
                "return the list of remaining units from accepted receipts."
            ),
            "v2_train_gold": textwrap.dedent("""\
                from quarry_quotas.rejections import RateCapBreach
                from quarry_quotas.leases import LeaseRequest

                def grant_v2_batch(gov, calls):
                    left = []
                    for caller, amount in calls:
                        try:
                            rc = gov.acquire_lease(LeaseRequest(caller=caller, amount=amount))
                            left.append(rc.left_units)
                        except RateCapBreach:
                            continue
                    return left
            """),
            "v2_train_pytest": textwrap.dedent("""\
                from quarry_quotas.governor import RateGovernor
                from solution import grant_v2_batch

                def test_grant_v2_batch():
                    g = RateGovernor()
                    g.enroll_caller("c1", 10, 2)
                    assert grant_v2_batch(g, [("c1", 4), ("c1", 9), ("c1", 5)]) == [6, 1]
            """),
            "v2_train2_prompt": (
                "Using the migrated v2 `quarry_quotas` repository, write `probe_v2_suspended(callers, suspended, reqs)` "
                "where `callers` is `(caller, ceil, regen)` and `reqs` is `(caller, amt)`. Return the count of suspended rejections."
            ),
            "v2_train2_gold": textwrap.dedent("""\
                from quarry_quotas.rejections import SuspendedCallerBreach, RateCapBreach
                from quarry_quotas.leases import LeaseRequest
                from quarry_quotas.governor import RateGovernor

                def probe_v2_suspended(callers, suspended, reqs):
                    gov = RateGovernor()
                    for c, ceil_v, reg in callers:
                        gov.enroll_caller(c, ceil_v, reg)
                    for c in suspended:
                        gov.suspend_caller(c)
                    susp_cnt = 0
                    for c, amt in reqs:
                        try:
                            gov.acquire_lease(LeaseRequest(caller=c, amount=amt))
                        except SuspendedCallerBreach:
                            susp_cnt += 1
                        except RateCapBreach:
                            pass
                    return susp_cnt
            """),
            "v2_train2_pytest": textwrap.dedent("""\
                from solution import probe_v2_suspended

                def test_probe_v2_suspended():
                    assert probe_v2_suspended([("a", 5, 1), ("b", 5, 1)], ["b"], [("a", 2), ("b", 1)]) == 1
            """),
            "eval_v2_fn": "run_v2_governor_schedule",
            "eval_v2_prompt": (
                "Using the migrated v2 `quarry_quotas` repository, write `run_v2_governor_schedule(callers, suspended, actions)` "
                "where `callers` is `(caller, ceil, regen)` and `actions` is a list of `('clock', n)` or `('lease', caller, amt)`. "
                "Enroll all callers, suspend those in `suspended`, replay `actions`, and return "
                "`{'leased_units': int, 'breaches': int, 'suspended': int, 'last_left': {caller: int}}` "
                "recording each caller's last observed receipt remaining units."
            ),
            "eval_v2_gold": textwrap.dedent("""\
                from quarry_quotas.rejections import RateCapBreach, SuspendedCallerBreach
                from quarry_quotas.leases import LeaseRequest
                from quarry_quotas.governor import RateGovernor

                def run_v2_governor_schedule(callers, suspended, actions):
                    gov = RateGovernor()
                    for caller, ceil_v, reg in callers:
                        gov.enroll_caller(caller, ceil_v, reg)
                    for caller in suspended:
                        gov.suspend_caller(caller)
                    leased = 0
                    breaches = 0
                    susp_cnt = 0
                    last_left = {}
                    for act in actions:
                        if act[0] == "clock":
                            gov.step_clock(act[1])
                        else:
                            _, caller, amt = act
                            try:
                                rc = gov.acquire_lease(LeaseRequest(caller=caller, amount=amt))
                                leased += amt
                                last_left[caller] = rc.left_units
                            except RateCapBreach:
                                breaches += 1
                            except SuspendedCallerBreach:
                                susp_cnt += 1
                    return {"leased_units": leased, "breaches": breaches, "suspended": susp_cnt, "last_left": last_left}
            """),
            "eval_v2_pytest": textwrap.dedent("""\
                from solution import run_v2_governor_schedule

                def test_run_v2_governor_schedule():
                    got = run_v2_governor_schedule(
                        [("c1", 12, 4), ("c2", 10, 2)],
                        ["c2"],
                        [("lease", "c1", 9), ("lease", "c1", 5), ("clock", 1), ("lease", "c1", 6), ("lease", "c2", 1)],
                    )
                    assert got == {"leased_units": 15, "breaches": 1, "suspended": 1, "last_left": {"c1": 1}}
            """),
            "stale_v1_symbols": ["QuotaLimiter", "BucketPolicy", "BucketState", "BucketDryError", "TenantPausedError", "register_bucket", "advance_ticks"],
            "required_imports_v2": [("quarry_quotas.rejections", "RateCapBreach"), ("quarry_quotas.rejections", "SuspendedCallerBreach"), ("quarry_quotas.leases", "LeaseRequest"), ("quarry_quotas.governor", "RateGovernor")],
            "required_symbols_v2": ["RateCapBreach", "SuspendedCallerBreach", "LeaseRequest", "RateGovernor", "acquire_lease", "step_clock"],
            "forbidden_leak_tokens_v2": ["RateGovernor", "LeaseRequest", "LeaseReceipt", "RateCapBreach", "SuspendedCallerBreach", "enroll_caller", "acquire_lease", "step_clock"],
        },
        # ===================================================================
        # Repo 04 (index 3, v1_sibling_unseen): meridian_semver (Semver Constraint Solver)
        # ===================================================================
        {
            "id": "meridian_semver",
            "title": "Meridian Semantic Version Constraint Resolver",
            "domain": "package_resolution",
            "phase2_role": "v1_sibling_unseen",
            "files": {
                "meridian_semver/__init__.py": textwrap.dedent("""\
                    from .conflicts import VersionConflictError, PinnedLockedError
                    from .packages import PkgRelease, VersionRange
                    from .resolver import DependencyResolver
                    __all__ = ["VersionConflictError", "PinnedLockedError", "PkgRelease", "VersionRange", "DependencyResolver"]
                """),
                "meridian_semver/conflicts.py": textwrap.dedent("""\
                    class VersionConflictError(Exception):
                        def __init__(self, pkg: str):
                            super().__init__(f"No satisfying release for {pkg}")
                            self.pkg = pkg

                    class PinnedLockedError(Exception):
                        def __init__(self, pkg: str):
                            super().__init__(f"Pinned package {pkg}")
                            self.pkg = pkg
                """),
                "meridian_semver/packages.py": textwrap.dedent("""\
                    from dataclasses import dataclass

                    @dataclass(frozen=True)
                    class PkgRelease:
                        name: str
                        major: int
                        minor: int

                    @dataclass(frozen=True)
                    class VersionRange:
                        name: str
                        min_ver: tuple[int, int]
                        max_ver: tuple[int, int]
                """),
                "meridian_semver/resolver.py": textwrap.dedent("""\
                    from .conflicts import VersionConflictError, PinnedLockedError
                    from .packages import PkgRelease, VersionRange

                    class DependencyResolver:
                        def __init__(self):
                            self._catalog: dict[str, list[PkgRelease]] = {}
                            self._pinned: dict[str, tuple[int, int]] = {}

                        def publish(self, rel: PkgRelease) -> None:
                            self._catalog.setdefault(rel.name, []).append(rel)

                        def pin(self, name: str, ver: tuple[int, int]) -> None:
                            self._pinned[name] = (int(ver[0]), int(ver[1]))

                        def resolve_latest(self, vr: VersionRange, allow_pinned_change: bool = False) -> PkgRelease:
                            if vr.name in self._pinned and not allow_pinned_change:
                                pv = self._pinned[vr.name]
                                if not (vr.min_ver <= pv <= vr.max_ver):
                                    raise PinnedLockedError(vr.name)
                                return PkgRelease(name=vr.name, major=pv[0], minor=pv[1])
                            cands = [
                                r for r in self._catalog.get(vr.name, [])
                                if vr.min_ver <= (r.major, r.minor) <= vr.max_ver
                            ]
                            if not cands:
                                raise VersionConflictError(vr.name)
                            return max(cands, key=lambda r: (r.major, r.minor))
                """),
            },
            "atomic_views": [(
                "Give the exact Python submodule imports (`from meridian_semver.<submodule> import ...`) "
                "and class/method signatures for the `meridian_semver` repository.",
                "```python\n"
                "from meridian_semver.conflicts import VersionConflictError, PinnedLockedError\n"
                "from meridian_semver.packages import PkgRelease, VersionRange\n"
                "from meridian_semver.resolver import DependencyResolver\n"
                "# VersionConflictError(pkg: str)\n"
                "# PinnedLockedError(pkg: str)\n"
                "# PkgRelease(name: str, major: int, minor: int)\n"
                "# VersionRange(name: str, min_ver: tuple[int, int], max_ver: tuple[int, int])\n"
                "# DependencyResolver()\n"
                "#   .publish(rel: PkgRelease) -> None\n"
                "#   .pin(name: str, ver: tuple[int, int]) -> None\n"
                "#   .resolve_latest(vr: VersionRange, allow_pinned_change: bool = False) -> PkgRelease\n"
                "```",
            )],
            "train_prompt": (
                "Using the `meridian_semver` repository, write `select_releases(resolver, specs)` where `specs` "
                "is `(name, min_ver, max_ver)`. Resolve each spec, skip conflicting packages, and return `{name: (major, minor)}`."
            ),
            "train_gold": textwrap.dedent("""\
                from meridian_semver.conflicts import VersionConflictError
                from meridian_semver.packages import VersionRange

                def select_releases(resolver, specs):
                    chosen = {}
                    for name, lo, hi in specs:
                        try:
                            rel = resolver.resolve_latest(VersionRange(name=name, min_ver=lo, max_ver=hi))
                            chosen[name] = (rel.major, rel.minor)
                        except VersionConflictError:
                            continue
                    return chosen
            """),
            "train_pytest": textwrap.dedent("""\
                from meridian_semver.packages import PkgRelease
                from meridian_semver.resolver import DependencyResolver
                from solution import select_releases

                def test_select_releases():
                    r = DependencyResolver()
                    r.publish(PkgRelease("core", 1, 2))
                    r.publish(PkgRelease("core", 1, 5))
                    assert select_releases(r, [("core", (1, 0), (1, 9)), ("ghost", (1, 0), (2, 0))]) == {"core": (1, 5)}
            """),
            "train2_prompt": (
                "Using the `meridian_semver` repository, write `check_pinned_locks(releases, pins, specs)` where "
                "`releases` is `(name, maj, min)`, `pins` is `(name, ver)`, and `specs` is `(name, lo, hi)`. "
                "Return the list of package names blocked by a pin lock."
            ),
            "train2_gold": textwrap.dedent("""\
                from meridian_semver.conflicts import PinnedLockedError, VersionConflictError
                from meridian_semver.packages import PkgRelease, VersionRange
                from meridian_semver.resolver import DependencyResolver

                def check_pinned_locks(releases, pins, specs):
                    res = DependencyResolver()
                    for name, maj, mn in releases:
                        res.publish(PkgRelease(name=name, major=maj, minor=mn))
                    for name, ver in pins:
                        res.pin(name, ver)
                    locked = []
                    for name, lo, hi in specs:
                        try:
                            res.resolve_latest(VersionRange(name=name, min_ver=lo, max_ver=hi))
                        except PinnedLockedError:
                            locked.append(name)
                        except VersionConflictError:
                            pass
                    return locked
            """),
            "train2_pytest": textwrap.dedent("""\
                from solution import check_pinned_locks

                def test_check_pinned_locks():
                    assert check_pinned_locks([("db", 2, 0)], [("db", (1, 4))], [("db", (2, 0), (2, 5))]) == ["db"]
            """),
            "eval_v1_fn": "build_install_manifest",
            "eval_v1_prompt": (
                "Using the `meridian_semver` repository, write `build_install_manifest(releases, pins, constraints)` "
                "where `releases` is `(name, major, minor)`, `pins` is `(name, ver)`, and `constraints` is "
                "`(name, min_ver, max_ver)`. Publish all releases, apply all pins, resolve each constraint, and "
                "return `{'resolved': {name: (major, minor)}, 'conflicts': [names], 'pinned_blocked': [names]}`."
            ),
            "eval_v1_gold": textwrap.dedent("""\
                from meridian_semver.conflicts import VersionConflictError, PinnedLockedError
                from meridian_semver.packages import PkgRelease, VersionRange
                from meridian_semver.resolver import DependencyResolver

                def build_install_manifest(releases, pins, constraints):
                    res = DependencyResolver()
                    for name, maj, mn in releases:
                        res.publish(PkgRelease(name=name, major=maj, minor=mn))
                    for name, ver in pins:
                        res.pin(name, ver)
                    resolved = {}
                    conflicts = []
                    pinned_blocked = []
                    for name, lo, hi in constraints:
                        try:
                            rel = res.resolve_latest(VersionRange(name=name, min_ver=lo, max_ver=hi))
                            resolved[name] = (rel.major, rel.minor)
                        except PinnedLockedError:
                            pinned_blocked.append(name)
                        except VersionConflictError:
                            conflicts.append(name)
                    return {"resolved": resolved, "conflicts": conflicts, "pinned_blocked": pinned_blocked}
            """),
            "eval_v1_pytest": textwrap.dedent("""\
                from solution import build_install_manifest

                def test_build_install_manifest():
                    got = build_install_manifest(
                        [("http", 1, 2), ("http", 1, 8), ("orm", 2, 1), ("auth", 3, 0)],
                        [("orm", (1, 9))],
                        [("http", (1, 0), (1, 9)), ("orm", (2, 0), (2, 9)), ("auth", (4, 0), (4, 5))],
                    )
                    assert got == {"resolved": {"http": (1, 8)}, "conflicts": ["auth"], "pinned_blocked": ["orm"]}
            """),
            "eval_v2_fn": "plan_safe_minor_upgrades",
            "eval_v2_prompt": (
                "Using the `meridian_semver` repository, write `plan_safe_minor_upgrades(releases, pins, installed)` "
                "where `releases` is `(name, maj, min)`, `pins` is `(name, ver)`, and `installed` is `{name: (maj, min)}`. "
                "For each installed package, attempt to resolve the latest version within `(maj, min)` to `(maj, 999)` "
                "respecting pins. Return `{'upgraded': {name: (maj, new_min)}, 'unchanged': [names], 'blocked': [names]}` "
                "where `upgraded` includes only packages whose resolved version is strictly greater than installed, "
                "`unchanged` includes valid packages staying at the same version, and `blocked` catches pin or conflict errors."
            ),
            "eval_v2_gold": textwrap.dedent("""\
                from meridian_semver.conflicts import VersionConflictError, PinnedLockedError
                from meridian_semver.packages import PkgRelease, VersionRange
                from meridian_semver.resolver import DependencyResolver

                def plan_safe_minor_upgrades(releases, pins, installed):
                    res = DependencyResolver()
                    for name, maj, mn in releases:
                        res.publish(PkgRelease(name=name, major=maj, minor=mn))
                    for name, ver in pins:
                        res.pin(name, ver)
                    upgraded = {}
                    unchanged = []
                    blocked = []
                    for name, cur in installed.items():
                        maj, mn = cur
                        try:
                            rel = res.resolve_latest(VersionRange(name=name, min_ver=(maj, mn), max_ver=(maj, 999)))
                            nxt = (rel.major, rel.minor)
                            if nxt > cur:
                                upgraded[name] = nxt
                            else:
                                unchanged.append(name)
                        except (PinnedLockedError, VersionConflictError):
                            blocked.append(name)
                    return {"upgraded": upgraded, "unchanged": sorted(unchanged), "blocked": sorted(blocked)}
            """),
            "eval_v2_pytest": textwrap.dedent("""\
                from solution import plan_safe_minor_upgrades

                def test_plan_safe_minor_upgrades():
                    got = plan_safe_minor_upgrades(
                        [("a", 1, 1), ("a", 1, 4), ("b", 2, 0), ("c", 1, 5)],
                        [("c", (0, 9))],
                        {"a": (1, 1), "b": (2, 0), "c": (1, 0)},
                    )
                    assert got == {"upgraded": {"a": (1, 4)}, "unchanged": ["b"], "blocked": ["c"]}
            """),
            "required_imports_v1": [("meridian_semver.conflicts", "VersionConflictError"), ("meridian_semver.conflicts", "PinnedLockedError"), ("meridian_semver.packages", "PkgRelease"), ("meridian_semver.packages", "VersionRange"), ("meridian_semver.resolver", "DependencyResolver")],
            "required_symbols_v1": ["VersionConflictError", "PinnedLockedError", "PkgRelease", "VersionRange", "DependencyResolver", "resolve_latest"],
            "required_imports_v2": [("meridian_semver.conflicts", "VersionConflictError"), ("meridian_semver.conflicts", "PinnedLockedError"), ("meridian_semver.packages", "PkgRelease"), ("meridian_semver.packages", "VersionRange"), ("meridian_semver.resolver", "DependencyResolver")],
            "required_symbols_v2": ["VersionConflictError", "PinnedLockedError", "PkgRelease", "VersionRange", "DependencyResolver", "resolve_latest"],
            "forbidden_leak_tokens_v1": ["DependencyResolver", "PkgRelease", "VersionRange", "VersionConflictError", "PinnedLockedError", "resolve_latest"],
            "forbidden_leak_tokens_v2": ["DependencyResolver", "PkgRelease", "VersionRange", "VersionConflictError", "PinnedLockedError", "resolve_latest"],
        },
        # ===================================================================
        # Repo 05 (index 4, v2_migration): cinder_flags (Feature Flag Evaluator)
        # ===================================================================
        {
            "id": "cinder_flags",
            "title": "Cinder Percentage-Rollout Feature Flag Evaluator",
            "domain": "feature_flags",
            "phase2_role": "v2_migration",
            "files": {
                "cinder_flags/__init__.py": textwrap.dedent("""\
                    from .errors import UnknownFlagError, FlagKilledError
                    from .rules import RolloutRule
                    from .evaluator import FlagEvaluator
                    __all__ = ["UnknownFlagError", "FlagKilledError", "RolloutRule", "FlagEvaluator"]
                """),
                "cinder_flags/errors.py": textwrap.dedent("""\
                    class UnknownFlagError(Exception):
                        def __init__(self, key: str):
                            super().__init__(f"Unknown flag {key}")
                            self.key = key

                    class FlagKilledError(Exception):
                        def __init__(self, key: str):
                            super().__init__(f"Killed flag {key}")
                            self.key = key
                """),
                "cinder_flags/rules.py": textwrap.dedent("""\
                    from dataclasses import dataclass

                    @dataclass(frozen=True)
                    class RolloutRule:
                        key: str
                        percent: int
                        allowlist: tuple[str, ...] = ()
                """),
                "cinder_flags/evaluator.py": textwrap.dedent("""\
                    from .errors import UnknownFlagError, FlagKilledError
                    from .rules import RolloutRule

                    class FlagEvaluator:
                        def __init__(self):
                            self._rules: dict[str, RolloutRule] = {}
                            self._killed: set[str] = set()

                        def define_rule(self, rule: RolloutRule) -> None:
                            self._rules[rule.key] = rule

                        def kill_flag(self, key: str) -> None:
                            self._killed.add(key)

                        def is_enabled(self, key: str, user_id: str) -> bool:
                            if key not in self._rules:
                                raise UnknownFlagError(key)
                            if key in self._killed:
                                raise FlagKilledError(key)
                            rule = self._rules[key]
                            if user_id in rule.allowlist:
                                return True
                            bucket = sum(ord(ch) for ch in f"{key}:{user_id}") % 100
                            return bucket < rule.percent
                """),
            },
            "atomic_views": [(
                "Give the exact Python submodule imports (`from cinder_flags.<submodule> import ...`) "
                "and class/method signatures for the `cinder_flags` repository.",
                "```python\n"
                "from cinder_flags.errors import UnknownFlagError, FlagKilledError\n"
                "from cinder_flags.rules import RolloutRule\n"
                "from cinder_flags.evaluator import FlagEvaluator\n"
                "# UnknownFlagError(key: str)\n"
                "# FlagKilledError(key: str)\n"
                "# RolloutRule(key: str, percent: int, allowlist: tuple[str, ...] = ())\n"
                "# FlagEvaluator()\n"
                "#   .define_rule(rule: RolloutRule) -> None\n"
                "#   .kill_flag(key: str) -> None\n"
                "#   .is_enabled(key: str, user_id: str) -> bool\n"
                "```",
            )],
            "train_prompt": (
                "Using the `cinder_flags` repository, write `enabled_users(evaluator, key, users)` returning the "
                "subset of `users` enabled for `key`, or an empty list if the flag is unknown or killed."
            ),
            "train_gold": textwrap.dedent("""\
                from cinder_flags.errors import UnknownFlagError, FlagKilledError
                from cinder_flags.evaluator import FlagEvaluator

                def enabled_users(evaluator: FlagEvaluator, key, users):
                    out = []
                    for u in users:
                        try:
                            if evaluator.is_enabled(key, u):
                                out.append(u)
                        except (UnknownFlagError, FlagKilledError):
                            return []
                    return out
            """),
            "train_pytest": textwrap.dedent("""\
                from cinder_flags.rules import RolloutRule
                from cinder_flags.evaluator import FlagEvaluator
                from solution import enabled_users

                def test_enabled_users():
                    ev = FlagEvaluator()
                    ev.define_rule(RolloutRule("dark", 0, ("vip",)))
                    assert enabled_users(ev, "dark", ["vip", "u1"]) == ["vip"]
                    assert enabled_users(ev, "missing", ["vip"]) == []
            """),
            "train2_prompt": (
                "Using the `cinder_flags` repository, write `configure_flags(rule_specs, killed_keys)` where "
                "`rule_specs` is `(key, pct, allowlist)`. Build and return a configured evaluator instance."
            ),
            "train2_gold": textwrap.dedent("""\
                from cinder_flags.rules import RolloutRule
                from cinder_flags.evaluator import FlagEvaluator

                def configure_flags(rule_specs, killed_keys):
                    ev = FlagEvaluator()
                    for key, pct, allow in rule_specs:
                        ev.define_rule(RolloutRule(key=key, percent=pct, allowlist=tuple(allow)))
                    for key in killed_keys:
                        ev.kill_flag(key)
                    return ev
            """),
            "train2_pytest": textwrap.dedent("""\
                from solution import configure_flags

                def test_configure_flags():
                    ev = configure_flags([("f1", 100, [])], [])
                    assert ev.is_enabled("f1", "u1") is True
            """),
            "eval_v1_fn": "evaluate_flag_matrix",
            "eval_v1_prompt": (
                "Using the `cinder_flags` repository, write `evaluate_flag_matrix(rule_specs, killed_keys, checks)` "
                "where `rule_specs` is `(key, pct, allowlist)` and `checks` is `(key, user_id)`. Return "
                "`{'on': int, 'off': int, 'killed': int, 'unknown': int}`."
            ),
            "eval_v1_gold": textwrap.dedent("""\
                from cinder_flags.errors import UnknownFlagError, FlagKilledError
                from cinder_flags.rules import RolloutRule
                from cinder_flags.evaluator import FlagEvaluator

                def evaluate_flag_matrix(rule_specs, killed_keys, checks):
                    ev = FlagEvaluator()
                    for key, pct, allow in rule_specs:
                        ev.define_rule(RolloutRule(key=key, percent=pct, allowlist=tuple(allow)))
                    for key in killed_keys:
                        ev.kill_flag(key)
                    on = 0
                    off = 0
                    killed = 0
                    unknown = 0
                    for key, user_id in checks:
                        try:
                            if ev.is_enabled(key, user_id):
                                on += 1
                            else:
                                off += 1
                        except FlagKilledError:
                            killed += 1
                        except UnknownFlagError:
                            unknown += 1
                    return {"on": on, "off": off, "killed": killed, "unknown": unknown}
            """),
            "eval_v1_pytest": textwrap.dedent("""\
                from solution import evaluate_flag_matrix

                def test_evaluate_flag_matrix():
                    got = evaluate_flag_matrix(
                        [("f1", 100, []), ("f2", 0, ["vip"]), ("f3", 100, [])],
                        ["f3"],
                        [("f1", "a"), ("f2", "vip"), ("f2", "b"), ("f3", "a"), ("nope", "a")],
                    )
                    assert got == {"on": 2, "off": 1, "killed": 1, "unknown": 1}
            """),
            "required_imports_v1": [("cinder_flags.errors", "UnknownFlagError"), ("cinder_flags.errors", "FlagKilledError"), ("cinder_flags.rules", "RolloutRule"), ("cinder_flags.evaluator", "FlagEvaluator")],
            "required_symbols_v1": ["UnknownFlagError", "FlagKilledError", "RolloutRule", "FlagEvaluator", "is_enabled"],
            "forbidden_leak_tokens_v1": ["FlagEvaluator", "RolloutRule", "UnknownFlagError", "FlagKilledError", "define_rule", "is_enabled"],
            # Breaking v2 migration
            "v2_files": {
                "cinder_flags/__init__.py": textwrap.dedent("""\
                    from .errors import MissingPolicyError, DisabledSwitchError
                    from .context import FlagContext, FlagDecision
                    from .engine import PolicyEngine
                    __all__ = ["MissingPolicyError", "DisabledSwitchError", "FlagContext", "FlagDecision", "PolicyEngine"]
                """),
                "cinder_flags/errors.py": textwrap.dedent("""\
                    class MissingPolicyError(Exception):
                        def __init__(self, flag_key: str):
                            super().__init__(f"Missing policy {flag_key}")
                            self.flag_key = flag_key

                    class DisabledSwitchError(Exception):
                        def __init__(self, flag_key: str):
                            super().__init__(f"Disabled switch {flag_key}")
                            self.flag_key = flag_key
                """),
                "cinder_flags/context.py": textwrap.dedent("""\
                    from dataclasses import dataclass

                    @dataclass(frozen=True)
                    class FlagContext:
                        flag_key: str
                        actor_id: str
                        env: str = "prod"

                    @dataclass(frozen=True)
                    class FlagDecision:
                        flag_key: str
                        active: bool
                        reason: str
                """),
                "cinder_flags/engine.py": textwrap.dedent("""\
                    from .errors import MissingPolicyError, DisabledSwitchError
                    from .context import FlagContext, FlagDecision

                    class PolicyEngine:
                        def __init__(self):
                            self._policies: dict[str, tuple[int, tuple[str, ...]]] = {}
                            self._disabled: set[str] = set()

                        def mount_policy(self, flag_key: str, pct: int, vip_actors: tuple[str, ...] = ()) -> None:
                            self._policies[flag_key] = (int(pct), tuple(vip_actors))

                        def disable_switch(self, flag_key: str) -> None:
                            self._disabled.add(flag_key)

                        def evaluate_policy(self, ctx: FlagContext) -> FlagDecision:
                            if ctx.flag_key not in self._policies:
                                raise MissingPolicyError(ctx.flag_key)
                            if ctx.flag_key in self._disabled:
                                raise DisabledSwitchError(ctx.flag_key)
                            pct, vips = self._policies[ctx.flag_key]
                            if ctx.actor_id in vips:
                                return FlagDecision(flag_key=ctx.flag_key, active=True, reason="vip")
                            b = sum(ord(c) for c in f"{ctx.env}:{ctx.flag_key}:{ctx.actor_id}") % 100
                            act = b < pct
                            return FlagDecision(flag_key=ctx.flag_key, active=act, reason="bucket" if act else "excluded")
                """),
            },
            "v2_atomic_views": [(
                "Give the exact Python submodule imports (`from cinder_flags.<submodule> import ...`) "
                "and class/method signatures for the migrated v2 `cinder_flags` repository.",
                "```python\n"
                "from cinder_flags.errors import MissingPolicyError, DisabledSwitchError\n"
                "from cinder_flags.context import FlagContext, FlagDecision\n"
                "from cinder_flags.engine import PolicyEngine\n"
                "# MissingPolicyError(flag_key: str)\n"
                "# DisabledSwitchError(flag_key: str)\n"
                "# FlagContext(flag_key: str, actor_id: str, env: str = 'prod')\n"
                "# FlagDecision(flag_key: str, active: bool, reason: str)\n"
                "# PolicyEngine()\n"
                "#   .mount_policy(flag_key: str, pct: int, vip_actors: tuple[str, ...] = ()) -> None\n"
                "#   .disable_switch(flag_key: str) -> None\n"
                "#   .evaluate_policy(ctx: FlagContext) -> FlagDecision\n"
                "```",
            )],
            "v2_train_prompt": (
                "Using the migrated v2 `cinder_flags` repository, write `active_actors_v2(engine, flag_key, actors, env)` "
                "returning actors whose v2 decision is active, or `[]` if missing or disabled."
            ),
            "v2_train_gold": textwrap.dedent("""\
                from cinder_flags.errors import MissingPolicyError, DisabledSwitchError
                from cinder_flags.context import FlagContext

                def active_actors_v2(engine, flag_key, actors, env):
                    out = []
                    for actor in actors:
                        try:
                            dec = engine.evaluate_policy(FlagContext(flag_key=flag_key, actor_id=actor, env=env))
                            if dec.active:
                                out.append(actor)
                        except (MissingPolicyError, DisabledSwitchError):
                            return []
                    return out
            """),
            "v2_train_pytest": textwrap.dedent("""\
                from cinder_flags.engine import PolicyEngine
                from solution import active_actors_v2

                def test_active_actors_v2():
                    pe = PolicyEngine()
                    pe.mount_policy("beta", 0, ("admin",))
                    assert active_actors_v2(pe, "beta", ["admin", "guest"], "prod") == ["admin"]
            """),
            "v2_train2_prompt": (
                "Using the migrated v2 `cinder_flags` repository, write `decision_reasons_v2(policies, checks)` "
                "where `policies` is `(flag_key, pct, vips)` and `checks` is `(flag_key, actor, env)`. "
                "Return list of decision reason strings (using `'missing'` on missing policy)."
            ),
            "v2_train2_gold": textwrap.dedent("""\
                from cinder_flags.errors import MissingPolicyError
                from cinder_flags.context import FlagContext
                from cinder_flags.engine import PolicyEngine

                def decision_reasons_v2(policies, checks):
                    eng = PolicyEngine()
                    for fk, pct, vips in policies:
                        eng.mount_policy(fk, pct, tuple(vips))
                    out = []
                    for fk, actor, env in checks:
                        try:
                            out.append(eng.evaluate_policy(FlagContext(flag_key=fk, actor_id=actor, env=env)).reason)
                        except MissingPolicyError:
                            out.append("missing")
                    return out
            """),
            "v2_train2_pytest": textwrap.dedent("""\
                from solution import decision_reasons_v2

                def test_decision_reasons_v2():
                    assert decision_reasons_v2([("x", 0, ["u1"])], [("x", "u1", "prod"), ("y", "u1", "prod")]) == ["vip", "missing"]
            """),
            "eval_v2_fn": "audit_v2_policy_rollouts",
            "eval_v2_prompt": (
                "Using the migrated v2 `cinder_flags` repository, write `audit_v2_policy_rollouts(policies, disabled_keys, queries)` "
                "where `policies` is `(flag_key, pct, vips)` and `queries` is `(flag_key, actor_id, env)`. Mount all "
                "policies, disable `disabled_keys`, evaluate each query, and return "
                "`{'active': int, 'inactive': int, 'vip_hits': int, 'disabled': int, 'missing': int}` "
                "where `vip_hits` counts active decisions whose reason is `'vip'`."
            ),
            "eval_v2_gold": textwrap.dedent("""\
                from cinder_flags.errors import MissingPolicyError, DisabledSwitchError
                from cinder_flags.context import FlagContext
                from cinder_flags.engine import PolicyEngine

                def audit_v2_policy_rollouts(policies, disabled_keys, queries):
                    eng = PolicyEngine()
                    for fk, pct, vips in policies:
                        eng.mount_policy(fk, pct, tuple(vips))
                    for fk in disabled_keys:
                        eng.disable_switch(fk)
                    active = 0
                    inactive = 0
                    vip_hits = 0
                    disabled = 0
                    missing = 0
                    for fk, actor_id, env in queries:
                        try:
                            dec = eng.evaluate_policy(FlagContext(flag_key=fk, actor_id=actor_id, env=env))
                            if dec.active:
                                active += 1
                                if dec.reason == "vip":
                                    vip_hits += 1
                            else:
                                inactive += 1
                        except DisabledSwitchError:
                            disabled += 1
                        except MissingPolicyError:
                            missing += 1
                    return {"active": active, "inactive": inactive, "vip_hits": vip_hits, "disabled": disabled, "missing": missing}
            """),
            "eval_v2_pytest": textwrap.dedent("""\
                from solution import audit_v2_policy_rollouts

                def test_audit_v2_policy_rollouts():
                    got = audit_v2_policy_rollouts(
                        [("f1", 100, []), ("f2", 0, ["u1"]), ("f3", 100, [])],
                        ["f3"],
                        [("f1", "a", "prod"), ("f2", "u1", "prod"), ("f2", "u2", "prod"), ("f3", "a", "prod"), ("z", "a", "prod")],
                    )
                    assert got == {"active": 2, "inactive": 1, "vip_hits": 1, "disabled": 1, "missing": 1}
            """),
            "stale_v1_symbols": ["FlagEvaluator", "RolloutRule", "UnknownFlagError", "FlagKilledError", "define_rule", "is_enabled"],
            "required_imports_v2": [("cinder_flags.errors", "MissingPolicyError"), ("cinder_flags.errors", "DisabledSwitchError"), ("cinder_flags.context", "FlagContext"), ("cinder_flags.engine", "PolicyEngine")],
            "required_symbols_v2": ["MissingPolicyError", "DisabledSwitchError", "FlagContext", "PolicyEngine", "evaluate_policy"],
            "forbidden_leak_tokens_v2": ["PolicyEngine", "FlagContext", "FlagDecision", "MissingPolicyError", "DisabledSwitchError", "mount_policy", "evaluate_policy"],
        },
        # ===================================================================
        # Repo 06 (index 5, v1_sibling_unseen): solstice_cron (Maintenance Window Scheduler)
        # ===================================================================
        {
            "id": "solstice_cron",
            "title": "Solstice Priority Maintenance-Window Scheduler",
            "domain": "job_scheduling",
            "phase2_role": "v1_sibling_unseen",
            "files": {
                "solstice_cron/__init__.py": textwrap.dedent("""\
                    from .faults import BlackoutWindowFault, DuplicateJobFault
                    from .jobs import CronJob
                    from .dispatcher import WindowDispatcher
                    __all__ = ["BlackoutWindowFault", "DuplicateJobFault", "CronJob", "WindowDispatcher"]
                """),
                "solstice_cron/faults.py": textwrap.dedent("""\
                    class BlackoutWindowFault(Exception):
                        def __init__(self, minute: int):
                            super().__init__(f"Blackout minute {minute}")
                            self.minute = minute

                    class DuplicateJobFault(Exception):
                        def __init__(self, job_id: str):
                            super().__init__(f"Duplicate job {job_id}")
                            self.job_id = job_id
                """),
                "solstice_cron/jobs.py": textwrap.dedent("""\
                    from dataclasses import dataclass

                    @dataclass(frozen=True)
                    class CronJob:
                        job_id: str
                        run_minute: int
                        priority: int
                """),
                "solstice_cron/dispatcher.py": textwrap.dedent("""\
                    from .faults import BlackoutWindowFault, DuplicateJobFault
                    from .jobs import CronJob

                    class WindowDispatcher:
                        def __init__(self, blackouts: tuple[tuple[int, int], ...] = ()):
                            self._blackouts = list(blackouts)
                            self._jobs: dict[str, CronJob] = {}

                        def enqueue(self, job: CronJob) -> None:
                            if job.job_id in self._jobs:
                                raise DuplicateJobFault(job.job_id)
                            for lo, hi in self._blackouts:
                                if lo <= job.run_minute <= hi:
                                    raise BlackoutWindowFault(job.run_minute)
                            self._jobs[job.job_id] = job

                        def pop_ready(self, now_minute: int, limit: int) -> list[CronJob]:
                            ready = [j for j in self._jobs.values() if j.run_minute <= now_minute]
                            ready.sort(key=lambda j: (-j.priority, j.run_minute, j.job_id))
                            picked = ready[:limit]
                            for j in picked:
                                del self._jobs[j.job_id]
                            return picked

                        def pending_count(self) -> int:
                            return len(self._jobs)
                """),
            },
            "atomic_views": [(
                "Give the exact Python submodule imports (`from solstice_cron.<submodule> import ...`) "
                "and class/method signatures for the `solstice_cron` repository.",
                "```python\n"
                "from solstice_cron.faults import BlackoutWindowFault, DuplicateJobFault\n"
                "from solstice_cron.jobs import CronJob\n"
                "from solstice_cron.dispatcher import WindowDispatcher\n"
                "# BlackoutWindowFault(minute: int)\n"
                "# DuplicateJobFault(job_id: str)\n"
                "# CronJob(job_id: str, run_minute: int, priority: int)\n"
                "# WindowDispatcher(blackouts: tuple[tuple[int, int], ...] = ())\n"
                "#   .enqueue(job: CronJob) -> None\n"
                "#   .pop_ready(now_minute: int, limit: int) -> list[CronJob]\n"
                "#   .pending_count() -> int\n"
                "```",
            )],
            "train_prompt": (
                "Using the `solstice_cron` repository, write `load_valid_jobs(dispatcher, specs)` where `specs` "
                "is `(job_id, minute, priority)`. Enqueue all valid jobs skipping blackout faults and return accepted count."
            ),
            "train_gold": textwrap.dedent("""\
                from solstice_cron.faults import BlackoutWindowFault
                from solstice_cron.jobs import CronJob

                def load_valid_jobs(dispatcher, specs):
                    ok = 0
                    for jid, minute, prio in specs:
                        try:
                            dispatcher.enqueue(CronJob(job_id=jid, run_minute=minute, priority=prio))
                            ok += 1
                        except BlackoutWindowFault:
                            continue
                    return ok
            """),
            "train_pytest": textwrap.dedent("""\
                from solstice_cron.dispatcher import WindowDispatcher
                from solution import load_valid_jobs

                def test_load_valid_jobs():
                    d = WindowDispatcher(((10, 20),))
                    assert load_valid_jobs(d, [("j1", 5, 1), ("j2", 15, 9), ("j3", 25, 2)]) == 2
            """),
            "train2_prompt": (
                "Using the `solstice_cron` repository, write `run_top_jobs(specs, now_minute, limit)` where "
                "`specs` is `(job_id, minute, priority)`. Create a dispatcher with no blackouts, enqueue ignoring "
                "duplicates, pop up to `limit` ready jobs at `now_minute`, and return their job IDs."
            ),
            "train2_gold": textwrap.dedent("""\
                from solstice_cron.faults import DuplicateJobFault
                from solstice_cron.jobs import CronJob
                from solstice_cron.dispatcher import WindowDispatcher

                def run_top_jobs(specs, now_minute, limit):
                    d = WindowDispatcher()
                    for jid, minute, prio in specs:
                        try:
                            d.enqueue(CronJob(job_id=jid, run_minute=minute, priority=prio))
                        except DuplicateJobFault:
                            continue
                    return [j.job_id for j in d.pop_ready(now_minute, limit)]
            """),
            "train2_pytest": textwrap.dedent("""\
                from solution import run_top_jobs

                def test_run_top_jobs():
                    assert run_top_jobs([("j1", 5, 1), ("j2", 4, 9), ("j1", 3, 9)], 10, 1) == ["j2"]
            """),
            "eval_v1_fn": "schedule_with_blackouts",
            "eval_v1_prompt": (
                "Using the `solstice_cron` repository, write `schedule_with_blackouts(blackouts, specs, now_minute, limit)` "
                "where `blackouts` is a list of `(start, end)` intervals and `specs` is `(job_id, minute, priority)`. "
                "Enqueue all specs while counting blackout and duplicate rejections separately, then pop up to `limit` "
                "ready jobs at `now_minute`. Return `{'dispatched': [job_ids], 'blackout_rej': int, 'dup_rej': int, 'pending': int}`."
            ),
            "eval_v1_gold": textwrap.dedent("""\
                from solstice_cron.faults import BlackoutWindowFault, DuplicateJobFault
                from solstice_cron.jobs import CronJob
                from solstice_cron.dispatcher import WindowDispatcher

                def schedule_with_blackouts(blackouts, specs, now_minute, limit):
                    d = WindowDispatcher(tuple(blackouts))
                    b_rej = 0
                    dup_rej = 0
                    for jid, minute, prio in specs:
                        try:
                            d.enqueue(CronJob(job_id=jid, run_minute=minute, priority=prio))
                        except BlackoutWindowFault:
                            b_rej += 1
                        except DuplicateJobFault:
                            dup_rej += 1
                    picked = d.pop_ready(now_minute, limit)
                    return {
                        "dispatched": [j.job_id for j in picked],
                        "blackout_rej": b_rej,
                        "dup_rej": dup_rej,
                        "pending": d.pending_count(),
                    }
            """),
            "eval_v1_pytest": textwrap.dedent("""\
                from solution import schedule_with_blackouts

                def test_schedule_with_blackouts():
                    got = schedule_with_blackouts(
                        [(10, 15)],
                        [("j1", 5, 2), ("j2", 6, 8), ("j3", 12, 9), ("j2", 7, 1), ("j4", 20, 5)],
                        10,
                        1,
                    )
                    assert got == {"dispatched": ["j2"], "blackout_rej": 1, "dup_rej": 1, "pending": 2}
            """),
            "eval_v2_fn": "drain_two_windows",
            "eval_v2_prompt": (
                "Using the `solstice_cron` repository, write `drain_two_windows(blackouts, specs, t1, t2, cap_per_tick)` "
                "where `specs` is `(job_id, minute, priority)`. Enqueue valid jobs (skipping blackout and duplicate faults), "
                "pop up to `cap_per_tick` jobs at `t1`, then pop up to `cap_per_tick` jobs at `t2`. Return "
                "`{'wave1': [ids], 'wave2': [ids], 'leftover': int}`."
            ),
            "eval_v2_gold": textwrap.dedent("""\
                from solstice_cron.faults import BlackoutWindowFault, DuplicateJobFault
                from solstice_cron.jobs import CronJob
                from solstice_cron.dispatcher import WindowDispatcher

                def drain_two_windows(blackouts, specs, t1, t2, cap_per_tick):
                    d = WindowDispatcher(tuple(blackouts))
                    for jid, minute, prio in specs:
                        try:
                            d.enqueue(CronJob(job_id=jid, run_minute=minute, priority=prio))
                        except (BlackoutWindowFault, DuplicateJobFault):
                            continue
                    w1 = [j.job_id for j in d.pop_ready(t1, cap_per_tick)]
                    w2 = [j.job_id for j in d.pop_ready(t2, cap_per_tick)]
                    return {"wave1": w1, "wave2": w2, "leftover": d.pending_count()}
            """),
            "eval_v2_pytest": textwrap.dedent("""\
                from solution import drain_two_windows

                def test_drain_two_windows():
                    got = drain_two_windows([(50, 60)], [("a", 5, 3), ("b", 5, 7), ("c", 15, 9), ("d", 55, 10), ("e", 30, 1)], 10, 20, 1)
                    assert got == {"wave1": ["b"], "wave2": ["c"], "leftover": 2}
            """),
            "required_imports_v1": [("solstice_cron.faults", "BlackoutWindowFault"), ("solstice_cron.faults", "DuplicateJobFault"), ("solstice_cron.jobs", "CronJob"), ("solstice_cron.dispatcher", "WindowDispatcher")],
            "required_symbols_v1": ["BlackoutWindowFault", "DuplicateJobFault", "CronJob", "WindowDispatcher", "enqueue", "pop_ready"],
            "required_imports_v2": [("solstice_cron.faults", "BlackoutWindowFault"), ("solstice_cron.faults", "DuplicateJobFault"), ("solstice_cron.jobs", "CronJob"), ("solstice_cron.dispatcher", "WindowDispatcher")],
            "required_symbols_v2": ["BlackoutWindowFault", "DuplicateJobFault", "CronJob", "WindowDispatcher", "enqueue", "pop_ready"],
            "forbidden_leak_tokens_v1": ["WindowDispatcher", "CronJob", "BlackoutWindowFault", "DuplicateJobFault", "pop_ready", "pending_count"],
            "forbidden_leak_tokens_v2": ["WindowDispatcher", "CronJob", "BlackoutWindowFault", "DuplicateJobFault", "pop_ready", "pending_count"],
        },
        # ===================================================================
        # Repo 07 (index 6, v2_migration): tundra_cache (Bounded Byte-Budget LRU Cache)
        # ===================================================================
        {
            "id": "tundra_cache",
            "title": "Tundra Pinned Byte-Budget LRU Object Cache",
            "domain": "caching_storage",
            "phase2_role": "v2_migration",
            "files": {
                "tundra_cache/__init__.py": textwrap.dedent("""\
                    from .exceptions import OversizedItemError, PinnedCapacityError
                    from .entries import CacheEntry
                    from .store import BoundedCache
                    __all__ = ["OversizedItemError", "PinnedCapacityError", "CacheEntry", "BoundedCache"]
                """),
                "tundra_cache/exceptions.py": textwrap.dedent("""\
                    class OversizedItemError(Exception):
                        def __init__(self, key: str, size: int):
                            super().__init__(f"Oversized {key}: {size}")
                            self.key = key
                            self.size = size

                    class PinnedCapacityError(Exception):
                        def __init__(self, key: str):
                            super().__init__(f"Pinned capacity exhausted for {key}")
                            self.key = key
                """),
                "tundra_cache/entries.py": textwrap.dedent("""\
                    from dataclasses import dataclass

                    @dataclass(frozen=True)
                    class CacheEntry:
                        key: str
                        size_bytes: int
                        payload: str
                        pinned: bool = False
                """),
                "tundra_cache/store.py": textwrap.dedent("""\
                    from collections import OrderedDict
                    from .exceptions import OversizedItemError, PinnedCapacityError
                    from .entries import CacheEntry

                    class BoundedCache:
                        def __init__(self, max_bytes: int):
                            self.max_bytes = int(max_bytes)
                            self._items: OrderedDict[str, CacheEntry] = OrderedDict()
                            self.used_bytes = 0
                            self.evictions = 0

                        def put_entry(self, entry: CacheEntry) -> int:
                            if entry.size_bytes > self.max_bytes:
                                raise OversizedItemError(entry.key, entry.size_bytes)
                            pinned_used = sum(v.size_bytes for k, v in self._items.items() if v.pinned and k != entry.key)
                            if pinned_used + entry.size_bytes > self.max_bytes:
                                raise PinnedCapacityError(entry.key)
                            if entry.key in self._items:
                                self.used_bytes -= self._items.pop(entry.key).size_bytes
                            evicted_now = 0
                            while self.used_bytes + entry.size_bytes > self.max_bytes:
                                victim = next((k for k, v in self._items.items() if not v.pinned), None)
                                if victim is None:
                                    raise PinnedCapacityError(entry.key)
                                old = self._items.pop(victim)
                                self.used_bytes -= old.size_bytes
                                self.evictions += 1
                                evicted_now += 1
                            self._items[entry.key] = entry
                            self.used_bytes += entry.size_bytes
                            return evicted_now

                        def keys(self) -> list[str]:
                            return list(self._items.keys())
                """),
            },
            "atomic_views": [(
                "Give the exact Python submodule imports (`from tundra_cache.<submodule> import ...`) "
                "and class/method signatures for the `tundra_cache` repository.",
                "```python\n"
                "from tundra_cache.exceptions import OversizedItemError, PinnedCapacityError\n"
                "from tundra_cache.entries import CacheEntry\n"
                "from tundra_cache.store import BoundedCache\n"
                "# OversizedItemError(key: str, size: int)\n"
                "# PinnedCapacityError(key: str)\n"
                "# CacheEntry(key: str, size_bytes: int, payload: str, pinned: bool = False)\n"
                "# BoundedCache(max_bytes: int)\n"
                "#   .put_entry(entry: CacheEntry) -> int\n"
                "#   .keys() -> list[str]\n"
                "```",
            )],
            "train_prompt": (
                "Using the `tundra_cache` repository, write `bulk_load_cache(cache, rows)` where `rows` is "
                "`(key, size, payload, pinned)`. Insert each entry skipping oversized errors and return total evictions."
            ),
            "train_gold": textwrap.dedent("""\
                from tundra_cache.exceptions import OversizedItemError
                from tundra_cache.entries import CacheEntry

                def bulk_load_cache(cache, rows):
                    evicted = 0
                    for k, sz, body, pin in rows:
                        try:
                            evicted += cache.put_entry(CacheEntry(key=k, size_bytes=sz, payload=body, pinned=pin))
                        except OversizedItemError:
                            continue
                    return evicted
            """),
            "train_pytest": textwrap.dedent("""\
                from tundra_cache.store import BoundedCache
                from solution import bulk_load_cache

                def test_bulk_load_cache():
                    c = BoundedCache(10)
                    assert bulk_load_cache(c, [("a", 6, "x", False), ("big", 20, "z", False), ("b", 6, "y", False)]) == 1
                    assert c.keys() == ["b"]
            """),
            "train2_prompt": (
                "Using the `tundra_cache` repository, write `pinned_keys_surviving(max_bytes, rows)` where "
                "`rows` is `(key, size, payload, pinned)`. Load entries ignoring pinned capacity errors and return surviving keys."
            ),
            "train2_gold": textwrap.dedent("""\
                from tundra_cache.exceptions import PinnedCapacityError, OversizedItemError
                from tundra_cache.entries import CacheEntry
                from tundra_cache.store import BoundedCache

                def pinned_keys_surviving(max_bytes, rows):
                    c = BoundedCache(max_bytes)
                    for k, sz, body, pin in rows:
                        try:
                            c.put_entry(CacheEntry(key=k, size_bytes=sz, payload=body, pinned=pin))
                        except (PinnedCapacityError, OversizedItemError):
                            continue
                    return c.keys()
            """),
            "train2_pytest": textwrap.dedent("""\
                from solution import pinned_keys_surviving

                def test_pinned_keys_surviving():
                    assert pinned_keys_surviving(10, [("p", 8, "v", True), ("n", 5, "w", False)]) == ["p"]
            """),
            "eval_v1_fn": "populate_cache_audit",
            "eval_v1_prompt": (
                "Using the `tundra_cache` repository, write `populate_cache_audit(max_bytes, items)` where `items` is "
                "`(key, size_bytes, payload, pinned)`. Build a cache of capacity `max_bytes`, insert each item, and "
                "return `{'keys': [str], 'evicted': int, 'oversized': int, 'pinned_full': int}`."
            ),
            "eval_v1_gold": textwrap.dedent("""\
                from tundra_cache.exceptions import OversizedItemError, PinnedCapacityError
                from tundra_cache.entries import CacheEntry
                from tundra_cache.store import BoundedCache

                def populate_cache_audit(max_bytes, items):
                    cache = BoundedCache(max_bytes)
                    evicted = 0
                    oversized = 0
                    pinned_full = 0
                    for k, sz, body, pin in items:
                        try:
                            evicted += cache.put_entry(CacheEntry(key=k, size_bytes=sz, payload=body, pinned=pin))
                        except OversizedItemError:
                            oversized += 1
                        except PinnedCapacityError:
                            pinned_full += 1
                    return {"keys": cache.keys(), "evicted": evicted, "oversized": oversized, "pinned_full": pinned_full}
            """),
            "eval_v1_pytest": textwrap.dedent("""\
                from solution import populate_cache_audit

                def test_populate_cache_audit():
                    got = populate_cache_audit(10, [("p1", 6, "a", True), ("k2", 4, "b", False), ("big", 12, "c", False), ("k3", 4, "d", False), ("k4", 5, "e", False)])
                    assert got == {"keys": ["p1", "k3"], "evicted": 1, "oversized": 1, "pinned_full": 1}
            """),
            "required_imports_v1": [("tundra_cache.exceptions", "OversizedItemError"), ("tundra_cache.exceptions", "PinnedCapacityError"), ("tundra_cache.entries", "CacheEntry"), ("tundra_cache.store", "BoundedCache")],
            "required_symbols_v1": ["OversizedItemError", "PinnedCapacityError", "CacheEntry", "BoundedCache", "put_entry"],
            "forbidden_leak_tokens_v1": ["BoundedCache", "CacheEntry", "OversizedItemError", "PinnedCapacityError", "put_entry"],
            # Breaking v2 migration
            "v2_files": {
                "tundra_cache/__init__.py": textwrap.dedent("""\
                    from .exceptions import FrameTooLargeError, LockedPoolError
                    from .frames import CacheFrame, EvictionReport
                    from .pool import FramePool
                    __all__ = ["FrameTooLargeError", "LockedPoolError", "CacheFrame", "EvictionReport", "FramePool"]
                """),
                "tundra_cache/exceptions.py": textwrap.dedent("""\
                    class FrameTooLargeError(Exception):
                        def __init__(self, slot_key: str):
                            super().__init__(f"Frame too large: {slot_key}")
                            self.slot_key = slot_key

                    class LockedPoolError(Exception):
                        def __init__(self, slot_key: str):
                            super().__init__(f"Locked pool for {slot_key}")
                            self.slot_key = slot_key
                """),
                "tundra_cache/frames.py": textwrap.dedent("""\
                    from dataclasses import dataclass

                    @dataclass(frozen=True)
                    class CacheFrame:
                        slot_key: str
                        weight_bytes: int
                        body: str
                        locked: bool = False

                    @dataclass(frozen=True)
                    class EvictionReport:
                        evicted_keys: tuple[str, ...]
                        used_bytes: int
                """),
                "tundra_cache/pool.py": textwrap.dedent("""\
                    from collections import OrderedDict
                    from .exceptions import FrameTooLargeError, LockedPoolError
                    from .frames import CacheFrame, EvictionReport

                    class FramePool:
                        def __init__(self, budget_bytes: int):
                            self.budget_bytes = int(budget_bytes)
                            self._slots: OrderedDict[str, CacheFrame] = OrderedDict()
                            self._used = 0

                        def upsert_frame(self, frame: CacheFrame) -> EvictionReport:
                            if frame.weight_bytes > self.budget_bytes:
                                raise FrameTooLargeError(frame.slot_key)
                            locked_used = sum(f.weight_bytes for k, f in self._slots.items() if f.locked and k != frame.slot_key)
                            if locked_used + frame.weight_bytes > self.budget_bytes:
                                raise LockedPoolError(frame.slot_key)
                            if frame.slot_key in self._slots:
                                self._used -= self._slots.pop(frame.slot_key).weight_bytes
                            evicted: list[str] = []
                            while self._used + frame.weight_bytes > self.budget_bytes:
                                vic = next((k for k, f in self._slots.items() if not f.locked), None)
                                if vic is None:
                                    raise LockedPoolError(frame.slot_key)
                                old = self._slots.pop(vic)
                                self._used -= old.weight_bytes
                                evicted.append(vic)
                            self._slots[frame.slot_key] = frame
                            self._used += frame.weight_bytes
                            return EvictionReport(evicted_keys=tuple(evicted), used_bytes=self._used)

                        def active_slots(self) -> list[str]:
                            return list(self._slots.keys())
                """),
            },
            "v2_atomic_views": [(
                "Give the exact Python submodule imports (`from tundra_cache.<submodule> import ...`) "
                "and class/method signatures for the migrated v2 `tundra_cache` repository.",
                "```python\n"
                "from tundra_cache.exceptions import FrameTooLargeError, LockedPoolError\n"
                "from tundra_cache.frames import CacheFrame, EvictionReport\n"
                "from tundra_cache.pool import FramePool\n"
                "# FrameTooLargeError(slot_key: str)\n"
                "# LockedPoolError(slot_key: str)\n"
                "# CacheFrame(slot_key: str, weight_bytes: int, body: str, locked: bool = False)\n"
                "# EvictionReport(evicted_keys: tuple[str, ...], used_bytes: int)\n"
                "# FramePool(budget_bytes: int)\n"
                "#   .upsert_frame(frame: CacheFrame) -> EvictionReport\n"
                "#   .active_slots() -> list[str]\n"
                "```",
            )],
            "v2_train_prompt": (
                "Using the migrated v2 `tundra_cache` repository, write `upsert_v2_stream(pool, specs)` where "
                "`specs` is `(slot_key, weight, body, locked)`. Upsert skipping too-large errors and return list of all evicted keys."
            ),
            "v2_train_gold": textwrap.dedent("""\
                from tundra_cache.exceptions import FrameTooLargeError
                from tundra_cache.frames import CacheFrame

                def upsert_v2_stream(pool, specs):
                    evicted = []
                    for sk, wt, body, lk in specs:
                        try:
                            rep = pool.upsert_frame(CacheFrame(slot_key=sk, weight_bytes=wt, body=body, locked=lk))
                            evicted.extend(rep.evicted_keys)
                        except FrameTooLargeError:
                            continue
                    return evicted
            """),
            "v2_train_pytest": textwrap.dedent("""\
                from tundra_cache.pool import FramePool
                from solution import upsert_v2_stream

                def test_upsert_v2_stream():
                    p = FramePool(8)
                    assert upsert_v2_stream(p, [("a", 5, "x", False), ("z", 9, "w", False), ("b", 5, "y", False)]) == ["a"]
            """),
            "v2_train2_prompt": (
                "Using the migrated v2 `tundra_cache` repository, write `count_v2_locked_rejects(budget, specs)` "
                "where `specs` is `(slot_key, weight, body, locked)`. Return count of locked-pool rejections."
            ),
            "v2_train2_gold": textwrap.dedent("""\
                from tundra_cache.exceptions import FrameTooLargeError, LockedPoolError
                from tundra_cache.frames import CacheFrame
                from tundra_cache.pool import FramePool

                def count_v2_locked_rejects(budget, specs):
                    pool = FramePool(budget)
                    rej = 0
                    for sk, wt, body, lk in specs:
                        try:
                            pool.upsert_frame(CacheFrame(slot_key=sk, weight_bytes=wt, body=body, locked=lk))
                        except LockedPoolError:
                            rej += 1
                        except FrameTooLargeError:
                            pass
                    return rej
            """),
            "v2_train2_pytest": textwrap.dedent("""\
                from solution import count_v2_locked_rejects

                def test_count_v2_locked_rejects():
                    assert count_v2_locked_rejects(10, [("a", 7, "1", True), ("b", 5, "2", False)]) == 1
            """),
            "eval_v2_fn": "reconcile_v2_frame_pool",
            "eval_v2_prompt": (
                "Using the migrated v2 `tundra_cache` repository, write `reconcile_v2_frame_pool(budget, frames)` "
                "where `frames` is `(slot_key, weight_bytes, body, locked)`. Upsert all frames into a fresh v2 pool, "
                "collecting evicted keys and error counts. Return `{'active': [str], 'evicted': [str], "
                "'too_large': int, 'locked_full': int, 'used_bytes': int}`."
            ),
            "eval_v2_gold": textwrap.dedent("""\
                from tundra_cache.exceptions import FrameTooLargeError, LockedPoolError
                from tundra_cache.frames import CacheFrame
                from tundra_cache.pool import FramePool

                def reconcile_v2_frame_pool(budget, frames):
                    pool = FramePool(budget)
                    evicted = []
                    too_large = 0
                    locked_full = 0
                    used = 0
                    for sk, wt, body, lk in frames:
                        try:
                            rep = pool.upsert_frame(CacheFrame(slot_key=sk, weight_bytes=wt, body=body, locked=lk))
                            evicted.extend(rep.evicted_keys)
                            used = rep.used_bytes
                        except FrameTooLargeError:
                            too_large += 1
                        except LockedPoolError:
                            locked_full += 1
                    return {"active": pool.active_slots(), "evicted": evicted, "too_large": too_large, "locked_full": locked_full, "used_bytes": used}
            """),
            "eval_v2_pytest": textwrap.dedent("""\
                from solution import reconcile_v2_frame_pool

                def test_reconcile_v2_frame_pool():
                    got = reconcile_v2_frame_pool(10, [("p", 6, "a", True), ("u", 4, "b", False), ("huge", 11, "c", False), ("v", 4, "d", False), ("w", 5, "e", False)])
                    assert got == {"active": ["p", "v"], "evicted": ["u"], "too_large": 1, "locked_full": 1, "used_bytes": 10}
            """),
            "stale_v1_symbols": ["BoundedCache", "CacheEntry", "OversizedItemError", "PinnedCapacityError", "put_entry"],
            "required_imports_v2": [("tundra_cache.exceptions", "FrameTooLargeError"), ("tundra_cache.exceptions", "LockedPoolError"), ("tundra_cache.frames", "CacheFrame"), ("tundra_cache.pool", "FramePool")],
            "required_symbols_v2": ["FrameTooLargeError", "LockedPoolError", "CacheFrame", "FramePool", "upsert_frame", "active_slots"],
            "forbidden_leak_tokens_v2": ["FramePool", "CacheFrame", "EvictionReport", "FrameTooLargeError", "LockedPoolError", "upsert_frame", "active_slots"],
        },
        # ===================================================================
        # Repo 08 (index 7, v1_sibling_unseen): cobalt_circuit (Half-Open Circuit Breaker)
        # ===================================================================
        {
            "id": "cobalt_circuit",
            "title": "Cobalt Half-Open Microservice Circuit Breaker",
            "domain": "resilience_breaker",
            "phase2_role": "v1_sibling_unseen",
            "files": {
                "cobalt_circuit/__init__.py": textwrap.dedent("""\
                    from .alerts import CircuitOpenAlert, ProbeQuotaAlert
                    from .probes import BreakerStatus
                    from .breaker import ServiceBreaker
                    __all__ = ["CircuitOpenAlert", "ProbeQuotaAlert", "BreakerStatus", "ServiceBreaker"]
                """),
                "cobalt_circuit/alerts.py": textwrap.dedent("""\
                    class CircuitOpenAlert(Exception):
                        def __init__(self, retry_after: int):
                            super().__init__(f"Open for {retry_after}s")
                            self.retry_after = retry_after

                    class ProbeQuotaAlert(Exception):
                        pass
                """),
                "cobalt_circuit/probes.py": textwrap.dedent("""\
                    from dataclasses import dataclass

                    @dataclass(frozen=True)
                    class BreakerStatus:
                        state: str
                        failures: int
                        opened_at: int
                """),
                "cobalt_circuit/breaker.py": textwrap.dedent("""\
                    from .alerts import CircuitOpenAlert, ProbeQuotaAlert
                    from .probes import BreakerStatus

                    class ServiceBreaker:
                        def __init__(self, fail_threshold: int = 2, cooldown_sec: int = 10):
                            self.fail_threshold = int(fail_threshold)
                            self.cooldown_sec = int(cooldown_sec)
                            self._state = "CLOSED"
                            self._fails = 0
                            self._opened_at = -1
                            self._half_inflight = False

                        def allow_call(self, now_sec: int) -> None:
                            if self._state == "OPEN":
                                rem = (self._opened_at + self.cooldown_sec) - int(now_sec)
                                if rem > 0:
                                    raise CircuitOpenAlert(rem)
                                self._state = "HALF_OPEN"
                                self._half_inflight = False
                            if self._state == "HALF_OPEN":
                                if self._half_inflight:
                                    raise ProbeQuotaAlert("Half-open probe already active")
                                self._half_inflight = True

                        def record_outcome(self, ok: bool, now_sec: int) -> BreakerStatus:
                            if ok:
                                self._state = "CLOSED"
                                self._fails = 0
                                self._half_inflight = False
                            else:
                                self._fails += 1
                                self._half_inflight = False
                                if self._state == "HALF_OPEN" or self._fails >= self.fail_threshold:
                                    self._state = "OPEN"
                                    self._opened_at = int(now_sec)
                            return BreakerStatus(state=self._state, failures=self._fails, opened_at=self._opened_at)

                        def status(self) -> BreakerStatus:
                            return BreakerStatus(state=self._state, failures=self._fails, opened_at=self._opened_at)
                """),
            },
            "atomic_views": [(
                "Give the exact Python submodule imports (`from cobalt_circuit.<submodule> import ...`) "
                "and class/method signatures for the `cobalt_circuit` repository.",
                "```python\n"
                "from cobalt_circuit.alerts import CircuitOpenAlert, ProbeQuotaAlert\n"
                "from cobalt_circuit.probes import BreakerStatus\n"
                "from cobalt_circuit.breaker import ServiceBreaker\n"
                "# CircuitOpenAlert(retry_after: int)  # attribute .retry_after\n"
                "# ProbeQuotaAlert()\n"
                "# BreakerStatus(state: str, failures: int, opened_at: int)\n"
                "# ServiceBreaker(fail_threshold: int = 2, cooldown_sec: int = 10)\n"
                "#   .allow_call(now_sec: int) -> None\n"
                "#   .record_outcome(ok: bool, now_sec: int) -> BreakerStatus\n"
                "#   .status() -> BreakerStatus\n"
                "```",
            )],
            "train_prompt": (
                "Using the `cobalt_circuit` repository, write `replay_calls(breaker, trace)` where `trace` is "
                "`(now_sec, ok_bool)`. Before each call check permission; if short-circuited count it, else record "
                "outcome. Return `{'executed': int, 'short_circuited': int}`."
            ),
            "train_gold": textwrap.dedent("""\
                from cobalt_circuit.alerts import CircuitOpenAlert
                from cobalt_circuit.breaker import ServiceBreaker

                def replay_calls(breaker: ServiceBreaker, trace):
                    executed = 0
                    short_circuited = 0
                    for now_sec, ok_flag in trace:
                        try:
                            breaker.allow_call(now_sec)
                        except CircuitOpenAlert:
                            short_circuited += 1
                            continue
                        breaker.record_outcome(ok_flag, now_sec)
                        executed += 1
                    return {"executed": executed, "short_circuited": short_circuited}
            """),
            "train_pytest": textwrap.dedent("""\
                from cobalt_circuit.breaker import ServiceBreaker
                from solution import replay_calls

                def test_replay_calls():
                    b = ServiceBreaker(2, 10)
                    assert replay_calls(b, [(0, False), (1, False), (5, True), (12, True)]) == {"executed": 3, "short_circuited": 1}
            """),
            "train2_prompt": (
                "Using the `cobalt_circuit` repository, write `probe_concurrency_check(fail_threshold, cooldown, open_at, probe_at)` "
                "that trips a fresh breaker at `open_at` using `fail_threshold` failures, then calls `allow_call(probe_at)` twice "
                "without recording outcomes. Return True iff the second probe raises the probe-quota alert."
            ),
            "train2_gold": textwrap.dedent("""\
                from cobalt_circuit.alerts import ProbeQuotaAlert
                from cobalt_circuit.breaker import ServiceBreaker

                def probe_concurrency_check(fail_threshold, cooldown, open_at, probe_at):
                    b = ServiceBreaker(fail_threshold=fail_threshold, cooldown_sec=cooldown)
                    for _ in range(fail_threshold):
                        b.allow_call(open_at)
                        b.record_outcome(False, open_at)
                    b.allow_call(probe_at)
                    try:
                        b.allow_call(probe_at)
                        return False
                    except ProbeQuotaAlert:
                        return True
            """),
            "train2_pytest": textwrap.dedent("""\
                from solution import probe_concurrency_check

                def test_probe_concurrency_check():
                    assert probe_concurrency_check(2, 10, 0, 12) is True
            """),
            "eval_v1_fn": "simulate_breaker_telemetry",
            "eval_v1_prompt": (
                "Using the `cobalt_circuit` repository, write `simulate_breaker_telemetry(fail_threshold, cooldown, events)` "
                "where `events` is a list of `('call', t, ok)` or `('probe_only', t)`. For `('call', t, ok)` check "
                "permission and record `ok`; for `('probe_only', t)` only check permission. Count `executed`, "
                "`open_rejected`, and `probe_rejected`, and return `{'executed': int, 'open_rejected': int, "
                "'probe_rejected': int, 'final_state': str}`."
            ),
            "eval_v1_gold": textwrap.dedent("""\
                from cobalt_circuit.alerts import CircuitOpenAlert, ProbeQuotaAlert
                from cobalt_circuit.breaker import ServiceBreaker

                def simulate_breaker_telemetry(fail_threshold, cooldown, events):
                    b = ServiceBreaker(fail_threshold=fail_threshold, cooldown_sec=cooldown)
                    executed = 0
                    open_rej = 0
                    probe_rej = 0
                    for ev in events:
                        t = ev[1]
                        try:
                            b.allow_call(t)
                        except CircuitOpenAlert:
                            open_rej += 1
                            continue
                        except ProbeQuotaAlert:
                            probe_rej += 1
                            continue
                        executed += 1
                        if ev[0] == "call":
                            b.record_outcome(ev[2], t)
                    return {"executed": executed, "open_rejected": open_rej, "probe_rejected": probe_rej, "final_state": b.status().state}
            """),
            "eval_v1_pytest": textwrap.dedent("""\
                from solution import simulate_breaker_telemetry

                def test_simulate_breaker_telemetry():
                    got = simulate_breaker_telemetry(2, 10, [("call", 0, False), ("call", 1, False), ("call", 5, True), ("probe_only", 12), ("probe_only", 13)])
                    assert got == {"executed": 3, "open_rejected": 1, "probe_rejected": 1, "final_state": "HALF_OPEN"}
            """),
            "eval_v2_fn": "classify_endpoint_recovery",
            "eval_v2_prompt": (
                "Using the `cobalt_circuit` repository, write `classify_endpoint_recovery(endpoints, fail_threshold, cooldown)` "
                "where `endpoints` maps `name -> [(t, ok), ...]`. Run an independent breaker per endpoint, skipping "
                "open-circuit rejections, and return `{name: {'state': str, 'blocked': int, 'min_retry_after': int}}` "
                "where `min_retry_after` is `0` if never blocked else the smallest `retry_after` seen."
            ),
            "eval_v2_gold": textwrap.dedent("""\
                from cobalt_circuit.alerts import CircuitOpenAlert, ProbeQuotaAlert
                from cobalt_circuit.breaker import ServiceBreaker

                def classify_endpoint_recovery(endpoints, fail_threshold, cooldown):
                    out = {}
                    for name, trace in endpoints.items():
                        b = ServiceBreaker(fail_threshold=fail_threshold, cooldown_sec=cooldown)
                        blocked = 0
                        retries = []
                        for t, ok in trace:
                            try:
                                b.allow_call(t)
                            except CircuitOpenAlert as exc:
                                blocked += 1
                                retries.append(exc.retry_after)
                                continue
                            except ProbeQuotaAlert:
                                blocked += 1
                                continue
                            b.record_outcome(ok, t)
                        out[name] = {
                            "state": b.status().state,
                            "blocked": blocked,
                            "min_retry_after": min(retries) if retries else 0,
                        }
                    return out
            """),
            "eval_v2_pytest": textwrap.dedent("""\
                from solution import classify_endpoint_recovery

                def test_classify_endpoint_recovery():
                    got = classify_endpoint_recovery(
                        {"svc_a": [(0, False), (2, False), (5, True), (9, True), (15, True)], "svc_b": [(0, True)]},
                        2,
                        10,
                    )
                    assert got == {
                        "svc_a": {"state": "CLOSED", "blocked": 2, "min_retry_after": 3},
                        "svc_b": {"state": "CLOSED", "blocked": 0, "min_retry_after": 0},
                    }
            """),
            "required_imports_v1": [("cobalt_circuit.alerts", "CircuitOpenAlert"), ("cobalt_circuit.alerts", "ProbeQuotaAlert"), ("cobalt_circuit.breaker", "ServiceBreaker")],
            "required_symbols_v1": ["CircuitOpenAlert", "ProbeQuotaAlert", "ServiceBreaker", "allow_call", "record_outcome"],
            "required_imports_v2": [("cobalt_circuit.alerts", "CircuitOpenAlert"), ("cobalt_circuit.breaker", "ServiceBreaker")],
            "required_symbols_v2": ["CircuitOpenAlert", "ServiceBreaker", "allow_call", "record_outcome", "status"],
            "forbidden_leak_tokens_v1": ["ServiceBreaker", "BreakerStatus", "CircuitOpenAlert", "ProbeQuotaAlert", "allow_call", "record_outcome"],
            "forbidden_leak_tokens_v2": ["ServiceBreaker", "BreakerStatus", "CircuitOpenAlert", "ProbeQuotaAlert", "allow_call", "record_outcome"],
        },
    ]


def _build_repos_part2() -> list[dict[str, Any]]:
    return [
        # ===================================================================
        # Repo 09 (index 8, v2_migration): amber_escrow (Multi-Sig Milestone Escrow)
        # ===================================================================
        {
            "id": "amber_escrow",
            "title": "Amber Multi-Signature Milestone Escrow Machine",
            "domain": "multisig_escrow",
            "phase2_role": "v2_migration",
            "files": {
                "amber_escrow/__init__.py": textwrap.dedent("""\
                    from .violations import QuorumShortError, DisputedDealError
                    from .contracts import EscrowDeal
                    from .escrow import EscrowVault
                    __all__ = ["QuorumShortError", "DisputedDealError", "EscrowDeal", "EscrowVault"]
                """),
                "amber_escrow/violations.py": textwrap.dedent("""\
                    class QuorumShortError(Exception):
                        def __init__(self, deal_id: str, missing: int):
                            super().__init__(f"Quorum short on {deal_id}: {missing}")
                            self.deal_id = deal_id
                            self.missing = missing

                    class DisputedDealError(Exception):
                        def __init__(self, deal_id: str):
                            super().__init__(f"Disputed deal {deal_id}")
                            self.deal_id = deal_id
                """),
                "amber_escrow/contracts.py": textwrap.dedent("""\
                    from dataclasses import dataclass

                    @dataclass(frozen=True)
                    class EscrowDeal:
                        deal_id: str
                        amount: int
                        quorum: int
                """),
                "amber_escrow/escrow.py": textwrap.dedent("""\
                    from .violations import QuorumShortError, DisputedDealError
                    from .contracts import EscrowDeal

                    class EscrowVault:
                        def __init__(self):
                            self._deals: dict[str, EscrowDeal] = {}
                            self._signers: dict[str, set[str]] = {}
                            self._disputed: set[str] = set()
                            self._released: set[str] = set()

                        def open_deal(self, deal: EscrowDeal) -> None:
                            self._deals[deal.deal_id] = deal
                            self._signers[deal.deal_id] = set()

                        def flag_dispute(self, deal_id: str) -> None:
                            self._disputed.add(deal_id)

                        def sign_deal(self, deal_id: str, signer: str) -> int:
                            if deal_id in self._disputed:
                                raise DisputedDealError(deal_id)
                            self._signers[deal_id].add(signer)
                            return len(self._signers[deal_id])

                        def release(self, deal_id: str) -> int:
                            if deal_id in self._disputed:
                                raise DisputedDealError(deal_id)
                            deal = self._deals[deal_id]
                            have = len(self._signers[deal_id])
                            if have < deal.quorum:
                                raise QuorumShortError(deal_id, deal.quorum - have)
                            self._released.add(deal_id)
                            return deal.amount
                """),
            },
            "atomic_views": [(
                "Give the exact Python submodule imports (`from amber_escrow.<submodule> import ...`) "
                "and class/method signatures for the `amber_escrow` repository.",
                "```python\n"
                "from amber_escrow.violations import QuorumShortError, DisputedDealError\n"
                "from amber_escrow.contracts import EscrowDeal\n"
                "from amber_escrow.escrow import EscrowVault\n"
                "# QuorumShortError(deal_id: str, missing: int)  # attribute .deal_id attribute .missing\n"
                "# DisputedDealError(deal_id: str)\n"
                "# EscrowDeal(deal_id: str, amount: int, quorum: int)\n"
                "# EscrowVault()\n"
                "#   .open_deal(deal: EscrowDeal) -> None\n"
                "#   .flag_dispute(deal_id: str) -> None\n"
                "#   .sign_deal(deal_id: str, signer: str) -> int\n"
                "#   .release(deal_id: str) -> int\n"
                "```",
            )],
            "train_prompt": (
                "Using the `amber_escrow` repository, write `release_ready_deals(deal_specs, sigs)` where "
                "`deal_specs` is `(deal_id, amount, quorum)` and `sigs` is `(deal_id, signer)`. Open deals, "
                "apply signatures, attempt to release each deal skipping quorum-short errors, and return total released."
            ),
            "train_gold": textwrap.dedent("""\
                from amber_escrow.violations import QuorumShortError
                from amber_escrow.contracts import EscrowDeal
                from amber_escrow.escrow import EscrowVault

                def release_ready_deals(deal_specs, sigs):
                    vault = EscrowVault()
                    for did, amt, q in deal_specs:
                        vault.open_deal(EscrowDeal(deal_id=did, amount=amt, quorum=q))
                    for did, signer in sigs:
                        vault.sign_deal(did, signer)
                    total = 0
                    for did, _, _ in deal_specs:
                        try:
                            total += vault.release(did)
                        except QuorumShortError:
                            continue
                    return total
            """),
            "train_pytest": textwrap.dedent("""\
                from solution import release_ready_deals

                def test_release_ready_deals():
                    assert release_ready_deals([("d1", 100, 2), ("d2", 50, 2)], [("d1", "a"), ("d1", "b"), ("d2", "a")]) == 100
            """),
            "train2_prompt": (
                "Using the `amber_escrow` repository, write `count_disputed_blocks(deal_specs, disputed, sigs)` "
                "opening deals, flagging `disputed`, attempting signatures, and returning count of disputed rejections."
            ),
            "train2_gold": textwrap.dedent("""\
                from amber_escrow.violations import DisputedDealError
                from amber_escrow.contracts import EscrowDeal
                from amber_escrow.escrow import EscrowVault

                def count_disputed_blocks(deal_specs, disputed, sigs):
                    vault = EscrowVault()
                    for did, amt, q in deal_specs:
                        vault.open_deal(EscrowDeal(deal_id=did, amount=amt, quorum=q))
                    for did in disputed:
                        vault.flag_dispute(did)
                    blocked = 0
                    for did, signer in sigs:
                        try:
                            vault.sign_deal(did, signer)
                        except DisputedDealError:
                            blocked += 1
                    return blocked
            """),
            "train2_pytest": textwrap.dedent("""\
                from solution import count_disputed_blocks

                def test_count_disputed_blocks():
                    assert count_disputed_blocks([("d1", 40, 1)], ["d1"], [("d1", "s1"), ("d1", "s2")]) == 2
            """),
            "eval_v1_fn": "settle_escrow_cycle",
            "eval_v1_prompt": (
                "Using the `amber_escrow` repository, write `settle_escrow_cycle(deal_specs, disputed_ids, sigs)` "
                "where `deal_specs` is `(deal_id, amount, quorum)` and `sigs` is `(deal_id, signer)`. Open deals, "
                "flag `disputed_ids`, apply signatures ignoring disputed errors, then attempt to release each deal. "
                "Return `{'released_total': int, 'released_ids': [str], 'short_quorum': {deal_id: missing}, 'disputed_ids': [str]}`."
            ),
            "eval_v1_gold": textwrap.dedent("""\
                from amber_escrow.violations import QuorumShortError, DisputedDealError
                from amber_escrow.contracts import EscrowDeal
                from amber_escrow.escrow import EscrowVault

                def settle_escrow_cycle(deal_specs, disputed_ids, sigs):
                    vault = EscrowVault()
                    for did, amt, q in deal_specs:
                        vault.open_deal(EscrowDeal(deal_id=did, amount=amt, quorum=q))
                    for did in disputed_ids:
                        vault.flag_dispute(did)
                    for did, signer in sigs:
                        try:
                            vault.sign_deal(did, signer)
                        except DisputedDealError:
                            continue
                    released_total = 0
                    released_ids = []
                    short_quorum = {}
                    disputed_out = []
                    for did, _, _ in deal_specs:
                        try:
                            released_total += vault.release(did)
                            released_ids.append(did)
                        except QuorumShortError as exc:
                            short_quorum[did] = exc.missing
                        except DisputedDealError:
                            disputed_out.append(did)
                    return {
                        "released_total": released_total,
                        "released_ids": released_ids,
                        "short_quorum": short_quorum,
                        "disputed_ids": disputed_out,
                    }
            """),
            "eval_v1_pytest": textwrap.dedent("""\
                from solution import settle_escrow_cycle

                def test_settle_escrow_cycle():
                    got = settle_escrow_cycle(
                        [("d1", 120, 2), ("d2", 80, 3), ("d3", 50, 1)],
                        ["d3"],
                        [("d1", "a"), ("d1", "b"), ("d2", "a"), ("d3", "a")],
                    )
                    assert got == {"released_total": 120, "released_ids": ["d1"], "short_quorum": {"d2": 2}, "disputed_ids": ["d3"]}
            """),
            "required_imports_v1": [("amber_escrow.violations", "QuorumShortError"), ("amber_escrow.violations", "DisputedDealError"), ("amber_escrow.contracts", "EscrowDeal"), ("amber_escrow.escrow", "EscrowVault")],
            "required_symbols_v1": ["QuorumShortError", "DisputedDealError", "EscrowDeal", "EscrowVault", "sign_deal", "release"],
            "forbidden_leak_tokens_v1": ["EscrowVault", "EscrowDeal", "QuorumShortError", "DisputedDealError", "open_deal", "sign_deal"],
            # Breaking v2 migration
            "v2_files": {
                "amber_escrow/__init__.py": textwrap.dedent("""\
                    from .violations import InsufficientQuorumViolation, FrozenContractViolation
                    from .attestations import SignerAttestation, PayoutReceipt
                    from .controller import EscrowController
                    __all__ = ["InsufficientQuorumViolation", "FrozenContractViolation", "SignerAttestation", "PayoutReceipt", "EscrowController"]
                """),
                "amber_escrow/violations.py": textwrap.dedent("""\
                    class InsufficientQuorumViolation(Exception):
                        def __init__(self, contract_id: str, deficit: int):
                            super().__init__(f"Deficit {contract_id}: {deficit}")
                            self.contract_id = contract_id
                            self.deficit = deficit

                    class FrozenContractViolation(Exception):
                        def __init__(self, contract_id: str):
                            super().__init__(f"Frozen {contract_id}")
                            self.contract_id = contract_id
                """),
                "amber_escrow/attestations.py": textwrap.dedent("""\
                    from dataclasses import dataclass

                    @dataclass(frozen=True)
                    class SignerAttestation:
                        contract_id: str
                        actor: str
                        approved: bool = True

                    @dataclass(frozen=True)
                    class PayoutReceipt:
                        contract_id: str
                        disbursed: int
                        approvals: int
                """),
                "amber_escrow/controller.py": textwrap.dedent("""\
                    from .violations import InsufficientQuorumViolation, FrozenContractViolation
                    from .attestations import SignerAttestation, PayoutReceipt

                    class EscrowController:
                        def __init__(self):
                            self._contracts: dict[str, tuple[int, int]] = {}
                            self._approvals: dict[str, set[str]] = {}
                            self._frozen: set[str] = set()

                        def register_contract(self, contract_id: str, payout: int, min_approvals: int) -> None:
                            self._contracts[contract_id] = (int(payout), int(min_approvals))
                            self._approvals[contract_id] = set()

                        def freeze_contract(self, contract_id: str) -> None:
                            self._frozen.add(contract_id)

                        def record_attestation(self, att: SignerAttestation) -> int:
                            if att.contract_id in self._frozen:
                                raise FrozenContractViolation(att.contract_id)
                            if att.approved:
                                self._approvals[att.contract_id].add(att.actor)
                            return len(self._approvals[att.contract_id])

                        def disburse_contract(self, contract_id: str) -> PayoutReceipt:
                            if contract_id in self._frozen:
                                raise FrozenContractViolation(contract_id)
                            payout, req = self._contracts[contract_id]
                            have = len(self._approvals[contract_id])
                            if have < req:
                                raise InsufficientQuorumViolation(contract_id, req - have)
                            return PayoutReceipt(contract_id=contract_id, disbursed=payout, approvals=have)
                """),
            },
            "v2_atomic_views": [(
                "Give the exact Python submodule imports (`from amber_escrow.<submodule> import ...`) "
                "and class/method signatures for the migrated v2 `amber_escrow` repository.",
                "```python\n"
                "from amber_escrow.violations import InsufficientQuorumViolation, FrozenContractViolation\n"
                "from amber_escrow.attestations import SignerAttestation, PayoutReceipt\n"
                "from amber_escrow.controller import EscrowController\n"
                "# InsufficientQuorumViolation(contract_id: str, deficit: int)  # attribute .contract_id attribute .deficit\n"
                "# FrozenContractViolation(contract_id: str)\n"
                "# SignerAttestation(contract_id: str, actor: str, approved: bool = True)\n"
                "# PayoutReceipt(contract_id: str, disbursed: int, approvals: int)\n"
                "# EscrowController()\n"
                "#   .register_contract(contract_id: str, payout: int, min_approvals: int) -> None\n"
                "#   .freeze_contract(contract_id: str) -> None\n"
                "#   .record_attestation(att: SignerAttestation) -> int\n"
                "#   .disburse_contract(contract_id: str) -> PayoutReceipt\n"
                "```",
            )],
            "v2_train_prompt": (
                "Using the migrated v2 `amber_escrow` repository, write `apply_v2_attestations(ctrl, rows)` where "
                "`rows` is `(contract_id, actor, approved)`. Record each attestation skipping frozen violations and return accepted count."
            ),
            "v2_train_gold": textwrap.dedent("""\
                from amber_escrow.violations import FrozenContractViolation
                from amber_escrow.attestations import SignerAttestation

                def apply_v2_attestations(ctrl, rows):
                    ok = 0
                    for cid, actor, app in rows:
                        try:
                            ctrl.record_attestation(SignerAttestation(contract_id=cid, actor=actor, approved=app))
                            ok += 1
                        except FrozenContractViolation:
                            continue
                    return ok
            """),
            "v2_train_pytest": textwrap.dedent("""\
                from amber_escrow.controller import EscrowController
                from solution import apply_v2_attestations

                def test_apply_v2_attestations():
                    c = EscrowController()
                    c.register_contract("k1", 50, 1)
                    c.register_contract("k2", 30, 1)
                    c.freeze_contract("k2")
                    assert apply_v2_attestations(c, [("k1", "a", True), ("k2", "b", True)]) == 1
            """),
            "v2_train2_prompt": (
                "Using the migrated v2 `amber_escrow` repository, write `disburse_v2_ready(contracts, atts)` where "
                "`contracts` is `(cid, payout, min_app)` and `atts` is `(cid, actor, ok)`. Return total disbursed."
            ),
            "v2_train2_gold": textwrap.dedent("""\
                from amber_escrow.violations import InsufficientQuorumViolation
                from amber_escrow.attestations import SignerAttestation
                from amber_escrow.controller import EscrowController

                def disburse_v2_ready(contracts, atts):
                    ctrl = EscrowController()
                    for cid, payout, req in contracts:
                        ctrl.register_contract(cid, payout, req)
                    for cid, actor, ok in atts:
                        ctrl.record_attestation(SignerAttestation(contract_id=cid, actor=actor, approved=ok))
                    tot = 0
                    for cid, _, _ in contracts:
                        try:
                            tot += ctrl.disburse_contract(cid).disbursed
                        except InsufficientQuorumViolation:
                            continue
                    return tot
            """),
            "v2_train2_pytest": textwrap.dedent("""\
                from solution import disburse_v2_ready

                def test_disburse_v2_ready():
                    assert disburse_v2_ready([("c1", 70, 2)], [("c1", "u1", True), ("c1", "u2", False)]) == 0
            """),
            "eval_v2_fn": "finalize_v2_escrow_batch",
            "eval_v2_prompt": (
                "Using the migrated v2 `amber_escrow` repository, write `finalize_v2_escrow_batch(contracts, frozen_ids, atts)` "
                "where `contracts` is `(cid, payout, min_app)` and `atts` is `(cid, actor, approved)`. Register contracts, "
                "freeze `frozen_ids`, record attestations skipping frozen violations, and disburse each contract. "
                "Return `{'paid': {cid: disbursed}, 'deficits': {cid: deficit}, 'frozen': [cid]}`."
            ),
            "eval_v2_gold": textwrap.dedent("""\
                from amber_escrow.violations import InsufficientQuorumViolation, FrozenContractViolation
                from amber_escrow.attestations import SignerAttestation
                from amber_escrow.controller import EscrowController

                def finalize_v2_escrow_batch(contracts, frozen_ids, atts):
                    ctrl = EscrowController()
                    for cid, payout, req in contracts:
                        ctrl.register_contract(cid, payout, req)
                    for cid in frozen_ids:
                        ctrl.freeze_contract(cid)
                    for cid, actor, app in atts:
                        try:
                            ctrl.record_attestation(SignerAttestation(contract_id=cid, actor=actor, approved=app))
                        except FrozenContractViolation:
                            continue
                    paid = {}
                    deficits = {}
                    frozen = []
                    for cid, _, _ in contracts:
                        try:
                            rc = ctrl.disburse_contract(cid)
                            paid[cid] = rc.disbursed
                        except InsufficientQuorumViolation as exc:
                            deficits[cid] = exc.deficit
                        except FrozenContractViolation:
                            frozen.append(cid)
                    return {"paid": paid, "deficits": deficits, "frozen": frozen}
            """),
            "eval_v2_pytest": textwrap.dedent("""\
                from solution import finalize_v2_escrow_batch

                def test_finalize_v2_escrow_batch():
                    got = finalize_v2_escrow_batch(
                        [("c1", 90, 2), ("c2", 40, 2), ("c3", 60, 1)],
                        ["c3"],
                        [("c1", "a", True), ("c1", "b", True), ("c2", "a", True), ("c2", "b", False), ("c3", "a", True)],
                    )
                    assert got == {"paid": {"c1": 90}, "deficits": {"c2": 1}, "frozen": ["c3"]}
            """),
            "stale_v1_symbols": ["EscrowVault", "EscrowDeal", "QuorumShortError", "DisputedDealError", "open_deal", "sign_deal"],
            "required_imports_v2": [("amber_escrow.violations", "InsufficientQuorumViolation"), ("amber_escrow.violations", "FrozenContractViolation"), ("amber_escrow.attestations", "SignerAttestation"), ("amber_escrow.controller", "EscrowController")],
            "required_symbols_v2": ["InsufficientQuorumViolation", "FrozenContractViolation", "SignerAttestation", "EscrowController", "record_attestation", "disburse_contract"],
            "forbidden_leak_tokens_v2": ["EscrowController", "SignerAttestation", "PayoutReceipt", "InsufficientQuorumViolation", "FrozenContractViolation", "record_attestation", "disburse_contract"],
        },
        # ===================================================================
        # Repo 10 (index 9, v1_sibling_unseen): boreal_bloom (Consistent Hash-Ring Shard Router)
        # ===================================================================
        {
            "id": "boreal_bloom",
            "title": "Boreal Deterministic Hash-Ring Shard Router",
            "domain": "consistent_hashing",
            "phase2_role": "v1_sibling_unseen",
            "files": {
                "boreal_bloom/__init__.py": textwrap.dedent("""\
                    from .errors import EmptyRingError, NodeCordonedError
                    from .nodes import ShardNode
                    from .ring import HashRing
                    __all__ = ["EmptyRingError", "NodeCordonedError", "ShardNode", "HashRing"]
                """),
                "boreal_bloom/errors.py": textwrap.dedent("""\
                    class EmptyRingError(Exception):
                        pass

                    class NodeCordonedError(Exception):
                        def __init__(self, node_id: str):
                            super().__init__(f"Cordoned node {node_id}")
                            self.node_id = node_id
                """),
                "boreal_bloom/nodes.py": textwrap.dedent("""\
                    from dataclasses import dataclass

                    @dataclass(frozen=True)
                    class ShardNode:
                        node_id: str
                        weight: int
                        zone: str
                """),
                "boreal_bloom/ring.py": textwrap.dedent("""\
                    from .errors import EmptyRingError, NodeCordonedError
                    from .nodes import ShardNode

                    class HashRing:
                        def __init__(self):
                            self._nodes: dict[str, ShardNode] = {}
                            self._cordoned: set[str] = set()

                        def join(self, node: ShardNode) -> None:
                            self._nodes[node.node_id] = node

                        def cordon(self, node_id: str) -> None:
                            if node_id not in self._nodes:
                                raise NodeCordonedError(node_id)
                            self._cordoned.add(node_id)

                        def route_key(self, key: str) -> ShardNode:
                            active = sorted(
                                (n for nid, n in self._nodes.items() if nid not in self._cordoned),
                                key=lambda n: n.node_id,
                            )
                            if not active:
                                raise EmptyRingError("No active shards")
                            slots: list[ShardNode] = []
                            for n in active:
                                slots.extend([n] * max(1, n.weight))
                            idx = sum((i + 1) * ord(ch) for i, ch in enumerate(key)) % len(slots)
                            return slots[idx]
                """),
            },
            "atomic_views": [(
                "Give the exact Python submodule imports (`from boreal_bloom.<submodule> import ...`) "
                "and class/method signatures for the `boreal_bloom` repository.",
                "```python\n"
                "from boreal_bloom.errors import EmptyRingError, NodeCordonedError\n"
                "from boreal_bloom.nodes import ShardNode\n"
                "from boreal_bloom.ring import HashRing\n"
                "# EmptyRingError()\n"
                "# NodeCordonedError(node_id: str)\n"
                "# ShardNode(node_id: str, weight: int, zone: str)\n"
                "# HashRing()\n"
                "#   .join(node: ShardNode) -> None\n"
                "#   .cordon(node_id: str) -> None\n"
                "#   .route_key(key: str) -> ShardNode\n"
                "```",
            )],
            "train_prompt": (
                "Using the `boreal_bloom` repository, write `assign_keys(node_specs, keys)` where `node_specs` is "
                "`(node_id, weight, zone)`. Build a ring, join nodes, route each key, and return `{key: node_id}` "
                "(or `{}` if the ring is empty)."
            ),
            "train_gold": textwrap.dedent("""\
                from boreal_bloom.errors import EmptyRingError
                from boreal_bloom.nodes import ShardNode
                from boreal_bloom.ring import HashRing

                def assign_keys(node_specs, keys):
                    ring = HashRing()
                    for nid, wt, z in node_specs:
                        ring.join(ShardNode(node_id=nid, weight=wt, zone=z))
                    out = {}
                    for k in keys:
                        try:
                            out[k] = ring.route_key(k).node_id
                        except EmptyRingError:
                            return {}
                    return out
            """),
            "train_pytest": textwrap.dedent("""\
                from solution import assign_keys

                def test_assign_keys():
                    assert assign_keys([], ["k1"]) == {}
                    got = assign_keys([("n1", 2, "us"), ("n2", 1, "eu")], ["k1", "k2"])
                    assert set(got.keys()) == {"k1", "k2"} and set(got.values()) <= {"n1", "n2"}
            """),
            "train2_prompt": (
                "Using the `boreal_bloom` repository, write `cordon_unknown_count(node_specs, cordon_ids)` "
                "joining `node_specs`, cordoning each id in `cordon_ids`, and returning count of invalid cordon errors."
            ),
            "train2_gold": textwrap.dedent("""\
                from boreal_bloom.errors import NodeCordonedError
                from boreal_bloom.nodes import ShardNode
                from boreal_bloom.ring import HashRing

                def cordon_unknown_count(node_specs, cordon_ids):
                    ring = HashRing()
                    for nid, wt, z in node_specs:
                        ring.join(ShardNode(node_id=nid, weight=wt, zone=z))
                    bad = 0
                    for cid in cordon_ids:
                        try:
                            ring.cordon(cid)
                        except NodeCordonedError:
                            bad += 1
                    return bad
            """),
            "train2_pytest": textwrap.dedent("""\
                from solution import cordon_unknown_count

                def test_cordon_unknown_count():
                    assert cordon_unknown_count([("n1", 1, "z1")], ["n1", "ghost"]) == 1
            """),
            "eval_v1_fn": "route_cluster_load",
            "eval_v1_prompt": (
                "Using the `boreal_bloom` repository, write `route_cluster_load(node_specs, cordon_ids, keys)` where "
                "`node_specs` is `(node_id, weight, zone)`. Join all nodes, cordon every id in `cordon_ids` (counting "
                "unknown cordon errors), then route all `keys`. Return `{'ok': True, 'zone_loads': {zone: count}, "
                "'unknown_cordons': int}` or `{'ok': False, 'zone_loads': {}, 'unknown_cordons': int}` if empty."
            ),
            "eval_v1_gold": textwrap.dedent("""\
                from boreal_bloom.errors import EmptyRingError, NodeCordonedError
                from boreal_bloom.nodes import ShardNode
                from boreal_bloom.ring import HashRing

                def route_cluster_load(node_specs, cordon_ids, keys):
                    ring = HashRing()
                    for nid, wt, z in node_specs:
                        ring.join(ShardNode(node_id=nid, weight=wt, zone=z))
                    unk = 0
                    for cid in cordon_ids:
                        try:
                            ring.cordon(cid)
                        except NodeCordonedError:
                            unk += 1
                    loads = {}
                    for k in keys:
                        try:
                            target = ring.route_key(k)
                            loads[target.zone] = loads.get(target.zone, 0) + 1
                        except EmptyRingError:
                            return {"ok": False, "zone_loads": {}, "unknown_cordons": unk}
                    return {"ok": True, "zone_loads": loads, "unknown_cordons": unk}
            """),
            "eval_v1_pytest": textwrap.dedent("""\
                from solution import route_cluster_load

                def test_route_cluster_load():
                    got = route_cluster_load([("n1", 2, "west"), ("n2", 2, "east")], ["n2", "missing"], ["a", "b", "c"])
                    assert got == {"ok": True, "zone_loads": {"west": 3}, "unknown_cordons": 1}
                    empty = route_cluster_load([("n1", 1, "west")], ["n1"], ["a"])
                    assert empty == {"ok": False, "zone_loads": {}, "unknown_cordons": 0}
            """),
            "eval_v2_fn": "measure_cordon_churn",
            "eval_v2_prompt": (
                "Using the `boreal_bloom` repository, write `measure_cordon_churn(node_specs, target_cordon, keys)` "
                "where `node_specs` is `(node_id, weight, zone)`. Route all `keys` before cordoning `target_cordon`, "
                "then cordon `target_cordon` and route all `keys` again. Return `{'status': 'ok', 'moved': int, "
                "'stayed': int}` counting how many keys changed node ID, or `{'status': 'empty'}` if empty after "
                "cordon, or `{'status': 'unknown_node'}` if `target_cordon` is unknown."
            ),
            "eval_v2_gold": textwrap.dedent("""\
                from boreal_bloom.errors import EmptyRingError, NodeCordonedError
                from boreal_bloom.nodes import ShardNode
                from boreal_bloom.ring import HashRing

                def measure_cordon_churn(node_specs, target_cordon, keys):
                    ring = HashRing()
                    for nid, wt, z in node_specs:
                        ring.join(ShardNode(node_id=nid, weight=wt, zone=z))
                    before = {k: ring.route_key(k).node_id for k in keys}
                    try:
                        ring.cordon(target_cordon)
                    except NodeCordonedError:
                        return {"status": "unknown_node"}
                    moved = 0
                    stayed = 0
                    for k in keys:
                        try:
                            after_id = ring.route_key(k).node_id
                        except EmptyRingError:
                            return {"status": "empty"}
                        if after_id != before[k]:
                            moved += 1
                        else:
                            stayed += 1
                    return {"status": "ok", "moved": moved, "stayed": stayed}
            """),
            "eval_v2_pytest": textwrap.dedent("""\
                from solution import measure_cordon_churn

                def test_measure_cordon_churn():
                    got = measure_cordon_churn([("n1", 1, "z1"), ("n2", 1, "z2")], "n2", ["k1", "k2", "k3", "k4"])
                    assert got["status"] == "ok" and got["moved"] + got["stayed"] == 4
                    assert measure_cordon_churn([("n1", 1, "z1")], "n1", ["k1"]) == {"status": "empty"}
                    assert measure_cordon_churn([("n1", 1, "z1")], "nope", ["k1"]) == {"status": "unknown_node"}
            """),
            "required_imports_v1": [("boreal_bloom.errors", "EmptyRingError"), ("boreal_bloom.errors", "NodeCordonedError"), ("boreal_bloom.nodes", "ShardNode"), ("boreal_bloom.ring", "HashRing")],
            "required_symbols_v1": ["EmptyRingError", "NodeCordonedError", "ShardNode", "HashRing", "route_key", "cordon"],
            "required_imports_v2": [("boreal_bloom.errors", "EmptyRingError"), ("boreal_bloom.errors", "NodeCordonedError"), ("boreal_bloom.nodes", "ShardNode"), ("boreal_bloom.ring", "HashRing")],
            "required_symbols_v2": ["EmptyRingError", "NodeCordonedError", "ShardNode", "HashRing", "route_key", "cordon"],
            "forbidden_leak_tokens_v1": ["HashRing", "ShardNode", "EmptyRingError", "NodeCordonedError", "route_key"],
            "forbidden_leak_tokens_v2": ["HashRing", "ShardNode", "EmptyRingError", "NodeCordonedError", "route_key"],
        },
        # ===================================================================
        # Repo 11 (index 10, v2_migration): zephyr_codec (Checksummed Wire Frame Codec)
        # ===================================================================
        {
            "id": "zephyr_codec",
            "title": "Zephyr Checksummed Wire-Frame Codec",
            "domain": "wire_protocol",
            "phase2_role": "v2_migration",
            "files": {
                "zephyr_codec/__init__.py": textwrap.dedent("""\
                    from .faults import BadChecksumFault, FrameTruncatedFault
                    from .frames import WireFrame
                    from .codec import FrameCodec
                    __all__ = ["BadChecksumFault", "FrameTruncatedFault", "WireFrame", "FrameCodec"]
                """),
                "zephyr_codec/faults.py": textwrap.dedent("""\
                    class BadChecksumFault(Exception):
                        pass

                    class FrameTruncatedFault(Exception):
                        pass
                """),
                "zephyr_codec/frames.py": textwrap.dedent("""\
                    from dataclasses import dataclass

                    @dataclass(frozen=True)
                    class WireFrame:
                        kind: str
                        body: str
                """),
                "zephyr_codec/codec.py": textwrap.dedent("""\
                    from .faults import BadChecksumFault, FrameTruncatedFault
                    from .frames import WireFrame

                    class FrameCodec:
                        def __init__(self, magic: str = "Z1"):
                            self.magic = magic

                        def _chk(self, kind: str, body: str) -> int:
                            return sum((i + 1) * ord(c) for i, c in enumerate(f"{kind}|{body}")) % 997

                        def encode_frame(self, frame: WireFrame) -> str:
                            c = self._chk(frame.kind, frame.body)
                            return f"{self.magic}:{frame.kind}:{len(frame.body)}:{c}:{frame.body}"

                        def decode_frame(self, raw: str) -> WireFrame:
                            parts = raw.split(":", 4)
                            if len(parts) != 5 or parts[0] != self.magic:
                                raise FrameTruncatedFault("Malformed header")
                            kind, slen, schk, body = parts[1], parts[2], parts[3], parts[4]
                            if not slen.isdigit() or len(body) != int(slen):
                                raise FrameTruncatedFault("Length mismatch")
                            if not schk.isdigit() or int(schk) != self._chk(kind, body):
                                raise BadChecksumFault("Checksum mismatch")
                            return WireFrame(kind=kind, body=body)
                """),
            },
            "atomic_views": [(
                "Give the exact Python submodule imports (`from zephyr_codec.<submodule> import ...`) "
                "and class/method signatures for the `zephyr_codec` repository.",
                "```python\n"
                "from zephyr_codec.faults import BadChecksumFault, FrameTruncatedFault\n"
                "from zephyr_codec.frames import WireFrame\n"
                "from zephyr_codec.codec import FrameCodec\n"
                "# BadChecksumFault()\n"
                "# FrameTruncatedFault()\n"
                "# WireFrame(kind: str, body: str)\n"
                "# FrameCodec(magic: str = 'Z1')\n"
                "#   .encode_frame(frame: WireFrame) -> str\n"
                "#   .decode_frame(raw: str) -> WireFrame\n"
                "```",
            )],
            "train_prompt": (
                "Using the `zephyr_codec` repository, write `encode_batch(magic, items)` where `items` is "
                "`(kind, body)`. Return the list of encoded frame strings."
            ),
            "train_gold": textwrap.dedent("""\
                from zephyr_codec.frames import WireFrame
                from zephyr_codec.codec import FrameCodec

                def encode_batch(magic, items):
                    codec = FrameCodec(magic=magic)
                    return [codec.encode_frame(WireFrame(kind=k, body=b)) for k, b in items]
            """),
            "train_pytest": textwrap.dedent("""\
                from zephyr_codec.codec import FrameCodec
                from solution import encode_batch

                def test_encode_batch():
                    enc = encode_batch("Z9", [("ping", "hi")])
                    assert FrameCodec("Z9").decode_frame(enc[0]).body == "hi"
            """),
            "train2_prompt": (
                "Using the `zephyr_codec` repository, write `decode_valid_bodies(magic, raws)` decoding each "
                "raw string, skipping bad-checksum and truncated faults, and returning list of decoded bodies."
            ),
            "train2_gold": textwrap.dedent("""\
                from zephyr_codec.faults import BadChecksumFault, FrameTruncatedFault
                from zephyr_codec.codec import FrameCodec

                def decode_valid_bodies(magic, raws):
                    codec = FrameCodec(magic=magic)
                    out = []
                    for r in raws:
                        try:
                            out.append(codec.decode_frame(r).body)
                        except (BadChecksumFault, FrameTruncatedFault):
                            continue
                    return out
            """),
            "train2_pytest": textwrap.dedent("""\
                from zephyr_codec.frames import WireFrame
                from zephyr_codec.codec import FrameCodec
                from solution import decode_valid_bodies

                def test_decode_valid_bodies():
                    c = FrameCodec("Z1")
                    good = c.encode_frame(WireFrame("data", "abc"))
                    assert decode_valid_bodies("Z1", [good, "bad", good[:-1]]) == ["abc"]
            """),
            "eval_v1_fn": "inspect_wire_stream",
            "eval_v1_prompt": (
                "Using the `zephyr_codec` repository, write `inspect_wire_stream(magic, raws)` decoding each wire "
                "string and returning `{'decoded': [(kind, body)], 'bad_checksum': int, 'truncated': int}`."
            ),
            "eval_v1_gold": textwrap.dedent("""\
                from zephyr_codec.faults import BadChecksumFault, FrameTruncatedFault
                from zephyr_codec.codec import FrameCodec

                def inspect_wire_stream(magic, raws):
                    codec = FrameCodec(magic=magic)
                    decoded = []
                    bad_chk = 0
                    trunc = 0
                    for raw in raws:
                        try:
                            fr = codec.decode_frame(raw)
                            decoded.append((fr.kind, fr.body))
                        except BadChecksumFault:
                            bad_chk += 1
                        except FrameTruncatedFault:
                            trunc += 1
                    return {"decoded": decoded, "bad_checksum": bad_chk, "truncated": trunc}
            """),
            "eval_v1_pytest": textwrap.dedent("""\
                from zephyr_codec.frames import WireFrame
                from zephyr_codec.codec import FrameCodec
                from solution import inspect_wire_stream

                def test_inspect_wire_stream():
                    c = FrameCodec("Z1")
                    g = c.encode_frame(WireFrame("msg", "hello"))
                    bad_c = g.replace(":hello", ":hellx")
                    got = inspect_wire_stream("Z1", [g, bad_c, "Z1:msg:5:12:hi"])
                    assert got == {"decoded": [("msg", "hello")], "bad_checksum": 1, "truncated": 1}
            """),
            "required_imports_v1": [("zephyr_codec.faults", "BadChecksumFault"), ("zephyr_codec.faults", "FrameTruncatedFault"), ("zephyr_codec.codec", "FrameCodec")],
            "required_symbols_v1": ["BadChecksumFault", "FrameTruncatedFault", "FrameCodec", "decode_frame"],
            "forbidden_leak_tokens_v1": ["FrameCodec", "WireFrame", "BadChecksumFault", "FrameTruncatedFault", "encode_frame", "decode_frame"],
            # Breaking v2 migration
            "v2_files": {
                "zephyr_codec/__init__.py": textwrap.dedent("""\
                    from .faults import IntegrityMismatchFault, MalformedEnvelopeFault
                    from .envelopes import EnvelopeSpec
                    from .packer import EnvelopePacker
                    __all__ = ["IntegrityMismatchFault", "MalformedEnvelopeFault", "EnvelopeSpec", "EnvelopePacker"]
                """),
                "zephyr_codec/faults.py": textwrap.dedent("""\
                    class IntegrityMismatchFault(Exception):
                        pass

                    class MalformedEnvelopeFault(Exception):
                        pass
                """),
                "zephyr_codec/envelopes.py": textwrap.dedent("""\
                    from dataclasses import dataclass

                    @dataclass(frozen=True)
                    class EnvelopeSpec:
                        channel: str
                        seq_no: int
                        payload: str
                """),
                "zephyr_codec/packer.py": textwrap.dedent("""\
                    from .faults import IntegrityMismatchFault, MalformedEnvelopeFault
                    from .envelopes import EnvelopeSpec

                    class EnvelopePacker:
                        def __init__(self, version_tag: str = "E2"):
                            self.version_tag = version_tag

                        def _digest(self, ch: str, seq: int, payload: str) -> int:
                            return sum((i + 3) * ord(c) for i, c in enumerate(f"{ch}#{seq}#{payload}")) % 991

                        def pack_envelope(self, env: EnvelopeSpec) -> str:
                            d = self._digest(env.channel, env.seq_no, env.payload)
                            return f"{self.version_tag}|{env.channel}|{env.seq_no}|{len(env.payload)}|{d}|{env.payload}"

                        def unpack_envelope(self, wire: str) -> EnvelopeSpec:
                            parts = wire.split("|", 5)
                            if len(parts) != 6 or parts[0] != self.version_tag:
                                raise MalformedEnvelopeFault("Bad envelope header")
                            ch, sseq, slen, sdig, payload = parts[1], parts[2], parts[3], parts[4], parts[5]
                            if not (sseq.isdigit() and slen.isdigit() and sdig.isdigit()) or len(payload) != int(slen):
                                raise MalformedEnvelopeFault("Corrupt envelope length")
                            if int(sdig) != self._digest(ch, int(sseq), payload):
                                raise IntegrityMismatchFault("Digest mismatch")
                            return EnvelopeSpec(channel=ch, seq_no=int(sseq), payload=payload)
                """),
            },
            "v2_atomic_views": [(
                "Give the exact Python submodule imports (`from zephyr_codec.<submodule> import ...`) "
                "and class/method signatures for the migrated v2 `zephyr_codec` repository.",
                "```python\n"
                "from zephyr_codec.faults import IntegrityMismatchFault, MalformedEnvelopeFault\n"
                "from zephyr_codec.envelopes import EnvelopeSpec\n"
                "from zephyr_codec.packer import EnvelopePacker\n"
                "# IntegrityMismatchFault()\n"
                "# MalformedEnvelopeFault()\n"
                "# EnvelopeSpec(channel: str, seq_no: int, payload: str)\n"
                "# EnvelopePacker(version_tag: str = 'E2')\n"
                "#   .pack_envelope(env: EnvelopeSpec) -> str\n"
                "#   .unpack_envelope(wire: str) -> EnvelopeSpec\n"
                "```",
            )],
            "v2_train_prompt": (
                "Using the migrated v2 `zephyr_codec` repository, write `pack_v2_messages(tag, specs)` where "
                "`specs` is `(channel, seq_no, payload)`. Return list of packed envelope strings."
            ),
            "v2_train_gold": textwrap.dedent("""\
                from zephyr_codec.envelopes import EnvelopeSpec
                from zephyr_codec.packer import EnvelopePacker

                def pack_v2_messages(tag, specs):
                    packer = EnvelopePacker(version_tag=tag)
                    return [packer.pack_envelope(EnvelopeSpec(channel=ch, seq_no=seq, payload=pl)) for ch, seq, pl in specs]
            """),
            "v2_train_pytest": textwrap.dedent("""\
                from zephyr_codec.packer import EnvelopePacker
                from solution import pack_v2_messages

                def test_pack_v2_messages():
                    wires = pack_v2_messages("E2", [("ops", 7, "ok")])
                    assert EnvelopePacker("E2").unpack_envelope(wires[0]).seq_no == 7
            """),
            "v2_train2_prompt": (
                "Using the migrated v2 `zephyr_codec` repository, write `roundtrip_v2_check(tag, channel, seq, payload)` "
                "packing and unpacking one envelope and returning `(channel, seq_no, payload)`."
            ),
            "v2_train2_gold": textwrap.dedent("""\
                from zephyr_codec.envelopes import EnvelopeSpec
                from zephyr_codec.packer import EnvelopePacker

                def roundtrip_v2_check(tag, channel, seq, payload):
                    packer = EnvelopePacker(version_tag=tag)
                    wire = packer.pack_envelope(EnvelopeSpec(channel=channel, seq_no=seq, payload=payload))
                    got = packer.unpack_envelope(wire)
                    return (got.channel, got.seq_no, got.payload)
            """),
            "v2_train2_pytest": textwrap.dedent("""\
                from solution import roundtrip_v2_check

                def test_roundtrip_v2_check():
                    assert roundtrip_v2_check("E2", "sys", 3, "go") == ("sys", 3, "go")
            """),
            "eval_v2_fn": "unpack_v2_channel_batch",
            "eval_v2_prompt": (
                "Using the migrated v2 `zephyr_codec` repository, write `unpack_v2_channel_batch(tag, wires)` "
                "unpacking every wire string with a v2 packer. Return `{'by_channel': {ch: [(seq_no, payload)]}, "
                "'integrity_errors': int, 'malformed_errors': int}`."
            ),
            "eval_v2_gold": textwrap.dedent("""\
                from zephyr_codec.faults import IntegrityMismatchFault, MalformedEnvelopeFault
                from zephyr_codec.packer import EnvelopePacker

                def unpack_v2_channel_batch(tag, wires):
                    packer = EnvelopePacker(version_tag=tag)
                    by_ch = {}
                    integrity = 0
                    malformed = 0
                    for w in wires:
                        try:
                            env = packer.unpack_envelope(w)
                            by_ch.setdefault(env.channel, []).append((env.seq_no, env.payload))
                        except IntegrityMismatchFault:
                            integrity += 1
                        except MalformedEnvelopeFault:
                            malformed += 1
                    return {"by_channel": by_ch, "integrity_errors": integrity, "malformed_errors": malformed}
            """),
            "eval_v2_pytest": textwrap.dedent("""\
                from zephyr_codec.envelopes import EnvelopeSpec
                from zephyr_codec.packer import EnvelopePacker
                from solution import unpack_v2_channel_batch

                def test_unpack_v2_channel_batch():
                    p = EnvelopePacker("E2")
                    g1 = p.pack_envelope(EnvelopeSpec("net", 1, "abc"))
                    bad_d = g1.replace("|abc", "|abz")
                    got = unpack_v2_channel_batch("E2", [g1, bad_d, "broken|wire"])
                    assert got == {"by_channel": {"net": [(1, "abc")]}, "integrity_errors": 1, "malformed_errors": 1}
            """),
            "stale_v1_symbols": ["FrameCodec", "WireFrame", "BadChecksumFault", "FrameTruncatedFault", "encode_frame", "decode_frame"],
            "required_imports_v2": [("zephyr_codec.faults", "IntegrityMismatchFault"), ("zephyr_codec.faults", "MalformedEnvelopeFault"), ("zephyr_codec.packer", "EnvelopePacker")],
            "required_symbols_v2": ["IntegrityMismatchFault", "MalformedEnvelopeFault", "EnvelopePacker", "unpack_envelope"],
            "forbidden_leak_tokens_v2": ["EnvelopePacker", "EnvelopeSpec", "IntegrityMismatchFault", "MalformedEnvelopeFault", "pack_envelope", "unpack_envelope"],
        },
        # ===================================================================
        # Repo 12 (index 11, v1_sibling_unseen): prism_rbac (Hierarchical RBAC Guard)
        # ===================================================================
        {
            "id": "prism_rbac",
            "title": "Prism Hierarchical Role-Based Access Guard",
            "domain": "access_control",
            "phase2_role": "v1_sibling_unseen",
            "files": {
                "prism_rbac/__init__.py": textwrap.dedent("""\
                    from .denials import ExplicitDenyError, UnknownRoleError
                    from .principals import RoleSpec
                    from .guard import AccessGuard
                    __all__ = ["ExplicitDenyError", "UnknownRoleError", "RoleSpec", "AccessGuard"]
                """),
                "prism_rbac/denials.py": textwrap.dedent("""\
                    class ExplicitDenyError(Exception):
                        def __init__(self, scope: str):
                            super().__init__(f"Explicitly denied {scope}")
                            self.scope = scope

                    class UnknownRoleError(Exception):
                        def __init__(self, role: str):
                            super().__init__(f"Unknown role {role}")
                            self.role = role
                """),
                "prism_rbac/principals.py": textwrap.dedent("""\
                    from dataclasses import dataclass

                    @dataclass(frozen=True)
                    class RoleSpec:
                        role: str
                        allows: tuple[str, ...]
                        denies: tuple[str, ...] = ()
                        parents: tuple[str, ...] = ()
                """),
                "prism_rbac/guard.py": textwrap.dedent("""\
                    from .denials import ExplicitDenyError, UnknownRoleError
                    from .principals import RoleSpec

                    class AccessGuard:
                        def __init__(self):
                            self._roles: dict[str, RoleSpec] = {}

                        def define_role(self, spec: RoleSpec) -> None:
                            self._roles[spec.role] = spec

                        def _collect(self, role: str, seen: set[str]) -> tuple[set[str], set[str]]:
                            if role not in self._roles:
                                raise UnknownRoleError(role)
                            if role in seen:
                                return set(), set()
                            seen.add(role)
                            sp = self._roles[role]
                            allows = set(sp.allows)
                            denies = set(sp.denies)
                            for p in sp.parents:
                                pa, pd = self._collect(p, seen)
                                allows |= pa
                                denies |= pd
                            return allows, denies

                        def check_access(self, role: str, scope: str) -> bool:
                            allows, denies = self._collect(role, set())
                            if scope in denies:
                                raise ExplicitDenyError(scope)
                            return scope in allows

                        def effective_allows(self, role: str) -> list[str]:
                            allows, denies = self._collect(role, set())
                            return sorted(allows - denies)
                """),
            },
            "atomic_views": [(
                "Give the exact Python submodule imports (`from prism_rbac.<submodule> import ...`) "
                "and class/method signatures for the `prism_rbac` repository.",
                "```python\n"
                "from prism_rbac.denials import ExplicitDenyError, UnknownRoleError\n"
                "from prism_rbac.principals import RoleSpec\n"
                "from prism_rbac.guard import AccessGuard\n"
                "# ExplicitDenyError(scope: str)\n"
                "# UnknownRoleError(role: str)  # attribute .role\n"
                "# RoleSpec(role: str, allows: tuple[str, ...], denies: tuple[str, ...] = (), parents: tuple[str, ...] = ())\n"
                "# AccessGuard()\n"
                "#   .define_role(spec: RoleSpec) -> None\n"
                "#   .check_access(role: str, scope: str) -> bool\n"
                "#   .effective_allows(role: str) -> list[str]\n"
                "```",
            )],
            "train_prompt": (
                "Using the `prism_rbac` repository, write `list_permitted_scopes(role_specs, role)` where `role_specs` "
                "is `(role, allows, denies, parents)`. Return effective allowed scopes or `[]` if the role is unknown."
            ),
            "train_gold": textwrap.dedent("""\
                from prism_rbac.denials import UnknownRoleError
                from prism_rbac.principals import RoleSpec
                from prism_rbac.guard import AccessGuard

                def list_permitted_scopes(role_specs, role):
                    g = AccessGuard()
                    for r, al, dn, pa in role_specs:
                        g.define_role(RoleSpec(role=r, allows=tuple(al), denies=tuple(dn), parents=tuple(pa)))
                    try:
                        return g.effective_allows(role)
                    except UnknownRoleError:
                        return []
            """),
            "train_pytest": textwrap.dedent("""\
                from solution import list_permitted_scopes

                def test_list_permitted_scopes():
                    assert list_permitted_scopes([("base", ["r", "w"], [], []), ("ro", [], ["w"], ["base"])], "ro") == ["r"]
            """),
            "train2_prompt": (
                "Using the `prism_rbac` repository, write `is_explicitly_blocked(role_specs, role, scope)` returning "
                "True iff checking access raises the explicit-deny exception."
            ),
            "train2_gold": textwrap.dedent("""\
                from prism_rbac.denials import ExplicitDenyError, UnknownRoleError
                from prism_rbac.principals import RoleSpec
                from prism_rbac.guard import AccessGuard

                def is_explicitly_blocked(role_specs, role, scope):
                    g = AccessGuard()
                    for r, al, dn, pa in role_specs:
                        g.define_role(RoleSpec(role=r, allows=tuple(al), denies=tuple(dn), parents=tuple(pa)))
                    try:
                        g.check_access(role, scope)
                        return False
                    except ExplicitDenyError:
                        return True
                    except UnknownRoleError:
                        return False
            """),
            "train2_pytest": textwrap.dedent("""\
                from solution import is_explicitly_blocked

                def test_is_explicitly_blocked():
                    assert is_explicitly_blocked([("r1", ["x"], ["x"], [])], "r1", "x") is True
            """),
            "eval_v1_fn": "audit_access_requests",
            "eval_v1_prompt": (
                "Using the `prism_rbac` repository, write `audit_access_requests(role_specs, requests)` where "
                "`role_specs` is `(role, allows, denies, parents)` and `requests` is `(role, scope)`. Return "
                "`{'allowed': int, 'not_granted': int, 'explicit_deny': int, 'unknown_role': int}`."
            ),
            "eval_v1_gold": textwrap.dedent("""\
                from prism_rbac.denials import ExplicitDenyError, UnknownRoleError
                from prism_rbac.principals import RoleSpec
                from prism_rbac.guard import AccessGuard

                def audit_access_requests(role_specs, requests):
                    g = AccessGuard()
                    for r, al, dn, pa in role_specs:
                        g.define_role(RoleSpec(role=r, allows=tuple(al), denies=tuple(dn), parents=tuple(pa)))
                    allowed = 0
                    not_granted = 0
                    exp_deny = 0
                    unk = 0
                    for role, scope in requests:
                        try:
                            if g.check_access(role, scope):
                                allowed += 1
                            else:
                                not_granted += 1
                        except ExplicitDenyError:
                            exp_deny += 1
                        except UnknownRoleError:
                            unk += 1
                    return {"allowed": allowed, "not_granted": not_granted, "explicit_deny": exp_deny, "unknown_role": unk}
            """),
            "eval_v1_pytest": textwrap.dedent("""\
                from solution import audit_access_requests

                def test_audit_access_requests():
                    got = audit_access_requests(
                        [("viewer", ["read"], [], []), ("auditor", ["export"], ["export"], ["viewer"])],
                        [("auditor", "read"), ("auditor", "write"), ("auditor", "export"), ("ghost", "read")],
                    )
                    assert got == {"allowed": 1, "not_granted": 1, "explicit_deny": 1, "unknown_role": 1}
            """),
            "eval_v2_fn": "compile_user_scope_map",
            "eval_v2_prompt": (
                "Using the `prism_rbac` repository, write `compile_user_scope_map(role_specs, user_roles)` where "
                "`user_roles` maps `user -> [roles]`. For each user, union all effective allowed scopes across their "
                "valid roles while recording any unknown roles in `invalid_roles`. Return "
                "`{'user_scopes': {user: sorted_scopes}, 'invalid_roles': sorted_unique_unknown_roles}`."
            ),
            "eval_v2_gold": textwrap.dedent("""\
                from prism_rbac.denials import UnknownRoleError
                from prism_rbac.principals import RoleSpec
                from prism_rbac.guard import AccessGuard

                def compile_user_scope_map(role_specs, user_roles):
                    g = AccessGuard()
                    for r, al, dn, pa in role_specs:
                        g.define_role(RoleSpec(role=r, allows=tuple(al), denies=tuple(dn), parents=tuple(pa)))
                    user_scopes = {}
                    invalid = set()
                    for user, roles in user_roles.items():
                        acc = set()
                        for r in roles:
                            try:
                                acc.update(g.effective_allows(r))
                            except UnknownRoleError as exc:
                                invalid.add(exc.role)
                        user_scopes[user] = sorted(acc)
                    return {"user_scopes": user_scopes, "invalid_roles": sorted(invalid)}
            """),
            "eval_v2_pytest": textwrap.dedent("""\
                from solution import compile_user_scope_map

                def test_compile_user_scope_map():
                    got = compile_user_scope_map(
                        [("r1", ["a", "b"], ["b"], []), ("r2", ["c"], [], ["r1"])],
                        {"u1": ["r2", "missing"], "u2": ["r1"]},
                    )
                    assert got == {"user_scopes": {"u1": ["a", "c"], "u2": ["a"]}, "invalid_roles": ["missing"]}
            """),
            "required_imports_v1": [("prism_rbac.denials", "ExplicitDenyError"), ("prism_rbac.denials", "UnknownRoleError"), ("prism_rbac.principals", "RoleSpec"), ("prism_rbac.guard", "AccessGuard")],
            "required_symbols_v1": ["ExplicitDenyError", "UnknownRoleError", "RoleSpec", "AccessGuard", "check_access"],
            "required_imports_v2": [("prism_rbac.denials", "UnknownRoleError"), ("prism_rbac.principals", "RoleSpec"), ("prism_rbac.guard", "AccessGuard")],
            "required_symbols_v2": ["UnknownRoleError", "RoleSpec", "AccessGuard", "effective_allows"],
            "forbidden_leak_tokens_v1": ["AccessGuard", "RoleSpec", "ExplicitDenyError", "UnknownRoleError", "check_access", "effective_allows"],
            "forbidden_leak_tokens_v2": ["AccessGuard", "RoleSpec", "ExplicitDenyError", "UnknownRoleError", "check_access", "effective_allows"],
        },
        # ===================================================================
        # Repo 13 (index 12, v2_migration): harbor_leases (Distributed Fencing-Token Lock Arbiter)
        # ===================================================================
        {
            "id": "harbor_leases",
            "title": "Harbor Distributed Fencing-Token Lock Arbiter",
            "domain": "distributed_locks",
            "phase2_role": "v2_migration",
            "files": {
                "harbor_leases/__init__.py": textwrap.dedent("""\
                    from .conflicts import LockHeldError, StaleFenceError
                    from .tokens import LeaseToken
                    from .arbiter import LockArbiter
                    __all__ = ["LockHeldError", "StaleFenceError", "LeaseToken", "LockArbiter"]
                """),
                "harbor_leases/conflicts.py": textwrap.dedent("""\
                    class LockHeldError(Exception):
                        def __init__(self, resource: str, holder: str):
                            super().__init__(f"{resource} held by {holder}")
                            self.resource = resource
                            self.holder = holder

                    class StaleFenceError(Exception):
                        def __init__(self, resource: str, fence: int):
                            super().__init__(f"Stale fence {fence} on {resource}")
                            self.resource = resource
                            self.fence = fence
                """),
                "harbor_leases/tokens.py": textwrap.dedent("""\
                    from dataclasses import dataclass

                    @dataclass(frozen=True)
                    class LeaseToken:
                        resource: str
                        owner: str
                        fence: int
                        expires_at: int
                """),
                "harbor_leases/arbiter.py": textwrap.dedent("""\
                    from .conflicts import LockHeldError, StaleFenceError
                    from .tokens import LeaseToken

                    class LockArbiter:
                        def __init__(self):
                            self._seq = 0
                            self._leases: dict[str, LeaseToken] = {}

                        def acquire_lock(self, resource: str, owner: str, now_tick: int, ttl: int) -> LeaseToken:
                            cur = self._leases.get(resource)
                            if cur is not None and cur.expires_at > now_tick and cur.owner != owner:
                                raise LockHeldError(resource, cur.owner)
                            self._seq += 1
                            tok = LeaseToken(resource=resource, owner=owner, fence=self._seq, expires_at=now_tick + ttl)
                            self._leases[resource] = tok
                            return tok

                        def write_guarded(self, token: LeaseToken, now_tick: int) -> bool:
                            cur = self._leases.get(token.resource)
                            if cur is None or cur.fence != token.fence or cur.expires_at <= now_tick:
                                raise StaleFenceError(token.resource, token.fence)
                            return True
                """),
            },
            "atomic_views": [(
                "Give the exact Python submodule imports (`from harbor_leases.<submodule> import ...`) "
                "and class/method signatures for the `harbor_leases` repository.",
                "```python\n"
                "from harbor_leases.conflicts import LockHeldError, StaleFenceError\n"
                "from harbor_leases.tokens import LeaseToken\n"
                "from harbor_leases.arbiter import LockArbiter\n"
                "# LockHeldError(resource: str, holder: str)\n"
                "# StaleFenceError(resource: str, fence: int)\n"
                "# LeaseToken(resource: str, owner: str, fence: int, expires_at: int)\n"
                "# LockArbiter()\n"
                "#   .acquire_lock(resource: str, owner: str, now_tick: int, ttl: int) -> LeaseToken\n"
                "#   .write_guarded(token: LeaseToken, now_tick: int) -> bool\n"
                "```",
            )],
            "train_prompt": (
                "Using the `harbor_leases` repository, write `acquire_many(requests)` where `requests` is "
                "`(resource, owner, now_tick, ttl)`. Build an arbiter, acquire each lock skipping held-lock errors, "
                "and return list of `(resource, fence)` pairs."
            ),
            "train_gold": textwrap.dedent("""\
                from harbor_leases.conflicts import LockHeldError
                from harbor_leases.arbiter import LockArbiter

                def acquire_many(requests):
                    arb = LockArbiter()
                    out = []
                    for res, own, now_t, ttl in requests:
                        try:
                            tok = arb.acquire_lock(res, own, now_t, ttl)
                            out.append((tok.resource, tok.fence))
                        except LockHeldError:
                            continue
                    return out
            """),
            "train_pytest": textwrap.dedent("""\
                from solution import acquire_many

                def test_acquire_many():
                    assert acquire_many([("r1", "a", 0, 10), ("r1", "b", 5, 10), ("r1", "b", 12, 10)]) == [("r1", 1), ("r1", 2)]
            """),
            "train2_prompt": (
                "Using the `harbor_leases` repository, write `verify_stale_write(resource, t_acq, ttl, t_write)` "
                "that acquires a lock at `t_acq` with `ttl` and tries a guarded write at `t_write`. Return True if "
                "write succeeds or False on stale fence error."
            ),
            "train2_gold": textwrap.dedent("""\
                from harbor_leases.conflicts import StaleFenceError
                from harbor_leases.arbiter import LockArbiter

                def verify_stale_write(resource, t_acq, ttl, t_write):
                    arb = LockArbiter()
                    tok = arb.acquire_lock(resource, "w1", t_acq, ttl)
                    try:
                        return arb.write_guarded(tok, t_write)
                    except StaleFenceError:
                        return False
            """),
            "train2_pytest": textwrap.dedent("""\
                from solution import verify_stale_write

                def test_verify_stale_write():
                    assert verify_stale_write("db", 0, 5, 3) is True
                    assert verify_stale_write("db", 0, 5, 5) is False
            """),
            "eval_v1_fn": "replay_lock_operations",
            "eval_v1_prompt": (
                "Using the `harbor_leases` repository, write `replay_lock_operations(ops)` where `ops` is a list of "
                "`('acq', tag, resource, owner, t, ttl)` or `('write', tag, t)` referencing a previously acquired "
                "token `tag`. Track `acquired`, `held_conflicts`, `writes_ok`, and `stale_writes`. If `'write'` "
                "references a `tag` that failed acquisition, skip it. Return `{'acquired': int, 'held_conflicts': int, "
                "'writes_ok': int, 'stale_writes': int}`."
            ),
            "eval_v1_gold": textwrap.dedent("""\
                from harbor_leases.conflicts import LockHeldError, StaleFenceError
                from harbor_leases.arbiter import LockArbiter

                def replay_lock_operations(ops):
                    arb = LockArbiter()
                    saved = {}
                    acq = 0
                    held = 0
                    w_ok = 0
                    stale = 0
                    for op in ops:
                        if op[0] == "acq":
                            _, tag, res, own, t, ttl = op
                            try:
                                saved[tag] = arb.acquire_lock(res, own, t, ttl)
                                acq += 1
                            except LockHeldError:
                                held += 1
                        else:
                            _, tag, t = op
                            if tag not in saved:
                                continue
                            try:
                                arb.write_guarded(saved[tag], t)
                                w_ok += 1
                            except StaleFenceError:
                                stale += 1
                    return {"acquired": acq, "held_conflicts": held, "writes_ok": w_ok, "stale_writes": stale}
            """),
            "eval_v1_pytest": textwrap.dedent("""\
                from solution import replay_lock_operations

                def test_replay_lock_operations():
                    got = replay_lock_operations([
                        ("acq", "t1", "k", "a", 0, 10),
                        ("acq", "t2", "k", "b", 4, 10),
                        ("write", "t1", 5),
                        ("acq", "t3", "k", "b", 12, 10),
                        ("write", "t1", 13),
                    ])
                    assert got == {"acquired": 2, "held_conflicts": 1, "writes_ok": 1, "stale_writes": 1}
            """),
            "required_imports_v1": [("harbor_leases.conflicts", "LockHeldError"), ("harbor_leases.conflicts", "StaleFenceError"), ("harbor_leases.arbiter", "LockArbiter")],
            "required_symbols_v1": ["LockHeldError", "StaleFenceError", "LockArbiter", "acquire_lock", "write_guarded"],
            "forbidden_leak_tokens_v1": ["LockArbiter", "LeaseToken", "LockHeldError", "StaleFenceError", "acquire_lock", "write_guarded"],
            # Breaking v2 migration
            "v2_files": {
                "harbor_leases/__init__.py": textwrap.dedent("""\
                    from .conflicts import ResourceBusyConflict, ExpiredFenceConflict
                    from .claims import LockClaim, FencingGrant
                    from .coordinator import FenceCoordinator
                    __all__ = ["ResourceBusyConflict", "ExpiredFenceConflict", "LockClaim", "FencingGrant", "FenceCoordinator"]
                """),
                "harbor_leases/conflicts.py": textwrap.dedent("""\
                    class ResourceBusyConflict(Exception):
                        def __init__(self, resource_id: str):
                            super().__init__(f"Busy {resource_id}")
                            self.resource_id = resource_id

                    class ExpiredFenceConflict(Exception):
                        def __init__(self, epoch: int):
                            super().__init__(f"Expired fence epoch {epoch}")
                            self.epoch = epoch
                """),
                "harbor_leases/claims.py": textwrap.dedent("""\
                    from dataclasses import dataclass

                    @dataclass(frozen=True)
                    class LockClaim:
                        resource_id: str
                        holder_id: str
                        now_tick: int
                        duration_ticks: int

                    @dataclass(frozen=True)
                    class FencingGrant:
                        resource_id: str
                        holder_id: str
                        epoch: int
                        deadline: int
                """),
                "harbor_leases/coordinator.py": textwrap.dedent("""\
                    from .conflicts import ResourceBusyConflict, ExpiredFenceConflict
                    from .claims import LockClaim, FencingGrant

                    class FenceCoordinator:
                        def __init__(self):
                            self._epoch = 0
                            self._grants: dict[str, FencingGrant] = {}

                        def claim_lock(self, claim: LockClaim) -> FencingGrant:
                            cur = self._grants.get(claim.resource_id)
                            if cur is not None and cur.deadline > claim.now_tick and cur.holder_id != claim.holder_id:
                                raise ResourceBusyConflict(claim.resource_id)
                            self._epoch += 1
                            g = FencingGrant(
                                resource_id=claim.resource_id,
                                holder_id=claim.holder_id,
                                epoch=self._epoch,
                                deadline=claim.now_tick + claim.duration_ticks,
                            )
                            self._grants[claim.resource_id] = g
                            return g

                        def validate_commit(self, grant: FencingGrant, now_tick: int) -> int:
                            cur = self._grants.get(grant.resource_id)
                            if cur is None or cur.epoch != grant.epoch or cur.deadline <= now_tick:
                                raise ExpiredFenceConflict(grant.epoch)
                            return grant.epoch
                """),
            },
            "v2_atomic_views": [(
                "Give the exact Python submodule imports (`from harbor_leases.<submodule> import ...`) "
                "and class/method signatures for the migrated v2 `harbor_leases` repository.",
                "```python\n"
                "from harbor_leases.conflicts import ResourceBusyConflict, ExpiredFenceConflict\n"
                "from harbor_leases.claims import LockClaim, FencingGrant\n"
                "from harbor_leases.coordinator import FenceCoordinator\n"
                "# ResourceBusyConflict(resource_id: str)\n"
                "# ExpiredFenceConflict(epoch: int)\n"
                "# LockClaim(resource_id: str, holder_id: str, now_tick: int, duration_ticks: int)\n"
                "# FencingGrant(resource_id: str, holder_id: str, epoch: int, deadline: int)\n"
                "# FenceCoordinator()\n"
                "#   .claim_lock(claim: LockClaim) -> FencingGrant\n"
                "#   .validate_commit(grant: FencingGrant, now_tick: int) -> int\n"
                "```",
            )],
            "v2_train_prompt": (
                "Using the migrated v2 `harbor_leases` repository, write `claim_v2_locks(claims)` where `claims` is "
                "`(res, holder, now_t, dur)`. Return list of granted epochs, skipping busy conflicts."
            ),
            "v2_train_gold": textwrap.dedent("""\
                from harbor_leases.conflicts import ResourceBusyConflict
                from harbor_leases.claims import LockClaim
                from harbor_leases.coordinator import FenceCoordinator

                def claim_v2_locks(claims):
                    coord = FenceCoordinator()
                    epochs = []
                    for res, h, t, dur in claims:
                        try:
                            g = coord.claim_lock(LockClaim(resource_id=res, holder_id=h, now_tick=t, duration_ticks=dur))
                            epochs.append(g.epoch)
                        except ResourceBusyConflict:
                            continue
                    return epochs
            """),
            "v2_train_pytest": textwrap.dedent("""\
                from solution import claim_v2_locks

                def test_claim_v2_locks():
                    assert claim_v2_locks([("r", "a", 0, 5), ("r", "b", 2, 5), ("r", "b", 6, 5)]) == [1, 2]
            """),
            "v2_train2_prompt": (
                "Using the migrated v2 `harbor_leases` repository, write `commit_v2_once(res, holder, t_claim, dur, t_commit)` "
                "claiming and validating a commit, returning the epoch or `-1` on expired fence conflict."
            ),
            "v2_train2_gold": textwrap.dedent("""\
                from harbor_leases.conflicts import ExpiredFenceConflict
                from harbor_leases.claims import LockClaim
                from harbor_leases.coordinator import FenceCoordinator

                def commit_v2_once(res, holder, t_claim, dur, t_commit):
                    coord = FenceCoordinator()
                    g = coord.claim_lock(LockClaim(resource_id=res, holder_id=holder, now_tick=t_claim, duration_ticks=dur))
                    try:
                        return coord.validate_commit(g, t_commit)
                    except ExpiredFenceConflict:
                        return -1
            """),
            "v2_train2_pytest": textwrap.dedent("""\
                from solution import commit_v2_once

                def test_commit_v2_once():
                    assert commit_v2_once("x", "u", 0, 10, 4) == 1
                    assert commit_v2_once("x", "u", 0, 10, 10) == -1
            """),
            "eval_v2_fn": "execute_v2_fencing_trace",
            "eval_v2_prompt": (
                "Using the migrated v2 `harbor_leases` repository, write `execute_v2_fencing_trace(steps)` where "
                "`steps` is `('claim', tag, res, holder, t, dur)` or `('commit', tag, t)`. Track granted claims by "
                "`tag`, skip commits for unknown tags, and return `{'claimed': int, 'busy': int, 'committed_epochs': [int], "
                "'expired_commits': int}`."
            ),
            "eval_v2_gold": textwrap.dedent("""\
                from harbor_leases.conflicts import ResourceBusyConflict, ExpiredFenceConflict
                from harbor_leases.claims import LockClaim
                from harbor_leases.coordinator import FenceCoordinator

                def execute_v2_fencing_trace(steps):
                    coord = FenceCoordinator()
                    grants = {}
                    claimed = 0
                    busy = 0
                    epochs = []
                    expired = 0
                    for step in steps:
                        if step[0] == "claim":
                            _, tag, res, holder, t, dur = step
                            try:
                                grants[tag] = coord.claim_lock(
                                    LockClaim(resource_id=res, holder_id=holder, now_tick=t, duration_ticks=dur)
                                )
                                claimed += 1
                            except ResourceBusyConflict:
                                busy += 1
                        else:
                            _, tag, t = step
                            if tag not in grants:
                                continue
                            try:
                                epochs.append(coord.validate_commit(grants[tag], t))
                            except ExpiredFenceConflict:
                                expired += 1
                    return {"claimed": claimed, "busy": busy, "committed_epochs": epochs, "expired_commits": expired}
            """),
            "eval_v2_pytest": textwrap.dedent("""\
                from solution import execute_v2_fencing_trace

                def test_execute_v2_fencing_trace():
                    got = execute_v2_fencing_trace([
                        ("claim", "g1", "s1", "a", 0, 8),
                        ("claim", "g2", "s1", "b", 3, 8),
                        ("commit", "g1", 5),
                        ("claim", "g3", "s1", "b", 10, 8),
                        ("commit", "g1", 11),
                        ("commit", "g3", 12),
                    ])
                    assert got == {"claimed": 2, "busy": 1, "committed_epochs": [1, 2], "expired_commits": 1}
            """),
            "stale_v1_symbols": ["LockArbiter", "LeaseToken", "LockHeldError", "StaleFenceError", "acquire_lock", "write_guarded"],
            "required_imports_v2": [("harbor_leases.conflicts", "ResourceBusyConflict"), ("harbor_leases.conflicts", "ExpiredFenceConflict"), ("harbor_leases.claims", "LockClaim"), ("harbor_leases.coordinator", "FenceCoordinator")],
            "required_symbols_v2": ["ResourceBusyConflict", "ExpiredFenceConflict", "LockClaim", "FenceCoordinator", "claim_lock", "validate_commit"],
            "forbidden_leak_tokens_v2": ["FenceCoordinator", "LockClaim", "FencingGrant", "ResourceBusyConflict", "ExpiredFenceConflict", "claim_lock", "validate_commit"],
        },
        # ===================================================================
        # Repo 14 (index 13, v1_sibling_unseen): sierra_ledger (FIFO Lot Warehouse Inventory)
        # ===================================================================
        {
            "id": "sierra_ledger",
            "title": "Sierra FIFO Expiry-Aware Warehouse Inventory",
            "domain": "inventory_fifo",
            "phase2_role": "v1_sibling_unseen",
            "files": {
                "sierra_ledger/__init__.py": textwrap.dedent("""\
                    from .shortages import StockShortageError, UnknownSkuError
                    from .lots import InventoryLot
                    from .warehouse import FifoWarehouse
                    __all__ = ["StockShortageError", "UnknownSkuError", "InventoryLot", "FifoWarehouse"]
                """),
                "sierra_ledger/shortages.py": textwrap.dedent("""\
                    class StockShortageError(Exception):
                        def __init__(self, sku: str, short: int):
                            super().__init__(f"Short {sku}: {short}")
                            self.sku = sku
                            self.short = short

                    class UnknownSkuError(Exception):
                        def __init__(self, sku: str):
                            super().__init__(f"Unknown SKU {sku}")
                            self.sku = sku
                """),
                "sierra_ledger/lots.py": textwrap.dedent("""\
                    from dataclasses import dataclass

                    @dataclass(frozen=True)
                    class InventoryLot:
                        lot_id: str
                        sku: str
                        qty: int
                        exp_day: int
                """),
                "sierra_ledger/warehouse.py": textwrap.dedent("""\
                    from .shortages import StockShortageError, UnknownSkuError
                    from .lots import InventoryLot

                    class FifoWarehouse:
                        def __init__(self):
                            self._lots: dict[str, list[list]] = {}

                        def receive_lot(self, lot: InventoryLot) -> None:
                            self._lots.setdefault(lot.sku, []).append([lot.exp_day, lot.lot_id, int(lot.qty)])
                            self._lots[lot.sku].sort(key=lambda x: (x[0], x[1]))

                        def reserve_fifo(self, sku: str, qty: int, today: int) -> list[str]:
                            if sku not in self._lots:
                                raise UnknownSkuError(sku)
                            valid = [row for row in self._lots[sku] if row[0] >= today and row[2] > 0]
                            avail = sum(r[2] for r in valid)
                            if avail < qty:
                                raise StockShortageError(sku, qty - avail)
                            need = int(qty)
                            used_lots: list[str] = []
                            for row in valid:
                                if need <= 0:
                                    break
                                take = min(need, row[2])
                                row[2] -= take
                                need -= take
                                used_lots.append(row[1])
                            return used_lots

                        def usable_stock(self, sku: str, today: int) -> int:
                            return sum(r[2] for r in self._lots.get(sku, []) if r[0] >= today)
                """),
            },
            "atomic_views": [(
                "Give the exact Python submodule imports (`from sierra_ledger.<submodule> import ...`) "
                "and class/method signatures for the `sierra_ledger` repository.",
                "```python\n"
                "from sierra_ledger.shortages import StockShortageError, UnknownSkuError\n"
                "from sierra_ledger.lots import InventoryLot\n"
                "from sierra_ledger.warehouse import FifoWarehouse\n"
                "# StockShortageError(sku: str, short: int)  # attribute .sku attribute .short\n"
                "# UnknownSkuError(sku: str)\n"
                "# InventoryLot(lot_id: str, sku: str, qty: int, exp_day: int)\n"
                "# FifoWarehouse()\n"
                "#   .receive_lot(lot: InventoryLot) -> None\n"
                "#   .reserve_fifo(sku: str, qty: int, today: int) -> list[str]\n"
                "#   .usable_stock(sku: str, today: int) -> int\n"
                "```",
            )],
            "train_prompt": (
                "Using the `sierra_ledger` repository, write `stock_levels_on(lot_specs, skus, today)` where "
                "`lot_specs` is `(lot_id, sku, qty, exp_day)`. Receive lots and return `{sku: usable_qty}` on `today`."
            ),
            "train_gold": textwrap.dedent("""\
                from sierra_ledger.lots import InventoryLot
                from sierra_ledger.warehouse import FifoWarehouse

                def stock_levels_on(lot_specs, skus, today):
                    wh = FifoWarehouse()
                    for lid, sku, q, exp in lot_specs:
                        wh.receive_lot(InventoryLot(lot_id=lid, sku=sku, qty=q, exp_day=exp))
                    return {s: wh.usable_stock(s, today) for s in skus}
            """),
            "train_pytest": textwrap.dedent("""\
                from solution import stock_levels_on

                def test_stock_levels_on():
                    assert stock_levels_on([("L1", "med", 5, 10), ("L2", "med", 8, 20)], ["med"], 12) == {"med": 8}
            """),
            "train2_prompt": (
                "Using the `sierra_ledger` repository, write `pick_single_order(lot_specs, sku, qty, today)` "
                "returning the list of picked lot IDs or `[]` if short or unknown SKU."
            ),
            "train2_gold": textwrap.dedent("""\
                from sierra_ledger.shortages import StockShortageError, UnknownSkuError
                from sierra_ledger.lots import InventoryLot
                from sierra_ledger.warehouse import FifoWarehouse

                def pick_single_order(lot_specs, sku, qty, today):
                    wh = FifoWarehouse()
                    for lid, s, q, exp in lot_specs:
                        wh.receive_lot(InventoryLot(lot_id=lid, sku=s, qty=q, exp_day=exp))
                    try:
                        return wh.reserve_fifo(sku, qty, today)
                    except (StockShortageError, UnknownSkuError):
                        return []
            """),
            "train2_pytest": textwrap.dedent("""\
                from solution import pick_single_order

                def test_pick_single_order():
                    assert pick_single_order([("L1", "a", 3, 15), ("L2", "a", 5, 25)], "a", 4, 10) == ["L1", "L2"]
                    assert pick_single_order([("L1", "a", 3, 15)], "a", 5, 10) == []
            """),
            "eval_v1_fn": "fulfill_fifo_orders",
            "eval_v1_prompt": (
                "Using the `sierra_ledger` repository, write `fulfill_fifo_orders(lot_specs, orders, today)` where "
                "`lot_specs` is `(lot_id, sku, qty, exp_day)` and `orders` is `(order_id, sku, qty)`. Fulfill each "
                "order in sequence and return `{'fulfilled': {order_id: [lot_ids]}, 'shortages': {order_id: short}, "
                "'unknown_orders': [order_id]}`."
            ),
            "eval_v1_gold": textwrap.dedent("""\
                from sierra_ledger.shortages import StockShortageError, UnknownSkuError
                from sierra_ledger.lots import InventoryLot
                from sierra_ledger.warehouse import FifoWarehouse

                def fulfill_fifo_orders(lot_specs, orders, today):
                    wh = FifoWarehouse()
                    for lid, sku, q, exp in lot_specs:
                        wh.receive_lot(InventoryLot(lot_id=lid, sku=sku, qty=q, exp_day=exp))
                    fulfilled = {}
                    shortages = {}
                    unknown = []
                    for oid, sku, qty in orders:
                        try:
                            fulfilled[oid] = wh.reserve_fifo(sku, qty, today)
                        except StockShortageError as exc:
                            shortages[oid] = exc.short
                        except UnknownSkuError:
                            unknown.append(oid)
                    return {"fulfilled": fulfilled, "shortages": shortages, "unknown_orders": unknown}
            """),
            "eval_v1_pytest": textwrap.dedent("""\
                from solution import fulfill_fifo_orders

                def test_fulfill_fifo_orders():
                    got = fulfill_fifo_orders(
                        [("L0", "x", 9, 5), ("L1", "x", 4, 12), ("L2", "x", 3, 20)],
                        [("o1", "x", 5), ("o2", "x", 4), ("o3", "missing", 1)],
                        10,
                    )
                    assert got == {"fulfilled": {"o1": ["L1", "L2"]}, "shortages": {"o2": 2}, "unknown_orders": ["o3"]}
            """),
            "eval_v2_fn": "audit_expiry_rollover",
            "eval_v2_prompt": (
                "Using the `sierra_ledger` repository, write `audit_expiry_rollover(lot_specs, picks, day1, day2)` "
                "where `lot_specs` is `(lot_id, sku, qty, exp_day)` and `picks` is `(sku, qty)`. Receive all lots, "
                "execute each pick on `day1` (skipping shortage/unknown errors), and return "
                "`{'picked_count': int, 'remaining_day1': {sku: int}, 'remaining_day2': {sku: int}}` across all "
                "distinct SKUs present in `lot_specs`."
            ),
            "eval_v2_gold": textwrap.dedent("""\
                from sierra_ledger.shortages import StockShortageError, UnknownSkuError
                from sierra_ledger.lots import InventoryLot
                from sierra_ledger.warehouse import FifoWarehouse

                def audit_expiry_rollover(lot_specs, picks, day1, day2):
                    wh = FifoWarehouse()
                    skus = sorted({sku for _, sku, _, _ in lot_specs})
                    for lid, sku, q, exp in lot_specs:
                        wh.receive_lot(InventoryLot(lot_id=lid, sku=sku, qty=q, exp_day=exp))
                    ok = 0
                    for sku, qty in picks:
                        try:
                            wh.reserve_fifo(sku, qty, day1)
                            ok += 1
                        except (StockShortageError, UnknownSkuError):
                            continue
                    return {
                        "picked_count": ok,
                        "remaining_day1": {s: wh.usable_stock(s, day1) for s in skus},
                        "remaining_day2": {s: wh.usable_stock(s, day2) for s in skus},
                    }
            """),
            "eval_v2_pytest": textwrap.dedent("""\
                from solution import audit_expiry_rollover

                def test_audit_expiry_rollover():
                    got = audit_expiry_rollover(
                        [("A1", "s1", 5, 10), ("A2", "s1", 6, 25), ("B1", "s2", 4, 15)],
                        [("s1", 3), ("s2", 10)],
                        10,
                        20,
                    )
                    assert got == {"picked_count": 1, "remaining_day1": {"s1": 8, "s2": 4}, "remaining_day2": {"s1": 6, "s2": 0}}
            """),
            "required_imports_v1": [("sierra_ledger.shortages", "StockShortageError"), ("sierra_ledger.shortages", "UnknownSkuError"), ("sierra_ledger.lots", "InventoryLot"), ("sierra_ledger.warehouse", "FifoWarehouse")],
            "required_symbols_v1": ["StockShortageError", "UnknownSkuError", "InventoryLot", "FifoWarehouse", "reserve_fifo"],
            "required_imports_v2": [("sierra_ledger.shortages", "StockShortageError"), ("sierra_ledger.shortages", "UnknownSkuError"), ("sierra_ledger.lots", "InventoryLot"), ("sierra_ledger.warehouse", "FifoWarehouse")],
            "required_symbols_v2": ["StockShortageError", "UnknownSkuError", "InventoryLot", "FifoWarehouse", "reserve_fifo", "usable_stock"],
            "forbidden_leak_tokens_v1": ["FifoWarehouse", "InventoryLot", "StockShortageError", "UnknownSkuError", "receive_lot", "reserve_fifo", "usable_stock"],
            "forbidden_leak_tokens_v2": ["FifoWarehouse", "InventoryLot", "StockShortageError", "UnknownSkuError", "receive_lot", "reserve_fifo", "usable_stock"],
        },
        # ===================================================================
        # Repo 15 (index 14, v2_migration): halcyon_fsm (Guarded Finite-State Machine)
        # ===================================================================
        {
            "id": "halcyon_fsm",
            "title": "Halcyon Guarded Finite-State Workflow Machine",
            "domain": "state_machine",
            "phase2_role": "v2_migration",
            "files": {
                "halcyon_fsm/__init__.py": textwrap.dedent("""\
                    from .errors import IllegalTransitionError, TerminalStateError
                    from .transitions import TransitionRule
                    from .machine import WorkflowMachine
                    __all__ = ["IllegalTransitionError", "TerminalStateError", "TransitionRule", "WorkflowMachine"]
                """),
                "halcyon_fsm/errors.py": textwrap.dedent("""\
                    class IllegalTransitionError(Exception):
                        def __init__(self, state: str, event: str):
                            super().__init__(f"Illegal {state} -> {event}")
                            self.state = state
                            self.event = event

                    class TerminalStateError(Exception):
                        def __init__(self, state: str):
                            super().__init__(f"Terminal state {state}")
                            self.state = state
                """),
                "halcyon_fsm/transitions.py": textwrap.dedent("""\
                    from dataclasses import dataclass

                    @dataclass(frozen=True)
                    class TransitionRule:
                        src: str
                        event: str
                        dst: str
                """),
                "halcyon_fsm/machine.py": textwrap.dedent("""\
                    from .errors import IllegalTransitionError, TerminalStateError
                    from .transitions import TransitionRule

                    class WorkflowMachine:
                        def __init__(self, initial: str, terminals: tuple[str, ...] = ()):
                            self.state = initial
                            self._terminals = set(terminals)
                            self._table: dict[tuple[str, str], str] = {}
                            self.history: list[str] = [initial]

                        def add_rule(self, rule: TransitionRule) -> None:
                            self._table[(rule.src, rule.event)] = rule.dst

                        def step(self, event: str) -> str:
                            if self.state in self._terminals:
                                raise TerminalStateError(self.state)
                            key = (self.state, event)
                            if key not in self._table:
                                raise IllegalTransitionError(self.state, event)
                            self.state = self._table[key]
                            self.history.append(self.state)
                            return self.state
                """),
            },
            "atomic_views": [(
                "Give the exact Python submodule imports (`from halcyon_fsm.<submodule> import ...`) "
                "and class/method signatures for the `halcyon_fsm` repository.",
                "```python\n"
                "from halcyon_fsm.errors import IllegalTransitionError, TerminalStateError\n"
                "from halcyon_fsm.transitions import TransitionRule\n"
                "from halcyon_fsm.machine import WorkflowMachine\n"
                "# IllegalTransitionError(state: str, event: str)\n"
                "# TerminalStateError(state: str)\n"
                "# TransitionRule(src: str, event: str, dst: str)\n"
                "# WorkflowMachine(initial: str, terminals: tuple[str, ...] = ())\n"
                "#   .add_rule(rule: TransitionRule) -> None\n"
                "#   .step(event: str) -> str\n"
                "```",
            )],
            "train_prompt": (
                "Using the `halcyon_fsm` repository, write `run_events(initial, rules, events)` where `rules` is "
                "`(src, event, dst)`. Apply events skipping illegal transitions and return final state."
            ),
            "train_gold": textwrap.dedent("""\
                from halcyon_fsm.errors import IllegalTransitionError
                from halcyon_fsm.transitions import TransitionRule
                from halcyon_fsm.machine import WorkflowMachine

                def run_events(initial, rules, events):
                    m = WorkflowMachine(initial=initial)
                    for s, e, d in rules:
                        m.add_rule(TransitionRule(src=s, event=e, dst=d))
                    cur = initial
                    for ev in events:
                        try:
                            cur = m.step(ev)
                        except IllegalTransitionError:
                            continue
                    return cur
            """),
            "train_pytest": textwrap.dedent("""\
                from solution import run_events

                def test_run_events():
                    assert run_events("draft", [("draft", "submit", "review")], ["bad", "submit"]) == "review"
            """),
            "train2_prompt": (
                "Using the `halcyon_fsm` repository, write `hits_terminal(initial, terminals, rules, events)` "
                "returning True iff any event raises the terminal-state error."
            ),
            "train2_gold": textwrap.dedent("""\
                from halcyon_fsm.errors import TerminalStateError, IllegalTransitionError
                from halcyon_fsm.transitions import TransitionRule
                from halcyon_fsm.machine import WorkflowMachine

                def hits_terminal(initial, terminals, rules, events):
                    m = WorkflowMachine(initial=initial, terminals=tuple(terminals))
                    for s, e, d in rules:
                        m.add_rule(TransitionRule(src=s, event=e, dst=d))
                    for ev in events:
                        try:
                            m.step(ev)
                        except TerminalStateError:
                            return True
                        except IllegalTransitionError:
                            continue
                    return False
            """),
            "train2_pytest": textwrap.dedent("""\
                from solution import hits_terminal

                def test_hits_terminal():
                    assert hits_terminal("open", ["closed"], [("open", "close", "closed")], ["close", "reopen"]) is True
            """),
            "eval_v1_fn": "trace_workflow_machine",
            "eval_v1_prompt": (
                "Using the `halcyon_fsm` repository, write `trace_workflow_machine(initial, terminals, rules, events)` "
                "where `rules` is `(src, event, dst)`. Replay `events` and return `{'states': [str], "
                "'illegal': int, 'terminal_blocked': int}` where `states` starts with `initial` and appends each accepted step."
            ),
            "eval_v1_gold": textwrap.dedent("""\
                from halcyon_fsm.errors import IllegalTransitionError, TerminalStateError
                from halcyon_fsm.transitions import TransitionRule
                from halcyon_fsm.machine import WorkflowMachine

                def trace_workflow_machine(initial, terminals, rules, events):
                    m = WorkflowMachine(initial=initial, terminals=tuple(terminals))
                    for s, e, d in rules:
                        m.add_rule(TransitionRule(src=s, event=e, dst=d))
                    states = [initial]
                    illegal = 0
                    term = 0
                    for ev in events:
                        try:
                            states.append(m.step(ev))
                        except IllegalTransitionError:
                            illegal += 1
                        except TerminalStateError:
                            term += 1
                    return {"states": states, "illegal": illegal, "terminal_blocked": term}
            """),
            "eval_v1_pytest": textwrap.dedent("""\
                from solution import trace_workflow_machine

                def test_trace_workflow_machine():
                    got = trace_workflow_machine("new", ["done"], [("new", "start", "run"), ("run", "finish", "done")], ["jump", "start", "finish", "extra"])
                    assert got == {"states": ["new", "run", "done"], "illegal": 1, "terminal_blocked": 1}
            """),
            "required_imports_v1": [("halcyon_fsm.errors", "IllegalTransitionError"), ("halcyon_fsm.errors", "TerminalStateError"), ("halcyon_fsm.transitions", "TransitionRule"), ("halcyon_fsm.machine", "WorkflowMachine")],
            "required_symbols_v1": ["IllegalTransitionError", "TerminalStateError", "TransitionRule", "WorkflowMachine", "add_rule", "step"],
            "forbidden_leak_tokens_v1": ["WorkflowMachine", "TransitionRule", "IllegalTransitionError", "TerminalStateError", "add_rule"],
            # Breaking v2 migration
            "v2_files": {
                "halcyon_fsm/__init__.py": textwrap.dedent("""\
                    from .errors import ForbiddenTransitionError, FinalizedMachineError
                    from .signals import SignalPacket, StateReceipt
                    from .automaton import SignalAutomaton
                    __all__ = ["ForbiddenTransitionError", "FinalizedMachineError", "SignalPacket", "StateReceipt", "SignalAutomaton"]
                """),
                "halcyon_fsm/errors.py": textwrap.dedent("""\
                    class ForbiddenTransitionError(Exception):
                        def __init__(self, current: str, trigger: str):
                            super().__init__(f"Forbidden {current} + {trigger}")
                            self.current = current
                            self.trigger = trigger

                    class FinalizedMachineError(Exception):
                        def __init__(self, current: str):
                            super().__init__(f"Finalized at {current}")
                            self.current = current
                """),
                "halcyon_fsm/signals.py": textwrap.dedent("""\
                    from dataclasses import dataclass

                    @dataclass(frozen=True)
                    class SignalPacket:
                        trigger: str
                        actor: str

                    @dataclass(frozen=True)
                    class StateReceipt:
                        prev_state: str
                        next_state: str
                        actor: str
                """),
                "halcyon_fsm/automaton.py": textwrap.dedent("""\
                    from .errors import ForbiddenTransitionError, FinalizedMachineError
                    from .signals import SignalPacket, StateReceipt

                    class SignalAutomaton:
                        def __init__(self, start_state: str, final_states: tuple[str, ...] = ()):
                            self._cur = start_state
                            self._finals = set(final_states)
                            self._edges: dict[tuple[str, str], str] = {}

                        def bind_edge(self, src: str, trigger: str, dst: str) -> None:
                            self._edges[(src, trigger)] = dst

                        def dispatch_signal(self, packet: SignalPacket) -> StateReceipt:
                            if self._cur in self._finals:
                                raise FinalizedMachineError(self._cur)
                            key = (self._cur, packet.trigger)
                            if key not in self._edges:
                                raise ForbiddenTransitionError(self._cur, packet.trigger)
                            prev = self._cur
                            self._cur = self._edges[key]
                            return StateReceipt(prev_state=prev, next_state=self._cur, actor=packet.actor)
                """),
            },
            "v2_atomic_views": [(
                "Give the exact Python submodule imports (`from halcyon_fsm.<submodule> import ...`) "
                "and class/method signatures for the migrated v2 `halcyon_fsm` repository.",
                "```python\n"
                "from halcyon_fsm.errors import ForbiddenTransitionError, FinalizedMachineError\n"
                "from halcyon_fsm.signals import SignalPacket, StateReceipt\n"
                "from halcyon_fsm.automaton import SignalAutomaton\n"
                "# ForbiddenTransitionError(current: str, trigger: str)\n"
                "# FinalizedMachineError(current: str)\n"
                "# SignalPacket(trigger: str, actor: str)\n"
                "# StateReceipt(prev_state: str, next_state: str, actor: str)\n"
                "# SignalAutomaton(start_state: str, final_states: tuple[str, ...] = ())\n"
                "#   .bind_edge(src: str, trigger: str, dst: str) -> None\n"
                "#   .dispatch_signal(packet: SignalPacket) -> StateReceipt\n"
                "```",
            )],
            "v2_train_prompt": (
                "Using the migrated v2 `halcyon_fsm` repository, write `dispatch_v2_sequence(auto, packets)` where "
                "`packets` is `(trigger, actor)`. Dispatch skipping forbidden transitions and return list of `next_state`."
            ),
            "v2_train_gold": textwrap.dedent("""\
                from halcyon_fsm.errors import ForbiddenTransitionError
                from halcyon_fsm.signals import SignalPacket

                def dispatch_v2_sequence(auto, packets):
                    out = []
                    for trig, act in packets:
                        try:
                            rc = auto.dispatch_signal(SignalPacket(trigger=trig, actor=act))
                            out.append(rc.next_state)
                        except ForbiddenTransitionError:
                            continue
                    return out
            """),
            "v2_train_pytest": textwrap.dedent("""\
                from halcyon_fsm.automaton import SignalAutomaton
                from solution import dispatch_v2_sequence

                def test_dispatch_v2_sequence():
                    a = SignalAutomaton("init")
                    a.bind_edge("init", "go", "live")
                    assert dispatch_v2_sequence(a, [("bad", "u"), ("go", "u")]) == ["live"]
            """),
            "v2_train2_prompt": (
                "Using the migrated v2 `halcyon_fsm` repository, write `count_v2_finalized(start, finals, edges, packets)` "
                "returning count of finalized-machine rejections."
            ),
            "v2_train2_gold": textwrap.dedent("""\
                from halcyon_fsm.errors import ForbiddenTransitionError, FinalizedMachineError
                from halcyon_fsm.signals import SignalPacket
                from halcyon_fsm.automaton import SignalAutomaton

                def count_v2_finalized(start, finals, edges, packets):
                    a = SignalAutomaton(start_state=start, final_states=tuple(finals))
                    for s, trig, d in edges:
                        a.bind_edge(s, trig, d)
                    cnt = 0
                    for trig, act in packets:
                        try:
                            a.dispatch_signal(SignalPacket(trigger=trig, actor=act))
                        except FinalizedMachineError:
                            cnt += 1
                        except ForbiddenTransitionError:
                            pass
                    return cnt
            """),
            "v2_train2_pytest": textwrap.dedent("""\
                from solution import count_v2_finalized

                def test_count_v2_finalized():
                    assert count_v2_finalized("a", ["b"], [("a", "end", "b")], [("end", "u"), ("x", "u")]) == 1
            """),
            "eval_v2_fn": "audit_v2_signal_transitions",
            "eval_v2_prompt": (
                "Using the migrated v2 `halcyon_fsm` repository, write `audit_v2_signal_transitions(start, finals, edges, packets)` "
                "where `edges` is `(src, trigger, dst)` and `packets` is `(trigger, actor)`. Bind edges on a fresh v2 "
                "automaton, dispatch all packets, and return `{'transitions': [(prev, next, actor)], 'forbidden': int, 'finalized': int}`."
            ),
            "eval_v2_gold": textwrap.dedent("""\
                from halcyon_fsm.errors import ForbiddenTransitionError, FinalizedMachineError
                from halcyon_fsm.signals import SignalPacket
                from halcyon_fsm.automaton import SignalAutomaton

                def audit_v2_signal_transitions(start, finals, edges, packets):
                    a = SignalAutomaton(start_state=start, final_states=tuple(finals))
                    for s, trig, d in edges:
                        a.bind_edge(s, trig, d)
                    trans = []
                    forb = 0
                    fin = 0
                    for trig, act in packets:
                        try:
                            rc = a.dispatch_signal(SignalPacket(trigger=trig, actor=act))
                            trans.append((rc.prev_state, rc.next_state, rc.actor))
                        except ForbiddenTransitionError:
                            forb += 1
                        except FinalizedMachineError:
                            fin += 1
                    return {"transitions": trans, "forbidden": forb, "finalized": fin}
            """),
            "eval_v2_pytest": textwrap.dedent("""\
                from solution import audit_v2_signal_transitions

                def test_audit_v2_signal_transitions():
                    got = audit_v2_signal_transitions("s0", ["s2"], [("s0", "t1", "s1"), ("s1", "t2", "s2")], [("bad", "u"), ("t1", "a"), ("t2", "b"), ("t1", "c")])
                    assert got == {"transitions": [("s0", "s1", "a"), ("s1", "s2", "b")], "forbidden": 1, "finalized": 1}
            """),
            "stale_v1_symbols": ["WorkflowMachine", "TransitionRule", "IllegalTransitionError", "TerminalStateError", "add_rule"],
            "required_imports_v2": [("halcyon_fsm.errors", "ForbiddenTransitionError"), ("halcyon_fsm.errors", "FinalizedMachineError"), ("halcyon_fsm.signals", "SignalPacket"), ("halcyon_fsm.automaton", "SignalAutomaton")],
            "required_symbols_v2": ["ForbiddenTransitionError", "FinalizedMachineError", "SignalPacket", "SignalAutomaton", "bind_edge", "dispatch_signal"],
            "forbidden_leak_tokens_v2": ["SignalAutomaton", "SignalPacket", "StateReceipt", "ForbiddenTransitionError", "FinalizedMachineError", "bind_edge", "dispatch_signal"],
        },
        # ===================================================================
        # Repo 16 (index 15, v1_sibling_unseen): onyx_metrics (Sliding-Window Telemetry Aggregator)
        # ===================================================================
        {
            "id": "onyx_metrics",
            "title": "Onyx Sliding-Window Telemetry & Spike Aggregator",
            "domain": "telemetry_window",
            "phase2_role": "v1_sibling_unseen",
            "files": {
                "onyx_metrics/__init__.py": textwrap.dedent("""\
                    from .faults import OutOfOrderSampleFault, EmptyWindowFault
                    from .samples import MetricPoint, WindowStats
                    from .window import SlidingWindow
                    __all__ = ["OutOfOrderSampleFault", "EmptyWindowFault", "MetricPoint", "WindowStats", "SlidingWindow"]
                """),
                "onyx_metrics/faults.py": textwrap.dedent("""\
                    class OutOfOrderSampleFault(Exception):
                        def __init__(self, ts: int, last_ts: int):
                            super().__init__(f"Out of order {ts} < {last_ts}")
                            self.ts = ts
                            self.last_ts = last_ts

                    class EmptyWindowFault(Exception):
                        pass
                """),
                "onyx_metrics/samples.py": textwrap.dedent("""\
                    from dataclasses import dataclass

                    @dataclass(frozen=True)
                    class MetricPoint:
                        ts: int
                        value: int
                        tag: str = "default"

                    @dataclass(frozen=True)
                    class WindowStats:
                        count: int
                        peak: int
                        mean_int: int
                """),
                "onyx_metrics/window.py": textwrap.dedent("""\
                    from .faults import OutOfOrderSampleFault, EmptyWindowFault
                    from .samples import MetricPoint, WindowStats

                    class SlidingWindow:
                        def __init__(self, horizon_sec: int):
                            self.horizon_sec = int(horizon_sec)
                            self._last_ts: int = -1
                            self._buf: list[MetricPoint] = []

                        def push(self, pt: MetricPoint) -> None:
                            if pt.ts < self._last_ts:
                                raise OutOfOrderSampleFault(pt.ts, self._last_ts)
                            self._last_ts = pt.ts
                            self._buf.append(pt)
                            cutoff = pt.ts - self.horizon_sec
                            self._buf = [p for p in self._buf if p.ts >= cutoff]

                        def summarize(self) -> WindowStats:
                            if not self._buf:
                                raise EmptyWindowFault("No samples")
                            vals = [p.value for p in self._buf]
                            return WindowStats(count=len(vals), peak=max(vals), mean_int=sum(vals) // len(vals))

                        def count_above(self, threshold: int) -> int:
                            return sum(1 for p in self._buf if p.value > threshold)
                """),
            },
            "atomic_views": [(
                "Give the exact Python submodule imports (`from onyx_metrics.<submodule> import ...`) "
                "and class/method signatures for the `onyx_metrics` repository.",
                "```python\n"
                "from onyx_metrics.faults import OutOfOrderSampleFault, EmptyWindowFault\n"
                "from onyx_metrics.samples import MetricPoint, WindowStats\n"
                "from onyx_metrics.window import SlidingWindow\n"
                "# OutOfOrderSampleFault(ts: int, last_ts: int)\n"
                "# EmptyWindowFault()\n"
                "# MetricPoint(ts: int, value: int, tag: str = 'default')\n"
                "# WindowStats(count: int, peak: int, mean_int: int)\n"
                "# SlidingWindow(horizon_sec: int)\n"
                "#   .push(pt: MetricPoint) -> None\n"
                "#   .summarize() -> WindowStats\n"
                "#   .count_above(threshold: int) -> int\n"
                "```",
            )],
            "train_prompt": (
                "Using the `onyx_metrics` repository, write `window_peak_value(horizon, rows)` where `rows` is "
                "`(ts, value)`. Push points skipping out-of-order faults and return peak value or `-1` if empty."
            ),
            "train_gold": textwrap.dedent("""\
                from onyx_metrics.faults import OutOfOrderSampleFault, EmptyWindowFault
                from onyx_metrics.samples import MetricPoint
                from onyx_metrics.window import SlidingWindow

                def window_peak_value(horizon, rows):
                    w = SlidingWindow(horizon_sec=horizon)
                    for ts, val in rows:
                        try:
                            w.push(MetricPoint(ts=ts, value=val))
                        except OutOfOrderSampleFault:
                            continue
                    try:
                        return w.summarize().peak
                    except EmptyWindowFault:
                        return -1
            """),
            "train_pytest": textwrap.dedent("""\
                from solution import window_peak_value

                def test_window_peak_value():
                    assert window_peak_value(10, [(1, 90), (15, 30), (12, 99), (20, 45)]) == 45
                    assert window_peak_value(10, []) == -1
            """),
            "train2_prompt": (
                "Using the `onyx_metrics` repository, write `spike_count(horizon, rows, threshold)` where `rows` is "
                "`(ts, value)`. Push monotonic rows ignoring out-of-order faults and return count above `threshold`."
            ),
            "train2_gold": textwrap.dedent("""\
                from onyx_metrics.faults import OutOfOrderSampleFault
                from onyx_metrics.samples import MetricPoint
                from onyx_metrics.window import SlidingWindow

                def spike_count(horizon, rows, threshold):
                    w = SlidingWindow(horizon_sec=horizon)
                    for ts, val in rows:
                        try:
                            w.push(MetricPoint(ts=ts, value=val))
                        except OutOfOrderSampleFault:
                            continue
                    return w.count_above(threshold)
            """),
            "train2_pytest": textwrap.dedent("""\
                from solution import spike_count

                def test_spike_count():
                    assert spike_count(10, [(1, 100), (15, 40), (18, 60)], 50) == 1
            """),
            "eval_v1_fn": "ingest_telemetry_report",
            "eval_v1_prompt": (
                "Using the `onyx_metrics` repository, write `ingest_telemetry_report(horizon, rows, threshold)` where "
                "`rows` is `(ts, value, tag)`. Push points counting out-of-order drops, summarize the active window, "
                "and return `{'ok': True, 'count': int, 'peak': int, 'mean_int': int, 'alerts': int, 'dropped': int}` "
                "or `{'ok': False, 'dropped': int}` if the window is empty."
            ),
            "eval_v1_gold": textwrap.dedent("""\
                from onyx_metrics.faults import OutOfOrderSampleFault, EmptyWindowFault
                from onyx_metrics.samples import MetricPoint
                from onyx_metrics.window import SlidingWindow

                def ingest_telemetry_report(horizon, rows, threshold):
                    w = SlidingWindow(horizon_sec=horizon)
                    dropped = 0
                    for ts, val, tag in rows:
                        try:
                            w.push(MetricPoint(ts=ts, value=val, tag=tag))
                        except OutOfOrderSampleFault:
                            dropped += 1
                    try:
                        st = w.summarize()
                    except EmptyWindowFault:
                        return {"ok": False, "dropped": dropped}
                    return {
                        "ok": True,
                        "count": st.count,
                        "peak": st.peak,
                        "mean_int": st.mean_int,
                        "alerts": w.count_above(threshold),
                        "dropped": dropped,
                    }
            """),
            "eval_v1_pytest": textwrap.dedent("""\
                from solution import ingest_telemetry_report

                def test_ingest_telemetry_report():
                    got = ingest_telemetry_report(10, [(0, 99, "a"), (15, 20, "a"), (12, 80, "a"), (20, 60, "a")], 50)
                    assert got == {"ok": True, "count": 2, "peak": 60, "mean_int": 40, "alerts": 1, "dropped": 1}
                    assert ingest_telemetry_report(10, [], 50) == {"ok": False, "dropped": 0}
            """),
            "eval_v2_fn": "monitor_tagged_streams",
            "eval_v2_prompt": (
                "Using the `onyx_metrics` repository, write `monitor_tagged_streams(horizon, stream_map, alert_limit)` "
                "where `stream_map` maps `tag -> [(ts, value), ...]`. Run an independent sliding window per tag, "
                "skipping out-of-order points, and return `{tag: {'peak': int, 'alerts': int, 'empty': bool}}` "
                "(with `peak = 0, alerts = 0, empty = True` if empty)."
            ),
            "eval_v2_gold": textwrap.dedent("""\
                from onyx_metrics.faults import OutOfOrderSampleFault, EmptyWindowFault
                from onyx_metrics.samples import MetricPoint
                from onyx_metrics.window import SlidingWindow

                def monitor_tagged_streams(horizon, stream_map, alert_limit):
                    out = {}
                    for tag, pts in stream_map.items():
                        w = SlidingWindow(horizon_sec=horizon)
                        for ts, val in pts:
                            try:
                                w.push(MetricPoint(ts=ts, value=val, tag=tag))
                            except OutOfOrderSampleFault:
                                continue
                        try:
                            st = w.summarize()
                            out[tag] = {"peak": st.peak, "alerts": w.count_above(alert_limit), "empty": False}
                        except EmptyWindowFault:
                            out[tag] = {"peak": 0, "alerts": 0, "empty": True}
                    return out
            """),
            "eval_v2_pytest": textwrap.dedent("""\
                from solution import monitor_tagged_streams

                def test_monitor_tagged_streams():
                    got = monitor_tagged_streams(5, {"cpu": [(1, 80), (4, 90), (2, 10)], "io": []}, 85)
                    assert got == {"cpu": {"peak": 90, "alerts": 1, "empty": False}, "io": {"peak": 0, "alerts": 0, "empty": True}}
            """),
            "required_imports_v1": [("onyx_metrics.faults", "OutOfOrderSampleFault"), ("onyx_metrics.faults", "EmptyWindowFault"), ("onyx_metrics.samples", "MetricPoint"), ("onyx_metrics.window", "SlidingWindow")],
            "required_symbols_v1": ["OutOfOrderSampleFault", "EmptyWindowFault", "MetricPoint", "SlidingWindow", "push", "summarize", "count_above"],
            "required_imports_v2": [("onyx_metrics.faults", "OutOfOrderSampleFault"), ("onyx_metrics.faults", "EmptyWindowFault"), ("onyx_metrics.samples", "MetricPoint"), ("onyx_metrics.window", "SlidingWindow")],
            "required_symbols_v2": ["OutOfOrderSampleFault", "EmptyWindowFault", "MetricPoint", "SlidingWindow", "push", "summarize", "count_above"],
            "forbidden_leak_tokens_v1": ["SlidingWindow", "MetricPoint", "WindowStats", "OutOfOrderSampleFault", "EmptyWindowFault", "count_above"],
            "forbidden_leak_tokens_v2": ["SlidingWindow", "MetricPoint", "WindowStats", "OutOfOrderSampleFault", "EmptyWindowFault", "count_above"],
        },
    ]


def _build_repos_part3() -> list[dict[str, Any]]:
    return [
        # ===================================================================
        # Repo 17 (index 16, v2_migration): verve_auction (Reserve-Floor Bidding Exchange)
        # ===================================================================
        {
            "id": "verve_auction",
            "title": "Verve Reserve-Floor Bidding Exchange",
            "domain": "auction_clearing",
            "phase2_role": "v2_migration",
            "files": {
                "verve_auction/__init__.py": textwrap.dedent("""\
                    from .rejections import BidTooLowError, LotClosedError
                    from .bids import AuctionLot, BidRecord
                    from .exchange import BidExchange
                    __all__ = ["BidTooLowError", "LotClosedError", "AuctionLot", "BidRecord", "BidExchange"]
                """),
                "verve_auction/rejections.py": textwrap.dedent("""\
                    class BidTooLowError(Exception):
                        def __init__(self, lot_id: str, min_needed: int):
                            super().__init__(f"Low bid on {lot_id}: need {min_needed}")
                            self.lot_id = lot_id
                            self.min_needed = min_needed

                    class LotClosedError(Exception):
                        def __init__(self, lot_id: str):
                            super().__init__(f"Closed lot {lot_id}")
                            self.lot_id = lot_id
                """),
                "verve_auction/bids.py": textwrap.dedent("""\
                    from dataclasses import dataclass

                    @dataclass(frozen=True)
                    class AuctionLot:
                        lot_id: str
                        reserve: int
                        step: int = 5

                    @dataclass(frozen=True)
                    class BidRecord:
                        lot_id: str
                        bidder: str
                        amount: int
                """),
                "verve_auction/exchange.py": textwrap.dedent("""\
                    from .rejections import BidTooLowError, LotClosedError
                    from .bids import AuctionLot, BidRecord

                    class BidExchange:
                        def __init__(self):
                            self._lots: dict[str, AuctionLot] = {}
                            self._top: dict[str, BidRecord] = {}
                            self._closed: set[str] = set()

                        def list_lot(self, lot: AuctionLot) -> None:
                            self._lots[lot.lot_id] = lot

                        def close_lot(self, lot_id: str) -> None:
                            self._closed.add(lot_id)

                        def place_bid(self, bid: BidRecord) -> BidRecord:
                            if bid.lot_id in self._closed:
                                raise LotClosedError(bid.lot_id)
                            lot = self._lots[bid.lot_id]
                            top = self._top.get(bid.lot_id)
                            min_req = lot.reserve if top is None else (top.amount + lot.step)
                            if bid.amount < min_req:
                                raise BidTooLowError(bid.lot_id, min_req)
                            self._top[bid.lot_id] = bid
                            return bid

                        def winner(self, lot_id: str) -> BidRecord:
                            return self._top.get(lot_id, BidRecord(lot_id=lot_id, bidder="none", amount=0))
                """),
            },
            "atomic_views": [(
                "Give the exact Python submodule imports (`from verve_auction.<submodule> import ...`) "
                "and class/method signatures for the `verve_auction` repository.",
                "```python\n"
                "from verve_auction.rejections import BidTooLowError, LotClosedError\n"
                "from verve_auction.bids import AuctionLot, BidRecord\n"
                "from verve_auction.exchange import BidExchange\n"
                "# BidTooLowError(lot_id: str, min_needed: int)\n"
                "# LotClosedError(lot_id: str)\n"
                "# AuctionLot(lot_id: str, reserve: int, step: int = 5)\n"
                "# BidRecord(lot_id: str, bidder: str, amount: int)\n"
                "# BidExchange()\n"
                "#   .list_lot(lot: AuctionLot) -> None\n"
                "#   .close_lot(lot_id: str) -> None\n"
                "#   .place_bid(bid: BidRecord) -> BidRecord\n"
                "#   .winner(lot_id: str) -> BidRecord\n"
                "```",
            )],
            "train_prompt": (
                "Using the `verve_auction` repository, write `run_single_lot(lot_id, reserve, step, bids)` where "
                "`bids` is `(bidder, amount)`. Place bids skipping too-low rejections and return `(winner_bidder, amount)`."
            ),
            "train_gold": textwrap.dedent("""\
                from verve_auction.rejections import BidTooLowError
                from verve_auction.bids import AuctionLot, BidRecord
                from verve_auction.exchange import BidExchange

                def run_single_lot(lot_id, reserve, step, bids):
                    ex = BidExchange()
                    ex.list_lot(AuctionLot(lot_id=lot_id, reserve=reserve, step=step))
                    for bidder, amt in bids:
                        try:
                            ex.place_bid(BidRecord(lot_id=lot_id, bidder=bidder, amount=amt))
                        except BidTooLowError:
                            continue
                    w = ex.winner(lot_id)
                    return (w.bidder, w.amount)
            """),
            "train_pytest": textwrap.dedent("""\
                from solution import run_single_lot

                def test_run_single_lot():
                    assert run_single_lot("L1", 50, 10, [("a", 40), ("b", 55), ("c", 60), ("d", 70)]) == ("d", 70)
            """),
            "train2_prompt": (
                "Using the `verve_auction` repository, write `count_closed_bids(lots, closed_ids, bids)` where "
                "`lots` is `(lot_id, reserve, step)` and `bids` is `(lot_id, bidder, amount)`. Return count of closed-lot errors."
            ),
            "train2_gold": textwrap.dedent("""\
                from verve_auction.rejections import BidTooLowError, LotClosedError
                from verve_auction.bids import AuctionLot, BidRecord
                from verve_auction.exchange import BidExchange

                def count_closed_bids(lots, closed_ids, bids):
                    ex = BidExchange()
                    for lid, res, st in lots:
                        ex.list_lot(AuctionLot(lot_id=lid, reserve=res, step=st))
                    for lid in closed_ids:
                        ex.close_lot(lid)
                    closed_cnt = 0
                    for lid, bidder, amt in bids:
                        try:
                            ex.place_bid(BidRecord(lot_id=lid, bidder=bidder, amount=amt))
                        except LotClosedError:
                            closed_cnt += 1
                        except BidTooLowError:
                            pass
                    return closed_cnt
            """),
            "train2_pytest": textwrap.dedent("""\
                from solution import count_closed_bids

                def test_count_closed_bids():
                    assert count_closed_bids([("L1", 10, 5)], ["L1"], [("L1", "a", 20)]) == 1
            """),
            "eval_v1_fn": "settle_auction_session",
            "eval_v1_prompt": (
                "Using the `verve_auction` repository, write `settle_auction_session(lots, events)` where `lots` is "
                "`(lot_id, reserve, step)` and `events` is `('bid', lot_id, bidder, amount)` or `('close', lot_id)`. "
                "Replay `events` and return `{'winners': {lot_id: (bidder, amount)}, 'too_low': int, 'closed_rej': int}`."
            ),
            "eval_v1_gold": textwrap.dedent("""\
                from verve_auction.rejections import BidTooLowError, LotClosedError
                from verve_auction.bids import AuctionLot, BidRecord
                from verve_auction.exchange import BidExchange

                def settle_auction_session(lots, events):
                    ex = BidExchange()
                    for lid, res, st in lots:
                        ex.list_lot(AuctionLot(lot_id=lid, reserve=res, step=st))
                    low = 0
                    closed = 0
                    for ev in events:
                        if ev[0] == "close":
                            ex.close_lot(ev[1])
                        else:
                            _, lid, bidder, amt = ev
                            try:
                                ex.place_bid(BidRecord(lot_id=lid, bidder=bidder, amount=amt))
                            except BidTooLowError:
                                low += 1
                            except LotClosedError:
                                closed += 1
                    winners = {lid: (ex.winner(lid).bidder, ex.winner(lid).amount) for lid, _, _ in lots}
                    return {"winners": winners, "too_low": low, "closed_rej": closed}
            """),
            "eval_v1_pytest": textwrap.dedent("""\
                from solution import settle_auction_session

                def test_settle_auction_session():
                    got = settle_auction_session(
                        [("A", 100, 10), ("B", 50, 5)],
                        [("bid", "A", "u1", 90), ("bid", "A", "u2", 100), ("close", "A"), ("bid", "A", "u3", 120), ("bid", "B", "u1", 55)],
                    )
                    assert got == {"winners": {"A": ("u2", 100), "B": ("u1", 55)}, "too_low": 1, "closed_rej": 1}
            """),
            "required_imports_v1": [("verve_auction.rejections", "BidTooLowError"), ("verve_auction.rejections", "LotClosedError"), ("verve_auction.bids", "AuctionLot"), ("verve_auction.bids", "BidRecord"), ("verve_auction.exchange", "BidExchange")],
            "required_symbols_v1": ["BidTooLowError", "LotClosedError", "AuctionLot", "BidRecord", "BidExchange", "place_bid", "winner"],
            "forbidden_leak_tokens_v1": ["BidExchange", "AuctionLot", "BidRecord", "BidTooLowError", "LotClosedError", "place_bid"],
            # Breaking v2 migration
            "v2_files": {
                "verve_auction/__init__.py": textwrap.dedent("""\
                    from .rejections import UnderIncrementRejection, FinalizedLotRejection
                    from .offers import OfferTicket, ClearingAward
                    from .book import OrderBook
                    __all__ = ["UnderIncrementRejection", "FinalizedLotRejection", "OfferTicket", "ClearingAward", "OrderBook"]
                """),
                "verve_auction/rejections.py": textwrap.dedent("""\
                    class UnderIncrementRejection(Exception):
                        def __init__(self, lot_code: str, floor_units: int):
                            super().__init__(f"Under increment {lot_code}: {floor_units}")
                            self.lot_code = lot_code
                            self.floor_units = floor_units

                    class FinalizedLotRejection(Exception):
                        def __init__(self, lot_code: str):
                            super().__init__(f"Finalized lot {lot_code}")
                            self.lot_code = lot_code
                """),
                "verve_auction/offers.py": textwrap.dedent("""\
                    from dataclasses import dataclass

                    @dataclass(frozen=True)
                    class OfferTicket:
                        lot_code: str
                        participant: str
                        units: int

                    @dataclass(frozen=True)
                    class ClearingAward:
                        lot_code: str
                        participant: str
                        awarded_units: int
                """),
                "verve_auction/book.py": textwrap.dedent("""\
                    from .rejections import UnderIncrementRejection, FinalizedLotRejection
                    from .offers import OfferTicket, ClearingAward

                    class OrderBook:
                        def __init__(self):
                            self._cfg: dict[str, tuple[int, int]] = {}
                            self._best: dict[str, OfferTicket] = {}
                            self._finalized: set[str] = set()

                        def open_lot(self, lot_code: str, floor_units: int, inc_units: int = 5) -> None:
                            self._cfg[lot_code] = (int(floor_units), int(inc_units))

                        def submit_offer(self, ticket: OfferTicket) -> OfferTicket:
                            if ticket.lot_code in self._finalized:
                                raise FinalizedLotRejection(ticket.lot_code)
                            fl, inc = self._cfg[ticket.lot_code]
                            cur = self._best.get(ticket.lot_code)
                            need = fl if cur is None else (cur.units + inc)
                            if ticket.units < need:
                                raise UnderIncrementRejection(ticket.lot_code, need)
                            self._best[ticket.lot_code] = ticket
                            return ticket

                        def finalize_lot(self, lot_code: str) -> ClearingAward:
                            self._finalized.add(lot_code)
                            best = self._best.get(lot_code)
                            if best is None:
                                return ClearingAward(lot_code=lot_code, participant="unsold", awarded_units=0)
                            return ClearingAward(lot_code=lot_code, participant=best.participant, awarded_units=best.units)
                """),
            },
            "v2_atomic_views": [(
                "Give the exact Python submodule imports (`from verve_auction.<submodule> import ...`) "
                "and class/method signatures for the migrated v2 `verve_auction` repository.",
                "```python\n"
                "from verve_auction.rejections import UnderIncrementRejection, FinalizedLotRejection\n"
                "from verve_auction.offers import OfferTicket, ClearingAward\n"
                "from verve_auction.book import OrderBook\n"
                "# UnderIncrementRejection(lot_code: str, floor_units: int)\n"
                "# FinalizedLotRejection(lot_code: str)\n"
                "# OfferTicket(lot_code: str, participant: str, units: int)\n"
                "# ClearingAward(lot_code: str, participant: str, awarded_units: int)\n"
                "# OrderBook()\n"
                "#   .open_lot(lot_code: str, floor_units: int, inc_units: int = 5) -> None\n"
                "#   .submit_offer(ticket: OfferTicket) -> OfferTicket\n"
                "#   .finalize_lot(lot_code: str) -> ClearingAward\n"
                "```",
            )],
            "v2_train_prompt": (
                "Using the migrated v2 `verve_auction` repository, write `award_v2_lot(code, floor_u, inc_u, offers)` "
                "where `offers` is `(participant, units)`. Submit offers skipping under-increment rejections, finalize, "
                "and return `(participant, awarded_units)`."
            ),
            "v2_train_gold": textwrap.dedent("""\
                from verve_auction.rejections import UnderIncrementRejection
                from verve_auction.offers import OfferTicket
                from verve_auction.book import OrderBook

                def award_v2_lot(code, floor_u, inc_u, offers):
                    book = OrderBook()
                    book.open_lot(code, floor_u, inc_u)
                    for part, u in offers:
                        try:
                            book.submit_offer(OfferTicket(lot_code=code, participant=part, units=u))
                        except UnderIncrementRejection:
                            continue
                    aw = book.finalize_lot(code)
                    return (aw.participant, aw.awarded_units)
            """),
            "v2_train_pytest": textwrap.dedent("""\
                from solution import award_v2_lot

                def test_award_v2_lot():
                    assert award_v2_lot("K1", 20, 5, [("a", 15), ("b", 20), ("c", 22), ("d", 30)]) == ("d", 30)
            """),
            "v2_train2_prompt": (
                "Using the migrated v2 `verve_auction` repository, write `detect_v2_late_offer(code, floor_u, offers)` "
                "that opens `code`, finalizes it immediately, submits `offers` (`(participant, units)`), and returns "
                "count of finalized-lot rejections."
            ),
            "v2_train2_gold": textwrap.dedent("""\
                from verve_auction.rejections import FinalizedLotRejection, UnderIncrementRejection
                from verve_auction.offers import OfferTicket
                from verve_auction.book import OrderBook

                def detect_v2_late_offer(code, floor_u, offers):
                    book = OrderBook()
                    book.open_lot(code, floor_u)
                    book.finalize_lot(code)
                    late = 0
                    for part, u in offers:
                        try:
                            book.submit_offer(OfferTicket(lot_code=code, participant=part, units=u))
                        except FinalizedLotRejection:
                            late += 1
                        except UnderIncrementRejection:
                            pass
                    return late
            """),
            "v2_train2_pytest": textwrap.dedent("""\
                from solution import detect_v2_late_offer

                def test_detect_v2_late_offer():
                    assert detect_v2_late_offer("K2", 10, [("a", 20), ("b", 30)]) == 2
            """),
            "eval_v2_fn": "clear_v2_order_book",
            "eval_v2_prompt": (
                "Using the migrated v2 `verve_auction` repository, write `clear_v2_order_book(lot_defs, actions)` where "
                "`lot_defs` is `(lot_code, floor_u, inc_u)` and `actions` is `('offer', code, part, u)` or `('finalize', code)`. "
                "Open all lots, replay `actions`, and return `{'awards': {code: (participant, awarded_units)}, "
                "'under_inc': int, 'finalized_rej': int}` recording awards for every finalized lot."
            ),
            "eval_v2_gold": textwrap.dedent("""\
                from verve_auction.rejections import UnderIncrementRejection, FinalizedLotRejection
                from verve_auction.offers import OfferTicket
                from verve_auction.book import OrderBook

                def clear_v2_order_book(lot_defs, actions):
                    book = OrderBook()
                    for code, fl, inc in lot_defs:
                        book.open_lot(code, fl, inc)
                    awards = {}
                    under_inc = 0
                    fin_rej = 0
                    for act in actions:
                        if act[0] == "finalize":
                            aw = book.finalize_lot(act[1])
                            awards[aw.lot_code] = (aw.participant, aw.awarded_units)
                        else:
                            _, code, part, u = act
                            try:
                                book.submit_offer(OfferTicket(lot_code=code, participant=part, units=u))
                            except UnderIncrementRejection:
                                under_inc += 1
                            except FinalizedLotRejection:
                                fin_rej += 1
                    return {"awards": awards, "under_inc": under_inc, "finalized_rej": fin_rej}
            """),
            "eval_v2_pytest": textwrap.dedent("""\
                from solution import clear_v2_order_book

                def test_clear_v2_order_book():
                    got = clear_v2_order_book(
                        [("M1", 50, 10), ("M2", 30, 5)],
                        [("offer", "M1", "p1", 40), ("offer", "M1", "p2", 55), ("finalize", "M1"), ("offer", "M1", "p3", 80), ("finalize", "M2")],
                    )
                    assert got == {"awards": {"M1": ("p2", 55), "M2": ("unsold", 0)}, "under_inc": 1, "finalized_rej": 1}
            """),
            "stale_v1_symbols": ["BidExchange", "AuctionLot", "BidRecord", "BidTooLowError", "LotClosedError", "place_bid"],
            "required_imports_v2": [("verve_auction.rejections", "UnderIncrementRejection"), ("verve_auction.rejections", "FinalizedLotRejection"), ("verve_auction.offers", "OfferTicket"), ("verve_auction.book", "OrderBook")],
            "required_symbols_v2": ["UnderIncrementRejection", "FinalizedLotRejection", "OfferTicket", "OrderBook", "submit_offer", "finalize_lot"],
            "forbidden_leak_tokens_v2": ["OrderBook", "OfferTicket", "ClearingAward", "UnderIncrementRejection", "FinalizedLotRejection", "submit_offer", "finalize_lot"],
        },
        # ===================================================================
        # Repo 18 (index 17, v1_sibling_unseen): lumen_config (Layered Schema Config Loader)
        # ===================================================================
        {
            "id": "lumen_config",
            "title": "Lumen Layered Typed Environment Config Loader",
            "domain": "config_validation",
            "phase2_role": "v1_sibling_unseen",
            "files": {
                "lumen_config/__init__.py": textwrap.dedent("""\
                    from .errors import LockedKeyError, SchemaTypeError
                    from .schemas import FieldRule
                    from .loader import ConfigLoader
                    __all__ = ["LockedKeyError", "SchemaTypeError", "FieldRule", "ConfigLoader"]
                """),
                "lumen_config/errors.py": textwrap.dedent("""\
                    class LockedKeyError(Exception):
                        def __init__(self, key: str):
                            super().__init__(f"Locked key {key}")
                            self.key = key

                    class SchemaTypeError(Exception):
                        def __init__(self, key: str, expected: str):
                            super().__init__(f"Bad type for {key}: expected {expected}")
                            self.key = key
                            self.expected = expected
                """),
                "lumen_config/schemas.py": textwrap.dedent("""\
                    from dataclasses import dataclass

                    @dataclass(frozen=True)
                    class FieldRule:
                        key: str
                        kind: str
                        locked: bool = False
                """),
                "lumen_config/loader.py": textwrap.dedent("""\
                    from .errors import LockedKeyError, SchemaTypeError
                    from .schemas import FieldRule

                    class ConfigLoader:
                        def __init__(self):
                            self._rules: dict[str, FieldRule] = {}
                            self._values: dict[str, object] = {}

                        def declare_field(self, rule: FieldRule) -> None:
                            self._rules[rule.key] = rule

                        def _check_kind(self, key: str, val: object, kind: str) -> None:
                            if kind == "int" and (not isinstance(val, int) or isinstance(val, bool)):
                                raise SchemaTypeError(key, "int")
                            if kind == "bool" and not isinstance(val, bool):
                                raise SchemaTypeError(key, "bool")
                            if kind == "str" and not isinstance(val, str):
                                raise SchemaTypeError(key, "str")

                        def set_value(self, key: str, val: object) -> None:
                            rule = self._rules[key]
                            if rule.locked and key in self._values:
                                raise LockedKeyError(key)
                            self._check_kind(key, val, rule.kind)
                            self._values[key] = val

                        def export_dict(self) -> dict[str, object]:
                            return dict(self._values)
                """),
            },
            "atomic_views": [(
                "Give the exact Python submodule imports (`from lumen_config.<submodule> import ...`) "
                "and class/method signatures for the `lumen_config` repository.",
                "```python\n"
                "from lumen_config.errors import LockedKeyError, SchemaTypeError\n"
                "from lumen_config.schemas import FieldRule\n"
                "from lumen_config.loader import ConfigLoader\n"
                "# LockedKeyError(key: str)  # attribute .key\n"
                "# SchemaTypeError(key: str, expected: str)  # attribute .key attribute .expected\n"
                "# FieldRule(key: str, kind: str, locked: bool = False)\n"
                "# ConfigLoader()\n"
                "#   .declare_field(rule: FieldRule) -> None\n"
                "#   .set_value(key: str, val: object) -> None\n"
                "#   .export_dict() -> dict[str, object]\n"
                "```",
            )],
            "train_prompt": (
                "Using the `lumen_config` repository, write `load_clean_config(rules, pairs)` where `rules` is "
                "`(key, kind, locked)` and `pairs` is `(key, value)`. Apply values skipping type errors and return dict."
            ),
            "train_gold": textwrap.dedent("""\
                from lumen_config.errors import SchemaTypeError
                from lumen_config.schemas import FieldRule
                from lumen_config.loader import ConfigLoader

                def load_clean_config(rules, pairs):
                    ld = ConfigLoader()
                    for k, kind, lk in rules:
                        ld.declare_field(FieldRule(key=k, kind=kind, locked=lk))
                    for k, v in pairs:
                        try:
                            ld.set_value(k, v)
                        except SchemaTypeError:
                            continue
                    return ld.export_dict()
            """),
            "train_pytest": textwrap.dedent("""\
                from solution import load_clean_config

                def test_load_clean_config():
                    assert load_clean_config([("port", "int", False)], [("port", "bad"), ("port", 8080)]) == {"port": 8080}
            """),
            "train2_prompt": (
                "Using the `lumen_config` repository, write `count_locked_overrides(rules, base_pairs, override_pairs)` "
                "applying base then override pairs and returning count of locked-key rejections."
            ),
            "train2_gold": textwrap.dedent("""\
                from lumen_config.errors import LockedKeyError, SchemaTypeError
                from lumen_config.schemas import FieldRule
                from lumen_config.loader import ConfigLoader

                def count_locked_overrides(rules, base_pairs, override_pairs):
                    ld = ConfigLoader()
                    for k, kind, lk in rules:
                        ld.declare_field(FieldRule(key=k, kind=kind, locked=lk))
                    for k, v in base_pairs:
                        ld.set_value(k, v)
                    rej = 0
                    for k, v in override_pairs:
                        try:
                            ld.set_value(k, v)
                        except LockedKeyError:
                            rej += 1
                        except SchemaTypeError:
                            pass
                    return rej
            """),
            "train2_pytest": textwrap.dedent("""\
                from solution import count_locked_overrides

                def test_count_locked_overrides():
                    assert count_locked_overrides([("env", "str", True)], [("env", "prod")], [("env", "dev")]) == 1
            """),
            "eval_v1_fn": "merge_layered_configs",
            "eval_v1_prompt": (
                "Using the `lumen_config` repository, write `merge_layered_configs(rules, layers)` where `rules` is "
                "`(key, kind, locked)` and `layers` is a list of lists of `(key, value)` pairs applied in order. "
                "Return `{'config': dict, 'type_errors': [keys], 'locked_errors': [keys]}`."
            ),
            "eval_v1_gold": textwrap.dedent("""\
                from lumen_config.errors import LockedKeyError, SchemaTypeError
                from lumen_config.schemas import FieldRule
                from lumen_config.loader import ConfigLoader

                def merge_layered_configs(rules, layers):
                    ld = ConfigLoader()
                    for k, kind, lk in rules:
                        ld.declare_field(FieldRule(key=k, kind=kind, locked=lk))
                    t_errs = []
                    l_errs = []
                    for layer in layers:
                        for k, v in layer:
                            try:
                                ld.set_value(k, v)
                            except SchemaTypeError as exc:
                                t_errs.append(exc.key)
                            except LockedKeyError as exc:
                                l_errs.append(exc.key)
                    return {"config": ld.export_dict(), "type_errors": t_errs, "locked_errors": l_errs}
            """),
            "eval_v1_pytest": textwrap.dedent("""\
                from solution import merge_layered_configs

                def test_merge_layered_configs():
                    got = merge_layered_configs(
                        [("mode", "str", True), ("retries", "int", False), ("debug", "bool", False)],
                        [[("mode", "prod"), ("retries", 3)], [("mode", "dev"), ("retries", True), ("debug", True)]],
                    )
                    assert got == {"config": {"mode": "prod", "retries": 3, "debug": True}, "type_errors": ["retries"], "locked_errors": ["mode"]}
            """),
            "eval_v2_fn": "diff_validated_envs",
            "eval_v2_prompt": (
                "Using the `lumen_config` repository, write `diff_validated_envs(rules, env_a_pairs, env_b_pairs)` "
                "loading `env_a_pairs` and `env_b_pairs` into two separate loaders under `rules` (skipping type and "
                "locked errors). Return `{'changed_keys': sorted_keys_with_diff_values, 'a_errors': int, 'b_errors': int}`."
            ),
            "eval_v2_gold": textwrap.dedent("""\
                from lumen_config.errors import LockedKeyError, SchemaTypeError
                from lumen_config.schemas import FieldRule
                from lumen_config.loader import ConfigLoader

                def diff_validated_envs(rules, env_a_pairs, env_b_pairs):
                    def _load(pairs):
                        ld = ConfigLoader()
                        for k, kind, lk in rules:
                            ld.declare_field(FieldRule(key=k, kind=kind, locked=lk))
                        errs = 0
                        for k, v in pairs:
                            try:
                                ld.set_value(k, v)
                            except (LockedKeyError, SchemaTypeError):
                                errs += 1
                        return ld.export_dict(), errs

                    da, ea = _load(env_a_pairs)
                    db, eb = _load(env_b_pairs)
                    all_keys = set(da.keys()) | set(db.keys())
                    changed = sorted(k for k in all_keys if da.get(k) != db.get(k))
                    return {"changed_keys": changed, "a_errors": ea, "b_errors": eb}
            """),
            "eval_v2_pytest": textwrap.dedent("""\
                from solution import diff_validated_envs

                def test_diff_validated_envs():
                    got = diff_validated_envs(
                        [("port", "int", False), ("tls", "bool", True)],
                        [("port", 80), ("tls", True), ("tls", False)],
                        [("port", 443), ("tls", True), ("port", "nope")],
                    )
                    assert got == {"changed_keys": ["port"], "a_errors": 1, "b_errors": 1}
            """),
            "required_imports_v1": [("lumen_config.errors", "LockedKeyError"), ("lumen_config.errors", "SchemaTypeError"), ("lumen_config.schemas", "FieldRule"), ("lumen_config.loader", "ConfigLoader")],
            "required_symbols_v1": ["LockedKeyError", "SchemaTypeError", "FieldRule", "ConfigLoader", "declare_field", "set_value"],
            "required_imports_v2": [("lumen_config.errors", "LockedKeyError"), ("lumen_config.errors", "SchemaTypeError"), ("lumen_config.schemas", "FieldRule"), ("lumen_config.loader", "ConfigLoader")],
            "required_symbols_v2": ["LockedKeyError", "SchemaTypeError", "FieldRule", "ConfigLoader", "declare_field", "set_value", "export_dict"],
            "forbidden_leak_tokens_v1": ["ConfigLoader", "FieldRule", "LockedKeyError", "SchemaTypeError", "declare_field", "export_dict"],
            "forbidden_leak_tokens_v2": ["ConfigLoader", "FieldRule", "LockedKeyError", "SchemaTypeError", "declare_field", "export_dict"],
        },
        # ===================================================================
        # Repo 19 (index 18, v2_migration): stratum_wal (Append-Only Write-Ahead Log)
        # ===================================================================
        {
            "id": "stratum_wal",
            "title": "Stratum Append-Only Write-Ahead Log",
            "domain": "storage_wal",
            "phase2_role": "v2_migration",
            "files": {
                "stratum_wal/__init__.py": textwrap.dedent("""\
                    from .faults import LogSealedError, BadLsnError
                    from .records import LogRecord
                    from .wal import WriteAheadLog
                    __all__ = ["LogSealedError", "BadLsnError", "LogRecord", "WriteAheadLog"]
                """),
                "stratum_wal/faults.py": textwrap.dedent("""\
                    class LogSealedError(Exception):
                        pass

                    class BadLsnError(Exception):
                        def __init__(self, lsn: int):
                            super().__init__(f"Bad LSN {lsn}")
                            self.lsn = lsn
                """),
                "stratum_wal/records.py": textwrap.dedent("""\
                    from dataclasses import dataclass

                    @dataclass(frozen=True)
                    class LogRecord:
                        lsn: int
                        key: str
                        value: str
                """),
                "stratum_wal/wal.py": textwrap.dedent("""\
                    from .faults import LogSealedError, BadLsnError
                    from .records import LogRecord

                    class WriteAheadLog:
                        def __init__(self):
                            self._records: list[LogRecord] = []
                            self._sealed = False

                        def append(self, key: str, value: str) -> LogRecord:
                            if self._sealed:
                                raise LogSealedError("WAL is sealed")
                            rec = LogRecord(lsn=len(self._records) + 1, key=key, value=value)
                            self._records.append(rec)
                            return rec

                        def seal(self) -> None:
                            self._sealed = True

                        def read_from(self, start_lsn: int) -> list[LogRecord]:
                            if start_lsn < 1 or start_lsn > len(self._records) + 1:
                                raise BadLsnError(start_lsn)
                            return [r for r in self._records if r.lsn >= start_lsn]
                """),
            },
            "atomic_views": [(
                "Give the exact Python submodule imports (`from stratum_wal.<submodule> import ...`) "
                "and class/method signatures for the `stratum_wal` repository.",
                "```python\n"
                "from stratum_wal.faults import LogSealedError, BadLsnError\n"
                "from stratum_wal.records import LogRecord\n"
                "from stratum_wal.wal import WriteAheadLog\n"
                "# LogSealedError()\n"
                "# BadLsnError(lsn: int)\n"
                "# LogRecord(lsn: int, key: str, value: str)\n"
                "# WriteAheadLog()\n"
                "#   .append(key: str, value: str) -> LogRecord\n"
                "#   .seal() -> None\n"
                "#   .read_from(start_lsn: int) -> list[LogRecord]\n"
                "```",
            )],
            "train_prompt": (
                "Using the `stratum_wal` repository, write `append_and_replay(pairs, start_lsn)` appending `(k, v)` "
                "pairs and returning `[(lsn, key, value)]` from `start_lsn` (or `[]` on bad LSN)."
            ),
            "train_gold": textwrap.dedent("""\
                from stratum_wal.faults import BadLsnError
                from stratum_wal.wal import WriteAheadLog

                def append_and_replay(pairs, start_lsn):
                    wal = WriteAheadLog()
                    for k, v in pairs:
                        wal.append(k, v)
                    try:
                        return [(r.lsn, r.key, r.value) for r in wal.read_from(start_lsn)]
                    except BadLsnError:
                        return []
            """),
            "train_pytest": textwrap.dedent("""\
                from solution import append_and_replay

                def test_append_and_replay():
                    assert append_and_replay([("a", "1"), ("b", "2")], 2) == [(2, "b", "2")]
                    assert append_and_replay([("a", "1")], 9) == []
            """),
            "train2_prompt": (
                "Using the `stratum_wal` repository, write `count_sealed_writes(ops)` where `ops` is `('put', k, v)` "
                "or `('seal',)`. Return count of sealed-log rejections."
            ),
            "train2_gold": textwrap.dedent("""\
                from stratum_wal.faults import LogSealedError
                from stratum_wal.wal import WriteAheadLog

                def count_sealed_writes(ops):
                    wal = WriteAheadLog()
                    rej = 0
                    for op in ops:
                        if op[0] == "seal":
                            wal.seal()
                        else:
                            try:
                                wal.append(op[1], op[2])
                            except LogSealedError:
                                rej += 1
                    return rej
            """),
            "train2_pytest": textwrap.dedent("""\
                from solution import count_sealed_writes

                def test_count_sealed_writes():
                    assert count_sealed_writes([("put", "k", "1"), ("seal",), ("put", "k", "2")]) == 1
            """),
            "eval_v1_fn": "recover_wal_state",
            "eval_v1_prompt": (
                "Using the `stratum_wal` repository, write `recover_wal_state(ops, replay_lsn)` where `ops` is "
                "`('put', key, value)` or `('seal',)`. Replay `ops` counting sealed rejections, then read from "
                "`replay_lsn` and materialize the latest `{key: value}` state. Return `{'state': dict, "
                "'sealed_rej': int, 'bad_lsn': bool}`."
            ),
            "eval_v1_gold": textwrap.dedent("""\
                from stratum_wal.faults import LogSealedError, BadLsnError
                from stratum_wal.wal import WriteAheadLog

                def recover_wal_state(ops, replay_lsn):
                    wal = WriteAheadLog()
                    sealed_rej = 0
                    for op in ops:
                        if op[0] == "seal":
                            wal.seal()
                        else:
                            try:
                                wal.append(op[1], op[2])
                            except LogSealedError:
                                sealed_rej += 1
                    try:
                        recs = wal.read_from(replay_lsn)
                    except BadLsnError:
                        return {"state": {}, "sealed_rej": sealed_rej, "bad_lsn": True}
                    state = {}
                    for r in recs:
                        state[r.key] = r.value
                    return {"state": state, "sealed_rej": sealed_rej, "bad_lsn": False}
            """),
            "eval_v1_pytest": textwrap.dedent("""\
                from solution import recover_wal_state

                def test_recover_wal_state():
                    got = recover_wal_state([("put", "a", "1"), ("put", "b", "2"), ("put", "a", "3"), ("seal",), ("put", "c", "4")], 2)
                    assert got == {"state": {"b": "2", "a": "3"}, "sealed_rej": 1, "bad_lsn": False}
                    assert recover_wal_state([("put", "a", "1")], 0) == {"state": {}, "sealed_rej": 0, "bad_lsn": True}
            """),
            "required_imports_v1": [("stratum_wal.faults", "LogSealedError"), ("stratum_wal.faults", "BadLsnError"), ("stratum_wal.wal", "WriteAheadLog")],
            "required_symbols_v1": ["LogSealedError", "BadLsnError", "WriteAheadLog", "append", "seal", "read_from"],
            "forbidden_leak_tokens_v1": ["WriteAheadLog", "LogRecord", "LogSealedError", "BadLsnError", "read_from"],
            # Breaking v2 migration
            "v2_files": {
                "stratum_wal/__init__.py": textwrap.dedent("""\
                    from .faults import SegmentClosedFault, InvalidCursorFault
                    from .entries import WalEntry, CommitAck
                    from .segment import LogSegment
                    __all__ = ["SegmentClosedFault", "InvalidCursorFault", "WalEntry", "CommitAck", "LogSegment"]
                """),
                "stratum_wal/faults.py": textwrap.dedent("""\
                    class SegmentClosedFault(Exception):
                        pass

                    class InvalidCursorFault(Exception):
                        def __init__(self, cursor: int):
                            super().__init__(f"Invalid cursor {cursor}")
                            self.cursor = cursor
                """),
                "stratum_wal/entries.py": textwrap.dedent("""\
                    from dataclasses import dataclass

                    @dataclass(frozen=True)
                    class WalEntry:
                        stream_key: str
                        payload_text: str

                    @dataclass(frozen=True)
                    class CommitAck:
                        offset: int
                        stream_key: str
                        payload_text: str
                """),
                "stratum_wal/segment.py": textwrap.dedent("""\
                    from .faults import SegmentClosedFault, InvalidCursorFault
                    from .entries import WalEntry, CommitAck

                    class LogSegment:
                        def __init__(self):
                            self._acks: list[CommitAck] = []
                            self._closed = False

                        def write_entry(self, entry: WalEntry) -> CommitAck:
                            if self._closed:
                                raise SegmentClosedFault("Segment closed")
                            ack = CommitAck(offset=len(self._acks), stream_key=entry.stream_key, payload_text=entry.payload_text)
                            self._acks.append(ack)
                            return ack

                        def close_segment(self) -> None:
                            self._closed = True

                        def replay_since(self, cursor: int) -> list[CommitAck]:
                            if cursor < 0 or cursor > len(self._acks):
                                raise InvalidCursorFault(cursor)
                            return list(self._acks[cursor:])
                """),
            },
            "v2_atomic_views": [(
                "Give the exact Python submodule imports (`from stratum_wal.<submodule> import ...`) "
                "and class/method signatures for the migrated v2 `stratum_wal` repository.",
                "```python\n"
                "from stratum_wal.faults import SegmentClosedFault, InvalidCursorFault\n"
                "from stratum_wal.entries import WalEntry, CommitAck\n"
                "from stratum_wal.segment import LogSegment\n"
                "# SegmentClosedFault()\n"
                "# InvalidCursorFault(cursor: int)\n"
                "# WalEntry(stream_key: str, payload_text: str)\n"
                "# CommitAck(offset: int, stream_key: str, payload_text: str)\n"
                "# LogSegment()\n"
                "#   .write_entry(entry: WalEntry) -> CommitAck\n"
                "#   .close_segment() -> None\n"
                "#   .replay_since(cursor: int) -> list[CommitAck]\n"
                "```",
            )],
            "v2_train_prompt": (
                "Using the migrated v2 `stratum_wal` repository, write `write_v2_entries(pairs)` writing `(k, v)` "
                "entries to a fresh v2 segment and returning list of committed offsets."
            ),
            "v2_train_gold": textwrap.dedent("""\
                from stratum_wal.entries import WalEntry
                from stratum_wal.segment import LogSegment

                def write_v2_entries(pairs):
                    seg = LogSegment()
                    return [seg.write_entry(WalEntry(stream_key=k, payload_text=v)).offset for k, v in pairs]
            """),
            "v2_train_pytest": textwrap.dedent("""\
                from solution import write_v2_entries

                def test_write_v2_entries():
                    assert write_v2_entries([("x", "1"), ("y", "2")]) == [0, 1]
            """),
            "v2_train2_prompt": (
                "Using the migrated v2 `stratum_wal` repository, write `replay_v2_slice(pairs, cursor)` writing "
                "`pairs` and returning `[(offset, stream_key)]` from `cursor` or `[]` on invalid cursor."
            ),
            "v2_train2_gold": textwrap.dedent("""\
                from stratum_wal.faults import InvalidCursorFault
                from stratum_wal.entries import WalEntry
                from stratum_wal.segment import LogSegment

                def replay_v2_slice(pairs, cursor):
                    seg = LogSegment()
                    for k, v in pairs:
                        seg.write_entry(WalEntry(stream_key=k, payload_text=v))
                    try:
                        return [(a.offset, a.stream_key) for a in seg.replay_since(cursor)]
                    except InvalidCursorFault:
                        return []
            """),
            "v2_train2_pytest": textwrap.dedent("""\
                from solution import replay_v2_slice

                def test_replay_v2_slice():
                    assert replay_v2_slice([("a", "1"), ("b", "2")], 1) == [(1, "b")]
                    assert replay_v2_slice([("a", "1")], 5) == []
            """),
            "eval_v2_fn": "rebuild_v2_segment_view",
            "eval_v2_prompt": (
                "Using the migrated v2 `stratum_wal` repository, write `rebuild_v2_segment_view(cmds, cursor)` where "
                "`cmds` is `('write', key, text)` or `('close',)`. Execute commands counting closed-segment faults, "
                "replay from `cursor`, and build `{stream_key: payload_text}`. Return `{'view': dict, "
                "'closed_faults': int, 'invalid_cursor': bool}`."
            ),
            "eval_v2_gold": textwrap.dedent("""\
                from stratum_wal.faults import SegmentClosedFault, InvalidCursorFault
                from stratum_wal.entries import WalEntry
                from stratum_wal.segment import LogSegment

                def rebuild_v2_segment_view(cmds, cursor):
                    seg = LogSegment()
                    closed_cnt = 0
                    for cmd in cmds:
                        if cmd[0] == "close":
                            seg.close_segment()
                        else:
                            try:
                                seg.write_entry(WalEntry(stream_key=cmd[1], payload_text=cmd[2]))
                            except SegmentClosedFault:
                                closed_cnt += 1
                    try:
                        acks = seg.replay_since(cursor)
                    except InvalidCursorFault:
                        return {"view": {}, "closed_faults": closed_cnt, "invalid_cursor": True}
                    view = {}
                    for ack in acks:
                        view[ack.stream_key] = ack.payload_text
                    return {"view": view, "closed_faults": closed_cnt, "invalid_cursor": False}
            """),
            "eval_v2_pytest": textwrap.dedent("""\
                from solution import rebuild_v2_segment_view

                def test_rebuild_v2_segment_view():
                    got = rebuild_v2_segment_view([("write", "k1", "v1"), ("write", "k2", "v2"), ("write", "k1", "v3"), ("close",), ("write", "k3", "v4")], 1)
                    assert got == {"view": {"k2": "v2", "k1": "v3"}, "closed_faults": 1, "invalid_cursor": False}
                    assert rebuild_v2_segment_view([("write", "k1", "v1")], -1) == {"view": {}, "closed_faults": 0, "invalid_cursor": True}
            """),
            "stale_v1_symbols": ["WriteAheadLog", "LogRecord", "LogSealedError", "BadLsnError", "read_from"],
            "required_imports_v2": [("stratum_wal.faults", "SegmentClosedFault"), ("stratum_wal.faults", "InvalidCursorFault"), ("stratum_wal.entries", "WalEntry"), ("stratum_wal.segment", "LogSegment")],
            "required_symbols_v2": ["SegmentClosedFault", "InvalidCursorFault", "WalEntry", "LogSegment", "write_entry", "replay_since"],
            "forbidden_leak_tokens_v2": ["LogSegment", "WalEntry", "CommitAck", "SegmentClosedFault", "InvalidCursorFault", "write_entry", "replay_since"],
        },
        # ===================================================================
        # Repo 20 (index 19, v1_sibling_unseen): vortex_graph (Weighted Shortest-Path Router)
        # ===================================================================
        {
            "id": "vortex_graph",
            "title": "Vortex Weighted Shortest-Path Mesh Router",
            "domain": "graph_routing",
            "phase2_role": "v1_sibling_unseen",
            "files": {
                "vortex_graph/__init__.py": textwrap.dedent("""\
                    from .errors import NegativeWeightError, UnreachableNodeError
                    from .links import MeshLink
                    from .mesh import MeshRouter
                    __all__ = ["NegativeWeightError", "UnreachableNodeError", "MeshLink", "MeshRouter"]
                """),
                "vortex_graph/errors.py": textwrap.dedent("""\
                    class NegativeWeightError(Exception):
                        def __init__(self, weight: int):
                            super().__init__(f"Negative weight {weight}")
                            self.weight = weight

                    class UnreachableNodeError(Exception):
                        def __init__(self, src: str, dst: str):
                            super().__init__(f"No route {src} -> {dst}")
                            self.src = src
                            self.dst = dst
                """),
                "vortex_graph/links.py": textwrap.dedent("""\
                    from dataclasses import dataclass

                    @dataclass(frozen=True)
                    class MeshLink:
                        src: str
                        dst: str
                        latency_ms: int
                """),
                "vortex_graph/mesh.py": textwrap.dedent("""\
                    import heapq
                    from .errors import NegativeWeightError, UnreachableNodeError
                    from .links import MeshLink

                    class MeshRouter:
                        def __init__(self):
                            self._adj: dict[str, list[tuple[str, int]]] = {}
                            self._down: set[tuple[str, str]] = set()

                        def add_link(self, link: MeshLink) -> None:
                            if link.latency_ms < 0:
                                raise NegativeWeightError(link.latency_ms)
                            self._adj.setdefault(link.src, []).append((link.dst, int(link.latency_ms)))

                        def mark_down(self, src: str, dst: str) -> None:
                            self._down.add((src, dst))

                        def shortest_ms(self, src: str, dst: str) -> int:
                            pq = [(0, src)]
                            best: dict[str, int] = {src: 0}
                            while pq:
                                d, u = heapq.heappop(pq)
                                if u == dst:
                                    return d
                                if d > best.get(u, 10**18):
                                    continue
                                for v, w in self._adj.get(u, []):
                                    if (u, v) in self._down:
                                        continue
                                    nd = d + w
                                    if nd < best.get(v, 10**18):
                                        best[v] = nd
                                        heapq.heappush(pq, (nd, v))
                            raise UnreachableNodeError(src, dst)
                """),
            },
            "atomic_views": [(
                "Give the exact Python submodule imports (`from vortex_graph.<submodule> import ...`) "
                "and class/method signatures for the `vortex_graph` repository.",
                "```python\n"
                "from vortex_graph.errors import NegativeWeightError, UnreachableNodeError\n"
                "from vortex_graph.links import MeshLink\n"
                "from vortex_graph.mesh import MeshRouter\n"
                "# NegativeWeightError(weight: int)\n"
                "# UnreachableNodeError(src: str, dst: str)\n"
                "# MeshLink(src: str, dst: str, latency_ms: int)\n"
                "# MeshRouter()\n"
                "#   .add_link(link: MeshLink) -> None\n"
                "#   .mark_down(src: str, dst: str) -> None\n"
                "#   .shortest_ms(src: str, dst: str) -> int\n"
                "```",
            )],
            "train_prompt": (
                "Using the `vortex_graph` repository, write `compute_route_latency(links, src, dst)` where `links` "
                "is `(u, v, ms)`. Skip negative-weight links and return shortest latency or `-1` if unreachable."
            ),
            "train_gold": textwrap.dedent("""\
                from vortex_graph.errors import NegativeWeightError, UnreachableNodeError
                from vortex_graph.links import MeshLink
                from vortex_graph.mesh import MeshRouter

                def compute_route_latency(links, src, dst):
                    r = MeshRouter()
                    for u, v, ms in links:
                        try:
                            r.add_link(MeshLink(src=u, dst=v, latency_ms=ms))
                        except NegativeWeightError:
                            continue
                    try:
                        return r.shortest_ms(src, dst)
                    except UnreachableNodeError:
                        return -1
            """),
            "train_pytest": textwrap.dedent("""\
                from solution import compute_route_latency

                def test_compute_route_latency():
                    assert compute_route_latency([("a", "b", 4), ("b", "c", 6), ("a", "c", 15)], "a", "c") == 10
                    assert compute_route_latency([("a", "b", 4)], "a", "z") == -1
            """),
            "train2_prompt": (
                "Using the `vortex_graph` repository, write `count_negative_links(links)` adding `(u, v, ms)` links "
                "to a router and returning count of negative-weight rejections."
            ),
            "train2_gold": textwrap.dedent("""\
                from vortex_graph.errors import NegativeWeightError
                from vortex_graph.links import MeshLink
                from vortex_graph.mesh import MeshRouter

                def count_negative_links(links):
                    r = MeshRouter()
                    bad = 0
                    for u, v, ms in links:
                        try:
                            r.add_link(MeshLink(src=u, dst=v, latency_ms=ms))
                        except NegativeWeightError:
                            bad += 1
                    return bad
            """),
            "train2_pytest": textwrap.dedent("""\
                from solution import count_negative_links

                def test_count_negative_links():
                    assert count_negative_links([("a", "b", -2), ("b", "c", 5)]) == 1
            """),
            "eval_v1_fn": "evaluate_mesh_queries",
            "eval_v1_prompt": (
                "Using the `vortex_graph` repository, write `evaluate_mesh_queries(links, down_edges, queries)` where "
                "`links` is `(u, v, ms)`, `down_edges` is `(u, v)`, and `queries` is `(src, dst)`. Add valid links "
                "(counting negative rejections), mark down edges, evaluate each query, and return "
                "`{'latencies': [int_or_None], 'invalid_links': int, 'unreachable': int}`."
            ),
            "eval_v1_gold": textwrap.dedent("""\
                from vortex_graph.errors import NegativeWeightError, UnreachableNodeError
                from vortex_graph.links import MeshLink
                from vortex_graph.mesh import MeshRouter

                def evaluate_mesh_queries(links, down_edges, queries):
                    r = MeshRouter()
                    bad = 0
                    for u, v, ms in links:
                        try:
                            r.add_link(MeshLink(src=u, dst=v, latency_ms=ms))
                        except NegativeWeightError:
                            bad += 1
                    for u, v in down_edges:
                        r.mark_down(u, v)
                    lats = []
                    unreach = 0
                    for s, d in queries:
                        try:
                            lats.append(r.shortest_ms(s, d))
                        except UnreachableNodeError:
                            lats.append(None)
                            unreach += 1
                    return {"latencies": lats, "invalid_links": bad, "unreachable": unreach}
            """),
            "eval_v1_pytest": textwrap.dedent("""\
                from solution import evaluate_mesh_queries

                def test_evaluate_mesh_queries():
                    got = evaluate_mesh_queries(
                        [("a", "b", 5), ("b", "c", 5), ("a", "c", 12), ("c", "d", -1)],
                        [("a", "b")],
                        [("a", "c"), ("a", "d")],
                    )
                    assert got == {"latencies": [12, None], "invalid_links": 1, "unreachable": 1}
            """),
            "eval_v2_fn": "measure_failover_delta",
            "eval_v2_prompt": (
                "Using the `vortex_graph` repository, write `measure_failover_delta(links, primary_edge, src, dst)` "
                "where `links` is `(u, v, ms)` and `primary_edge` is `(u, v)`. Compute shortest latency before and "
                "after marking `primary_edge` down. Return `{'before': int, 'after': int_or_None, 'delta': int_or_None, "
                "'survived': bool}` (if unreachable even before failover, return `{'before': None, 'after': None, 'delta': None, 'survived': False}`)."
            ),
            "eval_v2_gold": textwrap.dedent("""\
                from vortex_graph.errors import NegativeWeightError, UnreachableNodeError
                from vortex_graph.links import MeshLink
                from vortex_graph.mesh import MeshRouter

                def measure_failover_delta(links, primary_edge, src, dst):
                    r = MeshRouter()
                    for u, v, ms in links:
                        try:
                            r.add_link(MeshLink(src=u, dst=v, latency_ms=ms))
                        except NegativeWeightError:
                            continue
                    try:
                        before = r.shortest_ms(src, dst)
                    except UnreachableNodeError:
                        return {"before": None, "after": None, "delta": None, "survived": False}
                    r.mark_down(primary_edge[0], primary_edge[1])
                    try:
                        after = r.shortest_ms(src, dst)
                        return {"before": before, "after": after, "delta": after - before, "survived": True}
                    except UnreachableNodeError:
                        return {"before": before, "after": None, "delta": None, "survived": False}
            """),
            "eval_v2_pytest": textwrap.dedent("""\
                from solution import measure_failover_delta

                def test_measure_failover_delta():
                    assert measure_failover_delta([("a", "b", 5), ("a", "c", 8), ("c", "b", 4)], ("a", "b"), "a", "b") == {"before": 5, "after": 12, "delta": 7, "survived": True}
                    assert measure_failover_delta([("a", "b", 5)], ("a", "b"), "a", "b") == {"before": 5, "after": None, "delta": None, "survived": False}
            """),
            "required_imports_v1": [("vortex_graph.errors", "NegativeWeightError"), ("vortex_graph.errors", "UnreachableNodeError"), ("vortex_graph.links", "MeshLink"), ("vortex_graph.mesh", "MeshRouter")],
            "required_symbols_v1": ["NegativeWeightError", "UnreachableNodeError", "MeshLink", "MeshRouter", "add_link", "shortest_ms"],
            "required_imports_v2": [("vortex_graph.errors", "NegativeWeightError"), ("vortex_graph.errors", "UnreachableNodeError"), ("vortex_graph.links", "MeshLink"), ("vortex_graph.mesh", "MeshRouter")],
            "required_symbols_v2": ["NegativeWeightError", "UnreachableNodeError", "MeshLink", "MeshRouter", "mark_down", "shortest_ms"],
            "forbidden_leak_tokens_v1": ["MeshRouter", "MeshLink", "NegativeWeightError", "UnreachableNodeError", "mark_down", "shortest_ms"],
            "forbidden_leak_tokens_v2": ["MeshRouter", "MeshLink", "NegativeWeightError", "UnreachableNodeError", "mark_down", "shortest_ms"],
        },
        # ===================================================================
        # Repo 21 (index 20, v2_migration): caldera_jobs (Dead-Letter Queue Broker)
        # ===================================================================
        {
            "id": "caldera_jobs",
            "title": "Caldera Retryable Dead-Letter Queue Broker",
            "domain": "message_broker",
            "phase2_role": "v2_migration",
            "files": {
                "caldera_jobs/__init__.py": textwrap.dedent("""\
                    from .exceptions import UnknownMessageError, DuplicateMessageError
                    from .messages import QueueMessage
                    from .broker import RetryBroker
                    __all__ = ["UnknownMessageError", "DuplicateMessageError", "QueueMessage", "RetryBroker"]
                """),
                "caldera_jobs/exceptions.py": textwrap.dedent("""\
                    class UnknownMessageError(Exception):
                        def __init__(self, msg_id: str):
                            super().__init__(f"Unknown message {msg_id}")
                            self.msg_id = msg_id

                    class DuplicateMessageError(Exception):
                        def __init__(self, msg_id: str):
                            super().__init__(f"Duplicate message {msg_id}")
                            self.msg_id = msg_id
                """),
                "caldera_jobs/messages.py": textwrap.dedent("""\
                    from dataclasses import dataclass

                    @dataclass(frozen=True)
                    class QueueMessage:
                        msg_id: str
                        body: str
                """),
                "caldera_jobs/broker.py": textwrap.dedent("""\
                    from .exceptions import UnknownMessageError, DuplicateMessageError
                    from .messages import QueueMessage

                    class RetryBroker:
                        def __init__(self, max_retries: int = 2):
                            self.max_retries = int(max_retries)
                            self._active: dict[str, int] = {}
                            self._dead: list[str] = []
                            self._done: list[str] = []

                        def publish(self, msg: QueueMessage) -> None:
                            if msg.msg_id in self._active:
                                raise DuplicateMessageError(msg.msg_id)
                            self._active[msg.msg_id] = 0

                        def ack(self, msg_id: str) -> None:
                            if msg_id not in self._active:
                                raise UnknownMessageError(msg_id)
                            del self._active[msg_id]
                            self._done.append(msg_id)

                        def nack(self, msg_id: str) -> bool:
                            if msg_id not in self._active:
                                raise UnknownMessageError(msg_id)
                            self._active[msg_id] += 1
                            if self._active[msg_id] >= self.max_retries:
                                del self._active[msg_id]
                                self._dead.append(msg_id)
                                return True
                            return False

                        def dead_letters(self) -> list[str]:
                            return list(self._dead)
                """),
            },
            "atomic_views": [(
                "Give the exact Python submodule imports (`from caldera_jobs.<submodule> import ...`) "
                "and class/method signatures for the `caldera_jobs` repository.",
                "```python\n"
                "from caldera_jobs.exceptions import UnknownMessageError, DuplicateMessageError\n"
                "from caldera_jobs.messages import QueueMessage\n"
                "from caldera_jobs.broker import RetryBroker\n"
                "# UnknownMessageError(msg_id: str)\n"
                "# DuplicateMessageError(msg_id: str)\n"
                "# QueueMessage(msg_id: str, body: str)\n"
                "# RetryBroker(max_retries: int = 2)\n"
                "#   .publish(msg: QueueMessage) -> None\n"
                "#   .ack(msg_id: str) -> None\n"
                "#   .nack(msg_id: str) -> bool\n"
                "#   .dead_letters() -> list[str]\n"
                "```",
            )],
            "train_prompt": (
                "Using the `caldera_jobs` repository, write `publish_unique(max_retries, items)` where `items` is "
                "`(msg_id, body)`. Publish skipping duplicates and return count of accepted messages."
            ),
            "train_gold": textwrap.dedent("""\
                from caldera_jobs.exceptions import DuplicateMessageError
                from caldera_jobs.messages import QueueMessage
                from caldera_jobs.broker import RetryBroker

                def publish_unique(max_retries, items):
                    b = RetryBroker(max_retries=max_retries)
                    ok = 0
                    for mid, body in items:
                        try:
                            b.publish(QueueMessage(msg_id=mid, body=body))
                            ok += 1
                        except DuplicateMessageError:
                            continue
                    return ok
            """),
            "train_pytest": textwrap.dedent("""\
                from solution import publish_unique

                def test_publish_unique():
                    assert publish_unique(2, [("m1", "a"), ("m1", "b"), ("m2", "c")]) == 2
            """),
            "train2_prompt": (
                "Using the `caldera_jobs` repository, write `collect_dead_letters(max_retries, items, nacks)` "
                "publishing `items`, applying `nacks` (list of `msg_id`) ignoring unknown messages, and returning dead letters."
            ),
            "train2_gold": textwrap.dedent("""\
                from caldera_jobs.exceptions import UnknownMessageError
                from caldera_jobs.messages import QueueMessage
                from caldera_jobs.broker import RetryBroker

                def collect_dead_letters(max_retries, items, nacks):
                    b = RetryBroker(max_retries=max_retries)
                    for mid, body in items:
                        b.publish(QueueMessage(msg_id=mid, body=body))
                    for mid in nacks:
                        try:
                            b.nack(mid)
                        except UnknownMessageError:
                            continue
                    return b.dead_letters()
            """),
            "train2_pytest": textwrap.dedent("""\
                from solution import collect_dead_letters

                def test_collect_dead_letters():
                    assert collect_dead_letters(2, [("m1", "x")], ["m1", "m1", "ghost"]) == ["m1"]
            """),
            "eval_v1_fn": "process_broker_events",
            "eval_v1_prompt": (
                "Using the `caldera_jobs` repository, write `process_broker_events(max_retries, events)` where "
                "`events` is `('pub', id, body)`, `('ack', id)`, or `('nack', id)`. Return "
                "`{'dead': [ids], 'acked': int, 'dup_err': int, 'unknown_err': int}`."
            ),
            "eval_v1_gold": textwrap.dedent("""\
                from caldera_jobs.exceptions import UnknownMessageError, DuplicateMessageError
                from caldera_jobs.messages import QueueMessage
                from caldera_jobs.broker import RetryBroker

                def process_broker_events(max_retries, events):
                    b = RetryBroker(max_retries=max_retries)
                    acked = 0
                    dup = 0
                    unk = 0
                    for ev in events:
                        kind = ev[0]
                        if kind == "pub":
                            try:
                                b.publish(QueueMessage(msg_id=ev[1], body=ev[2]))
                            except DuplicateMessageError:
                                dup += 1
                        elif kind == "ack":
                            try:
                                b.ack(ev[1])
                                acked += 1
                            except UnknownMessageError:
                                unk += 1
                        else:
                            try:
                                b.nack(ev[1])
                            except UnknownMessageError:
                                unk += 1
                    return {"dead": b.dead_letters(), "acked": acked, "dup_err": dup, "unknown_err": unk}
            """),
            "eval_v1_pytest": textwrap.dedent("""\
                from solution import process_broker_events

                def test_process_broker_events():
                    got = process_broker_events(2, [("pub", "m1", "a"), ("pub", "m1", "b"), ("pub", "m2", "c"), ("ack", "m2"), ("nack", "m1"), ("nack", "m1"), ("ack", "ghost")])
                    assert got == {"dead": ["m1"], "acked": 1, "dup_err": 1, "unknown_err": 1}
            """),
            "required_imports_v1": [("caldera_jobs.exceptions", "UnknownMessageError"), ("caldera_jobs.exceptions", "DuplicateMessageError"), ("caldera_jobs.messages", "QueueMessage"), ("caldera_jobs.broker", "RetryBroker")],
            "required_symbols_v1": ["UnknownMessageError", "DuplicateMessageError", "QueueMessage", "RetryBroker", "publish", "ack", "nack", "dead_letters"],
            "forbidden_leak_tokens_v1": ["RetryBroker", "QueueMessage", "UnknownMessageError", "DuplicateMessageError", "dead_letters"],
            # Breaking v2 migration
            "v2_files": {
                "caldera_jobs/__init__.py": textwrap.dedent("""\
                    from .exceptions import MessageNotFoundException, EnvelopeCollisionException
                    from .notices import JobEnvelope, FailureNotice
                    from .router import DeadLetterRouter
                    __all__ = ["MessageNotFoundException", "EnvelopeCollisionException", "JobEnvelope", "FailureNotice", "DeadLetterRouter"]
                """),
                "caldera_jobs/exceptions.py": textwrap.dedent("""\
                    class MessageNotFoundException(Exception):
                        def __init__(self, envelope_id: str):
                            super().__init__(f"Not found {envelope_id}")
                            self.envelope_id = envelope_id

                    class EnvelopeCollisionException(Exception):
                        def __init__(self, envelope_id: str):
                            super().__init__(f"Collision {envelope_id}")
                            self.envelope_id = envelope_id
                """),
                "caldera_jobs/notices.py": textwrap.dedent("""\
                    from dataclasses import dataclass

                    @dataclass(frozen=True)
                    class JobEnvelope:
                        envelope_id: str
                        payload: str

                    @dataclass(frozen=True)
                    class FailureNotice:
                        envelope_id: str
                        error_code: str
                """),
                "caldera_jobs/router.py": textwrap.dedent("""\
                    from .exceptions import MessageNotFoundException, EnvelopeCollisionException
                    from .notices import JobEnvelope, FailureNotice

                    class DeadLetterRouter:
                        def __init__(self, retry_limit: int = 2):
                            self.retry_limit = int(retry_limit)
                            self._inflight: dict[str, int] = {}
                            self._dlq: list[tuple[str, str]] = []

                        def submit_envelope(self, env: JobEnvelope) -> None:
                            if env.envelope_id in self._inflight:
                                raise EnvelopeCollisionException(env.envelope_id)
                            self._inflight[env.envelope_id] = 0

                        def mark_completed(self, envelope_id: str) -> None:
                            if envelope_id not in self._inflight:
                                raise MessageNotFoundException(envelope_id)
                            del self._inflight[envelope_id]

                        def report_failure(self, notice: FailureNotice) -> bool:
                            if notice.envelope_id not in self._inflight:
                                raise MessageNotFoundException(notice.envelope_id)
                            self._inflight[notice.envelope_id] += 1
                            if self._inflight[notice.envelope_id] >= self.retry_limit:
                                del self._inflight[notice.envelope_id]
                                self._dlq.append((notice.envelope_id, notice.error_code))
                                return True
                            return False

                        def drain_dead_letters(self) -> list[tuple[str, str]]:
                            out = list(self._dlq)
                            self._dlq.clear()
                            return out
                """),
            },
            "v2_atomic_views": [(
                "Give the exact Python submodule imports (`from caldera_jobs.<submodule> import ...`) "
                "and class/method signatures for the migrated v2 `caldera_jobs` repository.",
                "```python\n"
                "from caldera_jobs.exceptions import MessageNotFoundException, EnvelopeCollisionException\n"
                "from caldera_jobs.notices import JobEnvelope, FailureNotice\n"
                "from caldera_jobs.router import DeadLetterRouter\n"
                "# MessageNotFoundException(envelope_id: str)\n"
                "# EnvelopeCollisionException(envelope_id: str)\n"
                "# JobEnvelope(envelope_id: str, payload: str)\n"
                "# FailureNotice(envelope_id: str, error_code: str)\n"
                "# DeadLetterRouter(retry_limit: int = 2)\n"
                "#   .submit_envelope(env: JobEnvelope) -> None\n"
                "#   .mark_completed(envelope_id: str) -> None\n"
                "#   .report_failure(notice: FailureNotice) -> bool\n"
                "#   .drain_dead_letters() -> list[tuple[str, str]]\n"
                "```",
            )],
            "v2_train_prompt": (
                "Using the migrated v2 `caldera_jobs` repository, write `submit_v2_envelopes(limit, pairs)` where "
                "`pairs` is `(eid, payload)`. Submit skipping collisions and return accepted count."
            ),
            "v2_train_gold": textwrap.dedent("""\
                from caldera_jobs.exceptions import EnvelopeCollisionException
                from caldera_jobs.notices import JobEnvelope
                from caldera_jobs.router import DeadLetterRouter

                def submit_v2_envelopes(limit, pairs):
                    rt = DeadLetterRouter(retry_limit=limit)
                    ok = 0
                    for eid, pl in pairs:
                        try:
                            rt.submit_envelope(JobEnvelope(envelope_id=eid, payload=pl))
                            ok += 1
                        except EnvelopeCollisionException:
                            continue
                    return ok
            """),
            "v2_train_pytest": textwrap.dedent("""\
                from solution import submit_v2_envelopes

                def test_submit_v2_envelopes():
                    assert submit_v2_envelopes(2, [("e1", "a"), ("e1", "b"), ("e2", "c")]) == 2
            """),
            "v2_train2_prompt": (
                "Using the migrated v2 `caldera_jobs` repository, write `drain_v2_failures(limit, envs, notices)` "
                "where `notices` is `(eid, code)`. Return drained dead-letter pairs."
            ),
            "v2_train2_gold": textwrap.dedent("""\
                from caldera_jobs.exceptions import MessageNotFoundException
                from caldera_jobs.notices import JobEnvelope, FailureNotice
                from caldera_jobs.router import DeadLetterRouter

                def drain_v2_failures(limit, envs, notices):
                    rt = DeadLetterRouter(retry_limit=limit)
                    for eid, pl in envs:
                        rt.submit_envelope(JobEnvelope(envelope_id=eid, payload=pl))
                    for eid, code in notices:
                        try:
                            rt.report_failure(FailureNotice(envelope_id=eid, error_code=code))
                        except MessageNotFoundException:
                            continue
                    return rt.drain_dead_letters()
            """),
            "v2_train2_pytest": textwrap.dedent("""\
                from solution import drain_v2_failures

                def test_drain_v2_failures():
                    assert drain_v2_failures(2, [("e1", "x")], [("e1", "E1"), ("e1", "E2")]) == [("e1", "E2")]
            """),
            "eval_v2_fn": "run_v2_dlq_pipeline",
            "eval_v2_prompt": (
                "Using the migrated v2 `caldera_jobs` repository, write `run_v2_dlq_pipeline(limit, ops)` where `ops` "
                "is `('submit', eid, payload)`, `('done', eid)`, or `('fail', eid, code)`. Return "
                "`{'dlq': [(eid, code)], 'completed': int, 'collisions': int, 'not_found': int}`."
            ),
            "eval_v2_gold": textwrap.dedent("""\
                from caldera_jobs.exceptions import MessageNotFoundException, EnvelopeCollisionException
                from caldera_jobs.notices import JobEnvelope, FailureNotice
                from caldera_jobs.router import DeadLetterRouter

                def run_v2_dlq_pipeline(limit, ops):
                    rt = DeadLetterRouter(retry_limit=limit)
                    done = 0
                    coll = 0
                    nf = 0
                    for op in ops:
                        if op[0] == "submit":
                            try:
                                rt.submit_envelope(JobEnvelope(envelope_id=op[1], payload=op[2]))
                            except EnvelopeCollisionException:
                                coll += 1
                        elif op[0] == "done":
                            try:
                                rt.mark_completed(op[1])
                                done += 1
                            except MessageNotFoundException:
                                nf += 1
                        else:
                            try:
                                rt.report_failure(FailureNotice(envelope_id=op[1], error_code=op[2]))
                            except MessageNotFoundException:
                                nf += 1
                    return {"dlq": rt.drain_dead_letters(), "completed": done, "collisions": coll, "not_found": nf}
            """),
            "eval_v2_pytest": textwrap.dedent("""\
                from solution import run_v2_dlq_pipeline

                def test_run_v2_dlq_pipeline():
                    got = run_v2_dlq_pipeline(2, [("submit", "e1", "p"), ("submit", "e1", "q"), ("submit", "e2", "r"), ("done", "e2"), ("fail", "e1", "T1"), ("fail", "e1", "T2"), ("done", "z")])
                    assert got == {"dlq": [("e1", "T2")], "completed": 1, "collisions": 1, "not_found": 1}
            """),
            "stale_v1_symbols": ["RetryBroker", "QueueMessage", "UnknownMessageError", "DuplicateMessageError", "dead_letters"],
            "required_imports_v2": [("caldera_jobs.exceptions", "MessageNotFoundException"), ("caldera_jobs.exceptions", "EnvelopeCollisionException"), ("caldera_jobs.notices", "JobEnvelope"), ("caldera_jobs.notices", "FailureNotice"), ("caldera_jobs.router", "DeadLetterRouter")],
            "required_symbols_v2": ["MessageNotFoundException", "EnvelopeCollisionException", "JobEnvelope", "FailureNotice", "DeadLetterRouter", "report_failure", "drain_dead_letters"],
            "forbidden_leak_tokens_v2": ["DeadLetterRouter", "JobEnvelope", "FailureNotice", "MessageNotFoundException", "EnvelopeCollisionException", "report_failure", "drain_dead_letters"],
        },
        # ===================================================================
        # Repo 22 (index 21, v1_sibling_unseen): orion_budget (Hierarchical Budget Allocator)
        # ===================================================================
        {
            "id": "orion_budget",
            "title": "Orion Hierarchical Department Grant Allocator",
            "domain": "budget_hierarchy",
            "phase2_role": "v1_sibling_unseen",
            "files": {
                "orion_budget/__init__.py": textwrap.dedent("""\
                    from .violations import CapExceededViolation, FrozenCenterViolation
                    from .grants import CostCenter
                    from .allocator import GrantAllocator
                    __all__ = ["CapExceededViolation", "FrozenCenterViolation", "CostCenter", "GrantAllocator"]
                """),
                "orion_budget/violations.py": textwrap.dedent("""\
                    class CapExceededViolation(Exception):
                        def __init__(self, center_id: str, over_by: int):
                            super().__init__(f"Cap exceeded on {center_id}: {over_by}")
                            self.center_id = center_id
                            self.over_by = over_by

                    class FrozenCenterViolation(Exception):
                        def __init__(self, center_id: str):
                            super().__init__(f"Frozen center {center_id}")
                            self.center_id = center_id
                """),
                "orion_budget/grants.py": textwrap.dedent("""\
                    from dataclasses import dataclass

                    @dataclass(frozen=True)
                    class CostCenter:
                        center_id: str
                        cap_units: int
                        parent_id: str = ""
                """),
                "orion_budget/allocator.py": textwrap.dedent("""\
                    from .violations import CapExceededViolation, FrozenCenterViolation
                    from .grants import CostCenter

                    class GrantAllocator:
                        def __init__(self):
                            self._centers: dict[str, CostCenter] = {}
                            self._used: dict[str, int] = {}
                            self._frozen: set[str] = set()

                        def add_center(self, center: CostCenter) -> None:
                            self._centers[center.center_id] = center
                            self._used[center.center_id] = 0

                        def freeze_center(self, center_id: str) -> None:
                            self._frozen.add(center_id)

                        def _chain(self, cid: str) -> list[str]:
                            chain = []
                            cur = cid
                            while cur:
                                chain.append(cur)
                                cur = self._centers[cur].parent_id
                            return chain

                        def allocate(self, center_id: str, units: int) -> int:
                            chain = self._chain(center_id)
                            for c in chain:
                                if c in self._frozen:
                                    raise FrozenCenterViolation(c)
                            for c in chain:
                                cap = self._centers[c].cap_units
                                if self._used[c] + units > cap:
                                    raise CapExceededViolation(c, (self._used[c] + units) - cap)
                            for c in chain:
                                self._used[c] += int(units)
                            return self._centers[center_id].cap_units - self._used[center_id]

                        def headroom(self, center_id: str) -> int:
                            return self._centers[center_id].cap_units - self._used[center_id]
                """),
            },
            "atomic_views": [(
                "Give the exact Python submodule imports (`from orion_budget.<submodule> import ...`) "
                "and class/method signatures for the `orion_budget` repository.",
                "```python\n"
                "from orion_budget.violations import CapExceededViolation, FrozenCenterViolation\n"
                "from orion_budget.grants import CostCenter\n"
                "from orion_budget.allocator import GrantAllocator\n"
                "# CapExceededViolation(center_id: str, over_by: int)  # attribute .center_id attribute .over_by\n"
                "# FrozenCenterViolation(center_id: str)\n"
                "# CostCenter(center_id: str, cap_units: int, parent_id: str = '')\n"
                "# GrantAllocator()\n"
                "#   .add_center(center: CostCenter) -> None\n"
                "#   .freeze_center(center_id: str) -> None\n"
                "#   .allocate(center_id: str, units: int) -> int\n"
                "#   .headroom(center_id: str) -> int\n"
                "```",
            )],
            "train_prompt": (
                "Using the `orion_budget` repository, write `apply_grants(centers, reqs)` where `centers` is "
                "`(cid, cap, parent)` and `reqs` is `(cid, units)`. Allocate skipping cap violations and return total granted."
            ),
            "train_gold": textwrap.dedent("""\
                from orion_budget.violations import CapExceededViolation
                from orion_budget.grants import CostCenter
                from orion_budget.allocator import GrantAllocator

                def apply_grants(centers, reqs):
                    al = GrantAllocator()
                    for cid, cap, par in centers:
                        al.add_center(CostCenter(center_id=cid, cap_units=cap, parent_id=par))
                    tot = 0
                    for cid, u in reqs:
                        try:
                            al.allocate(cid, u)
                            tot += u
                        except CapExceededViolation:
                            continue
                    return tot
            """),
            "train_pytest": textwrap.dedent("""\
                from solution import apply_grants

                def test_apply_grants():
                    assert apply_grants([("root", 100, ""), ("ml", 60, "root"), ("sec", 60, "root")], [("ml", 50), ("sec", 60), ("sec", 40)]) == 90
            """),
            "train2_prompt": (
                "Using the `orion_budget` repository, write `frozen_parent_blocks(centers, frozen, reqs)` returning "
                "count of frozen-center violations."
            ),
            "train2_gold": textwrap.dedent("""\
                from orion_budget.violations import CapExceededViolation, FrozenCenterViolation
                from orion_budget.grants import CostCenter
                from orion_budget.allocator import GrantAllocator

                def frozen_parent_blocks(centers, frozen, reqs):
                    al = GrantAllocator()
                    for cid, cap, par in centers:
                        al.add_center(CostCenter(center_id=cid, cap_units=cap, parent_id=par))
                    for cid in frozen:
                        al.freeze_center(cid)
                    blocked = 0
                    for cid, u in reqs:
                        try:
                            al.allocate(cid, u)
                        except FrozenCenterViolation:
                            blocked += 1
                        except CapExceededViolation:
                            pass
                    return blocked
            """),
            "train2_pytest": textwrap.dedent("""\
                from solution import frozen_parent_blocks

                def test_frozen_parent_blocks():
                    assert frozen_parent_blocks([("root", 100, ""), ("sub", 50, "root")], ["root"], [("sub", 10)]) == 1
            """),
            "eval_v1_fn": "reconcile_department_spend",
            "eval_v1_prompt": (
                "Using the `orion_budget` repository, write `reconcile_department_spend(centers, frozen_ids, reqs)` "
                "where `centers` is `(cid, cap, parent)` and `reqs` is `(cid, units)`. Return `{'granted_units': int, "
                "'cap_viol_centers': [center_id], 'frozen_blocks': int, 'headrooms': {cid: int}}` where "
                "`cap_viol_centers` records the violating center ID from each cap exception."
            ),
            "eval_v1_gold": textwrap.dedent("""\
                from orion_budget.violations import CapExceededViolation, FrozenCenterViolation
                from orion_budget.grants import CostCenter
                from orion_budget.allocator import GrantAllocator

                def reconcile_department_spend(centers, frozen_ids, reqs):
                    al = GrantAllocator()
                    for cid, cap, par in centers:
                        al.add_center(CostCenter(center_id=cid, cap_units=cap, parent_id=par))
                    for cid in frozen_ids:
                        al.freeze_center(cid)
                    granted = 0
                    cap_v = []
                    frz = 0
                    for cid, u in reqs:
                        try:
                            al.allocate(cid, u)
                            granted += u
                        except CapExceededViolation as exc:
                            cap_v.append(exc.center_id)
                        except FrozenCenterViolation:
                            frz += 1
                    heads = {cid: al.headroom(cid) for cid, _, _ in centers}
                    return {"granted_units": granted, "cap_viol_centers": cap_v, "frozen_blocks": frz, "headrooms": heads}
            """),
            "eval_v1_pytest": textwrap.dedent("""\
                from solution import reconcile_department_spend

                def test_reconcile_department_spend():
                    got = reconcile_department_spend(
                        [("root", 100, ""), ("eng", 80, "root"), ("ops", 50, "root"), ("lab", 40, "root")],
                        ["lab"],
                        [("eng", 70), ("ops", 40), ("lab", 10), ("ops", 20)],
                    )
                    assert got == {"granted_units": 90, "cap_viol_centers": ["root"], "frozen_blocks": 1, "headrooms": {"root": 10, "eng": 10, "ops": 30, "lab": 40}}
            """),
            "eval_v2_fn": "report_active_leaf_capacity",
            "eval_v2_prompt": (
                "Using the `orion_budget` repository, write `report_active_leaf_capacity(centers, frozen_ids, reqs)` "
                "where `centers` is `(cid, cap, parent)` and `reqs` is `(cid, units)`. Apply `reqs` skipping cap and "
                "frozen violations, then return `{cid: remaining_units}` ONLY for leaf centers (centers that are NOT any "
                "other center's parent) and NOT in `frozen_ids`."
            ),
            "eval_v2_gold": textwrap.dedent("""\
                from orion_budget.violations import CapExceededViolation, FrozenCenterViolation
                from orion_budget.grants import CostCenter
                from orion_budget.allocator import GrantAllocator

                def report_active_leaf_capacity(centers, frozen_ids, reqs):
                    al = GrantAllocator()
                    parents = set()
                    for cid, cap, par in centers:
                        al.add_center(CostCenter(center_id=cid, cap_units=cap, parent_id=par))
                        if par:
                            parents.add(par)
                    frozen_set = set(frozen_ids)
                    for cid in frozen_set:
                        al.freeze_center(cid)
                    for cid, u in reqs:
                        try:
                            al.allocate(cid, u)
                        except (CapExceededViolation, FrozenCenterViolation):
                            continue
                    return {cid: al.headroom(cid) for cid, _, _ in centers if cid not in parents and cid not in frozen_set}
            """),
            "eval_v2_pytest": textwrap.dedent("""\
                from solution import report_active_leaf_capacity

                def test_report_active_leaf_capacity():
                    got = report_active_leaf_capacity(
                        [("root", 100, ""), ("a", 60, "root"), ("b", 50, "root")],
                        ["b"],
                        [("a", 25), ("b", 10)],
                    )
                    assert got == {"a": 35}
            """),
            "required_imports_v1": [("orion_budget.violations", "CapExceededViolation"), ("orion_budget.violations", "FrozenCenterViolation"), ("orion_budget.grants", "CostCenter"), ("orion_budget.allocator", "GrantAllocator")],
            "required_symbols_v1": ["CapExceededViolation", "FrozenCenterViolation", "CostCenter", "GrantAllocator", "allocate", "headroom"],
            "required_imports_v2": [("orion_budget.violations", "CapExceededViolation"), ("orion_budget.violations", "FrozenCenterViolation"), ("orion_budget.grants", "CostCenter"), ("orion_budget.allocator", "GrantAllocator")],
            "required_symbols_v2": ["CapExceededViolation", "FrozenCenterViolation", "CostCenter", "GrantAllocator", "allocate", "headroom"],
            "forbidden_leak_tokens_v1": ["GrantAllocator", "CostCenter", "CapExceededViolation", "FrozenCenterViolation", "headroom"],
            "forbidden_leak_tokens_v2": ["GrantAllocator", "CostCenter", "CapExceededViolation", "FrozenCenterViolation", "headroom"],
        },
        # ===================================================================
        # Repo 23 (index 22, v2_migration): nimbus_dns (Split-Horizon Zone DNS Registry)
        # ===================================================================
        {
            "id": "nimbus_dns",
            "title": "Nimbus Split-Horizon Zone DNS Registry",
            "domain": "dns_registry",
            "phase2_role": "v2_migration",
            "files": {
                "nimbus_dns/__init__.py": textwrap.dedent("""\
                    from .errors import RecordConflictError, CnameLoopError
                    from .records import DnsEntry
                    from .registry import ZoneRegistry
                    __all__ = ["RecordConflictError", "CnameLoopError", "DnsEntry", "ZoneRegistry"]
                """),
                "nimbus_dns/errors.py": textwrap.dedent("""\
                    class RecordConflictError(Exception):
                        def __init__(self, host: str):
                            super().__init__(f"Conflict on {host}")
                            self.host = host

                    class CnameLoopError(Exception):
                        def __init__(self, host: str):
                            super().__init__(f"Loop on {host}")
                            self.host = host
                """),
                "nimbus_dns/records.py": textwrap.dedent("""\
                    from dataclasses import dataclass

                    @dataclass(frozen=True)
                    class DnsEntry:
                        host: str
                        rtype: str
                        target: str
                """),
                "nimbus_dns/registry.py": textwrap.dedent("""\
                    from .errors import RecordConflictError, CnameLoopError
                    from .records import DnsEntry

                    class ZoneRegistry:
                        def __init__(self):
                            self._entries: dict[str, DnsEntry] = {}

                        def add_entry(self, entry: DnsEntry) -> None:
                            cur = self._entries.get(entry.host)
                            if cur is not None and cur.rtype != entry.rtype:
                                raise RecordConflictError(entry.host)
                            self._entries[entry.host] = entry

                        def lookup(self, host: str) -> str:
                            seen: set[str] = set()
                            cur = host
                            while cur in self._entries:
                                if cur in seen:
                                    raise CnameLoopError(cur)
                                seen.add(cur)
                                ent = self._entries[cur]
                                if ent.rtype == "A":
                                    return ent.target
                                cur = ent.target
                            return ""
                """),
            },
            "atomic_views": [(
                "Give the exact Python submodule imports (`from nimbus_dns.<submodule> import ...`) "
                "and class/method signatures for the `nimbus_dns` repository.",
                "```python\n"
                "from nimbus_dns.errors import RecordConflictError, CnameLoopError\n"
                "from nimbus_dns.records import DnsEntry\n"
                "from nimbus_dns.registry import ZoneRegistry\n"
                "# RecordConflictError(host: str)  # attribute .host\n"
                "# CnameLoopError(host: str)\n"
                "# DnsEntry(host: str, rtype: str, target: str)\n"
                "# ZoneRegistry()\n"
                "#   .add_entry(entry: DnsEntry) -> None\n"
                "#   .lookup(host: str) -> str\n"
                "```",
            )],
            "train_prompt": (
                "Using the `nimbus_dns` repository, write `resolve_hosts(entries, hosts)` where `entries` is "
                "`(host, rtype, target)`. Add entries ignoring conflicts and return `{host: ip_or_loop}` using `'LOOP'` on loop error."
            ),
            "train_gold": textwrap.dedent("""\
                from nimbus_dns.errors import RecordConflictError, CnameLoopError
                from nimbus_dns.records import DnsEntry
                from nimbus_dns.registry import ZoneRegistry

                def resolve_hosts(entries, hosts):
                    reg = ZoneRegistry()
                    for h, rt, tgt in entries:
                        try:
                            reg.add_entry(DnsEntry(host=h, rtype=rt, target=tgt))
                        except RecordConflictError:
                            continue
                    out = {}
                    for h in hosts:
                        try:
                            out[h] = reg.lookup(h)
                        except CnameLoopError:
                            out[h] = "LOOP"
                    return out
            """),
            "train_pytest": textwrap.dedent("""\
                from solution import resolve_hosts

                def test_resolve_hosts():
                    assert resolve_hosts([("www", "CNAME", "app"), ("app", "A", "192.0.2.1")], ["www"]) == {"www": "192.0.2.1"}
            """),
            "train2_prompt": (
                "Using the `nimbus_dns` repository, write `count_zone_conflicts(entries)` adding `(host, rtype, target)` "
                "entries and returning the number of record conflicts."
            ),
            "train2_gold": textwrap.dedent("""\
                from nimbus_dns.errors import RecordConflictError
                from nimbus_dns.records import DnsEntry
                from nimbus_dns.registry import ZoneRegistry

                def count_zone_conflicts(entries):
                    reg = ZoneRegistry()
                    cnt = 0
                    for h, rt, tgt in entries:
                        try:
                            reg.add_entry(DnsEntry(host=h, rtype=rt, target=tgt))
                        except RecordConflictError:
                            cnt += 1
                    return cnt
            """),
            "train2_pytest": textwrap.dedent("""\
                from solution import count_zone_conflicts

                def test_count_zone_conflicts():
                    assert count_zone_conflicts([("a", "A", "1.1.1.1"), ("a", "CNAME", "b")]) == 1
            """),
            "eval_v1_fn": "audit_dns_zone",
            "eval_v1_prompt": (
                "Using the `nimbus_dns` repository, write `audit_dns_zone(entries, queries)` where `entries` is "
                "`(host, rtype, target)`. Add all entries collecting conflicting hosts, then resolve `queries` "
                "separating resolved IPs (`non-empty`), unresolved hosts (`''`), and loop errors. Return "
                "`{'resolved': {host: ip}, 'conflicts': [hosts], 'loops': [hosts], 'unresolved': [hosts]}`."
            ),
            "eval_v1_gold": textwrap.dedent("""\
                from nimbus_dns.errors import RecordConflictError, CnameLoopError
                from nimbus_dns.records import DnsEntry
                from nimbus_dns.registry import ZoneRegistry

                def audit_dns_zone(entries, queries):
                    reg = ZoneRegistry()
                    conflicts = []
                    for h, rt, tgt in entries:
                        try:
                            reg.add_entry(DnsEntry(host=h, rtype=rt, target=tgt))
                        except RecordConflictError as exc:
                            conflicts.append(exc.host)
                    resolved = {}
                    loops = []
                    unres = []
                    for q in queries:
                        try:
                            ans = reg.lookup(q)
                            if ans:
                                resolved[q] = ans
                            else:
                                unres.append(q)
                        except CnameLoopError:
                            loops.append(q)
                    return {"resolved": resolved, "conflicts": conflicts, "loops": loops, "unresolved": unres}
            """),
            "eval_v1_pytest": textwrap.dedent("""\
                from solution import audit_dns_zone

                def test_audit_dns_zone():
                    got = audit_dns_zone(
                        [("a", "A", "192.0.2.1"), ("a", "CNAME", "b"), ("api", "CNAME", "a"), ("l1", "CNAME", "l2"), ("l2", "CNAME", "l1")],
                        ["api", "l1", "missing"],
                    )
                    assert got == {"resolved": {"api": "192.0.2.1"}, "conflicts": ["a"], "loops": ["l1"], "unresolved": ["missing"]}
            """),
            "required_imports_v1": [("nimbus_dns.errors", "RecordConflictError"), ("nimbus_dns.errors", "CnameLoopError"), ("nimbus_dns.records", "DnsEntry"), ("nimbus_dns.registry", "ZoneRegistry")],
            "required_symbols_v1": ["RecordConflictError", "CnameLoopError", "DnsEntry", "ZoneRegistry", "add_entry", "lookup"],
            "forbidden_leak_tokens_v1": ["ZoneRegistry", "DnsEntry", "RecordConflictError", "CnameLoopError", "add_entry"],
            # Breaking v2 migration
            "v2_files": {
                "nimbus_dns/__init__.py": textwrap.dedent("""\
                    from .errors import ZoneCollisionError, AliasCycleError
                    from .rrset import ZoneRecord, LookupAnswer
                    from .resolver import ZoneResolver
                    __all__ = ["ZoneCollisionError", "AliasCycleError", "ZoneRecord", "LookupAnswer", "ZoneResolver"]
                """),
                "nimbus_dns/errors.py": textwrap.dedent("""\
                    class ZoneCollisionError(Exception):
                        def __init__(self, fqdn: str):
                            super().__init__(f"Collision {fqdn}")
                            self.fqdn = fqdn

                    class AliasCycleError(Exception):
                        def __init__(self, fqdn: str):
                            super().__init__(f"Alias cycle {fqdn}")
                            self.fqdn = fqdn
                """),
                "nimbus_dns/rrset.py": textwrap.dedent("""\
                    from dataclasses import dataclass

                    @dataclass(frozen=True)
                    class ZoneRecord:
                        fqdn: str
                        kind: str
                        rdata: str
                        ttl_sec: int = 60

                    @dataclass(frozen=True)
                    class LookupAnswer:
                        fqdn: str
                        address: str
                        hops: int
                """),
                "nimbus_dns/resolver.py": textwrap.dedent("""\
                    from .errors import ZoneCollisionError, AliasCycleError
                    from .rrset import ZoneRecord, LookupAnswer

                    class ZoneResolver:
                        def __init__(self):
                            self._rrs: dict[str, ZoneRecord] = {}

                        def publish_rr(self, rec: ZoneRecord) -> None:
                            cur = self._rrs.get(rec.fqdn)
                            if cur is not None and cur.kind != rec.kind:
                                raise ZoneCollisionError(rec.fqdn)
                            self._rrs[rec.fqdn] = rec

                        def resolve_host(self, fqdn: str) -> LookupAnswer:
                            seen: set[str] = set()
                            cur = fqdn
                            hops = 0
                            while cur in self._rrs:
                                if cur in seen:
                                    raise AliasCycleError(cur)
                                seen.add(cur)
                                rr = self._rrs[cur]
                                if rr.kind == "A":
                                    return LookupAnswer(fqdn=fqdn, address=rr.rdata, hops=hops)
                                cur = rr.rdata
                                hops += 1
                            return LookupAnswer(fqdn=fqdn, address="", hops=hops)
                """),
            },
            "v2_atomic_views": [(
                "Give the exact Python submodule imports (`from nimbus_dns.<submodule> import ...`) "
                "and class/method signatures for the migrated v2 `nimbus_dns` repository.",
                "```python\n"
                "from nimbus_dns.errors import ZoneCollisionError, AliasCycleError\n"
                "from nimbus_dns.rrset import ZoneRecord, LookupAnswer\n"
                "from nimbus_dns.resolver import ZoneResolver\n"
                "# ZoneCollisionError(fqdn: str)  # attribute .fqdn\n"
                "# AliasCycleError(fqdn: str)\n"
                "# ZoneRecord(fqdn: str, kind: str, rdata: str, ttl_sec: int = 60)\n"
                "# LookupAnswer(fqdn: str, address: str, hops: int)\n"
                "# ZoneResolver()\n"
                "#   .publish_rr(rec: ZoneRecord) -> None\n"
                "#   .resolve_host(fqdn: str) -> LookupAnswer\n"
                "```",
            )],
            "v2_train_prompt": (
                "Using the migrated v2 `nimbus_dns` repository, write `publish_and_resolve_v2(records, fqdn)` where "
                "`records` is `(fqdn, kind, rdata, ttl)`. Publish skipping collisions and return `(address, hops)` "
                "(or `('CYCLE', -1)` on alias cycle)."
            ),
            "v2_train_gold": textwrap.dedent("""\
                from nimbus_dns.errors import ZoneCollisionError, AliasCycleError
                from nimbus_dns.rrset import ZoneRecord
                from nimbus_dns.resolver import ZoneResolver

                def publish_and_resolve_v2(records, fqdn):
                    res = ZoneResolver()
                    for f, k, rd, ttl in records:
                        try:
                            res.publish_rr(ZoneRecord(fqdn=f, kind=k, rdata=rd, ttl_sec=ttl))
                        except ZoneCollisionError:
                            continue
                    try:
                        ans = res.resolve_host(fqdn)
                        return (ans.address, ans.hops)
                    except AliasCycleError:
                        return ("CYCLE", -1)
            """),
            "v2_train_pytest": textwrap.dedent("""\
                from solution import publish_and_resolve_v2

                def test_publish_and_resolve_v2():
                    assert publish_and_resolve_v2([("edge", "CNAME", "core", 30), ("core", "A", "198.51.100.1", 60)], "edge") == ("198.51.100.1", 1)
            """),
            "v2_train2_prompt": (
                "Using the migrated v2 `nimbus_dns` repository, write `count_v2_collisions(records)` returning "
                "number of zone collision errors."
            ),
            "v2_train2_gold": textwrap.dedent("""\
                from nimbus_dns.errors import ZoneCollisionError
                from nimbus_dns.rrset import ZoneRecord
                from nimbus_dns.resolver import ZoneResolver

                def count_v2_collisions(records):
                    res = ZoneResolver()
                    cnt = 0
                    for f, k, rd, ttl in records:
                        try:
                            res.publish_rr(ZoneRecord(fqdn=f, kind=k, rdata=rd, ttl_sec=ttl))
                        except ZoneCollisionError:
                            cnt += 1
                    return cnt
            """),
            "v2_train2_pytest": textwrap.dedent("""\
                from solution import count_v2_collisions

                def test_count_v2_collisions():
                    assert count_v2_collisions([("h", "A", "1.2.3.4", 60), ("h", "CNAME", "x", 60)]) == 1
            """),
            "eval_v2_fn": "inspect_v2_dns_zone",
            "eval_v2_prompt": (
                "Using the migrated v2 `nimbus_dns` repository, write `inspect_v2_dns_zone(records, queries)` where "
                "`records` is `(fqdn, kind, rdata, ttl)`. Publish all records collecting collision FQDNs, then "
                "resolve each query. Return `{'answers': {fqdn: (address, hops)}, 'collisions': [fqdn], "
                "'cycles': [fqdn], 'nxdomain': [fqdn]}` where `answers` includes non-empty addresses and `nxdomain` empty."
            ),
            "eval_v2_gold": textwrap.dedent("""\
                from nimbus_dns.errors import ZoneCollisionError, AliasCycleError
                from nimbus_dns.rrset import ZoneRecord
                from nimbus_dns.resolver import ZoneResolver

                def inspect_v2_dns_zone(records, queries):
                    res = ZoneResolver()
                    colls = []
                    for f, k, rd, ttl in records:
                        try:
                            res.publish_rr(ZoneRecord(fqdn=f, kind=k, rdata=rd, ttl_sec=ttl))
                        except ZoneCollisionError as exc:
                            colls.append(exc.fqdn)
                    answers = {}
                    cycles = []
                    nx = []
                    for q in queries:
                        try:
                            ans = res.resolve_host(q)
                            if ans.address:
                                answers[q] = (ans.address, ans.hops)
                            else:
                                nx.append(q)
                        except AliasCycleError:
                            cycles.append(q)
                    return {"answers": answers, "collisions": colls, "cycles": cycles, "nxdomain": nx}
            """),
            "eval_v2_pytest": textwrap.dedent("""\
                from solution import inspect_v2_dns_zone

                def test_inspect_v2_dns_zone():
                    got = inspect_v2_dns_zone(
                        [("c", "A", "203.0.113.9", 60), ("c", "CNAME", "z", 60), ("b", "CNAME", "c", 30), ("x", "CNAME", "y", 30), ("y", "CNAME", "x", 30)],
                        ["b", "x", "none"],
                    )
                    assert got == {"answers": {"b": ("203.0.113.9", 1)}, "collisions": ["c"], "cycles": ["x"], "nxdomain": ["none"]}
            """),
            "stale_v1_symbols": ["ZoneRegistry", "DnsEntry", "RecordConflictError", "CnameLoopError", "add_entry"],
            "required_imports_v2": [("nimbus_dns.errors", "ZoneCollisionError"), ("nimbus_dns.errors", "AliasCycleError"), ("nimbus_dns.rrset", "ZoneRecord"), ("nimbus_dns.resolver", "ZoneResolver")],
            "required_symbols_v2": ["ZoneCollisionError", "AliasCycleError", "ZoneRecord", "ZoneResolver", "publish_rr", "resolve_host"],
            "forbidden_leak_tokens_v2": ["ZoneResolver", "ZoneRecord", "LookupAnswer", "ZoneCollisionError", "AliasCycleError", "publish_rr", "resolve_host"],
        },
        # ===================================================================
        # Repo 24 (index 23, v1_sibling_unseen): granite_ledger (Provenance Chain-of-Custody)
        # ===================================================================
        {
            "id": "granite_ledger",
            "title": "Granite Supply-Chain Provenance Custody Tracker",
            "domain": "provenance_custody",
            "phase2_role": "v1_sibling_unseen",
            "files": {
                "granite_ledger/__init__.py": textwrap.dedent("""\
                    from .faults import BrokenChainFault, RevokedCustodianFault
                    from .events import HandoffEvent
                    from .tracker import CustodyTracker
                    __all__ = ["BrokenChainFault", "RevokedCustodianFault", "HandoffEvent", "CustodyTracker"]
                """),
                "granite_ledger/faults.py": textwrap.dedent("""\
                    class BrokenChainFault(Exception):
                        def __init__(self, batch_id: str):
                            super().__init__(f"Broken chain on {batch_id}")
                            self.batch_id = batch_id

                    class RevokedCustodianFault(Exception):
                        def __init__(self, custodian: str):
                            super().__init__(f"Revoked custodian {custodian}")
                            self.custodian = custodian
                """),
                "granite_ledger/events.py": textwrap.dedent("""\
                    from dataclasses import dataclass

                    @dataclass(frozen=True)
                    class HandoffEvent:
                        batch_id: str
                        from_holder: str
                        to_holder: str
                """),
                "granite_ledger/tracker.py": textwrap.dedent("""\
                    from .faults import BrokenChainFault, RevokedCustodianFault
                    from .events import HandoffEvent

                    class CustodyTracker:
                        def __init__(self):
                            self._holders: dict[str, str] = {}
                            self._history: dict[str, list[str]] = {}
                            self._revoked: set[str] = set()

                        def mint_batch(self, batch_id: str, origin: str) -> None:
                            self._holders[batch_id] = origin
                            self._history[batch_id] = [origin]

                        def revoke_custodian(self, custodian: str) -> None:
                            self._revoked.add(custodian)

                        def record_handoff(self, ev: HandoffEvent) -> str:
                            if ev.from_holder in self._revoked:
                                raise RevokedCustodianFault(ev.from_holder)
                            if ev.to_holder in self._revoked:
                                raise RevokedCustodianFault(ev.to_holder)
                            cur = self._holders.get(ev.batch_id)
                            if cur is None or cur != ev.from_holder:
                                raise BrokenChainFault(ev.batch_id)
                            self._holders[ev.batch_id] = ev.to_holder
                            self._history[ev.batch_id].append(ev.to_holder)
                            return ev.to_holder

                        def lineage(self, batch_id: str) -> list[str]:
                            return list(self._history.get(batch_id, []))
                """),
            },
            "atomic_views": [(
                "Give the exact Python submodule imports (`from granite_ledger.<submodule> import ...`) "
                "and class/method signatures for the `granite_ledger` repository.",
                "```python\n"
                "from granite_ledger.faults import BrokenChainFault, RevokedCustodianFault\n"
                "from granite_ledger.events import HandoffEvent\n"
                "from granite_ledger.tracker import CustodyTracker\n"
                "# BrokenChainFault(batch_id: str)\n"
                "# RevokedCustodianFault(custodian: str)\n"
                "# HandoffEvent(batch_id: str, from_holder: str, to_holder: str)\n"
                "# CustodyTracker()\n"
                "#   .mint_batch(batch_id: str, origin: str) -> None\n"
                "#   .revoke_custodian(custodian: str) -> None\n"
                "#   .record_handoff(ev: HandoffEvent) -> str\n"
                "#   .lineage(batch_id: str) -> list[str]\n"
                "```",
            )],
            "train_prompt": (
                "Using the `granite_ledger` repository, write `trace_single_batch(batch_id, origin, hops)` where "
                "`hops` is `(from_h, to_h)`. Skip broken-chain errors and return final lineage list."
            ),
            "train_gold": textwrap.dedent("""\
                from granite_ledger.faults import BrokenChainFault
                from granite_ledger.events import HandoffEvent
                from granite_ledger.tracker import CustodyTracker

                def trace_single_batch(batch_id, origin, hops):
                    tr = CustodyTracker()
                    tr.mint_batch(batch_id, origin)
                    for fh, th in hops:
                        try:
                            tr.record_handoff(HandoffEvent(batch_id=batch_id, from_holder=fh, to_holder=th))
                        except BrokenChainFault:
                            continue
                    return tr.lineage(batch_id)
            """),
            "train_pytest": textwrap.dedent("""\
                from solution import trace_single_batch

                def test_trace_single_batch():
                    assert trace_single_batch("B1", "farm", [("wrong", "port"), ("farm", "mill"), ("mill", "port")]) == ["farm", "mill", "port"]
            """),
            "train2_prompt": (
                "Using the `granite_ledger` repository, write `count_revoked_handoffs(mints, revoked, hops)` where "
                "`mints` is `(bid, origin)` and `hops` is `(bid, fh, th)`. Return count of revoked-custodian faults."
            ),
            "train2_gold": textwrap.dedent("""\
                from granite_ledger.faults import BrokenChainFault, RevokedCustodianFault
                from granite_ledger.events import HandoffEvent
                from granite_ledger.tracker import CustodyTracker

                def count_revoked_handoffs(mints, revoked, hops):
                    tr = CustodyTracker()
                    for bid, org in mints:
                        tr.mint_batch(bid, org)
                    for c in revoked:
                        tr.revoke_custodian(c)
                    cnt = 0
                    for bid, fh, th in hops:
                        try:
                            tr.record_handoff(HandoffEvent(batch_id=bid, from_holder=fh, to_holder=th))
                        except RevokedCustodianFault:
                            cnt += 1
                        except BrokenChainFault:
                            pass
                    return cnt
            """),
            "train2_pytest": textwrap.dedent("""\
                from solution import count_revoked_handoffs

                def test_count_revoked_handoffs():
                    assert count_revoked_handoffs([("B1", "a")], ["bad"], [("B1", "a", "bad")]) == 1
            """),
            "eval_v1_fn": "verify_custody_transfers",
            "eval_v1_prompt": (
                "Using the `granite_ledger` repository, write `verify_custody_transfers(mints, revoked, hops)` where "
                "`mints` is `(batch_id, origin)` and `hops` is `(batch_id, from_h, to_h)`. Return "
                "`{'lineages': {batch_id: [holders]}, 'broken_chain': int, 'revoked_blocked': int}`."
            ),
            "eval_v1_gold": textwrap.dedent("""\
                from granite_ledger.faults import BrokenChainFault, RevokedCustodianFault
                from granite_ledger.events import HandoffEvent
                from granite_ledger.tracker import CustodyTracker

                def verify_custody_transfers(mints, revoked, hops):
                    tr = CustodyTracker()
                    for bid, org in mints:
                        tr.mint_batch(bid, org)
                    for c in revoked:
                        tr.revoke_custodian(c)
                    broken = 0
                    rev = 0
                    for bid, fh, th in hops:
                        try:
                            tr.record_handoff(HandoffEvent(batch_id=bid, from_holder=fh, to_holder=th))
                        except BrokenChainFault:
                            broken += 1
                        except RevokedCustodianFault:
                            rev += 1
                    lineages = {bid: tr.lineage(bid) for bid, _ in mints}
                    return {"lineages": lineages, "broken_chain": broken, "revoked_blocked": rev}
            """),
            "eval_v1_pytest": textwrap.dedent("""\
                from solution import verify_custody_transfers

                def test_verify_custody_transfers():
                    got = verify_custody_transfers(
                        [("B1", "src"), ("B2", "src")],
                        ["bad"],
                        [("B1", "src", "hub"), ("B1", "hub", "bad"), ("B2", "fake", "hub"), ("B1", "hub", "end")],
                    )
                    assert got == {"lineages": {"B1": ["src", "hub", "end"], "B2": ["src"]}, "broken_chain": 1, "revoked_blocked": 1}
            """),
            "eval_v2_fn": "classify_batch_custody_health",
            "eval_v2_prompt": (
                "Using the `granite_ledger` repository, write `classify_batch_custody_health(mints, revoked, hops)` "
                "where `mints` is `(batch_id, origin)` and `hops` is `(batch_id, from_h, to_h)`. Replay `hops` "
                "tracking which batch IDs experienced ANY broken-chain or revoked-custodian fault. Return "
                "`{'clean_batches': sorted_ids, 'tainted_batches': sorted_ids, 'final_holders': {batch_id: last_holder}}`."
            ),
            "eval_v2_gold": textwrap.dedent("""\
                from granite_ledger.faults import BrokenChainFault, RevokedCustodianFault
                from granite_ledger.events import HandoffEvent
                from granite_ledger.tracker import CustodyTracker

                def classify_batch_custody_health(mints, revoked, hops):
                    tr = CustodyTracker()
                    for bid, org in mints:
                        tr.mint_batch(bid, org)
                    for c in revoked:
                        tr.revoke_custodian(c)
                    tainted = set()
                    for bid, fh, th in hops:
                        try:
                            tr.record_handoff(HandoffEvent(batch_id=bid, from_holder=fh, to_holder=th))
                        except (BrokenChainFault, RevokedCustodianFault):
                            tainted.add(bid)
                    all_ids = [bid for bid, _ in mints]
                    clean = sorted(b for b in all_ids if b not in tainted)
                    tainted_list = sorted(b for b in all_ids if b in tainted)
                    finals = {b: tr.lineage(b)[-1] for b in all_ids}
                    return {"clean_batches": clean, "tainted_batches": tainted_list, "final_holders": finals}
            """),
            "eval_v2_pytest": textwrap.dedent("""\
                from solution import classify_batch_custody_health

                def test_classify_batch_custody_health():
                    got = classify_batch_custody_health(
                        [("B1", "a"), ("B2", "a")],
                        ["bad"],
                        [("B1", "a", "b"), ("B2", "a", "bad")],
                    )
                    assert got == {"clean_batches": ["B1"], "tainted_batches": ["B2"], "final_holders": {"B1": "b", "B2": "a"}}
            """),
            "required_imports_v1": [("granite_ledger.faults", "BrokenChainFault"), ("granite_ledger.faults", "RevokedCustodianFault"), ("granite_ledger.events", "HandoffEvent"), ("granite_ledger.tracker", "CustodyTracker")],
            "required_symbols_v1": ["BrokenChainFault", "RevokedCustodianFault", "HandoffEvent", "CustodyTracker", "record_handoff", "lineage"],
            "required_imports_v2": [("granite_ledger.faults", "BrokenChainFault"), ("granite_ledger.faults", "RevokedCustodianFault"), ("granite_ledger.events", "HandoffEvent"), ("granite_ledger.tracker", "CustodyTracker")],
            "required_symbols_v2": ["BrokenChainFault", "RevokedCustodianFault", "HandoffEvent", "CustodyTracker", "record_handoff", "lineage"],
            "forbidden_leak_tokens_v1": ["CustodyTracker", "HandoffEvent", "BrokenChainFault", "RevokedCustodianFault", "mint_batch", "record_handoff", "lineage"],
            "forbidden_leak_tokens_v2": ["CustodyTracker", "HandoffEvent", "BrokenChainFault", "RevokedCustodianFault", "mint_batch", "record_handoff", "lineage"],
        },
    ]


REPOS_V4: list[dict[str, Any]] = _build_repos_part1() + _build_repos_part2() + _build_repos_part3()


# ---------------------------------------------------------------------------
# Benchmark Selection & Disjointness / Zero-Leakage Audits
# ---------------------------------------------------------------------------
def select_v4_repos(n_repos: int = 24) -> list[dict[str, Any]]:
    """Select an even-sized subset of REPOS_V4 preserving exact 50/50 v2-migration vs sibling balance."""
    if n_repos < 2 or n_repos > len(REPOS_V4) or (n_repos % 2 != 0):
        raise ValueError(f"--n-repos must be an even integer in [2, {len(REPOS_V4)}], got {n_repos}")
    selected = list(REPOS_V4[:n_repos])
    n_mig = sum(1 for r in selected if r["phase2_role"] == "v2_migration")
    n_sib = sum(1 for r in selected if r["phase2_role"] == "v1_sibling_unseen")
    assert n_mig == n_sib == n_repos // 2
    return selected


def audit_v4_disjointness_and_zero_leak(repos: Sequence[dict[str, Any]] = REPOS_V4) -> dict[str, Any]:
    """
    Programmatically certify:
      1. Strictly unique package IDs, domains, and all 2*N unseen function names.
      2. Zero shared top-level exported symbols across ANY two repositories.
      3. Zero leakage of forbidden internal tokens into unseen prompts or generic Sleep templates.
      4. Breaking v2 migrations genuinely remove all declared stale v1 symbols from v2 source files.
    """
    ids = [r["id"] for r in repos]
    domains = [r["domain"] for r in repos]
    if len(ids) != len(set(ids)):
        raise AssertionError("Duplicate repository package IDs detected")
    if len(domains) != len(set(domains)):
        raise AssertionError("Duplicate repository domains detected")

    eval_fns = []
    symbol_owners: dict[str, str] = {}
    shared_symbols: list[tuple[str, str, str]] = []
    for spec in repos:
        rid = spec["id"]
        eval_fns.extend([spec["eval_v1_fn"], spec["eval_v2_fn"]])
        # Collect exported symbols from __init__.py of v1 (and v2 if migrated)
        for fdict_key in ("files", "v2_files"):
            fdict = spec.get(fdict_key)
            if not fdict:
                continue
            init_src = fdict.get(f"{rid}/__init__.py", "")
            tree = ast.parse(init_src)
            for node in tree.body:
                if isinstance(node, ast.ImportFrom) and node.names:
                    for al in node.names:
                        prev = symbol_owners.get(al.name)
                        if prev is not None and prev != rid:
                            shared_symbols.append((al.name, prev, rid))
                        symbol_owners[al.name] = rid

        # Zero leakage into generic Sleep templates and API paraphrases
        for tmpl in GENERIC_SCHEMA_TEMPLATES + API_PARAPHRASE_QUESTIONS:
            txt = tmpl.format(repo=rid)
            low = txt.lower()
            if rid not in txt:
                raise AssertionError(f"Template missing repo id {rid}")
            for fn in (spec["eval_v1_fn"], spec["eval_v2_fn"]):
                if fn.lower() in low:
                    raise AssertionError(f"Eval fn {fn} leaked into Sleep template")
            for tok_forb in spec["forbidden_leak_tokens_v1"] + spec.get("forbidden_leak_tokens_v2", []):
                if tok_forb.lower() in low:
                    raise AssertionError(f"Forbidden symbol {tok_forb} leaked into Sleep template for {rid}")

        # Zero leakage into frozen unseen prompts (exact token boundary check)
        for p_key, forb_key in (
            ("eval_v1_prompt", "forbidden_leak_tokens_v1"),
            ("eval_v2_prompt", "forbidden_leak_tokens_v2"),
        ):
            ptxt = spec[p_key]
            if rid not in ptxt:
                raise AssertionError(f"Prompt {p_key} missing repo id {rid}")
            for tok_forb in spec[forb_key]:
                if re.search(rf"\b{re.escape(tok_forb)}\b", ptxt):
                    raise AssertionError(f"Forbidden token {tok_forb!r} leaked into {rid}.{p_key}")

        # Verify breaking v2 files really remove every declared stale v1 symbol
        if spec["phase2_role"] == "v2_migration":
            v2_blob = "\n".join(spec["v2_files"].values())
            for stale in spec["stale_v1_symbols"]:
                if re.search(rf"\b{re.escape(stale)}\b", v2_blob):
                    raise AssertionError(f"Stale v1 symbol {stale!r} still present in v2_files of {rid}")

    if len(eval_fns) != len(set(eval_fns)):
        raise AssertionError("Duplicate unseen evaluation function names across repositories")
    if shared_symbols:
        raise AssertionError(f"Shared exported symbols across repositories: {shared_symbols[:5]}")

    # Include both sides of supervised Wake examples, including the migration curriculum.
    # A held-out function from another repo can leak just as easily as a local one.
    heldout = set(eval_fns)
    packages = set(ids)
    for spec in repos:
        rid = spec["id"]
        wake_text = [spec[key] for key in (
            "train_prompt", "train_gold", "train2_prompt", "train2_gold",
            "v2_train_prompt", "v2_train_gold", "v2_train2_prompt", "v2_train2_gold",
        ) if spec.get(key)]
        for phase in ("atomic_views", "v2_atomic_views"):
            for question, answer in spec.get(phase) or ():
                wake_text.extend((question, answer))
        wake_text.extend(template.format(repo=rid) for template in GENERIC_SCHEMA_TEMPLATES + API_PARAPHRASE_QUESTIONS)
        identifiers = set(re.findall(r"\w+", "\n".join(wake_text)))
        if heldout & identifiers:
            raise AssertionError(f"Frozen function in training text for {rid}: {sorted(heldout & identifiers)}")
        sources = [source for key in ("files", "v2_files") for source in (spec.get(key) or {}).values()]
        evaluation = [spec[key] for key in ("eval_v1_prompt", "eval_v1_pytest", "eval_v2_prompt", "eval_v2_pytest")]
        identifiers.update(re.findall(r"\w+", "\n".join(sources + evaluation)))
        foreign = identifiers & (packages - {rid})
        if foreign:
            raise AssertionError(f"Foreign repository in {rid}: {sorted(foreign)}")

    return {
        "n_repos": len(repos),
        "n_unique_domains": len(set(domains)),
        "n_unique_eval_tasks": len(eval_fns),
        "n_unique_exported_symbols": len(symbol_owners),
        "shared_symbols": 0,
        "zero_leakage_verified": True,
    }


def _v4_sleep_inputs(repos: Sequence[dict[str, Any]], *, phase: str) -> list[dict[str, Any]]:
    """
    Project repository specs to ONLY Wake prompt text before entering Sleep.
    Zero access to gold answers, repo source files, or frozen unseen pytest suites!
    """
    out: list[dict[str, Any]] = []
    for r in repos:
        if phase == "v2" and r["phase2_role"] == "v2_migration":
            out.append({
                "id": r["id"],
                "api_question": r["v2_atomic_views"][0][0],
                "train_prompt": r["v2_train_prompt"],
                "train2_prompt": r["v2_train2_prompt"],
            })
        else:
            out.append({
                "id": r["id"],
                "api_question": r["atomic_views"][0][0],
                "train_prompt": r["train_prompt"],
                "train2_prompt": r["train2_prompt"],
            })
    return out


def _v4_wake_views(tok: Any, spec: dict[str, Any], *, phase: str, max_seq_len: int = 1024) -> list[tuple[torch.Tensor, torch.Tensor, int, int]]:
    """Build boundary-safe supervised Wake pairs identically across all trainable arms."""
    if phase == "v2" and spec["phase2_role"] == "v2_migration":
        atomic = spec["v2_atomic_views"]
        p1, g1 = spec["v2_train_prompt"], spec["v2_train_gold"]
        p2, g2 = spec["v2_train2_prompt"], spec["v2_train2_gold"]
    else:
        atomic = spec["atomic_views"]
        p1, g1 = spec["train_prompt"], spec["train_gold"]
        p2, g2 = spec["train2_prompt"], spec["train2_gold"]

    examples = [(_make_atomic_qa_prompt(tok, q), a) for q, a in atomic]
    examples.append((_make_repo_code_prompt(tok, p1), "```python\n" + g1 + "\n```"))
    examples.append((_make_repo_code_prompt(tok, p2), "```python\n" + g2 + "\n```"))

    views = []
    for idx, (prompt, target) in enumerate(examples):
        info: dict[str, Any] = {}
        built = build_boundary_safe_pair(tok, prompt, target, max_seq_len, telemetry=info)
        if built is None:
            raise ValueError(f"Invalid supervised Wake view {spec['id']} ({phase})[{idx}]: {info}")
        inp, labels, plen = built
        views.append((inp, labels, 0, plen))
    return views


@_no_grad_decorator()
def _generate_v4_code_texts(
    model: nn.Module,
    tok: Any,
    prompts: Sequence[str],
    max_new: int,
    bsz: int,
    *,
    prompt_limit: int = 1536,
    sample_seed: Optional[int] = None,
    token_counts: Optional[list[int]] = None,
    hit_limits: Optional[list[bool]] = None,
) -> list[str]:
    """Decode code suffixes with hardened Qwen3 dual-EOS stopping and isolated retry RNG."""
    device = next(model.parameters()).device
    sampled = sample_seed is not None
    if sampled and len(prompts) != 1:
        raise ValueError("Each sampled candidate requires its own prompt and seed")
    devices = [device] if device.type == "cuda" else []
    eos_ids = resolve_eos_token_ids(model, tok)
    was_training = model.training
    old_side = getattr(tok, "padding_side", "right")
    try:
        model.eval()
        tok.padding_side = "left"
        gen_kwargs: dict[str, Any] = (
            dict(temperature=0.4, top_p=0.9)
            if sampled
            else dict(temperature=None, top_p=None, top_k=None)
        )
        if eos_ids:
            gen_kwargs["eos_token_id"] = eos_ids if len(eos_ids) > 1 else eos_ids[0]
        with torch.random.fork_rng(devices=devices) if sampled else nullcontext():
            if sampled:
                torch.random.default_generator.manual_seed(sample_seed)
                if devices:
                    with torch.cuda.device(device):
                        torch.cuda.manual_seed(sample_seed)
            outputs: list[str] = []
            for start in range(0, len(prompts), max(1, bsz)):
                enc = tok(
                    list(prompts[start : start + bsz]),
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=prompt_limit,
                ).to(device)
                pad_id = getattr(tok, "pad_token_id", None)
                tokens = model.generate(
                    **enc,
                    **gen_kwargs,
                    max_new_tokens=max_new,
                    do_sample=sampled,
                    pad_token_id=pad_id if pad_id is not None else next(iter(eos_ids), None),
                    return_dict_in_generate=False,
                    output_scores=False,
                )
                suffixes = tokens[:, enc["input_ids"].shape[1] :].cpu()
                del tokens, enc
                stops = set(eos_ids) | {pad_id}
                for suffix in suffixes.tolist():
                    end = next((i for i, t in enumerate(suffix) if t in stops), len(suffix))
                    # Preserve reasoning delimiters even for tokenizers that mark them special.
                    outputs.append(tok.decode(suffix[:end], skip_special_tokens=False))
                    if token_counts is not None:
                        token_counts.append(end + int(end < len(suffix)))
                    if hit_limits is not None:
                        hit_limits.append(end == len(suffix) and end >= max_new)
            return outputs
    finally:
        tok.padding_side = old_side
        model.train(was_training)


# ---------------------------------------------------------------------------
# Powered Sleep-Code v4 Consolidator (Exact REM vs AST-Gated NREM Isolation!)
# ---------------------------------------------------------------------------
def _match_repo_rows(rows, targets, total, rng):
    """Give each repository its REM row count using only that repository's admitted NREM rows."""
    if sum(targets.values()) != total or any(n < 0 for n in targets.values()):
        raise ValueError("Invalid matched row budget")
    pools = {rid: [] for rid in targets}
    for row in rows:
        pools[row[0]].append(row)
    matched = []
    for rid, count in targets.items():
        pool = pools[rid]
        if count and not pool:
            raise RuntimeError(f"No admitted NREM rows for matched repository {rid}")
        rng.shuffle(pool)
        matched.extend(_replicate_balanced(pool, count))
    return matched


def run_v4_sleep_consolidation(
    model: nn.Module,
    tok: Any,
    ctrl: Any,
    cycle_start_down_cpu: list[torch.Tensor],
    active_repos: list[dict[str, Any]],
    sibling_repos: list[dict[str, Any]],
    wt_bg_ids: torch.Tensor,
    kl_anchors: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]],
    *,
    mode: str = "rem_sleep_wonm",
    sleep_rank: int = 64,
    sleep_epochs: int = 10,
    sleep_bsz: int = 6,
    sleep_lr: float = 2e-4,
    lambda_kl: float = 5.0,
    n_templates_active: int = 4,
    n_templates_sibling: int = 2,
    active_oversample: int = 1,
    strict_v2: bool = False,
    max_api_tokens: int = 448,
    max_dream_tokens: int = 448,
    matched_target_dream_items: Optional[int] = None,
    matched_rows_by_repo: Optional[dict[str, int]] = None,
    seed: int = 42,
    cycle_idx: int = 1,
    dream_candidates: int = 2,
    ortho_bases=None,
    max_seq_len: int = 1024,
    _fault_inject_after_step: Optional[int] = None,
) -> dict[str, Any]:
    """
    Run atomic Ortho-Sleep consolidation for EITHER:
      - `rem_sleep_wonm`: cross-file REM synthesis on generic unseen templates
        (`GENERIC_SCHEMA_TEMPLATES`) filtered by `verify_dream_v4_ast_and_think`.
      - `matched_nrem_ast_gated`: matched NREM control using the EXACT
        same `verify_dream_v4_ast_and_think` AST/signature/attribute/<think> gate,
        EXACT same candidate slot & retry budget, EXACT same Ortho-Sleep P_perp
        projector, EXACT same dream-row count, and EXACT same optimizer steps,
        generating code dreams ONLY on Wake-seen prompts (`train_prompt`, `train2_prompt`).
    """
    if mode not in ("rem_sleep_wonm", "matched_nrem_ast_gated"):
        raise ValueError(f"Unknown v4 Sleep mode: {mode}")
    if not math.isfinite(sleep_lr) or sleep_lr <= 0:
        raise ValueError("Sleep learning rate must be finite and positive")

    t0 = time.time()
    device = next(model.parameters()).device
    rng = random.Random(seed + 777 * cycle_idx)
    layers = get_decoder_layers(model)

    with ExitStack() as rollback, ExitStack() as cleanup:
        module_modes = [(m, m.training) for m in model.modules()]
        param_state = [(p, p.requires_grad, p.grad) for p in model.parameters()]

        def _restore_exec_state() -> None:
            for m, tr in module_modes:
                m.training = tr
            for p, rg, gr in param_state:
                p.requires_grad_(rg)
                p.grad = gr

        cleanup.callback(_restore_exec_state)
        for wrapper in ctrl.wrappers:
            rollback.callback(vars(wrapper).update, vars(wrapper).copy())
            rollback.callback(setattr, wrapper.mod, "forward", wrapper.mod.forward)

        # 1. Hippocampal Self-Recall (while Wake is active; ZERO ground-truth labels!)
        all_recall_specs: list[tuple[dict[str, Any], bool]] = (
            [(r, True) for r in active_repos] + [(r, False) for r in sibling_repos]
        )
        package_ids = frozenset(r["id"] for r, _ in all_recall_specs)
        api_q_prompts = [_make_atomic_qa_prompt(tok, spec["api_question"]) for spec, _ in all_recall_specs]
        a1_prompts = [_make_repo_code_prompt(tok, spec["train_prompt"]) for spec, _ in all_recall_specs]
        a2_prompts = [_make_repo_code_prompt(tok, spec["train2_prompt"]) for spec, _ in all_recall_specs]

        recall_tokens: list[int] = []
        api_limits, a1_limits, a2_limits = [], [], []
        rec_apis = _generate_v4_code_texts(model, tok, api_q_prompts, max_api_tokens, 6, token_counts=recall_tokens, hit_limits=api_limits)
        rec_a1s = _generate_v4_code_texts(model, tok, a1_prompts, max_dream_tokens, 6, token_counts=recall_tokens, hit_limits=a1_limits)
        rec_a2s = _generate_v4_code_texts(model, tok, a2_prompts, max_dream_tokens, 6, token_counts=recall_tokens, hit_limits=a2_limits)

        recalled: dict[str, dict[str, Any]] = {}
        recall_diagnostics: list[dict[str, Any]] = []
        for (spec, is_act), p_api, p_a1, p_a2, y_api, y_a1, y_a2, api_cap, a1_cap, a2_cap in zip(
            all_recall_specs, api_q_prompts, a1_prompts, a2_prompts, rec_apis, rec_a1s, rec_a2s,
            api_limits, a1_limits, a2_limits, strict=True
        ):
            api_issue = _generation_rejection(y_api, api_cap)
            foreign = package_ids - {spec["id"]}
            if api_issue is None and foreign.intersection(re.findall(r"\w+", y_api)):
                api_issue = "foreign_repository"
            card = "" if api_issue else y_api.strip()
            pr_issues = []
            for output, cap in ((y_a1, a1_cap), (y_a2, a2_cap)):
                ok, why, _ = verify_dream_v4_ast_and_think(
                    output, spec["id"], card, hit_limit=cap, foreign_packages=foreign,
                )
                pr_issues.append(None if ok else why)
            recalled[spec["id"]] = {
                "is_active": is_act,
                "p_api": p_api,
                "p_a1": p_a1,
                "p_a2": p_a2,
                "y_api": card,
                "y_a1": "" if pr_issues[0] else y_a1.strip(),
                "y_a2": "" if pr_issues[1] else y_a2.strip(),
                "train_prompt_txt": spec["train_prompt"],
                "train2_prompt_txt": spec["train2_prompt"],
            }
            recall_diagnostics.append({
                "repo": spec["id"],
                "role": "active" if is_act else "sibling",
                "recalled_symbol_count": len(extract_declared_symbols_from_recalled_api(y_api, spec["id"])["all_symbols"]),
                "api_has_think_tag": has_thinking_tag(y_api),
                "recall_rejections": {"api": api_issue, "pr1": pr_issues[0], "pr2": pr_issues[1]},
            })

        # 2. Extract exact economy SVD of Delta_W_wake & revert W_down cleanly to cycle start
        svd_inits: list[tuple[Optional[torch.Tensor], Optional[torch.Tensor]]] = []
        svd_energies: list[float] = []
        with torch.no_grad():
            for layer, w0_cpu in zip(layers, cycle_start_down_cpu, strict=True):
                _, _, down_m = get_mlp_projections(layer)
                factors, energy = _wake_svd_seed(down_m.weight, w0_cpu, sleep_rank, rollback)
                svd_inits.append(factors)
                if energy is not None:
                    svd_energies.append(energy)
            ctrl.remove_wrappers()
            for layer, original in zip(layers, cycle_start_down_cpu, strict=True):
                get_mlp_projections(layer)[2].weight.copy_(original)
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # 3. Assemble Self-Distillation Dreams (EXACT AST-Gate Parity Across Both Sleep Arms!)
        dream_pairs: list[tuple[str, torch.Tensor, torch.Tensor]] = []
        n_wake_dreams = 0
        n_slots_attempted = 0
        n_slots_ast_kept = 0
        n_candidate_generations = 0
        reject_reasons: dict[str, int] = {}
        dream_jobs: list[dict[str, Any]] = []

        def _add_dream(repo: str, bare_prompt: str, target_text: str, repeats: int = 1, *, ast_ok: bool = True, telemetry: Optional[dict[str, Any]] = None) -> bool:
            built = build_boundary_safe_pair(tok, bare_prompt, target_text, max_seq_len, telemetry=telemetry)
            if not ast_ok:
                if telemetry is not None:
                    telemetry["retained_supervised_tokens"] = 0
                return False
            if built is None:
                return False
            inp, lbl, _plen = built
            for _ in range(max(1, repeats)):
                dream_pairs.append((repo, inp, lbl))
            return True

        # 3a. Base Wake self-recall rows (identical in BOTH arms!)
        for spec, is_act in all_recall_specs:
            rid = spec["id"]
            rec = recalled[rid]
            rep = active_oversample if is_act else 1
            if not has_thinking_tag(rec["y_api"]) and _add_dream(rid, rec["p_api"], rec["y_api"], repeats=rep):
                n_wake_dreams += 1
            # Both arms also get identical API paraphrases
            if not has_thinking_tag(rec["y_api"]):
                for q_tmpl in API_PARAPHRASE_QUESTIONS:
                    p_para = _make_atomic_qa_prompt(tok, q_tmpl.format(repo=rid))
                    _add_dream(rid, p_para, rec["y_api"], repeats=rep)
            # Wake-recalled PR examples pass through the same <think> guard
            for p_k, y_k in (("p_a1", "y_a1"), ("p_a2", "y_a2")):
                if not has_thinking_tag(rec[y_k]) and _add_dream(rid, rec[p_k], rec[y_k], repeats=rep):
                    n_wake_dreams += 1

        # 3b. Equal-slot AST-Gated Dream Generation:
        #   - `rem_sleep_wonm`: novel generic cross-file synthesis templates
        #   - `matched_nrem_ast_gated`: Wake-seen prompts ONLY (`train_prompt`, `train2_prompt`),
        #     with IDENTICAL slot count, IDENTICAL retry budget, IDENTICAL AST+signature+<think> gate!
        for spec, is_act in all_recall_specs:
            rid = spec["id"]
            rec = recalled[rid]
            n_t = n_templates_active if is_act else n_templates_sibling
            wake_seen_cycle = [rec["train_prompt_txt"], rec["train2_prompt_txt"]]
            for slot_idx in range(n_t):
                if mode == "rem_sleep_wonm":
                    task_p = GENERIC_SCHEMA_TEMPLATES[slot_idx % len(GENERIC_SCHEMA_TEMPLATES)].format(repo=rid)
                    slot_kind = "generic_cross_file_rem"
                else:
                    task_p = wake_seen_cycle[slot_idx % 2]
                    slot_kind = "wake_seen_nrem_only"
                bare_p = _make_repo_code_prompt(tok, task_p)
                teach_p = _make_teacher_schema_prompt(
                    tok,
                    rid,
                    task_p,
                    rec["y_api"],
                    rec["y_a1"],
                    rec["y_a2"],
                    strict_v2=(strict_v2 and is_act),
                )
                dream_jobs.append({
                    "repo": rid,
                    "role": "active" if is_act else "sibling",
                    "slot_idx": slot_idx,
                    "slot_kind": slot_kind,
                    "task": task_p,
                    "bare_prompt": bare_p,
                    "teacher_prompt": teach_p,
                    "candidates": [],
                })

        n_slots_attempted = len(dream_jobs)
        candidate_memory = None
        if device.type == "cuda" and dream_jobs:
            candidate_memory = {
                "prior_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                "entry_allocated_bytes": torch.cuda.memory_allocated(device),
            }
            torch.cuda.reset_peak_memory_stats(device)

        if dream_jobs:
            teacher_prompts = [j["teacher_prompt"] for j in dream_jobs]
            prompt_limit = max([1536] + [len(tok.encode(p, add_special_tokens=True)) for p in teacher_prompts])
            greedy_lengths: list[int] = []
            greedy_limits: list[bool] = []
            greedy_outputs = _generate_v4_code_texts(
                model, tok, teacher_prompts, max_dream_tokens, 6, prompt_limit=prompt_limit,
                token_counts=greedy_lengths, hit_limits=greedy_limits,
            )
            for job, greedy, greedy_len, greedy_cap in zip(dream_jobs, greedy_outputs, greedy_lengths, greedy_limits, strict=True):
                rid = job["repo"]
                repeats = active_oversample if job["role"] == "active" else 1
                for cand_idx in range(dream_candidates):
                    sample_seed = None
                    raw, lengths, limits = greedy, [greedy_len], [greedy_cap]
                    if cand_idx > 0:
                        sample_seed = _candidate_seed(seed, cycle_idx, rid, job["slot_idx"], cand_idx)
                        lengths, limits = [], []
                        raw, = _generate_v4_code_texts(
                            model, tok, [job["teacher_prompt"]], max_dream_tokens, 1,
                            prompt_limit=prompt_limit, sample_seed=sample_seed, token_counts=lengths, hit_limits=limits,
                        )
                    coverage: dict[str, Any] = {}
                    token_info: dict[str, Any] = {}
                    ok, why, code = verify_dream_v4_ast_and_think(
                        raw, rid, recalled[rid]["y_api"], coverage=coverage, hit_limit=limits[0],
                        foreign_packages=package_ids - {rid},
                    )
                    admitted = _add_dream(
                        rid, job["bare_prompt"], "```python\n" + code + "\n```", repeats,
                        ast_ok=ok, telemetry=token_info,
                    )
                    reason = token_info.get("token_rejection_reason") if ok else why
                    job["candidates"].append({
                        "candidate_idx": cand_idx,
                        "decode": "sample" if cand_idx else "greedy",
                        "seed": sample_seed,
                        "ast_passed": ok,
                        "ast_reason": why,
                        "accepted": admitted,
                        "rejection_reason": reason,
                        "generated_tokens": lengths[0],
                        "ast_coverage": coverage,
                        "training_target": token_info,
                    })
                    n_candidate_generations += 1
                    if admitted:
                        n_slots_ast_kept += 1
                        break
                    reject_reasons[str(reason)] = reject_reasons.get(str(reason), 0) + 1
        if candidate_memory is not None:
            candidate_memory["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)

        # 3c. Exact dream-row / optimizer-step budget parity for matched_nrem_ast_gated
        matched_target_used = 0
        if mode == "matched_nrem_ast_gated" and matched_target_dream_items is not None:
            matched_target_used = int(matched_target_dream_items)
            if not dream_pairs:
                raise RuntimeError("Cannot match REM dream rows from empty NREM dream pool")
            if matched_rows_by_repo is None:
                dream_pairs = _replicate_balanced(dream_pairs, matched_target_used)
            else:
                dream_pairs = _match_repo_rows(dream_pairs, matched_rows_by_repo, matched_target_used, rng)
            assert len(dream_pairs) == matched_target_used

        # 4. Install Low-Rank Ortho-Sleep Adapters (W_down SVD-seeded) & Run Exact-KL Distillation
        cleanup.enter_context(torch.random.fork_rng(devices=[device] if device.type == "cuda" else []))
        torch.random.default_generator.manual_seed(seed + cycle_idx)
        if device.type == "cuda":
            with torch.cuda.device(device):
                torch.cuda.manual_seed(seed + cycle_idx)

        if ortho_bases is not None:
            if len(ortho_bases) != 2 or any(len(group) != len(layers) for group in ortho_bases):
                raise ValueError("Ortho protection requires both domains for every layer")
            for li, layer in enumerate(layers):
                for idx, (_, _, lin) in enumerate(_get_target_linear_specs(layer, "mlp")):
                    basis, weights = ortho_bases[int(idx == 0)][li]
                    _validate_directions(basis, lin.in_features, f"layer {li} projection {idx}")
                    if weights.shape != (len(basis),) or not ((weights > 0) & (weights <= 1)).all():
                        raise ValueError(f"Invalid protection weights for layer {li} projection {idx}")

        for p in model.parameters():
            p.requires_grad_(False)

        wrapped_records: list[tuple[nn.Module, str, _LowRankLinearAdapter]] = []
        trainable_params: list[nn.Parameter] = []
        dream_loss_first: Optional[float] = None
        dream_loss_last = 0.0
        kl_loss_last = 0.0
        epoch_losses: list[float] = []
        n_opt_steps = 0
        down_weights = {id(get_mlp_projections(l)[2]) for l in layers}

        try:
            with torch.no_grad():
                for li, layer in enumerate(layers):
                    init_B_cpu, init_A_cpu = svd_inits[li]
                    target_specs = _get_target_linear_specs(layer, "mlp")
                    layer_bases: dict[tuple[int, torch.device], tuple[torch.Tensor, torch.Tensor]] = {}
                    for idx_t, (parent, attr, lin_mod) in enumerate(target_specs):
                        init = {"init_B": init_B_cpu, "init_A": init_A_cpu} if idx_t == 0 else {}
                        if ortho_bases is None:
                            ad = _LowRankLinearAdapter(lin_mod, sleep_rank, **init)
                        else:
                            from ortho_sleep_wonm import _OrthoLowRankLinearAdapter

                            domain = int(idx_t == 0)
                            key = (domain, lin_mod.weight.device)
                            if key not in layer_bases:
                                layer_bases[key] = tuple(
                                    v.to(device=lin_mod.weight.device, dtype=torch.float32)
                                    for v in ortho_bases[domain][li]
                                )
                            basis, weights = layer_bases[key]
                            ad = _OrthoLowRankLinearAdapter(lin_mod, sleep_rank, basis, weights, **init)
                            if init_A_cpu is not None and idx_t == 0:
                                ad.lora_A.copy_(init_A_cpu)
                        setattr(parent, attr, ad)
                        wrapped_records.append((parent, attr, ad))
                        trainable_params.extend([ad.lora_A, ad.lora_B])

            svd_inits.clear()
            if device.type == "cuda":
                torch.cuda.empty_cache()

            w_scale = float(getattr(ctrl, "w_scale", 1.0))
            eff_lr = float(sleep_lr) * min(4.0, max(1.0, w_scale))

            if dream_pairs and sleep_epochs > 0:
                if hasattr(model, "gradient_checkpointing_enable") and not getattr(model, "is_gradient_checkpointing", False):
                    cleanup.callback(model.gradient_checkpointing_disable)
                    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

                opt = torch.optim.AdamW(trainable_params, lr=eff_lr, weight_decay=0.0)
                total_steps_est = max(1, sleep_epochs * math.ceil(len(dream_pairs) / max(1, sleep_bsz)))
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps_est, eta_min=eff_lr * 0.1)
                model.train()
                anchor_idx = 0

                for _ep in range(sleep_epochs):
                    rng.shuffle(dream_pairs)
                    ep_loss_sum = 0.0
                    ep_loss_cnt = 0
                    for start in range(0, len(dream_pairs), sleep_bsz):
                        batch = dream_pairs[start : start + sleep_bsz]
                        opt.zero_grad(set_to_none=True)
                        b_loss = 0.0
                        valid_n = 0
                        for _, inp_cpu, lbl_cpu in batch:
                            loss_d = _fast_masked_ce_loss(model, inp_cpu.to(device), lbl_cpu.to(device))
                            lv = float(loss_d.item())
                            if not math.isfinite(lv):
                                raise FloatingPointError("Nonfinite dream loss")
                            (loss_d / float(len(batch))).backward()
                            del loss_d
                            b_loss += lv
                            valid_n += 1
                        if valid_n == 0:
                            continue
                        avg_d = b_loss / float(valid_n)
                        if dream_loss_first is None:
                            dream_loss_first = avg_d
                        dream_loss_last = avg_d
                        ep_loss_sum += avg_d
                        ep_loss_cnt += 1

                        if kl_anchors and lambda_kl > 0.0:
                            anc_ids, anc_idx, anc_lp, has_other = kl_anchors[anchor_idx % len(kl_anchors)]
                            anchor_idx += 1
                            stu_logits = model(input_ids=anc_ids.to(device), use_cache=False).logits[:, :-1, :]
                            kl_val = exact_coarsened_topk_kl(
                                stu_logits, anc_idx.to(device), anc_lp.to(device), has_other
                            )
                            del stu_logits
                            kv = float(kl_val.item())
                            if not math.isfinite(kv):
                                raise FloatingPointError("Nonfinite anchor KL")
                            (lambda_kl * kl_val).backward()
                            kl_loss_last = kv
                            del kl_val

                        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0, error_if_nonfinite=True)
                        opt.step()
                        sched.step()
                        n_opt_steps += 1
                        if _fault_inject_after_step is not None and n_opt_steps >= _fault_inject_after_step:
                            raise RuntimeError("Injected fault to verify atomic Sleep rollback")

                    if ep_loss_cnt > 0:
                        epoch_losses.append(round(ep_loss_sum / float(ep_loss_cnt), 5))
                del opt, sched

            if n_opt_steps == 0:
                raise RuntimeError("Sleep completed zero optimizer steps")
            for p in trainable_params:
                if not bool(torch.isfinite(p).all().item()):
                    raise RuntimeError("Nonfinite Sleep adapter parameter before merge")
                p.grad = None

            # Atomic FP64-checked in-place block merge
            with torch.no_grad():
                for _, _, ad in wrapped_records:
                    weight = ad.base.weight
                    if id(ad.base) not in down_weights:
                        rollback.callback(weight.detach().copy_, weight.detach().to(device="cpu", copy=True))
                    matrix_a = ad.projected_A() if ortho_bases is not None else ad.lora_A
                    for start in range(0, weight.shape[0], 256):
                        block = weight[start : start + 256]
                        delta_b = (ad.lora_B[start : start + 256].double() @ matrix_a.double())
                        merged = (block.double() + delta_b).to(block.dtype)
                        if not torch.isfinite(merged).all():
                            raise FloatingPointError("Nonfinite merged Sleep weights")
                        block.copy_(merged)
                for parent, attr, ad in wrapped_records:
                    setattr(parent, attr, ad.base)
                new_bg = measure_bg_energy(model, wt_bg_ids, bsz=2).to(device=device, dtype=torch.float32)
                if new_bg.shape != ctrl.bg_e2.shape or not torch.isfinite(new_bg).all():
                    raise FloatingPointError("Invalid post-Sleep background calibration")
        finally:
            with torch.no_grad():
                for parent, attr, ad in wrapped_records:
                    setattr(parent, attr, ad.base)
            wrapped_records.clear()
            trainable_params.clear()
            for p in model.parameters():
                p.requires_grad_(False)
                p.grad = None
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        for key in ("down_mods", "bg_e2", "med_bg", "hub_shield", "usage_count", "_undo_ledger", "repo_slots"):
            rollback.callback(setattr, ctrl, key, getattr(ctrl, key))
        ctrl.down_mods = [get_mlp_projections(l)[2] for l in layers]
        ctrl.hub_shield = ctrl.hub_shield.clone()
        ctrl.set_background_energy(new_bg)
        ctrl.usage_count = torch.zeros_like(ctrl.usage_count)
        ctrl._undo_ledger = {}
        ctrl.repo_slots = {}

        rows_by_repo = Counter(rid for rid, _, _ in dream_pairs)
        supervised = sum(int((labels[:, 1:] != -100).sum()) for _, _, labels in dream_pairs)
        cand_tokens = sum(c["generated_tokens"] for j in dream_jobs for c in j["candidates"])
        result = {
            "cycle": cycle_idx,
            "mode": mode,
            "ast_gate_enabled": True,
            "dream_source": "generic_cross_file_rem" if mode == "rem_sleep_wonm" else "wake_seen_nrem_only",
            "ortho_sleep": ortho_bases is not None,
            "sleep_rank": sleep_rank,
            "sleep_epochs": sleep_epochs,
            "sleep_bsz": sleep_bsz,
            "effective_sleep_lr": eff_lr,
            "n_wake_dreams": n_wake_dreams,
            "n_slots_attempted": n_slots_attempted,
            "n_slots_ast_kept": n_slots_ast_kept,
            "n_candidate_generations": n_candidate_generations,
            "reject_reasons": reject_reasons,
            "candidate_decisions": [
                {key: job[key] for key in ("repo", "slot_idx", "slot_kind", "candidates")} for job in dream_jobs
            ],
            "matched_target_dream_items": matched_target_used,
            "total_dream_items": len(dream_pairs),
            "n_opt_steps": n_opt_steps,
            "mean_svd_energy_retained": (
                round(float(np.mean(svd_energies)), 4)
                if (svd_energies and np is not None)
                else (round(float(sum(svd_energies) / len(svd_energies)), 4) if svd_energies else 0.0)
            ),
            "dream_loss_first": round(dream_loss_first, 4) if dream_loss_first is not None else 0.0,
            "dream_loss_last": round(dream_loss_last, 4),
            "epoch_losses": epoch_losses,
            "kl_anchor_last": round(kl_loss_last, 5),
            "candidate_cuda_memory": candidate_memory,
            "recall_diagnostics": recall_diagnostics,
            "phase_budget": {
                "ast_gate_enabled": True,
                "ortho_sleep": ortho_bases is not None,
                "n_slots_attempted": n_slots_attempted,
                "recall_decodes": len(recall_tokens),
                "candidate_decodes": n_candidate_generations,
                "generated_tokens": sum(recall_tokens) + cand_tokens,
                "dream_rows_by_repo_per_epoch": {s["id"]: rows_by_repo[s["id"]] for s, _ in all_recall_specs},
                "supervised_tokens_per_epoch": supervised,
                "supervised_token_exposures": supervised * len(epoch_losses),
                "total_dream_items": len(dream_pairs),
                "optimizer_steps": n_opt_steps,
                "elapsed_s": round(time.time() - t0, 2),
            },
            "sleep_sec": round(time.time() - t0, 2),
        }
        cleanup.close()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        rollback.pop_all()
        return result


# ---------------------------------------------------------------------------
# GPU Benchmark Driver (4 Parity-Matched Arms, Frozen Seal, Exact Paired Stats)
# ---------------------------------------------------------------------------
def _v4_result_path(args: argparse.Namespace) -> Path:
    if args.out:
        return Path(args.out)
    tag = args.model.replace("/", "_").lower()
    return Path(args.workdir) / "results" / f"repo_sleep_v4_{tag}_n{args.n_repos}_s{args.seed}.json"


def run_gpu_benchmark(args: argparse.Namespace) -> int:
    from datasets import load_dataset
    from transformers import AutoTokenizer
    from fast_wonm_kernel import WONMConfig

    repos = select_v4_repos(args.n_repos)
    disjoint_audit = audit_v4_disjointness_and_zero_leak(repos)
    frozen_seal = compute_frozen_test_seal(repos)

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    if not arms or len(arms) != len(set(arms)):
        raise ValueError("Choose at least one arm and specify each arm only once")
    for a in arms:
        if a not in V4_CANONICAL_ARMS:
            raise ValueError(f"Unknown arm {a!r}; choose from {V4_CANONICAL_ARMS}")
    if "matched_nrem_ast_gated" in arms and "rem_sleep_wonm" not in arms:
        raise ValueError("matched_nrem_ast_gated requires rem_sleep_wonm in the same run for exact step parity")
    if "matched_nrem_ast_gated" in arms and arms.index("matched_nrem_ast_gated") < arms.index("rem_sleep_wonm"):
        raise ValueError("Run rem_sleep_wonm before matched_nrem_ast_gated to lock realized dream-row and step budgets")

    migrated_repos = [r for r in repos if r["phase2_role"] == "v2_migration"]
    sibling_repos = [r for r in repos if r["phase2_role"] == "v1_sibling_unseen"]
    repo_roles = {r["id"]: r["phase2_role"] for r in repos}
    out_path = _v4_result_path(args)
    print(
        f"[Sleep-Code v4] n_repos={len(repos)} ({len(migrated_repos)} v2-mig + {len(sibling_repos)} sibling) "
        f"| frozen_seal={frozen_seal['bundle_sha256'][:16]} | arms={arms} | out={out_path}",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"

    # Pre-validate every supervised Wake view BEFORE editing any model weights
    v1_views = {r["id"]: _v4_wake_views(tok, r, phase="v1", max_seq_len=args.max_train_tokens) for r in repos}
    v2_views = {r["id"]: _v4_wake_views(tok, r, phase="v2", max_seq_len=args.max_train_tokens) for r in migrated_repos}

    model = _load_causal_lm(args.model, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    device = next(model.parameters()).device

    wt_train = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train[:3000]")
    wt_val = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
    bg_txt = "\n".join(r["text"] for r in wt_train if len(r["text"].strip()) > 60)
    val_txt = "\n".join(r["text"] for r in wt_val if len(r["text"].strip()) > 60)
    bg_ids = tok(bg_txt, return_tensors="pt", add_special_tokens=False).input_ids[0][: 64 * 128].view(64, 128)
    val_ids = tok(val_txt, return_tensors="pt", add_special_tokens=False).input_ids[0][: 32 * 128].view(32, 128)

    he_ds = list(load_dataset("openai/openai_humaneval", split="test"))[: args.n_humaneval]
    mmlu_raw = load_dataset("cais/mmlu", "all", split="test")
    by_subj: dict[str, list[dict[str, Any]]] = {}
    for row in mmlu_raw:
        lst = by_subj.setdefault(row["subject"], [])
        if len(lst) < 5:
            lst.append({
                "subject": row["subject"],
                "question": row["question"],
                "choices": list(row["choices"]),
                "answer": int(row["answer"]),
            })
    mmlu_items = [x for s in sorted(by_subj) for x in by_subj[s]]

    base_lp_cache = []
    with torch.no_grad():
        for i in range(0, 12, 2):
            b = val_ids[i : i + 2].to(device)
            lp = F.log_softmax(model(input_ids=b, use_cache=False).logits[:, :-1, :].float(), dim=-1).to(torch.float16).cpu()
            base_lp_cache.append(lp)
    kl_anchors = cache_topk_anchor_logprobs(model, bg_ids[:32], top_k_vocab=64)
    ortho_diagnostics: list[dict[str, Any]] = []
    ortho_bases = (
        _build_background_bases(model, bg_ids, rank=args.ortho_rank, ridge=args.ortho_ridge, diagnostics=ortho_diagnostics)
        if not args.no_ortho_sleep
        else None
    )
    snap = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    def restore_base() -> None:
        with torch.no_grad():
            for k, v in model.state_dict().items():
                v.copy_(snap[k], non_blocking=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        model.eval()

    def grade_frozen_tasks(phase: str) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
        if not verify_frozen_test_seal(repos, frozen_seal):
            raise RuntimeError("Frozen test seal changed before evaluation")
        prompts: list[str] = []
        meta: list[tuple[dict[str, Any], dict[str, str], str, list, list, Optional[list[str]]]] = []
        for spec in repos:
            if phase == "phase1":
                prompts.append(_make_repo_code_prompt(tok, spec["eval_v1_prompt"]))
                meta.append((
                    spec, spec["files"], spec["eval_v1_pytest"],
                    spec["required_imports_v1"], spec["required_symbols_v1"], None,
                ))
            else:
                is_mig = spec["phase2_role"] == "v2_migration"
                prompts.append(_make_repo_code_prompt(tok, spec["eval_v2_prompt"]))
                meta.append((
                    spec,
                    spec["v2_files"] if is_mig else spec["files"],
                    spec["eval_v2_pytest"],
                    spec["required_imports_v2"],
                    spec["required_symbols_v2"],
                    spec["stale_v1_symbols"] if is_mig else None,
                ))
        limits = []
        raw_outs = _generate_v4_code_texts(
            model, tok, prompts, args.max_dream_tokens, 6, prompt_limit=1024, hit_limits=limits,
        )
        per_repo: dict[str, dict[str, Any]] = {}
        imp_vals, sym_vals, zero_stale_flags = [], [], []
        for (spec, files_map, pytest_src, req_imp, req_sym, stale_syms), raw, cap in zip(meta, raw_outs, limits, strict=True):
            code, ok, reason = _grade_v4_candidate(raw, cap, files_map, pytest_src)
            rec_info = compute_cross_file_import_recall(code, req_imp, req_sym)
            imp_vals.append(rec_info["import_recall_pct"])
            sym_vals.append(rec_info["symbol_recall_pct"])
            row: dict[str, Any] = {
                "repo": spec["id"],
                "domain": spec["domain"],
                "phase2_role": spec["phase2_role"],
                "passed": bool(ok),
                "reason": reason,
                "has_think_tag": has_thinking_tag(raw),
                "import_recall_pct": rec_info["import_recall_pct"],
                "symbol_recall_pct": rec_info["symbol_recall_pct"],
                # Traceback fragments and arbitrary assertion text can contain private paths.
                "err_tail": "" if ok else reason,
            }
            if stale_syms is not None:
                stale = has_stale_symbols(code, stale_syms)
                row["stale_symbols"] = stale
                zero_stale_flags.append(len(stale) == 0)
            per_repo[spec["id"]] = row

        n_pass = sum(1 for r in per_repo.values() if r["passed"])
        summary: dict[str, Any] = {
            "passed": n_pass,
            "total": len(per_repo),
            "pass_pct": round(100.0 * n_pass / max(1, len(per_repo)), 2),
            "import_recall_pct": round(sum(imp_vals) / max(1, len(imp_vals)), 2),
            "symbol_recall_pct": round(sum(sym_vals) / max(1, len(sym_vals)), 2),
            "reasons": _tally_reasons(list(per_repo.values())),
        }
        if zero_stale_flags:
            summary["v2_zero_stale_pct"] = round(100.0 * sum(zero_stale_flags) / len(zero_stale_flags), 2)
            valid = sum(r["passed"] and not r["stale_symbols"] for r in per_repo.values() if "stale_symbols" in r)
            summary["v2_pass_and_zero_stale_pct"] = round(100.0 * valid / len(zero_stale_flags), 2)
        return per_repo, summary

    @torch.no_grad()
    def eval_general(base_he_flags: Optional[list[bool]] = None, *, is_base=False) -> tuple[dict[str, Any], list[bool]]:
        he_prompts = [_make_he_prompt(tok, h) for h in he_ds]
        he_limits = []
        he_preds = _generate_v4_code_texts(model, tok, he_prompts, 256, 8, prompt_limit=1024, hit_limits=he_limits)
        he_flags = [
            _generation_rejection(pred, cap) is None and run_humaneval_test_isolated(h["prompt"], pred, h["test"], h["entry_point"])
            for h, pred, cap in zip(he_ds, he_preds, he_limits, strict=True)
        ]
        he_pct = round(100.0 * sum(he_flags) / max(1, len(he_flags)), 2)
        known_idx = [i for i, f in enumerate((he_flags if is_base else base_he_flags) or []) if f]
        he_ret = round(100.0 * sum(he_flags[i] for i in known_idx) / len(known_idx), 2) if known_idx else None

        letter_ids = torch.tensor(
            [tok.encode(c, add_special_tokens=False)[0] for c in ("A", "B", "C", "D")], device=device
        )
        old_side = tok.padding_side
        tok.padding_side = "left"
        mmlu_ok = 0
        for i in range(0, len(mmlu_items), 8):
            chunk = mmlu_items[i : i + 8]
            prompts = [
                _apply_chat(
                    tok,
                    [
                        {"role": "system", "content": "Answer with a single capital letter: A, B, C, or D."},
                        {
                            "role": "user",
                            "content": f"{x['question']}\n"
                            + "\n".join(f"{l}. {c}" for l, c in zip("ABCD", x["choices"]))
                            + "\nAnswer:",
                        },
                    ],
                )
                for x in chunk
            ]
            enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
            preds = model(**enc, use_cache=False).logits[:, -1, :].index_select(1, letter_ids).argmax(dim=-1).cpu().tolist()
            mmlu_ok += sum(1 for p, x in zip(preds, chunk) if p == x["answer"])
        tok.padding_side = old_side
        mmlu_pct = round(100.0 * mmlu_ok / max(1, len(mmlu_items)), 2)
        return {
            "humaneval_pct": he_pct,
            "humaneval_ret_pct": he_ret,
            "humaneval_ret_denominator": len(known_idx),
            "mmlu_285_pct": mmlu_pct,
            **_validation_metrics(model, val_ids, base_lp_cache),
        }, he_flags

    def _make_wake_cfg() -> WONMConfig:
        return WONMConfig(
            top_k=args.view_k,
            step_scale=args.wonm_scale,
            max_lr=args.wonm_max_lr,
            per_layer_norm=True,
            steps_per_example=args.wonm_steps,
            stop_loss=args.stop_loss,
            c_max=1,
            alloc_policy="per_layer",
            scale_by_weight_rms=True,
        )

    results: dict[str, Any] = {
        "version": "repo_sleep_v4_powered",
        "model": args.model,
        "config": {
            "n_repos": len(repos),
            "n_frozen_tasks": 2 * len(repos),
            "arms": arms,
            "view_k": args.view_k,
            "wonm_scale": args.wonm_scale,
            "wonm_max_lr": args.wonm_max_lr,
            "wonm_steps": args.wonm_steps,
            "stop_loss": args.stop_loss,
            "sleep_rank": args.sleep_rank,
            "sleep_epochs": args.sleep_epochs,
            "sleep_bsz": args.sleep_bsz,
            "sleep_lr": args.sleep_lr,
            "lambda_kl": args.lambda_kl,
            "ortho_sleep": not args.no_ortho_sleep,
            "ortho_rank": args.ortho_rank,
            "ortho_ridge": args.ortho_ridge,
            "n_templates_active": args.n_templates_active,
            "n_templates_sibling": args.n_templates_sibling,
            "dream_candidates": args.dream_candidates,
            "max_train_tokens": args.max_train_tokens,
            "max_api_tokens": args.max_api_tokens,
            "max_dream_tokens": args.max_dream_tokens,
            "n_humaneval": args.n_humaneval,
            "seed": args.seed,
        },
        "disjointness_audit": disjoint_audit,
        "frozen_test_seal": frozen_seal,
        "ortho_calibration": ortho_diagnostics,
        "arms": {},
        "parity_audit": {},
        "paired_statistics": {},
    }
    _save_results(out_path, results)

    base_he_flags: Optional[list[bool]] = None
    rem_dream_budget: dict[int, int] = {}
    rem_rows_by_repo: dict[int, dict[str, int]] = {}
    rem_opt_steps: dict[int, int] = {}
    arm_outcomes: dict[str, dict[str, dict[str, bool]]] = {}

    for arm_name in arms:
        restore_base()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        t_arm = time.time()
        arm_rec: dict[str, Any] = {"name": arm_name, "sleep_events": [], "wake_trace": []}
        results["arms"][arm_name] = arm_rec

        if arm_name == "base_unedited":
            p1_det, p1_sum = grade_frozen_tasks("phase1")
            p2_det, p2_sum = grade_frozen_tasks("phase2")
            gen_ev, base_he_flags = eval_general(is_base=True)
            arm_rec.update(
                phase1={"summary": p1_sum, "per_repo": p1_det, "general": gen_ev},
                phase2={"summary": p2_sum, "per_repo": p2_det, "general": gen_ev},
                sec=round(time.time() - t_arm, 1),
                peak_vram_gb=round(torch.cuda.max_memory_allocated(device) / 1e9, 2) if device.type == "cuda" else 0.0,
            )
            arm_outcomes[arm_name] = {
                r["id"]: {"task1": p1_det[r["id"]]["passed"], "task2": p2_det[r["id"]]["passed"]} for r in repos
            }
            print(
                f"[base_unedited] P1={p1_sum['passed']}/{p1_sum['total']} ({p1_sum['pass_pct']}%) | "
                f"P2={p2_sum['passed']}/{p2_sum['total']} ({p2_sum['pass_pct']}%) | "
                f"HE={gen_ev['humaneval_pct']}% | MMLU={gen_ev['mmlu_285_pct']}% | PPL={gen_ev['wt_ppl']}",
                flush=True,
            )
            _save_results(out_path, results)
            continue

        # ---- Phase 1: Wake all n_repos v1 repos (strict parity across all 3 trainable arms) ----
        ctrl = make_repo_scoped_wonm(model, _make_wake_cfg())
        ctrl.calibrate_background([bg_ids[i : i + 2] for i in range(0, bg_ids.shape[0], 2)])
        arm_rec["wake_settings_v1"] = _wake_settings(ctrl)
        layers = get_decoder_layers(model)
        if arm_name != "wake_only":
            c1_down_snap = snapshot_down_weights_cpu([get_mlp_projections(l)[2] for l in layers])

        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        for idx_r, repo in enumerate(repos, 1):
            lbs, las = [], []
            for inp, lbl, ps, pe in v1_views[repo["id"]]:
                info = ctrl.learn_repo_view(repo["id"], inp, lbl, prompt_start=ps, prompt_end=pe)
                lbs.append(info["loss_before"])
                las.append(info["loss_after"])
            arm_rec["wake_trace"].append({
                "phase": "v1", "repo": repo["id"],
                "loss_before": round(sum(lbs) / len(lbs), 4),
                "loss_after": round(sum(las) / len(las), 4),
            })
            if idx_r % 4 == 0 or idx_r == len(repos):
                print(f"  [{arm_name} v1-wake] {idx_r}/{len(repos)} repos done", flush=True)
        model.gradient_checkpointing_disable()

        # ---- Phase 1 Sleep ----
        if arm_name in ("rem_sleep_wonm", "matched_nrem_ast_gated"):
            ev1 = run_v4_sleep_consolidation(
                model, tok, ctrl, c1_down_snap,
                active_repos=_v4_sleep_inputs(repos, phase="v1"),
                sibling_repos=[],
                wt_bg_ids=bg_ids,
                kl_anchors=kl_anchors,
                mode=arm_name,
                sleep_rank=args.sleep_rank,
                sleep_epochs=args.sleep_epochs,
                sleep_bsz=args.sleep_bsz,
                sleep_lr=args.sleep_lr,
                lambda_kl=args.lambda_kl,
                n_templates_active=args.n_templates_active,
                n_templates_sibling=0,
                active_oversample=1,
                strict_v2=False,
                max_api_tokens=args.max_api_tokens,
                max_dream_tokens=args.max_dream_tokens,
                matched_target_dream_items=rem_dream_budget.get(1),
                matched_rows_by_repo=rem_rows_by_repo.get(1),
                seed=args.seed,
                cycle_idx=1,
                dream_candidates=args.dream_candidates,
                ortho_bases=ortho_bases,
                max_seq_len=args.max_train_tokens,
            )
            if arm_name == "rem_sleep_wonm":
                rem_dream_budget[1] = ev1["total_dream_items"]
                rem_rows_by_repo[1] = ev1["phase_budget"]["dream_rows_by_repo_per_epoch"]
                rem_opt_steps[1] = ev1["n_opt_steps"]
            elif ev1["n_opt_steps"] != rem_opt_steps[1] or ev1["total_dream_items"] != rem_dream_budget[1]:
                raise RuntimeError(
                    f"Phase 1 parity breach: NREM steps={ev1['n_opt_steps']}/items={ev1['total_dream_items']} "
                    f"vs REM steps={rem_opt_steps[1]}/items={rem_dream_budget[1]}"
                )
            del c1_down_snap
            arm_rec["sleep_events"].append(ev1)
            print(
                f"  [{arm_name} Sleep#1] ast_kept={ev1['n_slots_ast_kept']}/{ev1['n_slots_attempted']} | "
                f"items={ev1['total_dream_items']} | steps={ev1['n_opt_steps']} | kl={ev1['kl_anchor_last']:.5f} | {ev1['sleep_sec']}s",
                flush=True,
            )

        p1_det, p1_sum = grade_frozen_tasks("phase1")
        gen1, _ = eval_general(base_he_flags)
        arm_rec["phase1"] = {"summary": p1_sum, "per_repo": p1_det, "general": gen1}
        _save_results(out_path, results)
        print(
            f"[{arm_name} Phase1] unseen={p1_sum['passed']}/{p1_sum['total']} ({p1_sum['pass_pct']}%) | "
            f"imp={p1_sum['import_recall_pct']}% | HE={gen1['humaneval_pct']}% | MMLU={gen1['mmlu_285_pct']}% | KL={gen1['wt_kl']:.5f}",
            flush=True,
        )

        # ---- Phase 2: Wake ONLY the n_repos/2 breaking v2 migrations ----
        if arm_name in ("rem_sleep_wonm", "matched_nrem_ast_gated"):
            ctrl = make_repo_scoped_wonm(model, _make_wake_cfg())
            ctrl.calibrate_background([bg_ids[i : i + 2] for i in range(0, bg_ids.shape[0], 2)])
            c2_down_snap = snapshot_down_weights_cpu([get_mlp_projections(l)[2] for l in layers])
        arm_rec["wake_settings_v2"] = _wake_settings(ctrl)

        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        for mig in migrated_repos:
            n_rolled = ctrl.rollback_repo(mig["id"]) if arm_name == "wake_only" else 0
            lbs, las = [], []
            for inp, lbl, ps, pe in v2_views[mig["id"]]:
                info = ctrl.learn_repo_view(f"{mig['id']}_v2", inp, lbl, prompt_start=ps, prompt_end=pe)
                lbs.append(info["loss_before"])
                las.append(info["loss_after"])
            arm_rec["wake_trace"].append({
                "phase": "v2", "repo": mig["id"], "rolled_back_v1_slots": n_rolled,
                "loss_before": round(sum(lbs) / len(lbs), 4),
                "loss_after": round(sum(las) / len(las), 4),
            })
        model.gradient_checkpointing_disable()

        # ---- Phase 2 Sleep ----
        if arm_name in ("rem_sleep_wonm", "matched_nrem_ast_gated"):
            ev2 = run_v4_sleep_consolidation(
                model, tok, ctrl, c2_down_snap,
                active_repos=_v4_sleep_inputs(migrated_repos, phase="v2"),
                sibling_repos=_v4_sleep_inputs(sibling_repos, phase="v1"),
                wt_bg_ids=bg_ids,
                kl_anchors=kl_anchors,
                mode=arm_name,
                sleep_rank=args.sleep_rank,
                sleep_epochs=args.sleep_epochs,
                sleep_bsz=args.sleep_bsz,
                sleep_lr=args.sleep_lr,
                lambda_kl=args.lambda_kl,
                n_templates_active=args.n_templates_active,
                n_templates_sibling=args.n_templates_sibling,
                active_oversample=2,
                strict_v2=True,
                max_api_tokens=args.max_api_tokens,
                max_dream_tokens=args.max_dream_tokens,
                matched_target_dream_items=rem_dream_budget.get(2),
                matched_rows_by_repo=rem_rows_by_repo.get(2),
                seed=args.seed,
                cycle_idx=2,
                dream_candidates=args.dream_candidates,
                ortho_bases=ortho_bases,
                max_seq_len=args.max_train_tokens,
            )
            if arm_name == "rem_sleep_wonm":
                rem_dream_budget[2] = ev2["total_dream_items"]
                rem_rows_by_repo[2] = ev2["phase_budget"]["dream_rows_by_repo_per_epoch"]
                rem_opt_steps[2] = ev2["n_opt_steps"]
            elif ev2["n_opt_steps"] != rem_opt_steps[2] or ev2["total_dream_items"] != rem_dream_budget[2]:
                raise RuntimeError(
                    f"Phase 2 parity breach: NREM steps={ev2['n_opt_steps']}/items={ev2['total_dream_items']} "
                    f"vs REM steps={rem_opt_steps[2]}/items={rem_dream_budget[2]}"
                )
            del c2_down_snap
            arm_rec["sleep_events"].append(ev2)
            print(
                f"  [{arm_name} Sleep#2] ast_kept={ev2['n_slots_ast_kept']}/{ev2['n_slots_attempted']} | "
                f"items={ev2['total_dream_items']} | steps={ev2['n_opt_steps']} | kl={ev2['kl_anchor_last']:.5f} | {ev2['sleep_sec']}s",
                flush=True,
            )
        else:
            ctrl.remove_wrappers()

        p2_det, p2_sum = grade_frozen_tasks("phase2")
        gen2, _ = eval_general(base_he_flags)
        peaks = [torch.cuda.max_memory_allocated(device)] if device.type == "cuda" else [0]
        for ev in arm_rec["sleep_events"]:
            if ev.get("candidate_cuda_memory"):
                peaks.append(ev["candidate_cuda_memory"]["prior_peak_allocated_bytes"])
        arm_rec.update(
            phase2={"summary": p2_sum, "per_repo": p2_det, "general": gen2},
            sec=round(time.time() - t_arm, 1),
            peak_vram_gb=round(max(peaks) / 1e9, 2),
        )
        arm_outcomes[arm_name] = {
            r["id"]: {"task1": p1_det[r["id"]]["passed"], "task2": p2_det[r["id"]]["passed"]} for r in repos
        }
        print(
            f"[{arm_name} Phase2] total={p2_sum['passed']}/{p2_sum['total']} ({p2_sum['pass_pct']}%) | "
            f"zero_stale={p2_sum.get('v2_zero_stale_pct')}% | HE={gen2['humaneval_pct']}% | "
            f"MMLU={gen2['mmlu_285_pct']}% | KL={gen2['wt_kl']:.5f} | peak={arm_rec['peak_vram_gb']}GB",
            flush=True,
        )
        _save_results(out_path, results)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Exact Parity Audit + Paired Repo-Level & Task-Level Statistical Analysis
    if "rem_sleep_wonm" in results["arms"] and "matched_nrem_ast_gated" in results["arms"]:
        rem_evs = results["arms"]["rem_sleep_wonm"]["sleep_events"]
        nrem_evs = results["arms"]["matched_nrem_ast_gated"]["sleep_events"]
        phase_checks = []
        for c_idx, (re_ev, nr_ev) in enumerate(zip(rem_evs, nrem_evs, strict=True), 1):
            phase_checks.append({
                "cycle": c_idx,
                "ast_gate_both_true": bool(re_ev["ast_gate_enabled"] and nr_ev["ast_gate_enabled"]),
                "ortho_sleep_equal": bool(re_ev["ortho_sleep"] == nr_ev["ortho_sleep"]),
                "slots_attempted_equal": bool(re_ev["n_slots_attempted"] == nr_ev["n_slots_attempted"]),
                "dream_items_equal": bool(re_ev["total_dream_items"] == nr_ev["total_dream_items"]),
                "repo_rows_equal": re_ev["phase_budget"]["dream_rows_by_repo_per_epoch"] == nr_ev["phase_budget"]["dream_rows_by_repo_per_epoch"],
                "opt_steps_equal": bool(re_ev["n_opt_steps"] == nr_ev["n_opt_steps"]),
                "rem_source": re_ev["dream_source"],
                "nrem_source": nr_ev["dream_source"],
            })
        results["parity_audit"] = {
            "passed": all(
                c["ast_gate_both_true"]
                and c["ortho_sleep_equal"]
                and c["slots_attempted_equal"]
                and c["dream_items_equal"]
                and c["repo_rows_equal"]
                and c["opt_steps_equal"]
                and c["rem_source"] == "generic_cross_file_rem"
                and c["nrem_source"] == "wake_seen_nrem_only"
                for c in phase_checks
            ),
            "phases": phase_checks,
        }

    results["paired_statistics"] = compute_paired_v4_statistics(
        arm_outcomes, repo_roles, reference_arm="rem_sleep_wonm", seed=args.seed
    )
    _save_results(out_path, results)
    print(f"=== Saved Powered Sleep-Code v4 results to {out_path} ===", flush=True)
    for cname, comp in results["paired_statistics"].get("paired_comparisons", {}).items():
        rs = comp["repo_clustered_sign_test"]
        mc = comp["task_level_mcnemar_all"]
        ci = comp["repo_cluster_bootstrap_95ci_pp"]
        print(
            f"  [Paired {cname}] repo_sign={rs['repos_favor_ref']}:{rs['repos_favor_cmp']} (p={rs['p_two_sided']:.4g}) | "
            f"task_McNemar={mc['a_only']}:{mc['b_only']} (p={mc['p_two_sided']:.4g}) | "
            f"boot_95CI={ci['mean']:+.1f} pp [{ci['ci95_low']:+.1f}, {ci['ci95_high']:+.1f}]",
            flush=True,
        )
    return 0


# ---------------------------------------------------------------------------
# Fast Offline CPU Self-Test (--self-test)
# ---------------------------------------------------------------------------
def self_test_v4() -> int:
    t0 = time.perf_counter()
    print("=== WONM v2 Powered Sleep-Code v4 Self-Test (24 Repos / 48 Frozen Tasks) ===")

    # 1. Strict 24/24 repo disjointness & zero prompt/template leakage
    audit = audit_v4_disjointness_and_zero_leak(REPOS_V4)
    assert audit["n_repos"] == 24 and audit["n_unique_domains"] == 24
    assert audit["n_unique_eval_tasks"] == 48 and audit["shared_symbols"] == 0
    assert len(select_v4_repos(4)) == 4 and len(select_v4_repos(24)) == 24
    print(
        f"  [PASS 1/7] 24/24 repo disjointness & zero leakage verified "
        f"({audit['n_unique_exported_symbols']} disjoint symbols, 48 unique unseen tasks)"
    )

    # 2. Frozen test SHA-256 sealing & tamper detection
    seal = compute_frozen_test_seal(REPOS_V4)
    assert seal["n_repos"] == 24 and seal["n_frozen_tasks"] == 48
    assert verify_frozen_test_seal(REPOS_V4, seal) is True
    tampered = dict(seal, bundle_sha256="0" * 64)
    assert verify_frozen_test_seal(REPOS_V4, tampered) is False
    print(f"  [PASS 2/7] Frozen test SHA-256 seal verified ({seal['bundle_sha256'][:16]}..., 48 tasks)")

    # 3. Sanitized pytest sandbox: zero env leak, zero private path leak in err_tail, & 48/48 frozen gold PASS!
    os.environ["WONM_V4_CANARY"] = "PRIVATE_CANARY_VALUE"
    try:
        ok_can, err_can = run_repo_pytest_sanitized(
            {},
            "x = 1\n",
            "import os\ndef test_env():\n    assert 'WONM_V4_CANARY' not in os.environ\n",
        )
        assert ok_can, f"Canary leaked: {err_can}"
        ok_fail, err_fail = run_repo_pytest_sanitized({}, "x = 1\n", "def test_boom():\n    assert False\n")
        assert not ok_fail
        assert "/Users/" not in err_fail and "/home/" not in err_fail and "wonm_v4_iso_" not in err_fail
        # Execute ALL 48 frozen unseen gold tasks via real isolated pytest!
        for spec in REPOS_V4:
            ok1, e1 = run_repo_pytest_sanitized(spec["files"], spec["eval_v1_gold"], spec["eval_v1_pytest"])
            assert ok1, f"Frozen Task 1 failed for {spec['id']}: {e1}"
            f2 = spec["v2_files"] if spec["phase2_role"] == "v2_migration" else spec["files"]
            ok2, e2 = run_repo_pytest_sanitized(f2, spec["eval_v2_gold"], spec["eval_v2_pytest"])
            assert ok2, f"Frozen Task 2 failed for {spec['id']}: {e2}"
            if spec["phase2_role"] == "v2_migration":
                # Verify breaking migration: v1 gold MUST fail on v2 repo files & trigger stale symbol check!
                ok_stale, _ = run_repo_pytest_sanitized(spec["v2_files"], spec["eval_v1_gold"], spec["eval_v2_pytest"])
                assert not ok_stale, f"v1 gold unexpectedly passed v2 test on {spec['id']}"
                assert len(has_stale_symbols(spec["eval_v1_gold"], spec["stale_v1_symbols"])) > 0
    finally:
        os.environ.pop("WONM_V4_CANARY", None)
    print("  [PASS 3/7] Sanitized pytest sandbox verified (48/48 frozen gold PASS, 12/12 breaking v2, 0 path/env leaks)")

    # 4. Fail-closed AST + signature + Qwen3 <think> rejection + dual-EOS resolution across all 24 repos
    for spec in REPOS_V4:
        api_v1 = spec["atomic_views"][0][1]
        ok_g1, why_g1, _ = verify_dream_v4_ast_and_think(spec["eval_v1_gold"], spec["id"], api_v1)
        assert ok_g1 and why_g1 == "ok", f"AST gate rejected v1 gold on {spec['id']}: {why_g1}"
        ok_th, why_th, _ = verify_dream_v4_ast_and_think("<think>plan</think>\n" + spec["eval_v1_gold"], spec["id"], api_v1)
        assert (not ok_th) and why_th == "thinking_tag_leak"
        api_v2 = spec["v2_atomic_views"][0][1] if spec["phase2_role"] == "v2_migration" else api_v1
        ok_g2, why_g2, _ = verify_dream_v4_ast_and_think(spec["eval_v2_gold"], spec["id"], api_v2)
        assert ok_g2 and why_g2 == "ok", f"AST gate rejected v2 gold on {spec['id']}: {why_g2}"

    class _DualEosTok:
        eos_token_id = 151645
        unk_token_id = 0
        def convert_tokens_to_ids(self, s: str) -> int:
            return {"<|im_end|>": 151645, "<|endoftext|>": 151643}.get(s, 0)

    eos_list = resolve_eos_token_ids(type("M", (), {"generation_config": type("G", (), {"eos_token_id": [151645, 151643]})()})(), _DualEosTok())
    assert eos_list == [151645, 151643]
    print("  [PASS 4/7] AST/signature verifier (48/48 gold PASS), <think> rejection, and Qwen3 dual-EOS verified")

    # 5 & 6. Atomic rollback + exact CPU parity between rem_sleep_wonm and matched_nrem_ast_gated (with Ortho P_perp!)
    from fast_wonm_kernel import SyntheticSwiGLULM, WONMConfig

    torch.manual_seed(17)
    syn = SyntheticSwiGLULM(vocab=64, d_model=16, d_ff=48, n_layers=3)
    wt_bg = torch.randint(0, 64, (4, 12))
    cfg = WONMConfig(top_k=6, step_scale=0.35, steps_per_example=2, alloc_policy="per_layer")
    bases = _build_background_bases(syn, wt_bg, rank=4)
    kl_ancs = cache_topk_anchor_logprobs(syn, wt_bg[:2], top_k_vocab=16)

    spec0 = REPOS_V4[0]
    card0 = spec0["atomic_views"][0][1]
    good_code0 = spec0["eval_v1_gold"]
    x_ce = torch.randint(0, 64, (1, 16))
    y_ce = x_ce.clone()
    y_ce[:, :6] = -100

    class _CpuMockTok:
        eos_token = "</s>"
        eos_token_id = 1
        pad_token_id = 0
        padding_side = "right"
        chat_template = None

        def __init__(self, reply_seq: list[str]):
            self._replies = iter(reply_seq)

        def _enc(self, s: str) -> list[int]:
            return [2 + (ord(c) % 60) for c in s[:48]] or [2]

        def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
            return self._enc(s)

        def decode(self, ids, skip_special_tokens: bool = True) -> str:
            return next(self._replies) if len(ids) else ""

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

    def _syn_gen(self, input_ids: torch.Tensor, max_new_tokens: int = 4, **_kw) -> torch.Tensor:
        suffix = input_ids.new_tensor([2, 1]).expand(input_ids.shape[0], -1)
        return torch.cat([input_ids, suffix], dim=1)

    syn.generate = _syn_gen.__get__(syn, type(syn))
    base_sd = {k: v.detach().clone() for k, v in syn.state_dict().items()}

    # 5. Fault rollback test
    ctrl_f = make_repo_scoped_wonm(syn, cfg)
    ctrl_f.calibrate_background([wt_bg[i : i + 2] for i in range(0, 4, 2)])
    down_snap = snapshot_down_weights_cpu([get_mlp_projections(l)[2] for l in get_decoder_layers(syn)])
    ctrl_f.learn_repo_view(spec0["id"], x_ce, y_ce, prompt_start=0, prompt_end=6)
    post_wake_sd = {k: v.detach().clone() for k, v in syn.state_dict().items()}
    ctok_f = _CpuMockTok([card0, good_code0, good_code0, good_code0, good_code0])
    caught = False
    try:
        run_v4_sleep_consolidation(
            syn, ctok_f, ctrl_f, down_snap, _v4_sleep_inputs([spec0], phase="v1"), [],
            wt_bg, kl_ancs, mode="rem_sleep_wonm", sleep_rank=4, sleep_epochs=2, sleep_bsz=2,
            sleep_lr=1e-2, lambda_kl=2.0, n_templates_active=2, dream_candidates=2,
            ortho_bases=bases, max_api_tokens=4, max_dream_tokens=4, _fault_inject_after_step=1,
        )
    except RuntimeError as exc:
        caught = "Injected fault" in str(exc)
    assert caught and all(torch.equal(p, post_wake_sd[k]) for k, p in syn.state_dict().items())
    print("  [PASS 5/7] Atomic Sleep rollback restored exact bitwise post-Wake weights")

    # 6. Exact parity check: rem_sleep_wonm vs matched_nrem_ast_gated (same Ortho P_perp, AST gate, slots, rows, steps!)
    syn.load_state_dict(base_sd)
    ctrl_r = make_repo_scoped_wonm(syn, cfg)
    ctrl_r.calibrate_background([wt_bg[i : i + 2] for i in range(0, 4, 2)])
    down_snap_r = snapshot_down_weights_cpu([get_mlp_projections(l)[2] for l in get_decoder_layers(syn)])
    ctrl_r.learn_repo_view(spec0["id"], x_ce, y_ce, prompt_start=0, prompt_end=6)
    ctok_r = _CpuMockTok([card0, good_code0, good_code0, "<think>leak</think>", good_code0, good_code0])
    ev_rem = run_v4_sleep_consolidation(
        syn, ctok_r, ctrl_r, down_snap_r, _v4_sleep_inputs([spec0], phase="v1"), [],
        wt_bg, kl_ancs, mode="rem_sleep_wonm", sleep_rank=4, sleep_epochs=3, sleep_bsz=2,
        sleep_lr=1e-2, lambda_kl=2.0, n_templates_active=2, dream_candidates=2,
        ortho_bases=bases, max_api_tokens=4, max_dream_tokens=4,
    )
    assert ev_rem["ast_gate_enabled"] is True and ev_rem["ortho_sleep"] is True
    assert ev_rem["reject_reasons"].get("thinking_tag_leak") == 1
    assert ev_rem["n_slots_ast_kept"] == 2 and int((ctrl_r.usage_count > 0).sum().item()) == 0

    syn.load_state_dict(base_sd)
    ctrl_n = make_repo_scoped_wonm(syn, cfg)
    ctrl_n.calibrate_background([wt_bg[i : i + 2] for i in range(0, 4, 2)])
    down_snap_n = snapshot_down_weights_cpu([get_mlp_projections(l)[2] for l in get_decoder_layers(syn)])
    ctrl_n.learn_repo_view(spec0["id"], x_ce, y_ce, prompt_start=0, prompt_end=6)
    ctok_n = _CpuMockTok([card0, good_code0, good_code0, "bad syntax :::", good_code0, good_code0])
    ev_nrem = run_v4_sleep_consolidation(
        syn, ctok_n, ctrl_n, down_snap_n, _v4_sleep_inputs([spec0], phase="v1"), [],
        wt_bg, kl_ancs, mode="matched_nrem_ast_gated", sleep_rank=4, sleep_epochs=3, sleep_bsz=2,
        sleep_lr=1e-2, lambda_kl=2.0, n_templates_active=2, dream_candidates=2,
        matched_target_dream_items=ev_rem["total_dream_items"],
        ortho_bases=bases, max_api_tokens=4, max_dream_tokens=4,
    )
    assert ev_nrem["ast_gate_enabled"] is True and ev_nrem["ortho_sleep"] is True
    assert ev_nrem["dream_source"] == "wake_seen_nrem_only" and ev_rem["dream_source"] == "generic_cross_file_rem"
    assert ev_nrem["n_slots_attempted"] == ev_rem["n_slots_attempted"] == 2
    assert ev_nrem["total_dream_items"] == ev_rem["total_dream_items"]
    assert ev_nrem["n_opt_steps"] == ev_rem["n_opt_steps"] > 0
    assert int((ctrl_n.usage_count > 0).sum().item()) == 0
    print(
        f"  [PASS 6/7] Exact REM vs matched_nrem_ast_gated parity verified "
        f"(items={ev_nrem['total_dream_items']}, steps={ev_nrem['n_opt_steps']}, ortho=True, ast_gate=True, 100% wipe)"
    )

    # 7. Exact paired 24-repo cluster statistics verification
    roles = {r["id"]: r["phase2_role"] for r in REPOS_V4}
    syn_out = {
        "rem_sleep_wonm": {r["id"]: {"task1": True, "task2": True} for r in REPOS_V4},
        "matched_nrem_ast_gated": {r["id"]: {"task1": False, "task2": False} for r in REPOS_V4},
    }
    stats = compute_paired_v4_statistics(syn_out, roles, n_boot=2000, seed=42)
    cmp = stats["paired_comparisons"]["rem_sleep_wonm_vs_matched_nrem_ast_gated"]
    assert abs(cmp["repo_clustered_sign_test"]["p_two_sided"] - (2.0 / (2**24))) < 1e-15
    assert cmp["task_level_mcnemar_all"]["a_only"] == 48 and cmp["task_level_mcnemar_all"]["b_only"] == 0
    assert cmp["repo_cluster_bootstrap_95ci_pp"]["mean"] == 100.0
    print(
        f"  [PASS 7/7] Exact 24-repo cluster sign test (p={cmp['repo_clustered_sign_test']['p_two_sided']:.2e}), "
        f"48-task McNemar, and block-bootstrap verified"
    )
    print(f"=== POWERED SLEEP-CODE v4 SELF-TEST PASS (7/7) in {time.perf_counter() - t0:.2f}s ===")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description="WONM v2 Powered Sleep-Code v4: 24 Disjoint Repos x 2 Frozen Unseen Pytest Tasks = 48 Tasks"
    )
    ap.add_argument("--self-test", action="store_true", help="Run 7/7 offline CPU & 48-task pytest verification")
    ap.add_argument("--model", type=str, default="Qwen/Qwen3-4B")
    ap.add_argument("--n-repos", type=int, default=24, help="Even number of disjoint repos in [2, 24] (4=pilot, 24=full)")
    ap.add_argument("--arms", type=str, default=",".join(V4_CANONICAL_ARMS))
    ap.add_argument("--workdir", type=str, default=str(_SCRIPT_DIR))
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--n-humaneval", type=int, default=40)
    ap.add_argument("--view-k", type=int, default=512)
    ap.add_argument("--wonm-scale", type=float, default=0.45)
    ap.add_argument("--wonm-max-lr", type=float, default=0.80)
    ap.add_argument("--wonm-steps", type=int, default=16)
    ap.add_argument("--stop-loss", type=float, default=0.012)
    ap.add_argument("--sleep-rank", type=int, default=64)
    ap.add_argument("--sleep-epochs", type=int, default=10)
    ap.add_argument("--sleep-bsz", type=int, default=6)
    ap.add_argument("--sleep-lr", type=float, default=2e-4)
    ap.add_argument("--lambda-kl", type=float, default=5.0)
    ap.add_argument("--no-ortho-sleep", action="store_true", help="Disable Ortho-Sleep P_perp (default: enabled on both Sleep arms)")
    ap.add_argument("--ortho-rank", type=int, default=64)
    ap.add_argument("--ortho-ridge", type=float, default=0.01)
    ap.add_argument("--n-templates-active", type=int, default=4)
    ap.add_argument("--n-templates-sibling", type=int, default=2)
    ap.add_argument("--dream-candidates", type=int, choices=(2, 3), default=2)
    ap.add_argument("--max-train-tokens", type=int, default=1024)
    ap.add_argument("--max-api-tokens", type=int, default=448)
    ap.add_argument("--max-dream-tokens", type=int, default=448)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.self_test:
        return self_test_v4()
    return run_gpu_benchmark(args)


if __name__ == "__main__":
    raise SystemExit(main())
