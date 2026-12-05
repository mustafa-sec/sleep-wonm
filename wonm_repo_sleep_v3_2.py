#!/usr/bin/env python3
"""
WONM v2 Pillar 3B (v3.2 Hardened): Sleep-Consolidated Multi-File Continual Coding
(`wonm_repo_sleep_v3_2.py`)
==================================================================================

Extends v3.1 while retaining its Wake corpus, phase protocol, target-only
cross-entropy, gradient checkpointing, and sanitized pytest subprocess grader.

Schema Sleep validates imports, callable signatures, and statically resolved
attributes using only the greedy Wake-recalled API card. Each generic template
gets a greedy completion followed by sampled retries as needed. The first
passing completion is retained. Sleep receives Wake prompt text without the
reference answers, repo files, or tests. Templates interpolate the repo ID.

NREM matches realized dream rows and optimizer steps independently per phase.
Fixed epochs prevent arm-specific early stopping. Generation and training
token counts can differ. Optional orthogonal Sleep applies the same immutable
background-calibrated ridge projection to both Sleep arms for MLP targets.

The KL anchor uses the exact coarsened top-K plus residual partition. The
merge validates finite results in row blocks and rolls back touched weights
on failure. No GPU-memory or benchmark claims follow from the CPU fixtures.

CPU Self-Test (verifies all 7 hardening invariants + zero leakage + isolated pytest):
  python3 wonm_repo_sleep_v3_2.py --self-test

GPU Run:
  python3 wonm_repo_sleep_v3_2.py --model Qwen/Qwen3-4B --methods schema_sleep_code,nrem_sleep_code,wake_only_wonm --workdir .
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from contextlib import ExitStack, nullcontext
from uuid import uuid4
import gc
import hashlib
import inspect
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from wonm_repo_bench_v2 import (  # noqa: E402
    MIGRATIONS_V2,
    REPOS_V1,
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
from rem_sleep_2hop import cache_topk_anchor_logprobs, coarsened_log_probs
from wonm_sleep_v2 import (  # noqa: E402
    _LowRankLinearAdapter,
    get_decoder_layers,
    get_mlp_projections,
    measure_bg_energy,
    snapshot_down_weights_cpu,
)


# ---------------------------------------------------------------------------
# Generic, 100% Repo-Agnostic Coding Templates for Self-Context-Distillation Sleep
# (Parameterized SOLELY by `{repo}`; verified zero-leakage by --self-test!)
# ---------------------------------------------------------------------------
GENERIC_SCHEMA_TEMPLATES: list[str] = [
    (
        "Using the `{repo}` repository, write a Python function `demo_basic_workflow(items)` "
        "that imports the core classes, data models, and exceptions from their exact submodules, "
        "instantiates the primary class, processes `items`, handles each custom exception cleanly, "
        "and returns a summary dictionary."
    ),
    (
        "Using the `{repo}` repository, write a Python function `process_records_safely(instance, records)` "
        "that uses the repository's data models and primary methods to apply each record to `instance`, "
        "counts successes and caught custom errors separately, and returns a result dictionary."
    ),
    (
        "Using the `{repo}` repository, write a Python function `build_and_query_state(config, entries, queries)` "
        "that constructs the repository's primary object from `config`, ingests `entries` while catching "
        "every custom exception, evaluates `queries`, and returns a dict with counts and query outputs."
    ),
    (
        "Using the `{repo}` repository, write a Python function `validate_and_summarize(inputs)` "
        "that imports all relevant classes, dataclasses, and exceptions from their exact submodules, "
        "runs the main lifecycle operations on `inputs`, catches invalid or failing cases cleanly, "
        "and returns a structured report dictionary."
    ),
    (
        "Using the `{repo}` repository, write a Python function `run_strict_pipeline(engine, batch)` "
        "that executes the repository's core operations inside try/except handlers for every custom "
        "error class, skips or rolls back failing entries cleanly, and returns a status dictionary."
    ),
    (
        "Using the `{repo}` repository, write a Python function `inspect_and_collect(target, keys)` "
        "that uses the repository's models and query/inspection methods to look up each key in `keys`, "
        "catches custom errors cleanly without crashing, and returns a dictionary of results."
    ),
    (
        "Using the `{repo}` repository, write a Python function `audit_operations(init_arg, operations)` "
        "that creates a fresh instance of the repository's main class, invokes its primary methods with "
        "explicit keyword arguments on model objects, tracks error counts by custom exception type, "
        "and returns a summary dict."
    ),
    (
        "Using the `{repo}` repository, write a Python helper module `verify_api_usage(sample_inputs)` "
        "that explicitly demonstrates every exact submodule import (`from {repo}.<submodule> import ...`), "
        "every model dataclass constructor, every primary method call, and try/except handlers for "
        "every custom exception."
    ),
]

API_PARAPHRASE_QUESTIONS: list[str] = [
    (
        "List every exact Python submodule import (`from {repo}.<submodule> import ...`) "
        "and all class, dataclass, method, and exception signatures for `{repo}`."
    ),
    (
        "Write a concise Python API reference showing all exact submodule imports, constructors, "
        "methods, and custom exceptions in the `{repo}` package."
    ),
]


# ---------------------------------------------------------------------------
# Hardened Minimal-Environment Subprocess Graders (No `os.environ.copy()`!)
# ---------------------------------------------------------------------------
def _build_sanitized_subprocess_env(root: Path) -> dict[str, str]:
    """
    Construct a minimal sanitized environment for isolated candidate execution:
      - NEVER copies parent `os.environ` (prevents credential / secret / PYTHONPATH leaks!)
      - Preserves ONLY `PATH` (+ Windows runtime vars `SYSTEMROOT`/`COMSPEC`/`WINDIR` when `nt`)
      - Pins `PYTHONPATH` strictly to `str(root)`, disables bytecode & user site-packages,
        and confines temp/home directories inside `root`.
    """
    env: dict[str, str] = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONPATH": str(root),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "HOME": str(root),
        "TMPDIR": str(root),
        "TEMP": str(root),
        "TMP": str(root),
    }
    if os.name == "nt":
        for win_k in ("SYSTEMROOT", "COMSPEC", "WINDIR"):
            if win_k in os.environ:
                env[win_k] = os.environ[win_k]
    return env


def run_repo_pytest_isolated(
    repo_files: dict[str, str],
    candidate_code: str,
    pytest_source: str,
    timeout_sec: float = 8.0,
) -> tuple[bool, str]:
    """Materialize a multi-file repository in a temp directory and run pytest under a sanitized env."""
    with tempfile.TemporaryDirectory(prefix="wonm_repo_iso_") as tmpd:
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
                [sys.executable, "-m", "pytest", "-q", "--tb=short", "test_eval.py"],
                cwd=str(root),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            ok = proc.returncode == 0
            out = (proc.stdout + "\n" + proc.stderr).strip()
            return ok, out[-1200:]
        except subprocess.TimeoutExpired:
            return False, "TIMEOUT"
        except Exception as exc:
            return False, f"EXEC_ERR: {exc}"


def run_humaneval_test_isolated(
    prompt: str,
    completion: str,
    test_code: str,
    entry_point: str,
    timeout_sec: float = 4.0,
) -> bool:
    """Grade one HumanEval completion in a sanitized minimal-env subprocess."""
    code = extract_python_code(completion, preserve_leading_indent=True)
    if not code.strip():
        return False
    if f"def {entry_point}" in code:
        imports = "\n".join(ln for ln in prompt.splitlines() if ln.startswith(("from ", "import ")))
        full_src = f"{imports}\n\n{code}\n\n{test_code}\n\ncheck({entry_point})\n"
    else:
        full_src = f"{prompt}{code}\n\n{test_code}\n\ncheck({entry_point})\n"
    with tempfile.TemporaryDirectory(prefix="wonm_he_iso_") as tmpd:
        root = Path(tmpd)
        p = root / "run_he.py"
        p.write_text(full_src, encoding="utf-8")
        env = _build_sanitized_subprocess_env(root)
        try:
            proc = subprocess.run(
                [sys.executable, str(p)],
                cwd=str(root),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            return proc.returncode == 0
        except Exception:
            return False


# ---------------------------------------------------------------------------
# Exact Coarsened Top-K + Other-Mass KL Divergence (Guaranteed >= 0 by DPI!)
# ---------------------------------------------------------------------------
def exact_coarsened_topk_kl(
    stu_logits: torch.Tensor,
    anc_idx: torch.Tensor,
    anc_lp: torch.Tensor,
    has_other: bool,
) -> torch.Tensor:
    """KL on the top-K plus residual partition, bounded by full KL via DPI."""
    student_lp = coarsened_log_probs(stu_logits.float(), anc_idx, has_other)
    return F.kl_div(student_lp, anc_lp, reduction="none", log_target=True).sum(-1).mean()


# ---------------------------------------------------------------------------
# Memory-Exact Target-Only Masked Cross-Entropy (Saves >800 MB VRAM on 4B!)
# ---------------------------------------------------------------------------
def _fast_masked_ce_loss(
    model: nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """
    Exact cross-entropy loss computing `lm_head` ONLY on supervised target positions
    (`labels[:, 1:] != -100`), avoiding materializing `[1, T_full, vocab_size]` logits
    for masked prompt tokens while remaining mathematically identical to full CE.
    Falls back cleanly to `model(input_ids=..., labels=...).loss` for custom models.
    """
    cfg = getattr(model, "config", None)
    softcap = getattr(cfg, "final_logit_softcapping", None) if cfg is not None else None
    base_m = getattr(model, "model", None)
    lm_head = getattr(model, "lm_head", None)
    if softcap is None and base_m is not None and lm_head is not None and hasattr(base_m, "forward"):
        try:
            base_out = base_m(input_ids=input_ids, use_cache=False)
            h = getattr(base_out, "last_hidden_state", None)
            if h is not None and h.dim() == 3:
                shift_lbl = labels[:, 1:]
                valid = shift_lbl != -100
                if bool(valid.any().item()):
                    h_sup = h[:, :-1, :][valid]
                    t_sup = shift_lbl[valid]
                    logits_sup = lm_head(h_sup).float()
                    return F.cross_entropy(logits_sup, t_sup)
        except TypeError:
            pass
    return model(input_ids=input_ids, labels=labels, use_cache=False).loss


# ---------------------------------------------------------------------------
# Explicit Tokenizer-Boundary-Safe Sequence Construction (`p_ids + target_ids`)
# ---------------------------------------------------------------------------
def build_boundary_safe_pair(
    tok,
    prompt_text: str,
    target_text: str,
    max_seq_len: int = 1024,
    *, telemetry: Optional[dict] = None,
) -> Optional[tuple[torch.Tensor, torch.Tensor, int]]:
    """
    Constructs `(input_ids, labels, prompt_len)` via explicit `p_ids + target_ids`
    token-ID concatenation so BPE merges at the prompt/target seam can NEVER shift
    the `-100` prompt mask boundary.
    """
    t_clean = target_text.strip()
    info = {} if telemetry is None else telemetry
    p_ids = list(tok(prompt_text, add_special_tokens=False).input_ids)
    t_ids = list(tok(t_clean, add_special_tokens=False).input_ids)
    eos_id = getattr(tok, "eos_token_id", None)
    if isinstance(eos_id, (list, tuple)):
        eos_id = next(iter(eos_id), None)
    if eos_id is not None:
        eos_ids = [int(eos_id)]
    else:
        eos = getattr(tok, "eos_token", None)
        eos_ids = list(tok(eos, add_special_tokens=False).input_ids) if eos else []

    target_ids = t_ids + eos_ids
    reason = None
    if not eos_ids:
        reason = "missing_terminator"
    elif not p_ids or not t_clean or not t_ids:
        reason = "empty_pair"
    elif len(p_ids) + len(target_ids) > max_seq_len:
        reason = "complete_target_over_budget"
    info.update(prompt_tokens=len(p_ids), original_supervised_tokens=len(target_ids),
                retained_supervised_tokens=0 if reason else len(target_ids),
                token_budget=max_seq_len, token_rejection_reason=reason)
    if reason:
        return None
    f_ids = p_ids + target_ids

    # Explicit boundary invariant verification
    assert f_ids[: len(p_ids)] == p_ids, "Prompt token boundary alignment failed!"
    inp = torch.tensor([f_ids], dtype=torch.long)
    lbl = inp.clone()
    lbl[:, : len(p_ids)] = -100
    return inp, lbl, len(p_ids)


# ---------------------------------------------------------------------------
# Fail-Closed Unsupervised Internal Self-Consistency Verification
# ---------------------------------------------------------------------------
def extract_declared_symbols_from_recalled_api(recalled_api: str, repo_id: str) -> dict[str, set[str]]:
    """
    Parse ONLY the model's OWN recalled API card (`recalled_api`) to extract:
      - `submodules`: mapping `repo_id.submod -> {Symbol, ...}`
      - `all_symbols`: flat set of all imported/declared symbol identifiers
    Zero access to ground-truth repo files!
    """
    code = extract_python_code(recalled_api, preserve_leading_indent=False)
    submodules: dict[str, set[str]] = {}
    all_symbols: set[str] = set()
    try:
        tree = ast.parse(code)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and not node.level and node.module:
                mod = node.module
                if mod == repo_id or mod.startswith(f"{repo_id}."):
                    bucket = submodules.setdefault(mod, set())
                    for alias in node.names:
                        if alias.name != "*":
                            bucket.add(alias.name)
                            all_symbols.add(alias.name)
    except SyntaxError:
        for ln in code.splitlines():
            m = re.match(rf"^\s*from\s+({re.escape(repo_id)}(?:\.[A-Za-z0-9_]+)*)\s+import\s+(.+)$", ln)
            if m:
                mod = m.group(1)
                names = [p.strip().split(" as ")[0].strip() for p in m.group(2).split(",")]
                bucket = submodules.setdefault(mod, set())
                for n in names:
                    if re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", n):
                        bucket.add(n)
                        all_symbols.add(n)
    return {"submodules": submodules, "all_symbols": all_symbols}


def verify_dream_self_consistency(dream_code: str, repo_id: str, recalled_api: str) -> tuple[bool, str]:
    """
    100% unsupervised, FAIL-CLOSED self-consistency gate on a generated Sleep dream:
      1. Must parse cleanly as valid Python via `ast.parse`.
      2. Must define at least one function (`ast.FunctionDef`) and be non-trivial.
      3. `recalled_api` MUST declare at least one `{repo_id}` symbol. An empty `dec_all`
         fails closed with `(False, "empty_recalled_api")` (never bypasses!).
      4. Must import at least one symbol from `{repo_id}` (or `{repo_id}.<submodule>`).
      5. Every symbol imported from `{repo_id}` (or its submodules) in `dream_code`
         must exist in `recalled_api` and match the recalled submodule mapping.
    """
    if not dream_code or len(dream_code.strip()) < 40:
        return False, "too_short"
    try:
        tree = ast.parse(dream_code)
    except SyntaxError:
        return False, "syntax_err"

    has_fn = any(isinstance(n, ast.FunctionDef) for n in ast.walk(tree))
    if not has_fn:
        return False, "no_fn"

    declared = extract_declared_symbols_from_recalled_api(recalled_api, repo_id)
    dec_submods: dict[str, set[str]] = declared["submodules"]
    dec_all: set[str] = declared["all_symbols"]

    # The recalled card must declare at least one repository symbol.
    if not dec_all:
        return False, "empty_recalled_api"

    repo_imports = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level:
            # An independently generated solution has no package-relative context.
            return False, "relative_import"
        if isinstance(node, ast.Import):
            for alias in node.names:
                mod = alias.name
                if mod == repo_id or mod.startswith(repo_id + "."):
                    if mod != repo_id and mod not in dec_submods:
                        return False, f"unknown_submod:{mod}"
                    repo_imports += 1
        if isinstance(node, ast.ImportFrom) and node.module:
            mod = node.module
            if mod == repo_id or mod.startswith(f"{repo_id}."):
                for alias in node.names:
                    sym = alias.name
                    if sym == "*":
                        return False, "wildcard_import"
                    repo_imports += 1
                    if sym not in dec_all:
                        return False, f"hallucinated_sym:{sym}"
                    if mod not in dec_submods:
                        return False, f"unknown_submod:{mod}"
                    if sym not in dec_submods[mod]:
                        return False, f"wrong_submod:{mod}.{sym}"
    if repo_imports == 0:
        return False, "no_repo_import"
    return True, "ok"


def _signature(args: ast.arguments, skip_receiver: bool = False) -> inspect.Signature:
    positional = args.posonlyargs + args.args
    default_offset = len(positional) - len(args.defaults)
    params = []
    for i, arg in enumerate(positional):
        kind = inspect.Parameter.POSITIONAL_ONLY if i < len(args.posonlyargs) else inspect.Parameter.POSITIONAL_OR_KEYWORD
        params.append(inspect.Parameter(arg.arg, kind, default=None if i >= default_offset else inspect.Parameter.empty))
    if args.vararg:
        params.append(inspect.Parameter(args.vararg.arg, inspect.Parameter.VAR_POSITIONAL))
    for arg, default in zip(args.kwonlyargs, args.kw_defaults):
        params.append(inspect.Parameter(arg.arg, inspect.Parameter.KEYWORD_ONLY,
                                        default=None if default is not None else inspect.Parameter.empty))
    if args.kwarg:
        params.append(inspect.Parameter(args.kwarg.arg, inspect.Parameter.VAR_KEYWORD))
    return inspect.Signature(params[1:] if skip_receiver else params)


def _type_name(node: Optional[ast.expr]) -> Optional[str]:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value if node.value.isidentifier() else None
    return node.id if isinstance(node, ast.Name) else None


def _return_shape(node):
    if isinstance(node, ast.Subscript) and _type_name(node.value) in {"list", "List", "Sequence"}:
        item = _type_name(node.slice)
        return (item,) if item else None
    return _type_name(node)


def recalled_contract(card: str, symbols: set[str]):
    """Parse import-backed declarations and v3.1 comment-style API cards without executing them."""
    calls, methods, fields = {}, {}, {}
    constructors = {}
    compact_types = set()
    explicit_types = set()
    code = extract_python_code(card, preserve_leading_indent=False)
    try:
        tree = ast.parse(code)
    except SyntaxError:
        tree = ast.Module(body=[], type_ignores=[])

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in symbols:
            calls[node.name] = (_signature(node.args), _return_shape(node.returns))
        if not isinstance(node, ast.ClassDef) or node.name not in symbols:
            continue
        explicit_types.add(node.name)
        fields[node.name] = set()
        model_fields = []
        for member in node.body:
            if isinstance(member, ast.Assign):
                fields[node.name].update(target.id for target in member.targets if isinstance(target, ast.Name))
            if isinstance(member, ast.AnnAssign) and isinstance(member.target, ast.Name):
                fields[node.name].add(member.target.id)
                model_fields.append(inspect.Parameter(member.target.id, inspect.Parameter.POSITIONAL_OR_KEYWORD,
                                                     default=None if member.value is not None else inspect.Parameter.empty))
            if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                static = any(isinstance(d, ast.Name) and d.id == "staticmethod" for d in member.decorator_list)
                prop = any(isinstance(d, ast.Name) and d.id == "property" for d in member.decorator_list)
                if prop:
                    fields[node.name].add(member.name)
                else:
                    methods[node.name, member.name] = (_signature(member.args, not static), _return_shape(member.returns))
                if member.name == "__init__":
                    constructors[node.name] = methods[node.name, member.name][0]
                    for child in ast.walk(member):
                        if isinstance(child, ast.Attribute) and isinstance(child.ctx, ast.Store):
                            if isinstance(child.value, ast.Name) and child.value.id == "self":
                                fields[node.name].add(child.attr)
        is_dataclass = any(isinstance(d, ast.Name) and d.id == "dataclass" for d in node.decorator_list)
        if is_dataclass and node.name not in constructors:
            constructors[node.name] = inspect.Signature(model_fields)

    owner = None
    for line in code.splitlines():
        match = re.match(r"^\s*#\s*(\.?[A-Za-z_]\w*)(\s*\(.*)\s*$", line)
        if not match:
            continue
        name, tail = match.groups()
        try:
            header = tail.split("#", 1)[0].strip().rstrip(":")
            node = ast.parse(f"def parsed{header}: ...").body[0]
            signature = _signature(node.args)
        except (SyntaxError, ValueError):
            if not name.startswith("."):
                owner = None
            continue
        if name.startswith(".") and owner:
            methods[owner, name[1:]] = (signature, _return_shape(node.returns))
        elif not name.startswith("."):
            owner = None
            if name in symbols and name[0].isupper():
                owner = name
                constructors[name] = signature
                compact_types.add(name)
                fields.setdefault(name, set()).update(re.findall(r"\battribute\s+\.(\w+)", tail))
            elif name in symbols:
                calls[name] = (signature, _return_shape(node.returns))

    # Compact cards describe record fields with the model constructor header.
    returned_types = {
        ret[0] if isinstance(ret, tuple) else ret
        for _, ret in (*calls.values(), *methods.values()) if ret
    }
    for name, signature in constructors.items():
        calls[name] = (signature, name)
        if (name in returned_types and name in compact_types - explicit_types
                and not any(owner == name for owner, _ in methods)):
            fields.setdefault(name, set()).update(signature.parameters)
    return calls, methods, fields


class _ContractError(ValueError):
    pass


def verify_signature_consistency(dream_code: str, repo_id: str, recalled_api: str, *, coverage=None) -> tuple[bool, str]:
    """Check statically resolved repo calls and attributes against the recalled card."""
    stats = {} if coverage is None else coverage
    stats.update(verified_repo_calls=0, unresolved_receiver_calls=0, coverage="unverified")
    ok, why = verify_dream_self_consistency(dream_code, repo_id, recalled_api)
    if not ok:
        return ok, why
    declared = extract_declared_symbols_from_recalled_api(recalled_api, repo_id)
    symbols = declared["all_symbols"]
    try:
        calls, methods, fields = recalled_contract(recalled_api, symbols)
    except (KeyError, ValueError):
        return False, "invalid_recalled_signature"
    tree = ast.parse(dream_code)
    aliases = {}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module and (
            node.module == repo_id or node.module.startswith(repo_id + ".")
        ):
            aliases.update((a.asname or a.name, a.name) for a in node.names)

    class Checker(ast.NodeVisitor):
        def __init__(self):
            self.types = {}
            self.aliases = aliases.copy()
            self.verified = set()
            self.unresolved = set()
            self.modules = {}
            self.external = set()

        def visit_Import(self, node):
            for alias in node.names:
                local = alias.asname or alias.name.split(".")[0]
                self.types.pop(local, None)
                self.aliases.pop(local, None)
                self.modules.pop(local, None)
                self.external.discard(local)
                if alias.name.split(".")[0] == repo_id:
                    self.modules[local] = alias.name if alias.asname else repo_id
                else:
                    self.external.add(local)

        def module_path(self, node):
            if isinstance(node, ast.Name):
                return self.modules.get(node.id)
            if isinstance(node, ast.Attribute):
                prefix = self.module_path(node.value)
                if prefix:
                    return prefix + "." + node.attr
            return None

        def visit_ImportFrom(self, node):
            is_repo = node.level == 0 and node.module and (
                node.module == repo_id or node.module.startswith(repo_id + ".")
            )
            for alias in node.names:
                local = alias.asname or alias.name
                self.types.pop(local, None)
                self.modules.pop(local, None)
                self.external.discard(local)
                self.aliases[local] = alias.name if is_repo else None
                if is_repo and node.module + "." + alias.name in declared["submodules"]:
                    self.modules[local] = node.module + "." + alias.name
                    self.aliases[local] = None
                elif not is_repo:
                    self.external.add(local)

        def known_external(self, node):
            if isinstance(node, (ast.Constant, ast.Dict, ast.List, ast.Set, ast.Tuple)):
                return True
            if isinstance(node, ast.Name):
                return node.id in self.external
            if isinstance(node, ast.Attribute):
                return self.known_external(node.value)
            if isinstance(node, ast.Call):
                return self.known_external(node.func)
            return False

        def resolve(self, node):
            if isinstance(node, ast.Name):
                return self.types.get(node.id)
            if isinstance(node, ast.Call):
                return self.check_call(node)
            if isinstance(node, ast.Subscript):
                shape = self.resolve(node.value)
                if isinstance(shape, tuple):
                    return shape if isinstance(node.slice, ast.Slice) else shape[0]
            return None

        def check_call(self, node):
            contract = None
            if isinstance(node.func, ast.Name):
                name = self.aliases.get(node.func.id)
                if name is not None:
                    contract = calls.get(name)
                    if contract is None:
                        raise _ContractError("unrecalled_call_signature")
            elif isinstance(node.func, ast.Attribute):
                module = self.module_path(node.func.value)
                owner = self.resolve(node.func.value)
                if module:
                    if node.func.attr not in declared["submodules"].get(module, ()):
                        raise _ContractError("undeclared_qualified_symbol")
                    contract = calls.get(node.func.attr)
                    if contract is None:
                        raise _ContractError("unrecalled_call_signature")
                elif owner in fields or owner in calls:
                    contract = methods.get((owner, node.func.attr))
                    if contract is None:
                        raise _ContractError("unrecalled_method")
                elif owner is None and not self.known_external(node.func.value):
                    # An untyped receiver could be a repo object. Only report
                    # partial coverage. No signature can be certified here.
                    self.unresolved.add(node)
            if contract is None:
                return None
            if any(isinstance(a, ast.Starred) for a in node.args) or any(k.arg is None for k in node.keywords):
                raise _ContractError("dynamic_call_arguments")
            names = [k.arg for k in node.keywords]
            if len(names) != len(set(names)):
                raise _ContractError("duplicate_keyword")
            signature, result = contract
            if any(k not in signature.parameters for k in names) and not any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in signature.parameters.values()
            ):
                raise _ContractError("unknown_keyword")
            try:
                signature.bind(*([None] * len(node.args)), **dict.fromkeys(names))
            except TypeError as exc:
                raise _ContractError("invalid_call_arity") from exc
            self.verified.add(node)
            return result

        def visit_Call(self, node):
            self.check_call(node)
            self.generic_visit(node)

        def visit_Attribute(self, node):
            module = self.module_path(node.value)
            if module and (node.attr not in declared["submodules"].get(module, ())
                           and not any(m == module + "." + node.attr or m.startswith(module + "." + node.attr + ".")
                                       for m in declared["submodules"])):
                raise _ContractError("undeclared_qualified_symbol")
            owner = self.resolve(node.value)
            if owner in fields or owner in calls:
                if node.attr not in fields.get(owner, ()) and (owner, node.attr) not in methods:
                    raise _ContractError("unknown_attribute")
            self.generic_visit(node)

        def visit_Assign(self, node):
            self.visit(node.value)
            inferred = self.resolve(node.value)
            for target in node.targets:
                if isinstance(target, ast.Name):
                    external, module = self.known_external(node.value), self.module_path(node.value)
                    self.types[target.id] = inferred
                    self.aliases[target.id] = self.aliases.get(node.value.id) if isinstance(node.value, ast.Name) else None
                    self.modules.pop(target.id, None)
                    if module in declared["submodules"] or module == repo_id:
                        self.modules[target.id] = module
                    elif module and module.rsplit(".", 1)[-1] in symbols:
                        self.aliases[target.id] = module.rsplit(".", 1)[-1]
                    self.external.discard(target.id)
                    if external:
                        self.external.add(target.id)
                else:
                    self.visit(target)

        def visit_AnnAssign(self, node):
            if node.value is not None:
                self.visit(node.value)
            if isinstance(node.target, ast.Name):
                inferred = self.resolve(node.value)
                annotated = _type_name(node.annotation)
                self.types[node.target.id] = inferred or self.aliases.get(annotated)
                self.aliases[node.target.id] = None
            else:
                self.visit(node.target)

        def visit_For(self, node):
            self.visit(node.iter)
            shape = self.resolve(node.iter)
            if isinstance(node.target, ast.Name):
                self.types[node.target.id] = shape[0] if isinstance(shape, tuple) else None
                self.aliases[node.target.id] = None
            for stmt in (*node.body, *node.orelse):
                self.visit(stmt)

        def visit_ExceptHandler(self, node):
            if node.name:
                self.types[node.name] = self.aliases.get(_type_name(node.type))
                self.aliases[node.name] = None
            self.generic_visit(node)
            if node.name:
                self.types.pop(node.name, None)

        def visit_FunctionDef(self, node):
            outer_types, outer_aliases = self.types, self.aliases
            outer_modules, outer_external = self.modules, self.external
            args = node.args.posonlyargs + node.args.args + node.args.kwonlyargs
            self.types = outer_types | {arg.arg: outer_aliases.get(_type_name(arg.annotation)) for arg in args}
            self.aliases = outer_aliases | dict.fromkeys(arg.arg for arg in args)
            names = {arg.arg for arg in args}
            self.modules = {k: v for k, v in outer_modules.items() if k not in names}
            self.external = outer_external - names
            try:
                for stmt in node.body:
                    self.visit(stmt)
            finally:
                self.types, self.aliases = outer_types, outer_aliases
                self.modules, self.external = outer_modules, outer_external

        visit_AsyncFunctionDef = visit_FunctionDef

    checker = Checker()
    try:
        checker.visit(tree)
    except _ContractError as exc:
        return False, str(exc)
    finally:
        stats.update(verified_repo_calls=len(checker.verified),
                     unresolved_receiver_calls=len(checker.unresolved))
    if not checker.verified:
        return False, "no_checkable_api_call"
    stats["coverage"] = "partial" if checker.unresolved else "resolved"
    return True, "ok"


def _sleep_inputs(repos):
    """Project benchmark specs to Wake prompt text only before entering Sleep."""
    return [
        {"id": r["id"], "api_question": r["atomic_views"][0][0],
         "train_prompt": r["train_prompt"], "train2_prompt": r["train2_prompt"]}
        for r in repos
    ]


def _make_teacher_schema_prompt(
    tok,
    repo_id: str,
    task_prompt: str,
    recalled_api: str,
    recalled_a1: str,
    recalled_a2: str,
    strict_v2: bool = False,
) -> str:
    """Build in-context Sleep teacher prompt using ONLY the model's own recalled artifacts."""
    extra_rule = (
        " Use ONLY the exact submodules, classes, methods, and exceptions in the recalled reference "
        "below; NEVER invent symbols or use deprecated names."
        if strict_v2
        else " Use ONLY the exact submodules, classes, methods, and exceptions shown in the recalled reference below."
    )
    sys_msg = (
        "Return ONLY a valid Python implementation using the requested repository's API "
        "in a ```python code block. No explanation."
        + extra_rule
        + f"\n\nRecalled API reference for `{repo_id}`:\n{recalled_api}\n"
    )
    examples = [f"\nRecalled example {i}:\n{text}\n" for i, text in
                enumerate((recalled_a1, recalled_a2), 1) if text.strip()]
    while True:
        prompt = _apply_chat(tok, [{"role": "system", "content": sys_msg + "".join(examples)},
                                   {"role": "user", "content": task_prompt}])
        if len(tok.encode(prompt, add_special_tokens=True)) <= 1536:
            return prompt
        if not examples:
            # The core prompt includes the entire recalled API and task. Its caller sizes
            # the token budget to this actual length when an oversized API needs more room.
            return prompt
        examples.pop()



def _get_target_linear_specs(layer: nn.Module, sleep_targets: str) -> list[tuple[nn.Module, str, nn.Linear]]:
    """Return `(parent_mod, attr_name, linear_mod)` tuples for Sleep low-rank adapters."""
    mlp = getattr(layer, "mlp", None) or getattr(layer, "feed_forward", None)
    gate_m, up_m, down_m = get_mlp_projections(layer)
    specs: list[tuple[nn.Module, str, nn.Linear]] = []
    down_attr = "down_proj" if hasattr(mlp, "down_proj") else "w2"
    specs.append((mlp, down_attr, down_m))
    if gate_m is not None:
        gate_attr = "gate_proj" if hasattr(mlp, "gate_proj") else "w1"
        specs.append((mlp, gate_attr, gate_m))
    if up_m is not None:
        up_attr = "up_proj" if hasattr(mlp, "up_proj") else "w3"
        specs.append((mlp, up_attr, up_m))

    if sleep_targets == "all":
        attn = getattr(layer, "self_attn", None) or getattr(layer, "attention", None)
        if attn is not None:
            for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                mod = getattr(attn, attr, None)
                if isinstance(mod, nn.Linear):
                    specs.append((attn, attr, mod))
    return specs


def _validate_directions(basis, width, where):
    if basis.ndim != 2 or basis.shape[1] != width or not len(basis) or not torch.isfinite(basis).all():
        raise ValueError(f"Invalid background directions in {where}")
    gram = basis.float() @ basis.float().T
    if not torch.allclose(gram, torch.eye(len(basis), device=gram.device), atol=0.02, rtol=0.02):
        raise ValueError(f"Degenerate background directions in {where}")


def _build_background_bases(model, bg_ids, rank=64, ridge=0.01, *, diagnostics=None):
    from ortho_sleep_wonm import _collect_mlp_activation_svds

    if rank < 1 or not math.isfinite(ridge) or ridge <= 0:
        raise ValueError("Background rank and ridge must be positive and finite")
    sketches = _collect_mlp_activation_svds(
        model, [(row, None) for row in bg_ids[:32].split(2)],
        k_out=rank, stream_device=torch.device("cpu"),
    )
    layers = get_decoder_layers(model)
    result = []
    for name, group in zip(("gate_up", "down"), sketches, strict=True):
        protected = []
        for li, (layer, sketch) in enumerate(zip(layers, group, strict=True)):
            basis, values, _, mean_energy, fraction = sketch
            gate, up, down = get_mlp_projections(layer)
            inputs = [down] if name == "down" else [m for m in (gate, up) if m is not None]
            if (not inputs or values.ndim != 1 or basis.ndim != 2 or len(values) != len(basis)
                    or len({m.in_features for m in inputs}) != 1 or not torch.isfinite(values).all()
                    or not (values > 0).all() or not values.numel()
                    or not math.isfinite(mean_energy) or mean_energy <= 0 or not 0 < fraction <= 1):
                raise ValueError(f"Invalid background sketch in layer {li} domain {name}")
            _validate_directions(basis, inputs[0].in_features, f"layer {li} domain {name}")
            energy = values.double().square()
            weights = (energy / (energy + ridge)).float()
            if not (weights > 0).all():
                raise ValueError(f"Degenerate ridge weights in layer {li} domain {name}")
            protected.append((basis, weights))
            if diagnostics is not None:
                diagnostics.append(dict(layer=li, domain=name, input_width=basis.shape[1],
                                        rank=len(values), mean_token_energy=mean_energy,
                                        captured_energy=energy.sum().item(), captured_fraction=fraction, ridge=ridge))
        result.append(protected)
    return tuple(result)


def _replicate_balanced(
    items: list,
    target_count: int,
) -> list:
    """Expand `items` in balanced round-robin order to match `target_count` exactly."""
    if not items or target_count <= len(items):
        return list(items[:target_count])
    out = list(items)
    idx = 0
    while len(out) < target_count:
        out.append(items[idx % len(items)])
        idx += 1
    return out


# ---------------------------------------------------------------------------
# Sleep-Code-WONM v3.2 Consolidator (Hardened, Atomic, Exact Coarsened KL)
# ---------------------------------------------------------------------------
@torch.no_grad()
def _wake_svd_seed(weight, original_cpu, rank, rollback):
    """Factor the changed columns. Only the retained factors survive this layer."""
    if original_cpu.shape != weight.shape or original_cpu.dtype != weight.dtype:
        raise ValueError("Cycle-start snapshot differs in shape or dtype")
    device = weight.device
    indices = []
    for start in range(0, weight.shape[1], 512):
        native = weight[:, start:start + 512]
        original = original_cpu[:, start:start + 512].to(device)
        # Compare native bits, including changes below the SVD tolerance and signed zero.
        bits = {2: torch.int16, 4: torch.int32, 8: torch.int64}[weight.element_size()]
        changed = (native.view(bits) != original.view(bits)).any(dim=0)
        indices.append(changed.nonzero().flatten() + start)
    touched = torch.cat(indices)
    saved = weight.index_select(1, touched).cpu()
    # Later merge may change every column. The cycle copy plus this sparse patch
    # reconstructs the exact entry tensor without another full down-weight backup.
    @torch.no_grad()
    def restore():
        weight.copy_(original_cpu)
        for start in range(0, touched.numel(), 256):
            dest = touched[start:start + 256]
            weight.index_copy_(1, dest, saved[:, start:start + 256].to(device))
    rollback.callback(restore)
    if touched.numel() == 0:
        return (None, None), None
    delta = weight.index_select(1, touched).float()
    touched_cpu = touched.cpu()
    delta.sub_(original_cpu.index_select(1, touched_cpu).to(device=device, dtype=torch.float32))
    u, values, vh = torch.linalg.svd(delta, full_matrices=False)
    r = min(rank, values.numel())
    energy = values.square()
    roots = values[:r].sqrt()
    if energy.sum().item() == 0:
        return (None, None), None
    init_b = (u[:, :r] * roots).cpu()
    init_a = torch.zeros(r, weight.shape[1], dtype=torch.float32)
    init_a[:, touched_cpu] = (roots[:, None] * vh[:r]).cpu()
    return (init_b, init_a), float((energy[:r].sum() / energy.sum()).item())


def _candidate_seed(run_seed, cycle, repo, template_idx, candidate_idx):
    # A 48-bit seed is exactly representable by common JSON readers.
    key = json.dumps([run_seed, cycle, repo, template_idx, candidate_idx], separators=(",", ":"))
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:6], "big")


@torch.no_grad()
def _generate_code_texts(model, tok, prompts, max_new, bsz, *, prompt_limit=1536, sample_seed=None, token_counts=None):
    """Decode full suffixes. Sampled retries own one prompt and one isolated RNG stream."""
    device = next(model.parameters()).device
    sampled = sample_seed is not None
    if sampled and len(prompts) != 1:
        raise ValueError("Each sampled candidate requires its own prompt and seed")
    devices = [device] if device.type == "cuda" else []
    was_training, old_side = model.training, tok.padding_side
    try:
        model.eval()
        tok.padding_side = "left"
        kwargs = dict(temperature=0.4, top_p=0.9) if sampled else dict(temperature=None, top_p=None, top_k=None)
        with torch.random.fork_rng(devices=devices) if sampled else nullcontext():
            if sampled:
                torch.random.default_generator.manual_seed(sample_seed)
                if devices:
                    with torch.cuda.device(device):
                        torch.cuda.manual_seed(sample_seed)
            outputs = []
            for start in range(0, len(prompts), bsz):
                enc = tok(prompts[start:start + bsz], return_tensors="pt", padding=True,
                          truncation=True, max_length=prompt_limit).to(device)
                tokens = model.generate(**enc, **kwargs, max_new_tokens=max_new, do_sample=sampled,
                                        pad_token_id=tok.pad_token_id, return_dict_in_generate=False,
                                        output_scores=False)
                suffixes = tokens[:, enc["input_ids"].shape[1]:].cpu()
                del tokens, enc
                outputs.extend(tok.decode(ids, skip_special_tokens=True) for ids in suffixes)
                if token_counts is not None:
                    end_ids = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
                    if end_ids is None:
                        end_ids = tok.eos_token_id
                    stops = set(end_ids if isinstance(end_ids, (tuple, list)) else [end_ids])
                    for suffix in suffixes.tolist():
                        length = next((i + 1 for i, token in enumerate(suffix) if token in stops), len(suffix))
                        token_counts.append(length)
            return outputs
    finally:
        tok.padding_side = old_side
        model.train(was_training)


def run_code_sleep_consolidation(
    model: nn.Module,
    tok,
    ctrl,
    cycle_start_down_cpu: list[torch.Tensor],
    active_repos: list[dict[str, Any]],
    sibling_repos: list[dict[str, Any]],
    wt_bg_ids: torch.Tensor,
    kl_anchors: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]],
    *,
    mode: str = "schema_sleep_code",
    sleep_rank: int = 64,
    sleep_epochs: int = 14,
    sleep_stop_loss: float = 0.005,
    sleep_bsz: int = 6,
    sleep_lr: float = 2e-4,
    lambda_kl: float = 5.0,
    sleep_targets: str = "mlp",
    n_templates_active: int = 8,
    n_templates_sibling: int = 4,
    active_oversample: int = 1,
    strict_v2: bool = False,
    max_api_tokens: int = 448,
    max_dream_tokens: int = 448,
    nrem_target_dream_items: Optional[int] = None,
    seed: int = 42,
    cycle_idx: int = 1,
    _fault_inject_after_step: Optional[int] = None,
    dream_candidates: int = 2,
    ortho_bases=None,
    max_seq_len: int = 1024,
    seed_only: bool = False,
) -> dict[str, Any]:
    """Recall from native Wake writes, select complete dreams, train and commit.

    A fault restores the exact post-Wake entry state, including the controller.
    Schema Sleep validates generated programs against the recalled card.
    NREM can match the realized number of rows and optimizer steps.
    """
    if mode not in ("schema_sleep_code", "nrem_sleep_code"):
        raise ValueError(f"Unknown Sleep mode {mode}")
    if seed_only and sleep_epochs != 0:
        raise ValueError("Seed-only compression requires zero Sleep epochs")
    if not seed_only and (not math.isfinite(sleep_lr) or sleep_lr <= 0):
        raise ValueError("Training requires a finite positive Sleep learning rate")
    if ortho_bases is not None and sleep_targets != "mlp":
        raise ValueError("Ortho protection requires MLP targets")
    t0 = time.time()
    device = next(model.parameters()).device
    rng = random.Random(seed + 777 * cycle_idx)
    layers = get_decoder_layers(model)

    with ExitStack() as rollback, ExitStack() as cleanup:
        module_modes = [(m, m.training) for m in model.modules()]
        param_state = [(p, p.requires_grad, p.grad) for p in model.parameters()]
        def restore_execution_state():
            for m, training in module_modes:
                m.training = training
            for p, requires_grad, grad in param_state:
                p.requires_grad_(requires_grad)
                p.grad = grad
        cleanup.callback(restore_execution_state)
        for wrapper in ctrl.wrappers:
            rollback.callback(vars(wrapper).update, vars(wrapper).copy())
            rollback.callback(setattr, wrapper.mod, "forward", wrapper.mod.forward)
        # 1. Hippocampal Self-Recall (while Wake is active; ZERO ground-truth labels!)
        recalled: dict[str, dict[str, Any]] = {}
        all_recall_specs: list[tuple[dict[str, Any], bool]] = (
            [(r, True) for r in active_repos] + [(r, False) for r in sibling_repos]
        )
        api_q_prompts: list[str] = []
        a1_prompts: list[str] = []
        a2_prompts: list[str] = []
        for spec, _is_act in all_recall_specs:
            q_api_txt = spec["api_question"]
            api_q_prompts.append(_make_atomic_qa_prompt(tok, q_api_txt))
            a1_prompts.append(_make_repo_code_prompt(tok, spec["train_prompt"]))
            a2_prompts.append(_make_repo_code_prompt(tok, spec["train2_prompt"]))

        recall_tokens = []
        rec_apis = _generate_code_texts(model, tok, api_q_prompts, max_api_tokens, 6, token_counts=recall_tokens)
        rec_a1s = _generate_code_texts(model, tok, a1_prompts, max_dream_tokens, 6, token_counts=recall_tokens)
        rec_a2s = _generate_code_texts(model, tok, a2_prompts, max_dream_tokens, 6, token_counts=recall_tokens)

        recall_diagnostics: list[dict[str, Any]] = []
        for (spec, is_act), p_api, p_a1, p_a2, y_api, y_a1, y_a2 in zip(
            all_recall_specs, api_q_prompts, a1_prompts, a2_prompts, rec_apis, rec_a1s, rec_a2s, strict=True
        ):
            recalled[spec["id"]] = {
                "is_active": is_act,
                "p_api": p_api,
                "p_a1": p_a1,
                "p_a2": p_a2,
                "y_api": y_api.strip(),
                "y_a1": y_a1.strip(),
                "y_a2": y_a2.strip(),
            }
            recall_diagnostics.append(
                {
                    "repo": spec["id"],
                    "role": "active" if is_act else "sibling",
                    "raw_generations": {
                        "api": {"prompt": p_api, "raw_generation": y_api},
                        "train_prompt": {"prompt": p_a1, "raw_generation": y_a1},
                        "train2_prompt": {"prompt": p_a2, "raw_generation": y_a2},
                    },
                    "recalled_symbol_count": len(extract_declared_symbols_from_recalled_api(y_api, spec["id"])["all_symbols"]),
                }
            )

        # 2. Extract exact economy SVD of Delta_W_wake per layer & revert W_down cleanly to cycle start
        svd_inits: list[tuple[Optional[torch.Tensor], Optional[torch.Tensor]]] = []
        svd_energies: list[float] = []
        with torch.no_grad():
            for layer, w0_cpu in zip(layers, cycle_start_down_cpu, strict=True):
                _, _, down_m = get_mlp_projections(layer)
                factors, energy = _wake_svd_seed(down_m.weight, w0_cpu, sleep_rank, rollback)
                svd_inits.append(factors)
                if energy is not None:
                    svd_energies.append(energy)
            # A failed SVD must not leave half the layers at the cycle start.
            ctrl.remove_wrappers()
            for layer, original in zip(layers, cycle_start_down_cpu, strict=True):
                get_mlp_projections(layer)[2].weight.copy_(original)
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # 3. Assemble Self-Distillation Dreams with Explicit Token-Boundary Alignment
        dream_pairs: list[tuple[str, torch.Tensor, torch.Tensor]] = []
        n_wake_dreams = 0
        n_schema_attempted = 0
        n_schema_kept = 0
        n_candidate_generations = 0
        schema_reject_reasons: dict[str, int] = {}
        schema_dream_tasks = []
        candidate_memory = None

        def _add_dream(repo, bare_prompt, target_text, repeats=1, *, ast_ok=True, telemetry=None):
            built = build_boundary_safe_pair(tok, bare_prompt, target_text, max_seq_len, telemetry=telemetry)
            if not ast_ok:
                telemetry["retained_supervised_tokens"] = 0
                return False
            if built is None:
                return False
            inp, lbl, _plen = built
            for _ in range(max(1, repeats)):
                dream_pairs.append((repo, inp, lbl))
            return True

        # 3a. Direct Wake Self-Dreams (used by BOTH nrem_sleep_code and schema_sleep_code)
        for spec, is_act in all_recall_specs:
            rid = spec["id"]
            rec = recalled[rid]
            rep = active_oversample if is_act else 1
            if _add_dream(rid, rec["p_api"], rec["y_api"], repeats=rep):
                n_wake_dreams += 1
            if _add_dream(rid, rec["p_a1"], rec["y_a1"], repeats=rep):
                n_wake_dreams += 1
            if _add_dream(rid, rec["p_a2"], rec["y_a2"], repeats=rep):
                n_wake_dreams += 1

        # 3b. Self-Context-Distillation Schema Dreams (`schema_sleep_code`) OR Compute-Matched NREM Replication
        nrem_matched_target = 0
        if mode == "schema_sleep_code":
            for spec, is_act in all_recall_specs:
                rid = spec["id"]
                rec = recalled[rid]
                rep = active_oversample if is_act else 1
                for q_tmpl in API_PARAPHRASE_QUESTIONS:
                    p_para = _make_atomic_qa_prompt(tok, q_tmpl.format(repo=rid))
                    _add_dream(rid, p_para, rec["y_api"], repeats=rep)

            for spec, is_act in all_recall_specs:
                rid = spec["id"]
                rec = recalled[rid]
                n_t = n_templates_active if is_act else n_templates_sibling
                for template_idx, tmpl in enumerate(GENERIC_SCHEMA_TEMPLATES[:n_t]):
                    task_p = tmpl.format(repo=rid)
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
                    schema_dream_tasks.append({
                        "repo": rid, "role": "active" if is_act else "sibling",
                        "template_idx": template_idx, "task": task_p, "bare_prompt": bare_p,
                        "teacher_prompt": teach_p, "candidates": [],
                    })

            n_schema_attempted = len(schema_dream_tasks)
            if device.type == "cuda" and schema_dream_tasks:
                candidate_memory = {"prior_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                                    "entry_allocated_bytes": torch.cuda.memory_allocated(device)}
                torch.cuda.reset_peak_memory_stats(device)
            teacher_prompts = [job["teacher_prompt"] for job in schema_dream_tasks]
            prompt_limit = max([1536] + [len(tok.encode(p, add_special_tokens=True)) for p in teacher_prompts])
            greedy_lengths = []
            greedy_outputs = _generate_code_texts(
                model, tok, teacher_prompts, max_dream_tokens, 6, prompt_limit=prompt_limit, token_counts=greedy_lengths)
            for job, greedy, greedy_len in zip(schema_dream_tasks, greedy_outputs, greedy_lengths, strict=True):
                rid = job["repo"]
                repeats = active_oversample if job["role"] == "active" else 1
                for candidate_idx in range(dream_candidates):
                    sample_seed = None
                    raw, lengths = greedy, [greedy_len]
                    if candidate_idx:
                        sample_seed = _candidate_seed(seed, cycle_idx, rid, job["template_idx"], candidate_idx)
                        lengths = []
                        raw, = _generate_code_texts(model, tok, [job["teacher_prompt"]], max_dream_tokens,
                                                    1, prompt_limit=prompt_limit, sample_seed=sample_seed, token_counts=lengths)
                    code = extract_python_code(raw.strip(), preserve_leading_indent=False)
                    coverage, token_info = {}, {}
                    ok, why = verify_signature_consistency(code, rid, recalled[rid]["y_api"], coverage=coverage)
                    admitted = _add_dream(rid, job["bare_prompt"], "```python\n" + code + "\n```", repeats,
                                          ast_ok=ok, telemetry=token_info)
                    reason = token_info["token_rejection_reason"] if ok else why
                    job["candidates"].append({
                        "candidate_idx": candidate_idx, "decode": "sample" if candidate_idx else "greedy",
                        "seed": sample_seed, "raw_generation": raw, "extracted_code": code,
                        **token_info, "ast_coverage": coverage, "generated_tokens": lengths[0],
                        "ast_passed": ok, "ast_reason": why, "accepted": admitted, "rejection_reason": reason,
                    })
                    n_candidate_generations += 1
                    if admitted:
                        n_schema_kept += 1
                        break
                    schema_reject_reasons[reason] = schema_reject_reasons.get(reason, 0) + 1
            if candidate_memory is not None:
                candidate_memory["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
        elif mode == "nrem_sleep_code":
            # Match optimizer steps / per-epoch dream items to schema_sleep_code for apples-to-apples compute!
            if nrem_target_dream_items is not None:
                nrem_matched_target = int(nrem_target_dream_items)
            else:
                # Deterministic schema-equivalent budget when nrem_sleep_code is run standalone
                nrem_matched_target = sum(
                    (active_oversample if is_act else 1)
                    * (3 + len(API_PARAPHRASE_QUESTIONS) + (n_templates_active if is_act else n_templates_sibling))
                    for _spec, is_act in all_recall_specs
                )
            dream_pairs = _replicate_balanced(dream_pairs, nrem_matched_target)
            if len(dream_pairs) != nrem_matched_target:
                raise RuntimeError("Cannot match schema dream rows from empty NREM recall")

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
                        raise ValueError(f"Invalid runtime Ortho basis in layer {li}")
        # 4. Install Low-Rank Sleep Adapters (W_down SVD-seeded) & Run Exact-KL Distillation (ATOMIC!)
        for p in model.parameters():
            p.requires_grad_(False)

        wrapped_records: list[tuple[nn.Module, str, _LowRankLinearAdapter]] = []
        trainable_params: list[nn.Parameter] = []
        dream_loss_first: Optional[float] = None
        dream_loss_last = 0.0
        kl_loss_last = 0.0
        epoch_losses: list[float] = []
        n_opt_steps = 0
        stopped_early = False

        down_weights = {id(get_mlp_projections(layer)[2]) for layer in layers}
        try:
            with torch.no_grad():
                for li, layer in enumerate(layers):
                    init_B_cpu, init_A_cpu = svd_inits[li]
                    target_specs = _get_target_linear_specs(layer, sleep_targets)
                    layer_bases = {}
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
                                    value.to(device=lin_mod.weight.device, dtype=torch.float32)
                                    for value in ortho_bases[domain][li])
                            basis, weights = layer_bases[key]
                            ad = _OrthoLowRankLinearAdapter(
                                lin_mod, sleep_rank, basis, weights, **init,
                            )
                            if init_A_cpu is not None and idx_t == 0:
                                # Forward and merge each project the raw SVD seed once.
                                ad.lora_A.copy_(init_A_cpu)
                        setattr(parent, attr, ad)
                        wrapped_records.append((parent, attr, ad))
                        trainable_params.extend([ad.lora_A, ad.lora_B])

            svd_inits.clear()
            if device.type == "cuda":
                torch.cuda.empty_cache()

            w_scale = float(getattr(ctrl, "w_scale", 1.0))
            eff_lr = float(sleep_lr) * min(4.0, max(1.0, w_scale))

            initial_factors = []
            if dream_pairs and sleep_epochs > 0:
                initial_factors = [p.detach().to(device="cpu", copy=True) for p in trainable_params]
                if hasattr(model, "gradient_checkpointing_enable") and not getattr(model, "is_gradient_checkpointing", False):
                    cleanup.callback(model.gradient_checkpointing_disable)
                    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

                opt = torch.optim.AdamW(trainable_params, lr=eff_lr, weight_decay=0.0)
                total_steps_est = max(1, sleep_epochs * math.ceil(len(dream_pairs) / max(1, sleep_bsz)))
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps_est, eta_min=eff_lr * 0.1)
                model.train()
                anchor_idx = 0

                for ep in range(sleep_epochs):
                    rng.shuffle(dream_pairs)
                    ep_loss_sum = 0.0
                    ep_loss_cnt = 0
                    for start in range(0, len(dream_pairs), sleep_bsz):
                        batch = dream_pairs[start : start + sleep_bsz]
                        opt.zero_grad(set_to_none=True)
                        b_loss = 0.0
                        valid_n = 0
                        for _, inp_cpu, lbl_cpu in batch:
                            inp_d = inp_cpu.to(device)
                            lbl_d = lbl_cpu.to(device)
                            loss_d = _fast_masked_ce_loss(model, inp_d, lbl_d)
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
                        ep_mean = ep_loss_sum / float(ep_loss_cnt)
                        epoch_losses.append(round(ep_mean, 5))
                        if sleep_stop_loss > 0.0 and ep_mean < sleep_stop_loss:
                            stopped_early = True
                            break
                del opt, sched

            if seed_only:
                if not svd_energies:
                    raise RuntimeError("Seed-only compression requires a nonzero Wake update")
            elif n_opt_steps == 0:
                raise RuntimeError("Sleep completed zero optimizer steps")
            elif all(torch.equal(p.detach(), orig.to(p.device))
                     for p, orig in zip(trainable_params, initial_factors, strict=True)):
                raise RuntimeError("Sleep optimizer left all factors unchanged")
            initial_factors.clear()
            # Verify all adapter parameters are strictly finite before committing atomic merge
            for p in trainable_params:
                if not bool(torch.isfinite(p).all().item()):
                    raise RuntimeError("Nonfinite Sleep adapter parameter before merge")
                p.grad = None
            # Snapshot only projections that lack an existing cycle-start copy.
            with torch.no_grad():
                for _, _, ad in wrapped_records:
                    weight = ad.base.weight
                    if id(ad.base) not in down_weights:
                        rollback.callback(weight.detach().copy_, weight.detach().to(device="cpu", copy=True))
                    matrix_a = ad.projected_A() if ortho_bases is not None else ad.lora_A
                    for start in range(0, weight.shape[0], 256):
                        block = weight[start:start + 256]
                        merged = (block.float() + ad.lora_B[start:start + 256] @ matrix_a).to(block.dtype)
                        if not torch.isfinite(merged).all():
                            raise FloatingPointError("Nonfinite merged Sleep weights")
                        block.copy_(merged)
                # Calibrate the final, unwrapped model inside the same rollback boundary.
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

            # Publish fresh containers. The entry objects and their contents remain
        # available if a publication step fails, including calibration derivatives.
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
        candidate_tokens = sum(c["generated_tokens"] for job in schema_dream_tasks for c in job["candidates"])
        result = {
            "phase_budget": {
                "attempted_decodes": len(recall_tokens) + n_candidate_generations,
                "recall_decodes": len(recall_tokens), "schema_decodes": n_candidate_generations,
                "generated_tokens": sum(recall_tokens) + candidate_tokens,
                "recall_generated_tokens": sum(recall_tokens), "schema_generated_tokens": candidate_tokens,
                "dream_rows_by_repo_per_epoch": {s["id"]: rows_by_repo[s["id"]] for s, _ in all_recall_specs},
                "supervised_tokens_per_epoch": supervised,
                "supervised_token_exposures": supervised * len(epoch_losses),
                "optimizer_steps": n_opt_steps, "elapsed_s": time.time() - t0,
            },
            "cycle": cycle_idx,
            "mode": mode,
            "sleep_targets": sleep_targets,
            "sleep_rank": sleep_rank,
            "seed_only": seed_only,
            "sleep_epochs_max": sleep_epochs,
            "sleep_epochs_run": len(epoch_losses),
            "stopped_early": stopped_early,
            "sleep_stop_loss": sleep_stop_loss,
            "max_api_tokens": max_api_tokens,
            "max_dream_tokens": max_dream_tokens,
            "n_wake_dreams": n_wake_dreams,
            "n_schema_attempted": n_schema_attempted,
            "n_schema_kept": n_schema_kept,
            "n_candidate_generations": n_candidate_generations,
            "dream_candidates": dream_candidates,
            "ortho_sleep": ortho_bases is not None,
            "dream_input_tokens_per_epoch": sum(inp.numel() for _, inp, _ in dream_pairs),
            "schema_reject_reasons": schema_reject_reasons,
            "schema_dream_tasks": schema_dream_tasks,
            "candidate_cuda_memory": candidate_memory,
            "effective_sleep_lr": eff_lr,
            "sampling": {"temperature": 0.4, "top_p": 0.9, "top_k": getattr(
                getattr(model, "generation_config", None), "top_k", None), "retry_batch_size": 1},
            "nrem_matched_target_items": nrem_matched_target,
            "total_dream_items": len(dream_pairs),
            "n_opt_steps": n_opt_steps,
            "mean_svd_energy_retained": round(float(np.mean(svd_energies)), 4) if svd_energies else 0.0,
            "dream_loss_first": round(dream_loss_first, 4) if dream_loss_first is not None else 0.0,
            "dream_loss_last": round(dream_loss_last, 4),
            "epoch_losses": epoch_losses,
            "kl_anchor_last": round(kl_loss_last, 5),
            "recall_diagnostics": recall_diagnostics,
            "sleep_sec": round(time.time() - t0, 2),
        }
        cleanup.close()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        rollback.pop_all()
        return result


# ---------------------------------------------------------------------------
# CPU Self-Test (--self-test): All 7 Hardening Invariants + Real Pytest Isolation
# ---------------------------------------------------------------------------
def self_test_code_sleep() -> int:
    t0 = time.perf_counter()
    print("=== WONM v2 Pillar 3B (v3.2 Hardened) Self-Test ===")

    # 1. Zero prompt / Task-B leakage across all generic Sleep templates & API paraphrases
    for phase_name, specs in (("v1", REPOS_V1), ("v2", MIGRATIONS_V2)):
        for spec in specs:
            rid = spec["id"]
            all_tmpls = [t.format(repo=rid) for t in GENERIC_SCHEMA_TEMPLATES] + [
                q.format(repo=rid) for q in API_PARAPHRASE_QUESTIONS
            ]
            for tmpl_txt in all_tmpls:
                low = tmpl_txt.lower()
                assert rid in tmpl_txt
                assert spec["eval_fn"].lower() not in low
                for tok_forb in spec["forbidden_leak_tokens"]:
                    assert tok_forb.lower() not in low
    print("  [PASS 1/7] Zero symbol/Task-B leakage across all 6 v1 + 2 v2 repos")

    # 2. Fail-closed AST self-consistency (including empty_recalled_api!) + boundary-safe tokenization
    v1_velox = REPOS_V1[0]
    recalled_api_good = v1_velox["atomic_views"][0][1]
    ok_good, why_good = verify_dream_self_consistency(v1_velox["train_gold"], "velox_ledger", recalled_api_good)
    assert ok_good and why_good == "ok", f"Valid gold rejected: {why_good}"

    ok_empty, why_empty = verify_dream_self_consistency(v1_velox["train_gold"], "velox_ledger", "No imports here")
    assert (not ok_empty) and why_empty == "empty_recalled_api", f"Expected empty_recalled_api, got {why_empty}"

    hallucinated = (
        "from velox_ledger.errors import VaultFrozenError, FakeHallucinatedError\n"
        "def demo_x(led):\n"
        "    return led\n"
    )
    ok_hal, why_hal = verify_dream_self_consistency(hallucinated, "velox_ledger", recalled_api_good)
    assert (not ok_hal) and why_hal.startswith("hallucinated_sym:")

    wrong_submod = (
        "from velox_ledger.models import VaultFrozenError\n"
        "def demo_y(led):\n"
        "    return led\n"
    )
    ok_ws, why_ws = verify_dream_self_consistency(wrong_submod, "velox_ledger", recalled_api_good)
    assert (not ok_ws) and why_ws.startswith("wrong_submod:")

    # A fabricated card and a nonexistent repo suffice to drive all gate decisions.
    card = """from demo_pkg.api import build, Result
# Result(value: int)
# build(data, /, *, scale=1) -> Result
"""
    valid = """def demo(data):
    from demo_pkg.api import build as make
    item = make(data, scale=2)
    return item.value
"""
    invalid = (
        (valid.replace("scale=2", "factor=2"), "unknown_keyword"),
        (valid.replace("data, scale=2", "data, 2"), "invalid_call_arity"),
        (valid.replace("data, scale=2", "data=data"), "invalid_call_arity"),
        (valid.replace("item.value", "item.missing"), "unknown_attribute"),
    )
    assert verify_signature_consistency(valid, "demo_pkg", card) == (True, "ok")
    for dream, reason in invalid:
        assert verify_signature_consistency(dream, "demo_pkg", card) == (False, reason)
    revised_card = card.replace("scale=1", "factor=1").replace("value: int", "missing: int")
    revised_dream = valid.replace("scale=2", "factor=2").replace("item.value", "item.missing")
    assert verify_signature_consistency(revised_dream, "demo_pkg", revised_card) == (True, "ok")
    assert verify_signature_consistency(valid, "demo_pkg", revised_card) == (False, "unknown_keyword")

    array_card = card.replace("-> Result", "-> list[Result]")
    array_dream = valid.replace("item.value", "item[0].value")
    assert verify_signature_consistency(array_dream, "demo_pkg", array_card) == (True, "ok")
    assert verify_signature_consistency(
        array_dream.replace(".value", ".missing"), "demo_pkg", array_card,
    ) == (False, "unknown_attribute")
    method_card = """from demo_pkg.api import Client, Result
# Client()
# .build(data, *, scale=1) -> Result
# Result(value: int)
"""
    method_dream = """from demo_pkg.api import Client
def demo(data):
    item = Client().build(data, scale=2)
    return item.value
"""
    assert verify_signature_consistency(method_dream, "demo_pkg", method_card) == (True, "ok")
    assert verify_signature_consistency(
        method_dream.replace("scale=2", "factor=2"), "demo_pkg", method_card,
    ) == (False, "unknown_keyword")

    class PromptOnlySpec(dict):
        def __getitem__(self, key):
            assert key in {"id", "atomic_views", "train_prompt", "train2_prompt"}, key
            return super().__getitem__(key)

    secret = object()
    projected, = _sleep_inputs([PromptOnlySpec(
        id="demo_pkg", atomic_views=[("api question", secret)],
        train_prompt="first prompt", train2_prompt="second prompt",
        eval_tests=secret, repo_files=secret, required_imports=secret,
    )])
    assert projected == {
        "id": "demo_pkg", "api_question": "api question",
        "train_prompt": "first prompt", "train2_prompt": "second prompt",
    }
    assert _replicate_balanced([1, 2], 0) == []
    assert _replicate_balanced([1, 2], 1) == [1]
    assert _replicate_balanced([1, 2], 5) == [1, 2, 1, 2, 1]

    # Verify explicit boundary-safe concatenation even with a synthetic merge-prone tokenizer
    class _MergeTok:
        eos_token = "</s>"
        eos_token_id = 1

        def __call__(self, text: str, add_special_tokens: bool = False):
            # Intentionally merges 'ab' into token 99 if concatenated as strings!
            ids: list[int] = []
            i = 0
            while i < len(text):
                if text[i : i + 2] == "ab":
                    ids.append(99)
                    i += 2
                else:
                    ids.append(2 + (ord(text[i]) % 50))
                    i += 1
            return type("E", (), {"input_ids": ids})()

    mtok = _MergeTok()
    built = build_boundary_safe_pair(mtok, "prompt_a", "b_target_code", max_seq_len=64)
    assert built is not None
    b_inp, b_lbl, b_plen = built
    assert b_plen == len(mtok("prompt_a").input_ids)
    assert int((b_lbl[:, :b_plen] != -100).sum().item()) == 0
    assert int((b_lbl[:, b_plen:] == -100).sum().item()) == 0
    assert 99 not in b_inp[0].tolist(), "Prompt/target BPE boundary merged!"
    print("  [PASS 2/7] Recall-only signature and attribute gate, prompt boundary, and token alignment verified")

    # 3. Exact Coarsened Top-K + Other-Mass KL (DPI >= 0, unequal-tail regression, zero-grad at identity!)
    torch.manual_seed(7)
    # Construct unequal-tail fixture where student puts LESS mass in tail and MORE mass in top-K,
    # causing raw truncated top-K KL to go strictly NEGATIVE while coarsened KL stays > 0 <= full KL!
    base_logits = torch.tensor([[[1.5, 1.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2]]])  # heavy tail across tokens 2..7
    stu_logits = torch.tensor([[[3.0, 2.5, -2.0, -2.0, -2.0, -2.0, -2.0, -2.0]]], requires_grad=True)
    p_full_lp = F.log_softmax(base_logits, dim=-1)
    q_full_lp = F.log_softmax(stu_logits, dim=-1)
    kl_full = float((p_full_lp.exp() * (p_full_lp - q_full_lp)).sum(dim=-1).mean().item())
    anc_lp, anc_idx = torch.topk(p_full_lp, k=2, dim=-1)
    raw_trunc = float((anc_lp.exp() * (anc_lp - q_full_lp.gather(-1, anc_idx))).sum(dim=-1).mean().item())
    teacher_lp = coarsened_log_probs(base_logits, anc_idx, True)
    coarsened_kl = exact_coarsened_topk_kl(stu_logits, anc_idx, teacher_lp, True)
    assert raw_trunc < 0.0, f"Fixture should yield negative raw truncated KL, got {raw_trunc}"
    assert float(coarsened_kl.item()) > 0.0, f"Coarsened KL must be > 0, got {coarsened_kl.item()}"
    assert float(coarsened_kl.item()) <= kl_full + 1e-6, f"DPI violated: {coarsened_kl.item()} > {kl_full}"

    # Identity fixture: KL == 0 and gradient == 0
    id_logits = base_logits.clone().detach().requires_grad_(True)
    kl_id = exact_coarsened_topk_kl(id_logits, anc_idx, teacher_lp, True)
    kl_id.backward()
    assert float(kl_id.item()) < 1e-10
    assert float(id_logits.grad.abs().max().item()) < 1e-6
    print(
        f"  [PASS 3/7] Exact coarsened Top-K+Other KL verified "
        f"(raw_trunc={raw_trunc:+.4f} < 0, coarsened={coarsened_kl.item():.4f} <= full={kl_full:.4f}, id_grad=0)"
    )

    # 4. Target-only masked CE parity + compute-matched NREM balanced replication
    from fast_wonm_kernel import SyntheticSwiGLULM, WONMConfig

    torch.manual_seed(11)
    syn = SyntheticSwiGLULM(vocab=64, d_model=16, d_ff=48, n_layers=3)
    x_ce = torch.randint(0, 64, (1, 16))
    y_ce = x_ce.clone()
    y_ce[:, :6] = -100
    l_ref = float(syn(input_ids=x_ce, labels=y_ce).loss.item())
    l_fast = float(_fast_masked_ce_loss(syn, x_ce, y_ce).item())
    assert abs(l_ref - l_fast) < 1e-6, f"Masked CE mismatch: {l_ref} vs {l_fast}"
    rep_list = _replicate_balanced([(x_ce, y_ce), (x_ce, y_ce), (x_ce, y_ce)], target_count=10)
    assert len(rep_list) == 10
    print(f"  [PASS 4/7] Target-only masked CE parity (|diff|={abs(l_ref - l_fast):.1e}) & balanced NREM matching verified")

    # 5. Atomic Sleep merge rollback under fault injection!
    cfg = WONMConfig(top_k=6, step_scale=0.35, steps_per_example=2, alloc_policy="per_layer")
    ctrl = make_repo_scoped_wonm(syn, cfg)
    wt_bg = torch.randint(0, 64, (4, 12))
    ctrl.calibrate_background([wt_bg[i : i + 2] for i in range(0, 4, 2)])
    down_snap = snapshot_down_weights_cpu([get_mlp_projections(l)[2] for l in get_decoder_layers(syn)])
    ctrl.learn_repo_view("velox_ledger", x_ce, y_ce, prompt_start=0, prompt_end=6)
    kl_ancs = cache_topk_anchor_logprobs(syn, wt_bg[:2], top_k_vocab=16)

    # Snapshot the true post-Wake entry state.
    pre_sleep_sd = {k: v.detach().clone() for k, v in syn.state_dict().items()}
    layers = get_decoder_layers(syn)

    class _CpuStubTok:
        eos_token = "</s>"
        eos_token_id = 1
        pad_token_id = 0
        padding_side = "right"
        chat_template = None

        def _enc(self, s: str) -> list[int]:
            return [2 + (ord(c) % 60) for c in s[:48]] or [2]

        def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
            return self._enc(s)

        def decode(self, ids, skip_special_tokens: bool = True) -> str:
            return "from velox_ledger.errors import VaultFrozenError\ndef fn(x):\n    return x\n"

        def __call__(self, text, return_tensors=None, padding=False, truncation=False, max_length=64, add_special_tokens=False):
            if isinstance(text, str):
                ids = self._enc(text)[:max_length]
                if return_tensors == "pt":
                    return {"input_ids": torch.tensor([ids], dtype=torch.long)}
                return type("E", (), {"input_ids": ids})()
            seqs = [self._enc(t)[:max_length] for t in text]
            ml = max(len(s) for s in seqs)
            pad = [[0] * (ml - len(s)) + s for s in seqs]
            return type(
                "B",
                (dict,),
                {"to": lambda self, dev: self},
            )({"input_ids": torch.tensor(pad, dtype=torch.long)})

    # Add simple generate() to SyntheticSwiGLULM for end-to-end run_code_sleep_consolidation test
    def _syn_gen(self, input_ids: torch.Tensor, max_new_tokens: int = 4, **_kw) -> torch.Tensor:
        cur = input_ids
        for _ in range(min(4, max_new_tokens)):
            nxt = self(input_ids=cur).logits[:, -1, :].argmax(dim=-1, keepdim=True)
            cur = torch.cat([cur, nxt], dim=1)
        return cur

    syn.generate = _syn_gen.__get__(syn, type(syn))
    ctok = _CpuStubTok()

    caught_fault = False
    try:
        run_code_sleep_consolidation(
            syn,
            ctok,
            ctrl,
            down_snap,
            active_repos=_sleep_inputs([REPOS_V1[0]]),
            sibling_repos=[],
            wt_bg_ids=wt_bg,
            kl_anchors=kl_ancs,
            mode="nrem_sleep_code",
            sleep_rank=4,
            sleep_epochs=2,
            sleep_bsz=2,
            sleep_lr=1e-2,
            lambda_kl=2.0,
            max_api_tokens=4,
            max_dream_tokens=4,
            nrem_target_dream_items=6,
            _fault_inject_after_step=1,
        )
    except RuntimeError as exc:
        if "Injected fault" in str(exc):
            caught_fault = True
        else:
            raise
    assert caught_fault, "Fault injection did not trigger!"
    for mod in syn.modules():
        assert not isinstance(mod, _LowRankLinearAdapter), "Adapter wrapper leaked after fault!"
    for li, layer in enumerate(layers):
        for _, _, lin in _get_target_linear_specs(layer, "mlp"):
            assert isinstance(lin, nn.Linear)
    # Bitwise equality of EVERY weight vs pre-sleep base after fault rollback!
    for k, p in syn.state_dict().items():
        if k in pre_sleep_sd:
            assert torch.equal(p, pre_sleep_sd[k]), f"Atomic rollback failed on {k}!"
    from unittest.mock import patch
    with patch(__name__ + ".measure_bg_energy", side_effect=RuntimeError("calibration fixture")):
        try:
            run_code_sleep_consolidation(
                syn, ctok, ctrl, down_snap, [projected], [], wt_bg, kl_ancs,
                mode="nrem_sleep_code", sleep_rank=4, sleep_epochs=1, nrem_target_dream_items=3,
                max_api_tokens=4, max_dream_tokens=4,
            )
        except RuntimeError as exc:
            assert str(exc) == "calibration fixture"
        else:
            raise AssertionError("Missed post-merge calibration fault")
    assert all(torch.equal(p, pre_sleep_sd[k]) for k, p in syn.state_dict().items())
    assert len(ctrl.repo_slots) and int(ctrl.usage_count.sum()) > 0
    print("  [PASS 5/7] Optimizer and post-merge calibration faults restored exact post-Wake weights")

    # 6. End-to-end resampling, projection, compute matching, and Wake wipe.
    ctrl.remove_wrappers()
    syn.to(torch.bfloat16)
    down_snap = snapshot_down_weights_cpu([get_mlp_projections(l)[2] for l in layers])
    bases = _build_background_bases(syn, wt_bg, rank=4)
    frozen_bases = [[(basis.clone(), weights.clone()) for basis, weights in group] for group in bases]
    attempts = []
    raw_valid = "\n" + valid + " " * 280 + "\n"
    completions = iter([card, valid, valid, invalid[0][0], "broken", raw_valid])

    def generate_fixture(input_ids, do_sample=False, **kwargs):
        attempts.append(do_sample)
        return input_ids

    syn.generate = generate_fixture
    ctok.decode = lambda *args, **kwargs: next(completions)
    ctrl = make_repo_scoped_wonm(syn, cfg)
    ctrl.calibrate_background([wt_bg[i : i + 2] for i in range(0, 4, 2)])
    ctrl.learn_repo_view("demo_pkg", x_ce, y_ce, prompt_start=0, prompt_end=6)
    ev_schema = run_code_sleep_consolidation(
        syn, ctok, ctrl, down_snap, [projected], [], wt_bg, kl_ancs,
        mode="schema_sleep_code", sleep_rank=4, sleep_epochs=3, sleep_stop_loss=0,
        sleep_bsz=2, n_templates_active=1, dream_candidates=3, ortho_bases=bases,
        sleep_lr=1.5e-4, lambda_kl=8.0,
    )
    assert attempts == [False, False, False, False, True, True]
    assert ev_schema["n_schema_kept"] == 1 and ev_schema["n_candidate_generations"] == 3
    assert ev_schema["schema_reject_reasons"] == {"unknown_keyword": 1, "too_short": 1}
    assert ev_schema["candidate_cuda_memory"] is None and ev_schema["mean_svd_energy_retained"] > 0
    assert all(p.dtype == torch.bfloat16 for p in syn.parameters())
    job, = json.loads(json.dumps(ev_schema["schema_dream_tasks"], allow_nan=False))
    recall, = ev_schema["recall_diagnostics"]
    assert recall["raw_generations"]["api"]["raw_generation"] == card
    assert job["repo"] == projected["id"] and job["template_idx"] == 0
    records = job["candidates"]
    assert [r["raw_generation"] for r in records] == [invalid[0][0], "broken", raw_valid]
    assert [r["rejection_reason"] for r in records] == ["unknown_keyword", "too_short", None]
    assert [r["accepted"] for r in records] == [False, False, True]
    for r in records:
        assert verify_signature_consistency(r["extracted_code"], job["repo"], card.strip()) == (
            r["ast_passed"], r["ast_reason"])
    seeds = [_candidate_seed(42, 1, "demo_pkg", 0, idx) for idx in (1, 2)]
    assert [r["seed"] for r in records] == [None, *seeds] and len(set(seeds)) == 2

    def sample_fixture(input_ids, **kwargs):
        assert input_ids.shape[0] == 1 and kwargs["do_sample"]
        return torch.cat((input_ids, torch.randint(2, 64, (1, 12))), dim=1)

    syn.generate = sample_fixture
    ctok.decode = lambda ids, **kw: str(ids.tolist())
    rng_before = torch.get_rng_state()
    def sample(seed):
        return _generate_code_texts(syn, ctok, ["task"], 12, 1, sample_seed=seed)[0]
    first, second = map(sample, seeds)
    assert second == sample(seeds[1]) and first == sample(seeds[0]) and first != second
    assert torch.equal(torch.get_rng_state(), rng_before)

    assert all(
        torch.equal(actual, before)
        for group, frozen in zip(bases, frozen_bases, strict=True)
        for pair, before_pair in zip(group, frozen, strict=True)
        for actual, before in zip(pair, before_pair, strict=True)
    )
    syn.load_state_dict(pre_sleep_sd)
    syn.generate = _syn_gen.__get__(syn, type(syn))
    ctok = _CpuStubTok()
    ctrl = make_repo_scoped_wonm(syn, cfg)
    ctrl.calibrate_background([wt_bg[i : i + 2] for i in range(0, 4, 2)])
    ctrl.learn_repo_view("velox_ledger", x_ce, y_ce, prompt_start=0, prompt_end=6)
    ev_ok = run_code_sleep_consolidation(
        syn,
        ctok,
        ctrl,
        down_snap,
        active_repos=_sleep_inputs([REPOS_V1[0]]),
        sibling_repos=[],
        wt_bg_ids=wt_bg,
        kl_anchors=kl_ancs,
        mode="nrem_sleep_code",
        sleep_rank=4,
        sleep_epochs=3,
        sleep_stop_loss=0.0,
        sleep_bsz=2,
        sleep_lr=1e-2,
        lambda_kl=2.0,
        max_api_tokens=4,
        max_dream_tokens=4,
        nrem_target_dream_items=ev_schema["total_dream_items"],
        ortho_bases=bases,
    )
    assert ev_ok["total_dream_items"] == ev_schema["total_dream_items"]
    assert ev_ok["n_opt_steps"] == ev_schema["n_opt_steps"] > 0
    assert int((ctrl.usage_count > 0).sum().item()) == 0
    assert len(ctrl.repo_slots) == 0 and len(ctrl._undo_ledger) == 0
    for mod in syn.modules():
        assert not isinstance(mod, _LowRankLinearAdapter)
    print(
        f"  [PASS 6/7] Resampling, frozen protection, and matched Sleep verified "
        f"(items={ev_ok['total_dream_items']}, steps={ev_ok['n_opt_steps']}, kl={ev_ok['kl_anchor_last']:.5f}, 100% Wake wipe)"
    )

    # 7. Hardened Pytest Subprocess Env: gold tests pass AND parent secret canary does NOT leak!
    os.environ["WONM_SECRET_CANARY"] = "TOP_SECRET_DO_NOT_LEAK"
    try:
        canary_test = (
            "import os\n"
            "def test_no_env_leak():\n"
            "    assert 'WONM_SECRET_CANARY' not in os.environ\n"
        )
        ok_can, err_can = run_repo_pytest_isolated({}, "x = 1\n", canary_test)
        assert ok_can, f"Sanitized env leaked parent variable: {err_can}"
        for spec in REPOS_V1[:2] + MIGRATIONS_V2:
            ok_ev, err_ev = run_repo_pytest_isolated(spec["files"], spec["eval_gold"], spec["eval_pytest"])
            assert ok_ev, f"Gold eval failed for {spec['id']}: {err_ev}"
    finally:
        os.environ.pop("WONM_SECRET_CANARY", None)
    print("  [PASS 7/7] Hardened isolated pytest harness verified (0 parent env leakage + v1/v2 gold PASS)")
    print(f"=== SELF-TEST PASS in {time.perf_counter() - t0:.2f}s ===")
    return 0


# ---------------------------------------------------------------------------
# GPU Benchmark Runner (Strict Wake Parity + Compute-Matched NREM + Hardened Grader)
# ---------------------------------------------------------------------------
def _validation_kl(cached_logp, student_logits):
    """Full-vocabulary KL per scored token, including the FP16 cache floor."""
    vocab = student_logits.shape[-1]
    if cached_logp.shape != student_logits.shape:
        raise ValueError("Validation KL requires matching teacher and student token grids")
    rows = []
    # Normalize both distributions in FP64 in small chunks. Only validation
    # uses this path. The optimizer keeps its sparse coarsened KL anchor.
    for p, q in zip(cached_logp.reshape(-1, vocab).split(16),
                    student_logits.reshape(-1, vocab).split(16), strict=True):
        lp = p.to(device=q.device, dtype=torch.float64).log_softmax(-1)
        lq = q.double().log_softmax(-1)
        terms = torch.where(lp.isneginf(), 0., lp.exp() * (lp - lq))
        rows.append(terms.sum(-1))
    return torch.cat(rows).reshape(student_logits.shape[:-1])


@torch.no_grad()
def _validation_metrics(model, val_ids, base_lp_cache):
    device = next(model.parameters()).device
    loss_sum, n_tok, kl_sum, kl_tok = 0.0, 0, 0.0, 0
    for ci, i in enumerate(range(0, val_ids.shape[0], 2)):
        b = val_ids[i : i + 2].to(device)
        out = model(input_ids=b, labels=b, use_cache=False)
        nt = b.shape[0] * (b.shape[1] - 1)
        loss_sum += float(out.loss.item()) * nt
        n_tok += nt
        if ci < len(base_lp_cache):
            kl = _validation_kl(base_lp_cache[ci], out.logits[:, :-1, :])
            kl_sum += float(kl.sum().item())
            kl_tok += int(kl.numel())
    wt_ppl = round(float(math.exp(min(20.0, loss_sum / max(1, n_tok)))), 3)
    wt_kl = round(kl_sum / max(1, kl_tok), 5)
    return {
        "wt_ppl": wt_ppl,
        "wt_kl": wt_kl,
        "wt_kl_unrounded": kl_sum / kl_tok,
        "wt_kl_blocks": sum(len(cache) for cache in base_lp_cache), "wt_kl_tokens": kl_tok,
        "wt_ppl_blocks": len(val_ids), "wt_ppl_tokens": n_tok,
    }


def _result_path(args):
    if args.out:
        return Path(args.out)
    tag = args.model.replace("/", "_").lower()
    return Path(args.workdir) / "results" / f"repo_sleep_v3_2_{tag}_s{args.seed}_{uuid4().hex}.json"


def _save_results(path, results):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".tmp",
                                     mode="w", encoding="utf-8", delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(results, f, indent=2, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
            f.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def _wake_settings(ctrl):
    return dict(weight_rms_scale=ctrl.w_scale, effective_step_scale=ctrl.cfg.step_scale * ctrl.w_scale,
                effective_max_lr=ctrl.cfg.max_lr * ctrl.w_scale)


def _wake_views(tok, spec, max_seq_len=1024):
    """Supervised Wake aborts on overflow, identically in all arms."""
    examples = [(_make_atomic_qa_prompt(tok, q), a) for q, a in spec["atomic_views"]]
    for pkey, gkey in (("train_prompt", "train_gold"), ("train2_prompt", "train2_gold")):
        examples.append((_make_repo_code_prompt(tok, spec[pkey]), "```python\n" + spec[gkey] + "\n```"))
    views = []
    for index, (prompt, target) in enumerate(examples):
        info = {}
        built = build_boundary_safe_pair(tok, prompt, target, max_seq_len, telemetry=info)
        if built is None:
            raise ValueError(f"Invalid supervised Wake view {spec['id']}[{index}]: {info}")
        inp, labels, plen = built
        views.append((inp, labels, 0, plen))
    return views


def run_gpu_benchmark(args: argparse.Namespace) -> int:
    from datasets import load_dataset
    from transformers import AutoTokenizer
    from fast_wonm_kernel import WONMConfig

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    if "nrem_sleep_code" in methods and "schema_sleep_code" not in methods:
        raise ValueError("Exact NREM matching requires schema_sleep_code in the same run")
    if "nrem_sleep_code" in methods and methods.index("nrem_sleep_code") < methods.index("schema_sleep_code"):
        raise ValueError("Run schema_sleep_code before nrem_sleep_code to match its realized budget")

    out_path = _result_path(args)
    print(f"Run archive: {out_path}", flush=True)

    print(
        f"Loading {args.model} for Sleep-Consolidated Multi-File Coding Benchmark (v3.2 Hardened)...",
        flush=True,
    )
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"
    # Validate every supervised target before loading or editing any model weights.
    v1_views = {r["id"]: _wake_views(tok, r, args.max_train_tokens) for r in REPOS_V1}
    v2_views = {r["id"]: _wake_views(tok, r, args.max_train_tokens) for r in MIGRATIONS_V2}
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
            lst.append(
                {
                    "subject": row["subject"],
                    "question": row["question"],
                    "choices": list(row["choices"]),
                    "answer": int(row["answer"]),
                }
            )
    mmlu_items = [x for s in sorted(by_subj) for x in by_subj[s]]

    base_lp_cache = []
    with torch.no_grad():
        for i in range(0, 12, 2):
            b = val_ids[i : i + 2].to(device)
            lp = F.log_softmax(model(input_ids=b, use_cache=False).logits[:, :-1, :].float(), dim=-1).to(torch.float16).cpu()
            base_lp_cache.append(lp)
    kl_anchors = cache_topk_anchor_logprobs(model, bg_ids[:32], top_k_vocab=64)
    ortho_diagnostics = []
    ortho_bases = (_build_background_bases(model, bg_ids, diagnostics=ortho_diagnostics)
                   if args.ortho_sleep else None)
    snap = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    def restore_base() -> None:
        with torch.no_grad():
            for k, v in model.state_dict().items():
                v.copy_(snap[k], non_blocking=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        model.eval()

    def batched_generate(prompts, max_new_tokens=448, bsz=6):
        return _generate_code_texts(model, tok, prompts, max_new_tokens, bsz, prompt_limit=1024)

    def grade_repo_batch(
        specs: list[dict[str, Any]],
        prompt_key: str,
        pytest_key: str,
        check_stale: bool = False,
    ) -> tuple[float, list[dict[str, Any]], Optional[float], float, float]:
        if not specs:
            return 0.0, [], None, 0.0, 0.0
        prompts = [_make_repo_code_prompt(tok, s[prompt_key]) for s in specs]
        raw_outs = batched_generate(prompts, max_new_tokens=args.max_dream_tokens, bsz=min(6, len(prompts)))
        details: list[dict[str, Any]] = []
        zero_stale_flags: list[bool] = []
        imp_recalls: list[float] = []
        sym_recalls: list[float] = []
        for spec, prompt, raw in zip(specs, prompts, raw_outs, strict=True):
            code = extract_python_code(raw, preserve_leading_indent=False)
            ok, pytest_out = run_repo_pytest_isolated(spec["files"], code, spec[pytest_key])
            reason = classify_pytest_failure(raw, code, ok, pytest_out)
            recall_info = compute_cross_file_import_recall(
                code, spec["required_imports"], spec["required_symbols"]
            )
            imp_recalls.append(recall_info["import_recall_pct"])
            sym_recalls.append(recall_info["symbol_recall_pct"])
            rec: dict[str, Any] = {
                "repo": spec["id"],
                "passed": ok,
                "reason": reason,
                "import_recall_pct": recall_info["import_recall_pct"],
                "symbol_recall_pct": recall_info["symbol_recall_pct"],
                "task": prompt_key, "prompt": prompt, "raw_generation": raw, "extracted_code": code,
                "code_head": code[:260],
                "err_tail": "" if ok else pytest_out[-260:],
            }
            if check_stale:
                stale = has_stale_symbols(code, spec["stale_v1_symbols"])
                rec["stale_symbols"] = stale
                zero_stale_flags.append(len(stale) == 0)
            details.append(rec)
        pass_pct = round(100.0 * sum(1 for d in details if d["passed"]) / len(details), 1)
        zero_stale_pct = (
            round(100.0 * sum(zero_stale_flags) / len(zero_stale_flags), 1) if check_stale else None
        )
        mean_imp = round(sum(imp_recalls) / max(1, len(imp_recalls)), 1)
        mean_sym = round(sum(sym_recalls) / max(1, len(sym_recalls)), 1)
        return pass_pct, details, zero_stale_pct, mean_imp, mean_sym

    @torch.no_grad()
    def eval_all(phase: str, base_he_flags: Optional[list[bool]] = None) -> dict[str, Any]:
        migrated_ids = {m["id"] for m in MIGRATIONS_V2}
        out_ev: dict[str, Any] = {}

        if phase == "v1":
            v1_unseen_pct, v1_unseen_det, _, v1_imp_rec, v1_sym_rec = grade_repo_batch(
                REPOS_V1, "eval_prompt", "eval_pytest"
            )
            v1_a1_pct, v1_a1_det, _, _, _ = grade_repo_batch(REPOS_V1, "train_prompt", "train_pytest")
            v1_a2_pct, v1_a2_det, _, _, _ = grade_repo_batch(REPOS_V1, "train2_prompt", "train2_pytest")
            v1_seen_pct = round(0.5 * (v1_a1_pct + v1_a2_pct), 1)
            out_ev.update(
                {
                    "v1_unseen_pct": v1_unseen_pct,
                    "v1_unseen_passed": sum(1 for d in v1_unseen_det if d["passed"]),
                    "v1_unseen_total": len(v1_unseen_det),
                    "cross_file_import_recall_pct": v1_imp_rec,
                    "v1_unseen_symbol_recall_pct": v1_sym_rec,
                    "v1_seen_pct": v1_seen_pct,
                    "v1_seen_a1_pct": v1_a1_pct,
                    "v1_seen_a2_pct": v1_a2_pct,
                    "v1_unseen_reasons": _tally_reasons(v1_unseen_det),
                    "v1_seen_reasons": _tally_reasons(v1_a1_det + v1_a2_det),
                    "v1_unseen_details": v1_unseen_det,
                    "v1_seen_details": v1_a1_det + v1_a2_det,
                }
            )
        else:
            siblings = [r for r in REPOS_V1 if r["id"] not in migrated_ids]
            sib_pct, sib_det, _, sib_imp_rec, sib_sym_rec = grade_repo_batch(
                siblings, "eval_prompt", "eval_pytest"
            )
            sib_a1_pct, sib_a1_det, _, _, _ = grade_repo_batch(siblings, "train_prompt", "train_pytest")
            sib_a2_pct, sib_a2_det, _, _, _ = grade_repo_batch(siblings, "train2_prompt", "train2_pytest")
            mig_unseen_pct, mig_unseen_det, mig_zero_stale_pct, mig_imp_rec, mig_sym_rec = grade_repo_batch(
                MIGRATIONS_V2, "eval_prompt", "eval_pytest", check_stale=True
            )
            mig_a1_pct, mig_a1_det, _, _, _ = grade_repo_batch(
                MIGRATIONS_V2, "train_prompt", "train_pytest", check_stale=True
            )
            mig_a2_pct, mig_a2_det, _, _, _ = grade_repo_batch(
                MIGRATIONS_V2, "train2_prompt", "train2_pytest", check_stale=True
            )
            mig_seen_pct = round(0.5 * (mig_a1_pct + mig_a2_pct), 1)
            out_ev.update(
                {
                    "v2_migration_pct": mig_unseen_pct,
                    "v2_migration_passed": sum(1 for d in mig_unseen_det if d["passed"]),
                    "v2_migration_total": len(mig_unseen_det),
                    "v2_migration_import_recall_pct": mig_imp_rec,
                    "v2_migration_symbol_recall_pct": mig_sym_rec,
                    "v2_seen_pct": mig_seen_pct,
                    "v2_zero_stale_pct": mig_zero_stale_pct,
                    "sibling_ret_pct": sib_pct,
                    "sibling_passed": sum(1 for d in sib_det if d["passed"]),
                    "sibling_total": len(sib_det),
                    "sibling_seen_ret_pct": round(0.5 * (sib_a1_pct + sib_a2_pct), 1),
                    "sibling_import_recall_pct": sib_imp_rec,
                    "sibling_symbol_recall_pct": sib_sym_rec,
                    "v2_migration_reasons": _tally_reasons(mig_unseen_det),
                    "sibling_reasons": _tally_reasons(sib_det),
                    "v2_migration_details": mig_unseen_det,
                    "sibling_details": sib_det,
                    "v2_seen_details": mig_a1_det + mig_a2_det,
                    "sibling_seen_details": sib_a1_det + sib_a2_det,
                }
            )

        he_prompts = [_make_he_prompt(tok, h) for h in he_ds]
        he_preds = batched_generate(he_prompts, max_new_tokens=256, bsz=8)
        he_flags = [
            run_humaneval_test_isolated(h["prompt"], pred, h["test"], h["entry_point"])
            for h, pred in zip(he_ds, he_preds)
        ]
        he_pct = round(100.0 * sum(he_flags) / max(1, len(he_flags)), 1)
        if base_he_flags is not None:
            known_idx = [i for i, f in enumerate(base_he_flags) if f]
            he_ret = round(100.0 * sum(he_flags[i] for i in known_idx) / max(1, len(known_idx)), 1)
        else:
            he_ret = 100.0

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
                            "content": (
                                f"{x['question']}\n"
                                + "\n".join(f"{l}. {c}" for l, c in zip("ABCD", x["choices"]))
                                + "\nAnswer:"
                            ),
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

        out_ev.update(
            {
                "humaneval_details": [
                    {"task_id": h["task_id"], "prompt": prompt, "raw_generation": raw, "passed": passed}
                    for h, prompt, raw, passed in zip(he_ds, he_prompts, he_preds, he_flags, strict=True)
                ],
                "humaneval_pct": he_pct,
                "humaneval_ret_pct": he_ret,
                "mmlu_285_pct": mmlu_pct,
                **_validation_metrics(model, val_ids, base_lp_cache),
                "_he_flags": he_flags,
            }
        )
        return out_ev

    base_v1 = eval_all("v1")
    base_he_flags = base_v1.pop("_he_flags")
    print(
        f"[BASE] v1_unseen={base_v1['v1_unseen_pct']}% | imp_rec={base_v1['cross_file_import_recall_pct']}% | "
        f"v1_seen={base_v1['v1_seen_pct']}% | HE={base_v1['humaneval_pct']}% | "
        f"MMLU={base_v1['mmlu_285_pct']}% | PPL={base_v1['wt_ppl']} | KL={base_v1['wt_kl']}",
        flush=True,
    )

    results: dict[str, Any] = {
        "model": args.model,
        "version": "repo_sleep_v3.2_hardened",
        "config": {
            "view_k": args.view_k,
            "wonm_scale": args.wonm_scale, "wonm_max_lr": args.wonm_max_lr,
            "wake_target_overflow": "abort_before_training", "schema_target_overflow": "reject_and_retry",
            "max_training_sequence_tokens": args.max_train_tokens, "ortho_calibration": ortho_diagnostics,
            "seed_only": args.seed_only,
            "phase2_controller": {"wake_only_wonm": "rollback_migrated_repo", "sleep_arms": "fresh"},
            "matched_budget_units": ["dream_rows", "optimizer_steps"],
            "wonm_steps": args.wonm_steps,
            "stop_loss": args.stop_loss,
            "sleep_rank": args.sleep_rank,
            "sleep_epochs": args.sleep_epochs,
            "sleep_stop_loss": 0.0,
            "dream_candidates": args.dream_candidates,
            "ortho_sleep": args.ortho_sleep,
            "sleep_bsz": args.sleep_bsz,
            "sleep_lr": args.sleep_lr,
            "lambda_kl": args.lambda_kl,
            "sleep_targets": args.sleep_targets,
            "max_api_tokens": args.max_api_tokens,
            "max_dream_tokens": args.max_dream_tokens,
            "seed": args.seed,
        },
        "base": base_v1,
        "wt_kl_unedited_floor": base_v1["wt_kl_unrounded"],
        "runs": [],
    }
    _save_results(out_path, results)

    migrated_ids = {m["id"] for m in MIGRATIONS_V2}
    siblings_v1 = [r for r in REPOS_V1 if r["id"] not in migrated_ids]
    # Match realized dream rows and optimizer steps independently per phase.
    schema_dream_budget: dict[int, int] = {}
    schema_steps: dict[int, int] = {}

    def _make_uniform_wake_cfg() -> WONMConfig:
        """STRICT Phase 1 & Phase 2 Wake Parity across ALL arms!"""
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

    for mname in methods:
        if mname not in ("schema_sleep_code", "nrem_sleep_code", "wake_only_wonm"):
            raise ValueError(f"Unknown method: {mname}")
        restore_base()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.time()
        train_trace: list[dict[str, Any]] = []
        sleep_events: list[dict[str, Any]] = []

        def checkpoint(stage):
            arm["stage"] = stage
            _save_results(out_path, results)

        ctrl = make_repo_scoped_wonm(model, _make_uniform_wake_cfg())
        arm = {"name": mname, "train_trace": train_trace, "sleep_events": sleep_events,
               "wake_settings": {"v1": _wake_settings(ctrl)}}
        results["in_progress"] = arm
        ctrl.calibrate_background([bg_ids[i : i + 2] for i in range(0, bg_ids.shape[0], 2)])
        layers = get_decoder_layers(model)

        # ---- Phase 1: Wake on all 6 v1 repos sequentially (STRICT parity across all arms!) ----
        if mname != "wake_only_wonm":
            c1_start_down = snapshot_down_weights_cpu([get_mlp_projections(l)[2] for l in layers])
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        for idx_r, repo in enumerate(REPOS_V1, 1):
            views = v1_views[repo["id"]]
            lbs, las = [], []
            for inp, lbl, ps, pe in views:
                info = ctrl.learn_repo_view(repo["id"], inp, lbl, prompt_start=ps, prompt_end=pe)
                lbs.append(info["loss_before"])
                las.append(info["loss_after"])
            lb_m, la_m = sum(lbs) / len(lbs), sum(las) / len(las)
            train_trace.append(
                {
                    "phase": "v1_wake",
                    "repo": repo["id"],
                    "loss_before": round(lb_m, 4),
                    "loss_after": round(la_m, 4),
                }
            )
            print(
                f"  [{mname} v1-wake] {idx_r}/{len(REPOS_V1)} {repo['id']}: "
                f"loss {lb_m:.3f} -> {la_m:.3f} | VRAM={torch.cuda.memory_allocated() / 1e9:.2f}GB",
                flush=True,
            )
        model.gradient_checkpointing_disable()

        checkpoint("v1_wake_complete")

        # ---- Phase 1 Sleep ----
        if mname in ("schema_sleep_code", "nrem_sleep_code"):
            ev_s1 = run_code_sleep_consolidation(
                model,
                tok,
                ctrl,
                c1_start_down,
                active_repos=_sleep_inputs(REPOS_V1),
                sibling_repos=[],
                wt_bg_ids=bg_ids,
                kl_anchors=kl_anchors,
                mode=mname,
                sleep_rank=args.sleep_rank,
                sleep_epochs=args.sleep_epochs,
                sleep_stop_loss=0.0,
                sleep_bsz=args.sleep_bsz,
                sleep_lr=args.sleep_lr,
                lambda_kl=args.lambda_kl,
                sleep_targets=args.sleep_targets,
                n_templates_active=8,
                n_templates_sibling=0,
                active_oversample=1,
                strict_v2=False,
                max_api_tokens=args.max_api_tokens,
                max_dream_tokens=args.max_dream_tokens,
                nrem_target_dream_items=schema_dream_budget.get(1),
                dream_candidates=args.dream_candidates,
                ortho_bases=ortho_bases,
                seed=args.seed, seed_only=args.seed_only, max_seq_len=args.max_train_tokens,
                cycle_idx=1,
            )
            if mname == "schema_sleep_code":
                schema_dream_budget[1] = ev_s1["total_dream_items"]
                schema_steps[1] = ev_s1["n_opt_steps"]
            elif ev_s1["n_opt_steps"] != schema_steps[1]:
                raise RuntimeError("NREM optimizer steps differ from schema Sleep")
            del c1_start_down
            sleep_events.append(ev_s1)
            checkpoint("v1_sleep_complete")
            print(
                f"  [{mname} Sleep#1] wake={ev_s1['n_wake_dreams']} | "
                f"schema={ev_s1['n_schema_kept']}/{ev_s1['n_schema_attempted']} "
                f"(rej={ev_s1['schema_reject_reasons']}) | items={ev_s1['total_dream_items']} "
                f"(ep={ev_s1['sleep_epochs_run']}/{ev_s1['sleep_epochs_max']}, steps={ev_s1['n_opt_steps']}) | "
                f"svd_e={ev_s1['mean_svd_energy_retained']:.3f} | loss {ev_s1['dream_loss_first']:.3f}->{ev_s1['dream_loss_last']:.4f} | "
                f"kl_anc={ev_s1['kl_anchor_last']:.5f} | {ev_s1['sleep_sec']}s",
                flush=True,
            )

        ev_v1 = eval_all("v1", base_he_flags=base_he_flags)
        ev_v1.pop("_he_flags")
        arm["phase1_v1"] = ev_v1
        checkpoint("v1_evaluated")
        print(
            f"[{mname} Phase1] unseen={ev_v1['v1_unseen_pct']}% ({ev_v1['v1_unseen_passed']}/{ev_v1['v1_unseen_total']}) | "
            f"imp_rec={ev_v1['cross_file_import_recall_pct']}% | sym_rec={ev_v1['v1_unseen_symbol_recall_pct']}% | "
            f"seen={ev_v1['v1_seen_pct']}% | HE={ev_v1['humaneval_pct']}% (Ret={ev_v1['humaneval_ret_pct']}%) | "
            f"MMLU={ev_v1['mmlu_285_pct']}% | KL={ev_v1['wt_kl']:.5f} | reasons={ev_v1['v1_unseen_reasons']}",
            flush=True,
        )

        # ---- Phase 2: Wake on 2 breaking v2 migrations (STRICT Wake parity across ALL arms!) ----
        if mname in ("schema_sleep_code", "nrem_sleep_code"):
            ctrl = make_repo_scoped_wonm(model, _make_uniform_wake_cfg())
            ctrl.calibrate_background([bg_ids[i : i + 2] for i in range(0, bg_ids.shape[0], 2)])

        arm["wake_settings"]["v2"] = _wake_settings(ctrl)
        if mname != "wake_only_wonm":
            c2_start_down = snapshot_down_weights_cpu([get_mlp_projections(l)[2] for l in layers])
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        for idx_m, mig in enumerate(MIGRATIONS_V2, 1):
            n_rolled = ctrl.rollback_repo(mig["id"]) if mname == "wake_only_wonm" else 0
            views = v2_views[mig["id"]]
            lbs, las = [], []
            for inp, lbl, ps, pe in views:
                info = ctrl.learn_repo_view(f"{mig['id']}_v2", inp, lbl, prompt_start=ps, prompt_end=pe)
                lbs.append(info["loss_before"])
                las.append(info["loss_after"])
            lb_m, la_m = sum(lbs) / len(lbs), sum(las) / len(las)
            train_trace.append(
                {
                    "phase": "v2_wake",
                    "repo": mig["id"],
                    "rolled_back_v1_slots": n_rolled,
                    "loss_before": round(lb_m, 4),
                    "loss_after": round(la_m, 4),
                }
            )
            print(
                f"  [{mname} v2-wake] {idx_m}/{len(MIGRATIONS_V2)} {mig['id']}: "
                f"loss {lb_m:.3f} -> {la_m:.3f}",
                flush=True,
            )
        model.gradient_checkpointing_disable()

        checkpoint("v2_wake_complete")

        # ---- Phase 2 Sleep ----
        if mname in ("schema_sleep_code", "nrem_sleep_code"):
            ev_s2 = run_code_sleep_consolidation(
                model,
                tok,
                ctrl,
                c2_start_down,
                active_repos=_sleep_inputs(MIGRATIONS_V2),
                sibling_repos=_sleep_inputs(siblings_v1),
                wt_bg_ids=bg_ids,
                kl_anchors=kl_anchors,
                mode=mname,
                sleep_rank=args.sleep_rank,
                sleep_epochs=args.sleep_epochs,
                sleep_stop_loss=0.0,
                sleep_bsz=args.sleep_bsz,
                sleep_lr=args.sleep_lr,
                lambda_kl=args.lambda_kl,
                sleep_targets=args.sleep_targets,
                n_templates_active=8,
                n_templates_sibling=4,
                active_oversample=2,
                strict_v2=True,
                max_api_tokens=args.max_api_tokens,
                max_dream_tokens=args.max_dream_tokens,
                nrem_target_dream_items=schema_dream_budget.get(2),
                dream_candidates=args.dream_candidates,
                ortho_bases=ortho_bases,
                seed=args.seed, seed_only=args.seed_only, max_seq_len=args.max_train_tokens,
                cycle_idx=2,
            )
            if mname == "schema_sleep_code":
                schema_dream_budget[2] = ev_s2["total_dream_items"]
                schema_steps[2] = ev_s2["n_opt_steps"]
            elif ev_s2["n_opt_steps"] != schema_steps[2]:
                raise RuntimeError("NREM optimizer steps differ from schema Sleep")
            del c2_start_down
            sleep_events.append(ev_s2)
            checkpoint("v2_sleep_complete")
            print(
                f"  [{mname} Sleep#2] wake={ev_s2['n_wake_dreams']} | "
                f"schema={ev_s2['n_schema_kept']}/{ev_s2['n_schema_attempted']} "
                f"(rej={ev_s2['schema_reject_reasons']}) | items={ev_s2['total_dream_items']} "
                f"(ep={ev_s2['sleep_epochs_run']}/{ev_s2['sleep_epochs_max']}, steps={ev_s2['n_opt_steps']}) | "
                f"svd_e={ev_s2['mean_svd_energy_retained']:.3f} | loss {ev_s2['dream_loss_first']:.3f}->{ev_s2['dream_loss_last']:.4f} | "
                f"kl_anc={ev_s2['kl_anchor_last']:.5f} | {ev_s2['sleep_sec']}s",
                flush=True,
            )
        else:
            ctrl.remove_wrappers()

        ev_v2 = eval_all("v2", base_he_flags=base_he_flags)
        ev_v2.pop("_he_flags")
        # Candidate-only measurements reset the allocator counter. Include every preceding interval.
        peaks = [torch.cuda.max_memory_allocated(device)] if device.type == "cuda" else [0]
        for event in sleep_events:
            if event["candidate_cuda_memory"]:
                peaks.append(event["candidate_cuda_memory"]["prior_peak_allocated_bytes"])
        peak_gb = round(max(peaks) / 1e9, 2)
        print(
            f"[{mname} Phase2] v2_mig={ev_v2['v2_migration_pct']}% ({ev_v2['v2_migration_passed']}/{ev_v2['v2_migration_total']}, "
            f"imp={ev_v2['v2_migration_import_recall_pct']}%) | v2_seen={ev_v2['v2_seen_pct']}% | "
            f"zero_stale={ev_v2['v2_zero_stale_pct']}% | sib_unseen={ev_v2['sibling_ret_pct']}% "
            f"(sib_seen={ev_v2['sibling_seen_ret_pct']}%, imp={ev_v2['sibling_import_recall_pct']}%) | "
            f"HE={ev_v2['humaneval_pct']}% | MMLU={ev_v2['mmlu_285_pct']}% | KL={ev_v2['wt_kl']:.5f} | peak={peak_gb}GB",
            flush=True,
        )

        arm.update(stage="complete", sec=round(time.time() - t0, 1), peak_vram_gb=peak_gb, phase2_v2=ev_v2)
        results["runs"].append(results.pop("in_progress"))
        _save_results(out_path, results)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"Saved Sleep-Code-WONM v3.2 (hardened) results to {out_path}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description="WONM v2 Pillar 3B (v3.2 Hardened): Sleep-Consolidated Multi-File Continual Coding"
    )
    ap.add_argument("--self-test", action="store_true", help="Run 7/7 CPU hardening & isolated pytest self-test")
    ap.add_argument("--model", type=str, default="Qwen/Qwen3-4B")
    ap.add_argument("--methods", type=str, default="schema_sleep_code,nrem_sleep_code,wake_only_wonm")
    ap.add_argument("--workdir", type=str, default=str(Path(__file__).resolve().parent))
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--n-humaneval", type=int, default=40)
    ap.add_argument("--view-k", type=int, default=512)
    ap.add_argument("--wonm-scale", type=float, default=0.45)
    ap.add_argument("--wonm-max-lr", type=float, default=0.80)
    ap.add_argument("--wonm-steps", type=int, default=16)
    ap.add_argument("--stop-loss", type=float, default=0.012)
    ap.add_argument("--sleep-rank", type=int, default=64)
    ap.add_argument("--sleep-epochs", type=int, default=14)
    ap.add_argument("--seed-only", action="store_true", help="Explicit SVD-only control, requires --sleep-epochs 0")
    ap.add_argument("--max-train-tokens", type=int, default=1024,
                    help="Complete prompt plus supervised target and terminator budget for every arm")
    ap.add_argument("--dream-candidates", type=int, choices=(2, 3), default=2,
                    help="Maximum candidates per template, including the greedy first attempt")
    ap.add_argument("--ortho-sleep", action="store_true",
                    help="Apply a fixed WikiText-calibrated ridge projector to both Sleep arms")
    ap.add_argument("--sleep-bsz", type=int, default=6)
    ap.add_argument("--sleep-lr", type=float, default=2e-4)
    ap.add_argument("--lambda-kl", type=float, default=5.0)
    ap.add_argument("--sleep-targets", type=str, default="mlp", choices=["mlp", "all"])
    ap.add_argument("--max-api-tokens", type=int, default=448)
    ap.add_argument("--max-dream-tokens", type=int, default=448)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.self_test:
        return self_test_code_sleep()
    if args.seed_only != (args.sleep_epochs == 0) or args.sleep_epochs < 0 or args.max_train_tokens < 1:
        ap.error("Use positive epochs for training or --seed-only --sleep-epochs 0, and a positive token budget")
    if args.ortho_sleep and args.sleep_targets != "mlp":
        ap.error("--ortho-sleep requires --sleep-targets mlp")
    return run_gpu_benchmark(args)


if __name__ == "__main__":
    raise SystemExit(main())
