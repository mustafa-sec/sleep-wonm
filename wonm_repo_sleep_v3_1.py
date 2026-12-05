#!/usr/bin/env python3
"""
WONM v2 Pillar 3B (v3.1 Hardened): Sleep-Consolidated Multi-File Continual Coding
(`wonm_repo_sleep_v3_1.py`)
==================================================================================

Upgrades `wonm_repo_sleep_v3.py` (keeping v3.0 untouched!) with full Sleep #1
convergence, complete API card recall across all 6 repositories, and every
Area-Chair methodological hardening fix:

  1. Full Sleep Convergence & Unclipped API Recall (12 GB RTX 3060 safe <= 11.4 GB):
     - `--sleep-rank 64`, `--sleep-epochs 14` with clean early stopping when
       mean epoch dream loss `< 0.005` (`--sleep-stop-loss 0.005`), `--sleep-lr 2e-4`,
       `--max-api-tokens 448`, `--max-dream-tokens 448`.
     - Memory-exact target-only `lm_head` cross-entropy (`_fast_masked_ce_loss`)
       + gradient checkpointing + micro-batching saves >800 MB peak VRAM so
       rank-64 MLP consolidation stays comfortably inside 12 GB RTX 3060 VRAM.
  2. Strict Phase 1 & Phase 2 Wake Parity:
     - Identical `wonm_steps = 16`, `stop_loss = 0.012` across ALL arms
       (`schema_sleep_code`, `nrem_sleep_code`, `wake_only_wonm`) in BOTH
       Phase 1 and Phase 2 (zero arm-specific Wake schedule discrepancies).
  3. Compute/Step-Matched `nrem_sleep_code`:
     - Equalizes per-epoch dream items and optimizer step budget between
       `nrem_sleep_code` and `schema_sleep_code` via balanced round-robin
       replication of NREM Wake self-dreams to the exact schema dream count.
  4. Fail-Closed AST Self-Consistency & Tokenizer-Safe Dream Masking:
     - `verify_dream_self_consistency` fails closed (`"empty_recalled_api"`)
       whenever `recalled_api` declares zero symbols (never bypasses validation).
     - `_add_dream` and `build_atomic_repo_views` construct token sequences as
       explicit `p_ids + target_ids` concatenation so BPE merges at the prompt
       boundary cannot shift the `-100` prompt mask.
  5. Exact Coarsened Top-K + Other-Mass KL (`exact_coarsened_topk_kl`):
     - Includes the explicit residual `other`-mass bucket
       `p_other * (log p_other - log q_other)` in FP64 on the coarsened partition,
       guaranteed `>= 0` by Data Processing Inequality (eliminating truncated-KL
       sign-flip artifacts).
  6. Atomic Merge Safety:
     - Merges Sleep adapters into base weights ONLY when `succeeded == True`;
       unwraps cleanly to untouched `ad.base` in `finally:` on any exception.
  7. Hardened Pytest Subprocess Isolation (`run_repo_pytest_isolated`):
     - Runs candidate code in a minimal sanitized environment (`PATH`, Windows
       `SYSTEMROOT`/`COMSPEC`/`WINDIR` only, `PYTHONPATH = temp_dir` only,
       `PYTHONDONTWRITEBYTECODE=1`, `PYTHONNOUSERSITE=1`,
       `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`) without copying `os.environ`.

CPU Self-Test (verifies all 7 hardening invariants + zero leakage + isolated pytest):
  python3 wonm_repo_sleep_v3_1.py --self-test

GPU Run (RTX 3060 12 GB or Linux GPU):
  python3 wonm_repo_sleep_v3_1.py --model Qwen/Qwen3-4B --methods schema_sleep_code,nrem_sleep_code,wake_only_wonm --workdir .
"""
from __future__ import annotations

import argparse
import ast
import gc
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
from wonm_sleep_v2 import (  # noqa: E402
    _LowRankLinearAdapter,
    cache_topk_anchor_logprobs,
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
    eps: float = 1e-12,
) -> torch.Tensor:
    """
    Exact KL divergence on the coarsened (K + 1)-bin partition {Top-K tokens} U {other}:
      D_KL(P_coarsened || Q_coarsened)
        = sum_{k in TopK} p_k * (log p_k - log q_k)
          + p_other * (log p_other - log q_other)
    where p_other = 1 - sum_{k in TopK} p_k and q_other = 1 - sum_{k in TopK} q_k.

    Computed in FP64 on the tiny `[B, T-1, K]` slice (zero `1 - sum(q_k)` cancellation
    loss) so Gibbs' inequality / Data Processing Inequality guarantees:
      0 <= D_KL(P_coarsened || Q_coarsened) <= D_KL(P_full || Q_full)
    with zero negative sign-flip artifacts!
    """
    stu_lsm = F.log_softmax(stu_logits.float(), dim=-1)
    q_lp = stu_lsm.gather(-1, anc_idx).double()          # [B, T-1, K]
    p_lp = anc_lp.double()                               # [B, T-1, K]
    p_k = p_lp.exp()
    q_k = q_lp.exp()

    kl_topk = (p_k * (p_lp - q_lp)).sum(dim=-1)          # [B, T-1]
    p_other = (1.0 - p_k.sum(dim=-1)).clamp(min=0.0)
    q_other = (1.0 - q_k.sum(dim=-1)).clamp(min=eps)
    other_term = torch.where(
        p_other > eps,
        p_other * (p_other.clamp(min=eps).log() - q_other.log()),
        torch.zeros_like(p_other),
    )
    # Mathematically >= 0 by DPI; tiny floor guards only 1e-15 FP64 rounding noise
    kl_pos = (kl_topk + other_term).clamp(min=0.0)
    return kl_pos.mean().to(dtype=torch.float32)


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
) -> Optional[tuple[torch.Tensor, torch.Tensor, int]]:
    """
    Constructs `(input_ids, labels, prompt_len)` via explicit `p_ids + target_ids`
    token-ID concatenation so BPE merges at the prompt/target seam can NEVER shift
    the `-100` prompt mask boundary.
    """
    t_clean = target_text.strip()
    if not t_clean:
        return None
    p_ids = list(tok(prompt_text, add_special_tokens=False).input_ids)
    t_ids = list(tok(t_clean, add_special_tokens=False).input_ids)
    eos = getattr(tok, "eos_token", None) or ""
    eos_ids = list(tok(eos, add_special_tokens=False).input_ids) if eos else []
    if not eos_ids and getattr(tok, "eos_token_id", None) is not None:
        ev = tok.eos_token_id
        eos_ids = [int(ev[0])] if isinstance(ev, (list, tuple)) else [int(ev)]

    target_ids = t_ids + eos_ids
    if len(target_ids) <= 2:
        return None
    f_ids = p_ids + target_ids
    if len(f_ids) > max_seq_len:
        f_ids = f_ids[:max_seq_len]
        if len(f_ids) <= len(p_ids) + 2:
            return None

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
            if isinstance(node, ast.ImportFrom) and node.module:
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
      3. `recalled_api` MUST declare at least one `{repo_id}` symbol — if `dec_all`
         is empty, FAILS CLOSED with `(False, "empty_recalled_api")` (never bypasses!).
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

    # Fail-closed: NEVER bypass symbol validation when recalled API has no declared symbols!
    if not dec_all:
        return False, "empty_recalled_api"

    repo_imports = 0
    for node in ast.walk(tree):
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
                    if mod.startswith(f"{repo_id}."):
                        if mod not in dec_submods:
                            return False, f"unknown_submod:{mod}"
                        if sym not in dec_submods[mod]:
                            return False, f"wrong_submod:{mod}.{sym}"
    if repo_imports == 0:
        return False, "no_repo_import"
    return True, "ok"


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
    if recalled_a1.strip():
        sys_msg += f"\nRecalled example 1:\n{recalled_a1}\n"
    if recalled_a2.strip():
        sys_msg += f"\nRecalled example 2:\n{recalled_a2}\n"
    return _apply_chat(
        tok,
        [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": task_prompt},
        ],
    )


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


def _replicate_balanced(
    items: list[tuple[torch.Tensor, torch.Tensor]],
    target_count: int,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Expand `items` in balanced round-robin order to match `target_count` exactly."""
    if not items or target_count <= len(items):
        return list(items)
    out = list(items)
    idx = 0
    while len(out) < target_count:
        out.append(items[idx % len(items)])
        idx += 1
    return out


# ---------------------------------------------------------------------------
# Sleep-Code-WONM v3.1 Consolidator (Hardened, Atomic, Exact Coarsened KL)
# ---------------------------------------------------------------------------
def run_code_sleep_consolidation(
    model: nn.Module,
    tok,
    ctrl,
    cycle_start_down_cpu: list[torch.Tensor],
    active_repos: list[dict[str, Any]],
    sibling_repos: list[dict[str, Any]],
    wt_bg_ids: torch.Tensor,
    kl_anchors: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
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
) -> dict[str, Any]:
    """
    Execute one hardened Sleep-Code-WONM v3.1 consolidation boundary:
      1. Hippocampal Self-Recall (Wake active, ZERO external labels, `max_api_tokens=448`).
      2. Economy SVD of `Delta_W_wake` & clean revert of `W_down` to `cycle_start_down_cpu`.
      3. Neocortical Schema Dreaming (`schema_sleep_code` only) with fail-closed AST
         self-consistency & boundary-safe tokenization; OR compute-matched balanced
         replication for `nrem_sleep_code`.
      4. SVD-Seeded + Exact Coarsened Top-K KL-Anchored Low-Rank Distillation with
         target-only masked CE, cosine LR, and clean early stopping (`< sleep_stop_loss`).
      5. ATOMIC merge: merges adapters ONLY if `succeeded == True`; unwraps to untouched
         `ad.base` in `finally:` on any error, then recalibrates `bg_e2` & wipes Wake slots.
    """
    t0 = time.time()
    device = next(model.parameters()).device
    was_training = model.training
    rng = random.Random(seed + 777 * cycle_idx)
    layers = get_decoder_layers(model)

    @torch.no_grad()
    def _gen_batch(
        prompts: list[str],
        max_new: int,
        bsz: int = 6,
        do_sample: bool = False,
        temp: float = 0.4,
    ) -> list[str]:
        if not prompts:
            return []
        model.eval()
        orig_side = getattr(tok, "padding_side", "right")
        tok.padding_side = "left"
        outs: list[str] = []
        for i in range(0, len(prompts), bsz):
            chunk = prompts[i : i + bsz]
            enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=1536).to(device)
            gen_kw: dict[str, Any] = {
                "max_new_tokens": max_new,
                "do_sample": do_sample,
                "pad_token_id": tok.pad_token_id,
            }
            if do_sample:
                gen_kw["temperature"] = temp
                gen_kw["top_p"] = 0.9
            else:
                gen_kw["temperature"] = None
                gen_kw["top_p"] = None
                gen_kw["top_k"] = None
            gen = model.generate(**enc, **gen_kw)
            plen = enc["input_ids"].shape[1]
            for row in gen:
                outs.append(tok.decode(row[plen:], skip_special_tokens=True).strip())
        tok.padding_side = orig_side
        return outs

    # 1. Hippocampal Self-Recall (while Wake is active; ZERO ground-truth labels!)
    recalled: dict[str, dict[str, Any]] = {}
    all_recall_specs: list[tuple[dict[str, Any], bool]] = (
        [(r, True) for r in active_repos] + [(r, False) for r in sibling_repos]
    )
    api_q_prompts: list[str] = []
    a1_prompts: list[str] = []
    a2_prompts: list[str] = []
    for spec, _is_act in all_recall_specs:
        q_api_txt = spec["atomic_views"][0][0]
        api_q_prompts.append(_make_atomic_qa_prompt(tok, q_api_txt))
        a1_prompts.append(_make_repo_code_prompt(tok, spec["train_prompt"]))
        a2_prompts.append(_make_repo_code_prompt(tok, spec["train2_prompt"]))

    rec_apis = _gen_batch(api_q_prompts, max_new=max_api_tokens, bsz=min(6, max(1, len(api_q_prompts))))
    rec_a1s = _gen_batch(a1_prompts, max_new=max_dream_tokens, bsz=min(6, max(1, len(a1_prompts))))
    rec_a2s = _gen_batch(a2_prompts, max_new=max_dream_tokens, bsz=min(6, max(1, len(a2_prompts))))

    recall_diagnostics: list[dict[str, Any]] = []
    for (spec, is_act), p_api, p_a1, p_a2, y_api, y_a1, y_a2 in zip(
        all_recall_specs, api_q_prompts, a1_prompts, a2_prompts, rec_apis, rec_a1s, rec_a2s
    ):
        api_code = extract_python_code(y_api, preserve_leading_indent=False)
        diag_rec = compute_cross_file_import_recall(api_code, spec["required_imports"], spec["required_symbols"])
        recalled[spec["id"]] = {
            "is_active": is_act,
            "p_api": p_api,
            "p_a1": p_a1,
            "p_a2": p_a2,
            "y_api": y_api,
            "y_a1": y_a1,
            "y_a2": y_a2,
        }
        recall_diagnostics.append(
            {
                "repo": spec["id"],
                "role": "active" if is_act else "sibling",
                "recalled_api_import_pct": diag_rec["import_recall_pct"],
                "recalled_api_symbol_pct": diag_rec["symbol_recall_pct"],
            }
        )

    # 2. Extract exact economy SVD of Delta_W_wake per layer & revert W_down cleanly to cycle start
    ctrl.remove_wrappers()

    svd_inits: list[tuple[Optional[torch.Tensor], Optional[torch.Tensor]]] = []
    svd_energies: list[float] = []
    with torch.no_grad():
        for li, layer in enumerate(layers):
            _, _, down_m = get_mlp_projections(layer)
            w0_cpu = cycle_start_down_cpu[li]
            diff = down_m.weight.data.float() - w0_cpu.to(device=device, dtype=torch.float32)
            col_norm2 = diff.pow(2).sum(dim=0)
            touched = torch.nonzero(col_norm2 > 1e-12, as_tuple=False).view(-1)
            init_B: Optional[torch.Tensor] = None
            init_A: Optional[torch.Tensor] = None
            if touched.numel() > 0:
                delta_cols = diff[:, touched]
                r_eff = min(sleep_rank, delta_cols.shape[0], delta_cols.shape[1])
                if r_eff > 0 and float(delta_cols.pow(2).sum().item()) > 1e-12:
                    U, S, Vh = torch.linalg.svd(delta_cols, full_matrices=False)
                    tot_e = float(S.pow(2).sum().item())
                    kept_e = float(S[:r_eff].pow(2).sum().item())
                    svd_energies.append(kept_e / max(1e-12, tot_e))
                    s_sqrt = S[:r_eff].clamp(min=0.0).sqrt()
                    init_B = (U[:, :r_eff] * s_sqrt.unsqueeze(0)).cpu()
                    init_A_full = torch.zeros((r_eff, down_m.weight.shape[1]), dtype=torch.float32)
                    init_A_full[:, touched.cpu()] = (s_sqrt.unsqueeze(1) * Vh[:r_eff, :]).cpu()
                    init_A = init_A_full
            svd_inits.append((init_B, init_A))
            down_m.weight.data.copy_(w0_cpu.to(device=device, dtype=down_m.weight.dtype))
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 3. Assemble Self-Distillation Dreams with Explicit Token-Boundary Alignment
    dream_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
    n_wake_dreams = 0
    n_schema_attempted = 0
    n_schema_kept = 0
    schema_reject_reasons: dict[str, int] = {}

    def _add_dream(bare_prompt: str, target_text: str, repeats: int = 1) -> bool:
        built = build_boundary_safe_pair(tok, bare_prompt, target_text, max_seq_len=1024)
        if built is None:
            return False
        inp, lbl, _plen = built
        for _ in range(max(1, repeats)):
            dream_pairs.append((inp, lbl))
        return True

    # 3a. Direct Wake Self-Dreams (used by BOTH nrem_sleep_code and schema_sleep_code)
    for spec, is_act in all_recall_specs:
        rid = spec["id"]
        rec = recalled[rid]
        rep = active_oversample if is_act else 1
        if _add_dream(rec["p_api"], rec["y_api"], repeats=rep):
            n_wake_dreams += 1
        if _add_dream(rec["p_a1"], rec["y_a1"], repeats=rep):
            n_wake_dreams += 1
        if _add_dream(rec["p_a2"], rec["y_a2"], repeats=rep):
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
                _add_dream(p_para, rec["y_api"], repeats=rep)

        teacher_jobs: list[tuple[str, bool, str, str]] = []
        for spec, is_act in all_recall_specs:
            rid = spec["id"]
            rec = recalled[rid]
            n_t = n_templates_active if is_act else n_templates_sibling
            for tmpl in GENERIC_SCHEMA_TEMPLATES[:n_t]:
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
                teacher_jobs.append((rid, is_act, bare_p, teach_p))

        n_schema_attempted = len(teacher_jobs)
        teach_outs = _gen_batch(
            [j[3] for j in teacher_jobs],
            max_new=max_dream_tokens,
            bsz=min(6, max(1, len(teacher_jobs))),
            do_sample=False,
        )

        retry_jobs: list[tuple[str, bool, str, str]] = []
        for (rid, is_act, bare_p, teach_p), raw_out in zip(teacher_jobs, teach_outs):
            code = extract_python_code(raw_out, preserve_leading_indent=False)
            ok_sc, why = verify_dream_self_consistency(code, rid, recalled[rid]["y_api"])
            if ok_sc:
                rep = active_oversample if is_act else 1
                if _add_dream(bare_p, f"```python\n{code}\n```", repeats=rep):
                    n_schema_kept += 1
            else:
                retry_jobs.append((rid, is_act, bare_p, teach_p))

        if retry_jobs:
            retry_outs = _gen_batch(
                [j[3] for j in retry_jobs],
                max_new=max_dream_tokens,
                bsz=min(6, max(1, len(retry_jobs))),
                do_sample=True,
                temp=0.4,
            )
            for (rid, is_act, bare_p, _teach_p), raw_out in zip(retry_jobs, retry_outs):
                code = extract_python_code(raw_out, preserve_leading_indent=False)
                ok_sc, why = verify_dream_self_consistency(code, rid, recalled[rid]["y_api"])
                if ok_sc:
                    rep = active_oversample if is_act else 1
                    if _add_dream(bare_p, f"```python\n{code}\n```", repeats=rep):
                        n_schema_kept += 1
                else:
                    schema_reject_reasons[why] = schema_reject_reasons.get(why, 0) + 1
    elif mode == "nrem_sleep_code":
        # Match optimizer steps / per-epoch dream items to schema_sleep_code for apples-to-apples compute!
        if nrem_target_dream_items is not None and nrem_target_dream_items > 0:
            nrem_matched_target = int(nrem_target_dream_items)
        else:
            # Deterministic schema-equivalent budget when nrem_sleep_code is run standalone
            nrem_matched_target = sum(
                (active_oversample if is_act else 1)
                * (3 + len(API_PARAPHRASE_QUESTIONS) + (n_templates_active if is_act else n_templates_sibling))
                for _spec, is_act in all_recall_specs
            )
        dream_pairs = _replicate_balanced(dream_pairs, nrem_matched_target)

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
    succeeded = False

    try:
        with torch.no_grad():
            for li, layer in enumerate(layers):
                init_B_cpu, init_A_cpu = svd_inits[li]
                target_specs = _get_target_linear_specs(layer, sleep_targets)
                for idx_t, (parent, attr, lin_mod) in enumerate(target_specs):
                    if idx_t == 0 and init_B_cpu is not None and init_A_cpu is not None:
                        ad = _LowRankLinearAdapter(
                            lin_mod,
                            sleep_rank,
                            init_B=init_B_cpu.to(device),
                            init_A=init_A_cpu.to(device),
                        )
                    else:
                        ad = _LowRankLinearAdapter(lin_mod, sleep_rank)
                    setattr(parent, attr, ad)
                    wrapped_records.append((parent, attr, ad))
                    trainable_params.extend([ad.lora_A, ad.lora_B])

        svd_inits.clear()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        w_scale = float(getattr(ctrl, "w_scale", 1.0))
        eff_lr = float(sleep_lr) * min(4.0, max(1.0, w_scale))

        if dream_pairs and sleep_epochs > 0:
            if hasattr(model, "enable_input_require_grads"):
                try:
                    model.enable_input_require_grads()
                except Exception:
                    pass
            if hasattr(model, "gradient_checkpointing_enable"):
                try:
                    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                except Exception:
                    pass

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
                    for inp_cpu, lbl_cpu in batch:
                        inp_d = inp_cpu.to(device)
                        lbl_d = lbl_cpu.to(device)
                        loss_d = _fast_masked_ce_loss(model, inp_d, lbl_d)
                        lv = float(loss_d.item())
                        if not math.isfinite(lv):
                            del loss_d
                            continue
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
                        anc_ids, anc_idx, anc_lp = kl_anchors[anchor_idx % len(kl_anchors)]
                        anchor_idx += 1
                        stu_logits = model(input_ids=anc_ids.to(device), use_cache=False).logits[:, :-1, :]
                        kl_val = exact_coarsened_topk_kl(
                            stu_logits, anc_idx.to(device), anc_lp.to(device)
                        )
                        del stu_logits
                        kv = float(kl_val.item())
                        if math.isfinite(kv):
                            (lambda_kl * kl_val).backward()
                            kl_loss_last = kv
                        del kl_val

                    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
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

        # Verify all adapter parameters are strictly finite before committing atomic merge
        for p in trainable_params:
            if not bool(torch.isfinite(p).all().item()):
                raise RuntimeError("Non-finite Sleep adapter parameter detected; aborting merge!")
        succeeded = True
    finally:
        if hasattr(model, "gradient_checkpointing_disable"):
            try:
                model.gradient_checkpointing_disable()
            except Exception:
                pass
        if hasattr(model, "disable_input_require_grads"):
            try:
                model.disable_input_require_grads()
            except Exception:
                pass
        with torch.no_grad():
            for parent, attr, ad in wrapped_records:
                if succeeded:
                    # Commit merged neocortical weights ONLY when consolidation succeeded cleanly!
                    base_lin = ad.merge_into_base()
                    setattr(parent, attr, base_lin)
                else:
                    # Atomic rollback: unwrap cleanly to untouched pre-sleep base weights!
                    setattr(parent, attr, ad.base)
        wrapped_records.clear()
        trainable_params.clear()
        for p in model.parameters():
            p.requires_grad_(False)
            p.grad = None
        model.train(was_training)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 5. Recalibrate bg_e2 on WikiText and wipe 100% of Wake slots!
    new_bg = measure_bg_energy(model, wt_bg_ids, bsz=2)
    ctrl.down_mods = [get_mlp_projections(l)[2] for l in layers]
    ctrl.bg_e2 = new_bg.to(device=device, dtype=torch.float32)
    ctrl.usage_count.zero_()
    ctrl._undo_ledger.clear()
    ctrl.repo_slots.clear()

    return {
        "cycle": cycle_idx,
        "mode": mode,
        "sleep_targets": sleep_targets,
        "sleep_rank": sleep_rank,
        "sleep_epochs_max": sleep_epochs,
        "sleep_epochs_run": len(epoch_losses),
        "stopped_early": stopped_early,
        "sleep_stop_loss": sleep_stop_loss,
        "max_api_tokens": max_api_tokens,
        "max_dream_tokens": max_dream_tokens,
        "n_wake_dreams": n_wake_dreams,
        "n_schema_attempted": n_schema_attempted,
        "n_schema_kept": n_schema_kept,
        "schema_reject_reasons": schema_reject_reasons,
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


# ---------------------------------------------------------------------------
# CPU Self-Test (--self-test): All 7 Hardening Invariants + Real Pytest Isolation
# ---------------------------------------------------------------------------
def self_test_code_sleep() -> int:
    t0 = time.perf_counter()
    print("=== WONM v2 Pillar 3B (v3.1 Hardened) Self-Test ===")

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
    print("  [PASS 2/7] Fail-closed AST gate (`empty_recalled_api` enforced) + boundary-safe tokenization verified")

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
    coarsened_kl = exact_coarsened_topk_kl(stu_logits, anc_idx, anc_lp)
    assert raw_trunc < 0.0, f"Fixture should yield negative raw truncated KL, got {raw_trunc}"
    assert float(coarsened_kl.item()) > 0.0, f"Coarsened KL must be > 0, got {coarsened_kl.item()}"
    assert float(coarsened_kl.item()) <= kl_full + 1e-6, f"DPI violated: {coarsened_kl.item()} > {kl_full}"

    # Identity fixture: KL == 0 and gradient == 0
    id_logits = base_logits.clone().detach().requires_grad_(True)
    kl_id = exact_coarsened_topk_kl(id_logits, anc_idx, anc_lp)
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

    # Snapshot exact pre-sleep weights (after reverting down_proj to down_snap)
    pre_sleep_sd = {k: v.detach().clone() for k, v in syn.state_dict().items()}
    layers = get_decoder_layers(syn)
    for li, layer in enumerate(layers):
        _, _, dm = get_mlp_projections(layer)
        # Update expected down weight in pre_sleep_sd to cycle_start
        for k in pre_sleep_sd:
            if k.endswith(f".{li}.mlp.down_proj.weight") or k.endswith(f".{li}.feed_forward.w2.weight"):
                pre_sleep_sd[k] = down_snap[li].clone()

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
            active_repos=[REPOS_V1[0]],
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
    print("  [PASS 5/7] Atomic Sleep merge safety verified (fault mid-step rolled back bitwise cleanly)")

    # 6. End-to-end clean Sleep consolidation with early-stop & 100% Wake wipe
    ctrl = make_repo_scoped_wonm(syn, cfg)
    ctrl.calibrate_background([wt_bg[i : i + 2] for i in range(0, 4, 2)])
    ctrl.learn_repo_view("velox_ledger", x_ce, y_ce, prompt_start=0, prompt_end=6)
    ev_ok = run_code_sleep_consolidation(
        syn,
        ctok,
        ctrl,
        down_snap,
        active_repos=[REPOS_V1[0]],
        sibling_repos=[],
        wt_bg_ids=wt_bg,
        kl_anchors=kl_ancs,
        mode="nrem_sleep_code",
        sleep_rank=4,
        sleep_epochs=3,
        sleep_stop_loss=0.005,
        sleep_bsz=2,
        sleep_lr=1e-2,
        lambda_kl=2.0,
        max_api_tokens=4,
        max_dream_tokens=4,
        nrem_target_dream_items=6,
    )
    assert ev_ok["total_dream_items"] == 6 and ev_ok["n_opt_steps"] > 0
    assert int((ctrl.usage_count > 0).sum().item()) == 0
    assert len(ctrl.repo_slots) == 0 and len(ctrl._undo_ledger) == 0
    for mod in syn.modules():
        assert not isinstance(mod, _LowRankLinearAdapter)
    print(
        f"  [PASS 6/7] End-to-end Sleep consolidation verified "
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
def run_gpu_benchmark(args: argparse.Namespace) -> int:
    from datasets import load_dataset
    from transformers import AutoTokenizer
    from fast_wonm_kernel import WONMConfig

    tag = args.model.replace("/", "_").lower()
    res_dir = Path(args.workdir) / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out) if args.out else (res_dir / f"repo_sleep_v3_1_{tag}.json")

    print(
        f"Loading {args.model} for Sleep-Consolidated Multi-File Coding Benchmark (v3.1 Hardened)...",
        flush=True,
    )
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"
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
    snap = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    def restore_base() -> None:
        with torch.no_grad():
            for k, v in model.state_dict().items():
                v.copy_(snap[k], non_blocking=True)
        torch.cuda.synchronize()
        model.eval()

    def build_atomic_repo_views(spec: dict[str, Any]) -> list[tuple[torch.Tensor, torch.Tensor, int, int]]:
        views: list[tuple[torch.Tensor, torch.Tensor, int, int]] = []
        for q_txt, a_txt in spec["atomic_views"]:
            p_str = _make_atomic_qa_prompt(tok, q_txt)
            built = build_boundary_safe_pair(tok, p_str, a_txt, max_seq_len=1024)
            assert built is not None, f"Empty atomic view for {spec['id']}"
            inp, lbl, plen = built
            views.append((inp, lbl, 0, plen))
        for p_key, g_key in (("train_prompt", "train_gold"), ("train2_prompt", "train2_gold")):
            tr_p = _make_repo_code_prompt(tok, spec[p_key])
            built = build_boundary_safe_pair(tok, tr_p, f"```python\n{spec[g_key]}\n```", max_seq_len=1024)
            assert built is not None, f"Empty code view for {spec['id']} {p_key}"
            t_inp, t_lbl, t_plen = built
            views.append((t_inp, t_lbl, 0, t_plen))
        return views

    @torch.no_grad()
    def batched_generate(prompts: list[str], max_new_tokens: int = 448, bsz: int = 6) -> list[str]:
        model.eval()
        orig_side = tok.padding_side
        tok.padding_side = "left"
        outs: list[str] = []
        for i in range(0, len(prompts), bsz):
            enc = tok(prompts[i : i + bsz], return_tensors="pt", padding=True, truncation=True, max_length=1024).to(device)
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=tok.pad_token_id,
            )
            prompt_len = enc["input_ids"].shape[1]
            for row in gen:
                outs.append(tok.decode(row[prompt_len:], skip_special_tokens=True))
        tok.padding_side = orig_side
        return outs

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
        for spec, raw in zip(specs, raw_outs):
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
            sib_a1_pct, _, _, _, _ = grade_repo_batch(siblings, "train_prompt", "train_pytest")
            sib_a2_pct, _, _, _, _ = grade_repo_batch(siblings, "train2_prompt", "train2_pytest")
            mig_unseen_pct, mig_unseen_det, mig_zero_stale_pct, mig_imp_rec, mig_sym_rec = grade_repo_batch(
                MIGRATIONS_V2, "eval_prompt", "eval_pytest", check_stale=True
            )
            mig_a1_pct, _, _, _, _ = grade_repo_batch(
                MIGRATIONS_V2, "train_prompt", "train_pytest", check_stale=True
            )
            mig_a2_pct, _, _, _, _ = grade_repo_batch(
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
        tok.padding_side = "right"
        mmlu_pct = round(100.0 * mmlu_ok / max(1, len(mmlu_items)), 2)

        loss_sum, n_tok, kl_sum, kl_tok = 0.0, 0, 0.0, 0
        for ci, i in enumerate(range(0, val_ids.shape[0], 2)):
            b = val_ids[i : i + 2].to(device)
            out = model(input_ids=b, labels=b, use_cache=False)
            nt = b.shape[0] * (b.shape[1] - 1)
            loss_sum += float(out.loss.item()) * nt
            n_tok += nt
            if ci < len(base_lp_cache):
                lq = F.log_softmax(out.logits[:, :-1, :].float(), dim=-1)
                lp = base_lp_cache[ci].to(device).float()
                kl = (lp.exp() * (lp - lq)).sum(dim=-1).clamp(min=0.0)
                kl_sum += float(kl.sum().item())
                kl_tok += int(kl.numel())
        wt_ppl = round(float(math.exp(min(20.0, loss_sum / max(1, n_tok)))), 3)
        wt_kl = round(kl_sum / max(1, kl_tok), 5)

        out_ev.update(
            {
                "humaneval_pct": he_pct,
                "humaneval_ret_pct": he_ret,
                "mmlu_285_pct": mmlu_pct,
                "wt_ppl": wt_ppl,
                "wt_kl": wt_kl,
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
        "version": "repo_sleep_v3.1_hardened",
        "config": {
            "view_k": args.view_k,
            "wonm_steps": args.wonm_steps,
            "stop_loss": args.stop_loss,
            "sleep_rank": args.sleep_rank,
            "sleep_epochs": args.sleep_epochs,
            "sleep_stop_loss": args.sleep_stop_loss,
            "sleep_bsz": args.sleep_bsz,
            "sleep_lr": args.sleep_lr,
            "lambda_kl": args.lambda_kl,
            "sleep_targets": args.sleep_targets,
            "max_api_tokens": args.max_api_tokens,
            "max_dream_tokens": args.max_dream_tokens,
            "seed": args.seed,
        },
        "base": base_v1,
        "runs": [],
    }
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    migrated_ids = {m["id"] for m in MIGRATIONS_V2}
    siblings_v1 = [r for r in REPOS_V1 if r["id"] not in migrated_ids]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    # Track exact schema dream counts per cycle so nrem_sleep_code matches compute 1-to-1!
    schema_dream_budget: dict[int, int] = {}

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
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        train_trace: list[dict[str, Any]] = []
        sleep_events: list[dict[str, Any]] = []

        ctrl = make_repo_scoped_wonm(model, _make_uniform_wake_cfg())
        ctrl.calibrate_background([bg_ids[i : i + 2] for i in range(0, bg_ids.shape[0], 2)])
        layers = get_decoder_layers(model)

        # ---- Phase 1: Wake on all 6 v1 repos sequentially (STRICT parity across all arms!) ----
        c1_start_down = snapshot_down_weights_cpu([get_mlp_projections(l)[2] for l in layers])
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        for idx_r, repo in enumerate(REPOS_V1, 1):
            views = build_atomic_repo_views(repo)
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

        # ---- Phase 1 Sleep ----
        if mname in ("schema_sleep_code", "nrem_sleep_code"):
            ev_s1 = run_code_sleep_consolidation(
                model,
                tok,
                ctrl,
                c1_start_down,
                active_repos=REPOS_V1,
                sibling_repos=[],
                wt_bg_ids=bg_ids,
                kl_anchors=kl_anchors,
                mode=mname,
                sleep_rank=args.sleep_rank,
                sleep_epochs=args.sleep_epochs,
                sleep_stop_loss=args.sleep_stop_loss,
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
                seed=args.seed,
                cycle_idx=1,
            )
            if mname == "schema_sleep_code":
                schema_dream_budget[1] = ev_s1["total_dream_items"]
            sleep_events.append(ev_s1)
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

        c2_start_down = snapshot_down_weights_cpu([get_mlp_projections(l)[2] for l in layers])
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        for idx_m, mig in enumerate(MIGRATIONS_V2, 1):
            n_rolled = ctrl.rollback_repo(mig["id"]) if mname == "wake_only_wonm" else 0
            views = build_atomic_repo_views(mig)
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

        # ---- Phase 2 Sleep ----
        if mname in ("schema_sleep_code", "nrem_sleep_code"):
            ev_s2 = run_code_sleep_consolidation(
                model,
                tok,
                ctrl,
                c2_start_down,
                active_repos=MIGRATIONS_V2,
                sibling_repos=siblings_v1,
                wt_bg_ids=bg_ids,
                kl_anchors=kl_anchors,
                mode=mname,
                sleep_rank=args.sleep_rank,
                sleep_epochs=args.sleep_epochs,
                sleep_stop_loss=args.sleep_stop_loss,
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
                seed=args.seed,
                cycle_idx=2,
            )
            if mname == "schema_sleep_code":
                schema_dream_budget[2] = ev_s2["total_dream_items"]
            sleep_events.append(ev_s2)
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
        peak_gb = round(float(torch.cuda.max_memory_allocated() / 1e9), 2) if device.type == "cuda" else 0.0
        print(
            f"[{mname} Phase2] v2_mig={ev_v2['v2_migration_pct']}% ({ev_v2['v2_migration_passed']}/{ev_v2['v2_migration_total']}, "
            f"imp={ev_v2['v2_migration_import_recall_pct']}%) | v2_seen={ev_v2['v2_seen_pct']}% | "
            f"zero_stale={ev_v2['v2_zero_stale_pct']}% | sib_unseen={ev_v2['sibling_ret_pct']}% "
            f"(sib_seen={ev_v2['sibling_seen_ret_pct']}%, imp={ev_v2['sibling_import_recall_pct']}%) | "
            f"HE={ev_v2['humaneval_pct']}% | MMLU={ev_v2['mmlu_285_pct']}% | KL={ev_v2['wt_kl']:.5f} | peak={peak_gb}GB",
            flush=True,
        )

        results["runs"].append(
            {
                "name": mname,
                "sec": round(time.time() - t0, 1),
                "peak_vram_gb": peak_gb,
                "train_trace": train_trace,
                "sleep_events": sleep_events,
                "phase1_v1": ev_v1,
                "phase2_v2": ev_v2,
            }
        )
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"Saved Sleep-Code-WONM v3.1 (hardened) results to {out_path}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description="WONM v2 Pillar 3B (v3.1 Hardened): Sleep-Consolidated Multi-File Continual Coding"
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
    ap.add_argument("--sleep-stop-loss", type=float, default=0.005)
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
    return run_gpu_benchmark(args)


if __name__ == "__main__":
    raise SystemExit(main())
