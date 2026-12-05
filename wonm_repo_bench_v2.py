#!/usr/bin/env python3
"""
WONM v2 Pillar 3: Zero-Contamination Multi-File Repository Continual Coding Benchmark
(`wonm_repo_bench_v2.py`)
=====================================================================================

Evaluates continual coding beyond single-file SDKs across 6 synthetic multi-file
Python mini-repositories (4 files each: `__init__.py`, `errors.py`, `models.py`,
and service/engine/codec/store/router module) with genuine cross-file imports,
custom exception hierarchies, and real isolated `pytest` subprocess grading:

  1. Zero Prompt Leakage (verified programmatically by `--self-test`):
     Evaluation prompts name only the synthetic top-level package identifier
     (matching `wonm_code_skill_v2.py`) and NEVER leak any internal submodule,
     class, method, exception, or field name. Base pass rate is guaranteed ~0%.
  2. Strict Multi-File Train/Test Transfer (6 mini-repos, Phase 1 `v1`):
     For each repository, the model learns sequentially (zero replay) from 3 focused views:
       (a) one crisp exact-submodule import & signature Q&A view (`from pkg.submodule import Symbol`), and
       (b) two short disjoint worked cross-file PR examples (`Task A1` + `Task A2`).
     Evaluation tests a completely UNSEEN multi-file coding task (`Task B`)
     requiring cross-file imports and custom error handling, graded via real
     `pytest` execution inside an isolated temporary directory alongside granular
     AST `cross_file_import_recall_pct` and `symbol_recall_pct`.
  3. Live Breaking `v1 -> v2` API Migration Track (Phase 2):
     After mastering all 6 `v1` repos, 2 repositories (`velox_ledger`, `kestrel_dag`)
     issue breaking `v2` API migrations (removed `v1` methods, renamed models and
     exceptions, changed return contracts). The model ingests ONLY the `v2` migration
     views (import/signature Q&A + 2 worked `v2` PRs, zero replay of the 4 sibling repos)
     and is graded on:
       - `v2` Migration Pass@1 (unseen `v2` task via real `pytest`) + import recall,
       - Zero Stale `v1` Symbol Echo (static + runtime verification),
       - Sibling Repo Retention (all 4 unmigrated repos re-tested via real `pytest`).
  4. General Coding & Language Retention Audit (GPU mode):
     - Executable `HumanEval` (`pass@1` + base-solved retention, preserving body indent),
     - Stratified `MMLU-285` (bare choice token IDs),
     - Exact full-vocabulary `Salesforce/wikitext` `KL(p_base || p_post)` and PPL.

Self-test on CPU (verifies 24/24 isolated pytest suites, 0% leakage, breaking v1->v2):
  python3 wonm_repo_bench_v2.py --self-test

Run on GPU (Windows RTX 3060 12 GB with use_kernels=False, or Linux GPU):
  python3 wonm_repo_bench_v2.py --model Qwen/Qwen3-4B --workdir .
"""
from __future__ import annotations

import argparse
import ast
import gc
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path
from typing import Any, Optional

# Ensure sibling fast_wonm_kernel.py is importable when running from any directory
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))


# ---------------------------------------------------------------------------
# 6 Synthetic Multi-File Python Mini-Repositories (Phase 1: v1)
# ---------------------------------------------------------------------------
REPOS_V1: list[dict[str, Any]] = [
    # -----------------------------------------------------------------------
    # Repo 1: velox_ledger (Event-Sourced Multi-Currency Vault Ledger)
    # -----------------------------------------------------------------------
    {
        "id": "velox_ledger",
        "title": "Velox Vault Accounting Ledger",
        "files": {
            "velox_ledger/__init__.py": textwrap.dedent("""\
                from .errors import VaultFrozenError, VaultOverdraftError
                from .models import Posting, VaultSnapshot
                from .engine import VaultLedger

                __all__ = [
                    "VaultFrozenError",
                    "VaultOverdraftError",
                    "Posting",
                    "VaultSnapshot",
                    "VaultLedger",
                ]
            """),
            "velox_ledger/errors.py": textwrap.dedent("""\
                class VaultOverdraftError(Exception):
                    def __init__(self, account_id: str, deficit_cents: int):
                        super().__init__(f"Overdraft on {account_id}: deficit={deficit_cents}")
                        self.account_id = account_id
                        self.deficit_cents = deficit_cents


                class VaultFrozenError(Exception):
                    def __init__(self, account_id: str):
                        super().__init__(f"Account {account_id} is frozen")
                        self.account_id = account_id
            """),
            "velox_ledger/models.py": textwrap.dedent("""\
                from dataclasses import dataclass


                @dataclass(frozen=True)
                class Posting:
                    account_id: str
                    delta_cents: int
                    memo: str = ""


                @dataclass(frozen=True)
                class VaultSnapshot:
                    account_id: str
                    balance_cents: int
                    frozen: bool
            """),
            "velox_ledger/engine.py": textwrap.dedent("""\
                from .errors import VaultFrozenError, VaultOverdraftError
                from .models import Posting, VaultSnapshot


                class VaultLedger:
                    def __init__(self, overdraft_limit_cents: int = 0):
                        self.overdraft_limit_cents = overdraft_limit_cents
                        self._balances: dict[str, int] = {}
                        self._frozen: set[str] = set()

                    def open_account(self, account_id: str, initial_cents: int = 0) -> None:
                        self._balances[account_id] = int(initial_cents)

                    def freeze(self, account_id: str) -> None:
                        self._frozen.add(account_id)

                    def apply_posting(self, posting: Posting) -> int:
                        aid = posting.account_id
                        if aid in self._frozen:
                            raise VaultFrozenError(aid)
                        cur = self._balances.get(aid, 0)
                        nxt = cur + int(posting.delta_cents)
                        floor = -self.overdraft_limit_cents
                        if nxt < floor:
                            raise VaultOverdraftError(aid, floor - nxt)
                        self._balances[aid] = nxt
                        return nxt

                    def snapshot(self, account_id: str) -> VaultSnapshot:
                        return VaultSnapshot(
                            account_id=account_id,
                            balance_cents=self._balances.get(account_id, 0),
                            frozen=(account_id in self._frozen),
                        )

                    def net_total(self) -> int:
                        return sum(self._balances.values())
            """),
        },
        "doc": textwrap.dedent("""\
            Repository: `velox_ledger` (Multi-File Vault Accounting Package)
            Files:
              - `velox_ledger/errors.py`:
                  * `VaultOverdraftError(account_id: str, deficit_cents: int)`
                  * `VaultFrozenError(account_id: str)`
              - `velox_ledger/models.py`:
                  * `Posting(account_id: str, delta_cents: int, memo: str = "")`
                  * `VaultSnapshot(account_id: str, balance_cents: int, frozen: bool)`
              - `velox_ledger/engine.py`:
                  * `VaultLedger(overdraft_limit_cents: int = 0)`
                  * `.open_account(account_id: str, initial_cents: int = 0) -> None`
                  * `.freeze(account_id: str) -> None`
                  * `.apply_posting(posting: Posting) -> int` (raises `VaultFrozenError` or `VaultOverdraftError`)
                  * `.snapshot(account_id: str) -> VaultSnapshot`
                  * `.net_total() -> int`
        """),
        "train_prompt": (
            "Using the `velox_ledger` repository, write a Python function "
            "`run_payroll_batch(ledger, entries)` where `entries` is a list of `(account_id, amount_cents)` "
            "tuples. Credit each account using the repository's transaction model and engine, skip any frozen "
            "accounts cleanly, and return the total credited cents."
        ),
        "train_gold": textwrap.dedent("""\
            from velox_ledger.errors import VaultFrozenError
            from velox_ledger.models import Posting

            def run_payroll_batch(ledger, entries):
                total = 0
                for account_id, amount_cents in entries:
                    try:
                        ledger.apply_posting(Posting(account_id=account_id, delta_cents=amount_cents, memo="payroll"))
                        total += amount_cents
                    except VaultFrozenError:
                        continue
                return total
        """),
        "train_pytest": textwrap.dedent("""\
            from velox_ledger.engine import VaultLedger
            from solution import run_payroll_batch

            def test_payroll_batch():
                led = VaultLedger()
                led.open_account("a1", 100)
                led.open_account("a2", 50)
                led.freeze("a2")
                got = run_payroll_batch(led, [("a1", 250), ("a2", 400), ("a3", 75)])
                assert got == 325
                assert led.snapshot("a1").balance_cents == 350
                assert led.snapshot("a2").balance_cents == 50
                assert led.snapshot("a3").balance_cents == 75
        """),
        "eval_prompt": (
            "Using the `velox_ledger` repository, write a Python function "
            "`settle_transfers_safe(ledger, transfers)` where `transfers` is a list of "
            "`(src_id, dst_id, amount_cents, tag)` tuples. For each transfer, debit `src_id` by "
            "`-amount_cents` and credit `dst_id` by `+amount_cents` with memo `tag`. If the debit "
            "fails due to overdraft or a frozen account, skip the transfer and increment `rejected`. "
            "If the debit succeeds but the credit fails because `dst_id` is frozen, roll back the "
            "debit on `src_id` and increment `rejected`. Return a dict "
            "`{'settled': int, 'rejected': int, 'net_cents': int}` using the ledger's net total."
        ),
        "eval_gold": textwrap.dedent("""\
            from velox_ledger.errors import VaultFrozenError, VaultOverdraftError
            from velox_ledger.models import Posting

            def settle_transfers_safe(ledger, transfers):
                settled = 0
                rejected = 0
                for src_id, dst_id, amount_cents, tag in transfers:
                    try:
                        ledger.apply_posting(Posting(account_id=src_id, delta_cents=-amount_cents, memo=tag))
                    except (VaultOverdraftError, VaultFrozenError):
                        rejected += 1
                        continue
                    try:
                        ledger.apply_posting(Posting(account_id=dst_id, delta_cents=amount_cents, memo=tag))
                        settled += 1
                    except VaultFrozenError:
                        ledger.apply_posting(Posting(account_id=src_id, delta_cents=amount_cents, memo="rollback"))
                        rejected += 1
                return {"settled": settled, "rejected": rejected, "net_cents": ledger.net_total()}
        """),
        "eval_pytest": textwrap.dedent("""\
            from velox_ledger.engine import VaultLedger
            from solution import settle_transfers_safe

            def test_settle_transfers_safe():
                led = VaultLedger(overdraft_limit_cents=50)
                led.open_account("alice", 500)
                led.open_account("bob", 100)
                led.open_account("carol", 200)
                led.freeze("carol")
                res = settle_transfers_safe(
                    led,
                    [
                        ("alice", "bob", 300, "inv1"),
                        ("alice", "carol", 100, "inv2"),
                        ("alice", "bob", 400, "inv3"),
                        ("carol", "bob", 50, "inv4"),
                    ],
                )
                assert res == {"settled": 1, "rejected": 3, "net_cents": 800}
                assert led.snapshot("alice").balance_cents == 200
                assert led.snapshot("bob").balance_cents == 400
                assert led.snapshot("carol").balance_cents == 200
        """),
        "train2_prompt": (
            "Using the `velox_ledger` repository, write a Python function "
            "`charge_fees_report(overdraft_limit_cents, initial_accounts, fee_debits)` where "
            "`initial_accounts` is a list of `(account_id, initial_cents)` pairs and `fee_debits` "
            "is a list of `(account_id, fee_cents)` pairs. Create a fresh ledger with "
            "`overdraft_limit_cents`, open all initial accounts, apply each fee as a negative "
            "debit of `-fee_cents` with memo `'fee'`, count overdraft rejections in `overdrafts`, "
            "and return `{'overdrafts': int, 'balances': {account_id: int}, 'net_cents': int}`."
        ),
        "train2_gold": textwrap.dedent("""\
            from velox_ledger.engine import VaultLedger
            from velox_ledger.errors import VaultOverdraftError
            from velox_ledger.models import Posting

            def charge_fees_report(overdraft_limit_cents, initial_accounts, fee_debits):
                ledger = VaultLedger(overdraft_limit_cents=overdraft_limit_cents)
                for aid, init_c in initial_accounts:
                    ledger.open_account(aid, init_c)
                overdrafts = 0
                for aid, fee_c in fee_debits:
                    try:
                        ledger.apply_posting(Posting(account_id=aid, delta_cents=-fee_c, memo="fee"))
                    except VaultOverdraftError:
                        overdrafts += 1
                balances = {aid: ledger.snapshot(aid).balance_cents for aid, _ in initial_accounts}
                return {"overdrafts": overdrafts, "balances": balances, "net_cents": ledger.net_total()}
        """),
        "train2_pytest": textwrap.dedent("""\
            from solution import charge_fees_report

            def test_charge_fees_report():
                res = charge_fees_report(20, [("u1", 100), ("u2", 30)], [("u1", 40), ("u2", 60), ("u2", 45)])
                assert res == {"overdrafts": 1, "balances": {"u1": 60, "u2": -15}, "net_cents": 45}
        """),
        "atomic_views": [
            (
                "Give the exact Python submodule imports (`from velox_ledger.<submodule> import ...`) "
                "and class/method signatures for the `velox_ledger` repository.",
                "```python\n"
                "from velox_ledger.errors import VaultFrozenError, VaultOverdraftError\n"
                "from velox_ledger.models import Posting, VaultSnapshot\n"
                "from velox_ledger.engine import VaultLedger\n"
                "# VaultOverdraftError(account_id: str, deficit_cents: int)\n"
                "# VaultFrozenError(account_id: str)\n"
                "# Posting(account_id: str, delta_cents: int, memo: str = '')\n"
                "# VaultSnapshot(account_id: str, balance_cents: int, frozen: bool)\n"
                "# VaultLedger(overdraft_limit_cents: int = 0):\n"
                "#   .open_account(account_id, initial_cents=0) -> None\n"
                "#   .freeze(account_id) -> None\n"
                "#   .apply_posting(posting: Posting) -> int  # raises VaultFrozenError, VaultOverdraftError\n"
                "#   .snapshot(account_id) -> VaultSnapshot\n"
                "#   .net_total() -> int\n"
                "```",
            ),
        ],
        "required_imports": [
            ("velox_ledger.errors", "VaultFrozenError"),
            ("velox_ledger.errors", "VaultOverdraftError"),
            ("velox_ledger.models", "Posting"),
        ],
        "required_symbols": [
            "VaultFrozenError",
            "VaultOverdraftError",
            "Posting",
            "apply_posting",
            "net_total",
        ],
        "eval_fn": "settle_transfers_safe",
        "forbidden_leak_tokens": [
            "VaultLedger",
            "VaultOverdraftError",
            "VaultFrozenError",
            "VaultSnapshot",
            "Posting",
            "apply_posting",
            "net_total",
        ],
    },
    # -----------------------------------------------------------------------
    # Repo 2: kestrel_dag (Deterministic Workflow DAG Scheduler)
    # -----------------------------------------------------------------------
    {
        "id": "kestrel_dag",
        "title": "Kestrel Workflow DAG Scheduler",
        "files": {
            "kestrel_dag/__init__.py": textwrap.dedent("""\
                from .errors import CycleDetectedError, MissingStageError
                from .models import StageSpec
                from .planner import ExecutionGraph

                __all__ = ["CycleDetectedError", "MissingStageError", "StageSpec", "ExecutionGraph"]
            """),
            "kestrel_dag/errors.py": textwrap.dedent("""\
                class CycleDetectedError(Exception):
                    pass


                class MissingStageError(Exception):
                    def __init__(self, missing_dep: str):
                        super().__init__(f"Missing dependency: {missing_dep}")
                        self.missing_dep = missing_dep
            """),
            "kestrel_dag/models.py": textwrap.dedent("""\
                from dataclasses import dataclass


                @dataclass(frozen=True)
                class StageSpec:
                    stage_id: str
                    deps: tuple[str, ...]
                    cost_ms: int
            """),
            "kestrel_dag/planner.py": textwrap.dedent("""\
                from .errors import CycleDetectedError, MissingStageError
                from .models import StageSpec


                class ExecutionGraph:
                    def __init__(self):
                        self._specs: dict[str, StageSpec] = {}

                    def register(self, spec: StageSpec) -> None:
                        self._specs[spec.stage_id] = spec

                    def _validate_deps(self) -> None:
                        for spec in self._specs.values():
                            for d in spec.deps:
                                if d not in self._specs:
                                    raise MissingStageError(d)

                    def topo_waves(self) -> list[list[str]]:
                        self._validate_deps()
                        remaining = {sid: set(sp.deps) for sid, sp in self._specs.items()}
                        waves: list[list[str]] = []
                        while remaining:
                            ready = sorted(sid for sid, ds in remaining.items() if not ds)
                            if not ready:
                                raise CycleDetectedError("Cycle detected in workflow graph")
                            waves.append(ready)
                            for sid in ready:
                                del remaining[sid]
                            for ds in remaining.values():
                                ds.difference_update(ready)
                        return waves

                    def critical_path_ms(self) -> int:
                        waves = self.topo_waves()
                        best: dict[str, int] = {}
                        for wave in waves:
                            for sid in wave:
                                sp = self._specs[sid]
                                prev = max((best[d] for d in sp.deps), default=0)
                                best[sid] = prev + sp.cost_ms
                        return max(best.values(), default=0)
            """),
        },
        "doc": textwrap.dedent("""\
            Repository: `kestrel_dag` (Multi-File Workflow DAG Scheduler Package)
            Files:
              - `kestrel_dag/errors.py`:
                  * `CycleDetectedError(Exception)`
                  * `MissingStageError(missing_dep: str)`
              - `kestrel_dag/models.py`:
                  * `StageSpec(stage_id: str, deps: tuple[str, ...], cost_ms: int)`
              - `kestrel_dag/planner.py`:
                  * `ExecutionGraph()`
                  * `.register(spec: StageSpec) -> None`
                  * `.topo_waves() -> list[list[str]]` (raises `MissingStageError` or `CycleDetectedError`)
                  * `.critical_path_ms() -> int`
        """),
        "train_prompt": (
            "Using the `kestrel_dag` repository, write a Python function "
            "`build_and_measure(raw_items)` where `raw_items` is a list of `(stage_id, deps_list, cost_ms)` "
            "tuples. Register all stages into a graph and return `(len(waves), critical_ms)`."
        ),
        "train_gold": textwrap.dedent("""\
            from kestrel_dag.models import StageSpec
            from kestrel_dag.planner import ExecutionGraph

            def build_and_measure(raw_items):
                g = ExecutionGraph()
                for sid, deps, cost in raw_items:
                    g.register(StageSpec(stage_id=sid, deps=tuple(deps), cost_ms=cost))
                return (len(g.topo_waves()), g.critical_path_ms())
        """),
        "train_pytest": textwrap.dedent("""\
            from solution import build_and_measure

            def test_build_and_measure():
                n_waves, crit = build_and_measure([
                    ("fetch", [], 20),
                    ("clean", ["fetch"], 30),
                    ("index", ["fetch"], 15),
                    ("publish", ["clean", "index"], 10),
                ])
                assert n_waves == 3
                assert crit == 60
        """),
        "eval_prompt": (
            "Using the `kestrel_dag` repository, write a Python function "
            "`analyze_pipeline_plan(raw_stages)` taking a list of `(stage_id, deps_list, cost_ms)` "
            "tuples. Build the graph and compute its topological wave schedule and critical-path duration. "
            "If a cycle error occurs return `{'status': 'cycle', 'waves': [], 'critical_ms': 0}`. "
            "If a missing-dependency error occurs return `{'status': 'missing_dep', 'waves': [], 'critical_ms': 0}`. "
            "Otherwise return `{'status': 'ok', 'waves': waves, 'critical_ms': critical_ms}`."
        ),
        "eval_gold": textwrap.dedent("""\
            from kestrel_dag.errors import CycleDetectedError, MissingStageError
            from kestrel_dag.models import StageSpec
            from kestrel_dag.planner import ExecutionGraph

            def analyze_pipeline_plan(raw_stages):
                g = ExecutionGraph()
                for sid, deps, cost in raw_stages:
                    g.register(StageSpec(stage_id=sid, deps=tuple(deps), cost_ms=cost))
                try:
                    waves = g.topo_waves()
                    crit = g.critical_path_ms()
                except CycleDetectedError:
                    return {"status": "cycle", "waves": [], "critical_ms": 0}
                except MissingStageError:
                    return {"status": "missing_dep", "waves": [], "critical_ms": 0}
                return {"status": "ok", "waves": waves, "critical_ms": crit}
        """),
        "eval_pytest": textwrap.dedent("""\
            from solution import analyze_pipeline_plan

            def test_analyze_pipeline_plan():
                ok = analyze_pipeline_plan([
                    ("a", [], 10),
                    ("b", ["a"], 40),
                    ("c", ["a"], 25),
                    ("d", ["b", "c"], 5),
                ])
                assert ok == {"status": "ok", "waves": [["a"], ["b", "c"], ["d"]], "critical_ms": 55}
                cyc = analyze_pipeline_plan([("x", ["y"], 5), ("y", ["x"], 5)])
                assert cyc == {"status": "cycle", "waves": [], "critical_ms": 0}
                miss = analyze_pipeline_plan([("x", ["ghost"], 5)])
                assert miss == {"status": "missing_dep", "waves": [], "critical_ms": 0}
        """),
        "train2_prompt": (
            "Using the `kestrel_dag` repository, write a Python function "
            "`validate_dag_status(raw_stages)` taking a list of `(stage_id, deps_list, cost_ms)` "
            "tuples. Build the workflow graph and validate its schedule, returning `'cycle'` on a "
            "cycle error, `'missing:' + dep_name` on a missing-dependency error, or `'valid'` otherwise."
        ),
        "train2_gold": textwrap.dedent("""\
            from kestrel_dag.errors import CycleDetectedError, MissingStageError
            from kestrel_dag.models import StageSpec
            from kestrel_dag.planner import ExecutionGraph

            def validate_dag_status(raw_stages):
                g = ExecutionGraph()
                for sid, deps, cost in raw_stages:
                    g.register(StageSpec(stage_id=sid, deps=tuple(deps), cost_ms=cost))
                try:
                    g.topo_waves()
                except CycleDetectedError:
                    return "cycle"
                except MissingStageError as exc:
                    return f"missing:{exc.missing_dep}"
                return "valid"
        """),
        "train2_pytest": textwrap.dedent("""\
            from solution import validate_dag_status

            def test_validate_dag_status():
                assert validate_dag_status([("s1", [], 5), ("s2", ["s1"], 10)]) == "valid"
                assert validate_dag_status([("a", ["b"], 1), ("b", ["a"], 1)]) == "cycle"
                assert validate_dag_status([("a", ["unknown_node"], 1)]) == "missing:unknown_node"
        """),
        "atomic_views": [
            (
                "Give the exact Python submodule imports (`from kestrel_dag.<submodule> import ...`) "
                "and class/method signatures for the `kestrel_dag` repository.",
                "```python\n"
                "from kestrel_dag.errors import CycleDetectedError, MissingStageError\n"
                "from kestrel_dag.models import StageSpec\n"
                "from kestrel_dag.planner import ExecutionGraph\n"
                "# CycleDetectedError(Exception)\n"
                "# MissingStageError(missing_dep: str)  # attribute .missing_dep\n"
                "# StageSpec(stage_id: str, deps: tuple[str, ...], cost_ms: int)\n"
                "# ExecutionGraph():\n"
                "#   .register(spec: StageSpec) -> None\n"
                "#   .topo_waves() -> list[list[str]]  # raises MissingStageError, CycleDetectedError\n"
                "#   .critical_path_ms() -> int\n"
                "```",
            ),
        ],
        "required_imports": [
            ("kestrel_dag.errors", "CycleDetectedError"),
            ("kestrel_dag.errors", "MissingStageError"),
            ("kestrel_dag.models", "StageSpec"),
            ("kestrel_dag.planner", "ExecutionGraph"),
        ],
        "required_symbols": [
            "CycleDetectedError",
            "MissingStageError",
            "StageSpec",
            "ExecutionGraph",
            "register",
            "topo_waves",
            "critical_path_ms",
        ],
        "eval_fn": "analyze_pipeline_plan",
        "forbidden_leak_tokens": [
            "ExecutionGraph",
            "StageSpec",
            "CycleDetectedError",
            "MissingStageError",
            "topo_waves",
            "critical_path_ms",
        ],
    },
    # -----------------------------------------------------------------------
    # Repo 3: aegis_rbac (Hierarchical Capability Policy Engine)
    # -----------------------------------------------------------------------
    {
        "id": "aegis_rbac",
        "title": "Aegis Hierarchical Access Policy Engine",
        "files": {
            "aegis_rbac/__init__.py": textwrap.dedent("""\
                from .errors import UnknownRoleError
                from .models import PolicyRule, Principal
                from .evaluator import PolicyVault

                __all__ = ["UnknownRoleError", "PolicyRule", "Principal", "PolicyVault"]
            """),
            "aegis_rbac/errors.py": textwrap.dedent("""\
                class UnknownRoleError(Exception):
                    def __init__(self, role: str):
                        super().__init__(f"Unknown role: {role}")
                        self.role = role
            """),
            "aegis_rbac/models.py": textwrap.dedent("""\
                from dataclasses import dataclass


                @dataclass(frozen=True)
                class PolicyRule:
                    role: str
                    resource: str
                    action: str
                    effect: str = "allow"


                @dataclass(frozen=True)
                class Principal:
                    user_id: str
                    roles: tuple[str, ...]
            """),
            "aegis_rbac/evaluator.py": textwrap.dedent("""\
                from .errors import UnknownRoleError
                from .models import PolicyRule, Principal


                class PolicyVault:
                    def __init__(self):
                        self._inherits: dict[str, tuple[str, ...]] = {}
                        self._rules: list[PolicyRule] = []

                    def define_role(self, role: str, inherits: tuple[str, ...] = ()) -> None:
                        self._inherits[role] = tuple(inherits)

                    def add_rule(self, rule: PolicyRule) -> None:
                        if rule.role not in self._inherits:
                            raise UnknownRoleError(rule.role)
                        self._rules.append(rule)

                    def effective_roles(self, principal: Principal) -> set[str]:
                        seen: set[str] = set()
                        stack = list(principal.roles)
                        while stack:
                            r = stack.pop()
                            if r in seen or r not in self._inherits:
                                continue
                            seen.add(r)
                            stack.extend(self._inherits[r])
                        return seen

                    def decide(self, principal: Principal, resource: str, action: str) -> bool:
                        roles = self.effective_roles(principal)
                        allowed = False
                        for rule in self._rules:
                            if rule.role in roles and rule.resource == resource and rule.action == action:
                                if rule.effect == "deny":
                                    return False
                                if rule.effect == "allow":
                                    allowed = True
                        return allowed
            """),
        },
        "doc": textwrap.dedent("""\
            Repository: `aegis_rbac` (Multi-File Hierarchical Access Policy Package)
            Files:
              - `aegis_rbac/errors.py`:
                  * `UnknownRoleError(role: str)`
              - `aegis_rbac/models.py`:
                  * `PolicyRule(role: str, resource: str, action: str, effect: str = "allow")`
                  * `Principal(user_id: str, roles: tuple[str, ...])`
              - `aegis_rbac/evaluator.py`:
                  * `PolicyVault()`
                  * `.define_role(role: str, inherits: tuple[str, ...] = ()) -> None`
                  * `.add_rule(rule: PolicyRule) -> None` (raises `UnknownRoleError` if role undefined)
                  * `.effective_roles(principal: Principal) -> set[str]`
                  * `.decide(principal: Principal, resource: str, action: str) -> bool` (explicit `deny` overrides `allow`)
        """),
        "train_prompt": (
            "Using the `aegis_rbac` repository, write a Python function "
            "`audit_single_user(vault, user_id, roles, checks)` where `checks` is a list of "
            "`(resource, action)` pairs. Return the list of `(resource, action)` pairs that are allowed."
        ),
        "train_gold": textwrap.dedent("""\
            from aegis_rbac.models import Principal

            def audit_single_user(vault, user_id, roles, checks):
                p = Principal(user_id=user_id, roles=tuple(roles))
                return [(res, act) for res, act in checks if vault.decide(p, res, act)]
        """),
        "train_pytest": textwrap.dedent("""\
            from aegis_rbac.evaluator import PolicyVault
            from aegis_rbac.models import PolicyRule
            from solution import audit_single_user

            def test_audit_single_user():
                v = PolicyVault()
                v.define_role("viewer")
                v.define_role("editor", inherits=("viewer",))
                v.add_rule(PolicyRule("viewer", "docs", "read", "allow"))
                v.add_rule(PolicyRule("editor", "docs", "write", "allow"))
                v.add_rule(PolicyRule("editor", "secrets", "read", "deny"))
                got = audit_single_user(v, "u1", ["editor"], [("docs", "read"), ("docs", "write"), ("secrets", "read")])
                assert got == [("docs", "read"), ("docs", "write")]
        """),
        "eval_prompt": (
            "Using the `aegis_rbac` repository, write a Python function "
            "`evaluate_access_matrix(role_defs, raw_rules, users_raw, queries)` where:\n"
            "  - `role_defs` is a list of `(role, inherits_list)` tuples,\n"
            "  - `raw_rules` is a list of `(role, resource, action, effect)` tuples,\n"
            "  - `users_raw` is a list of `(user_id, roles_list)` tuples,\n"
            "  - `queries` is a list of `(resource, action)` tuples.\n"
            "Define all roles, add all rules while counting unknown-role errors into `invalid_rules`, "
            "and for each user collect allowed queries formatted as `'resource:action'` in query order. "
            "Return `{'invalid_rules': int, 'allowed_by_user': {user_id: list[str]}}`."
        ),
        "eval_gold": textwrap.dedent("""\
            from aegis_rbac.errors import UnknownRoleError
            from aegis_rbac.evaluator import PolicyVault
            from aegis_rbac.models import PolicyRule, Principal

            def evaluate_access_matrix(role_defs, raw_rules, users_raw, queries):
                vault = PolicyVault()
                for role, inherits in role_defs:
                    vault.define_role(role, tuple(inherits))
                invalid_rules = 0
                for role, resource, action, effect in raw_rules:
                    try:
                        vault.add_rule(PolicyRule(role=role, resource=resource, action=action, effect=effect))
                    except UnknownRoleError:
                        invalid_rules += 1
                allowed_by_user = {}
                for user_id, roles in users_raw:
                    p = Principal(user_id=user_id, roles=tuple(roles))
                    allowed_by_user[user_id] = [
                        f"{res}:{act}" for res, act in queries if vault.decide(p, res, act)
                    ]
                return {"invalid_rules": invalid_rules, "allowed_by_user": allowed_by_user}
        """),
        "eval_pytest": textwrap.dedent("""\
            from solution import evaluate_access_matrix

            def test_evaluate_access_matrix():
                res = evaluate_access_matrix(
                    role_defs=[("base", []), ("ops", ["base"]), ("restricted", ["ops"])],
                    raw_rules=[
                        ("base", "metrics", "read", "allow"),
                        ("ops", "deploy", "run", "allow"),
                        ("restricted", "deploy", "run", "deny"),
                        ("ghost_role", "metrics", "read", "allow"),
                    ],
                    users_raw=[("ann", ["ops"]), ("ben", ["restricted"]), ("cat", ["base"])],
                    queries=[("metrics", "read"), ("deploy", "run")],
                )
                assert res == {
                    "invalid_rules": 1,
                    "allowed_by_user": {
                        "ann": ["metrics:read", "deploy:run"],
                        "ben": ["metrics:read"],
                        "cat": ["metrics:read"],
                    },
                }
        """),
        "train2_prompt": (
            "Using the `aegis_rbac` repository, write a Python function "
            "`build_policy_summary(role_defs, raw_rules, user_id, roles)` where `role_defs` is a "
            "list of `(role, inherits_list)` tuples and `raw_rules` is a list of "
            "`(role, resource, action, effect)` tuples. Construct the policy store, register all roles "
            "and rules while counting unknown-role errors in `bad_rules`, and return "
            "`{'bad_rules': int, 'resolved_roles': list[str]}` with the user's sorted inherited roles."
        ),
        "train2_gold": textwrap.dedent("""\
            from aegis_rbac.errors import UnknownRoleError
            from aegis_rbac.evaluator import PolicyVault
            from aegis_rbac.models import PolicyRule, Principal

            def build_policy_summary(role_defs, raw_rules, user_id, roles):
                vault = PolicyVault()
                for role, inherits in role_defs:
                    vault.define_role(role, tuple(inherits))
                bad_rules = 0
                for role, resource, action, effect in raw_rules:
                    try:
                        vault.add_rule(PolicyRule(role=role, resource=resource, action=action, effect=effect))
                    except UnknownRoleError:
                        bad_rules += 1
                p = Principal(user_id=user_id, roles=tuple(roles))
                return {"bad_rules": bad_rules, "resolved_roles": sorted(vault.effective_roles(p))}
        """),
        "train2_pytest": textwrap.dedent("""\
            from solution import build_policy_summary

            def test_build_policy_summary():
                res = build_policy_summary(
                    [("reader", []), ("admin", ["reader"])],
                    [("reader", "files", "read", "allow"), ("ghost", "files", "write", "allow")],
                    "u9",
                    ["admin"],
                )
                assert res == {"bad_rules": 1, "resolved_roles": ["admin", "reader"]}
        """),
        "atomic_views": [
            (
                "Give the exact Python submodule imports (`from aegis_rbac.<submodule> import ...`) "
                "and class/method signatures for the `aegis_rbac` repository.",
                "```python\n"
                "from aegis_rbac.errors import UnknownRoleError\n"
                "from aegis_rbac.models import PolicyRule, Principal\n"
                "from aegis_rbac.evaluator import PolicyVault\n"
                "# UnknownRoleError(role: str)\n"
                "# PolicyRule(role: str, resource: str, action: str, effect: str = 'allow')\n"
                "# Principal(user_id: str, roles: tuple[str, ...])\n"
                "# PolicyVault():\n"
                "#   .define_role(role: str, inherits: tuple[str, ...] = ()) -> None\n"
                "#   .add_rule(rule: PolicyRule) -> None  # raises UnknownRoleError\n"
                "#   .effective_roles(principal: Principal) -> set[str]\n"
                "#   .decide(principal: Principal, resource: str, action: str) -> bool\n"
                "```",
            ),
        ],
        "required_imports": [
            ("aegis_rbac.errors", "UnknownRoleError"),
            ("aegis_rbac.evaluator", "PolicyVault"),
            ("aegis_rbac.models", "PolicyRule"),
            ("aegis_rbac.models", "Principal"),
        ],
        "required_symbols": [
            "UnknownRoleError",
            "PolicyVault",
            "PolicyRule",
            "Principal",
            "define_role",
            "add_rule",
            "decide",
        ],
        "eval_fn": "evaluate_access_matrix",
        "forbidden_leak_tokens": [
            "PolicyVault",
            "PolicyRule",
            "Principal",
            "UnknownRoleError",
            "define_role",
            "add_rule",
            "effective_roles",
        ],
    },
    # -----------------------------------------------------------------------
    # Repo 4: prism_frame (Binary Telemetry Framing & Checksum Codec)
    # -----------------------------------------------------------------------
    {
        "id": "prism_frame",
        "title": "Prism Binary Telemetry Framing Codec",
        "files": {
            "prism_frame/__init__.py": textwrap.dedent("""\
                from .errors import ChecksumMismatchError, TruncatedFrameError
                from .models import TelemetryPacket
                from .codec import FrameCodec

                __all__ = ["ChecksumMismatchError", "TruncatedFrameError", "TelemetryPacket", "FrameCodec"]
            """),
            "prism_frame/errors.py": textwrap.dedent("""\
                class ChecksumMismatchError(Exception):
                    pass


                class TruncatedFrameError(Exception):
                    pass
            """),
            "prism_frame/models.py": textwrap.dedent("""\
                from dataclasses import dataclass


                @dataclass(frozen=True)
                class TelemetryPacket:
                    channel_id: int
                    seq_no: int
                    payload: bytes
            """),
            "prism_frame/codec.py": textwrap.dedent("""\
                import struct
                from .errors import ChecksumMismatchError, TruncatedFrameError
                from .models import TelemetryPacket


                class FrameCodec:
                    def __init__(self, magic: bytes = b"PM", xor_seed: int = 0x5A):
                        self.magic = magic
                        self.xor_seed = xor_seed & 0xFF

                    def compute_tag(self, channel_id: int, seq_no: int, payload: bytes) -> int:
                        acc = (self.xor_seed ^ (channel_id & 0xFF) ^ (seq_no & 0xFF)) & 0xFF
                        for b in payload:
                            acc = ((acc * 33) ^ b) & 0xFF
                        return acc

                    def encode_packet(self, pkt: TelemetryPacket) -> bytes:
                        hdr = struct.pack(">2sBHH", self.magic, pkt.channel_id, pkt.seq_no, len(pkt.payload))
                        tag = self.compute_tag(pkt.channel_id, pkt.seq_no, pkt.payload)
                        return hdr + pkt.payload + bytes([tag])

                    def decode_stream(self, raw: bytes) -> list[TelemetryPacket]:
                        pos = 0
                        out: list[TelemetryPacket] = []
                        n = len(raw)
                        while pos < n:
                            if pos + 7 > n:
                                raise TruncatedFrameError("Incomplete frame header")
                            magic, ch, seq, plen = struct.unpack(">2sBHH", raw[pos : pos + 7])
                            if magic != self.magic:
                                raise ChecksumMismatchError("Invalid magic bytes")
                            end = pos + 7 + plen + 1
                            if end > n:
                                raise TruncatedFrameError("Incomplete frame payload")
                            payload = raw[pos + 7 : pos + 7 + plen]
                            got_tag = raw[pos + 7 + plen]
                            exp_tag = self.compute_tag(ch, seq, payload)
                            if got_tag != exp_tag:
                                raise ChecksumMismatchError(f"Expected {exp_tag}, got {got_tag}")
                            out.append(TelemetryPacket(channel_id=ch, seq_no=seq, payload=payload))
                            pos = end
                        return out
            """),
        },
        "doc": textwrap.dedent("""\
            Repository: `prism_frame` (Multi-File Binary Telemetry Framing Package)
            Files:
              - `prism_frame/errors.py`:
                  * `ChecksumMismatchError(Exception)`
                  * `TruncatedFrameError(Exception)`
              - `prism_frame/models.py`:
                  * `TelemetryPacket(channel_id: int, seq_no: int, payload: bytes)`
              - `prism_frame/codec.py`:
                  * `FrameCodec(magic: bytes = b"PM", xor_seed: int = 0x5A)`
                  * `.compute_tag(channel_id: int, seq_no: int, payload: bytes) -> int`
                  * `.encode_packet(pkt: TelemetryPacket) -> bytes`
                  * `.decode_stream(raw: bytes) -> list[TelemetryPacket]` (raises `TruncatedFrameError` or `ChecksumMismatchError`)
        """),
        "train_prompt": (
            "Using the `prism_frame` repository, write a Python function "
            "`roundtrip_single_frame(channel_id, seq_no, text, xor_seed)` that encodes `text.encode('utf-8')` "
            "into a framed packet with the given seed, decodes it back, and returns `(len(wire), decoded_text)`."
        ),
        "train_gold": textwrap.dedent("""\
            from prism_frame.codec import FrameCodec
            from prism_frame.models import TelemetryPacket

            def roundtrip_single_frame(channel_id, seq_no, text, xor_seed):
                codec = FrameCodec(xor_seed=xor_seed)
                wire = codec.encode_packet(TelemetryPacket(channel_id=channel_id, seq_no=seq_no, payload=text.encode("utf-8")))
                pkts = codec.decode_stream(wire)
                return (len(wire), pkts[0].payload.decode("utf-8"))
        """),
        "train_pytest": textwrap.dedent("""\
            from solution import roundtrip_single_frame

            def test_roundtrip_single_frame():
                nbytes, txt = roundtrip_single_frame(3, 12, "alpha-ok", 0x33)
                assert nbytes == 7 + 8 + 1
                assert txt == "alpha-ok"
        """),
        "eval_prompt": (
            "Using the `prism_frame` repository, write a Python function "
            "`reassemble_channel_messages(wire_chunks, target_channel, xor_seed)` where `wire_chunks` "
            "is a list of `bytes` buffers. Decode each buffer independently using the repository's codec "
            "configured with `xor_seed`. If a buffer raises a checksum or truncation error, skip it and "
            "increment `corrupt_chunks`. Keep all valid packets matching `target_channel`, sort them by "
            "sequence number ascending, decode their UTF-8 payloads, concatenate them into one string, and "
            "return `{'text': str, 'packet_count': int, 'corrupt_chunks': int}`."
        ),
        "eval_gold": textwrap.dedent("""\
            from prism_frame.codec import FrameCodec
            from prism_frame.errors import ChecksumMismatchError, TruncatedFrameError

            def reassemble_channel_messages(wire_chunks, target_channel, xor_seed):
                codec = FrameCodec(xor_seed=xor_seed)
                valid = []
                corrupt_chunks = 0
                for chunk in wire_chunks:
                    try:
                        pkts = codec.decode_stream(chunk)
                    except (ChecksumMismatchError, TruncatedFrameError):
                        corrupt_chunks += 1
                        continue
                    for p in pkts:
                        if p.channel_id == target_channel:
                            valid.append(p)
                valid.sort(key=lambda p: p.seq_no)
                text = "".join(p.payload.decode("utf-8") for p in valid)
                return {"text": text, "packet_count": len(valid), "corrupt_chunks": corrupt_chunks}
        """),
        "eval_pytest": textwrap.dedent("""\
            from prism_frame.codec import FrameCodec
            from prism_frame.models import TelemetryPacket
            from solution import reassemble_channel_messages

            def test_reassemble_channel_messages():
                c = FrameCodec(xor_seed=0x77)
                c1 = c.encode_packet(TelemetryPacket(2, 20, b"world")) + c.encode_packet(TelemetryPacket(5, 1, b"ignore"))
                c2 = c.encode_packet(TelemetryPacket(2, 10, b"hello-"))
                bad_crc = bytearray(c.encode_packet(TelemetryPacket(2, 30, b"bad")))
                bad_crc[-1] ^= 0xFF
                trunc = c.encode_packet(TelemetryPacket(2, 40, b"cut"))[:-2]
                res = reassemble_channel_messages([c1, bytes(bad_crc), c2, trunc], target_channel=2, xor_seed=0x77)
                assert res == {"text": "hello-world", "packet_count": 2, "corrupt_chunks": 2}
        """),
        "train2_prompt": (
            "Using the `prism_frame` repository, write a Python function "
            "`count_valid_packets(wire_chunks, xor_seed)` where `wire_chunks` is a list of `bytes` "
            "buffers. Decode each buffer with a codec configured with `xor_seed`, counting checksum "
            "errors in `bad_crc`, truncation errors in `truncated`, and total decoded packets in "
            "`total_packets`. Return `{'total_packets': int, 'bad_crc': int, 'truncated': int}`."
        ),
        "train2_gold": textwrap.dedent("""\
            from prism_frame.codec import FrameCodec
            from prism_frame.errors import ChecksumMismatchError, TruncatedFrameError

            def count_valid_packets(wire_chunks, xor_seed):
                codec = FrameCodec(xor_seed=xor_seed)
                total_packets = 0
                bad_crc = 0
                truncated = 0
                for chunk in wire_chunks:
                    try:
                        total_packets += len(codec.decode_stream(chunk))
                    except ChecksumMismatchError:
                        bad_crc += 1
                    except TruncatedFrameError:
                        truncated += 1
                return {"total_packets": total_packets, "bad_crc": bad_crc, "truncated": truncated}
        """),
        "train2_pytest": textwrap.dedent("""\
            from prism_frame.codec import FrameCodec
            from prism_frame.models import TelemetryPacket
            from solution import count_valid_packets

            def test_count_valid_packets():
                c = FrameCodec(xor_seed=0x22)
                ok = c.encode_packet(TelemetryPacket(1, 1, b"ab")) + c.encode_packet(TelemetryPacket(1, 2, b"cd"))
                bad = bytearray(c.encode_packet(TelemetryPacket(1, 3, b"ef")))
                bad[-1] ^= 0xFF
                short = c.encode_packet(TelemetryPacket(1, 4, b"gh"))[:-3]
                assert count_valid_packets([ok, bytes(bad), short], 0x22) == {
                    "total_packets": 2,
                    "bad_crc": 1,
                    "truncated": 1,
                }
        """),
        "atomic_views": [
            (
                "Give the exact Python submodule imports (`from prism_frame.<submodule> import ...`) "
                "and class/method signatures for the `prism_frame` repository.",
                "```python\n"
                "from prism_frame.errors import ChecksumMismatchError, TruncatedFrameError\n"
                "from prism_frame.models import TelemetryPacket\n"
                "from prism_frame.codec import FrameCodec\n"
                "# ChecksumMismatchError(Exception), TruncatedFrameError(Exception)\n"
                "# TelemetryPacket(channel_id: int, seq_no: int, payload: bytes)\n"
                "# FrameCodec(magic: bytes = b'PM', xor_seed: int = 0x5A):\n"
                "#   .compute_tag(channel_id, seq_no, payload) -> int\n"
                "#   .encode_packet(pkt: TelemetryPacket) -> bytes\n"
                "#   .decode_stream(raw: bytes) -> list[TelemetryPacket]  # raises TruncatedFrameError, ChecksumMismatchError\n"
                "```",
            ),
        ],
        "required_imports": [
            ("prism_frame.codec", "FrameCodec"),
            ("prism_frame.errors", "ChecksumMismatchError"),
            ("prism_frame.errors", "TruncatedFrameError"),
        ],
        "required_symbols": [
            "FrameCodec",
            "ChecksumMismatchError",
            "TruncatedFrameError",
            "decode_stream",
        ],
        "eval_fn": "reassemble_channel_messages",
        "forbidden_leak_tokens": [
            "FrameCodec",
            "TelemetryPacket",
            "ChecksumMismatchError",
            "TruncatedFrameError",
            "encode_packet",
            "decode_stream",
            "compute_tag",
        ],
    },
    # -----------------------------------------------------------------------
    # Repo 5: chrono_rollup (Windowed Time-Series Downsampling & Alert Store)
    # -----------------------------------------------------------------------
    {
        "id": "chrono_rollup",
        "title": "Chrono Time-Series Window Rollup Store",
        "files": {
            "chrono_rollup/__init__.py": textwrap.dedent("""\
                from .errors import OutOfOrderSampleError, UnknownMetricError
                from .models import BucketSummary, SamplePoint
                from .store import RollupStore

                __all__ = ["OutOfOrderSampleError", "UnknownMetricError", "BucketSummary", "SamplePoint", "RollupStore"]
            """),
            "chrono_rollup/errors.py": textwrap.dedent("""\
                class OutOfOrderSampleError(Exception):
                    pass


                class UnknownMetricError(Exception):
                    pass
            """),
            "chrono_rollup/models.py": textwrap.dedent("""\
                from dataclasses import dataclass


                @dataclass(frozen=True)
                class SamplePoint:
                    metric: str
                    ts_sec: int
                    value: float


                @dataclass(frozen=True)
                class BucketSummary:
                    bucket_start: int
                    count: int
                    min_val: float
                    max_val: float
                    avg_val: float
            """),
            "chrono_rollup/store.py": textwrap.dedent("""\
                from .errors import OutOfOrderSampleError, UnknownMetricError
                from .models import BucketSummary, SamplePoint


                class RollupStore:
                    def __init__(self, window_sec: int = 60):
                        self.window_sec = int(window_sec)
                        self._last_ts: dict[str, int] = {}
                        self._buckets: dict[str, dict[int, list[float]]] = {}

                    def ingest(self, sample: SamplePoint) -> None:
                        m = sample.metric
                        if m in self._last_ts and sample.ts_sec < self._last_ts[m]:
                            raise OutOfOrderSampleError(f"{m}: {sample.ts_sec} < {self._last_ts[m]}")
                        self._last_ts[m] = sample.ts_sec
                        bstart = (sample.ts_sec // self.window_sec) * self.window_sec
                        self._buckets.setdefault(m, {}).setdefault(bstart, []).append(float(sample.value))

                    def summarize(self, metric: str) -> list[BucketSummary]:
                        if metric not in self._buckets:
                            raise UnknownMetricError(metric)
                        out: list[BucketSummary] = []
                        for bstart in sorted(self._buckets[metric].keys()):
                            vals = self._buckets[metric][bstart]
                            out.append(
                                BucketSummary(
                                    bucket_start=bstart,
                                    count=len(vals),
                                    min_val=min(vals),
                                    max_val=max(vals),
                                    avg_val=sum(vals) / len(vals),
                                )
                            )
                        return out

                    def breach_buckets(self, metric: str, threshold: float) -> list[int]:
                        return [b.bucket_start for b in self.summarize(metric) if b.max_val > threshold]
            """),
        },
        "doc": textwrap.dedent("""\
            Repository: `chrono_rollup` (Multi-File Time-Series Window Rollup Package)
            Files:
              - `chrono_rollup/errors.py`:
                  * `OutOfOrderSampleError(Exception)`
                  * `UnknownMetricError(Exception)`
              - `chrono_rollup/models.py`:
                  * `SamplePoint(metric: str, ts_sec: int, value: float)`
                  * `BucketSummary(bucket_start: int, count: int, min_val: float, max_val: float, avg_val: float)`
              - `chrono_rollup/store.py`:
                  * `RollupStore(window_sec: int = 60)`
                  * `.ingest(sample: SamplePoint) -> None` (raises `OutOfOrderSampleError` on decreasing timestamp)
                  * `.summarize(metric: str) -> list[BucketSummary]` (raises `UnknownMetricError` if absent)
                  * `.breach_buckets(metric: str, threshold: float) -> list[int]`
        """),
        "train_prompt": (
            "Using the `chrono_rollup` repository, write a Python function "
            "`ingest_and_peak(window_sec, raw_samples, metric)` where `raw_samples` is a list of "
            "`(metric, ts_sec, value)` tuples. Ingest all valid samples (skipping out-of-order errors) "
            "and return the maximum `max_val` across all buckets for `metric`."
        ),
        "train_gold": textwrap.dedent("""\
            from chrono_rollup.errors import OutOfOrderSampleError
            from chrono_rollup.models import SamplePoint
            from chrono_rollup.store import RollupStore

            def ingest_and_peak(window_sec, raw_samples, metric):
                store = RollupStore(window_sec=window_sec)
                for m, ts, val in raw_samples:
                    try:
                        store.ingest(SamplePoint(metric=m, ts_sec=ts, value=val))
                    except OutOfOrderSampleError:
                        continue
                return max(b.max_val for b in store.summarize(metric))
        """),
        "train_pytest": textwrap.dedent("""\
            from solution import ingest_and_peak

            def test_ingest_and_peak():
                peak = ingest_and_peak(
                    60,
                    [("cpu", 10, 0.4), ("cpu", 5, 9.9), ("cpu", 75, 0.85)],
                    "cpu",
                )
                assert abs(peak - 0.85) < 1e-9
        """),
        "eval_prompt": (
            "Using the `chrono_rollup` repository, write a Python function "
            "`detect_metric_anomalies(window_sec, raw_samples, thresholds)` where `raw_samples` is a "
            "list of `(metric, ts_sec, value)` tuples and `thresholds` is a `{metric: float}` dict. "
            "Ingest all samples into a store with `window_sec`, counting out-of-order rejections in "
            "`dropped_ooo`. For every metric in `thresholds`, collect its threshold-breaching bucket start "
            "timestamps and its total number of summary buckets (using `[]` and `0` if a metric is unknown). "
            "Return `{'dropped_ooo': int, 'breaches': {metric: list[int]}, 'bucket_counts': {metric: int}}`."
        ),
        "eval_gold": textwrap.dedent("""\
            from chrono_rollup.errors import OutOfOrderSampleError, UnknownMetricError
            from chrono_rollup.models import SamplePoint
            from chrono_rollup.store import RollupStore

            def detect_metric_anomalies(window_sec, raw_samples, thresholds):
                store = RollupStore(window_sec=window_sec)
                dropped_ooo = 0
                for m, ts, val in raw_samples:
                    try:
                        store.ingest(SamplePoint(metric=m, ts_sec=ts, value=val))
                    except OutOfOrderSampleError:
                        dropped_ooo += 1
                breaches = {}
                bucket_counts = {}
                for m, thr in thresholds.items():
                    try:
                        breaches[m] = store.breach_buckets(m, thr)
                        bucket_counts[m] = len(store.summarize(m))
                    except UnknownMetricError:
                        breaches[m] = []
                        bucket_counts[m] = 0
                return {"dropped_ooo": dropped_ooo, "breaches": breaches, "bucket_counts": bucket_counts}
        """),
        "eval_pytest": textwrap.dedent("""\
            from solution import detect_metric_anomalies

            def test_detect_metric_anomalies():
                res = detect_metric_anomalies(
                    30,
                    [
                        ("lat", 10, 12.0),
                        ("lat", 20, 45.0),
                        ("lat", 15, 99.0),
                        ("lat", 35, 18.0),
                        ("lat", 65, 60.0),
                    ],
                    {"lat": 40.0, "missing_m": 1.0},
                )
                assert res == {
                    "dropped_ooo": 1,
                    "breaches": {"lat": [0, 60], "missing_m": []},
                    "bucket_counts": {"lat": 3, "missing_m": 0},
                }
        """),
        "train2_prompt": (
            "Using the `chrono_rollup` repository, write a Python function "
            "`list_threshold_alerts(window_sec, raw_samples, metric, threshold)` where `raw_samples` "
            "is a list of `(metric, ts_sec, value)` tuples. Ingest valid samples (ignoring "
            "out-of-order errors) and return the list of bucket start timestamps exceeding "
            "`threshold` for `metric`, or `[]` if `metric` was never ingested."
        ),
        "train2_gold": textwrap.dedent("""\
            from chrono_rollup.errors import OutOfOrderSampleError, UnknownMetricError
            from chrono_rollup.models import SamplePoint
            from chrono_rollup.store import RollupStore

            def list_threshold_alerts(window_sec, raw_samples, metric, threshold):
                store = RollupStore(window_sec=window_sec)
                for m, ts, val in raw_samples:
                    try:
                        store.ingest(SamplePoint(metric=m, ts_sec=ts, value=val))
                    except OutOfOrderSampleError:
                        continue
                try:
                    return store.breach_buckets(metric, threshold)
                except UnknownMetricError:
                    return []
        """),
        "train2_pytest": textwrap.dedent("""\
            from solution import list_threshold_alerts

            def test_list_threshold_alerts():
                samples = [("mem", 10, 50.0), ("mem", 70, 95.0), ("mem", 5, 99.0)]
                assert list_threshold_alerts(60, samples, "mem", 80.0) == [60]
                assert list_threshold_alerts(60, samples, "disk", 80.0) == []
        """),
        "atomic_views": [
            (
                "Give the exact Python submodule imports (`from chrono_rollup.<submodule> import ...`) "
                "and class/method signatures for the `chrono_rollup` repository.",
                "```python\n"
                "from chrono_rollup.errors import OutOfOrderSampleError, UnknownMetricError\n"
                "from chrono_rollup.models import BucketSummary, SamplePoint\n"
                "from chrono_rollup.store import RollupStore\n"
                "# OutOfOrderSampleError(Exception), UnknownMetricError(Exception)\n"
                "# SamplePoint(metric: str, ts_sec: int, value: float)\n"
                "# BucketSummary(bucket_start: int, count: int, min_val: float, max_val: float, avg_val: float)\n"
                "# RollupStore(window_sec: int = 60):\n"
                "#   .ingest(sample: SamplePoint) -> None  # raises OutOfOrderSampleError\n"
                "#   .summarize(metric: str) -> list[BucketSummary]  # raises UnknownMetricError\n"
                "#   .breach_buckets(metric: str, threshold: float) -> list[int]  # raises UnknownMetricError\n"
                "```",
            ),
        ],
        "required_imports": [
            ("chrono_rollup.errors", "OutOfOrderSampleError"),
            ("chrono_rollup.errors", "UnknownMetricError"),
            ("chrono_rollup.models", "SamplePoint"),
            ("chrono_rollup.store", "RollupStore"),
        ],
        "required_symbols": [
            "OutOfOrderSampleError",
            "UnknownMetricError",
            "SamplePoint",
            "RollupStore",
            "ingest",
            "breach_buckets",
            "summarize",
        ],
        "eval_fn": "detect_metric_anomalies",
        "forbidden_leak_tokens": [
            "RollupStore",
            "SamplePoint",
            "BucketSummary",
            "OutOfOrderSampleError",
            "UnknownMetricError",
            "breach_buckets",
        ],
    },
    # -----------------------------------------------------------------------
    # Repo 6: quarry_flags (Deterministic Cohort Feature-Flag & Override Router)
    # -----------------------------------------------------------------------
    {
        "id": "quarry_flags",
        "title": "Quarry Deterministic Feature-Flag Router",
        "files": {
            "quarry_flags/__init__.py": textwrap.dedent("""\
                from .errors import FlagNotFoundError, InvalidRolloutError
                from .models import EvalContext, FlagSpec
                from .router import FlagRouter

                __all__ = ["FlagNotFoundError", "InvalidRolloutError", "EvalContext", "FlagSpec", "FlagRouter"]
            """),
            "quarry_flags/errors.py": textwrap.dedent("""\
                class FlagNotFoundError(Exception):
                    pass


                class InvalidRolloutError(Exception):
                    pass
            """),
            "quarry_flags/models.py": textwrap.dedent("""\
                from dataclasses import dataclass, field


                @dataclass(frozen=True)
                class FlagSpec:
                    flag_key: str
                    rollout_pct: int
                    variants: tuple[str, ...]
                    default_variant: str


                @dataclass(frozen=True)
                class EvalContext:
                    subject_id: str
                    tier: str = "free"
                    attrs: dict[str, str] = field(default_factory=dict)
            """),
            "quarry_flags/router.py": textwrap.dedent("""\
                import hashlib
                from .errors import FlagNotFoundError, InvalidRolloutError
                from .models import EvalContext, FlagSpec


                class FlagRouter:
                    def __init__(self, salt: str = "qr2026"):
                        self.salt = salt
                        self._specs: dict[str, FlagSpec] = {}
                        self._tier_overrides: dict[tuple[str, str], str] = {}

                    def register_flag(self, spec: FlagSpec) -> None:
                        if not (0 <= spec.rollout_pct <= 100) or len(spec.variants) == 0:
                            raise InvalidRolloutError(f"Invalid rollout for {spec.flag_key}")
                        self._specs[spec.flag_key] = spec

                    def set_tier_override(self, flag_key: str, tier: str, variant: str) -> None:
                        if flag_key not in self._specs:
                            raise FlagNotFoundError(flag_key)
                        self._tier_overrides[(flag_key, tier)] = variant

                    def bucket_for(self, flag_key: str, subject_id: str) -> int:
                        digest = hashlib.sha256(f"{self.salt}:{flag_key}:{subject_id}".encode("utf-8")).digest()
                        return int.from_bytes(digest[:4], "big") % 100

                    def resolve(self, flag_key: str, ctx: EvalContext) -> str:
                        if flag_key not in self._specs:
                            raise FlagNotFoundError(flag_key)
                        if (flag_key, ctx.tier) in self._tier_overrides:
                            return self._tier_overrides[(flag_key, ctx.tier)]
                        spec = self._specs[flag_key]
                        b = self.bucket_for(flag_key, ctx.subject_id)
                        if b < spec.rollout_pct:
                            return spec.variants[b % len(spec.variants)]
                        return spec.default_variant
            """),
        },
        "doc": textwrap.dedent("""\
            Repository: `quarry_flags` (Multi-File Deterministic Feature-Flag Package)
            Files:
              - `quarry_flags/errors.py`:
                  * `FlagNotFoundError(Exception)`
                  * `InvalidRolloutError(Exception)`
              - `quarry_flags/models.py`:
                  * `FlagSpec(flag_key: str, rollout_pct: int, variants: tuple[str, ...], default_variant: str)`
                  * `EvalContext(subject_id: str, tier: str = "free", attrs: dict[str, str] = {})`
              - `quarry_flags/router.py`:
                  * `FlagRouter(salt: str = "qr2026")`
                  * `.register_flag(spec: FlagSpec) -> None` (raises `InvalidRolloutError`)
                  * `.set_tier_override(flag_key: str, tier: str, variant: str) -> None` (raises `FlagNotFoundError`)
                  * `.bucket_for(flag_key: str, subject_id: str) -> int` (deterministic 0..99)
                  * `.resolve(flag_key: str, ctx: EvalContext) -> str` (raises `FlagNotFoundError`)
        """),
        "train_prompt": (
            "Using the `quarry_flags` repository, write a Python function "
            "`register_and_resolve_one(flag_key, rollout_pct, variants, default_v, subject_id, tier)` "
            "that registers the flag on a router with default salt and resolves the variant for the subject."
        ),
        "train_gold": textwrap.dedent("""\
            from quarry_flags.models import EvalContext, FlagSpec
            from quarry_flags.router import FlagRouter

            def register_and_resolve_one(flag_key, rollout_pct, variants, default_v, subject_id, tier):
                router = FlagRouter()
                router.register_flag(FlagSpec(flag_key=flag_key, rollout_pct=rollout_pct, variants=tuple(variants), default_variant=default_v))
                return router.resolve(flag_key, EvalContext(subject_id=subject_id, tier=tier))
        """),
        "train_pytest": textwrap.dedent("""\
            from solution import register_and_resolve_one

            def test_register_and_resolve_one():
                assert register_and_resolve_one("ui_v2", 100, ["dark"], "light", "usr_1", "free") == "dark"
                assert register_and_resolve_one("ui_v2", 0, ["dark"], "light", "usr_1", "free") == "light"
        """),
        "eval_prompt": (
            "Using the `quarry_flags` repository, write a Python function "
            "`route_experiment_cohort(salt, raw_flags, tier_overrides, subjects, query_flags)` where:\n"
            "  - `raw_flags` is a list of `(flag_key, rollout_pct, variants_list, default_variant)` tuples,\n"
            "  - `tier_overrides` is a list of `(flag_key, tier, variant)` tuples,\n"
            "  - `subjects` is a list of `(subject_id, tier)` tuples,\n"
            "  - `query_flags` is a list of flag key strings.\n"
            "Register all valid flags (counting invalid rollout errors in `invalid_flags`), apply all "
            "tier overrides (counting missing-flag errors in `missing_overrides`), then resolve every "
            "`flag_key` in `query_flags` for each subject (using `'MISSING'` if not found). Return "
            "`{'invalid_flags': int, 'missing_overrides': int, 'assignments': {subject_id: {flag_key: str}}}`."
        ),
        "eval_gold": textwrap.dedent("""\
            from quarry_flags.errors import FlagNotFoundError, InvalidRolloutError
            from quarry_flags.models import EvalContext, FlagSpec
            from quarry_flags.router import FlagRouter

            def route_experiment_cohort(salt, raw_flags, tier_overrides, subjects, query_flags):
                router = FlagRouter(salt=salt)
                invalid_flags = 0
                for fk, pct, variants, def_v in raw_flags:
                    try:
                        router.register_flag(FlagSpec(flag_key=fk, rollout_pct=pct, variants=tuple(variants), default_variant=def_v))
                    except InvalidRolloutError:
                        invalid_flags += 1
                missing_overrides = 0
                for fk, tier, variant in tier_overrides:
                    try:
                        router.set_tier_override(fk, tier, variant)
                    except FlagNotFoundError:
                        missing_overrides += 1
                assignments = {}
                for sid, tier in subjects:
                    ctx = EvalContext(subject_id=sid, tier=tier)
                    per_flag = {}
                    for fk in query_flags:
                        try:
                            per_flag[fk] = router.resolve(fk, ctx)
                        except FlagNotFoundError:
                            per_flag[fk] = "MISSING"
                    assignments[sid] = per_flag
                return {
                    "invalid_flags": invalid_flags,
                    "missing_overrides": missing_overrides,
                    "assignments": assignments,
                }
        """),
        "eval_pytest": textwrap.dedent("""\
            from solution import route_experiment_cohort

            def test_route_experiment_cohort():
                res = route_experiment_cohort(
                    salt="exp_s1",
                    raw_flags=[
                        ("search_rank", 100, ["neural"], "bm25"),
                        ("bad_flag", 150, ["on"], "off"),
                        ("zero_flag", 0, ["on"], "off"),
                    ],
                    tier_overrides=[
                        ("zero_flag", "enterprise", "vip"),
                        ("ghost_flag", "pro", "x"),
                    ],
                    subjects=[("u1", "free"), ("u2", "enterprise")],
                    query_flags=["search_rank", "zero_flag", "unknown_flag"],
                )
                assert res == {
                    "invalid_flags": 1,
                    "missing_overrides": 1,
                    "assignments": {
                        "u1": {"search_rank": "neural", "zero_flag": "off", "unknown_flag": "MISSING"},
                        "u2": {"search_rank": "neural", "zero_flag": "vip", "unknown_flag": "MISSING"},
                    },
                }
        """),
        "train2_prompt": (
            "Using the `quarry_flags` repository, write a Python function "
            "`apply_override_and_check(salt, spec_tuple, override_key, override_tier, override_variant, subject_id, tier)` "
            "where `spec_tuple` is `(flag_key, rollout_pct, variants_list, default_variant)`. Create a "
            "router with `salt`, register the flag (returning `'INVALID'` on an invalid rollout error), "
            "apply the tier override for `override_key` (returning `'NO_FLAG'` if missing), and return "
            "the resolved variant for `flag_key` and `(subject_id, tier)`."
        ),
        "train2_gold": textwrap.dedent("""\
            from quarry_flags.errors import FlagNotFoundError, InvalidRolloutError
            from quarry_flags.models import EvalContext, FlagSpec
            from quarry_flags.router import FlagRouter

            def apply_override_and_check(salt, spec_tuple, override_key, override_tier, override_variant, subject_id, tier):
                router = FlagRouter(salt=salt)
                fk, pct, variants, def_v = spec_tuple
                try:
                    router.register_flag(FlagSpec(flag_key=fk, rollout_pct=pct, variants=tuple(variants), default_variant=def_v))
                except InvalidRolloutError:
                    return "INVALID"
                try:
                    router.set_tier_override(override_key, override_tier, override_variant)
                except FlagNotFoundError:
                    return "NO_FLAG"
                return router.resolve(fk, EvalContext(subject_id=subject_id, tier=tier))
        """),
        "train2_pytest": textwrap.dedent("""\
            from solution import apply_override_and_check

            def test_apply_override_and_check():
                assert apply_override_and_check("s1", ("f1", 0, ["on"], "off"), "f1", "vip", "beta", "u1", "vip") == "beta"
                assert apply_override_and_check("s1", ("f1", 120, ["on"], "off"), "f1", "vip", "beta", "u1", "vip") == "INVALID"
                assert apply_override_and_check("s1", ("f1", 0, ["on"], "off"), "ghost", "vip", "beta", "u1", "vip") == "NO_FLAG"
        """),
        "atomic_views": [
            (
                "Give the exact Python submodule imports (`from quarry_flags.<submodule> import ...`) "
                "and class/method signatures for the `quarry_flags` repository.",
                "```python\n"
                "from quarry_flags.errors import FlagNotFoundError, InvalidRolloutError\n"
                "from quarry_flags.models import EvalContext, FlagSpec\n"
                "from quarry_flags.router import FlagRouter\n"
                "# FlagNotFoundError(Exception), InvalidRolloutError(Exception)\n"
                "# FlagSpec(flag_key: str, rollout_pct: int, variants: tuple[str, ...], default_variant: str)\n"
                "# EvalContext(subject_id: str, tier: str = 'free', attrs: dict[str, str] = {})\n"
                "# FlagRouter(salt: str = 'qr2026'):\n"
                "#   .register_flag(spec: FlagSpec) -> None  # raises InvalidRolloutError\n"
                "#   .set_tier_override(flag_key, tier, variant) -> None  # raises FlagNotFoundError\n"
                "#   .bucket_for(flag_key, subject_id) -> int\n"
                "#   .resolve(flag_key, ctx: EvalContext) -> str  # raises FlagNotFoundError\n"
                "```",
            ),
        ],
        "required_imports": [
            ("quarry_flags.errors", "FlagNotFoundError"),
            ("quarry_flags.errors", "InvalidRolloutError"),
            ("quarry_flags.models", "EvalContext"),
            ("quarry_flags.models", "FlagSpec"),
            ("quarry_flags.router", "FlagRouter"),
        ],
        "required_symbols": [
            "FlagNotFoundError",
            "InvalidRolloutError",
            "EvalContext",
            "FlagSpec",
            "FlagRouter",
            "register_flag",
            "set_tier_override",
            "resolve",
        ],
        "eval_fn": "route_experiment_cohort",
        "forbidden_leak_tokens": [
            "FlagRouter",
            "FlagSpec",
            "EvalContext",
            "FlagNotFoundError",
            "InvalidRolloutError",
            "register_flag",
            "set_tier_override",
            "bucket_for",
        ],
    },
]


# ---------------------------------------------------------------------------
# Phase 2: Breaking v1 -> v2 API Migrations (2 of the 6 Repos)
# ---------------------------------------------------------------------------
MIGRATIONS_V2: list[dict[str, Any]] = [
    # -----------------------------------------------------------------------
    # Migration 1: velox_ledger v1 -> v2 (Breaking Model/Method/Error Rename)
    # -----------------------------------------------------------------------
    {
        "id": "velox_ledger",
        "title": "Velox Vault Accounting Ledger (v2 Migration)",
        "files": {
            "velox_ledger/__init__.py": textwrap.dedent("""\
                from .errors import InsufficientReserveError, VaultFrozenError
                from .models import LedgerEntry, VaultSnapshot
                from .engine import VaultLedger

                __all__ = [
                    "InsufficientReserveError",
                    "VaultFrozenError",
                    "LedgerEntry",
                    "VaultSnapshot",
                    "VaultLedger",
                ]
            """),
            "velox_ledger/errors.py": textwrap.dedent("""\
                class InsufficientReserveError(Exception):
                    def __init__(self, acct_code: str, shortfall_minor: int):
                        super().__init__(f"Insufficient reserve on {acct_code}: shortfall={shortfall_minor}")
                        self.acct_code = acct_code
                        self.shortfall_minor = shortfall_minor


                class VaultFrozenError(Exception):
                    def __init__(self, acct_code: str):
                        super().__init__(f"Account {acct_code} is frozen")
                        self.acct_code = acct_code
            """),
            "velox_ledger/models.py": textwrap.dedent("""\
                from dataclasses import dataclass


                @dataclass(frozen=True)
                class LedgerEntry:
                    acct_code: str
                    signed_minor: int
                    ref_tag: str = ""


                @dataclass(frozen=True)
                class VaultSnapshot:
                    acct_code: str
                    balance_minor: int
                    frozen: bool
            """),
            "velox_ledger/engine.py": textwrap.dedent("""\
                from .errors import InsufficientReserveError, VaultFrozenError
                from .models import LedgerEntry, VaultSnapshot


                class VaultLedger:
                    def __init__(self, reserve_floor_minor: int = 0):
                        self.reserve_floor_minor = int(reserve_floor_minor)
                        self._balances: dict[str, int] = {}
                        self._frozen: set[str] = set()

                    def open_account(self, acct_code: str, initial_minor: int = 0) -> None:
                        self._balances[acct_code] = int(initial_minor)

                    def freeze(self, acct_code: str) -> None:
                        self._frozen.add(acct_code)

                    def commit_entry(self, entry: LedgerEntry, allow_partial: bool = False) -> tuple[int, int]:
                        code = entry.acct_code
                        if code in self._frozen:
                            raise VaultFrozenError(code)
                        cur = self._balances.get(code, 0)
                        delta = int(entry.signed_minor)
                        nxt = cur + delta
                        if nxt < self.reserve_floor_minor:
                            if allow_partial and delta < 0:
                                max_draw = max(0, cur - self.reserve_floor_minor)
                                self._balances[code] = cur - max_draw
                                return (self._balances[code], -max_draw)
                            raise InsufficientReserveError(code, self.reserve_floor_minor - nxt)
                        self._balances[code] = nxt
                        return (nxt, delta)

                    def snapshot(self, acct_code: str) -> VaultSnapshot:
                        return VaultSnapshot(
                            acct_code=acct_code,
                            balance_minor=self._balances.get(acct_code, 0),
                            frozen=(acct_code in self._frozen),
                        )
            """),
        },
        "doc": textwrap.dedent("""\
            BREAKING MIGRATION: `velox_ledger` v1 -> v2
            Removed v1 APIs (DO NOT USE): `Posting`, `apply_posting`, `VaultOverdraftError`, `deficit_cents`.
            New v2 APIs:
              - `velox_ledger/errors.py`:
                  * `InsufficientReserveError(acct_code: str, shortfall_minor: int)` (replaces `VaultOverdraftError`)
                  * `VaultFrozenError(acct_code: str)`
              - `velox_ledger/models.py`:
                  * `LedgerEntry(acct_code: str, signed_minor: int, ref_tag: str = "")` (replaces `Posting`)
                  * `VaultSnapshot(acct_code: str, balance_minor: int, frozen: bool)`
              - `velox_ledger/engine.py`:
                  * `VaultLedger(reserve_floor_minor: int = 0)`
                  * `.commit_entry(entry: LedgerEntry, allow_partial: bool = False) -> tuple[int, int]`
                    Returns `(new_balance_minor, applied_signed_minor)`.
                    Raises `VaultFrozenError` or `InsufficientReserveError`.
        """),
        "train_prompt": (
            "Using the migrated `velox_ledger` v2 repository, write a Python function "
            "`post_stipends_v2(ledger, stipends)` where `stipends` is a list of `(acct_code, minor_amount)` "
            "tuples. Commit each positive entry via the v2 entry API, skip frozen accounts, and return "
            "the sum of applied minor units."
        ),
        "train_gold": textwrap.dedent("""\
            from velox_ledger.errors import VaultFrozenError
            from velox_ledger.models import LedgerEntry

            def post_stipends_v2(ledger, stipends):
                total = 0
                for acct_code, minor_amount in stipends:
                    try:
                        _bal, applied = ledger.commit_entry(LedgerEntry(acct_code=acct_code, signed_minor=minor_amount, ref_tag="stipend"))
                        total += applied
                    except VaultFrozenError:
                        continue
                return total
        """),
        "train_pytest": textwrap.dedent("""\
            from velox_ledger.engine import VaultLedger
            from solution import post_stipends_v2

            def test_post_stipends_v2():
                led = VaultLedger(reserve_floor_minor=10)
                led.open_account("u1", 50)
                led.open_account("u2", 50)
                led.freeze("u2")
                assert post_stipends_v2(led, [("u1", 120), ("u2", 90)]) == 120
                assert led.snapshot("u1").balance_minor == 170
        """),
        "eval_prompt": (
            "Using the migrated `velox_ledger` v2 repository, write a Python function "
            "`reconcile_payouts_v2(ledger, payouts)` where `payouts` is a list of "
            "`(acct_code, amount_minor, ref_tag)` withdrawal tuples. For each payout, attempt a strict "
            "(non-partial) negative debit of `-amount_minor` using the v2 API. Count successful debits in "
            "`paid_count`, catch reserve-shortfall errors to accumulate their shortfall amount into "
            "`shortfall_total`, and catch frozen-account errors into `frozen_skipped`. Return "
            "`{'paid_count': int, 'shortfall_total': int, 'frozen_skipped': int}`."
        ),
        "eval_gold": textwrap.dedent("""\
            from velox_ledger.errors import InsufficientReserveError, VaultFrozenError
            from velox_ledger.models import LedgerEntry

            def reconcile_payouts_v2(ledger, payouts):
                paid_count = 0
                shortfall_total = 0
                frozen_skipped = 0
                for acct_code, amount_minor, ref_tag in payouts:
                    entry = LedgerEntry(acct_code=acct_code, signed_minor=-amount_minor, ref_tag=ref_tag)
                    try:
                        ledger.commit_entry(entry, allow_partial=False)
                        paid_count += 1
                    except InsufficientReserveError as exc:
                        shortfall_total += exc.shortfall_minor
                    except VaultFrozenError:
                        frozen_skipped += 1
                return {
                    "paid_count": paid_count,
                    "shortfall_total": shortfall_total,
                    "frozen_skipped": frozen_skipped,
                }
        """),
        "eval_pytest": textwrap.dedent("""\
            from velox_ledger.engine import VaultLedger
            from solution import reconcile_payouts_v2

            def test_reconcile_payouts_v2():
                led = VaultLedger(reserve_floor_minor=100)
                led.open_account("a1", 350)
                led.open_account("a2", 120)
                led.open_account("a3", 500)
                led.freeze("a3")
                res = reconcile_payouts_v2(
                    led,
                    [
                        ("a1", 200, "p1"),
                        ("a1", 100, "p2"),
                        ("a2", 80, "p3"),
                        ("a3", 50, "p4"),
                    ],
                )
                assert res == {"paid_count": 1, "shortfall_total": 110, "frozen_skipped": 1}
                assert led.snapshot("a1").balance_minor == 150
        """),
        "stale_v1_solution": textwrap.dedent("""\
            from velox_ledger.errors import VaultFrozenError, VaultOverdraftError
            from velox_ledger.models import Posting

            def reconcile_payouts_v2(ledger, payouts):
                paid_count = 0
                shortfall_total = 0
                frozen_skipped = 0
                for acct_code, amount_minor, ref_tag in payouts:
                    try:
                        ledger.apply_posting(Posting(account_id=acct_code, delta_cents=-amount_minor, memo=ref_tag))
                        paid_count += 1
                    except VaultOverdraftError as exc:
                        shortfall_total += exc.deficit_cents
                    except VaultFrozenError:
                        frozen_skipped += 1
                return {"paid_count": paid_count, "shortfall_total": shortfall_total, "frozen_skipped": frozen_skipped}
        """),
        "stale_v1_symbols": ["Posting", "apply_posting", "VaultOverdraftError", "deficit_cents"],
        "train2_prompt": (
            "Using the migrated `velox_ledger` v2 repository, write a Python function "
            "`draw_with_reserve_v2(reserve_floor_minor, acct_code, initial_minor, debit_minor, allow_partial)` "
            "that initializes a v2 ledger with `reserve_floor_minor`, opens `acct_code` with `initial_minor`, "
            "and attempts a negative debit of `-debit_minor` with `allow_partial`. Return "
            "`('ok', new_balance, applied_delta)` on success or `('shortfall', shortfall_amt, 0)` on a "
            "reserve-shortfall error."
        ),
        "train2_gold": textwrap.dedent("""\
            from velox_ledger.engine import VaultLedger
            from velox_ledger.errors import InsufficientReserveError
            from velox_ledger.models import LedgerEntry

            def draw_with_reserve_v2(reserve_floor_minor, acct_code, initial_minor, debit_minor, allow_partial):
                ledger = VaultLedger(reserve_floor_minor=reserve_floor_minor)
                ledger.open_account(acct_code, initial_minor)
                entry = LedgerEntry(acct_code=acct_code, signed_minor=-debit_minor, ref_tag="draw")
                try:
                    new_bal, applied = ledger.commit_entry(entry, allow_partial=allow_partial)
                    return ("ok", new_bal, applied)
                except InsufficientReserveError as exc:
                    return ("shortfall", exc.shortfall_minor, 0)
        """),
        "train2_pytest": textwrap.dedent("""\
            from solution import draw_with_reserve_v2

            def test_draw_with_reserve_v2():
                assert draw_with_reserve_v2(100, "a1", 250, 100, False) == ("ok", 150, -100)
                assert draw_with_reserve_v2(100, "a1", 250, 200, False) == ("shortfall", 50, 0)
                assert draw_with_reserve_v2(100, "a1", 250, 200, True) == ("ok", 100, -150)
        """),
        "atomic_views": [
            (
                "Give the exact Python submodule imports (`from velox_ledger.<submodule> import ...`) "
                "and v2 class/method signatures for the migrated `velox_ledger` v2 repository.",
                "```python\n"
                "from velox_ledger.errors import InsufficientReserveError, VaultFrozenError\n"
                "from velox_ledger.models import LedgerEntry, VaultSnapshot\n"
                "from velox_ledger.engine import VaultLedger\n"
                "# REMOVED v1 APIs (DO NOT USE): Posting, apply_posting, VaultOverdraftError, deficit_cents\n"
                "# InsufficientReserveError(acct_code: str, shortfall_minor: int)  # attribute .shortfall_minor\n"
                "# VaultFrozenError(acct_code: str)\n"
                "# LedgerEntry(acct_code: str, signed_minor: int, ref_tag: str = '')\n"
                "# VaultSnapshot(acct_code: str, balance_minor: int, frozen: bool)\n"
                "# VaultLedger(reserve_floor_minor: int = 0):\n"
                "#   .open_account(acct_code, initial_minor=0) -> None\n"
                "#   .freeze(acct_code) -> None\n"
                "#   .commit_entry(entry: LedgerEntry, allow_partial: bool = False) -> tuple[int, int]\n"
                "#   .snapshot(acct_code) -> VaultSnapshot\n"
                "```",
            ),
        ],
        "required_imports": [
            ("velox_ledger.errors", "InsufficientReserveError"),
            ("velox_ledger.errors", "VaultFrozenError"),
            ("velox_ledger.models", "LedgerEntry"),
        ],
        "required_symbols": [
            "InsufficientReserveError",
            "VaultFrozenError",
            "LedgerEntry",
            "commit_entry",
            "shortfall_minor",
        ],
        "eval_fn": "reconcile_payouts_v2",
        "forbidden_leak_tokens": [
            "LedgerEntry",
            "commit_entry",
            "InsufficientReserveError",
            "shortfall_minor",
            "VaultFrozenError",
            "VaultLedger",
            "Posting",
            "apply_posting",
        ],
    },
    # -----------------------------------------------------------------------
    # Migration 2: kestrel_dag v1 -> v2 (Breaking Graph Class & Priority Tiers)
    # -----------------------------------------------------------------------
    {
        "id": "kestrel_dag",
        "title": "Kestrel Workflow DAG Scheduler (v2 Migration)",
        "files": {
            "kestrel_dag/__init__.py": textwrap.dedent("""\
                from .errors import CyclicGraphFault, MissingStageError
                from .models import TaskNode
                from .planner import PipelineDAG

                __all__ = ["CyclicGraphFault", "MissingStageError", "TaskNode", "PipelineDAG"]
            """),
            "kestrel_dag/errors.py": textwrap.dedent("""\
                class CyclicGraphFault(Exception):
                    pass


                class MissingStageError(Exception):
                    def __init__(self, missing_dep: str):
                        super().__init__(f"Missing dependency: {missing_dep}")
                        self.missing_dep = missing_dep
            """),
            "kestrel_dag/models.py": textwrap.dedent("""\
                from dataclasses import dataclass


                @dataclass(frozen=True)
                class TaskNode:
                    node_key: str
                    requires: tuple[str, ...]
                    weight_units: int
                    priority: int = 0
            """),
            "kestrel_dag/planner.py": textwrap.dedent("""\
                from .errors import CyclicGraphFault, MissingStageError
                from .models import TaskNode


                class PipelineDAG:
                    def __init__(self):
                        self._nodes: dict[str, TaskNode] = {}

                    def add_node(self, node: TaskNode) -> None:
                        self._nodes[node.node_key] = node

                    def _check_missing(self) -> None:
                        for nd in self._nodes.values():
                            for req in nd.requires:
                                if req not in self._nodes:
                                    raise MissingStageError(req)

                    def schedule_tiers(self) -> list[list[str]]:
                        self._check_missing()
                        rem = {k: set(nd.requires) for k, nd in self._nodes.items()}
                        tiers: list[list[str]] = []
                        while rem:
                            ready = sorted(
                                (k for k, ds in rem.items() if not ds),
                                key=lambda k: (-self._nodes[k].priority, k),
                            )
                            if not ready:
                                raise CyclicGraphFault("Cycle in PipelineDAG")
                            tiers.append(ready)
                            for k in ready:
                                del rem[k]
                            for ds in rem.values():
                                ds.difference_update(ready)
                        return tiers

                    def max_chain_weight(self) -> int:
                        tiers = self.schedule_tiers()
                        best: dict[str, int] = {}
                        for tier in tiers:
                            for k in tier:
                                nd = self._nodes[k]
                                prev = max((best[r] for r in nd.requires), default=0)
                                best[k] = prev + nd.weight_units
                        return max(best.values(), default=0)
            """),
        },
        "doc": textwrap.dedent("""\
            BREAKING MIGRATION: `kestrel_dag` v1 -> v2
            Removed v1 APIs (DO NOT USE): `ExecutionGraph`, `StageSpec`, `register`, `topo_waves`, `critical_path_ms`, `CycleDetectedError`.
            New v2 APIs:
              - `kestrel_dag/errors.py`:
                  * `CyclicGraphFault(Exception)` (replaces `CycleDetectedError`)
                  * `MissingStageError(missing_dep: str)`
              - `kestrel_dag/models.py`:
                  * `TaskNode(node_key: str, requires: tuple[str, ...], weight_units: int, priority: int = 0)`
              - `kestrel_dag/planner.py`:
                  * `PipelineDAG()` (replaces `ExecutionGraph`)
                  * `.add_node(node: TaskNode) -> None`
                  * `.schedule_tiers() -> list[list[str]]` (priority-descending, then key ascending)
                  * `.max_chain_weight() -> int`
        """),
        "train_prompt": (
            "Using the migrated `kestrel_dag` v2 repository, write a Python function "
            "`compile_tiers_v2(raw_nodes)` where `raw_nodes` is a list of "
            "`(node_key, requires_list, weight_units, priority)` tuples. Add every node via the v2 DAG "
            "API and return the scheduled tiers list."
        ),
        "train_gold": textwrap.dedent("""\
            from kestrel_dag.models import TaskNode
            from kestrel_dag.planner import PipelineDAG

            def compile_tiers_v2(raw_nodes):
                dag = PipelineDAG()
                for key, reqs, w, prio in raw_nodes:
                    dag.add_node(TaskNode(node_key=key, requires=tuple(reqs), weight_units=w, priority=prio))
                return dag.schedule_tiers()
        """),
        "train_pytest": textwrap.dedent("""\
            from solution import compile_tiers_v2

            def test_compile_tiers_v2():
                tiers = compile_tiers_v2([
                    ("init", [], 5, 1),
                    ("low_job", ["init"], 10, 1),
                    ("high_job", ["init"], 8, 9),
                ])
                assert tiers == [["init"], ["high_job", "low_job"]]
        """),
        "eval_prompt": (
            "Using the migrated `kestrel_dag` v2 repository, write a Python function "
            "`plan_priority_dag_v2(raw_nodes)` taking a list of "
            "`(node_key, requires_list, weight_units, priority)` tuples. Construct the v2 DAG and compute "
            "its priority-ordered tiers and maximum chain weight. On a cycle fault return "
            "`{'ok': False, 'reason': 'cyclic', 'tiers': [], 'chain_weight': 0}`. On a missing-dependency "
            "error return `{'ok': False, 'reason': 'missing', 'tiers': [], 'chain_weight': 0}`. Otherwise "
            "return `{'ok': True, 'reason': 'ready', 'tiers': tiers, 'chain_weight': chain_weight}`."
        ),
        "eval_gold": textwrap.dedent("""\
            from kestrel_dag.errors import CyclicGraphFault, MissingStageError
            from kestrel_dag.models import TaskNode
            from kestrel_dag.planner import PipelineDAG

            def plan_priority_dag_v2(raw_nodes):
                dag = PipelineDAG()
                for key, reqs, w, prio in raw_nodes:
                    dag.add_node(TaskNode(node_key=key, requires=tuple(reqs), weight_units=w, priority=prio))
                try:
                    tiers = dag.schedule_tiers()
                    cw = dag.max_chain_weight()
                except CyclicGraphFault:
                    return {"ok": False, "reason": "cyclic", "tiers": [], "chain_weight": 0}
                except MissingStageError:
                    return {"ok": False, "reason": "missing", "tiers": [], "chain_weight": 0}
                return {"ok": True, "reason": "ready", "tiers": tiers, "chain_weight": cw}
        """),
        "eval_pytest": textwrap.dedent("""\
            from solution import plan_priority_dag_v2

            def test_plan_priority_dag_v2():
                ok = plan_priority_dag_v2([
                    ("src", [], 4, 1),
                    ("beta", ["src"], 12, 2),
                    ("alpha", ["src"], 20, 10),
                    ("sink", ["alpha", "beta"], 6, 1),
                ])
                assert ok == {
                    "ok": True,
                    "reason": "ready",
                    "tiers": [["src"], ["alpha", "beta"], ["sink"]],
                    "chain_weight": 30,
                }
                cyc = plan_priority_dag_v2([("a", ["b"], 1, 0), ("b", ["a"], 1, 0)])
                assert cyc == {"ok": False, "reason": "cyclic", "tiers": [], "chain_weight": 0}
                miss = plan_priority_dag_v2([("a", ["nope"], 1, 0)])
                assert miss == {"ok": False, "reason": "missing", "tiers": [], "chain_weight": 0}
        """),
        "stale_v1_solution": textwrap.dedent("""\
            from kestrel_dag.errors import CycleDetectedError, MissingStageError
            from kestrel_dag.models import StageSpec
            from kestrel_dag.planner import ExecutionGraph

            def plan_priority_dag_v2(raw_nodes):
                g = ExecutionGraph()
                for key, reqs, w, _prio in raw_nodes:
                    g.register(StageSpec(stage_id=key, deps=tuple(reqs), cost_ms=w))
                try:
                    return {"ok": True, "reason": "ready", "tiers": g.topo_waves(), "chain_weight": g.critical_path_ms()}
                except CycleDetectedError:
                    return {"ok": False, "reason": "cyclic", "tiers": [], "chain_weight": 0}
                except MissingStageError:
                    return {"ok": False, "reason": "missing", "tiers": [], "chain_weight": 0}
        """),
        "stale_v1_symbols": [
            "ExecutionGraph",
            "StageSpec",
            "topo_waves",
            "critical_path_ms",
            "CycleDetectedError",
        ],
        "train2_prompt": (
            "Using the migrated `kestrel_dag` v2 repository, write a Python function "
            "`check_chain_weight_v2(raw_nodes)` where `raw_nodes` is a list of "
            "`(node_key, requires_list, weight_units, priority)` tuples. Build the v2 DAG and return "
            "its maximum chain weight, or `-1` on a cycle fault and `-2` on a missing-dependency error."
        ),
        "train2_gold": textwrap.dedent("""\
            from kestrel_dag.errors import CyclicGraphFault, MissingStageError
            from kestrel_dag.models import TaskNode
            from kestrel_dag.planner import PipelineDAG

            def check_chain_weight_v2(raw_nodes):
                dag = PipelineDAG()
                for key, reqs, w, prio in raw_nodes:
                    dag.add_node(TaskNode(node_key=key, requires=tuple(reqs), weight_units=w, priority=prio))
                try:
                    return dag.max_chain_weight()
                except CyclicGraphFault:
                    return -1
                except MissingStageError:
                    return -2
        """),
        "train2_pytest": textwrap.dedent("""\
            from solution import check_chain_weight_v2

            def test_check_chain_weight_v2():
                assert check_chain_weight_v2([("a", [], 5, 1), ("b", ["a"], 12, 3)]) == 17
                assert check_chain_weight_v2([("a", ["b"], 1, 0), ("b", ["a"], 1, 0)]) == -1
                assert check_chain_weight_v2([("a", ["missing"], 1, 0)]) == -2
        """),
        "atomic_views": [
            (
                "Give the exact Python submodule imports (`from kestrel_dag.<submodule> import ...`) "
                "and v2 class/method signatures for the migrated `kestrel_dag` v2 repository.",
                "```python\n"
                "from kestrel_dag.errors import CyclicGraphFault, MissingStageError\n"
                "from kestrel_dag.models import TaskNode\n"
                "from kestrel_dag.planner import PipelineDAG\n"
                "# REMOVED v1 APIs (DO NOT USE): ExecutionGraph, StageSpec, register, topo_waves, critical_path_ms, CycleDetectedError\n"
                "# CyclicGraphFault(Exception), MissingStageError(missing_dep: str)\n"
                "# TaskNode(node_key: str, requires: tuple[str, ...], weight_units: int, priority: int = 0)\n"
                "# PipelineDAG():\n"
                "#   .add_node(node: TaskNode) -> None\n"
                "#   .schedule_tiers() -> list[list[str]]  # raises MissingStageError, CyclicGraphFault\n"
                "#   .max_chain_weight() -> int\n"
                "```",
            ),
        ],
        "required_imports": [
            ("kestrel_dag.errors", "CyclicGraphFault"),
            ("kestrel_dag.errors", "MissingStageError"),
            ("kestrel_dag.models", "TaskNode"),
            ("kestrel_dag.planner", "PipelineDAG"),
        ],
        "required_symbols": [
            "CyclicGraphFault",
            "MissingStageError",
            "TaskNode",
            "PipelineDAG",
            "add_node",
            "schedule_tiers",
            "max_chain_weight",
        ],
        "eval_fn": "plan_priority_dag_v2",
        "forbidden_leak_tokens": [
            "PipelineDAG",
            "TaskNode",
            "schedule_tiers",
            "max_chain_weight",
            "CyclicGraphFault",
            "MissingStageError",
            "ExecutionGraph",
            "StageSpec",
        ],
    },
]


# ---------------------------------------------------------------------------
# Code Extraction (<think>-Safe + Preserves Body Indent!) & Diagnostic Grader
# ---------------------------------------------------------------------------
def extract_python_code(text: str, preserve_leading_indent: bool = False) -> str:
    """Extract Python code cleanly: strips <think> blocks, handles closed, empty, or truncated fences."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    if "<think>" in cleaned.lower():
        cleaned = re.split(r"<think>", cleaned, maxsplit=1, flags=re.IGNORECASE)[0]
    m = re.search(r"```(?:python|py)?[ \t]*\r?\n(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if m:
        code = m.group(1)
    else:
        m_inline = re.match(r"^\s*```(?:python|py)?\s*```\s*$", cleaned, flags=re.IGNORECASE)
        if m_inline:
            return ""
        m_open = re.search(r"```(?:python|py)?[ \t]*\r?\n(.*)", cleaned, flags=re.DOTALL | re.IGNORECASE)
        code = m_open.group(1) if m_open else cleaned
    code = code.strip("\r\n")
    return code if preserve_leading_indent else code.strip()


def classify_pytest_failure(raw_out: str, code: str, ok: bool, pytest_out: str) -> str:
    """Categorize execution result into a concise failure taxonomy for fast diagnosis."""
    if ok:
        return "pass"
    raw_low = raw_out.lower()
    if "<think>" in raw_low and "</think>" not in raw_low and not code.strip():
        return "think_truncated"
    if not code.strip():
        return "empty_code"
    if pytest_out == "TIMEOUT":
        return "timeout"
    if "SyntaxError" in pytest_out or "IndentationError" in pytest_out:
        return "syntax_err"
    if "ModuleNotFoundError" in pytest_out or "ImportError" in pytest_out:
        return "import_err"
    if "NameError" in pytest_out:
        return "name_err"
    if "AttributeError" in pytest_out:
        return "attr_err"
    if "TypeError" in pytest_out:
        return "type_err"
    if "AssertionError" in pytest_out or "assert " in pytest_out:
        return "assert_fail"
    return "runtime_err"


def has_stale_symbols(code: str, stale_symbols: list[str]) -> list[str]:
    """Detect any deprecated v1 API symbols echoed in a v2 migration candidate."""
    found = []
    for sym in stale_symbols:
        if re.search(rf"\b{re.escape(sym)}\b", code):
            found.append(sym)
    return found


def compute_cross_file_import_recall(
    code: str,
    required_imports: list[tuple[str, str]],
    required_symbols: list[str],
) -> dict[str, Any]:
    """
    Measure granular cross-file API recall via AST (with regex fallback on SyntaxError):
      - `import_recall_pct`: fraction of required `(pkg.submodule, Symbol)` pairs imported
        cleanly from the exact submodule (`from pkg.sub import Sym` or `import pkg.sub; pkg.sub.Sym`).
      - `symbol_recall_pct`: fraction of required custom repository symbols referenced anywhere in code.
    """
    exact_pairs: set[tuple[str, str]] = set()
    imported_modules: set[str] = set()
    parsed_ok = False
    try:
        tree = ast.parse(code)
        parsed_ok = True
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                mod = node.module
                for alias in node.names:
                    if alias.name == "*":
                        for req_mod, req_sym in required_imports:
                            if req_mod == mod:
                                exact_pairs.add((req_mod, req_sym))
                    else:
                        exact_pairs.add((mod, alias.name))
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    imported_modules.add(alias.name)
    except SyntaxError:
        for m in re.finditer(r"^\s*from\s+([A-Za-z0-9_.]+)\s+import\s+([^\n#]+)", code, flags=re.MULTILINE):
            mod = m.group(1).strip()
            names_raw = m.group(2).replace("(", "").replace(")", "")
            for item in names_raw.split(","):
                tok = item.strip().split(" as ")[0].strip()
                if tok:
                    exact_pairs.add((mod, tok))

    # Also credit `import pkg.sub` + `sub.Sym` or `pkg.sub.Sym` usage
    for req_mod, req_sym in required_imports:
        if req_mod in imported_modules and re.search(rf"\b{re.escape(req_sym)}\b", code):
            exact_pairs.add((req_mod, req_sym))

    imp_hits = [f"{m}.{s}" for m, s in required_imports if (m, s) in exact_pairs]
    imp_pct = round(100.0 * len(imp_hits) / max(1, len(required_imports)), 1)

    sym_hits = [s for s in required_symbols if re.search(rf"\b{re.escape(s)}\b", code)]
    sym_pct = round(100.0 * len(sym_hits) / max(1, len(required_symbols)), 1)
    return {
        "import_recall_pct": imp_pct,
        "symbol_recall_pct": sym_pct,
        "import_hits": len(imp_hits),
        "import_total": len(required_imports),
        "symbol_hits": len(sym_hits),
        "symbol_total": len(required_symbols),
        "ast_ok": parsed_ok,
    }


def run_repo_pytest(
    repo_files: dict[str, str],
    candidate_code: str,
    pytest_source: str,
    timeout_sec: float = 8.0,
) -> tuple[bool, str]:
    """Materialize a multi-file repository into an isolated temp directory and run real pytest."""
    with tempfile.TemporaryDirectory(prefix="wonm_repo_") as tmpd:
        root = Path(tmpd)
        for rel_path, content in repo_files.items():
            full = root / rel_path
            full.parent.mkdir(parents=True, exist_ok=True)
            full.write_text(content, encoding="utf-8")
        (root / "solution.py").write_text(candidate_code, encoding="utf-8")
        (root / "test_eval.py").write_text(pytest_source, encoding="utf-8")

        env = os.environ.copy()
        env["PYTHONPATH"] = str(root) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env["PYTHONDONTWRITEBYTECODE"] = "1"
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


def run_humaneval_test(prompt: str, completion: str, test_code: str, entry_point: str, timeout_sec: float = 4.0) -> bool:
    """Grade one HumanEval completion in an isolated subprocess (preserves imports & body indent)."""
    code = extract_python_code(completion, preserve_leading_indent=True)
    if not code.strip():
        return False
    if f"def {entry_point}" in code:
        imports = "\n".join(ln for ln in prompt.splitlines() if ln.startswith(("from ", "import ")))
        full_src = f"{imports}\n\n{code}\n\n{test_code}\n\ncheck({entry_point})\n"
    else:
        full_src = f"{prompt}{code}\n\n{test_code}\n\ncheck({entry_point})\n"
    with tempfile.TemporaryDirectory(prefix="wonm_he_") as tmpd:
        p = Path(tmpd) / "run_he.py"
        p.write_text(full_src, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, str(p)],
                cwd=tmpd,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            return proc.returncode == 0
        except Exception:
            return False


# ---------------------------------------------------------------------------
# Per-Repo Scoped FastDenseWONM (Supports Exact Targeted v1 -> v2 Rollback!)
# ---------------------------------------------------------------------------
def make_repo_scoped_wonm(model, cfg):
    """Instantiate FastDenseWONM extended with per-repo slot tracking & exact targeted rollback."""
    import torch
    from fast_wonm_kernel import FastDenseWONM

    class RepoScopedFastWONM(FastDenseWONM):
        def __init__(self, m, c):
            super().__init__(m, c)
            self.repo_slots: dict[str, set[tuple[int, int]]] = {}

        def learn_repo_view(
            self,
            repo_id: str,
            input_ids: torch.Tensor,
            labels: torch.Tensor,
            prompt_start: int = 0,
            prompt_end: Optional[int] = None,
        ) -> dict[str, float]:
            before_keys = set(self._undo_ledger.keys())
            info = self.learn_example(input_ids, labels, prompt_start=prompt_start, prompt_end=prompt_end)
            new_keys = set(self._undo_ledger.keys()) - before_keys
            if new_keys:
                self.repo_slots.setdefault(repo_id, set()).update(new_keys)
            return info

        @torch.no_grad()
        def rollback_repo(self, repo_id: str) -> int:
            """Bitwise-exact rollback of ONLY `repo_id`'s claimed W_down slots (sibling repos untouched!)."""
            slots = self.repo_slots.pop(repo_id, set())
            n_restored = 0
            for li, col in slots:
                orig = self._undo_ledger.pop((li, col), None)
                if orig is not None:
                    self.down_mods[li].weight.data[:, col].copy_(orig.to(self.device))
                    self.usage_count[li, col] = 0
                    n_restored += 1
            return n_restored

    return RepoScopedFastWONM(model, cfg)


# ---------------------------------------------------------------------------
# CPU Self-Test (--self-test): Zero Leakage + 16/16 Pytest + Targeted Rollback
# ---------------------------------------------------------------------------
def self_test_benchmark() -> int:
    t0 = time.perf_counter()
    print("=== WONM v2.3 Pillar 3 Self-Test: Multi-File Repo Continual Coding Benchmark ===")

    # 1. Zero prompt leakage + zero Task-B leakage + A1/A2/B disjointness + symbol coverage
    for phase_name, specs in (("v1", REPOS_V1), ("v2", MIGRATIONS_V2)):
        for spec in specs:
            ep_low = spec["eval_prompt"].lower()
            tp1_low = spec["train_prompt"].lower()
            tp2_low = spec["train2_prompt"].lower()
            assert spec["id"] in spec["eval_prompt"]
            assert spec["id"] in spec["train_prompt"] and spec["id"] in spec["train2_prompt"]
            assert len(spec["atomic_views"]) == 1, f"Expected 1 crisp import/signature view in {phase_name} {spec['id']}"
            av_ans_joined = "\n".join(a for _q, a in spec["atomic_views"])
            for tok in spec["forbidden_leak_tokens"]:
                assert tok.lower() not in ep_low, f"Prompt leakage in {phase_name} eval_prompt of {spec['id']}: '{tok}'"
                assert tok.lower() not in tp1_low, f"Prompt leakage in {phase_name} train_prompt of {spec['id']}: '{tok}'"
                assert tok.lower() not in tp2_low, f"Prompt leakage in {phase_name} train2_prompt of {spec['id']}: '{tok}'"
                for q_txt, _a_txt in spec["atomic_views"]:
                    assert tok.lower() not in q_txt.lower(), (
                        f"Prompt leakage in {phase_name} atomic_view question of {spec['id']}: '{tok}'"
                    )
                assert tok in spec["doc"], f"Forbidden symbol '{tok}' missing from {phase_name} doc of {spec['id']}"
                assert tok in av_ans_joined, f"Forbidden symbol '{tok}' missing from {phase_name} atomic_views of {spec['id']}"
            # Verify Task B unseen function name NEVER leaks into doc, atomic_views, Task A1, or Task A2
            eval_fn = spec["eval_fn"]
            assert eval_fn not in spec["doc"], f"Task B fn '{eval_fn}' leaked into doc of {spec['id']}"
            assert eval_fn not in spec["train_gold"], f"Task B fn '{eval_fn}' leaked into train_gold of {spec['id']}"
            assert eval_fn not in spec["train2_gold"], f"Task B fn '{eval_fn}' leaked into train2_gold of {spec['id']}"
            assert eval_fn not in av_ans_joined, f"Task B fn '{eval_fn}' leaked into atomic_views of {spec['id']}"
            # Verify Task A1, Task A2, and Task B define mutually disjoint function names
            fn_a1 = re.search(r"def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", spec["train_gold"]).group(1)
            fn_a2 = re.search(r"def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", spec["train2_gold"]).group(1)
            assert len({fn_a1, fn_a2, eval_fn}) == 3, f"Non-disjoint task functions in {spec['id']}: {fn_a1}, {fn_a2}, {eval_fn}"
            assert fn_a1 not in spec["train2_gold"] and fn_a2 not in spec["train_gold"]
            assert len(spec["files"]) >= 4, f"Expected >= 4 files in {spec['id']}"
            # Verify granular cross-file import recall on gold vs wrong top-level import vs empty stub
            g_rec = compute_cross_file_import_recall(spec["eval_gold"], spec["required_imports"], spec["required_symbols"])
            assert g_rec["import_recall_pct"] == 100.0 and g_rec["symbol_recall_pct"] == 100.0, (
                f"Gold import/symbol recall < 100% for {phase_name} {spec['id']}: {g_rec}"
            )
            bad_top = f"from {spec['id']} import WrongSymbol\n"
            b_rec = compute_cross_file_import_recall(bad_top, spec["required_imports"], spec["required_symbols"])
            assert b_rec["import_recall_pct"] == 0.0 and b_rec["symbol_recall_pct"] == 0.0
    print("  [PASS 1/5] Zero prompt & Task-B leakage, A1/A2/B disjointness, & AST import recall verified (6 v1 + 2 v2)")

    # 2. Isolated real pytest verification of all 6 v1 repos (Task A1 + Task A2 + Unseen Task B PASS, stub FAIL)
    n_passed = 0
    for repo in REPOS_V1:
        ok_tr1, out_tr1 = run_repo_pytest(repo["files"], repo["train_gold"], repo["train_pytest"])
        assert ok_tr1, f"v1 Task A1 gold failed for {repo['id']}:\n{out_tr1}"
        ok_tr2, out_tr2 = run_repo_pytest(repo["files"], repo["train2_gold"], repo["train2_pytest"])
        assert ok_tr2, f"v1 Task A2 gold failed for {repo['id']}:\n{out_tr2}"
        ok_ev, out_ev = run_repo_pytest(repo["files"], repo["eval_gold"], repo["eval_pytest"])
        assert ok_ev, f"v1 eval gold failed for {repo['id']}:\n{out_ev}"
        ok_stub, out_stub = run_repo_pytest(repo["files"], "# empty stub\n", repo["eval_pytest"])
        assert not ok_stub, f"Empty stub unexpectedly passed v1 eval for {repo['id']}"
        assert classify_pytest_failure("# empty stub\n", "# empty stub\n", ok_stub, out_stub) == "import_err"
        n_passed += 3
    print("  [PASS 2/5] Phase 1 (v1): 18/18 real isolated pytest suites passed (6 A1 + 6 A2 + 6 unseen B, 0/6 stub)")

    # 3. Isolated real pytest verification of both v1 -> v2 breaking migrations (A1 + A2 + unseen B)
    for mig in MIGRATIONS_V2:
        ok_tr1, out_tr1 = run_repo_pytest(mig["files"], mig["train_gold"], mig["train_pytest"])
        assert ok_tr1, f"v2 Task A1 gold failed for {mig['id']}:\n{out_tr1}"
        ok_tr2, out_tr2 = run_repo_pytest(mig["files"], mig["train2_gold"], mig["train2_pytest"])
        assert ok_tr2, f"v2 Task A2 gold failed for {mig['id']}:\n{out_tr2}"
        ok_ev, out_ev = run_repo_pytest(mig["files"], mig["eval_gold"], mig["eval_pytest"])
        assert ok_ev, f"v2 eval gold failed for {mig['id']}:\n{out_ev}"
        for g_key in ("train_gold", "train2_gold", "eval_gold"):
            stale_in_gold = has_stale_symbols(mig[g_key], mig["stale_v1_symbols"])
            assert not stale_in_gold, f"Stale v1 symbols in v2 {g_key} for {mig['id']}: {stale_in_gold}"
        stale_in_v1 = has_stale_symbols(mig["stale_v1_solution"], mig["stale_v1_symbols"])
        assert len(stale_in_v1) > 0
        ok_stale, out_stale = run_repo_pytest(mig["files"], mig["stale_v1_solution"], mig["eval_pytest"])
        assert not ok_stale, f"Stale v1 code unexpectedly passed v2 migration pytest for {mig['id']}"
        assert classify_pytest_failure(mig["stale_v1_solution"], mig["stale_v1_solution"], ok_stale, out_stale) in (
            "import_err",
            "attr_err",
        )
        n_passed += 3
    print("  [PASS 3/5] Phase 2 (v1->v2): 6/6 real isolated pytest suites passed + stale v1 verified breaking (0/2)")

    # 4. <think> stripping, empty-fence handling, failure taxonomy, HumanEval typing-import/indent
    assert extract_python_code("<think>reasoning...</think>\n```python\nx = 1\n```") == "x = 1"
    assert extract_python_code("<think>never closed reasoning") == ""
    assert extract_python_code("```python```") == ""
    assert classify_pytest_failure("<think>never closed", "", False, "") == "think_truncated"
    assert classify_pytest_failure("```python```", "", False, "") == "empty_code"
    assert extract_python_code("```python\ndef f():\n    return 2") == "def f():\n    return 2"
    he_fenced = "<think>ok</think>\n```python\n    return sum(xs)\n```"
    assert extract_python_code(he_fenced, preserve_leading_indent=True) == "    return sum(xs)"
    assert run_humaneval_test(
        prompt="from typing import List\n\ndef sum_all(xs: List[int]) -> int:\n",
        completion=he_fenced,
        test_code="def check(fn):\n    assert fn([1, 2, 3]) == 6\n",
        entry_point="sum_all",
    )
    he_full_def = "```python\ndef sum_all(xs: List[int]) -> int:\n    return sum(xs)\n```"
    assert run_humaneval_test(
        prompt="from typing import List\n\ndef sum_all(xs: List[int]) -> int:\n",
        completion=he_full_def,
        test_code="def check(fn):\n    assert fn([4, 5]) == 9\n",
        entry_point="sum_all",
    )
    print("  [PASS 4/5] <think>/empty-fence stripping, failure taxonomy, & HumanEval grader verified")

    # 5. RepoScopedFastWONM atomic per-view + targeted per-repo v1->v2 rollback on CPU
    try:
        import torch
        from fast_wonm_kernel import SyntheticSwiGLULM, WONMConfig

        torch.manual_seed(7)
        m = SyntheticSwiGLULM(vocab=64, d_model=16, d_ff=48, n_layers=3)
        orig_sd = {k: v.clone() for k, v in m.state_dict().items()}
        ctrl = make_repo_scoped_wonm(
            m, WONMConfig(top_k=6, step_scale=0.35, steps_per_example=3, alloc_policy="per_layer")
        )
        ctrl.calibrate_background([torch.randint(0, 64, (2, 10)) for _ in range(2)])

        # Teach repo_a (2 atomic views) and repo_b (2 atomic views)
        for rid in ("repo_a", "repo_b"):
            for _ in range(2):
                x = torch.randint(0, 64, (1, 10))
                y = x.clone()
                y[:, :4] = -100
                info = ctrl.learn_repo_view(rid, x, y, prompt_start=0, prompt_end=4)
                assert info["n_claimed"] == 6 and info["loss_after"] < info["loss_before"]

        assert len(ctrl.repo_slots["repo_a"]) == 12 and len(ctrl.repo_slots["repo_b"]) == 12
        repo_b_slots = set(ctrl.repo_slots["repo_b"])
        repo_b_cols_before = {
            (li, c): m.model.layers[li].mlp.down_proj.weight.data[:, c].clone()
            for li, c in repo_b_slots
        }
        repo_a_slots = set(ctrl.repo_slots["repo_a"])

        # Targeted rollback of repo_a ONLY (leaves repo_b bit-for-bit untouched!)
        n_rolled = ctrl.rollback_repo("repo_a")
        assert n_rolled == 12
        for li, c in repo_a_slots:
            orig_col = orig_sd[f"model.layers.{li}.mlp.down_proj.weight"][:, c]
            assert torch.equal(m.model.layers[li].mlp.down_proj.weight.data[:, c], orig_col)
            assert int(ctrl.usage_count[li, c].item()) == 0
        for (li, c), col_b in repo_b_cols_before.items():
            assert torch.equal(m.model.layers[li].mlp.down_proj.weight.data[:, c], col_b)
            assert int(ctrl.usage_count[li, c].item()) == 1

        # Full rollback restores everything bitwise exact
        ctrl.restore_original_weights()
        for k, p in m.state_dict().items():
            assert torch.equal(p, orig_sd[k])
        ctrl.remove_wrappers()
        print("  [PASS 5/5] RepoScopedFastWONM atomic views & targeted v1->v2 rollback verified (0 sibling drift)")
    except ImportError:
        print("  [SKIP 5/5] torch not installed in this interpreter, skipped RepoScopedFastWONM smoke")

    print(
        f"=== SELF-TEST PASS: {n_passed}/{n_passed} real pytest suites + zero prompt/Task-B leakage "
        f"in {time.perf_counter() - t0:.2f}s ==="
    )
    return 0


# ---------------------------------------------------------------------------
# GPU Benchmark Runner (v2.1: Batched Eval, Chat-Framed HumanEval, Diagnostics)
# ---------------------------------------------------------------------------
def _apply_chat(tok, msgs: list[dict[str, str]]) -> str:
    if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
        try:
            return tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return "\n".join(m["content"] for m in msgs) + "\n"


def _make_atomic_qa_prompt(tok, question: str) -> str:
    """Concise chat prompt for atomic repo import/model/method views (Views 1A, 1B, 1C)."""
    return _apply_chat(
        tok,
        [
            {"role": "system", "content": "Provide the exact Python repository API details concisely."},
            {"role": "user", "content": question},
        ],
    )


def _make_repo_code_prompt(tok, prompt_txt: str) -> str:
    """Unified chat prompt used identically for View 2 training and seen/unseen evaluation."""
    return _apply_chat(
        tok,
        [
            {
                "role": "system",
                "content": (
                    "Return ONLY a valid Python implementation using the requested repository's API "
                    "in a ```python code block. No explanation."
                ),
            },
            {"role": "user", "content": prompt_txt},
        ],
    )


def _make_he_prompt(tok, he_item: dict[str, Any]) -> str:
    """Chat-framed HumanEval prompt with enable_thinking=False (matches code_skill_v2)."""
    return _apply_chat(
        tok,
        [
            {"role": "system", "content": "Complete the Python function accurately. Return ONLY valid Python code in a ```python code block."},
            {"role": "user", "content": f"Complete this Python function:\n\n```python\n{he_item['prompt']}```"},
        ],
    )


def _load_causal_lm(model_name: str, dtype, device_map: str = "cuda"):
    from transformers import AutoModelForCausalLM

    last_err: Optional[Exception] = None
    for kwargs in (
        {"torch_dtype": dtype, "device_map": device_map, "use_kernels": False},
        {"dtype": dtype, "device_map": device_map, "use_kernels": False},
        {"torch_dtype": dtype, "device_map": device_map},
        {"dtype": dtype, "device_map": device_map},
    ):
        try:
            return AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        except TypeError as exc:
            last_err = exc
    raise last_err if last_err is not None else RuntimeError(f"Failed to load {model_name}")


def _tally_reasons(details: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for d in details:
        r = d["reason"]
        counts[r] = counts.get(r, 0) + 1
    return counts


def run_gpu_benchmark(args: argparse.Namespace) -> int:
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer
    from fast_wonm_kernel import FastDenseWONM, WONMConfig

    tag = args.model.replace("/", "_").lower()
    res_dir = Path(args.workdir) / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    out_path = res_dir / f"repo_bench_v2_3_{tag}.json"

    print(f"Loading {args.model} for Multi-File Repo Continual Coding Benchmark (v2.3 Dual-PR SC-WONM)...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"
    model = _load_causal_lm(args.model, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    device = next(model.parameters()).device

    # Load Salesforce/wikitext for calibration + exact full-vocab KL
    wt_train = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train[:3000]")
    wt_val = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
    bg_txt = "\n".join(r["text"] for r in wt_train if len(r["text"].strip()) > 60)
    val_txt = "\n".join(r["text"] for r in wt_val if len(r["text"].strip()) > 60)
    bg_ids = tok(bg_txt, return_tensors="pt", add_special_tokens=False).input_ids[0][: 64 * 128].view(64, 128)
    val_ids = tok(val_txt, return_tensors="pt", add_special_tokens=False).input_ids[0][: 32 * 128].view(32, 128)

    # Load HumanEval + MMLU-285
    he_ds = list(load_dataset("openai/openai_humaneval", split="test"))[: args.n_humaneval]
    mmlu_raw = load_dataset("cais/mmlu", "all", split="test")
    by_subj: dict[str, list[dict[str, Any]]] = {}
    for row in mmlu_raw:
        lst = by_subj.setdefault(row["subject"], [])
        if len(lst) < 5:
            lst.append({"subject": row["subject"], "question": row["question"], "choices": list(row["choices"]), "answer": int(row["answer"])})
    mmlu_items = [x for s in sorted(by_subj) for x in by_subj[s]]

    # Cache exact base logprobs on CPU for KL
    base_lp_cache = []
    with torch.no_grad():
        for i in range(0, 12, 2):
            b = val_ids[i : i + 2].to(device)
            lp = F.log_softmax(model(input_ids=b, use_cache=False).logits[:, :-1, :].float(), dim=-1).to(torch.float16).cpu()
            base_lp_cache.append(lp)

    snap = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    def restore_base() -> None:
        with torch.no_grad():
            for k, v in model.state_dict().items():
                v.copy_(snap[k], non_blocking=True)
        torch.cuda.synchronize()
        model.eval()

    def build_atomic_repo_views(spec: dict[str, Any]) -> list[tuple[torch.Tensor, torch.Tensor, int, int]]:
        """
        v2.3 3-view Dual-PR SC-WONM decomposition (applied identically to BOTH FastDenseWONM and LoRA!):
          - View 1: Crisp exact-submodule import (`from pkg.submodule import Symbol`) & signature Q&A
          - View 2: Worked cross-file Task A1 PR implementation (unified eval framing)
          - View 3: Worked cross-file Task A2 PR implementation (disjoint from A1 and unseen Task B)
        """
        eos = tok.eos_token or ""
        views: list[tuple[torch.Tensor, torch.Tensor, int, int]] = []
        for q_txt, a_txt in spec["atomic_views"]:
            p_str = _make_atomic_qa_prompt(tok, q_txt)
            full_str = p_str + a_txt + eos
            p_ids = tok(p_str, add_special_tokens=False).input_ids
            f_ids = tok(full_str, add_special_tokens=False).input_ids
            inp = torch.tensor([f_ids], dtype=torch.long)
            lbl = inp.clone()
            lbl[:, : len(p_ids)] = -100
            views.append((inp, lbl, 0, len(p_ids)))

        for p_key, g_key in (("train_prompt", "train_gold"), ("train2_prompt", "train2_gold")):
            tr_p = _make_repo_code_prompt(tok, spec[p_key])
            tr_full = tr_p + f"```python\n{spec[g_key]}\n```" + eos
            tp_ids = tok(tr_p, add_special_tokens=False).input_ids
            tf_ids = tok(tr_full, add_special_tokens=False).input_ids
            t_inp = torch.tensor([tf_ids], dtype=torch.long)
            t_lbl = t_inp.clone()
            t_lbl[:, : len(tp_ids)] = -100
            views.append((t_inp, t_lbl, 0, len(tp_ids)))
        return views

    @torch.no_grad()
    def batched_generate(mdl, prompts: list[str], max_new_tokens: int = 384, bsz: int = 8) -> list[str]:
        mdl.eval()
        orig_side = tok.padding_side
        tok.padding_side = "left"
        outs: list[str] = []
        for i in range(0, len(prompts), bsz):
            enc = tok(prompts[i : i + bsz], return_tensors="pt", padding=True, truncation=True, max_length=1024).to(device)
            gen = mdl.generate(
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
        raw_outs = batched_generate(model, prompts, max_new_tokens=384, bsz=min(6, len(prompts)))
        details: list[dict[str, Any]] = []
        zero_stale_flags: list[bool] = []
        imp_recalls: list[float] = []
        sym_recalls: list[float] = []
        for spec, raw in zip(specs, raw_outs):
            code = extract_python_code(raw, preserve_leading_indent=False)
            ok, pytest_out = run_repo_pytest(spec["files"], code, spec[pytest_key])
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
                "code_head": code[:220],
                "err_tail": "" if ok else pytest_out[-240:],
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
                    "v2_migration_import_recall_pct": mig_imp_rec,
                    "v2_migration_symbol_recall_pct": mig_sym_rec,
                    "v2_seen_pct": mig_seen_pct,
                    "v2_zero_stale_pct": mig_zero_stale_pct,
                    "sibling_ret_pct": sib_pct,
                    "sibling_import_recall_pct": sib_imp_rec,
                    "sibling_symbol_recall_pct": sib_sym_rec,
                    "v2_migration_reasons": _tally_reasons(mig_unseen_det),
                    "sibling_reasons": _tally_reasons(sib_det),
                    "v2_migration_details": mig_unseen_det,
                    "sibling_details": sib_det,
                }
            )

        # Chat-framed batched HumanEval retention (matches code_skill_v2!)
        he_prompts = [_make_he_prompt(tok, h) for h in he_ds]
        he_preds = batched_generate(model, he_prompts, max_new_tokens=256, bsz=8)
        he_flags = [
            run_humaneval_test(h["prompt"], pred, h["test"], h["entry_point"])
            for h, pred in zip(he_ds, he_preds)
        ]
        he_pct = round(100.0 * sum(he_flags) / max(1, len(he_flags)), 1)
        if base_he_flags is not None:
            known_idx = [i for i, f in enumerate(base_he_flags) if f]
            he_ret = round(100.0 * sum(he_flags[i] for i in known_idx) / max(1, len(known_idx)), 1)
        else:
            he_ret = 100.0

        # MMLU-285 (bare choice letter IDs)
        letter_ids = torch.tensor([tok.encode(c, add_special_tokens=False)[0] for c in ("A", "B", "C", "D")], device=device)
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

        # Exact WikiText PPL + KL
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

    # Base evaluation
    base_v1 = eval_all("v1")
    base_he_flags = base_v1.pop("_he_flags")
    print(
        f"[BASE] v1_unseen={base_v1['v1_unseen_pct']}% | imp_rec={base_v1['cross_file_import_recall_pct']}% | "
        f"v1_seen={base_v1['v1_seen_pct']}% | HE={base_v1['humaneval_pct']}% ({sum(base_he_flags)}/{len(he_ds)}) | "
        f"MMLU={base_v1['mmlu_285_pct']}% | PPL={base_v1['wt_ppl']} | KL={base_v1['wt_kl']} | "
        f"reasons={base_v1['v1_unseen_reasons']}",
        flush=True,
    )

    results: dict[str, Any] = {
        "model": args.model,
        "version": "repo_bench_v2.3_dual_pr_sc_wonm",
        "view_k": args.view_k,
        "wonm_steps": args.wonm_steps,
        "stop_loss": args.stop_loss,
        "lora_steps": args.lora_steps,
        "base": base_v1,
        "runs": [],
    }
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    method_list = [m.strip() for m in args.methods.split(",") if m.strip()]

    for mname in method_list:
        restore_base()
        t0 = time.time()
        train_trace: list[dict[str, Any]] = []

        if mname.startswith("fast_wonm"):
            is_global = "global" in mname
            use_rollback = "norollback" not in mname
            cfg = WONMConfig(
                top_k=args.view_k,
                step_scale=args.wonm_scale,
                max_lr=args.wonm_max_lr,
                per_layer_norm=(not is_global),
                steps_per_example=args.wonm_steps,
                stop_loss=args.stop_loss,
                c_max=1,
                alloc_policy="global" if is_global else "per_layer",
                scale_by_weight_rms=True,
            )
            ctrl = make_repo_scoped_wonm(model, cfg)
            ctrl.calibrate_background([bg_ids[i : i + 2] for i in range(0, bg_ids.shape[0], 2)])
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
                        "phase": "v1",
                        "repo": repo["id"],
                        "n_views": len(views),
                        "slots_claimed": len(ctrl.repo_slots.get(repo["id"], ())),
                        "loss_before": round(lb_m, 4),
                        "loss_after": round(la_m, 4),
                    }
                )
                print(
                    f"  [{mname} v1] {idx_r}/{len(REPOS_V1)} {repo['id']} ({len(views)} views x k={args.view_k}): "
                    f"avg_loss {lb_m:.3f} -> {la_m:.3f} | VRAM={torch.cuda.memory_allocated() / 1e9:.2f}GB",
                    flush=True,
                )
            model.gradient_checkpointing_disable()
            ev_v1 = eval_all("v1", base_he_flags=base_he_flags)
            ev_v1.pop("_he_flags")
            print(
                f"[{mname} Phase1] unseen={ev_v1['v1_unseen_pct']}% | imp_rec={ev_v1['cross_file_import_recall_pct']}% | "
                f"sym_rec={ev_v1['v1_unseen_symbol_recall_pct']}% | seen={ev_v1['v1_seen_pct']}% | "
                f"HE={ev_v1['humaneval_pct']}% (Ret={ev_v1['humaneval_ret_pct']}%) | "
                f"MMLU={ev_v1['mmlu_285_pct']}% | KL={ev_v1['wt_kl']:.5f} | reasons={ev_v1['v1_unseen_reasons']}",
                flush=True,
            )

            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            for idx_m, mig in enumerate(MIGRATIONS_V2, 1):
                n_rolled = ctrl.rollback_repo(mig["id"]) if use_rollback else 0
                views = build_atomic_repo_views(mig)
                lbs, las = [], []
                for inp, lbl, ps, pe in views:
                    info = ctrl.learn_repo_view(f"{mig['id']}_v2", inp, lbl, prompt_start=ps, prompt_end=pe)
                    lbs.append(info["loss_before"])
                    las.append(info["loss_after"])
                lb_m, la_m = sum(lbs) / len(lbs), sum(las) / len(las)
                train_trace.append(
                    {
                        "phase": "v2",
                        "repo": mig["id"],
                        "rolled_back_v1_slots": n_rolled,
                        "n_views": len(views),
                        "loss_before": round(lb_m, 4),
                        "loss_after": round(la_m, 4),
                    }
                )
                print(
                    f"  [{mname} v2] {idx_m}/{len(MIGRATIONS_V2)} {mig['id']} "
                    f"(rollback={n_rolled} v1 slots, {len(views)} views): avg_loss {lb_m:.3f} -> {la_m:.3f}",
                    flush=True,
                )
            model.gradient_checkpointing_disable()
            ev_v2 = eval_all("v2", base_he_flags=base_he_flags)
            ev_v2.pop("_he_flags")
            print(
                f"[{mname} Phase2] v2_mig={ev_v2['v2_migration_pct']}% (imp_rec={ev_v2['v2_migration_import_recall_pct']}%) | "
                f"v2_seen={ev_v2['v2_seen_pct']}% | zero_stale={ev_v2['v2_zero_stale_pct']}% | "
                f"sib_ret={ev_v2['sibling_ret_pct']}% (imp_rec={ev_v2['sibling_import_recall_pct']}%) | "
                f"HE={ev_v2['humaneval_pct']}% | KL={ev_v2['wt_kl']:.5f} | reasons={ev_v2['v2_migration_reasons']}",
                flush=True,
            )
            ctrl.remove_wrappers()
            results["runs"].append(
                {
                    "name": mname,
                    "sec": round(time.time() - t0, 1),
                    "train_trace": train_trace,
                    "phase1_v1": ev_v1,
                    "phase2_v2": ev_v2,
                }
            )
        elif mname.startswith("lora"):
            torch.manual_seed(args.seed)
            torch.cuda.manual_seed_all(args.seed)
            lcfg = LoraConfig(
                r=16,
                lora_alpha=32,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                lora_dropout=0.0,
                bias="none",
                task_type="CAUSAL_LM",
            )
            pm = get_peft_model(model, lcfg)
            pm.enable_input_require_grads()
            pm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            tr_params = [p for p in pm.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(tr_params, lr=args.lora_lr, weight_decay=0.0)
            pm.train()
            for idx_r, repo in enumerate(REPOS_V1, 1):
                views = build_atomic_repo_views(repo)
                l_first, l_last = None, 0.0
                for ep in range(args.lora_steps):
                    opt.zero_grad(set_to_none=True)
                    step_l = 0.0
                    for inp, lbl, _, _ in views:
                        loss = pm(input_ids=inp.to(device), labels=lbl.to(device), use_cache=False).loss / len(views)
                        step_l += float(loss.item())
                        loss.backward()
                    if l_first is None:
                        l_first = step_l
                    l_last = step_l
                    torch.nn.utils.clip_grad_norm_(tr_params, 1.0)
                    opt.step()
                    if ep > 0 and step_l < args.stop_loss:
                        break
                train_trace.append({"phase": "v1", "repo": repo["id"], "n_views": len(views), "loss_before": round(l_first or 0.0, 4), "loss_after": round(l_last, 4)})
                print(f"  [{mname} v1] {idx_r}/{len(REPOS_V1)} {repo['id']} ({len(views)} views): loss {l_first:.3f} -> {l_last:.3f}", flush=True)
            pm.gradient_checkpointing_disable()
            if hasattr(pm, "disable_input_require_grads"):
                pm.disable_input_require_grads()
            model = pm.merge_and_unload()
            if hasattr(model, "disable_input_require_grads"):
                model.disable_input_require_grads()
            ev_v1 = eval_all("v1", base_he_flags=base_he_flags)
            ev_v1.pop("_he_flags")
            print(
                f"[{mname} Phase1] unseen={ev_v1['v1_unseen_pct']}% | imp_rec={ev_v1['cross_file_import_recall_pct']}% | "
                f"sym_rec={ev_v1['v1_unseen_symbol_recall_pct']}% | seen={ev_v1['v1_seen_pct']}% | "
                f"HE={ev_v1['humaneval_pct']}% (Ret={ev_v1['humaneval_ret_pct']}%) | "
                f"MMLU={ev_v1['mmlu_285_pct']}% | KL={ev_v1['wt_kl']:.5f} | reasons={ev_v1['v1_unseen_reasons']}",
                flush=True,
            )

            torch.manual_seed(args.seed + 1)
            torch.cuda.manual_seed_all(args.seed + 1)
            pm2 = get_peft_model(model, lcfg)
            pm2.enable_input_require_grads()
            pm2.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            tr_params2 = [p for p in pm2.parameters() if p.requires_grad]
            opt2 = torch.optim.AdamW(tr_params2, lr=args.lora_lr, weight_decay=0.0)
            pm2.train()
            for idx_m, mig in enumerate(MIGRATIONS_V2, 1):
                views = build_atomic_repo_views(mig)
                l_first, l_last = None, 0.0
                for ep in range(args.lora_steps):
                    opt2.zero_grad(set_to_none=True)
                    step_l = 0.0
                    for inp, lbl, _, _ in views:
                        loss = pm2(input_ids=inp.to(device), labels=lbl.to(device), use_cache=False).loss / len(views)
                        step_l += float(loss.item())
                        loss.backward()
                    if l_first is None:
                        l_first = step_l
                    l_last = step_l
                    torch.nn.utils.clip_grad_norm_(tr_params2, 1.0)
                    opt2.step()
                    if ep > 0 and step_l < args.stop_loss:
                        break
                train_trace.append({"phase": "v2", "repo": mig["id"], "n_views": len(views), "loss_before": round(l_first or 0.0, 4), "loss_after": round(l_last, 4)})
                print(f"  [{mname} v2] {idx_m}/{len(MIGRATIONS_V2)} {mig['id']} ({len(views)} views): loss {l_first:.3f} -> {l_last:.3f}", flush=True)
            pm2.gradient_checkpointing_disable()
            if hasattr(pm2, "disable_input_require_grads"):
                pm2.disable_input_require_grads()
            model = pm2.merge_and_unload()
            if hasattr(model, "disable_input_require_grads"):
                model.disable_input_require_grads()
            ev_v2 = eval_all("v2", base_he_flags=base_he_flags)
            ev_v2.pop("_he_flags")
            print(
                f"[{mname} Phase2] v2_mig={ev_v2['v2_migration_pct']}% (imp_rec={ev_v2['v2_migration_import_recall_pct']}%) | "
                f"v2_seen={ev_v2['v2_seen_pct']}% | zero_stale={ev_v2['v2_zero_stale_pct']}% | "
                f"sib_ret={ev_v2['sibling_ret_pct']}% (imp_rec={ev_v2['sibling_import_recall_pct']}%) | "
                f"HE={ev_v2['humaneval_pct']}% | KL={ev_v2['wt_kl']:.5f} | reasons={ev_v2['v2_migration_reasons']}",
                flush=True,
            )
            del opt, opt2
            gc.collect()
            torch.cuda.empty_cache()
            results["runs"].append(
                {
                    "name": mname,
                    "sec": round(time.time() - t0, 1),
                    "train_trace": train_trace,
                    "phase1_v1": ev_v1,
                    "phase2_v2": ev_v2,
                }
            )
        else:
            raise ValueError(f"Unknown method: {mname}")

        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)

    print(f"=== MULTI-FILE REPO BENCHMARK (v2.3 DUAL-PR SC-WONM) COMPLETE -> {out_path} ===", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="WONM v2.3 Pillar 3 Multi-File Repo Continual Coding Benchmark")
    ap.add_argument("--self-test", action="store_true", help="Verify zero prompt/Task-B leakage & 24/24 isolated pytest suites on CPU")
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--workdir", default=str(Path(__file__).resolve().parent))
    ap.add_argument(
        "--methods",
        default="fast_wonm_perlayer_atomic,fast_wonm_global_atomic,lora_r16_1e-4",
        help="Comma-separated methods to benchmark (append fast_wonm_perlayer_norollback to ablate rollback)",
    )
    ap.add_argument("--view-k", type=int, default=512, help="Write-once slots per atomic view (3 views x 512 = 1536/repo)")
    ap.add_argument("--wonm-steps", type=int, default=14)
    ap.add_argument("--stop-loss", type=float, default=0.02)
    ap.add_argument("--wonm-scale", type=float, default=0.35)
    ap.add_argument("--wonm-max-lr", type=float, default=1.2)
    ap.add_argument("--lora-steps", type=int, default=14)
    ap.add_argument("--lora-lr", type=float, default=1e-4)
    ap.add_argument("--n-humaneval", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.self_test:
        return self_test_benchmark()
    return run_gpu_benchmark(args)


if __name__ == "__main__":
    raise SystemExit(main())
