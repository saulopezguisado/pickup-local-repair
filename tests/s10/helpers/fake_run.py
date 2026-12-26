"""An S10 run with its roots in a temporary folder (design P8, P3 "Enforcement" item 2).

``fake_study`` builds the pieces a run needs outside the real repository state:

* the two output roots, the V1 file and the V1 lock live under ``tmp_path``;
* the test gate is a stub (the real gate is never run from a test);
* the frozen-parent check, Rolling check and spawn setting of the start-up sequence are
  replaced by no-ops, because the real repository is not under test here (the guards have
  their own tests in ``test_guards.py``);
* the seed guard is the real one unless ``real_seed_guard`` is False, because a fixture Cell
  uses Fixture_Seeds that the real guard refuses (R2.5);
* Replications run in this process (``in_process=True``) unless ``spawn`` is asked for;
* every S9 function that the design forbids (design P3 "Never called by S10") is replaced by a
  function that raises, so a run that calls one fails.

Everything is a context manager, so a Hypothesis test can open one per example.
"""
from __future__ import annotations

import contextlib
import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterator, Optional, Sequence
from unittest import mock

from evaluation.s10 import constants as C
from evaluation.s10 import runner as R
from evaluation.s10.guards import amendments as am
from evaluation.s10.guards import startup as su
from evaluation.s10.guards.test_gate import GateResult
from tests.s10.helpers import amendments as ah
from tests.s10.helpers.fixtures import small_cell

#: S9 functions and classes that S10 never calls (design P3).
S9_NEVER_CALLED: tuple[tuple[str, str], ...] = (
    ("evaluation.s9.runner", "create_run_context"),
    ("evaluation.s9.runner", "run_s9_config"),
    ("evaluation.s9.runner", "S9Runner"),
    ("evaluation.s9.runner", "S9RunContext"),
    ("evaluation.s9.runner", "main"),
    ("evaluation.s9.runner", "enforce_protected_access"),
    ("evaluation.s9.runner", "run_cells"),
    ("evaluation.s9.runner", "run_heuristic_replication"),
    ("evaluation.s9.amendment_guard", "load_v1"),
    ("evaluation.s9.amendment_guard", "require_development_amendment"),
    ("evaluation.s9.amendment_guard", "require_confirmatory_amendment"),
    ("evaluation.s9.amendment_guard", "require_recovery_addendum"),
    ("evaluation.s9.amendment_guard", "require_competitor_development_amendment"),
    ("evaluation.s9.freeze_guard", "write_freeze_record"),
    ("evaluation.s9.freeze_guard", "register_seed_access"),
    ("evaluation.s9.freeze_guard", "assert_clean_for_freeze"),
    ("evaluation.s9.frozen_guard", "write_frozen_digests"),
    ("evaluation.s9.frozen_guard", "verify_frozen_digests"),
    ("evaluation.s9.seed_guard", "validate_exact_seed_list"),
    ("evaluation.s9.seed_guard", "assert_seed_access_allowed"),
    ("evaluation.s9.test_gates", "run_test_gate"),
    ("evaluation.s9.test_gates", "select_gate"),
    ("evaluation.s9.claims", "write_claims_ledger"),
)


class ForbiddenS9Call(AssertionError):
    """S10 called an S9 function that the design forbids."""


def _raiser(name: str) -> Callable[..., Any]:
    def forbidden(*_a: Any, **_k: Any) -> Any:
        raise ForbiddenS9Call(f"S10 called {name}, which the design forbids (P3)")

    return forbidden


def fixture_cells(
    *,
    seeds: Sequence[int] = (3, 4),
    base_methods: Sequence[str] = ("B1", C.METHOD_LR, C.METHOD_SG),
    gamma: bool = True,
) -> tuple:
    """The 60 x 4 baseline Cell and, optionally, the 60 x 4 Gamma_Cell ``S10_GAM100`` (LR and SG)."""
    cells = [dataclasses.replace(small_cell(C.BASELINE_CELL), seeds=tuple(seeds), methods=tuple(base_methods))]
    if gamma:
        cells.append(
            dataclasses.replace(
                small_cell("S10_GAM100"), seeds=tuple(seeds), methods=tuple(C.GAMMA_METHOD_SET)
            )
        )
    return tuple(cells)


def ok_gate(calls: Optional[list] = None) -> Callable[[], GateResult]:
    def gate() -> GateResult:
        if calls is not None:
            calls.append(1)
        return GateResult(0)

    return gate


def snapshot(*roots: Path, ignore: Sequence[str] = ()) -> dict[str, bytes]:
    """Path -> bytes of every file under the roots (for 'nothing was written' checks)."""
    out: dict[str, bytes] = {}
    for root in roots:
        for p in sorted(Path(root).rglob("*")):
            if p.is_file() and p.name not in ignore:
                out[str(p)] = p.read_bytes()
    return out


@contextlib.contextmanager
def fake_study(
    tmp_path: Path,
    *,
    cells: Optional[Sequence] = None,
    real_seed_guard: bool = False,
    write_v1: bool = True,
    v1_data: Optional[dict[str, Any]] = None,
    gate: Optional[Callable[[], GateResult]] = None,
    in_process: bool = True,
    startup: Optional[Callable[..., Any]] = None,
    hooks: Optional[R.Hooks] = None,
    arm_s9_never_call: bool = True,
) -> Iterator[SimpleNamespace]:
    dev, res, spec = tmp_path / "dev", tmp_path / "res", tmp_path / "spec"
    dev.mkdir(parents=True, exist_ok=True)
    res.mkdir(parents=True, exist_ok=True)
    spec.mkdir(parents=True, exist_ok=True)
    if write_v1:
        ah.write_json(spec / am.V1_FILENAME, v1_data if v1_data is not None else ah.valid_v1())
    gate_calls: list[int] = []
    the_gate = gate or ok_gate(gate_calls)
    the_cells = tuple(cells) if cells is not None else fixture_cells()
    settings = R.RunnerSettings(
        repo_root=C.REPO_ROOT,
        spec_dir=spec,
        lock_path=dev / "amendment_v1_lock.json",
        development_root=dev,
        results_root=res,
        gate=the_gate,
        in_process=in_process,
        cells=the_cells,
        startup=startup or su.run_startup,
        hooks=hooks or R.Hooks(),
    )
    with contextlib.ExitStack() as stack:
        p = stack.enter_context
        p(mock.patch.object(su.multiprocessing, "set_start_method", lambda *a, **k: None))
        p(mock.patch.object(su.multiprocessing, "get_start_method", lambda *a, **k: "spawn"))
        p(mock.patch.object(su, "check_rolling", lambda repo_root=None: None))
        p(mock.patch.object(su.frozen_guard, "find_differences", lambda *a, **k: []))
        if not real_seed_guard:
            p(
                mock.patch.object(
                    su.seed_guard,
                    "validate_cell_seed_lists",
                    lambda run_type, seed_lists, final_n_by_cell=None: {
                        k: tuple(v) for k, v in seed_lists.items()
                    },
                )
            )
        if arm_s9_never_call:
            import importlib

            for module_name, attr in S9_NEVER_CALLED:
                module = importlib.import_module(module_name)
                if hasattr(module, attr):
                    p(mock.patch.object(module, attr, _raiser(f"{module_name}.{attr}")))
        yield SimpleNamespace(
            settings=settings,
            dev=dev,
            res=res,
            spec=spec,
            cells=the_cells,
            gate_calls=gate_calls,
            log_path=dev / "development_log.jsonl",
            run_dir=lambda run_id, final=False: (res if final else dev) / "runs" / run_id,
        )


def read_log(study: SimpleNamespace) -> list[dict[str, Any]]:
    if not study.log_path.is_file():
        return []
    return [json.loads(line) for line in study.log_path.read_text(encoding="utf-8").splitlines() if line]
