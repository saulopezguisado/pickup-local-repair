"""S10 runner: CLI, run types, development log and run loop (design "Runner", P7; R2.6, R2.11,
R8.3, R8.4, R9.14, R15.1 to R15.4, R16.8, R16.9, R17.5, R17.6, R18.1, R19.2, R19.3, R20.1, R20.3, R20.5).

Command::

    PYTHONPATH=. .venv/bin/python -m evaluation.s10.runner smoke|pilot|diagnostic|repro|freeze-and-final \\
        --run-id <id> [--instrumentation on|off]

``--instrumentation off`` is accepted only for ``pilot`` (pilot run B of the identity test, R9.14).
``freeze-and-final`` takes no seed argument: its seed lists are Final_Seeds plus the Extension_Seeds
that S10_Amendment_V2 records.

Order of one run (everything before step 5 writes nothing except the development-log entry that
R15.4 requires for a refused development run):

1. argument and run-id checks, load the Cells (for ``final``, V2 first: it holds the timeouts and
   the Extension_Seeds), the pilot's smoke-run check (R15.2);
2. development-log start record (development run types only);
3. ``startup.run_startup``: spawn, Static-Main target, Rolling, frozen guard, V1 chain (and V2),
   seed guard, test gate, freeze checks. A refusal exits with its code before the run folder exists;
4. V1 lock write (the first S10 write after the checks); for ``final`` the freeze record, written
   by the guard before the first final seed is read, then the first-access log line (R2.10, R16.8);
5. ``runs/<run_id>/`` is created (an existing id is refused), ``run.json`` says ``running``;
6. loop Cell, seed, method, serial, one fresh process per Replication (R8.3, R8.4). For each Cell
   and seed the reference worker runs first. The Observer runs in the parent after the worker has
   returned, the Shadow_Pass in a further fresh process (R8.2);
7. every Cell's raw CSV and Manifest are written when the Cell ends. After the last Cell the run-level
   files are written and ``run.json`` is marked ``complete`` only when every planned file and
   Manifest exists (R18.4). A stop marks it ``incomplete`` and keeps every file written.

Exit codes are those of the design table: 0 complete, 8 complete with failure rows, 3 gate, 4 guard,
5 constraint, 6 stream or time-zero, 7 Manifest, 9 git, 10 D38. A finished run is exit 0 or 8 with
status ``complete``; any other exit leaves the run ``incomplete``.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import sys
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from evaluation.manifest import git_commit
from evaluation.s9.paths import validate_run_id
from evaluation.s9.runner import _build_exp_instance, run_one_worker
from evaluation.s10 import constants as C
from evaluation.s10 import observer, shadow
from evaluation.s10.config import BASELINE_PATH, CellSpec, S10ConfigError, load_cells, sha256_file
from evaluation.s10.failures import FAILURE_COLUMNS, FailureLog
from evaluation.s10.guards import amendments as am
from evaluation.s10.guards import freeze as freeze_guard
from evaluation.s10.guards import frozen as frozen_guard
from evaluation.s10.guards import paths as s10_paths
from evaluation.s10.guards import seeds as seed_guard
from evaluation.s10.guards.startup import StartupRefusal, StartupResult, run_startup
from evaluation.s10.guards.test_gate import GateResult, run_gate
from evaluation.s10.outcomes import OutcomeRules, RunStop
from evaluation.s10.outputs import (
    RAW_COLUMNS,
    REFERENCE_STREAM_COLUMNS,
    SOLVER_EVENT_COLUMNS,
    ManifestContext,
    ManifestIncompleteError,
    RunRecord,
    build_raw_row,
    experiment_for,
    reference_stream_row,
)
from evaluation.s10.placement import build_instance
from evaluation.s10.worker import reference_worker, replication_worker, shadow_worker

__all__ = [
    "RUN_TYPE_BY_COMMAND",
    "DEVELOPMENT_RUN_TYPES",
    "DevelopmentLog",
    "Hooks",
    "RunnerSettings",
    "run",
    "main",
]

#: command word -> run type
RUN_TYPE_BY_COMMAND: Mapping[str, str] = {
    "smoke": "smoke",
    "pilot": "pilot",
    "diagnostic": "diagnostic",
    "repro": "repro",
    "freeze-and-final": "final",
}
DEVELOPMENT_RUN_TYPES: tuple[str, ...] = ("smoke", "pilot", "diagnostic", "repro")

#: Evidence_Label of the outputs of each run type (R18.5, R20.3, R19.7).
EVIDENCE_LABEL_BY_RUN_TYPE: Mapping[str, str] = {
    "smoke": "development",
    "pilot": "development",
    "diagnostic": "development",
    "repro": "reproduction check",
    "final": "exploratory",
}
_STOPPED_EXIT = 1  # an unexpected exception after the run folder exists (not a design exit code)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------------------
# Development log (R15.4, Property 28)
# ---------------------------------------------------------------------------------------


class DevelopmentLog:
    """``development_log.jsonl``: append-only, one JSON object per line, never rewritten.

    A development run writes a ``start`` record and an ``end`` record, including a refused or
    stopped run (R15.4). Reading never changes the file.
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        development_root: str | os.PathLike[str] = C.DEVELOPMENT_ROOT,
        results_root: str | os.PathLike[str] = C.RESULTS_ROOT,
    ) -> None:
        self.path = s10_paths.assert_output_path(
            Path(path), development_root=development_root, results_root=results_root
        )

    def append(self, record: Mapping[str, Any]) -> None:
        line = json.dumps(dict(record), sort_keys=True, default=str)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def records(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        out = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                out.append(json.loads(line))
        return out

    def latest_end(self, run_type: str) -> Optional[dict[str, Any]]:
        for record in reversed(self.records()):
            if record.get("event") == "end" and record.get("run_type") == run_type:
                return record
        return None


# ---------------------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------------------


@dataclass
class Hooks:
    """Guard functions the runner calls. The defaults are the real ones; tests replace them."""

    write_freeze_record: Callable[..., Path] = freeze_guard.write_freeze_record
    assert_tree_matches: Callable[..., Any] = freeze_guard.assert_tree_matches_freeze
    append_final_access: Callable[..., Path] = freeze_guard.append_final_access
    frozen_differences: Callable[..., list[str]] = frozen_guard.find_differences


@dataclass
class RunnerSettings:
    """Everything a run needs from outside. The defaults are the real study; a test overrides
    the roots, the gate, ``in_process`` and ``cells``."""

    repo_root: Path = C.REPO_ROOT
    spec_dir: Optional[Path] = None
    lock_path: Optional[Path] = None
    development_root: Path = C.DEVELOPMENT_ROOT
    results_root: Path = C.RESULTS_ROOT
    frozen_commit: str = C.FROZEN_COMMIT
    start_commit: str = C.START_COMMIT
    gate: Callable[[], GateResult] = run_gate
    startup: Callable[..., StartupResult] = run_startup
    #: run Replications in this process (fixtures only; the real study always spawns)
    in_process: bool = False
    #: resolved Cells replacing ``load_cells`` (fixtures only)
    cells: Optional[Sequence[CellSpec]] = None
    hooks: Hooks = field(default_factory=Hooks)
    clock: Callable[[], str] = _utc_now_iso

    def resolved_spec_dir(self) -> Path:
        return Path(self.spec_dir) if self.spec_dir is not None else Path(self.repo_root) / C.SPEC_DIR_REL

    def resolved_lock_path(self) -> Path:
        return Path(self.lock_path) if self.lock_path is not None else Path(self.repo_root) / C.V1_LOCK_REL

    def development_log(self) -> DevelopmentLog:
        return DevelopmentLog(
            Path(self.development_root) / "development_log.jsonl",
            development_root=self.development_root,
            results_root=self.results_root,
        )


class _Refused(Exception):
    """A refusal before the run folder exists."""

    def __init__(self, exit_code: int, message: str) -> None:
        self.exit_code = exit_code
        super().__init__(message)


# ---------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------


def _seed_block(run_type: str, seed: int) -> str:
    if run_type == "final":
        return "final" if seed in range(C.FINAL_SEEDS[0], C.FINAL_SEEDS[-1] + 1) else "extension"
    return run_type


def _parent_configs(run_type: str, repo_root: Path) -> tuple[list[str], list[str]]:
    paths = [BASELINE_PATH]
    if run_type == "repro":
        paths.append(Path(repo_root) / "evaluation" / "configs" / "s9" / "s9_recovery_final.toml")
    names, hashes = [], []
    for p in paths:
        names.append(str(Path(p).relative_to(repo_root)) if Path(p).is_relative_to(repo_root) else str(p))
        hashes.append(sha256_file(Path(p)) if Path(p).is_file() else "")
    return names, hashes


def _run_folder_exists(run_id: str, settings: RunnerSettings) -> bool:
    return any(
        (Path(root) / "runs" / run_id).exists()
        for root in (settings.development_root, settings.results_root)
    )


# ---------------------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------------------


class _Run:
    """State of one run after the start-up checks have passed."""

    def __init__(
        self,
        run_type: str,
        run_id: str,
        instrumentation: str,
        settings: RunnerSettings,
        cells: Sequence[CellSpec],
        startup: StartupResult,
    ) -> None:
        self.run_type = run_type
        self.run_id = run_id
        self.instrumentation = instrumentation
        self.settings = settings
        self.cells = tuple(cells)
        self.startup = startup
        self.experiment = experiment_for(run_type)
        self.log = FailureLog(run_id, run_type)
        self.rules = OutcomeRules(self.log, experiment=self.experiment, stage=run_type)
        self.reference_rows: list[dict[str, Any]] = []
        self.solver_rows: list[dict[str, Any]] = []
        self.completed = 0
        self.planned = sum(len(c.seeds) * len(c.methods) for c in self.cells)
        self.cell_rows: dict[str, list[dict[str, Any]]] = {}
        self.cells_written: set[str] = set()
        self.run_level_written = False
        self.record: Optional[RunRecord] = None

    # -- setup ---------------------------------------------------------------------
    def make_record(self, freeze_record_sha256: str) -> RunRecord:
        s = self.settings
        names, hashes = _parent_configs(self.run_type, Path(s.repo_root))
        try:
            commit = git_commit(s.repo_root)
        except Exception:  # git unreadable: recorded as unknown, the start-up checks already passed
            commit = "unknown"
        context = ManifestContext.from_cells(
            self.cells,
            run_id=self.run_id,
            run_type=self.run_type,
            evidence_label=EVIDENCE_LABEL_BY_RUN_TYPE[self.run_type],
            parent_config_paths=names,
            parent_config_sha256=hashes,
            start_method=multiprocessing.get_start_method(allow_none=True) or "",
            amendment_v1_sha256=self.startup.v1_state.head_sha256,
            amendment_v2_sha256=self.startup.v2_sha256 or "",
            code_git_commit=commit,
            freeze_record_sha256=freeze_record_sha256,
        )
        self.record = RunRecord(
            context,
            final=self.run_type == "final",
            development_root=s.development_root,
            results_root=s.results_root,
            repo_dir=s.repo_root,
            extra={
                "instrumentation": self.instrumentation,
                "amendment_v1_first_sha256": self.startup.v1_state.first_sha256,
            },
        )
        return self.record

    # -- Cell, seed, method loop ---------------------------------------------------
    def execute(self) -> None:
        assert self.record is not None
        self.record.write_progress(completed=0, planned=self.planned)
        for cell in self.cells:
            if self.run_type == "final":
                self.settings.hooks.assert_tree_matches(
                    Path(self.settings.results_root) / freeze_guard.FREEZE_RECORD_FILENAME,
                    repo_root=self.settings.repo_root,
                    spec_dir=self.settings.resolved_spec_dir(),
                )
            self._run_cell(cell)

    def _run_cell(self, cell: CellSpec) -> None:
        rows: list[dict[str, Any]] = []
        self.cell_rows[cell.config_id] = rows
        try:
            for seed in cell.seeds:
                self._run_seed(cell, seed, rows)
                self.record.write_progress(
                    completed=self.completed,
                    planned=self.planned,
                    current={"config_id": cell.config_id, "seed": int(seed)},
                )
        finally:
            # A finished Cell and a Cell cut short by a stop are both written; the run state
            # tells which (R18.4, design P7 "Resumability").
            self._write_cell(cell, rows)

    def _write_cell(self, cell: CellSpec, rows: list[dict[str, Any]]) -> None:
        if cell.config_id in self.cells_written:
            return
        self.cells_written.add(cell.config_id)
        self.record.writer.write_csv(
            f"raw/{cell.config_id}_raw.csv",
            rows,
            RAW_COLUMNS,
            sources=[],
            row_filter=f"config_id == {cell.config_id}",
            derivation="one Raw_Row per published Replication, loop order seed then method",
            seeds=list(cell.seeds),
        )

    def _worker_outcome(self, fn: Callable[..., Any], payload: Mapping[str, Any], cell: CellSpec):
        return run_one_worker(
            fn, payload, timeout_s=cell.timeout_s, in_process=self.settings.in_process
        )

    def _run_seed(self, cell: CellSpec, seed: int, rows: list[dict[str, Any]]) -> None:
        # reference worker first (design P7)
        ref_outcome = self._worker_outcome(reference_worker, {"cell": cell, "seed": seed}, cell)
        if ref_outcome.failure_type is not None:
            self.rules.reference_failure(
                cell.config_id,
                seed,
                cell.methods,
                ref_outcome.description,
                failure_type=ref_outcome.failure_type,
            )
            self.completed += len(cell.methods)
            return
        reference = ref_outcome.result
        self.reference_rows.append(reference_stream_row(reference, run_id=self.run_id))

        exp_inst = None
        for method in cell.methods:
            payload = {"cell": cell, "seed": seed, "method": method, "config_id": cell.config_id}
            t0 = time.perf_counter()
            outcome = self._worker_outcome(replication_worker, payload, cell)
            wall = time.perf_counter() - t0
            self.completed += 1
            decision = self.rules.apply(
                outcome,
                config_id=cell.config_id,
                method=method,
                seed=seed,
                run_id=self.run_id,
                reference_hash=reference.reference_event_stream_sha256,
            )
            self.solver_rows.extend(decision.solver_rows)
            if not decision.published:
                continue
            result = decision.result
            counters: Optional[dict[str, Any]] = None
            shadow_status: Optional[str] = None
            if self.instrumentation == "on":
                if exp_inst is None:  # the parent's copy of the Cell's instance, outside any timed region
                    exp_inst = _build_exp_instance(build_instance(cell, seed), cell.config)
                counters, shadow_status = self._observe(cell, seed, method, result, exp_inst)
            rows.append(
                build_raw_row(
                    result,
                    reference,
                    cell=cell,
                    method=method,
                    seed=seed,
                    run_id=self.run_id,
                    run_type=self.run_type,
                    seed_block=_seed_block(self.run_type, seed),
                    instrumentation=self.instrumentation,
                    replication_wall_s=wall,
                    counters=counters,
                    shadow_status=shadow_status,
                )
            )

    def _observe(self, cell, seed, method, result, exp_inst) -> tuple[dict[str, Any], str]:
        """Observer (parent process, after the worker returned) and the Shadow_Pass (R8.2, R9.1)."""
        worker = result.worker
        audit = worker.info["recovery_audit"]
        counters = observer.count(
            observer.sim_instance(exp_inst, result.sim_run), exp_inst, result.sim_run, audit
        )
        self.rules.check_counters(
            counters,
            config_id=cell.config_id,
            method=method,
            seed=seed,
            violations=worker.violations,
        )
        if not shadow.shadow_applies(cell, method):
            return counters, "not_applicable"
        payload = {"cell": cell, "seed": seed, "method": method, "config_id": cell.config_id}
        shadow_outcome = self._worker_outcome(shadow_worker, payload, cell)
        if shadow_outcome.failure_type is not None:
            kind = "shadow_timeout" if shadow_outcome.failure_type == "timeout" else "shadow_error"
            self.rules.shadow_failure(
                config_id=cell.config_id,
                method=method,
                seed=seed,
                failure_type=kind,
                description=shadow_outcome.description,
            )
            return observer.with_gamma_counters(counters, shadow.gamma_not_published()), "not_published"
        verdict = shadow.shadow_outcome(result.sim_run, shadow_outcome.result)
        if not verdict.identical:
            self.rules.shadow_failure(
                config_id=cell.config_id,
                method=method,
                seed=seed,
                failure_type="shadow_mismatch",
                description="; ".join(verdict.differences),
            )
        return observer.with_gamma_counters(counters, verdict.counters), verdict.shadow_status

    # -- run-level files -----------------------------------------------------------
    def write_run_level_files(self) -> list[str]:
        """failures.csv, reference_streams.csv and solver_events.csv, once. Returns their names."""
        names = ["failures.csv", "reference_streams.csv", "solver_events.csv"]
        if self.run_level_written:
            return names
        self.run_level_written = True
        w = self.record.writer
        w.write_csv(
            "failures.csv",
            self.log.rows,
            FAILURE_COLUMNS,
            derivation="every failure row of the run, including solver_failed and Shadow_Pass rows",
        )
        w.write_csv(
            "reference_streams.csv",
            self.reference_rows,
            REFERENCE_STREAM_COLUMNS,
            derivation="one row per Cell and seed from the reference worker",
        )
        w.write_csv(
            "solver_events.csv",
            self.solver_rows,
            SOLVER_EVENT_COLUMNS,
            derivation="solver trace of the traced methods and timeout or error markers",
        )
        return names

    def required_files(self) -> list[str]:
        return [f"raw/{c.config_id}_raw.csv" for c in self.cells] + [
            "failures.csv",
            "reference_streams.csv",
            "solver_events.csv",
        ]


def _log_start(settings: RunnerSettings, run_type: str, run_id: str, instrumentation: str, cells) -> None:
    if run_type not in DEVELOPMENT_RUN_TYPES:
        return
    settings.development_log().append(
        {
            "event": "start",
            "utc": settings.clock(),
            "run_id": run_id,
            "run_type": run_type,
            "instrumentation": instrumentation,
            "config_sha256": {c.config_id: c.resolved_table_sha256 for c in cells},
            "seed_list_sha256": {c.config_id: seed_guard.seed_list_hash(c.seeds) for c in cells},
            "seeds": sorted({int(s) for c in cells for s in c.seeds}),
        }
    )


def _log_end(
    settings: RunnerSettings,
    run_type: str,
    run_id: str,
    *,
    outcome: str,
    exit_code: int,
    status: str,
    failure_rows: int = 0,
    detail: str = "",
    v1_sha256: str = "",
) -> None:
    if run_type not in DEVELOPMENT_RUN_TYPES:
        return
    settings.development_log().append(
        {
            "event": "end",
            "utc": settings.clock(),
            "run_id": run_id,
            "run_type": run_type,
            "outcome": outcome,  # complete | refused | stopped
            "status": status,  # complete | incomplete | not_created
            "exit_code": int(exit_code),
            "failure_rows": int(failure_rows),
            "detail": detail[:2000],
            "amendment_v1_sha256": v1_sha256,
        }
    )


def _smoke_is_clean(settings: RunnerSettings) -> Optional[str]:
    """R15.2: the latest smoke run must be complete with no failure row. Returns a reason when not."""
    last = settings.development_log().latest_end("smoke")
    if last is None:
        return "no smoke run has been run (R15.2)"
    if last.get("status") != "complete" or int(last.get("failure_rows", 1)) != 0 or int(last.get("exit_code", 1)) != 0:
        return (
            f"the latest smoke run {last.get('run_id')!r} is not clean "
            f"(status {last.get('status')}, exit {last.get('exit_code')}, "
            f"failure rows {last.get('failure_rows')}) (R15.2, R15.7)"
        )
    return None


def run(
    run_type: str,
    run_id: str,
    *,
    instrumentation: str = "on",
    settings: Optional[RunnerSettings] = None,
) -> int:
    """Run one S10 run and return its exit code."""
    s = settings or RunnerSettings()
    if run_type not in seed_guard.RUN_TYPES:
        print(f"REFUSED: unknown run type {run_type!r}", file=sys.stderr)
        return C.EXIT_GUARD

    # 1. arguments, run id, Cells -------------------------------------------------
    cells: Sequence[CellSpec] = ()
    v2: Optional[dict[str, Any]] = None
    try:
        if instrumentation not in ("on", "off"):
            raise _Refused(C.EXIT_GUARD, f"--instrumentation must be on or off, got {instrumentation!r}")
        if instrumentation == "off" and run_type != "pilot":
            raise _Refused(C.EXIT_GUARD, "--instrumentation off is accepted only for the pilot run (R9.14)")
        try:
            validate_run_id(run_id)
        except ValueError as exc:
            raise _Refused(C.EXIT_GUARD, f"invalid run id: {exc}") from exc
        if _run_folder_exists(run_id, s):
            raise _Refused(C.EXIT_GUARD, f"run id {run_id!r} already exists; a restart uses a new run id (R17.6)")
        try:
            if s.cells is not None:
                cells = tuple(s.cells)
            else:
                if run_type == "final":
                    v2, _ = am.load_v2(s.resolved_spec_dir())
                cells = load_cells(run_type, v2=v2, development_root=Path(s.development_root))
        except (S10ConfigError, am.AmendmentError, OSError, ValueError) as exc:
            raise _Refused(C.EXIT_GUARD, f"cannot resolve the Cells: {exc}") from exc
        if run_type == "pilot":
            reason = _smoke_is_clean(s)
            if reason is not None:
                raise _Refused(C.EXIT_GUARD, f"the pilot refuses to start: {reason}")
    except _Refused as refusal:
        print(f"REFUSED: {refusal}", file=sys.stderr)
        if cells:
            _log_start(s, run_type, run_id, instrumentation, cells)
        _log_end(
            s, run_type, run_id, outcome="refused", exit_code=refusal.exit_code, status="not_created",
            detail=str(refusal),
        )
        return refusal.exit_code

    # 2. development log start ---------------------------------------------------
    _log_start(s, run_type, run_id, instrumentation, cells)

    # 3. start-up checks (no write) ----------------------------------------------
    seed_lists = {c.config_id: list(c.seeds) for c in cells}
    try:
        startup = s.startup(
            run_type,
            seed_lists,
            repo_root=s.repo_root,
            spec_dir=s.resolved_spec_dir(),
            lock_path=s.resolved_lock_path(),
            development_root=s.development_root,
            results_root=s.results_root,
            frozen_commit=s.frozen_commit,
            start_commit=s.start_commit,
            gate=s.gate,
            first_final_launch=run_type == "final",
        )
    except StartupRefusal as refusal:
        print(f"REFUSED (exit {refusal.exit_code}): {refusal}", file=sys.stderr)
        _log_end(
            s, run_type, run_id, outcome="refused", exit_code=refusal.exit_code, status="not_created",
            detail=str(refusal),
        )
        return refusal.exit_code

    v1_sha = startup.v1_state.head_sha256
    state = _Run(run_type, run_id, instrumentation, s, cells, startup)
    try:
        # 4. first writes -----------------------------------------------------------
        if startup.needs_lock_write:
            am.write_v1_lock(
                startup.v1_state,
                s.resolved_lock_path(),
                development_root=s.development_root,
                results_root=s.results_root,
            )
        freeze_sha = ""
        if run_type == "final":
            record_file = Path(s.results_root) / freeze_guard.FREEZE_RECORD_FILENAME
            if startup.needs_freeze_record:
                s.hooks.write_freeze_record(
                    repo_root=s.repo_root,
                    spec_dir=s.resolved_spec_dir(),
                    lock_path=s.resolved_lock_path(),
                    development_root=s.development_root,
                    results_root=s.results_root,
                    frozen_commit=s.frozen_commit,
                    start_commit=s.start_commit,
                )
            freeze_sha = am.sha256_path(record_file)
            s.hooks.append_final_access(
                run_id,
                startup.seed_list_sha256,
                results_root=s.results_root,
                development_root=s.development_root,
            )
        record = state.make_record(freeze_sha)
        record.create()
    except (freeze_guard.FreezeGuardError, am.AmendmentError, s10_paths.PathGuardError) as exc:
        print(f"REFUSED (exit {C.EXIT_GUARD}): {exc}", file=sys.stderr)
        _log_end(s, run_type, run_id, outcome="refused", exit_code=C.EXIT_GUARD, status="not_created",
                 detail=str(exc), v1_sha256=v1_sha)
        return C.EXIT_GUARD
    except frozen_guard.GitUnavailableError as exc:
        print(f"REFUSED (exit {C.EXIT_GIT}): git unavailable: {exc}", file=sys.stderr)
        _log_end(s, run_type, run_id, outcome="refused", exit_code=C.EXIT_GIT, status="not_created",
                 detail=str(exc), v1_sha256=v1_sha)
        return C.EXIT_GIT

    # 5. the run ------------------------------------------------------------------
    stop_detail = ""
    try:
        state.execute()
        state.write_run_level_files()
        code = _finish(state)
    except RunStop as stop:
        stop_detail = str(stop)
        code = stop.exit_code
        _stop(state, code, stop_detail, {"failure_type": stop.failure_type, "config_id": stop.config_id,
                                         "method": stop.method, "seed": stop.seed})
    except freeze_guard.FreezeGuardError as exc:
        stop_detail = str(exc)
        code = C.EXIT_GUARD
        _stop(state, code, stop_detail, {"failure_type": "freeze_check"})
    except ManifestIncompleteError as exc:
        stop_detail = str(exc)
        code = C.EXIT_MANIFEST
        # RunRecord.complete() already marked the run incomplete with exit 7
    except BaseException as exc:  # unexpected: keep every file, mark incomplete, then re-raise
        stop_detail = f"{type(exc).__name__}: {exc}"
        _stop(state, _STOPPED_EXIT, stop_detail + "\n" + traceback.format_exc(), {"failure_type": "unexpected"})
        _log_end(s, run_type, run_id, outcome="stopped", exit_code=_STOPPED_EXIT, status="incomplete",
                 failure_rows=state.log.row_count, detail=stop_detail, v1_sha256=v1_sha)
        raise

    finished = code in (C.EXIT_OK, C.EXIT_FAILURES) and record.status == "complete"
    if not finished and record.status != "incomplete":
        record.mark_incomplete(code)
    _log_end(
        s,
        run_type,
        run_id,
        outcome="complete" if finished else "stopped",
        exit_code=code,
        status=record.status,
        failure_rows=state.log.row_count,
        detail=stop_detail,
        v1_sha256=v1_sha,
    )
    print(f"run {run_id}: status {record.status}, exit {code}, failure rows {state.log.row_count}")
    return code


def _stop(state: _Run, code: int, detail: str, info: Mapping[str, Any]) -> None:
    """A stop after the run folder exists: keep the evidence, mark the run incomplete (design
    "Error handling")."""
    record = state.record
    try:
        state.write_run_level_files()
    except Exception:  # the stop itself must always be recorded
        traceback.print_exc()
    record.extra["stop"] = {**dict(info), "exit_code": int(code), "detail": detail[:4000]}
    if record.status not in ("incomplete", "complete"):
        record.mark_incomplete(code)
    print(f"STOPPED (exit {code}): {detail}", file=sys.stderr)


def _finish(state: _Run) -> int:
    """After the last Cell: post-run checks for ``final`` (R19.2, R19.3), then mark complete."""
    s, record = state.settings, state.record
    if state.run_type == "final":
        try:
            differences = s.hooks.frozen_differences(s.repo_root, s.frozen_commit, s.start_commit)
        except frozen_guard.GitUnavailableError as exc:
            record.extra["post_run_checks"] = {"frozen_digests_ok": None, "error": str(exc)}
            record.mark_incomplete(C.EXIT_GIT)
            return C.EXIT_GIT
        record.extra["post_run_checks"] = {"frozen_digests_ok": not differences, "differences": list(differences)}
        if differences:
            record.mark_incomplete(C.EXIT_GUARD)
            return C.EXIT_GUARD
        gate = s.gate()
        record.extra["post_run_checks"]["gate_ok"] = bool(gate.ok)
        if not gate.ok:
            record.extra["post_run_checks"]["gate_message"] = gate.message
            record.mark_incomplete(C.EXIT_TEST_GATE)
            return C.EXIT_TEST_GATE
    return record.complete(failure_rows=state.log.row_count, required_files=state.required_files())


# ---------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m evaluation.s10.runner", description="S10 runner")
    parser.add_argument("command", choices=sorted(RUN_TYPE_BY_COMMAND))
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--instrumentation", choices=("on", "off"), default="on")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(list(sys.argv[1:] if argv is None else argv))
    return run(
        RUN_TYPE_BY_COMMAND[args.command],
        args.run_id,
        instrumentation=args.instrumentation,
    )


if __name__ == "__main__":
    sys.exit(main())
