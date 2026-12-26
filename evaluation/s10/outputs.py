"""S10 Raw_Row, output writer, Manifests and run files (design "Data models", "Writers and Manifests";
R2.12, R3.3, R3.5, R3.8, R5.14, R5.15, R6.18, R7.3, R8.5, R8.6, R10.2, R17.4, R18.1 to R18.6).

* ``build_raw_row`` builds one Raw_Row: the first 88 columns come from the unchanged
  ``evaluation.s9.runner.build_s9_raw_row`` (their order is ``S9_RAW_COLUMNS``, the v4 header,
  R10.2); the S10 columns follow in the order of design "Data models".
* ``OutputWriter`` writes every CSV and PNG through the S10 path guard, atomically, and writes the
  sibling Manifest straight after it (R18.2, R18.3, R18.5). The CSV is renamed into place before
  the Manifest is, so a crash leaves a file without a Manifest and the run incomplete (R18.4).
* ``RunRecord`` owns ``run.json`` (running, complete, incomplete) and ``progress.json``.

Undefined values are ``None`` (or NaN) and are written blank, never as 0 (R17.4; decision T3-D5).
"""
from __future__ import annotations

import dataclasses
import functools
import json
import multiprocessing
import os
import shlex
import sys
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

import pandas as pd

from evaluation.manifest import build_manifest, manifest_path_for
from evaluation.s9.runner import (
    build_s9_raw_row,
    dynamic_rule_for,
    method_code_sha256,
    method_role_for,
    method_version_for,
    resolved_method_id_for,
)
from evaluation.s9.schemas import S9_RAW_COLUMNS, S9_RECOVERY_SOLVER_EVENT_COLUMNS
from evaluation.s9.seed_guard import seed_set_hash
from evaluation.s10 import constants as C
from evaluation.s10.guards import paths as s10_paths

__all__ = [
    "COUNTER_COLUMNS",
    "S10_RAW_APPEND_COLUMNS",
    "RAW_COLUMNS",
    "REFERENCE_STREAM_COLUMNS",
    "SOLVER_EVENT_COLUMNS",
    "MANIFEST_EXTRA_KEYS",
    "METHOD_LABELS",
    "EVIDENCE_LABELS",
    "RUN_STATUSES",
    "SEED_BLOCKS",
    "ManifestContext",
    "OutputWriter",
    "RunRecord",
    "ManifestIncompleteError",
    "RunStateError",
    "build_raw_row",
    "canonical_raw",
    "cancel_pattern",
    "experiment_for",
    "family_id_for",
    "manifest_gaps",
    "reference_stream_row",
    "solver_marker_row",
    "solver_trace_rows",
]

# ---------------------------------------------------------------------------------------
# Columns
# ---------------------------------------------------------------------------------------

#: Counter columns of design "Counter definitions", in table order. ``observer.COUNTER_DEFINITIONS``
#: (task 7) is the single source of their text and units; its keys must equal this tuple.
COUNTER_COLUMNS: tuple[str, ...] = (
    "cx_multi_game_records",
    "cx_multi_game_games_listed",
    "cx_excl_pairs_examined",
    "cx_excl_readded",
    "cx_freeze_pairs_examined",
    "cx_freeze_pairs_kicked_off",
    "cx_roster_changed_after_kickoff",
    "cx_elig_checks",
    "cx_elig_failed",
    "cx_cap_checks",
    "cx_cap_failed",
    "cx_overlap_checks",
    "cx_overlap_failed",
    "cx_dup_checks",
    "cx_dup_failed",
    "cx_arrival_checks",
    "cx_arrival_failed",
    "cx_donor_checks",
    "cx_donor_failed",
    "cx_events_handled",
    "cx_state_pairs_sum",
    "cx_gamma_sel_cancel",
    "cx_gamma_dec_cancel",
    "cx_gamma_sel_arrival",
    "cx_gamma_dec_arrival",
)

#: Columns 89 onward of every Raw_Row (design "Data models").
S10_RAW_APPEND_COLUMNS: tuple[str, ...] = (
    "s10_factor",
    "s10_method_label",
    "seed_block",
    "instrumentation",
    "placement_mode",
    "arrival_mode",
    "cancel_pattern",
    "field_count",
    "game_pitch_set_size",
    "same_pitch_overlap_pairs",
    "eligible_edges_initial",
    "mean_eligible_players_per_game",
    "distance_binding_share",
    "mean_player_nearest_pitch_mi",
    "expected_arrivals",
    "realised_arrivals",
    "realised_cancellations",
    "accepted_cancellations",
    "shock_added_cancellations",
    "stream_builder",
    "stream_substituted",
    "event_stream_sha256",
    "reference_event_stream_sha256",
    "formation_rate_t0",
    "formed_count_t0",
    "rolling_solves_optimal",
    "rolling_solves_feasible",
    "rolling_solves_failed",
    "cell_timeout_s",
    "replication_wall_s",
    *COUNTER_COLUMNS,
    "shadow_status",
)

RAW_COLUMNS: tuple[str, ...] = (*S9_RAW_COLUMNS, *S10_RAW_APPEND_COLUMNS)
assert len(S9_RAW_COLUMNS) == 88 and len(set(RAW_COLUMNS)) == len(RAW_COLUMNS)

REFERENCE_STREAM_COLUMNS: tuple[str, ...] = (
    "run_id",
    "config_id",
    "seed",
    "stream_builder",
    "reference_event_stream_sha256",
    "expected_arrivals",
    "realised_arrivals",
    "realised_cancellations",
    "shock_added_cancellations",
    "descriptors",
    "stream_build_s",
    "reference_wall_s",
)

SOLVER_EVENT_COLUMNS: tuple[str, ...] = tuple(S9_RECOVERY_SOLVER_EVENT_COLUMNS)

#: Keys the S10 Manifest carries in addition to what ``build_manifest`` writes (design "Writers").
MANIFEST_EXTRA_KEYS: tuple[str, ...] = (
    "experiment",
    "config_ids",
    "config_sha256",
    "parent_config_paths",
    "parent_config_sha256",
    "run_id",
    "run_type",
    "amendment_v1_sha256",
    "amendment_v2_sha256",
    "code_git_commit",
    "freeze_record_sha256",
    "seed_list_sha256",
    "method_code_sha256",
    "competitor_method_code_hashes",
    "worker_model",
    "start_method",
    "command_line",
    "hardware",
    "evidence_label",
    "analysis_script_sha256",
    "placement_mode",
    "arrival_mode",
    "source_csv",
    "row_filter",
    "derivation",
)

EVIDENCE_LABELS: frozenset[str] = frozenset(
    {
        "exploratory",
        "exploratory, reliable comparison",
        "descriptive",
        "post hoc",
        "development",
        "reproduction check",
    }
)
RUN_STATUSES: tuple[str, ...] = ("running", "complete", "incomplete")
SEED_BLOCKS: frozenset[str] = frozenset(
    {"final", "extension", "smoke", "pilot", "diagnostic", "repro"}
)
SHADOW_STATUSES: frozenset[str] = frozenset({"identical", "not_published", "not_applicable", "off"})
NOT_APPLICABLE = "not_applicable"
WORKER_MODEL = "fresh_process_per_replication"

METHOD_LABELS: Mapping[str, str] = {
    C.METHOD_B1: "B1",
    C.METHOD_B2: "B2",
    C.METHOD_B3: "B3",
    C.METHOD_B4: "B4",
    C.METHOD_LR: "LR",
    C.METHOD_SG: "SG",
    C.METHOD_LQ: "LQ-Greedy",
    C.METHOD_ROLLING: "Rolling",
    C.METHOD_GLOBAL_CP: "Global-CP",
}

_EXPERIMENT_BY_RUN_TYPE = {
    "smoke": "S10D",
    "pilot": "S10D",
    "diagnostic": "S10D",
    "repro": "S10R",
    "final": "S10F",
    "codecheck": "S10D",  # the A2 stream-timing check: development evidence, no method run
}


def experiment_for(run_type: str) -> str:
    """``S10D`` (smoke, pilot, diagnostic), ``S10R`` (repro) or ``S10F`` (final)."""
    try:
        return _EXPERIMENT_BY_RUN_TYPE[run_type]
    except KeyError:
        raise ValueError(f"unknown run type: {run_type!r}") from None


def family_id_for(config_id: str) -> str:
    return f"S10_FAMILY_{config_id}"


def cancel_pattern(sim_params: Any) -> str:
    """``near_kickoff``, ``correlated`` (rho > 0) or the cancellation-time distribution."""
    if float(getattr(sim_params, "correlation_rho", 0.0)) > 0.0:
        return "correlated"
    return str(sim_params.cancel_time_dist)


def canonical_raw(raw: Optional[Iterable[Sequence[str]]]) -> Optional[tuple[tuple[str, str], ...]]:
    """The assignment of a worker result in ascending order.

    ``S9WorkerResult.raw`` is built from a frozenset and its order follows the process hash seed
    (decision T5-D4). Every place that writes or hashes it uses this order.
    """
    if raw is None:
        return None
    return tuple(sorted((str(p), str(g)) for p, g in raw))


@functools.lru_cache(maxsize=None)
def _method_code_sha256(method: str) -> str:
    return method_code_sha256(method)


# ---------------------------------------------------------------------------------------
# Raw_Row
# ---------------------------------------------------------------------------------------


def _blank_if_none(value: Any) -> Any:
    """``None`` stays ``None`` (written blank). Never turn an undefined value into 0."""
    return value


def build_raw_row(
    result: Any,
    reference: Any,
    *,
    cell: Any,
    method: str,
    seed: int,
    run_id: str,
    run_type: str,
    seed_block: str,
    instrumentation: str,
    replication_wall_s: float,
    counters: Optional[Mapping[str, Any]] = None,
    shadow_status: Optional[str] = None,
    wallclock_utc: Optional[str] = None,
) -> dict[str, Any]:
    """One Raw_Row (design "Data models", R10.2, R18.6).

    ``result`` is the ``S10WorkerResult`` of the Replication and ``reference`` the
    ``ReferenceResult`` of its Cell and seed. ``counters`` holds every column of
    ``COUNTER_COLUMNS`` when ``instrumentation`` is ``on`` and is ``None`` when it is ``off``
    (the columns are then blank). A Replication on an instance without an eligible edge is
    published with its undefined metrics blank (R17.4).
    """
    if instrumentation not in ("on", "off"):
        raise ValueError(f"instrumentation must be 'on' or 'off', got {instrumentation!r}")
    if seed_block not in SEED_BLOCKS:
        raise ValueError(f"unknown seed_block: {seed_block!r}")
    if int(reference.seed) != int(seed) or reference.config_id != cell.config_id:
        raise ValueError(
            "reference result belongs to "
            f"{reference.config_id}/{reference.seed}, not {cell.config_id}/{seed}"
        )
    worker = result.worker
    if worker.error is not None:
        raise ValueError("a failed Replication has no Raw_Row")
    # The assignment is written in ascending order (T5-D4); the 88 v4 columns do not carry it,
    # but the worker copy is made canonical so that no column can ever depend on hash order.
    worker = dataclasses.replace(worker, raw=canonical_raw(worker.raw))

    row = build_s9_raw_row(
        worker,
        experiment=experiment_for(run_type),
        config_id=cell.config_id,
        method=method,
        seed=int(seed),
        run_id=run_id,
        method_role=method_role_for(method, run_type="recovery"),
        family_id=family_id_for(cell.config_id),
        method_version=method_version_for(method),
        method_code_sha256=_method_code_sha256(method),
        resolved_method_id=resolved_method_id_for(method),
        dynamic_rule=dynamic_rule_for(method),
        wallclock_utc=wallclock_utc,
    )

    inst = reference.instance
    stream = reference.stream
    audit = worker.info["recovery_audit"]
    counts = result.solve_counts if method == C.METHOD_ROLLING else None

    if instrumentation == "on":
        if counters is None:
            raise ValueError("instrumentation 'on' needs the Counter values")
        absent = [c for c in COUNTER_COLUMNS if c not in counters]
        if absent:
            raise KeyError(f"Counter values lack {absent}")
        counter_values = {c: counters[c] for c in COUNTER_COLUMNS}
        status = shadow_status or NOT_APPLICABLE
    else:
        counter_values = {c: None for c in COUNTER_COLUMNS}
        status = "off"
    if status not in SHADOW_STATUSES:
        raise ValueError(f"unknown shadow_status: {status!r}")

    row.update(
        {
            "s10_factor": cell.factor,
            "s10_method_label": METHOD_LABELS.get(method, method),
            "seed_block": seed_block,
            "instrumentation": instrumentation,
            "placement_mode": cell.placement_mode,
            "arrival_mode": cell.arrival_mode,
            "cancel_pattern": cancel_pattern(cell.sim_params),
            "field_count": int(inst.field_count),
            "game_pitch_set_size": int(inst.game_pitch_set_size),
            "same_pitch_overlap_pairs": int(inst.same_pitch_overlap_pairs),
            "eligible_edges_initial": int(inst.eligible_edges_initial),
            "mean_eligible_players_per_game": _blank_if_none(inst.mean_eligible_players_per_game),
            "distance_binding_share": _blank_if_none(inst.distance_binding_share),
            "mean_player_nearest_pitch_mi": _blank_if_none(inst.mean_player_nearest_pitch_mi),
            "expected_arrivals": float(stream.expected_arrivals),
            "realised_arrivals": int(stream.realised_arrivals),
            "realised_cancellations": int(stream.realised_cancellations),
            "accepted_cancellations": _blank_if_none(result.accepted_cancellations),
            "shock_added_cancellations": stream.shock_added_cancellations,
            "stream_builder": result.stream_builder,
            "stream_substituted": bool(result.stream_substituted),
            "event_stream_sha256": audit.event_stream_sha256,
            "reference_event_stream_sha256": reference.reference_event_stream_sha256,
            "formation_rate_t0": _blank_if_none(result.formation_rate_t0),
            "formed_count_t0": _blank_if_none(result.formed_count_t0),
            "rolling_solves_optimal": counts["optimal"] if counts else NOT_APPLICABLE,
            "rolling_solves_feasible": counts["feasible"] if counts else NOT_APPLICABLE,
            "rolling_solves_failed": counts["failed"] if counts else NOT_APPLICABLE,
            "cell_timeout_s": float(cell.timeout_s),
            "replication_wall_s": float(replication_wall_s),
            **counter_values,
            "shadow_status": status,
        }
    )
    missing = [c for c in RAW_COLUMNS if c not in row]
    extra = [c for c in row if c not in set(RAW_COLUMNS)]
    if missing or extra:
        raise AssertionError(f"Raw_Row columns differ from the schema: missing={missing} extra={extra}")
    return {c: row[c] for c in RAW_COLUMNS}


def reference_stream_row(reference: Any, *, run_id: str) -> dict[str, Any]:
    """One ``reference_streams.csv`` row for a Cell and seed (R2.7)."""
    inst = dataclasses.asdict(reference.instance)
    return {
        "run_id": run_id,
        "config_id": reference.config_id,
        "seed": int(reference.seed),
        "stream_builder": reference.stream.stream_builder,
        "reference_event_stream_sha256": reference.reference_event_stream_sha256,
        "expected_arrivals": float(reference.stream.expected_arrivals),
        "realised_arrivals": int(reference.stream.realised_arrivals),
        "realised_cancellations": int(reference.stream.realised_cancellations),
        "shock_added_cancellations": reference.stream.shock_added_cancellations,
        "descriptors": json.dumps(inst, sort_keys=True),
        "stream_build_s": float(reference.stream.stream_build_s),
        "reference_wall_s": float(reference.wall_s),
    }


def solver_trace_rows(
    trace: Iterable[Mapping[str, Any]], *, run_id: str, config_id: str, method: str, seed: int
) -> list[dict[str, Any]]:
    """``solver_events.csv`` rows from a worker's solver trace (S9 columns)."""
    rows = []
    for record in trace:
        row = {c: record.get(c) for c in SOLVER_EVENT_COLUMNS}
        row.update({"run_id": run_id, "config_id": config_id, "method": method, "seed": int(seed)})
        rows.append(row)
    return rows


def solver_marker_row(
    *, run_id: str, config_id: str, method: str, seed: int, reason: str
) -> dict[str, Any]:
    """Main-process marker for a traced method that timed out or crashed (no worker memory)."""
    row: dict[str, Any] = {c: None for c in SOLVER_EVENT_COLUMNS}
    row.update(
        {
            "run_id": run_id,
            "config_id": config_id,
            "method": method,
            "seed": int(seed),
            "applied": False,
            "reason": reason,
        }
    )
    return row


# ---------------------------------------------------------------------------------------
# Manifest context
# ---------------------------------------------------------------------------------------


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True)
class ManifestContext:
    """Everything the S10 Manifest records about one run (design "Writers and Manifests")."""

    run_id: str
    run_type: str
    config_ids: tuple[str, ...] = ()
    #: resolved-table SHA-256 per Cell id (the Cell's config hash)
    config_sha256: Mapping[str, str] = field(default_factory=dict)
    parent_config_paths: tuple[str, ...] = ()
    parent_config_sha256: tuple[str, ...] = ()
    amendment_v1_sha256: str = ""
    amendment_v2_sha256: str = ""
    code_git_commit: str = ""
    freeze_record_sha256: str = ""
    #: ``seed_set_hash`` of the Cell's seed list, per Cell id (R2.12)
    seed_list_sha256: Mapping[str, str] = field(default_factory=dict)
    seeds: tuple[int, ...] = ()
    method_code_sha256: Mapping[str, str] = field(default_factory=dict)
    competitor_method_code_hashes: Mapping[str, str] = field(default_factory=dict)
    start_method: str = ""
    analysis_script_sha256: Mapping[str, str] = field(default_factory=dict)
    placement_mode: Mapping[str, str] = field(default_factory=dict)
    arrival_mode: Mapping[str, str] = field(default_factory=dict)
    evidence_label: str = "development"
    region: Optional[str] = "sf_city_land"

    @classmethod
    def from_cells(
        cls,
        cells: Sequence[Any],
        *,
        run_id: str,
        run_type: str,
        evidence_label: str = "development",
        parent_config_paths: Sequence[str] = (),
        parent_config_sha256: Sequence[str] = (),
        start_method: Optional[str] = None,
        **kwargs: Any,
    ) -> "ManifestContext":
        """Fill the per-Cell fields from the resolved Cells of a run."""
        from evaluation.s9.runner import competitor_mechanism_for

        methods = sorted({m for c in cells for m in c.methods})
        all_seeds = sorted({int(s) for c in cells for s in c.seeds})
        return cls(
            run_id=run_id,
            run_type=run_type,
            config_ids=tuple(c.config_id for c in cells),
            config_sha256={c.config_id: c.resolved_table_sha256 for c in cells},
            parent_config_paths=tuple(parent_config_paths),
            parent_config_sha256=tuple(parent_config_sha256),
            seed_list_sha256={c.config_id: seed_set_hash(c.seeds) for c in cells},
            seeds=tuple(all_seeds),
            method_code_sha256={m: _method_code_sha256(m) for m in methods},
            competitor_method_code_hashes={
                m: _method_code_sha256(m) for m in methods if competitor_mechanism_for(m) is not None
            },
            start_method=start_method or multiprocessing.get_start_method(allow_none=True) or "",
            placement_mode={c.config_id: c.placement_mode for c in cells},
            arrival_mode={c.config_id: c.arrival_mode for c in cells},
            evidence_label=evidence_label,
            **kwargs,
        )

    def extra(self) -> dict[str, Any]:
        if self.evidence_label not in EVIDENCE_LABELS:
            raise ValueError(f"unknown Evidence_Label: {self.evidence_label!r}")
        from evaluation.manifest import hardware_info

        return {
            "experiment": experiment_for(self.run_type),
            "config_ids": list(self.config_ids),
            "config_sha256": dict(self.config_sha256),
            "parent_config_paths": list(self.parent_config_paths),
            "parent_config_sha256": list(self.parent_config_sha256),
            "run_id": self.run_id,
            "run_type": self.run_type,
            "amendment_v1_sha256": self.amendment_v1_sha256,
            "amendment_v2_sha256": self.amendment_v2_sha256,
            "code_git_commit": self.code_git_commit,
            "freeze_record_sha256": self.freeze_record_sha256,
            "seed_list_sha256": dict(self.seed_list_sha256),
            "method_code_sha256": dict(self.method_code_sha256),
            "competitor_method_code_hashes": dict(self.competitor_method_code_hashes),
            "worker_model": WORKER_MODEL,
            "start_method": self.start_method,
            "command_line": shlex.join(sys.argv),
            "hardware": hardware_info(),
            "evidence_label": self.evidence_label,
            "analysis_script_sha256": dict(self.analysis_script_sha256),
            "placement_mode": dict(self.placement_mode),
            "arrival_mode": dict(self.arrival_mode),
        }


# ---------------------------------------------------------------------------------------
# Writer
# ---------------------------------------------------------------------------------------


def _csv_text(rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> str:
    # dtype=object keeps integers as integers when another row holds None (blank).
    frame = pd.DataFrame(list(rows), columns=list(columns), dtype=object)
    return frame.to_csv(index=False)


class OutputWriter:
    """Writes CSV and PNG files and their Manifests under one run directory (R18.1 to R18.5)."""

    def __init__(
        self,
        run_dir: str | os.PathLike[str],
        context: ManifestContext,
        *,
        development_root: str | os.PathLike[str] = C.DEVELOPMENT_ROOT,
        results_root: str | os.PathLike[str] = C.RESULTS_ROOT,
        repo_dir: str | os.PathLike[str] = C.REPO_ROOT,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.context = context
        self.development_root = Path(development_root)
        self.results_root = Path(results_root)
        self.repo_dir = Path(repo_dir)
        self.row_counts: dict[str, int] = {}
        self.written: list[Path] = []

    def _target(self, relative: str | os.PathLike[str]) -> Path:
        rel = Path(relative)
        if rel.is_absolute() or ".." in rel.parts:
            raise s10_paths.PathGuardError(f"unsafe run-relative output path: {rel}")
        return self.run_dir / rel

    def _write_manifest(
        self,
        written: Path,
        *,
        sources: Sequence[Any],
        row_filter: str,
        derivation: str,
        extra: Optional[Mapping[str, Any]],
        seeds: Optional[Sequence[int]],
        evidence_label: Optional[str],
        overwrite: bool,
    ) -> Path:
        context = self.context
        if evidence_label is not None:
            context = dataclasses.replace(context, evidence_label=evidence_label)
        payload_extra = context.extra()
        payload_extra["source_csv"] = [str(s) for s in sources]
        payload_extra["row_filter"] = row_filter
        payload_extra["derivation"] = derivation
        if extra:
            payload_extra.update({str(k): v for k, v in extra.items()})
        manifest = build_manifest(
            written,
            config=None,
            seeds=list(seeds) if seeds is not None else list(context.seeds),
            sources=list(sources),
            extra=payload_extra,
            repo_dir=self.repo_dir,
            region=context.region,
        )
        return s10_paths.atomic_write_json(
            manifest_path_for(written),
            manifest,
            overwrite=overwrite,
            development_root=self.development_root,
            results_root=self.results_root,
        )

    def write_csv(
        self,
        relative_path: str | os.PathLike[str],
        rows: Sequence[Mapping[str, Any]],
        columns: Sequence[str],
        *,
        sources: Sequence[Any] = (),
        row_filter: str = "",
        derivation: str = "",
        extra: Optional[Mapping[str, Any]] = None,
        seeds: Optional[Sequence[int]] = None,
        evidence_label: Optional[str] = None,
        overwrite: bool = False,
    ) -> Path:
        """Atomically write a CSV, then its Manifest. The CSV rename comes first (R18.3)."""
        target = self._target(relative_path)
        text = _csv_text(rows, columns)
        written = s10_paths.atomic_write_text(
            target,
            text,
            overwrite=overwrite,
            development_root=self.development_root,
            results_root=self.results_root,
        )
        manifest = self._write_manifest(
            written,
            sources=sources,
            row_filter=row_filter,
            derivation=derivation,
            extra=extra,
            seeds=seeds,
            evidence_label=evidence_label,
            overwrite=overwrite,
        )
        self.row_counts[written.relative_to(self.run_dir).as_posix()] = len(rows)
        self.written.extend([written, manifest])
        return written

    def write_png(
        self,
        relative_path: str | os.PathLike[str],
        data: bytes,
        *,
        sources: Sequence[Any] = (),
        row_filter: str = "",
        derivation: str = "",
        extra: Optional[Mapping[str, Any]] = None,
        seeds: Optional[Sequence[int]] = None,
        evidence_label: Optional[str] = None,
        overwrite: bool = False,
    ) -> Path:
        """Atomically write PNG bytes after the path guard, then the Manifest (R18.3)."""
        target = self._target(relative_path)
        if target.suffix.lower() != ".png":
            raise ValueError(f"write_png needs a .png path, got {target.name}")
        resolved = s10_paths.assert_output_path(
            target, development_root=self.development_root, results_root=self.results_root
        )
        if resolved.exists() and not overwrite:
            raise s10_paths.PathGuardError(f"refusing to overwrite existing S10 output: {resolved}")
        resolved.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(dir=str(resolved.parent), prefix=f".{resolved.name}.", suffix=".tmp")
        temp = Path(temp_name)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(temp, 0o644)
            os.replace(temp, resolved)
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
        manifest = self._write_manifest(
            resolved,
            sources=sources,
            row_filter=row_filter,
            derivation=derivation,
            extra=extra,
            seeds=seeds,
            evidence_label=evidence_label,
            overwrite=overwrite,
        )
        self.written.extend([resolved, manifest])
        return resolved


# ---------------------------------------------------------------------------------------
# Manifest completeness (R18.4, Property 24) and run files
# ---------------------------------------------------------------------------------------


class ManifestIncompleteError(RuntimeError):
    """A CSV or PNG has no Manifest, or a listed file is missing (exit 7)."""

    exit_code = C.EXIT_MANIFEST

    def __init__(self, missing: Sequence[str]) -> None:
        self.missing = tuple(missing)
        super().__init__("run is incomplete; missing Manifests or files: " + ", ".join(self.missing))


class RunStateError(RuntimeError):
    """An invalid run-state transition."""

    exit_code = C.EXIT_GUARD


def manifest_gaps(
    run_dir: str | os.PathLike[str], *, required_files: Sequence[str | os.PathLike[str]] = ()
) -> list[str]:
    """Files that make the run incomplete: a CSV or PNG without its sibling Manifest, a required
    file that is absent, and a file listed in ``run.json`` ``row_counts`` that has gone."""
    root = Path(run_dir)
    missing: list[str] = []
    for required in required_files:
        candidate = Path(required)
        if not candidate.is_absolute():
            candidate = root / candidate
        if not candidate.is_file():
            missing.append(str(required))
    run_json = root / "run.json"
    if run_json.is_file():
        try:
            counts = json.loads(run_json.read_text(encoding="utf-8")).get("row_counts", {})
        except (OSError, json.JSONDecodeError):
            counts = {}
        if isinstance(counts, Mapping):
            missing.extend(str(rel) for rel in counts if not (root / str(rel)).is_file())
    results = [p for pattern in ("*.csv", "*.png") for p in root.rglob(pattern) if p.is_file()]
    for path in sorted(results):
        if not manifest_path_for(path).is_file():
            missing.append(path.relative_to(root).as_posix())
    return list(dict.fromkeys(missing))


class RunRecord:
    """``run.json`` (running, complete, incomplete) and ``progress.json`` of one run (R18.1, R18.4).

    ``progress.json`` holds completed and planned Replications, elapsed time and a projected end
    time, labelled an estimate: it extrapolates the mean measured time per completed Replication
    (operating rule 5; no run time is ever stated that was not measured).
    """

    def __init__(
        self,
        context: ManifestContext,
        *,
        final: bool = False,
        development_root: str | os.PathLike[str] = C.DEVELOPMENT_ROOT,
        results_root: str | os.PathLike[str] = C.RESULTS_ROOT,
        repo_dir: str | os.PathLike[str] = C.REPO_ROOT,
        clock: Callable[[], str] = _utc_now_iso,
        monotonic: Callable[[], float] = time.monotonic,
        extra: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self.context = context
        self.final = final
        self.development_root = Path(development_root)
        self.results_root = Path(results_root)
        self.repo_dir = Path(repo_dir)
        self._clock = clock
        self._monotonic = monotonic
        self.extra = dict(extra or {})
        self.run_dir: Optional[Path] = None
        self.writer: Optional[OutputWriter] = None
        self.status = "pending"
        self.exit_code: Optional[int] = None
        self.started_utc = clock()
        self.ended_utc: Optional[str] = None
        self._t0 = monotonic()
        self.planned = 0
        self.completed = 0

    # -- life cycle ----------------------------------------------------------------
    def create(self) -> Path:
        """Create the run folder (an existing run id is refused) and mark the run running."""
        if self.run_dir is not None:
            raise RunStateError("run folder already created")
        self.run_dir = s10_paths.create_run_dir(
            self.context.run_id,
            final=self.final,
            development_root=self.development_root,
            results_root=self.results_root,
        )
        self.writer = OutputWriter(
            self.run_dir,
            self.context,
            development_root=self.development_root,
            results_root=self.results_root,
            repo_dir=self.repo_dir,
        )
        self.transition("running")
        return self.run_dir

    def _payload(self) -> dict[str, Any]:
        ctx = self.context
        return {
            "run_id": ctx.run_id,
            "run_type": ctx.run_type,
            "experiment": experiment_for(ctx.run_type),
            "config_ids": list(ctx.config_ids),
            "seed_list_sha256": dict(ctx.seed_list_sha256),
            "status": self.status,
            "started_utc": self.started_utc,
            "ended_utc": self.ended_utc,
            "exit_code": self.exit_code,
            "row_counts": dict(sorted(self.writer.row_counts.items())) if self.writer else {},
            "amendment_v1_sha256": ctx.amendment_v1_sha256,
            "amendment_v2_sha256": ctx.amendment_v2_sha256,
            "code_git_commit": ctx.code_git_commit,
            "freeze_record_sha256": ctx.freeze_record_sha256,
            "worker_model": WORKER_MODEL,
            "start_method": ctx.start_method,
            "command_line": shlex.join(sys.argv),
            "evidence_label": ctx.evidence_label,
            **self.extra,
        }

    def transition(self, status: str, *, exit_code: Optional[int] = None) -> Path:
        if status not in RUN_STATUSES:
            raise RunStateError(f"unknown run status: {status!r}")
        if self.run_dir is None:
            raise RunStateError("run folder has not been created")
        if self.status == "complete" and status != "complete":
            raise RunStateError("a complete run is immutable")
        if self.status == "incomplete" and status in ("running", "complete"):
            raise RunStateError("an incomplete run is never resumed or completed; use a new run id")
        self.status = status
        self.exit_code = exit_code
        if status in ("complete", "incomplete"):
            self.ended_utc = self._clock()
        return s10_paths.atomic_write_json(
            self.run_dir / "run.json",
            self._payload(),
            overwrite=True,
            development_root=self.development_root,
            results_root=self.results_root,
        )

    def mark_incomplete(self, exit_code: int) -> Path:
        return self.transition("incomplete", exit_code=exit_code)

    def complete(
        self, *, failure_rows: int = 0, required_files: Sequence[str | os.PathLike[str]] = ()
    ) -> int:
        """Mark the run complete only when every Manifest and required file exists (R18.4).

        Otherwise mark it incomplete with exit 7 and raise. Returns the exit code (0, or 8 when
        the run is complete with failure rows).
        """
        if self.run_dir is None:
            raise RunStateError("run folder has not been created")
        # run.json lists the written files, so write it before the check.
        self.transition("running")
        gaps = manifest_gaps(self.run_dir, required_files=required_files)
        if gaps:
            self.transition("incomplete", exit_code=C.EXIT_MANIFEST)
            raise ManifestIncompleteError(gaps)
        code = C.EXIT_FAILURES if failure_rows else C.EXIT_OK
        self.transition("complete", exit_code=code)
        return code

    # -- progress ------------------------------------------------------------------
    def write_progress(
        self,
        *,
        completed: int,
        planned: int,
        current: Optional[Mapping[str, Any]] = None,
    ) -> Path:
        """Write ``progress.json``. The projected end is an estimate from measured rates."""
        if self.run_dir is None:
            raise RunStateError("run folder has not been created")
        self.completed, self.planned = int(completed), int(planned)
        elapsed = max(0.0, self._monotonic() - self._t0)
        remaining_s: Optional[float] = None
        projected: Optional[str] = None
        if self.completed > 0 and self.planned >= self.completed:
            remaining_s = elapsed / self.completed * (self.planned - self.completed)
            projected = datetime.fromtimestamp(
                datetime.now(timezone.utc).timestamp() + remaining_s, tz=timezone.utc
            ).strftime("%Y-%m-%dT%H:%M:%SZ")
        payload = {
            "run_id": self.context.run_id,
            "completed_replications": self.completed,
            "planned_replications": self.planned,
            "elapsed_s": elapsed,
            "estimated_remaining_s": remaining_s,
            "projected_end_utc": projected,
            "projection_label": "estimate from the mean measured time per completed Replication",
            "updated_utc": self._clock(),
            "current": dict(current) if current else None,
        }
        return s10_paths.atomic_write_json(
            self.run_dir / "progress.json",
            payload,
            overwrite=True,
            development_root=self.development_root,
            results_root=self.results_root,
        )
