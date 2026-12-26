"""Shared loading, run-id and completeness checks for the S10 analysis (design P6).

The analysis reads only the per-Cell raw files, ``failures.csv`` and ``reference_streams.csv`` of one
run folder. It refuses a second run id (R17.7), a run that is not a complete final run (R15.6,
R17.7, R20.7) and a table with a planned Replication that has neither a Raw_Row nor a failure row
(R19.1). Nothing is imputed.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

import pandas as pd

from evaluation.s10 import constants as C

__all__ = [
    "AnalysisError",
    "IncompleteRunError",
    "MixedRunError",
    "Plan",
    "RunData",
    "RunTypeError",
    "ScriptHashError",
    "check_completeness",
    "excluded_failures",
    "load_run",
    "methods_for_cell",
    "split_seed_blocks",
    "truthy",
]

#: ``seed`` ranges of Final_Seeds and of the V2 Extension_Seeds (operating rule 7).
EXTENSION_RANGE = C.EXTENSION_SEED_RANGE


class AnalysisError(RuntimeError):
    """The analysis refuses to produce tables (exit 6)."""

    exit_code = C.EXIT_ANALYSIS


class MixedRunError(AnalysisError):
    """Rows of more than one run id reached one analysis (R17.7)."""


class RunTypeError(AnalysisError):
    """A development, repro, diagnostic or incomplete run was given to a final analysis (R15.6)."""


class IncompleteRunError(AnalysisError):
    """A planned Replication has neither a Raw_Row nor a failure row (R19.1)."""


class ScriptHashError(AnalysisError):
    """An analysis script differs from the hash recorded in V2 (R16.11)."""


def methods_for_cell(cell_id: str) -> tuple[str, ...]:
    """The methods planned in a Cell: eight in 18 Cells, LR and SG in the three Gamma_Cells."""
    return C.GAMMA_METHOD_SET if cell_id in C.GAMMA_CELLS else C.S10_METHOD_SET


@dataclass(frozen=True)
class Plan:
    """Which Cells, methods and seeds the analysis expects.

    ``final()`` is the study plan. Tests pass smaller plans (for example 30 seeds, whose gate is
    25 of 30 in the S9 helper).
    """

    cells: tuple[str, ...] = C.CELL_IDS
    planned_seeds: tuple[int, ...] = C.FINAL_SEEDS
    baseline: str = C.BASELINE_CELL
    methods_by_cell: Optional[Mapping[str, tuple[str, ...]]] = None
    lr: str = C.METHOD_LR

    @classmethod
    def final(cls) -> "Plan":
        return cls()

    def methods(self, cell_id: str) -> tuple[str, ...]:
        if self.methods_by_cell is not None:
            return tuple(self.methods_by_cell[cell_id])
        return methods_for_cell(cell_id)

    @property
    def n_planned(self) -> int:
        return len(self.planned_seeds)


def truthy(value: Any) -> bool:
    """CSV booleans: ``True``, ``true``, ``1``. Blank and NaN are False."""
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, float) and math.isnan(value):
        return False
    return str(value).strip().lower() in {"true", "1", "yes"}


@dataclass
class RunData:
    """One run folder as the analysis reads it."""

    run_dir: Path
    run_id: str
    run_type: str
    run_json: Mapping[str, Any]
    raw: pd.DataFrame
    failures: pd.DataFrame
    reference: pd.DataFrame
    raw_files: tuple[Path, ...] = ()
    cells: tuple[str, ...] = C.CELL_IDS
    extra: dict[str, Any] = field(default_factory=dict)


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False)


def _run_ids(frame: pd.DataFrame) -> set[str]:
    if frame is None or frame.empty or "run_id" not in frame.columns:
        return set()
    return {str(v) for v in frame["run_id"].dropna().unique()}


def load_run(
    run_dir: str | Path,
    *,
    allowed_run_types: Sequence[str] = ("final",),
    require_complete: bool = True,
    strict_header: bool = True,
) -> RunData:
    """Read one run folder and refuse it unless it is a single, allowed, complete run.

    ``strict_header`` requires every raw file to have exactly the Raw_Row columns of the design
    (the first 88 of S9 then the S10 columns), in order.
    """
    root = Path(run_dir)
    run_json_path = root / "run.json"
    if not run_json_path.is_file():
        raise AnalysisError(f"{root} has no run.json")
    run_json = json.loads(run_json_path.read_text(encoding="utf-8"))
    run_id = str(run_json.get("run_id", ""))
    run_type = str(run_json.get("run_type", ""))
    if run_type not in allowed_run_types:
        raise RunTypeError(
            f"run {run_id!r} has run type {run_type!r}; this analysis accepts {tuple(allowed_run_types)} "
            "(development, repro and diagnostic runs never feed final tables, R15.6, R20.7)"
        )
    if require_complete and run_json.get("status") != "complete":
        raise RunTypeError(f"run {run_id!r} has status {run_json.get('status')!r}, not 'complete'")

    raw_files = tuple(sorted((root / "raw").glob("*_raw.csv")))
    frames = []
    for path in raw_files:
        frame = _read_csv(path)
        if strict_header:
            from evaluation.s10.outputs import RAW_COLUMNS

            if tuple(frame.columns) != tuple(RAW_COLUMNS):
                raise AnalysisError(f"{path.name}: header differs from the S10 Raw_Row columns")
        stem = path.name[: -len("_raw.csv")]
        bad = sorted({str(v) for v in frame["config_id"].unique()} - {stem})
        if bad:
            raise AnalysisError(f"{path.name}: rows for other Cells {bad}")
        frames.append(frame)
    raw = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["config_id", "method", "seed"])

    failures_path = root / "failures.csv"
    if not failures_path.is_file():
        raise AnalysisError(f"{root} has no failures.csv")
    failures = _read_csv(failures_path)
    reference_path = root / "reference_streams.csv"
    reference = _read_csv(reference_path) if reference_path.is_file() else pd.DataFrame()

    ids = _run_ids(raw) | _run_ids(failures) | _run_ids(reference)
    if ids - {run_id}:
        raise MixedRunError(
            f"input rows carry run ids {sorted(ids)}; the folder is run {run_id!r}. "
            "One analysis never combines run ids (R17.7)"
        )
    cells = tuple(str(c) for c in run_json.get("config_ids") or C.CELL_IDS)
    return RunData(
        run_dir=root,
        run_id=run_id,
        run_type=run_type,
        run_json=run_json,
        raw=raw,
        failures=failures,
        reference=reference,
        raw_files=raw_files,
        cells=cells,
    )


def assert_single_run(frames: Iterable[pd.DataFrame], expected: Optional[str] = None) -> str:
    """Refuse when the frames hold more than one run id (Property 23). Returns the run id."""
    ids: set[str] = set()
    for frame in frames:
        ids |= _run_ids(frame)
    if expected is not None:
        ids |= {expected}
    if len(ids) > 1:
        raise MixedRunError(f"rows of {len(ids)} run ids {sorted(ids)} in one analysis (R17.7)")
    return next(iter(ids), "")


def split_seed_blocks(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a final-run raw table into Final_Seeds (1700 to 1899) and Extension_Seeds rows.

    A seed in neither range is refused: no other seed may be in a final run (R2.3, R2.4).
    """
    if raw.empty:
        return raw.copy(), raw.copy()
    seeds = pd.to_numeric(raw["seed"], errors="raise").astype(int)
    final_set = set(C.FINAL_SEEDS)
    lo, hi = EXTENSION_RANGE
    is_final = seeds.isin(final_set)
    is_ext = (seeds >= lo) & (seeds <= hi)
    stray = sorted(set(seeds[~(is_final | is_ext)].tolist()))
    if stray:
        raise AnalysisError(f"seeds outside the final and extension ranges: {stray[:10]}")
    return raw[is_final].copy(), raw[is_ext].copy()


def excluded_failures(failures: pd.DataFrame) -> pd.DataFrame:
    """Failure rows that remove a Replication from the aggregates (R17.1, R17.9, I3).

    Shadow_Pass failures keep the timed Raw_Row in the aggregates and are not listed here. When the
    column is absent (an S9-style file) every row counts.
    """
    if failures is None or failures.empty:
        return pd.DataFrame(columns=["config_id", "method", "seed", "failure_type"])
    if "excluded_from_aggregates" not in failures.columns:
        return failures.copy()
    mask = failures["excluded_from_aggregates"].map(truthy)
    return failures[mask].copy()


def check_completeness(
    raw_final: pd.DataFrame,
    failures: pd.DataFrame,
    plan: Plan,
) -> dict[str, int]:
    """Every planned Cell, method and seed has one Raw_Row or a failure row (R19.1).

    Also refuses a method that no Cell plans, and returns the number of planned Replications.
    Raises ``IncompleteRunError`` listing the first missing keys and the total.
    """
    have: set[tuple[str, str, int]] = set()
    if not raw_final.empty:
        for cfg, method, seed in zip(raw_final["config_id"], raw_final["method"], raw_final["seed"]):
            have.add((str(cfg), str(method), int(seed)))
    fail = excluded_failures(failures)
    covered: set[tuple[str, str, int]] = set()
    if not fail.empty:
        for cfg, method, seed in zip(fail["config_id"], fail["method"], fail["seed"]):
            if pd.isna(seed):
                continue
            covered.add((str(cfg), str(method), int(seed)))

    planned_keys = {
        (cell, method, int(seed))
        for cell in plan.cells
        for method in plan.methods(cell)
        for seed in plan.planned_seeds
    }
    seed_set = set(int(s) for s in plan.planned_seeds)
    unexpected = sorted(
        {(c, m) for (c, m, s) in have if s in seed_set and (c, m, s) not in planned_keys}
    )
    if unexpected:
        raise AnalysisError(f"Raw_Rows for methods the Cell does not plan: {unexpected[:5]}")
    missing = sorted(planned_keys - have - covered)
    if missing:
        raise IncompleteRunError(
            f"{len(missing)} planned Replications have neither a Raw_Row nor a failure row; "
            f"first: {missing[:5]}"
        )
    return {
        "planned": len(planned_keys),
        "raw": len(have & planned_keys),
        "failure_only": len((covered - have) & planned_keys),
    }
