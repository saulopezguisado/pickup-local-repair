"""Exact-cell accounting, D18 keep rule, and derived B5 gap analysis.

The analysis is intentionally anchored on the *configured* seed frame, not on
available B5 rows.  One timed :class:`~evaluation.s9.runner.B5SolveRecord` per
configured seed produces the B5 raw row, solve-time status event, failure
evidence, and exact reference; this module never calls B5 and never reuses the
v3 exact orchestration.  Raw ``formation_gap``/``quality_gap`` cells are
required to stay blank, and all reported gaps are re-derived from the
Evaluator-recomputed ``formed_count`` and ``quality`` levels.

Outputs (development ``s9d_`` prefix or confirmatory ``s9c_`` prefix):

* ``*_exact_cell_status.csv``
* ``*_exact_dropped_sizes.csv``
* ``*_exact_status_events.csv``
* ``*_exact_runtime.csv``
* ``*_exact_gap_summary.csv``
* ``*_exact_b5_reference_identity.csv``

The module is import-safe: it performs no file writes until a caller invokes
:func:`write_exact_analysis`, :func:`run_exact_analysis`, or the CLI.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from evaluation.s9 import paths as s9_paths
from evaluation.s9.runner import (
    D18_MIN_DENOMINATOR,
    D18_MIN_FRACTION,
    D18_MIN_NUMERATOR,
    d18_min_required,
    write_s9_csv,
)
from evaluation.s9.schemas import (
    S9_B5_REFERENCE_IDENTITY_COLUMNS,
    S9_EXACT_CELL_STATUS_COLUMNS,
    S9_EXACT_DROPPED_SIZE_COLUMNS,
    S9_EXACT_GAP_COLUMNS,
    S9_EXACT_GAP_SUMMARY_COLUMNS,
    S9_EXACT_RUNTIME_COLUMNS,
    S9_EXACT_STATUS_EVENT_COLUMNS,
    S9_EXACT_UNDEFINED_FLAGS,
    is_exact_config_id,
)

__all__ = [
    # Errors / constants
    "ExactAnalysisError",
    "D18_MIN_FRACTION",
    "D18_MIN_NUMERATOR",
    "D18_MIN_DENOMINATOR",
    "D18_KEEP_FRACTION",
    "d18_min_required",
    "EXACT_METHOD",
    "EXACT_LABEL",
    "OPTIMAL_STATUS",
    "FAILED_SOLVER_STATUSES",
    "FAILED_EVENT_TYPES",
    "QUANTILE_METHOD",
    "QUANTILE_METHOD_NAME",
    "DEVELOPMENT_NO_KEEP_RULE",
    "DROPPED_BY_D18",
    "KEPT_CELL",
    "FORMATION_CONDITION",
    "QUALITY_CONDITION",
    "B5_REFERENCE_FORMULA",
    "EXACT_OUTPUT_SUFFIXES",
    # Data model
    "ExactAnalysisResult",
    "ExactAnalysis",
    # Seed frame / input helpers
    "size_for_config_id",
    "build_seed_frame",
    "build_configured_seed_frame",
    "load_exact_inputs",
    "validate_exact_raw",
    "validate_status_events",
    "validate_failures",
    # Builders
    "build_b5_accounting",
    "build_exact_cell_status",
    "build_cell_status",
    "build_dropped_sizes",
    "build_status_events",
    "build_exact_runtime",
    "build_runtime",
    "build_gap_summary",
    "build_exact_gap_summary",
    "build_b5_reference_identity",
    "build_reference_identity",
    "derive_gap_values",
    "gap_statistics",
    # Orchestration / writing
    "analyze_exact",
    "write_exact_analysis",
    "run_exact_analysis",
    "analyze_run_directory",
    "main",
]


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
class ExactAnalysisError(ValueError):
    """A raw table, status event, or exact-cell invariant is inconsistent."""

    exit_code = 6


EXACT_METHOD = "B5"
EXACT_LABEL = "exact"
OPTIMAL_STATUS = "OPTIMAL"
FAILED_SOLVER_STATUSES: frozenset[str] = frozenset(
    {"INFEASIBLE", "UNKNOWN", "MODEL_INVALID"}
)
FAILED_EVENT_TYPES: frozenset[str] = frozenset(
    {"solver_failed", "timeout", "error"}
)
D18_KEEP_FRACTION = D18_MIN_FRACTION

#: pandas' name for the Hyndman-Fan type-7 sample quantile.
QUANTILE_METHOD = "linear"
QUANTILE_METHOD_NAME = "Hyndman-Fan type 7 (linear)"

DEVELOPMENT_NO_KEEP_RULE = "development_no_keep_rule"
DROPPED_BY_D18 = "dropped_by_D18"
KEPT_CELL = "kept"

FORMATION_CONDITION = "Exact_Result and Y_exact > 0"
QUALITY_CONDITION = "Y_method = Y_exact and Q_exact > 0"
B5_REFERENCE_FORMULA = "(Y_B5 - Y_B5) / Y_B5 where Y_B5 > 0"

EXACT_OUTPUT_SUFFIXES: dict[str, str] = {
    "cell_status": "exact_cell_status.csv",
    "dropped_sizes": "exact_dropped_sizes.csv",
    "status_events": "exact_status_events.csv",
    "runtime": "exact_runtime.csv",
    "gap_summary": "exact_gap_summary.csv",
    "b5_reference_identity": "b5_reference_identity.csv",
}

_RAW_REQUIRED_COLUMNS: tuple[str, ...] = (
    "config_id",
    "method",
    "seed",
    "formed_count",
    "quality",
    "solver_status",
    "exact_label",
    *S9_EXACT_GAP_COLUMNS,
    *S9_EXACT_UNDEFINED_FLAGS,
)
_RAW_OPTIONAL_COLUMNS: tuple[str, ...] = (
    "n_players",
    "n_games",
    "runtime_s",
    "runtime_total_s",
    "peak_rss_mb",
    "graph_build_s",
    "run_id",
)
_EVENT_REQUIRED_COLUMNS: tuple[str, ...] = (
    "config_id",
    "seed",
    "event_type",
)
_FAILURE_REQUIRED_COLUMNS: tuple[str, ...] = (
    "config_id",
    "method",
    "seed",
    "failure_type",
)


# ---------------------------------------------------------------------------
# Small value helpers
# ---------------------------------------------------------------------------
def _is_blank(value: Any) -> bool:
    """True for the empty-cell spellings used in S9 CSVs."""
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() == ""
    try:
        missing = pd.isna(value)
    except (TypeError, ValueError):
        return False
    if isinstance(missing, bool):
        return missing
    try:
        return bool(missing)
    except (TypeError, ValueError):
        return False


def _as_bool(value: Any) -> bool | None:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"true", "1"}:
            return True
        if text in {"false", "0"}:
            return False
        return None
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        if int(value) in (0, 1):
            return bool(int(value))
        return None
    if _is_blank(value):
        return None
    try:
        return bool(value)
    except (TypeError, ValueError):
        return None


def _as_float(value: Any) -> float:
    if _is_blank(value):
        return math.nan
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def _as_int(value: Any, default: int | None = None) -> int | None:
    if _is_blank(value):
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        try:
            return int(float(value))
        except (TypeError, ValueError):
            return default


def _text(value: Any) -> str:
    return "" if _is_blank(value) else str(value)


def _normalise_key_frame(
    frame: pd.DataFrame,
    *,
    label: str,
    required: Sequence[str],
) -> pd.DataFrame:
    missing = [column for column in required if column not in frame.columns]
    if missing and frame.empty:
        # Empty inputs still get their schema columns so downstream builders
        # can return header-only outputs without special cases.
        for column in missing:
            frame[column] = pd.Series(dtype=object)
        missing = []
    if missing:
        raise ExactAnalysisError(
            f"{label} is missing required columns: {missing}"
        )
    result = frame.copy()
    for column in ("config_id", "method"):
        if column in result.columns:
            result[column] = result[column].map(_text)
    if "seed" in result.columns:
        seeds = pd.to_numeric(result["seed"], errors="coerce")
        if seeds.isna().any():
            raise ExactAnalysisError(f"{label} has a non-integer seed")
        result["seed"] = seeds.astype(int)
    return result


def _to_frame(
    data: Any,
    *,
    label: str,
    required: Sequence[str] = (),
) -> pd.DataFrame:
    if data is None:
        return pd.DataFrame(columns=list(required))
    if isinstance(data, pd.DataFrame):
        frame = data.copy()
    elif isinstance(data, (str, Path)):
        path = Path(data)
        if not path.is_file():
            raise ExactAnalysisError(f"{label} file does not exist: {path}")
        frame = pd.read_csv(path)
    else:
        frame = pd.DataFrame(list(data))
    return _normalise_key_frame(frame, label=label, required=required)


def _assert_unique(
    frame: pd.DataFrame,
    columns: Sequence[str],
    *,
    label: str,
) -> None:
    if frame.empty:
        return
    duplicated = frame.duplicated(list(columns), keep=False)
    if duplicated.any():
        examples = frame.loc[duplicated, list(columns)].head(5).to_dict("records")
        raise ExactAnalysisError(
            f"duplicate {label} keys on {tuple(columns)}: {examples}"
        )


# ---------------------------------------------------------------------------
# Configured seed frame
# ---------------------------------------------------------------------------
def size_for_config_id(config_id: str) -> tuple[int | None, int | None]:
    """Return ``(n_players, n_games)`` encoded in a canonical S9 config id."""
    match = re.search(r"_(\d+)x(\d+)$", str(config_id))
    if match is None:
        return None, None
    return int(match.group(1)), int(match.group(2))


def build_seed_frame(
    config: Any = None,
    *,
    seed_frame: Any = None,
    config_ids: Sequence[str] | None = None,
    seeds: Sequence[int] | None = None,
    n_players: int | None = None,
    n_games: int | None = None,
) -> pd.DataFrame:
    """Build the configured ``config_id`` x ``seed`` analysis frame.

    ``config`` may be an :class:`~evaluation.s9.config.S9Config`, a config path,
    a mapping with ``config_ids``/``seeds``, or an already-built seed frame.
    The frame always has one row per configured seed, including seeds whose B5
    solve later fails or disappears.
    """
    if seed_frame is not None:
        frame = _to_frame(
            seed_frame,
            label="seed frame",
            required=("config_id", "seed"),
        )
        if "n_players" not in frame.columns:
            frame["n_players"] = pd.NA
        if "n_games" not in frame.columns:
            frame["n_games"] = pd.NA
        _assert_unique(
            frame, ("config_id", "seed"), label="configured seed frame"
        )
        return frame.reset_index(drop=True)

    if isinstance(config, pd.DataFrame):
        return build_seed_frame(seed_frame=config)

    if config is not None and not isinstance(config, (str, Path, Mapping)):
        config_ids = tuple(getattr(config, "config_ids", ()) or ())
        seeds = tuple(int(seed) for seed in getattr(config, "seeds", ()) or ())
    elif isinstance(config, (str, Path)):
        from evaluation.s9.config import load_s9_config

        loaded = load_s9_config(config, enforce_method_roles=False)
        config_ids = tuple(loaded.config_ids)
        seeds = tuple(int(seed) for seed in loaded.seeds)
        if n_players is None and len(config_ids) == 1:
            parsed_players, parsed_games = size_for_config_id(config_ids[0])
            n_players = parsed_players if n_players is None else n_players
            n_games = parsed_games if n_games is None else n_games
    elif isinstance(config, Mapping):
        config_ids = tuple(
            config.get("config_ids", config.get("config_id", config_ids or ()))
        )
        if isinstance(config_ids, str):
            config_ids = (config_ids,)
        seeds = tuple(
            int(seed)
            for seed in config.get("seeds", seeds if seeds is not None else ())
        )
        if n_players is None:
            n_players = _as_int(config.get("n_players"))
        if n_games is None:
            n_games = _as_int(config.get("n_games"))

    if config_ids is None:
        raise ExactAnalysisError(
            "a configured seed frame, config, or config_ids is required"
        )
    if isinstance(config_ids, str):
        config_ids = (config_ids,)
    config_ids = tuple(str(config_id) for config_id in config_ids)
    if seeds is None:
        raise ExactAnalysisError("configured seeds are required")
    seeds = tuple(int(seed) for seed in seeds)
    if not config_ids:
        raise ExactAnalysisError("at least one config_id is required")
    if not seeds:
        raise ExactAnalysisError("at least one configured seed is required")

    rows: list[dict[str, Any]] = []
    for config_id in config_ids:
        parsed_players, parsed_games = size_for_config_id(config_id)
        cell_players = (
            n_players if n_players is not None else parsed_players
        )
        cell_games = n_games if n_games is not None else parsed_games
        for seed in seeds:
            rows.append(
                {
                    "config_id": config_id,
                    "seed": int(seed),
                    "n_players": cell_players,
                    "n_games": cell_games,
                }
            )
    return pd.DataFrame(
        rows, columns=["config_id", "seed", "n_players", "n_games"]
    )


build_configured_seed_frame = build_seed_frame


def _role_for_config(
    config_id: str,
    *,
    role: str | None = None,
    development: bool | None = None,
) -> str:
    if development is True:
        return "development"
    if development is False:
        return "confirmatory"
    if role is not None:
        text = str(role).strip().lower()
        if text in {"development", "dev", "diagnostic", "development_exact"}:
            return "development"
        if text in {
            "confirmatory",
            "confirmation",
            "confirmatory_exact",
            "recovery",
        }:
            return "confirmatory"
        raise ExactAnalysisError(f"unknown exact-analysis role: {role!r}")
    if str(config_id).startswith("S9D"):
        return "development"
    if str(config_id).startswith("S9C"):
        return "confirmatory"
    raise ExactAnalysisError(
        f"cannot infer development/confirmatory role for {config_id!r}; "
        "pass role= or development="
    )


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------
def validate_exact_raw(
    raw: Any,
    *,
    exact_config_ids: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Validate exact raw rows and enforce the blank-gap publication invariant.

    Every row for an exact config must keep both raw gap cells blank and both
    inherited undefined flags true.  A nonblank gap, a missing/false flag, or a
    duplicate ``(config_id, method, seed)`` key is an analysis failure.

    A minimal analysis frame without any gap/flag columns is accepted for
    focused accounting use; a partially present raw-gap schema is rejected so
    a missing flag cannot pass unnoticed.
    """
    frame = _to_frame(
        raw,
        label="raw",
        required=(
            "config_id",
            "method",
            "seed",
            "formed_count",
            "quality",
            "solver_status",
            "exact_label",
        ),
    )
    for column in _RAW_OPTIONAL_COLUMNS:
        if column not in frame.columns:
            frame[column] = pd.NA
    if frame.empty:
        return frame
    _assert_unique(frame, ("config_id", "method", "seed"), label="raw")

    gap_schema = tuple(S9_EXACT_GAP_COLUMNS) + tuple(S9_EXACT_UNDEFINED_FLAGS)
    present_gap_columns = [
        column for column in gap_schema if column in frame.columns
    ]
    missing_gap_columns = [
        column for column in gap_schema if column not in frame.columns
    ]
    if not present_gap_columns:
        # A full raw CSV always carries other v3/S9 columns.  If this looks
        # like one, a missing gap schema is an inconsistency, not a minimal
        # analysis frame.
        full_raw_markers = {
            "experiment",
            "formation_rate",
            "fill_rate",
            "n_edges",
            "run_id",
            "method_role",
            "resolved_method_id",
        }
        if full_raw_markers.intersection(frame.columns):
            raise ExactAnalysisError(
                "exact raw gap schema is missing both gap columns and "
                f"undefined flags; missing {missing_gap_columns}"
            )
        return frame
    if missing_gap_columns:
        raise ExactAnalysisError(
            "exact raw gap schema is incomplete; missing "
            f"{missing_gap_columns}"
        )

    if exact_config_ids is None:
        exact_mask = frame["config_id"].map(is_exact_config_id)
    else:
        exact_ids = {str(config_id) for config_id in exact_config_ids}
        exact_mask = frame["config_id"].isin(exact_ids)
    exact_rows = frame.loc[exact_mask]
    for column in S9_EXACT_GAP_COLUMNS:
        nonblank = exact_rows[column].map(lambda value: not _is_blank(value))
        if nonblank.any():
            bad = exact_rows.loc[nonblank, ["config_id", "method", "seed"]]
            raise ExactAnalysisError(
                f"exact raw rows must keep {column} blank; offenders: "
                f"{bad.head(5).to_dict('records')}"
            )
    for flag in S9_EXACT_UNDEFINED_FLAGS:
        parsed = exact_rows[flag].map(_as_bool)
        bad_mask = parsed.map(lambda value: value is not True)
        if bad_mask.any():
            bad = exact_rows.loc[
                bad_mask, ["config_id", "method", "seed", flag]
            ]
            raise ExactAnalysisError(
                f"exact raw rows must carry {flag}=true; offenders: "
                f"{bad.head(5).to_dict('records')}"
            )
    return frame


def _prepare_analysis_raw(
    raw: Any,
    *,
    exact_config_ids: Sequence[str],
) -> pd.DataFrame:
    """Prepare raw input for builders without forcing the full raw schema.

    The top-level :func:`analyze_exact` path always calls
    :func:`validate_exact_raw`, so published analysis enforces the blank-gap
    invariant.  Individual builders accept a minimal raw frame for focused
    accounting/statistics tests; when the raw gap columns are present they
    still receive the full invariant check.
    """
    required = (
        "config_id",
        "method",
        "seed",
        "formed_count",
        "quality",
        "solver_status",
        "exact_label",
    )
    frame = _to_frame(raw, label="raw", required=required)
    for column in _RAW_OPTIONAL_COLUMNS:
        if column not in frame.columns:
            frame[column] = pd.NA
    if frame.empty:
        return frame
    _assert_unique(frame, ("config_id", "method", "seed"), label="raw")
    if all(column in frame.columns for column in _RAW_REQUIRED_COLUMNS):
        return validate_exact_raw(
            frame, exact_config_ids=exact_config_ids
        )
    gap_schema = set(S9_EXACT_GAP_COLUMNS) | set(S9_EXACT_UNDEFINED_FLAGS)
    if gap_schema.intersection(frame.columns):
        # Let the strict validator produce the partial-schema error.
        return validate_exact_raw(
            frame, exact_config_ids=exact_config_ids
        )
    return frame


def validate_status_events(
    status_events: Any,
    *,
    source_csv: str = "",
) -> pd.DataFrame:
    """Validate status events and reject duplicate config/seed/type keys."""
    frame = _to_frame(
        status_events,
        label="status events",
        required=_EVENT_REQUIRED_COLUMNS,
    )
    if frame.empty:
        return pd.DataFrame(columns=list(S9_EXACT_STATUS_EVENT_COLUMNS))
    _assert_unique(
        frame,
        ("config_id", "seed", "event_type"),
        label="status event",
    )
    for column in S9_EXACT_STATUS_EVENT_COLUMNS:
        if column not in frame.columns:
            frame[column] = pd.NA
    if "gaps_defined" in frame.columns:
        frame["gaps_defined"] = frame["gaps_defined"].map(
            lambda value: _as_bool(value) if _as_bool(value) is not None else False
        )
    if source_csv:
        frame["source_csv"] = frame["source_csv"].map(
            lambda value: source_csv if _is_blank(value) else value
        )
    return frame.loc[:, list(S9_EXACT_STATUS_EVENT_COLUMNS)].reset_index(drop=True)


def validate_failures(failures: Any) -> pd.DataFrame:
    """Validate failures and reject duplicate config/method/seed/type keys."""
    frame = _to_frame(
        failures,
        label="failures",
        required=_FAILURE_REQUIRED_COLUMNS,
    )
    if frame.empty:
        return frame
    _assert_unique(
        frame,
        ("config_id", "method", "seed", "failure_type"),
        label="failure",
    )
    return frame


def load_exact_inputs(
    *,
    raw: Any,
    status_events: Any = None,
    failures: Any = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load and validate the three exact-analysis input tables."""
    raw_frame = validate_exact_raw(raw)
    events = validate_status_events(status_events)
    failure_frame = validate_failures(failures)
    return raw_frame, events, failure_frame


# ---------------------------------------------------------------------------
# Per-seed B5 accounting
# ---------------------------------------------------------------------------
_ACCOUNTING_COLUMNS: tuple[str, ...] = (
    "config_id",
    "seed",
    "n_players",
    "n_games",
    "raw_present",
    "solver_status",
    "exact_label",
    "solver_status_blank",
    "classification",
    "exact_reference",
    "b5_formed_count",
    "b5_quality",
    "Y_exact",
    "Q_exact",
    "event_types",
    "failure_types",
    "unaccounted_missing",
)


def build_b5_accounting(
    seed_frame: Any,
    raw: Any,
    status_events: Any = None,
    failures: Any = None,
    *,
    strict: bool = True,
) -> pd.DataFrame:
    """Left-join B5 raw/status/failure evidence onto the configured seeds.

    Classification precedence is OPTIMAL (with the exact label), then failed
    statuses or failure records, then remaining present non-exact/blank-status
    rows.  A missing B5 raw row is never dropped from the frame.
    """
    seeds_frame = _to_frame(
        seed_frame,
        label="seed frame",
        required=("config_id", "seed"),
    )
    if "n_players" not in seeds_frame.columns:
        seeds_frame["n_players"] = pd.NA
    if "n_games" not in seeds_frame.columns:
        seeds_frame["n_games"] = pd.NA
    _assert_unique(
        seeds_frame, ("config_id", "seed"), label="configured seed frame"
    )
    raw_frame = _prepare_analysis_raw(
        raw, exact_config_ids=tuple(seeds_frame["config_id"].unique())
    )
    events = validate_status_events(status_events)
    failure_frame = validate_failures(failures)

    rows: list[dict[str, Any]] = []
    unaccounted: list[str] = []
    for config_id, config_seeds in seeds_frame.groupby("config_id", sort=False):
        config_id = str(config_id)
        b5 = raw_frame.loc[
            (raw_frame["config_id"] == config_id)
            & (raw_frame["method"] == EXACT_METHOD)
        ]
        b5_by_seed = {
            int(row["seed"]): row for _, row in b5.iterrows()
        }
        config_events = events.loc[events["config_id"] == config_id]
        events_by_seed: dict[int, list[Mapping[str, Any]]] = {}
        for _, row in config_events.iterrows():
            events_by_seed.setdefault(int(row["seed"]), []).append(row)
        config_failures = failure_frame.loc[
            (failure_frame["config_id"] == config_id)
            & (failure_frame["method"] == EXACT_METHOD)
        ]
        failures_by_seed: dict[int, list[Mapping[str, Any]]] = {}
        for _, row in config_failures.iterrows():
            failures_by_seed.setdefault(int(row["seed"]), []).append(row)

        for _, seed_row in config_seeds.iterrows():
            seed = int(seed_row["seed"])
            raw_row = b5_by_seed.get(seed)
            raw_present = raw_row is not None
            event_rows = events_by_seed.get(seed, [])
            failure_rows = failures_by_seed.get(seed, [])
            event_types = tuple(
                _text(row.get("event_type")) for row in event_rows
            )
            failure_types = tuple(
                _text(row.get("failure_type")) for row in failure_rows
            )
            status = (
                _text(raw_row.get("solver_status")).upper()
                if raw_present
                else ""
            )
            label = (
                _text(raw_row.get("exact_label")).lower()
                if raw_present
                else ""
            )
            solver_status_blank = bool(
                raw_present and _is_blank(raw_row.get("solver_status"))
            )

            if raw_present and status == OPTIMAL_STATUS:
                if label != EXACT_LABEL:
                    raise ExactAnalysisError(
                        "OPTIMAL B5 row without exact_label=exact at "
                        f"{config_id}/{seed}: label={label!r}"
                    )
                classification = "optimal"
                exact_reference = True
            elif (
                status in FAILED_SOLVER_STATUSES
                or bool(failure_types)
                or bool(FAILED_EVENT_TYPES.intersection(event_types))
            ):
                classification = "failed"
                exact_reference = False
            elif raw_present:
                # FEASIBLE and blank-status rows without failure evidence are
                # present non-exact results.
                classification = "non_exact"
                exact_reference = False
            else:
                classification = "failed"
                exact_reference = False
                if not event_types and not failure_types:
                    unaccounted.append(f"{config_id}/{seed}")

            if raw_present:
                formed = _as_float(raw_row.get("formed_count"))
                quality = _as_float(raw_row.get("quality"))
            else:
                formed = math.nan
                quality = math.nan
            rows.append(
                {
                    "config_id": config_id,
                    "seed": seed,
                    "n_players": seed_row.get("n_players", pd.NA),
                    "n_games": seed_row.get("n_games", pd.NA),
                    "raw_present": raw_present,
                    "solver_status": status,
                    "exact_label": label,
                    "solver_status_blank": solver_status_blank,
                    "classification": classification,
                    "exact_reference": exact_reference,
                    "b5_formed_count": formed,
                    "b5_quality": quality,
                    "Y_exact": formed if exact_reference else math.nan,
                    "Q_exact": quality if exact_reference else math.nan,
                    "event_types": event_types,
                    "failure_types": failure_types,
                    "unaccounted_missing": (
                        not raw_present
                        and not event_types
                        and not failure_types
                    ),
                }
            )
    accounting = pd.DataFrame(rows, columns=list(_ACCOUNTING_COLUMNS))
    if unaccounted and strict:
        raise ExactAnalysisError(
            "configured B5 seed(s) have no raw row, status event, or failure "
            f"record: {unaccounted[:10]}"
        )
    return accounting


# ---------------------------------------------------------------------------
# Cell status and dropped sizes
# ---------------------------------------------------------------------------
def _cell_size(
    config_id: str,
    group: pd.DataFrame,
) -> tuple[Any, Any]:
    players = _as_int(group["n_players"].iloc[0]) if len(group) else None
    games = _as_int(group["n_games"].iloc[0]) if len(group) else None
    parsed_players, parsed_games = size_for_config_id(config_id)
    if players is None:
        players = parsed_players
    if games is None:
        games = parsed_games
    return (
        "" if players is None else int(players),
        "" if games is None else int(games),
    )


def build_exact_cell_status(
    seed_frame: Any,
    raw: Any,
    status_events: Any = None,
    failures: Any = None,
    *,
    role: str | None = None,
    development: bool | None = None,
    source_csv: str = "",
    strict: bool = True,
    accounting: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build one D18/development cell-status row per configured exact config."""
    seeds_frame = _to_frame(
        seed_frame,
        label="seed frame",
        required=("config_id", "seed"),
    )
    if accounting is None:
        accounting = build_b5_accounting(
            seeds_frame,
            raw,
            status_events,
            failures,
            strict=strict,
        )
    rows: list[dict[str, Any]] = []
    for config_id, group in accounting.groupby("config_id", sort=False):
        config_id = str(config_id)
        n_total = int(len(group))
        n_optimal = int((group["classification"] == "optimal").sum())
        n_non_exact = int((group["classification"] == "non_exact").sum())
        n_failed = int((group["classification"] == "failed").sum())
        n_solver_status_blank = int(group["solver_status_blank"].sum())
        exact_reference_seeds = set(
            int(seed)
            for seed in group.loc[group["exact_reference"], "seed"].tolist()
        )
        n_exact_label_exact = len(exact_reference_seeds)
        if n_optimal + n_non_exact + n_failed != n_total:
            raise ExactAnalysisError(
                f"exact-cell reconciliation failed for {config_id}: "
                f"{n_optimal}+{n_non_exact}+{n_failed} != {n_total}"
            )
        if n_exact_label_exact != n_optimal:
            raise ExactAnalysisError(
                f"exact-reference set does not reconcile for {config_id}: "
                f"{n_exact_label_exact} != {n_optimal}"
            )
        cell_role = _role_for_config(
            config_id, role=role, development=development
        )
        players, games = _cell_size(config_id, group)
        if cell_role == "development":
            min_required = 0
            kept = True
            cell_gap_status = DEVELOPMENT_NO_KEEP_RULE
        else:
            min_required = d18_min_required(n_total)
            kept = n_optimal >= min_required
            cell_gap_status = KEPT_CELL if kept else DROPPED_BY_D18
        rows.append(
            {
                "config_id": config_id,
                "n_players": players,
                "n_games": games,
                "n_total_seeds": n_total,
                "n_optimal": n_optimal,
                "n_exact_label_exact": n_exact_label_exact,
                "n_solver_status_blank": n_solver_status_blank,
                "n_non_exact": n_non_exact,
                "n_failed": n_failed,
                "min_required": min_required,
                "kept": bool(kept),
                "cell_gap_status": cell_gap_status,
                "source_csv": source_csv,
            }
        )
    return pd.DataFrame(rows, columns=list(S9_EXACT_CELL_STATUS_COLUMNS))


build_cell_status = build_exact_cell_status


def build_dropped_sizes(
    cell_status: Any,
    *,
    source_csv: str = "",
) -> pd.DataFrame:
    """Return D18-dropped sizes; development cells are never dropped."""
    cells = _to_frame(
        cell_status,
        label="cell status",
        required=S9_EXACT_CELL_STATUS_COLUMNS,
    )
    rows: list[dict[str, Any]] = []
    for _, cell in cells.iterrows():
        status = _text(cell.get("cell_gap_status"))
        if status == DEVELOPMENT_NO_KEEP_RULE:
            continue
        kept = _as_bool(cell.get("kept"))
        if kept is True:
            continue
        n_total = int(cell["n_total_seeds"])
        n_optimal = int(cell["n_optimal"])
        min_required = int(cell["min_required"])
        rows.append(
            {
                "config_id": _text(cell["config_id"]),
                "n_players": cell["n_players"],
                "n_games": cell["n_games"],
                "n_seeds": n_total,
                "n_optimal": n_optimal,
                "n_exact_label_exact": int(cell["n_exact_label_exact"]),
                "min_required": min_required,
                "reason": (
                    f"{DROPPED_BY_D18}: n_optimal={n_optimal} < "
                    f"ceil(0.9*n_seeds)={min_required} "
                    f"for n_seeds={n_total}"
                ),
                "source_csv": source_csv or _text(cell.get("source_csv")),
            }
        )
    return pd.DataFrame(rows, columns=list(S9_EXACT_DROPPED_SIZE_COLUMNS))


# ---------------------------------------------------------------------------
# Status events (validated solve-time evidence, not failure-text parsing)
# ---------------------------------------------------------------------------
def build_status_events(
    status_events: Any,
    *,
    source_csv: str = "",
) -> pd.DataFrame:
    return validate_status_events(status_events, source_csv=source_csv)


# ---------------------------------------------------------------------------
# Runtime beside B5 status
# ---------------------------------------------------------------------------
def _b5_status_summary(
    accounting: pd.DataFrame,
) -> str:
    present = accounting.loc[accounting["raw_present"]]
    counts = {
        status: int((present["solver_status"] == status).sum())
        for status in (
            "OPTIMAL",
            "FEASIBLE",
            "INFEASIBLE",
            "UNKNOWN",
            "MODEL_INVALID",
        )
    }
    counts["blank"] = int(accounting["solver_status_blank"].sum())
    counts["failed_or_missing"] = int(
        (accounting["classification"] == "failed").sum()
    )
    return ", ".join(f"{key}={value}" for key, value in counts.items())


def _defined_numeric(series: pd.Series) -> np.ndarray:
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    return values[np.isfinite(values)]


def _mean_or_nan(values: np.ndarray) -> float:
    return float(np.mean(values)) if values.size else math.nan


def _median_or_nan(values: np.ndarray) -> float:
    return float(np.median(values)) if values.size else math.nan


def _sd_or_nan(values: np.ndarray) -> float:
    return float(np.std(values, ddof=1)) if values.size > 1 else math.nan


def _methods_for_config(
    config_id: str,
    raw: pd.DataFrame,
    methods: Sequence[str] | None,
) -> list[str]:
    ordered: list[str] = []
    if isinstance(methods, str):
        methods = (methods,)
    if methods:
        for method in methods:
            method = str(method)
            if method not in ordered:
                ordered.append(method)
    if EXACT_METHOD not in ordered:
        ordered.insert(0, EXACT_METHOD)
    observed = raw.loc[raw["config_id"] == config_id, "method"].tolist()
    for method in observed:
        method = str(method)
        if method not in ordered:
            ordered.append(method)
    return ordered


def build_exact_runtime(
    seed_frame: Any,
    raw: Any,
    status_events: Any = None,
    failures: Any = None,
    *,
    methods: Sequence[str] | None = None,
    role: str | None = None,
    development: bool | None = None,
    source_csv: str = "",
    strict: bool = True,
    accounting: pd.DataFrame | None = None,
    cell_status: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Report runtime beside the cell's B5 status for every exact method."""
    seeds_frame = _to_frame(
        seed_frame,
        label="seed frame",
        required=("config_id", "seed"),
    )
    raw_frame = _prepare_analysis_raw(
        raw, exact_config_ids=tuple(seeds_frame["config_id"].unique())
    )
    if accounting is None:
        accounting = build_b5_accounting(
            seeds_frame,
            raw_frame,
            status_events,
            failures,
            strict=strict,
        )
    if cell_status is None:
        cell_status = build_exact_cell_status(
            seeds_frame,
            raw_frame,
            status_events,
            failures,
            role=role,
            development=development,
            source_csv=source_csv,
            strict=strict,
            accounting=accounting,
        )
    cell_by_config = {
        str(row["config_id"]): row for _, row in cell_status.iterrows()
    }
    rows: list[dict[str, Any]] = []
    for config_id, group in accounting.groupby("config_id", sort=False):
        config_id = str(config_id)
        cell = cell_by_config[config_id]
        status_summary = _b5_status_summary(group)
        for method in _methods_for_config(config_id, raw_frame, methods):
            method_rows = raw_frame.loc[
                (raw_frame["config_id"] == config_id)
                & (raw_frame["method"] == method)
            ]
            runtime = _defined_numeric(method_rows["runtime_s"])
            runtime_total = _defined_numeric(method_rows["runtime_total_s"])
            peak_rss = _defined_numeric(method_rows["peak_rss_mb"])
            rows.append(
                {
                    "config_id": config_id,
                    "method": method,
                    "n_total_seeds": int(cell["n_total_seeds"]),
                    "n_optimal": int(cell["n_optimal"]),
                    "n_failed": int(cell["n_failed"]),
                    "b5_status_summary": status_summary,
                    "runtime_mean": _mean_or_nan(runtime),
                    "runtime_median": _median_or_nan(runtime),
                    "runtime_sd": _sd_or_nan(runtime),
                    "runtime_n": int(runtime.size),
                    "runtime_total_mean": _mean_or_nan(runtime_total),
                    "peak_rss_mb_mean": _mean_or_nan(peak_rss),
                    "source_csv": source_csv,
                }
            )
    return pd.DataFrame(rows, columns=list(S9_EXACT_RUNTIME_COLUMNS))


build_runtime = build_exact_runtime


# ---------------------------------------------------------------------------
# Gap derivation
# ---------------------------------------------------------------------------
def derive_gap_values(
    y_exact: float,
    y_method: float,
    q_exact: float,
    q_method: float,
    *,
    exact_reference: bool = True,
) -> tuple[float, float]:
    """Return ``(formation_gap, quality_gap)`` under the design domains.

    Formation requires an Exact_Result and ``Y_exact > 0``.  Quality requires
    equal formed counts and ``Q_exact > 0``.  Undefined values are NaN.
    """
    formation_gap = math.nan
    quality_gap = math.nan
    if not exact_reference:
        return formation_gap, quality_gap
    if not math.isnan(y_exact) and y_exact > 0 and not math.isnan(y_method):
        formation_gap = (y_exact - y_method) / y_exact
    if (
        not math.isnan(y_exact)
        and not math.isnan(y_method)
        and not math.isnan(q_exact)
        and not math.isnan(q_method)
        and y_method == y_exact
        and q_exact > 0
    ):
        quality_gap = (q_exact - q_method) / q_exact
    return formation_gap, quality_gap


def gap_statistics(values: Sequence[float] | np.ndarray) -> dict[str, float]:
    """Named type-7 quantiles and moments on defined gaps only."""
    array = np.asarray(
        [value for value in values if not _is_blank(value)], dtype=float
    )
    array = array[np.isfinite(array)]
    if array.size == 0:
        return {
            "mean": math.nan,
            "median": math.nan,
            "sd": math.nan,
            "min": math.nan,
            "q1": math.nan,
            "q3": math.nan,
            "max": math.nan,
        }
    series = pd.Series(array)
    return {
        "mean": float(np.mean(array)),
        "median": float(np.median(array)),
        "sd": float(np.std(array, ddof=1)) if array.size > 1 else math.nan,
        "min": float(np.min(array)),
        "q1": float(series.quantile(0.25, interpolation=QUANTILE_METHOD)),
        "q3": float(series.quantile(0.75, interpolation=QUANTILE_METHOD)),
        "max": float(np.max(array)),
    }


def _raw_gap_nonblank_counts(raw: pd.DataFrame, config_id: str) -> dict[str, int]:
    subset = raw.loc[raw["config_id"] == config_id]
    counts: dict[str, int] = {}
    if "formation_gap" not in subset.columns:
        return {str(method): 0 for method in subset["method"].unique()}
    for method, group in subset.groupby("method", sort=False):
        counts[str(method)] = int(
            group["formation_gap"]
            .map(lambda value: not _is_blank(value))
            .sum()
        )
    return counts


def build_gap_summary(
    seed_frame: Any,
    raw: Any,
    status_events: Any = None,
    failures: Any = None,
    *,
    methods: Sequence[str] | None = None,
    role: str | None = None,
    development: bool | None = None,
    source_csv: str = "",
    strict: bool = True,
    accounting: pd.DataFrame | None = None,
    cell_status: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build long-format formation/quality gap summaries per config and method.

    Gaps are computed only on kept confirmatory sizes (or any development
    size) from the exact-reference B5 row and the method's Evaluator levels.
    A dropped size reports zero defined gaps with reason ``dropped_by_D18``.
    """
    seeds_frame = _to_frame(
        seed_frame,
        label="seed frame",
        required=("config_id", "seed"),
    )
    raw_frame = _prepare_analysis_raw(
        raw, exact_config_ids=tuple(seeds_frame["config_id"].unique())
    )
    if accounting is None:
        accounting = build_b5_accounting(
            seeds_frame,
            raw_frame,
            status_events,
            failures,
            strict=strict,
        )
    if cell_status is None:
        cell_status = build_exact_cell_status(
            seeds_frame,
            raw_frame,
            status_events,
            failures,
            role=role,
            development=development,
            source_csv=source_csv,
            strict=strict,
            accounting=accounting,
        )
    cell_by_config = {
        str(row["config_id"]): row for _, row in cell_status.iterrows()
    }
    raw_nonblank = {
        config_id: _raw_gap_nonblank_counts(raw_frame, config_id)
        for config_id in cell_by_config
    }

    rows: list[dict[str, Any]] = []
    for config_id, group in accounting.groupby("config_id", sort=False):
        config_id = str(config_id)
        cell = cell_by_config[config_id]
        cell_gap_status = _text(cell["cell_gap_status"])
        allow_gaps = cell_gap_status != DROPPED_BY_D18
        dropped_note = (
            "; dropped_by_D18: no gap claim supported"
            if not allow_gaps
            else ""
        )
        n_total = int(cell["n_total_seeds"])
        n_optimal = int(cell["n_optimal"])
        n_exact_label_exact = int(cell["n_exact_label_exact"])
        n_solver_status_blank = int(cell["n_solver_status_blank"])

        for method in _methods_for_config(config_id, raw_frame, methods):
            method_rows = raw_frame.loc[
                (raw_frame["config_id"] == config_id)
                & (raw_frame["method"] == method),
                ["seed", "formed_count", "quality"],
            ]
            method_by_seed = {
                int(row["seed"]): row for _, row in method_rows.iterrows()
            }
            per_seed: list[tuple[float, float]] = []
            for _, seed_row in group.iterrows():
                method_row = method_by_seed.get(int(seed_row["seed"]))
                if method_row is None:
                    per_seed.append((math.nan, math.nan))
                    continue
                per_seed.append(
                    derive_gap_values(
                        _as_float(seed_row["Y_exact"]),
                        _as_float(method_row.get("formed_count")),
                        _as_float(seed_row["Q_exact"]),
                        _as_float(method_row.get("quality")),
                        exact_reference=bool(seed_row["exact_reference"])
                        and allow_gaps,
                    )
                )
            formation_values = [pair[0] for pair in per_seed]
            quality_values = [pair[1] for pair in per_seed]

            for gap_type, values in (
                ("formation", formation_values),
                ("quality", quality_values),
            ):
                defined = np.asarray(
                    [value for value in values if not _is_blank(value)],
                    dtype=float,
                )
                defined = defined[np.isfinite(defined)]
                if gap_type == "formation":
                    below = defined[defined < -1e-9]
                    if below.size:
                        raise ExactAnalysisError(
                            "formation gap below -1e-9 (candidate dominance "
                            f"violation) at {config_id}/{method}: "
                            f"{below[:5].tolist()}"
                        )
                else:
                    below = defined[defined < -1e-9]
                    if below.size:
                        raise ExactAnalysisError(
                            "quality gap below -1e-9 on equal formed counts "
                            f"at {config_id}/{method}: {below[:5].tolist()}"
                        )
                n_defined = int(defined.size)
                n_undefined = int(n_total - n_defined)
                n_zero = int(np.sum(defined == 0.0))
                stats = gap_statistics(defined)
                zero_share = (
                    float(n_zero) / float(n_defined)
                    if n_defined > 0
                    else math.nan
                )
                if gap_type == "formation":
                    condition = FORMATION_CONDITION
                    derivation = (
                        "(Y_exact - Y_method) / Y_exact from Evaluator "
                        "formed_count; exact reference B5; "
                        "evaluation/s9/analyze_exact.py"
                        f"{dropped_note}"
                    )
                    gap_basis = (
                        "B5 reference identity derived from Evaluator "
                        "formed_count"
                        if method == EXACT_METHOD
                        else "Evaluator formed_count with exact B5 reference"
                    )
                else:
                    condition = QUALITY_CONDITION
                    derivation = (
                        "(Q_exact - Q_method) / Q_exact from Evaluator "
                        "quality, only when Y_method = Y_exact and "
                        "Q_exact > 0; evaluation/s9/analyze_exact.py"
                        f"{dropped_note}"
                    )
                    gap_basis = (
                        "B5 reference identity derived from Evaluator quality"
                        if method == EXACT_METHOD
                        else "Evaluator quality on equal-formation seeds only"
                    )
                rows.append(
                    {
                        "config_id": config_id,
                        "method": method,
                        "gap_type": gap_type,
                        "cell_gap_status": cell_gap_status,
                        "n_total_seeds": n_total,
                        "n_optimal": n_optimal,
                        "n_exact_label_exact": n_exact_label_exact,
                        "n_solver_status_blank": n_solver_status_blank,
                        "n_gap_defined": n_defined,
                        "n_gap_undefined": n_undefined,
                        "mean": stats["mean"],
                        "median": stats["median"],
                        "sd": stats["sd"],
                        "min": stats["min"],
                        "q1": stats["q1"],
                        "q3": stats["q3"],
                        "max": stats["max"],
                        "n_gap_zero": n_zero,
                        "zero_gap_share": zero_share,
                        "quantile_method": QUANTILE_METHOD,
                        "condition": condition,
                        "raw_formation_gap_nonblank": int(
                            raw_nonblank.get(config_id, {}).get(method, 0)
                        ),
                        "source_csv": source_csv,
                        "derivation": derivation,
                        "gap_basis": gap_basis,
                    }
                )
    return pd.DataFrame(rows, columns=list(S9_EXACT_GAP_SUMMARY_COLUMNS))


build_exact_gap_summary = build_gap_summary


# ---------------------------------------------------------------------------
# B5 reference identity
# ---------------------------------------------------------------------------
def build_b5_reference_identity(
    seed_frame: Any,
    raw: Any,
    status_events: Any = None,
    failures: Any = None,
    *,
    role: str | None = None,
    development: bool | None = None,
    source_csv: str = "",
    strict: bool = True,
    accounting: pd.DataFrame | None = None,
    cell_status: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Make B5's derived zero gap an explicit reference identity.

    The raw B5 ``formation_gap`` must remain blank.  On exact-reference seeds
    with ``Y_B5 > 0`` the derived gap is exactly ``(Y_B5-Y_B5)/Y_B5 = 0``;
    zero-formation exact cells have no defined gap and therefore an undefined
    share, never a zero share.
    """
    seeds_frame = _to_frame(
        seed_frame,
        label="seed frame",
        required=("config_id", "seed"),
    )
    raw_frame = _prepare_analysis_raw(
        raw, exact_config_ids=tuple(seeds_frame["config_id"].unique())
    )
    if accounting is None:
        accounting = build_b5_accounting(
            seeds_frame,
            raw_frame,
            status_events,
            failures,
            strict=strict,
        )
    if cell_status is None:
        cell_status = build_exact_cell_status(
            seeds_frame,
            raw_frame,
            status_events,
            failures,
            role=role,
            development=development,
            source_csv=source_csv,
            strict=strict,
            accounting=accounting,
        )
    cell_by_config = {
        str(row["config_id"]): row for _, row in cell_status.iterrows()
    }
    rows: list[dict[str, Any]] = []
    for config_id, group in accounting.groupby("config_id", sort=False):
        config_id = str(config_id)
        cell = cell_by_config[config_id]
        exact_mask = group["exact_reference"].astype(bool)
        formed = pd.to_numeric(
            group.loc[exact_mask, "b5_formed_count"], errors="coerce"
        )
        defined_mask = formed.notna() & (formed > 0)
        n_defined = int(defined_mask.sum())
        n_zero = n_defined  # (Y_B5 - Y_B5) / Y_B5 == 0 on every defined seed.
        n_raw = int(group["raw_present"].sum())
        n_total = int(cell["n_total_seeds"])
        n_exact_reference = int(cell["n_exact_label_exact"])
        if n_exact_reference != int(exact_mask.sum()):
            raise ExactAnalysisError(
                f"B5 exact-reference set does not reconcile for {config_id}"
            )
        raw_nonblank = int(
            _raw_gap_nonblank_counts(raw_frame, config_id).get(EXACT_METHOD, 0)
        )
        note = (
            "B5 zero gap is a reference identity derived from Evaluator "
            "formed_count, not an observed raw formation_gap"
        )
        if _text(cell.get("cell_gap_status")) == DROPPED_BY_D18:
            note += "; size dropped_by_D18, so no method gap claim is supported"
        rows.append(
            {
                "config_id": config_id,
                "n_total_seeds": n_total,
                "n_raw": n_raw,
                "n_missing": int(n_total - n_raw),
                "n_failed": int(cell["n_failed"]),
                "n_optimal": int(cell["n_optimal"]),
                "n_exact_reference": n_exact_reference,
                "raw_formation_gap_nonblank": raw_nonblank,
                "derived_gap_n_defined": n_defined,
                "derived_gap_zero_n": n_zero,
                "derived_gap_mean": 0.0 if n_defined else math.nan,
                "derived_zero_gap_share": (
                    float(n_zero) / float(n_defined)
                    if n_defined
                    else math.nan
                ),
                "formula": B5_REFERENCE_FORMULA,
                "source_csv": source_csv,
                "note": note,
            }
        )
    return pd.DataFrame(
        rows, columns=list(S9_B5_REFERENCE_IDENTITY_COLUMNS)
    )


build_reference_identity = build_b5_reference_identity


# ---------------------------------------------------------------------------
# Result container and top-level analysis
# ---------------------------------------------------------------------------
@dataclass
class ExactAnalysisResult:
    """All six exact-analysis tables plus the per-seed B5 accounting."""

    cell_status: pd.DataFrame
    dropped_sizes: pd.DataFrame
    status_events: pd.DataFrame
    runtime: pd.DataFrame
    gap_summary: pd.DataFrame
    b5_reference_identity: pd.DataFrame
    seed_accounting: pd.DataFrame = field(default_factory=pd.DataFrame)
    issues: tuple[str, ...] = ()
    role: str = "development"
    prefix: str = "s9d"
    source_csv: str = ""

    # Common aliases used by report/claims callers.
    @property
    def exact_cell_status(self) -> pd.DataFrame:
        return self.cell_status

    @property
    def exact_dropped_sizes(self) -> pd.DataFrame:
        return self.dropped_sizes

    @property
    def exact_status_events(self) -> pd.DataFrame:
        return self.status_events

    @property
    def exact_runtime(self) -> pd.DataFrame:
        return self.runtime

    @property
    def exact_gap_summary(self) -> pd.DataFrame:
        return self.gap_summary

    @property
    def reference_identity(self) -> pd.DataFrame:
        return self.b5_reference_identity

    @property
    def accounting(self) -> pd.DataFrame:
        return self.seed_accounting

    def as_frames(self) -> dict[str, pd.DataFrame]:
        return {
            "cell_status": self.cell_status,
            "dropped_sizes": self.dropped_sizes,
            "status_events": self.status_events,
            "runtime": self.runtime,
            "gap_summary": self.gap_summary,
            "b5_reference_identity": self.b5_reference_identity,
        }

    def filenames(self, prefix: str | None = None) -> dict[str, str]:
        selected = prefix or self.prefix
        return {
            key: f"{selected}_{suffix}"
            for key, suffix in EXACT_OUTPUT_SUFFIXES.items()
        }

    def __getitem__(self, key: str) -> pd.DataFrame:
        return self.as_frames()[key]


ExactAnalysis = ExactAnalysisResult


def _overall_role(
    seed_frame: pd.DataFrame,
    *,
    role: str | None,
    development: bool | None,
) -> str:
    roles = {
        _role_for_config(config_id, role=role, development=development)
        for config_id in seed_frame["config_id"].unique()
    }
    if len(roles) != 1:
        raise ExactAnalysisError(
            f"one exact analysis cannot mix seed roles: {sorted(roles)}"
        )
    return next(iter(roles))


def analyze_exact(
    raw: Any,
    *,
    seed_frame: Any = None,
    config: Any = None,
    config_ids: Sequence[str] | None = None,
    seeds: Sequence[int] | None = None,
    status_events: Any = None,
    failures: Any = None,
    methods: Sequence[str] | None = None,
    role: str | None = None,
    development: bool | None = None,
    source_csv: str = "",
    strict: bool = True,
) -> ExactAnalysisResult:
    """Run the complete exact-cell analysis from the configured seed frame."""
    seeds_frame = build_seed_frame(
        config,
        seed_frame=seed_frame,
        config_ids=config_ids,
        seeds=seeds,
    )
    if methods is None and config is not None:
        if isinstance(config, (str, Path)):
            from evaluation.s9.config import load_s9_config

            methods = load_s9_config(
                config, enforce_method_roles=False
            ).methods
        elif isinstance(config, Mapping):
            configured = config.get("methods")
            methods = tuple(configured) if configured else None
        else:
            methods = getattr(config, "methods", None)
    raw_frame = validate_exact_raw(
        raw, exact_config_ids=tuple(seeds_frame["config_id"].unique())
    )
    events = validate_status_events(status_events, source_csv=source_csv)
    failure_frame = validate_failures(failures)
    accounting = build_b5_accounting(
        seeds_frame,
        raw_frame,
        events,
        failure_frame,
        strict=strict,
    )
    cell_status = build_exact_cell_status(
        seeds_frame,
        raw_frame,
        events,
        failure_frame,
        role=role,
        development=development,
        source_csv=source_csv,
        strict=strict,
        accounting=accounting,
    )
    dropped = build_dropped_sizes(cell_status, source_csv=source_csv)
    runtime = build_exact_runtime(
        seeds_frame,
        raw_frame,
        events,
        failure_frame,
        methods=methods,
        role=role,
        development=development,
        source_csv=source_csv,
        strict=strict,
        accounting=accounting,
        cell_status=cell_status,
    )
    gap_summary = build_gap_summary(
        seeds_frame,
        raw_frame,
        events,
        failure_frame,
        methods=methods,
        role=role,
        development=development,
        source_csv=source_csv,
        strict=strict,
        accounting=accounting,
        cell_status=cell_status,
    )
    reference = build_b5_reference_identity(
        seeds_frame,
        raw_frame,
        events,
        failure_frame,
        role=role,
        development=development,
        source_csv=source_csv,
        strict=strict,
        accounting=accounting,
        cell_status=cell_status,
    )
    resolved_role = _overall_role(
        seeds_frame, role=role, development=development
    )
    issues = tuple(
        f"{row.config_id}/{int(row.seed)}"
        for row in accounting.loc[
            accounting["unaccounted_missing"]
        ].itertuples()
    )
    return ExactAnalysisResult(
        cell_status=cell_status,
        dropped_sizes=dropped,
        status_events=events,
        runtime=runtime,
        gap_summary=gap_summary,
        b5_reference_identity=reference,
        seed_accounting=accounting,
        issues=issues,
        role=resolved_role,
        prefix="s9d" if resolved_role == "development" else "s9c",
        source_csv=source_csv,
    )


# ---------------------------------------------------------------------------
# Output writing
# ---------------------------------------------------------------------------
def _analysis_script_sha256() -> str:
    try:
        return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    except OSError:  # pragma: no cover - defensive
        return ""


def _frame_rows(frame: pd.DataFrame, columns: Sequence[str]) -> list[dict[str, Any]]:
    if frame.empty:
        return []
    return frame.loc[:, list(columns)].to_dict("records")


def write_exact_analysis(
    result: ExactAnalysisResult,
    output_dir: str | Path,
    *,
    context: Any = None,
    role: str | None = None,
    prefix: str | None = None,
    config: Any = None,
    seeds: Sequence[int] | None = None,
    source_csv: str | None = None,
    development_root: str | Path = s9_paths.S9_DEVELOPMENT_DIR,
    confirmatory_root: str | Path = s9_paths.RESULTS_V4_DIR,
    overwrite: bool = False,
) -> dict[str, Path]:
    """Write all six exact outputs, each followed by its sibling Manifest."""
    output_path = Path(output_dir)
    resolved_role = role or result.role
    resolved_prefix = prefix or result.prefix
    source = result.source_csv if source_csv is None else source_csv
    filenames = result.filenames(resolved_prefix)
    columns_by_key = {
        "cell_status": S9_EXACT_CELL_STATUS_COLUMNS,
        "dropped_sizes": S9_EXACT_DROPPED_SIZE_COLUMNS,
        "status_events": S9_EXACT_STATUS_EVENT_COLUMNS,
        "runtime": S9_EXACT_RUNTIME_COLUMNS,
        "gap_summary": S9_EXACT_GAP_SUMMARY_COLUMNS,
        "b5_reference_identity": S9_B5_REFERENCE_IDENTITY_COLUMNS,
    }
    written: dict[str, Path] = {}
    for key, frame in result.as_frames().items():
        columns = columns_by_key[key]
        relative_name = filenames[key]
        rows = _frame_rows(frame, columns)
        target_path = (
            Path(context.run_dir) / "exact" / relative_name
            if context is not None
            else output_path / relative_name
        )
        if target_path.exists() and not overwrite:
            # Result files are append-only.  A re-run of the same analysis may
            # reproduce an identical file (the runner already writes status
            # events), but differing content must never be silently replaced.
            expected_text = pd.DataFrame(
                list(rows), columns=list(columns)
            ).to_csv(index=False)
            try:
                existing_text = target_path.read_text(encoding="utf-8")
            except OSError as exc:
                raise ExactAnalysisError(
                    f"cannot read existing exact output {target_path}: {exc}"
                ) from exc
            if existing_text != expected_text:
                raise ExactAnalysisError(
                    "refusing to overwrite existing exact output with "
                    f"different content: {target_path}"
                )
            written[key] = target_path
            continue
        if context is not None:
            path = context.write_result_csv(
                Path("exact") / relative_name,
                rows,
                columns,
                config_id=(
                    str(frame["config_id"].iloc[0])
                    if not frame.empty and "config_id" in frame.columns
                    else context.spec.config_id
                ),
                method_ids=tuple(
                    dict.fromkeys(
                        frame["method"].tolist()
                        if "method" in frame.columns
                        else ()
                    )
                ),
                sources=(source,) if source else (),
                row_filter=(
                    "configured seed frame left-joined to B5 raw rows, "
                    "solve-time status events, and failures"
                ),
                derivation=(
                    "one B5SolveRecord per configured seed; gaps derived "
                    "from Evaluator formed_count/quality"
                ),
                overwrite=overwrite,
            )
        else:
            extra = {
                "experiment": "S9D" if resolved_role == "development" else "S9C",
                "config_id": (
                    str(frame["config_id"].iloc[0])
                    if not frame.empty and "config_id" in frame.columns
                    else ""
                ),
                "method_ids": list(
                    dict.fromkeys(
                        frame["method"].tolist()
                        if "method" in frame.columns
                        else ()
                    )
                ),
                "seed_role": resolved_role,
                "evidence_status": (
                    "development-only"
                    if resolved_role == "development"
                    else "confirmatory"
                ),
                "source_csv": [source] if source else [],
                "row_filter": (
                    "configured seed frame left-joined to B5 raw rows, "
                    "solve-time status events, and failures"
                ),
                "derivation": (
                    "one B5SolveRecord per configured seed; gaps derived "
                    "from Evaluator formed_count/quality"
                ),
                "analysis_script_sha256": {
                    "evaluation/s9/analyze_exact.py": _analysis_script_sha256()
                },
                "quantile_method": QUANTILE_METHOD,
            }
            path = write_s9_csv(
                output_path / relative_name,
                rows,
                columns,
                role=resolved_role,
                config=config,
                seeds=seeds,
                sources=(source,) if source else (),
                extra=extra,
                development_root=development_root,
                confirmatory_root=confirmatory_root,
                overwrite=overwrite,
            )
        written[key] = path
    return written


def run_exact_analysis(
    raw: Any,
    *,
    seed_frame: Any = None,
    config: Any = None,
    config_ids: Sequence[str] | None = None,
    seeds: Sequence[int] | None = None,
    status_events: Any = None,
    failures: Any = None,
    methods: Sequence[str] | None = None,
    role: str | None = None,
    development: bool | None = None,
    source_csv: str = "",
    strict: bool = True,
    output_dir: str | Path | None = None,
    run_dir: str | Path | None = None,
    context: Any = None,
    prefix: str | None = None,
    development_root: str | Path = s9_paths.S9_DEVELOPMENT_DIR,
    confirmatory_root: str | Path = s9_paths.RESULTS_V4_DIR,
    overwrite: bool = False,
) -> ExactAnalysisResult:
    """Analyze and, when an output location is supplied, write all outputs."""
    result = analyze_exact(
        raw,
        seed_frame=seed_frame,
        config=config,
        config_ids=config_ids,
        seeds=seeds,
        status_events=status_events,
        failures=failures,
        methods=methods,
        role=role,
        development=development,
        source_csv=source_csv,
        strict=strict,
    )
    destination = output_dir
    if destination is None and run_dir is not None:
        destination = Path(run_dir) / "exact"
    if destination is None and context is not None:
        destination = Path(context.run_dir) / "exact"
    if destination is not None:
        write_exact_analysis(
            result,
            destination,
            context=context,
            role=role,
            prefix=prefix,
            config=config,
            seeds=seeds,
            source_csv=source_csv,
            development_root=development_root,
            confirmatory_root=confirmatory_root,
            overwrite=overwrite,
        )
    return result


def analyze_run_directory(
    run_dir: str | Path,
    *,
    config: Any = None,
    seed_frame: Any = None,
    role: str | None = None,
    development: bool | None = None,
    prefix: str | None = None,
    context: Any = None,
    write: bool = True,
    development_root: str | Path = s9_paths.S9_DEVELOPMENT_DIR,
    confirmatory_root: str | Path = s9_paths.RESULTS_V4_DIR,
) -> ExactAnalysisResult:
    """Load one run's exact raw/status/failure CSVs and analyze them."""
    run_path = Path(run_dir)
    resolved_prefix = prefix
    if resolved_prefix is None:
        dev_raw = run_path / "exact" / "s9d_exact_raw.csv"
        conf_raw = run_path / "exact" / "s9c_exact_raw.csv"
        if dev_raw.is_file() and not conf_raw.is_file():
            resolved_prefix = "s9d"
        elif conf_raw.is_file() and not dev_raw.is_file():
            resolved_prefix = "s9c"
        else:
            resolved_prefix = (
                "s9d" if (role or "development").startswith("dev") else "s9c"
            )
    raw_path = run_path / "exact" / f"{resolved_prefix}_exact_raw.csv"
    events_path = (
        run_path / "exact" / f"{resolved_prefix}_exact_status_events.csv"
    )
    failures_path = run_path / "failures.csv"
    result = analyze_exact(
        raw_path,
        config=config,
        seed_frame=seed_frame,
        status_events=events_path if events_path.is_file() else None,
        failures=failures_path if failures_path.is_file() else None,
        role=role,
        development=development,
        source_csv=f"exact/{resolved_prefix}_exact_raw.csv",
    )
    if write:
        write_exact_analysis(
            result,
            run_path / "exact",
            context=context,
            role=role,
            prefix=resolved_prefix,
            config=config,
            source_csv=f"exact/{resolved_prefix}_exact_raw.csv",
            development_root=development_root,
            confirmatory_root=confirmatory_root,
        )
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="S9 exact-cell analysis")
    parser.add_argument("--run-dir", required=True, help="S9 run directory")
    parser.add_argument(
        "--config",
        default=None,
        help="S9 config TOML supplying the configured seed frame",
    )
    parser.add_argument(
        "--role",
        default="development",
        choices=("development", "confirmatory"),
        help="seed role (development exact grids have no D18 drop)",
    )
    parser.add_argument("--prefix", default=None, help="s9d or s9c")
    args = parser.parse_args(argv)

    try:
        analyze_run_directory(
            args.run_dir,
            config=args.config,
            role=args.role,
            prefix=args.prefix,
            write=True,
        )
    except (ExactAnalysisError, OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 6
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())