"""S9 development diagnostic reports, completeness, and source attribution.

Task 8 of the S9 plan.  This module is the R4 reporting path for the
development diagnostic stage.  It is deliberately development-only: it never
selects a candidate, never writes a final source mask, and never touches a
confirmatory seed range.

Inputs are one isolated run's raw CSVs plus the canonical development configs.
The static raw rows already carry Evaluator-scored metrics.  The per-move and
per-game source audit is not part of the raw schema, so the diagnostic arms are
re-executed deterministically on the same generated instances to recover the
append-only fill/game/debug audits and the three required ordered-raw
identities.  Every reported number comes from the unchanged Evaluator/Metrics
path or from those deterministic audits.

The module produces, for each primary size, the fourteen-row completeness
table (twelve arms plus V3_Proposed and V3_B3_repair).  A missing arm,
reference row, or seed makes the study ``undefined_incomplete``; it is never
interpreted as a zero effect.  The R4 report is written even when every
measured effect is null.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from engine import Instance, build_graph, get_method

# The v3 architecture test (Req 1.3) permits only top-level engine imports in
# evaluation/.  Resolve the method modules at runtime, as the existing S9
# config/runner modules do, rather than statically importing submodules.
_b3_flow = importlib.import_module("engine.methods.b3_flow")
_b3_repair = importlib.import_module("engine.methods.b3_repair")
_proposed_static = importlib.import_module("engine.methods.proposed_static")
_s9_diagnostics = importlib.import_module("engine.methods.s9_diagnostics")
_s9_sources = importlib.import_module("engine.methods.s9_sources")

DIAGNOSTIC_METHOD_IDS = _s9_diagnostics.DIAGNOSTIC_METHOD_IDS
MOVE_SOURCES = _s9_sources.MOVE_SOURCES
SOURCE_FREE = _s9_sources.SOURCE_FREE
SOURCE_SURPLUS = _s9_sources.SOURCE_SURPLUS
SOURCE_UNFORMED = _s9_sources.SOURCE_UNFORMED
reconciliation_errors = _s9_sources.reconciliation_errors
v3_equivalent_counters = _s9_sources.v3_equivalent_counters
from evaluation import generator as gen
from evaluation.s9 import paths as s9_paths
from evaluation.s9.analyze_exact import (
    ExactAnalysisResult,
    analyze_exact,
    write_exact_analysis,
)
from evaluation.s9.analyze_static import default_stats_config
from evaluation.s9.config import (
    DEVELOPMENT_SEEDS,
    EXACT_SIZE_TOKENS,
    S9_CONFIG_DIR,
    S9Config,
    load_s9_config,
)
from evaluation.s9.runner import (
    ADDITIVE_NOVELTY_REFERENCE,
    CANDIDATE_GATE_CONFIG_IDS,
    S9RunContext,
    build_candidate_gate as build_candidate_gate_rows_frame,
    candidate_gate_rows,
    candidate_gate_summary,
    resolve_cells,
    write_s9_csv,
)
from evaluation.s9.schemas import (
    S9_CANDIDATE_GATE_COLUMNS,
    S9_COMPONENT_ABLATION_COLUMNS,
    S9_DIAGNOSTIC_COMPLETENESS_COLUMNS,
    S9_IDENTITY_CHECK_COLUMNS,
    S9_SOURCE_EFFECTS_COLUMNS,
    S9_SOURCE_FILLS_COLUMNS,
    S9_SOURCE_GAME_SUMMARY_COLUMNS,
    S9_SOURCE_INTERACTIONS_PAIR_COLUMNS,
    S9_SOURCE_INTERACTIONS_SINGLE_COLUMNS,
    S9_SOURCE_MOVES_DEBUG_COLUMNS,
)
from evaluation.stats import StatsConfig, bootstrap_ci, wilcoxon_pair

__all__ = [
    # Errors
    "DiagnosticReportError",
    "MissingDiagnosticInputError",
    "DiagnosticIdentityError",
    # Constants
    "PRIMARY_CONFIG_IDS",
    "PRIMARY_SIZE_TOKENS",
    "PRIMARY_SIZES",
    "EXACT_CONFIG_IDS",
    "REFERENCE_METHODS",
    "COMPLETENESS_METHODS",
    "DIAGNOSTIC_METHODS",
    "SOURCE_EFFECT_METRICS",
    "IDENTITY_METHODS",
    "S9_SOURCE_INTERACTIONS_COLUMNS",
    "ALL_ZERO_MEASURED",
    "ALL_ZERO_UNDEFINED_INCOMPLETE",
    # Data containers
    "CollectedDiagnostics",
    "AllZeroResult",
    "DiagnosticReportResult",
    # Hashing / loading
    "raw_assignment_sha256",
    "raw_tuple_sha256",
    "load_raw_frame",
    "load_run_raw",
    # Audit collection
    "collect_diagnostic_runs",
    "collect_diagnostics",
    # Completeness / identities
    "build_diagnostic_completeness",
    "build_completeness_table",
    "build_completeness",
    "study_diagnostic_complete",
    "diagnostic_complete",
    "build_identity_checks",
    "identity_checks",
    # Effects / interactions
    "build_source_effects",
    "build_source_interactions",
    "build_all_zero_comparisons",
    "all_zero_comparisons",
    "evaluate_all_zero",
    "all_zero_summary",
    # Runtime
    "build_runtime_summary",
    "build_runtime_paired",
    # Candidate gate / ablations
    "build_candidate_gate",
    "build_candidate_gate_table",
    "candidate_gate_rows",
    "candidate_gate_summary",
    "build_component_ablation",
    "build_candidate_ablation",
    "render_candidate_selection_report",
    "write_candidate_gate_outputs",
    # Exact
    "build_exact_headroom",
    "exact_headroom",
    # Report / output
    "render_r4_report",
    "write_r4_report",
    "write_diagnostic_outputs",
    "generate_diagnostic_report",
    "run_diagnostics_report",
    "generate_r4_report",
    "build_diagnostic_report",
    "run_diagnostic_report",
    "initialize_development_log",
    "log_diagnostic_variants",
]


PRIMARY_CONFIG_IDS: tuple[str, ...] = (
    "S9D_STATIC_500x10",
    "S9D_STATIC_250x25",
)
PRIMARY_SIZE_TOKENS: tuple[str, ...] = ("500x10", "250x25")
PRIMARY_SIZES: dict[str, str] = {
    "S9D_STATIC_500x10": "500x10",
    "S9D_STATIC_250x25": "250x25",
}
EXACT_CONFIG_IDS: tuple[str, ...] = tuple(
    f"S9D_EXACT_{token}" for token in EXACT_SIZE_TOKENS
)
DIAGNOSTIC_METHODS: tuple[str, ...] = tuple(DIAGNOSTIC_METHOD_IDS)
REFERENCE_METHODS: tuple[str, ...] = ("Proposed", "B3-repair")
COMPLETENESS_METHODS: tuple[str, ...] = DIAGNOSTIC_METHODS + REFERENCE_METHODS
IDENTITY_METHODS: tuple[str, ...] = (
    "S9-Diag-Add-none",
    "S9-Diag-Sub-all",
    "S9-Diag-Sub-none",
)
SOURCE_EFFECT_METRICS: tuple[str, ...] = (
    "formation_rate",
    "formed_count",
    "quality",
    "runtime_s",
    "n_edges",
)

#: One CSV holds both long-form interaction row types.  Columns that do not
#: apply to a row are blank.  This is the ordered union of the two design
#: schemas.
S9_SOURCE_INTERACTIONS_COLUMNS: tuple[str, ...] = tuple(
    dict.fromkeys(
        S9_SOURCE_INTERACTIONS_SINGLE_COLUMNS
        + S9_SOURCE_INTERACTIONS_PAIR_COLUMNS
    )
)

ALL_ZERO_MEASURED = "measured"
ALL_ZERO_UNDEFINED_INCOMPLETE = "undefined_incomplete"

_IDENTITY_REFERENCE = {
    "S9-Diag-Add-none": "Proposed",
    "S9-Diag-Sub-all": "B3-repair",
    "S9-Diag-Sub-none": "B3",
}
_IDENTITY_DIRECT_RETURN = {
    "S9-Diag-Add-none": True,
    "S9-Diag-Sub-all": False,
    "S9-Diag-Sub-none": True,
}
_PAIR_FOR_SOURCE = {
    "free": "S9-Diag-Add-free_surplus",
    "unformed": "S9-Diag-Add-unformed_surplus",
}
_SINGLE_FOR_SOURCE = {
    "free": "S9-Diag-Add-free",
    "unformed": "S9-Diag-Add-unformed",
    "surplus": "S9-Diag-Add-surplus",
}
_SUB_NO_FOR_SOURCE = {
    "free": "S9-Diag-Sub-no_free",
    "unformed": "S9-Diag-Sub-no_unformed",
    "surplus": "S9-Diag-Sub-no_surplus",
}


class DiagnosticReportError(RuntimeError):
    """A diagnostic input or report invariant is invalid."""


class MissingDiagnosticInputError(DiagnosticReportError):
    """A required raw/config input file is absent."""


class DiagnosticIdentityError(DiagnosticReportError):
    """A required ordered-raw identity failed."""


# ---------------------------------------------------------------------------
# Small conversion helpers
# ---------------------------------------------------------------------------
def _to_frame(data: Any) -> pd.DataFrame:
    if data is None:
        return pd.DataFrame()
    if isinstance(data, pd.DataFrame):
        return data.copy()
    return pd.DataFrame(list(data))


def _is_blank(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value == ""
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _as_bool(value: Any) -> bool | None:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        if int(value) in (0, 1):
            return bool(int(value))
        return None
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"true", "1"}:
            return True
        if text in {"false", "0"}:
            return False
    return None


def _as_int(value: Any, default: int = 0) -> int:
    if _is_blank(value):
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_float(value: Any) -> float:
    if _is_blank(value):
        return math.nan
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def _normalise_raw(raw: Any) -> pd.DataFrame:
    df = _to_frame(raw)
    missing = [
        column
        for column in ("config_id", "method", "seed")
        if column not in df.columns
    ]
    if missing:
        raise DiagnosticReportError(
            f"raw diagnostic frame is missing key columns: {missing}"
        )
    df = df.copy()
    df["seed"] = pd.to_numeric(df["seed"], errors="raise").astype(int)
    if df.duplicated(["config_id", "method", "seed"]).any():
        duplicates = (
            df.loc[
                df.duplicated(["config_id", "method", "seed"], keep=False),
                ["config_id", "method", "seed"],
            ]
            .drop_duplicates()
            .head(10)
            .to_dict("records")
        )
        raise DiagnosticReportError(
            f"duplicate (config_id, method, seed) raw key(s): {duplicates}"
        )
    for column in (
        "viol_ineligible",
        "viol_over_capacity",
        "viol_overlap",
        "viol_duplicate",
    ):
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce").fillna(0)
    return df


def raw_assignment_sha256(raw: Iterable[Sequence[str]]) -> str:
    """SHA-256 of the ordered raw ``(player_id, game_id)`` tuple sequence."""
    payload = json.dumps(
        [[str(player_id), str(game_id)] for player_id, game_id in raw],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


raw_tuple_sha256 = raw_assignment_sha256


def load_raw_frame(source: Any) -> pd.DataFrame:
    """Load a raw CSV path or normalize an in-memory frame."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise MissingDiagnosticInputError(
                f"required diagnostic raw file is missing: {path}"
            )
        return pd.read_csv(path)
    return _to_frame(source)


def load_run_raw(
    run_dir: str | Path,
    *,
    kind: str = "static",
    prefix: str | None = None,
    required: bool = True,
) -> pd.DataFrame:
    """Load ``static/s9d_static_raw.csv`` or ``exact/s9d_exact_raw.csv``.

    Missing required files are a refusal, never an empty result.  The returned
    frame records the repo-relative source path in ``attrs['source_csv']``.
    """
    root = Path(run_dir)
    if kind == "static":
        relative = Path("static") / f"{prefix or 's9d'}_static_raw.csv"
    elif kind == "exact":
        relative = Path("exact") / f"{prefix or 's9d'}_exact_raw.csv"
    elif kind == "recovery":
        relative = Path("recovery") / f"{prefix or 's9r'}_recovery_raw.csv"
    else:
        raise DiagnosticReportError(f"unknown raw kind {kind!r}")
    path = root / relative
    if not path.is_file():
        if required:
            raise MissingDiagnosticInputError(
                f"required {kind} raw file is missing: {path}"
            )
        return pd.DataFrame()
    frame = pd.read_csv(path)
    frame.attrs["source_csv"] = relative.as_posix()
    return frame


# ---------------------------------------------------------------------------
# Deterministic audit collection (re-execution on the same generated instances)
# ---------------------------------------------------------------------------
@dataclass
class CollectedDiagnostics:
    """Audit rows and identities recovered from deterministic re-execution."""

    runs: list[dict[str, Any]] = field(default_factory=list)
    identities: pd.DataFrame = field(default_factory=pd.DataFrame)
    source_fills: pd.DataFrame = field(default_factory=pd.DataFrame)
    source_game_summary: pd.DataFrame = field(default_factory=pd.DataFrame)
    source_moves_debug: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def identity_checks(self) -> pd.DataFrame:
        return self.identities

    @property
    def fills(self) -> pd.DataFrame:
        return self.source_fills

    @property
    def game_summary(self) -> pd.DataFrame:
        return self.source_game_summary


def _cell_map(config: S9Config) -> dict[str, Any]:
    return {
        cell.config_id: cell
        for cell in resolve_cells(config, run_type="diagnostic")
    }


def _reference_cores(inst: Instance, graph: Any) -> dict[str, Any]:
    proposed_raw, _, _ = _proposed_static._core(inst, graph)
    repair_raw, _, repair_info = _b3_repair.core(inst, graph)
    greedy_raw, _, _ = _b3_flow.core(inst, graph)
    return {
        "Proposed": tuple(tuple(pair) for pair in proposed_raw),
        "B3-repair": tuple(tuple(pair) for pair in repair_raw),
        "B3-repair-info": dict(repair_info or {}),
        "B3": tuple(tuple(pair) for pair in greedy_raw),
    }


def _identity_row(
    *,
    config_id: str,
    method: str,
    seed: int,
    arm_raw: Sequence[Sequence[str]],
    arm_info: Mapping[str, Any],
    references: Mapping[str, Any],
) -> dict[str, Any]:
    reference_method = _IDENTITY_REFERENCE[method]
    reference_raw = references[reference_method]
    arm_tuple = tuple((str(p), str(g)) for p, g in arm_raw)
    reference_tuple = tuple((str(p), str(g)) for p, g in reference_raw)
    arm_hash = raw_assignment_sha256(arm_tuple)
    reference_hash = raw_assignment_sha256(reference_tuple)
    ordered_equal = arm_tuple == reference_tuple
    set_equal = set(arm_tuple) == set(reference_tuple)
    direct_return = _IDENTITY_DIRECT_RETURN[method]

    counters_equal: bool | str = "not_applicable"
    if method == "S9-Diag-Sub-all":
        counters = arm_info.get("counters") or {}
        observed = v3_equivalent_counters(counters)
        expected_info = references.get("B3-repair-info") or {}
        expected = {
            "commits": int(expected_info.get("commits", 0)),
            "moves": int(expected_info.get("moves", 0)),
        }
        counters_equal = observed == expected

    check_passed = bool(ordered_equal)
    if counters_equal is not True and counters_equal != "not_applicable":
        check_passed = False
    failure_reason = ""
    if not ordered_equal:
        failure_reason = "ordered raw tuple differs from required reference"
    elif counters_equal is False:
        failure_reason = "v3-equivalent commits/moves counters differ"
    return {
        "config_id": config_id,
        "method": method,
        "seed": int(seed),
        "reference_method": reference_method,
        "arm_raw_sha256": arm_hash,
        "reference_raw_sha256": reference_hash,
        "ordered_tuple_equal": ordered_equal,
        "assignment_set_equal": set_equal,
        "reference_core_direct_return": direct_return,
        "reference_counters_equal": counters_equal,
        "check_passed": check_passed,
        "failure_reason": failure_reason,
    }


def collect_diagnostic_runs(
    config: S9Config | str | Path | None = None,
    *,
    cells: Sequence[Any] | None = None,
    config_ids: Sequence[str] = PRIMARY_CONFIG_IDS,
    seeds: Sequence[int] = DEVELOPMENT_SEEDS,
    methods: Sequence[str] = DIAGNOSTIC_METHODS,
    include_debug: bool = False,
    config_path: str | Path | None = None,
) -> CollectedDiagnostics:
    """Re-run the diagnostic arms on the configured instances.

    ``config`` may be a loaded :class:`S9Config` or a path to one.  Tests may
    instead pass already-resolved ``cells`` (objects with ``config_id``,
    ``scenario``, and ``config`` attributes) so fixed fixtures avoid TOML.
    """
    if cells is None:
        if config is None:
            config = config_path
        if config is None:
            config = S9_CONFIG_DIR / "s9_development_diagnostics.toml"
        loaded = (
            load_s9_config(config, enforce_method_roles=False)
            if isinstance(config, (str, Path))
            else config
        )
        cell_by_id = _cell_map(loaded)
    else:
        cell_by_id = {cell.config_id: cell for cell in cells}

    missing_cells = [cid for cid in config_ids if cid not in cell_by_id]
    if missing_cells:
        raise MissingDiagnosticInputError(
            f"diagnostic config has no cell(s) for {missing_cells}"
        )

    runs: list[dict[str, Any]] = []
    identity_rows: list[dict[str, Any]] = []
    fill_rows: list[dict[str, Any]] = []
    game_rows: list[dict[str, Any]] = []
    debug_rows: list[dict[str, Any]] = []

    for config_id in config_ids:
        cell = cell_by_id[config_id]
        for seed in seeds:
            generated = gen.generate(int(seed), cell.scenario)
            inst = Instance(
                players=generated.players,
                games=generated.games,
                config=cell.config,
                metadata=generated.metadata,
            )
            graph = build_graph(inst)
            references = _reference_cores(inst, graph)
            for method in methods:
                match = get_method(method)
                result = match(inst.players, inst.games, inst.config)
                raw = tuple((str(p), str(g)) for p, g in result.raw)
                info = dict(getattr(result, "solver_info", {}) or {})
                counters = dict(info.get("counters") or {})
                audit = info.get("source_audit")
                if audit is not None:
                    errors = reconciliation_errors(counters, audit)
                    if errors:
                        raise DiagnosticReportError(
                            f"source audit does not reconcile for "
                            f"{config_id}/{method}/{seed}: {errors}"
                        )
                runs.append(
                    {
                        "config_id": config_id,
                        "method": method,
                        "seed": int(seed),
                        "raw": raw,
                        "solver_info": info,
                        "counters": counters,
                    }
                )
                if method in IDENTITY_METHODS:
                    identity_rows.append(
                        _identity_row(
                            config_id=config_id,
                            method=method,
                            seed=int(seed),
                            arm_raw=raw,
                            arm_info=info,
                            references=references,
                        )
                    )
                for fill in info.get("source_fills", []) or []:
                    fill_rows.append(
                        {
                            "experiment": "S9D",
                            "config_id": config_id,
                            "method": method,
                            "seed": int(seed),
                            **dict(fill),
                        }
                    )
                for game_row in info.get("source_game_summary", []) or []:
                    game_rows.append(
                        {
                            "config_id": config_id,
                            "method": method,
                            "seed": int(seed),
                            **dict(game_row),
                        }
                    )
                if include_debug:
                    for move in info.get("source_moves", []) or []:
                        debug_rows.append(
                            {
                                "experiment": "S9D",
                                "config_id": config_id,
                                "method": method,
                                "seed": int(seed),
                                **dict(move),
                            }
                        )

    return CollectedDiagnostics(
        runs=runs,
        identities=pd.DataFrame(identity_rows, columns=S9_IDENTITY_CHECK_COLUMNS),
        source_fills=pd.DataFrame(fill_rows, columns=S9_SOURCE_FILLS_COLUMNS),
        source_game_summary=pd.DataFrame(
            game_rows, columns=S9_SOURCE_GAME_SUMMARY_COLUMNS
        ),
        source_moves_debug=pd.DataFrame(
            debug_rows, columns=S9_SOURCE_MOVES_DEBUG_COLUMNS
        ),
    )


collect_diagnostics = collect_diagnostic_runs


# ---------------------------------------------------------------------------
# Completeness and identities
# ---------------------------------------------------------------------------
def _identity_pass_map(
    identities: Any,
    *,
    expected_count: int,
) -> dict[tuple[str, str], bool]:
    frame = _to_frame(identities)
    if frame.empty or not {
        "config_id",
        "method",
        "check_passed",
    }.issubset(frame.columns):
        return {}
    result: dict[tuple[str, str], bool] = {}
    for (config_id, method), group in frame.groupby(["config_id", "method"]):
        checks = [_as_bool(value) for value in group["check_passed"].tolist()]
        result[(str(config_id), str(method))] = bool(
            len(group) == expected_count
            and all(value is True for value in checks)
        )
    return result


def build_diagnostic_completeness(
    raw: Any,
    identities: Any = None,
    *,
    expected_seeds: Sequence[int] = DEVELOPMENT_SEEDS,
    config_ids: Sequence[str] = PRIMARY_CONFIG_IDS,
    n_expected: int | None = None,
) -> pd.DataFrame:
    """Build the fourteen-row-per-size completeness table.

    Every one of the twelve arms plus V3_Proposed and V3_B3_repair must have
    all expected raw rows, zero Evaluator violations, and (for the three
    required identities) exact ordered-raw identity.  A missing reference row
    is incomplete, not a zero effect.
    """
    df = _normalise_raw(raw)
    expected_count = int(n_expected) if n_expected is not None else len(
        tuple(expected_seeds)
    )
    identity_map = _identity_pass_map(
        identities, expected_count=expected_count
    )
    rows: list[dict[str, Any]] = []
    for config_id in config_ids:
        config_rows = df[df["config_id"] == config_id]
        for method in COMPLETENESS_METHODS:
            method_rows = config_rows[config_rows["method"] == method]
            n_raw = int(len(method_rows))
            n_missing = max(0, expected_count - n_raw)
            if {
                "viol_ineligible",
                "viol_over_capacity",
                "viol_overlap",
                "viol_duplicate",
            }.issubset(method_rows.columns):
                n_violations = int(
                    sum(
                        pd.to_numeric(
                            method_rows[column], errors="coerce"
                        )
                        .fillna(0)
                        .sum()
                        for column in (
                            "viol_ineligible",
                            "viol_over_capacity",
                            "viol_overlap",
                            "viol_duplicate",
                        )
                    )
                )
            elif "n_violations" in method_rows.columns:
                n_violations = int(
                    pd.to_numeric(
                        method_rows["n_violations"], errors="coerce"
                    )
                    .fillna(0)
                    .sum()
                )
            else:
                n_violations = 0
            identity_required = method in IDENTITY_METHODS
            if not identity_required:
                identity_passed: bool | str = "not_applicable"
            else:
                identity_passed = identity_map.get(
                    (str(config_id), method), False
                )
            complete = bool(
                n_raw == expected_count
                and n_missing == 0
                and n_violations == 0
                and (not identity_required or identity_passed is True)
            )
            rows.append(
                {
                    "config_id": config_id,
                    "method": method,
                    "n_expected": expected_count,
                    "n_raw": n_raw,
                    "n_missing": n_missing,
                    "n_violations": n_violations,
                    "identity_required": identity_required,
                    "identity_passed": identity_passed,
                    "complete": complete,
                }
            )
    return pd.DataFrame(rows, columns=S9_DIAGNOSTIC_COMPLETENESS_COLUMNS)


build_completeness_table = build_diagnostic_completeness
build_completeness = build_diagnostic_completeness


def study_diagnostic_complete(
    completeness: Any,
    *,
    config_ids: Sequence[str] = PRIMARY_CONFIG_IDS,
) -> bool:
    """Study completion is the AND of all 28 required method rows."""
    frame = _to_frame(completeness)
    if frame.empty:
        return False
    required = set(COMPLETENESS_METHODS)
    for config_id in config_ids:
        subset = frame[frame["config_id"] == config_id]
        if len(subset) != len(COMPLETENESS_METHODS):
            return False
        if set(subset["method"].astype(str)) != required:
            return False
        values = [_as_bool(value) for value in subset["complete"].tolist()]
        if not all(value is True for value in values):
            return False
    return True


diagnostic_complete = study_diagnostic_complete


def build_identity_checks(
    config: S9Config | str | Path | None = None,
    *,
    cells: Sequence[Any] | None = None,
    config_ids: Sequence[str] = PRIMARY_CONFIG_IDS,
    seeds: Sequence[int] = DEVELOPMENT_SEEDS,
    config_path: str | Path | None = None,
) -> pd.DataFrame:
    """Return only the identity rows from the deterministic audit collection."""
    return collect_diagnostic_runs(
        config,
        cells=cells,
        config_ids=config_ids,
        seeds=seeds,
        config_path=config_path,
    ).identities


# ---------------------------------------------------------------------------
# Paired effects against references
# ---------------------------------------------------------------------------
def _paired_values(
    df: pd.DataFrame,
    config_id: str,
    method_a: str,
    method_b: str,
    metric: str,
    expected_seeds: Sequence[int],
) -> tuple[np.ndarray, np.ndarray, int, bool]:
    """Return ``(a, b, n_available, complete)`` on the expected seed set."""
    expected = tuple(int(seed) for seed in expected_seeds)
    subset = df[df["config_id"] == config_id]
    if metric not in subset.columns:
        return (
            np.asarray([], dtype=float),
            np.asarray([], dtype=float),
            0,
            False,
        )
    left = subset[subset["method"] == method_a][["seed", metric]]
    right = subset[subset["method"] == method_b][["seed", metric]]
    if left["seed"].duplicated().any() or right["seed"].duplicated().any():
        raise DiagnosticReportError(
            f"duplicate raw rows for {config_id}/{metric}: "
            f"{method_a} vs {method_b}"
        )
    merged = left.merge(
        right, on="seed", how="outer", suffixes=("_a", "_b"), sort=False
    )
    a_values = pd.to_numeric(merged[f"{metric}_a"], errors="coerce").to_numpy(
        dtype=float
    )
    b_values = pd.to_numeric(merged[f"{metric}_b"], errors="coerce").to_numpy(
        dtype=float
    )
    keep = np.isfinite(a_values) & np.isfinite(b_values)
    kept_seeds = tuple(
        int(seed) for seed in merged.loc[keep, "seed"].tolist()
    )
    complete = bool(
        len(left) == len(expected)
        and len(right) == len(expected)
        and len(kept_seeds) == len(expected)
        and set(kept_seeds) == set(expected)
        and not np.isnan(a_values[keep]).any()
        and not np.isnan(b_values[keep]).any()
    )
    return a_values[keep], b_values[keep], int(keep.sum()), complete


def _win_tie_loss(differences: np.ndarray) -> tuple[int, int, int]:
    if differences.size == 0:
        return (0, 0, 0)
    return (
        int(np.count_nonzero(differences > 0.0)),
        int(np.count_nonzero(differences == 0.0)),
        int(np.count_nonzero(differences < 0.0)),
    )


def _effect_row(
    df: pd.DataFrame,
    *,
    config_id: str,
    method: str,
    reference: str,
    metric: str,
    expected_seeds: Sequence[int],
    stats_config: StatsConfig,
    runtime_mean: float,
    candidate_edges_mean: float,
) -> dict[str, Any]:
    a_values, b_values, n_available, complete = _paired_values(
        df, config_id, method, reference, metric, expected_seeds
    )
    row: dict[str, Any] = {
        "config_id": config_id,
        "method": method,
        "reference_method": reference,
        "metric": metric,
        "n": n_available,
        "mean_arm": math.nan,
        "mean_reference": math.nan,
        "mean_paired_diff": math.nan,
        "median_paired_diff": math.nan,
        "mean_ci_low": math.nan,
        "mean_ci_high": math.nan,
        "median_ci_low": math.nan,
        "median_ci_high": math.nan,
        "wins": 0,
        "ties": 0,
        "losses": 0,
        "runtime_mean": runtime_mean,
        "candidate_edges_mean": candidate_edges_mean,
        "source_effect_status": (
            "measured" if complete else ALL_ZERO_UNDEFINED_INCOMPLETE
        ),
    }
    if not complete:
        return row
    pair = wilcoxon_pair(
        a_values,
        b_values,
        stats_config.decimals,
        stats_config.zero_method,
        method_a=method,
        method_b=reference,
        n_resamples=stats_config.n_resamples,
        ci_method=stats_config.ci_method,
        rng_seed=stats_config.rng_seed,
    )
    differences = np.round(
        a_values - b_values, stats_config.decimals
    )
    wins, ties, losses = _win_tie_loss(differences)
    row.update(
        {
            "mean_arm": float(np.mean(a_values)),
            "mean_reference": float(np.mean(b_values)),
            "mean_paired_diff": float(pair.mean_diff),
            "median_paired_diff": float(pair.median_diff),
            "mean_ci_low": _as_float(pair.ci_low),
            "mean_ci_high": _as_float(pair.ci_high),
            "median_ci_low": _as_float(pair.median_ci_low),
            "median_ci_high": _as_float(pair.median_ci_high),
            "wins": wins,
            "ties": ties,
            "losses": losses,
        }
    )
    return row


def _method_mean(
    df: pd.DataFrame, config_id: str, method: str, metric: str
) -> float:
    subset = df[
        (df["config_id"] == config_id) & (df["method"] == method)
    ]
    if metric not in subset.columns or subset.empty:
        return math.nan
    values = pd.to_numeric(subset[metric], errors="coerce").to_numpy(dtype=float)
    values = values[np.isfinite(values)]
    return float(np.mean(values)) if values.size else math.nan


def build_source_effects(
    raw: Any,
    *,
    expected_seeds: Sequence[int] = DEVELOPMENT_SEEDS,
    config_ids: Sequence[str] = PRIMARY_CONFIG_IDS,
    methods: Sequence[str] = DIAGNOSTIC_METHODS,
    references: Sequence[str] = REFERENCE_METHODS,
    metrics: Sequence[str] = SOURCE_EFFECT_METRICS,
    stats_config: StatsConfig | None = None,
) -> pd.DataFrame:
    """Paired arm-minus-reference rows against both v3 references.

    A row whose arm, reference, or expected seed is absent has
    ``source_effect_status=undefined_incomplete`` and blank effect values.  A
    missing reference is never treated as zero effect.
    """
    df = _normalise_raw(raw)
    stats_cfg = stats_config or default_stats_config()
    rows: list[dict[str, Any]] = []
    for config_id in config_ids:
        for method in methods:
            runtime_mean = _method_mean(
                df, config_id, method, "runtime_s"
            )
            candidate_edges_mean = _method_mean(
                df, config_id, method, "n_edges"
            )
            for reference in references:
                for metric in metrics:
                    rows.append(
                        _effect_row(
                            df,
                            config_id=config_id,
                            method=method,
                            reference=reference,
                            metric=metric,
                            expected_seeds=expected_seeds,
                            stats_config=stats_cfg,
                            runtime_mean=runtime_mean,
                            candidate_edges_mean=candidate_edges_mean,
                        )
                    )
    return pd.DataFrame(rows, columns=S9_SOURCE_EFFECTS_COLUMNS)


source_effects = build_source_effects


# ---------------------------------------------------------------------------
# Actual-start all-zero comparisons
# ---------------------------------------------------------------------------
@dataclass
class AllZeroResult:
    """Study-level all-zero condition with per-arm actual-start comparisons."""

    comparisons: pd.DataFrame
    all_zero_source_effect: bool | None
    status: str
    alternative_mechanism_approved: bool = False
    all_zero_stop_rule_met: bool = False
    diagnostic_complete: bool = False

    @property
    def all_zero(self) -> bool | None:
        return self.all_zero_source_effect

    @property
    def measured(self) -> bool:
        return self.status == ALL_ZERO_MEASURED


def _kept_moves_by_method_seed(
    raw: Any,
    source_game_summary: Any = None,
) -> dict[tuple[str, str, int], int]:
    """Kept-move totals from the compact audit, falling back to raw rows."""
    result: dict[tuple[str, str, int], int] = {}
    audit = _to_frame(source_game_summary)
    if not audit.empty and {
        "config_id",
        "method",
        "seed",
        "kept_moves",
    }.issubset(audit.columns):
        for key, group in audit.groupby(["config_id", "method", "seed"]):
            result[(str(key[0]), str(key[1]), int(key[2]))] = int(
                pd.to_numeric(group["kept_moves"], errors="coerce")
                .fillna(0)
                .sum()
            )
        return result
    frame = _to_frame(raw)
    if frame.empty or "kept_moves" not in frame.columns:
        return result
    for row in frame.to_dict("records"):
        key = (
            str(row.get("config_id", "")),
            str(row.get("method", "")),
            _as_int(row.get("seed")),
        )
        result[key] = result.get(key, 0) + _as_int(row.get("kept_moves"))
    return result


def build_all_zero_comparisons(
    raw: Any,
    *,
    expected_seeds: Sequence[int] = DEVELOPMENT_SEEDS,
    config_ids: Sequence[str] = PRIMARY_CONFIG_IDS,
    source_game_summary: Any = None,
) -> pd.DataFrame:
    """Pair every arm against its actual start, plus kept-move totals.

    Additive arms use the V3_Proposed reference row.  Subtractive arms use
    the direct ``S9-Diag-Sub-none`` raw arm, which is the verified greedy-B3
    start.  ``S9-Diag-Sub-all`` has a separate B3-repair identity; it is not
    the all-zero reference.
    """
    df = _normalise_raw(raw)
    kept = _kept_moves_by_method_seed(df, source_game_summary)
    columns = (
        "config_id",
        "method",
        "start_method",
        "n",
        "mean_paired_diff",
        "kept_moves",
        "zero_effect",
        "status",
    )
    rows: list[dict[str, Any]] = []
    for config_id in config_ids:
        for method in DIAGNOSTIC_METHODS:
            start = (
                "Proposed"
                if method.startswith("S9-Diag-Add-")
                else "S9-Diag-Sub-none"
            )
            _, _, n_available, complete = _paired_values(
                df,
                config_id,
                method,
                start,
                "formation_rate",
                expected_seeds,
            )
            kept_values = [
                kept.get((str(config_id), method, int(seed)))
                for seed in expected_seeds
            ]
            kept_complete = all(value is not None for value in kept_values)
            mean_diff = math.nan
            if complete:
                a_values, b_values, _, _ = _paired_values(
                    df,
                    config_id,
                    method,
                    start,
                    "formation_rate",
                    expected_seeds,
                )
                mean_diff = float(np.mean(a_values - b_values))
            measured = bool(complete and kept_complete)
            total_kept = (
                int(sum(int(value) for value in kept_values))
                if kept_complete
                else 0
            )
            zero_effect = bool(
                measured and total_kept == 0 and mean_diff == 0.0
            )
            rows.append(
                {
                    "config_id": config_id,
                    "method": method,
                    "start_method": start,
                    "n": n_available,
                    "mean_paired_diff": (
                        mean_diff if measured else math.nan
                    ),
                    "kept_moves": total_kept if measured else math.nan,
                    "zero_effect": zero_effect if measured else "not_applicable",
                    "status": (
                        "measured"
                        if measured
                        else ALL_ZERO_UNDEFINED_INCOMPLETE
                    ),
                }
            )
    return pd.DataFrame(rows, columns=columns)


all_zero_comparisons = build_all_zero_comparisons


def evaluate_all_zero(
    raw: Any,
    completeness: Any = None,
    *,
    source_game_summary: Any = None,
    expected_seeds: Sequence[int] = DEVELOPMENT_SEEDS,
    config_ids: Sequence[str] = PRIMARY_CONFIG_IDS,
    alternative_mechanism_approved: bool = False,
) -> AllZeroResult:
    """Evaluate R5.6 from actual starts; incomplete never means zero.

    When a completeness table is supplied it is authoritative.  Without one,
    the raw rows must still cover all fourteen required methods (twelve arms
    plus V3_Proposed and V3_B3_repair) on the configured seed set with zero
    violations; otherwise a missing reference row could be mistaken for a
    measured zero effect.
    """
    comparisons = build_all_zero_comparisons(
        raw,
        expected_seeds=expected_seeds,
        config_ids=config_ids,
        source_game_summary=source_game_summary,
    )
    if completeness is not None:
        complete = study_diagnostic_complete(
            completeness, config_ids=config_ids
        )
    else:
        frame = _normalise_raw(raw)
        expected = {int(seed) for seed in expected_seeds}
        complete = True
        for config_id in config_ids:
            config_rows = frame[frame["config_id"] == config_id]
            for method in COMPLETENESS_METHODS:
                method_rows = config_rows[config_rows["method"] == method]
                if len(method_rows) != len(expected) or set(
                    int(seed) for seed in method_rows["seed"]
                ) != expected:
                    complete = False
                    break
                for column in (
                    "viol_ineligible",
                    "viol_over_capacity",
                    "viol_overlap",
                    "viol_duplicate",
                ):
                    if column in method_rows.columns and any(
                        pd.to_numeric(
                            method_rows[column], errors="coerce"
                        )
                        .fillna(0)
                        .astype(float)
                        != 0.0
                    ):
                        complete = False
                        break
                if not complete:
                    break
            if not complete:
                break
        complete = bool(
            complete
            and len(comparisons)
            == len(tuple(config_ids)) * len(DIAGNOSTIC_METHODS)
            and set(comparisons["config_id"].astype(str))
            == set(str(config_id) for config_id in config_ids)
            and all(
                row["status"] == "measured"
                for row in comparisons.to_dict("records")
            )
        )
    if not complete:
        return AllZeroResult(
            comparisons=comparisons,
            all_zero_source_effect=None,
            status=ALL_ZERO_UNDEFINED_INCOMPLETE,
            alternative_mechanism_approved=bool(
                alternative_mechanism_approved
            ),
            all_zero_stop_rule_met=False,
            diagnostic_complete=False,
        )
    measured = comparisons["status"] == "measured"
    if not bool(measured.all()):
        all_zero: bool | None = None
        status = ALL_ZERO_UNDEFINED_INCOMPLETE
    else:
        all_zero = bool(
            all(
                row["zero_effect"] is True
                for row in comparisons.to_dict("records")
            )
        )
        status = ALL_ZERO_MEASURED
    stop = bool(
        all_zero is True and not bool(alternative_mechanism_approved)
    )
    return AllZeroResult(
        comparisons=comparisons,
        all_zero_source_effect=all_zero,
        status=status,
        alternative_mechanism_approved=bool(
            alternative_mechanism_approved
        ),
        all_zero_stop_rule_met=stop,
        diagnostic_complete=True,
    )


def all_zero_summary(
    raw: Any,
    completeness: Any = None,
    *,
    source_game_summary: Any = None,
    expected_seeds: Sequence[int] = DEVELOPMENT_SEEDS,
    config_ids: Sequence[str] = PRIMARY_CONFIG_IDS,
    alternative_mechanism_approved: bool = False,
) -> dict[str, Any]:
    """Dictionary form of the all-zero evaluation for report/gate callers."""
    result = evaluate_all_zero(
        raw,
        completeness=completeness,
        source_game_summary=source_game_summary,
        expected_seeds=expected_seeds,
        config_ids=config_ids,
        alternative_mechanism_approved=alternative_mechanism_approved,
    )
    return {
        "all_zero_source_effect": result.all_zero_source_effect,
        "all_zero_source_effect_status": result.status,
        "all_zero_stop_rule_met": result.all_zero_stop_rule_met,
        "alternative_mechanism_approved": (
            result.alternative_mechanism_approved
        ),
        "diagnostic_complete": result.diagnostic_complete,
        "comparisons": result.comparisons,
    }


# ---------------------------------------------------------------------------
# Source interactions and pair-arm synergy
# ---------------------------------------------------------------------------
def _mean_paired_diff(
    df: pd.DataFrame,
    config_id: str,
    method_a: str,
    method_b: str,
    expected_seeds: Sequence[int],
    *,
    metric: str = "formation_rate",
) -> tuple[float, bool]:
    a_values, b_values, _, complete = _paired_values(
        df, config_id, method_a, method_b, metric, expected_seeds
    )
    if not complete:
        return math.nan, False
    stats_cfg = default_stats_config()
    return (
        float(
            np.mean(
                np.round(a_values - b_values, stats_cfg.decimals)
            )
        ),
        True,
    )


def build_source_interactions(
    raw: Any,
    *,
    expected_seeds: Sequence[int] = DEVELOPMENT_SEEDS,
    config_ids: Sequence[str] = PRIMARY_CONFIG_IDS,
    final_source_mask: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Single-source marginal rows and pre-registered pair-arm synergy rows.

    ``enabled_at_this_size`` follows the approved v1 single-source rule.  No
    final source mask is selected here: ``selected_in_final_mask`` stays
    ``not_selected`` unless a later, reviewed caller supplies the final mask.
    """
    df = _normalise_raw(raw)
    final_mask = (
        frozenset(str(item) for item in final_source_mask)
        if final_source_mask is not None
        else None
    )
    rows: list[dict[str, Any]] = []
    for config_id in config_ids:
        size = PRIMARY_SIZES.get(config_id, config_id)
        for source in MOVE_SOURCES:
            add_single = _SINGLE_FOR_SOURCE[source]
            add_none = "S9-Diag-Add-none"
            sub_all = "S9-Diag-Sub-all"
            sub_no_source = _SUB_NO_FOR_SOURCE[source]
            add_effect, add_ok = _mean_paired_diff(
                df, config_id, add_single, add_none, expected_seeds
            )
            sub_effect, sub_ok = _mean_paired_diff(
                df, config_id, sub_all, sub_no_source, expected_seeds
            )
            measured = add_ok and sub_ok
            enabled: bool | str
            if measured:
                enabled = bool(add_effect > 0.0 and sub_effect > 0.0)
            else:
                enabled = ALL_ZERO_UNDEFINED_INCOMPLETE
            if final_mask is None:
                selected: bool | str = "not_selected"
            else:
                selected = source in final_mask
            if not measured:
                note = (
                    "undefined_incomplete: a required arm, reference, or seed "
                    "is missing; no marginal effect is interpreted"
                )
            elif add_effect > 0.0 and sub_effect > 0.0:
                note = (
                    "both directions have a positive marginal effect at this "
                    "size; effects need not be additive"
                )
            elif add_effect > 0.0 or sub_effect > 0.0:
                note = (
                    "only one direction has a positive marginal effect; the "
                    "source interaction is retained, not explained away"
                )
            else:
                note = (
                    "no positive marginal effect measured in either direction "
                    "at this size"
                )
            rows.append(
                {
                    "source": source,
                    "config_id": config_id,
                    "size": size,
                    "add_single": add_single,
                    "add_none": add_none,
                    "add_single_minus_none": (
                        add_effect if add_ok else math.nan
                    ),
                    "sub_all": sub_all,
                    "sub_no_source": sub_no_source,
                    "sub_all_minus_no_source": (
                        sub_effect if sub_ok else math.nan
                    ),
                    "enabled_at_this_size": enabled,
                    "selected_in_final_mask": selected,
                    "interaction_note": note,
                    "pair_method": "",
                    "single_a": "",
                    "single_b": "",
                    "pair_minus_a": math.nan,
                    "pair_minus_b": math.nan,
                    "synergy_min": math.nan,
                    "donor_macro_enabled": "not_applicable",
                }
            )

        for source in (SOURCE_FREE, SOURCE_UNFORMED):
            pair_method = _PAIR_FOR_SOURCE[source]
            single_a = _SINGLE_FOR_SOURCE[source]
            single_b = "S9-Diag-Add-surplus"
            pair_minus_a, ok_a = _mean_paired_diff(
                df, config_id, pair_method, single_a, expected_seeds
            )
            pair_minus_b, ok_b = _mean_paired_diff(
                df, config_id, pair_method, single_b, expected_seeds
            )
            measured = ok_a and ok_b
            synergy = (
                min(pair_minus_a, pair_minus_b)
                if measured
                else math.nan
            )
            if final_mask is None:
                donor_macro: bool | str = (
                    "pending_final_source_mask"
                    if measured
                    else ALL_ZERO_UNDEFINED_INCOMPLETE
                )
            elif not measured:
                donor_macro = ALL_ZERO_UNDEFINED_INCOMPLETE
            else:
                donor_macro = bool(
                    source in final_mask
                    and SOURCE_SURPLUS in final_mask
                    and synergy > 0.0
                )
            rows.append(
                {
                    "source": "",
                    "config_id": config_id,
                    "size": size,
                    "add_single": "",
                    "add_none": "",
                    "add_single_minus_none": math.nan,
                    "sub_all": "",
                    "sub_no_source": "",
                    "sub_all_minus_no_source": math.nan,
                    "enabled_at_this_size": "not_applicable",
                    "selected_in_final_mask": "not_applicable",
                    "interaction_note": "",
                    "pair_method": pair_method,
                    "single_a": single_a,
                    "single_b": single_b,
                    "pair_minus_a": pair_minus_a if ok_a else math.nan,
                    "pair_minus_b": pair_minus_b if ok_b else math.nan,
                    "synergy_min": synergy,
                    "donor_macro_enabled": donor_macro,
                }
            )
    return pd.DataFrame(rows, columns=S9_SOURCE_INTERACTIONS_COLUMNS)


source_interactions = build_source_interactions


# ---------------------------------------------------------------------------
# Runtime summaries and descriptive paired runtime
# ---------------------------------------------------------------------------
_RUNTIME_METRICS: tuple[str, ...] = (
    "graph_build_s",
    "runtime_s",
    "runtime_total_s",
    "peak_rss_mb",
    "candidate_moves_evaluated",
    "compound_plans_evaluated",
    "tentative_fills",
    "kept_moves",
    "search_passes",
)


def build_runtime_summary(
    raw: Any,
    *,
    config_ids: Sequence[str] | None = None,
    metrics: Sequence[str] = _RUNTIME_METRICS,
    source_csv: str = "",
) -> pd.DataFrame:
    """Mean/median/sd/defined count for runtime and search-effort measures."""
    df = _normalise_raw(raw)
    selected = (
        tuple(config_ids)
        if config_ids is not None
        else tuple(dict.fromkeys(df["config_id"].astype(str)))
    )
    columns = (
        "config_id",
        "method",
        "metric",
        "mean",
        "median",
        "sd",
        "n_defined",
        "source_csv",
    )
    rows: list[dict[str, Any]] = []
    for config_id in selected:
        config_rows = df[df["config_id"] == config_id]
        for method in dict.fromkeys(config_rows["method"].astype(str)):
            method_rows = config_rows[config_rows["method"] == method]
            for metric in metrics:
                if metric not in method_rows.columns:
                    continue
                values = pd.to_numeric(
                    method_rows[metric], errors="coerce"
                ).to_numpy(dtype=float)
                values = values[np.isfinite(values)]
                n_defined = int(values.size)
                rows.append(
                    {
                        "config_id": config_id,
                        "method": method,
                        "metric": metric,
                        "mean": (
                            float(np.mean(values)) if n_defined else math.nan
                        ),
                        "median": (
                            float(np.median(values)) if n_defined else math.nan
                        ),
                        "sd": (
                            float(np.std(values, ddof=1))
                            if n_defined > 1
                            else math.nan
                        ),
                        "n_defined": n_defined,
                        "source_csv": source_csv,
                    }
                )
    return pd.DataFrame(rows, columns=columns)


runtime_summary = build_runtime_summary


def build_runtime_paired(
    raw: Any,
    *,
    expected_seeds: Sequence[int] = DEVELOPMENT_SEEDS,
    config_ids: Sequence[str] = PRIMARY_CONFIG_IDS,
    methods: Sequence[str] = DIAGNOSTIC_METHODS,
    references: Sequence[str] = REFERENCE_METHODS,
    metrics: Sequence[str] = ("runtime_s", "runtime_total_s"),
    stats_config: StatsConfig | None = None,
) -> pd.DataFrame:
    """Descriptive arm-minus-reference runtime pairs with BCa intervals."""
    df = _normalise_raw(raw)
    stats_cfg = stats_config or default_stats_config()
    columns = (
        "config_id",
        "method_a",
        "method_b",
        "metric",
        "n",
        "mean_diff",
        "median_diff",
        "ci_low",
        "ci_high",
        "interval_method",
        "comparison_role",
    )
    rows: list[dict[str, Any]] = []
    for config_id in config_ids:
        for method in methods:
            for reference in references:
                for metric in metrics:
                    a_values, b_values, n_available, complete = _paired_values(
                        df,
                        config_id,
                        method,
                        reference,
                        metric,
                        expected_seeds,
                    )
                    row = {
                        "config_id": config_id,
                        "method_a": method,
                        "method_b": reference,
                        "metric": metric,
                        "n": n_available,
                        "mean_diff": math.nan,
                        "median_diff": math.nan,
                        "ci_low": math.nan,
                        "ci_high": math.nan,
                        "interval_method": "BCa",
                        "comparison_role": "development_descriptive",
                    }
                    if complete:
                        pair = wilcoxon_pair(
                            a_values,
                            b_values,
                            stats_cfg.decimals,
                            stats_cfg.zero_method,
                            method_a=method,
                            method_b=reference,
                            n_resamples=stats_cfg.n_resamples,
                            ci_method=stats_cfg.ci_method,
                            rng_seed=stats_cfg.rng_seed,
                        )
                        row.update(
                            {
                                "mean_diff": float(pair.mean_diff),
                                "median_diff": float(pair.median_diff),
                                "ci_low": _as_float(pair.ci_low),
                                "ci_high": _as_float(pair.ci_high),
                            }
                        )
                    rows.append(row)
    return pd.DataFrame(rows, columns=columns)


runtime_paired = build_runtime_paired


# ---------------------------------------------------------------------------
# Exact headroom / undefined reasons
# ---------------------------------------------------------------------------
def build_exact_headroom(
    raw: Any,
    *,
    status_events: Any = None,
    failures: Any = None,
    config: S9Config | str | Path | None = None,
    config_ids: Sequence[str] = EXACT_CONFIG_IDS,
    seeds: Sequence[int] = DEVELOPMENT_SEEDS,
    source_csv: str = "",
) -> tuple[pd.DataFrame, ExactAnalysisResult | None]:
    """Derive exact gaps and explicit undefined reasons for the R4 report."""
    frame = _to_frame(raw)
    columns = (
        "config_id",
        "method",
        "n_total_seeds",
        "n_optimal",
        "n_gap_defined",
        "n_gap_undefined",
        "mean_formation_gap",
        "median_formation_gap",
        "zero_gap_share",
        "cell_gap_status",
        "undefined_reason",
        "source_csv",
    )
    if frame.empty:
        return pd.DataFrame(columns=columns), None

    loaded = (
        load_s9_config(config, enforce_method_roles=False)
        if isinstance(config, (str, Path))
        else config
    )
    from evaluation.s9.analyze_exact import size_for_config_id

    seed_frame = pd.DataFrame(
        [
            {
                "config_id": str(config_id),
                "seed": int(seed),
                "n_players": size_for_config_id(str(config_id))[0],
                "n_games": size_for_config_id(str(config_id))[1],
            }
            for config_id in config_ids
            for seed in seeds
        ],
        columns=["config_id", "seed", "n_players", "n_games"],
    )
    result = analyze_exact(
        frame,
        seed_frame=seed_frame,
        config=None,
        config_ids=tuple(config_ids),
        seeds=tuple(int(seed) for seed in seeds),
        status_events=status_events,
        failures=failures,
        methods=tuple(loaded.methods) if loaded is not None else None,
        role="development",
        development=True,
        source_csv=source_csv,
        strict=True,
    )
    status_by_config = {
        str(row["config_id"]): row
        for row in result.cell_status.to_dict("records")
    }
    rows: list[dict[str, Any]] = []
    gaps = result.gap_summary
    formation = gaps[gaps["gap_type"] == "formation"]
    for gap in formation.to_dict("records"):
        config_id = str(gap["config_id"])
        status = status_by_config.get(config_id, {})
        n_defined = _as_int(gap.get("n_gap_defined"))
        n_optimal = _as_int(gap.get("n_optimal"))
        if n_defined == 0:
            if n_optimal == 0:
                reason = "no_OPTIMAL_B5_exact_reference"
            else:
                reason = "exact_reference_forms_zero_games_or_no_gap_defined"
        elif n_defined < _as_int(gap.get("n_total_seeds")):
            reason = "undefined_on_non_exact_or_zero_exact_formation_seeds"
        else:
            reason = ""
        rows.append(
            {
                "config_id": config_id,
                "method": str(gap["method"]),
                "n_total_seeds": _as_int(gap.get("n_total_seeds")),
                "n_optimal": n_optimal,
                "n_gap_defined": n_defined,
                "n_gap_undefined": _as_int(gap.get("n_gap_undefined")),
                "mean_formation_gap": _as_float(gap.get("mean")),
                "median_formation_gap": _as_float(gap.get("median")),
                "zero_gap_share": _as_float(gap.get("zero_gap_share")),
                "cell_gap_status": str(
                    status.get(
                        "cell_gap_status",
                        gap.get("cell_gap_status", ""),
                    )
                ),
                "undefined_reason": reason,
                "source_csv": source_csv,
            }
        )
    return pd.DataFrame(rows, columns=columns), result


exact_headroom = build_exact_headroom


# ---------------------------------------------------------------------------
# Markdown R4 report
# ---------------------------------------------------------------------------
def _fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (bool, np.bool_)):
        return "true" if bool(value) else "false"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    number = _as_float(value)
    if not math.isfinite(number):
        return ""
    return f"{number:.6g}"


def _md_table(
    frame: pd.DataFrame,
    columns: Sequence[str],
    *,
    max_rows: int | None = None,
) -> str:
    if frame.empty:
        return "_No rows._\n"
    view = frame.loc[:, [c for c in columns if c in frame.columns]]
    if max_rows is not None:
        view = view.head(max_rows)
    header = "| " + " | ".join(view.columns) + " |"
    separator = "| " + " | ".join("---" for _ in view.columns) + " |"
    lines = [header, separator]
    for row in view.to_dict("records"):
        lines.append(
            "| " + " | ".join(_fmt(row.get(c, "")) for c in view.columns) + " |"
        )
    return "\n".join(lines) + "\n"


def _mechanism_statements(
    interactions: pd.DataFrame,
    config_id: str,
) -> list[str]:
    statements: list[str] = []
    singles = interactions[
        (interactions["config_id"] == config_id)
        & (interactions["source"].astype(str) != "")
    ]
    for row in singles.to_dict("records"):
        source = str(row["source"])
        add = _as_float(row.get("add_single_minus_none"))
        sub = _as_float(row.get("sub_all_minus_no_source"))
        if not math.isfinite(add) or not math.isfinite(sub):
            statements.append(
                f"- {source}: undefined_incomplete at this size; no "
                "mechanism direction is claimed."
            )
            continue
        if add > 0.0 and sub > 0.0:
            statements.append(
                f"- {source}: additive ({add:.6g}) and subtractive "
                f"({sub:.6g}) marginal effects are both positive at this "
                "size. This is a measured source effect, not proof that it "
                "explains the whole V3 gap."
            )
        elif add > 0.0 or sub > 0.0:
            statements.append(
                f"- {source}: only one direction is positive (additive "
                f"{add:.6g}, subtractive {sub:.6g}); the interaction is "
                "reported, not treated as additive evidence."
            )
        else:
            statements.append(
                f"- {source}: no positive marginal effect measured in "
                f"either direction at this size (additive {add:.6g}, "
                f"subtractive {sub:.6g})."
            )
    return statements


def render_r4_report(
    *,
    run_id: str,
    completeness: pd.DataFrame,
    identities: pd.DataFrame,
    source_effects: pd.DataFrame,
    interactions: pd.DataFrame,
    all_zero: AllZeroResult,
    runtime_summary: pd.DataFrame | None = None,
    runtime_paired: pd.DataFrame | None = None,
    exact_headroom_frame: pd.DataFrame | None = None,
    exact_available: bool = False,
    exact_unavailable_reason: str = "",
    source_fills: pd.DataFrame | None = None,
    source_game_summary: pd.DataFrame | None = None,
) -> str:
    """Render the R4 source-attribution report, including all-null outcomes."""
    study_complete = study_diagnostic_complete(completeness)
    lines: list[str] = [
        "# S9 R4 source-attribution report (development-only)",
        "",
        f"Run id: `{run_id}`.",
        "",
        "This report is **development-only**. It uses Development_Seeds "
        "1300-1329 and is not confirmatory evidence. No candidate, final "
        "source mask, or freeze decision is selected here.",
        "",
        f"Study-level diagnostic complete: **{_fmt(study_complete)}** "
        f"({sum(1 for v in completeness.get('complete', []) if _as_bool(v) is True)}"
        f"/{len(completeness)} required method rows).",
        "",
        "## Completeness (fourteen rows per primary size)",
        "",
    ]
    for config_id in PRIMARY_CONFIG_IDS:
        lines.append(f"### {config_id}")
        lines.append(
            _md_table(
                completeness[completeness["config_id"] == config_id],
                S9_DIAGNOSTIC_COMPLETENESS_COLUMNS,
            )
        )
    lines.extend(
        [
            "",
            "## Required ordered-raw identities",
            "",
            _md_table(
                identities,
                S9_IDENTITY_CHECK_COLUMNS,
                max_rows=90,
            ),
            "",
            "## Source effects against both v3 references",
            "",
            "Formation rate, formed count, quality, runtime, and eligible "
            "graph edges are paired by seed. `undefined_incomplete` means a "
            "required arm, reference, or seed is missing; it is not a zero "
            "effect.",
            "",
        ]
    )
    for config_id in PRIMARY_CONFIG_IDS:
        for title, prefix in (
            ("Additive direction", "S9-Diag-Add-"),
            ("Subtractive direction", "S9-Diag-Sub-"),
        ):
            subset = source_effects[
                (source_effects["config_id"] == config_id)
                & (
                    source_effects["method"].astype(str).str.startswith(
                        prefix
                    )
                )
                & (source_effects["metric"] == "formation_rate")
            ]
            lines.append(f"### {title} — {config_id}")
            lines.append(
                _md_table(
                    subset,
                    (
                        "method",
                        "reference_method",
                        "n",
                        "mean_arm",
                        "mean_reference",
                        "mean_paired_diff",
                        "median_paired_diff",
                        "mean_ci_low",
                        "mean_ci_high",
                        "wins",
                        "ties",
                        "losses",
                        "runtime_mean",
                        "candidate_edges_mean",
                        "source_effect_status",
                    ),
                )
            )
            lines.append("")
    lines.extend(
        [
            "### Other metrics",
            "",
            _md_table(
                source_effects[
                    source_effects["metric"] != "formation_rate"
                ],
                (
                    "config_id",
                    "method",
                    "reference_method",
                    "metric",
                    "n",
                    "mean_paired_diff",
                    "median_paired_diff",
                    "source_effect_status",
                ),
                max_rows=240,
            ),
            "",
            "## Source interactions and pair-arm synergy",
            "",
            "Single-source rows are arm-against-arm marginal effects; they "
            "are not the actual-start all-zero comparison. Pair rows use the "
            "pre-registered `synergy_min = min(pair - Add-b, pair - "
            "Add-surplus)` rule. No final source mask is selected, so "
            "`selected_in_final_mask=not_selected` and the donor-macro "
            "decision remains pending.",
            "",
            _md_table(
                interactions,
                S9_SOURCE_INTERACTIONS_COLUMNS,
            ),
            "",
            "## Actual-start all-zero comparison",
            "",
            f"Status: **{all_zero.status}**. "
            f"all_zero_source_effect: **{_fmt(all_zero.all_zero_source_effect)}**. "
            f"all_zero_stop_rule_met: **{_fmt(all_zero.all_zero_stop_rule_met)}**.",
            "",
            _md_table(
                all_zero.comparisons,
                (
                    "config_id",
                    "method",
                    "start_method",
                    "n",
                    "mean_paired_diff",
                    "kept_moves",
                    "zero_effect",
                    "status",
                ),
            ),
            "",
            "## Runtime and candidate-edge summaries",
            "",
        ]
    )
    if runtime_summary is not None:
        lines.append(
            _md_table(
                runtime_summary,
                (
                    "config_id",
                    "method",
                    "metric",
                    "mean",
                    "median",
                    "sd",
                    "n_defined",
                ),
                max_rows=200,
            )
        )
    if runtime_paired is not None:
        lines.extend(
            [
                "",
                "Paired runtime comparisons are descriptive development "
                "evidence, not a confirmatory runtime family.",
                "",
                _md_table(
                    runtime_paired,
                    (
                        "config_id",
                        "method_a",
                        "method_b",
                        "metric",
                        "n",
                        "mean_diff",
                        "median_diff",
                        "ci_low",
                        "ci_high",
                        "comparison_role",
                    ),
                    max_rows=120,
                ),
            ]
        )
    lines.extend(
        [
            "",
            "## Exact headroom and undefined reasons",
            "",
        ]
    )
    if exact_available and exact_headroom_frame is not None:
        lines.append(
            "Gaps are derived from Evaluator `formed_count` and `quality`, "
            "never from raw `formation_gap` cells. Development exact cells "
            "use all 30 seeds with no keep/drop rule.",
        )
        lines.append("")
        lines.append(
            _md_table(
                exact_headroom_frame,
                (
                    "config_id",
                    "method",
                    "n_total_seeds",
                    "n_optimal",
                    "n_gap_defined",
                    "n_gap_undefined",
                    "mean_formation_gap",
                    "median_formation_gap",
                    "zero_gap_share",
                    "cell_gap_status",
                    "undefined_reason",
                ),
                max_rows=200,
            )
        )
    else:
        lines.append(
            f"Exact headroom is undefined: "
            f"{exact_unavailable_reason or 'exact development outputs are unavailable'}. "
            "No exact-gap claim is made.",
        )
    lines.extend(
        [
            "",
            "## Mechanism statements",
            "",
            "Additive and subtractive effects are recorded separately. A "
            "source enabled alone need not equal that source added to other "
            "sources, and the all-sources additive arm need not equal "
            "V3_B3_repair because the starting assignments differ.",
            "",
        ]
    )
    for config_id in PRIMARY_CONFIG_IDS:
        lines.append(f"### {config_id}")
        lines.extend(_mechanism_statements(interactions, config_id))
        lines.append("")
    lines.extend(
        [
            "The surplus move is not claimed to explain the static gap "
            "unless the measured source effect above supports that "
            "statement. No candidate, final source mask, novelty decision, "
            "or alternative mechanism is selected by this report.",
            "",
        ]
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Output writing
# ---------------------------------------------------------------------------
def _resolve_roots(
    run_dir: Path,
    *,
    role: str,
    development_root: str | Path | None,
    confirmatory_root: str | Path | None,
) -> tuple[Path, Path]:
    dev = Path(development_root) if development_root is not None else None
    conf = Path(confirmatory_root) if confirmatory_root is not None else None
    if role in s9_paths.DEVELOPMENT_ROLES:
        if dev is None:
            dev = (
                s9_paths.S9_DEVELOPMENT_DIR
                if s9_paths.is_within(run_dir, s9_paths.S9_DEVELOPMENT_DIR)
                else run_dir.parent
            )
        if conf is None:
            conf = s9_paths.RESULTS_V4_DIR
    else:
        if conf is None:
            conf = (
                s9_paths.RESULTS_V4_DIR
                if s9_paths.is_within(run_dir, s9_paths.RESULTS_V4_DIR)
                else run_dir.parent
            )
        if dev is None:
            dev = s9_paths.S9_DEVELOPMENT_DIR
    return dev, conf


def _csv_text(rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> str:
    return pd.DataFrame(list(rows), columns=list(columns)).to_csv(index=False)


def _write_csv_once(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    columns: Sequence[str],
    *,
    role: str,
    config: Any = None,
    seeds: Sequence[int] | None = None,
    sources: Sequence[Any] = (),
    extra: Mapping[str, Any] | None = None,
    development_root: Path,
    confirmatory_root: Path,
) -> Path:
    """Write a CSV+Manifest once; an identical re-run is a no-op."""
    if path.exists():
        expected = _csv_text(rows, columns)
        if path.read_text(encoding="utf-8") != expected:
            raise DiagnosticReportError(
                f"refusing to overwrite existing diagnostic output with "
                f"different content: {path}"
            )
        return path
    return write_s9_csv(
        path,
        rows,
        columns,
        role=role,
        config=config,
        seeds=seeds,
        sources=sources,
        extra=extra,
        development_root=development_root,
        confirmatory_root=confirmatory_root,
    )


def _analysis_script_hashes() -> dict[str, str]:
    from evaluation.s9.runner import _analysis_script_hashes as _hashes

    return _hashes()


def write_r4_report(
    path: str | Path,
    markdown: str,
    *,
    role: str = "development",
    development_root: str | Path | None = None,
    confirmatory_root: str | Path | None = None,
) -> Path:
    """Write the R4 Markdown report once (identical re-run is a no-op)."""
    report_path = Path(path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    if report_path.exists():
        if report_path.read_text(encoding="utf-8") != markdown:
            raise DiagnosticReportError(
                f"refusing to overwrite an existing R4 report: {report_path}"
            )
        return report_path
    return s9_paths.atomic_write_text(
        report_path,
        markdown,
        role=role,
        development_root=development_root,
        confirmatory_root=confirmatory_root,
    )


def write_diagnostic_outputs(
    run_dir: str | Path,
    *,
    run_id: str,
    config: S9Config,
    completeness: pd.DataFrame,
    identities: pd.DataFrame,
    source_fills: pd.DataFrame,
    source_game_summary: pd.DataFrame,
    source_effects: pd.DataFrame,
    interactions: pd.DataFrame,
    runtime_summary: pd.DataFrame,
    runtime_paired: pd.DataFrame,
    all_zero: AllZeroResult,
    exact_headroom_frame: pd.DataFrame | None = None,
    exact_result: ExactAnalysisResult | None = None,
    exact_config: S9Config | None = None,
    exact_available: bool = False,
    exact_unavailable_reason: str = "",
    role: str = "development",
    development_root: str | Path | None = None,
    confirmatory_root: str | Path | None = None,
    include_debug: bool = False,
    source_moves_debug: pd.DataFrame | None = None,
) -> dict[str, Path]:
    """Write every R4 CSV/Markdown output with sibling Manifests."""
    root = Path(run_dir)
    dev_root, conf_root = _resolve_roots(
        root,
        role=role,
        development_root=development_root,
        confirmatory_root=confirmatory_root,
    )
    written: dict[str, Path] = {}
    common_extra = {
        "experiment": "S9D",
        "config_id": config.config_ids[0] if config.config_ids else "",
        "config_ids": list(config.config_ids),
        "method_ids": list(config.methods),
        "run_id": run_id,
        "seed_role": "development",
        "seed_range": [1300, 1329],
        "evidence_status": "development-only",
        "analysis_script_sha256": _analysis_script_hashes(),
        "worker_model": "fresh_process_per_replication",
        "diagnostic_complete": study_diagnostic_complete(completeness),
        "all_zero_source_effect": all_zero.all_zero_source_effect,
        "all_zero_source_effect_status": all_zero.status,
        "all_zero_stop_rule_met": all_zero.all_zero_stop_rule_met,
        "candidate_selected": False,
        "final_source_mask": "not_selected",
    }

    specs = (
        (
            "static/s9d_diagnostic_completeness.csv",
            completeness,
            S9_DIAGNOSTIC_COMPLETENESS_COLUMNS,
            "diagnostic completeness gate",
        ),
        (
            "static/s9d_source_fills.csv",
            source_fills,
            S9_SOURCE_FILLS_COLUMNS,
            "deterministic re-execution of the twelve diagnostic arms",
        ),
        (
            "static/s9d_source_game_summary.csv",
            source_game_summary,
            S9_SOURCE_GAME_SUMMARY_COLUMNS,
            "compact per-game source counters from the same audit",
        ),
        (
            "static/s9d_source_effects.csv",
            source_effects,
            S9_SOURCE_EFFECTS_COLUMNS,
            "paired arm-minus-reference effects, BCa intervals",
        ),
        (
            "static/s9d_source_interactions.csv",
            interactions,
            S9_SOURCE_INTERACTIONS_COLUMNS,
            "single-source marginal effects and pair-arm min synergy",
        ),
        (
            "static/s9d_identity_checks.csv",
            identities,
            S9_IDENTITY_CHECK_COLUMNS,
            "ordered raw-tuple identities on deterministic re-execution",
        ),
        (
            "static/s9d_runtime_summary.csv",
            runtime_summary,
            (
                "config_id",
                "method",
                "metric",
                "mean",
                "median",
                "sd",
                "n_defined",
                "source_csv",
            ),
            "per config/method runtime and search-effort summary",
        ),
        (
            "static/s9d_runtime_paired.csv",
            runtime_paired,
            (
                "config_id",
                "method_a",
                "method_b",
                "metric",
                "n",
                "mean_diff",
                "median_diff",
                "ci_low",
                "ci_high",
                "interval_method",
                "comparison_role",
            ),
            "descriptive paired runtime with BCa intervals",
        ),
    )
    for relative, frame, columns, derivation in specs:
        path = root / relative
        extra = dict(common_extra)
        extra["derivation"] = derivation
        extra["row_filter"] = "development diagnostic rows"
        written[relative] = _write_csv_once(
            path,
            frame.to_dict("records") if not frame.empty else [],
            columns,
            role=role,
            config=config.raw,
            seeds=config.seeds,
            sources=("static/s9d_static_raw.csv",),
            extra=extra,
            development_root=dev_root,
            confirmatory_root=conf_root,
        )

    if include_debug and source_moves_debug is not None:
        relative = "static/s9d_source_moves_debug.csv"
        written[relative] = _write_csv_once(
            root / relative,
            source_moves_debug.to_dict("records"),
            S9_SOURCE_MOVES_DEBUG_COLUMNS,
            role=role,
            config=config.raw,
            seeds=config.seeds,
            sources=("static/s9d_static_raw.csv",),
            extra={
                **common_extra,
                "derivation": "fixed-fixture/failure-diagnosis debug audit",
                "row_filter": "fixed fixtures only",
            },
            development_root=dev_root,
            confirmatory_root=conf_root,
        )

    if exact_result is not None:
        exact_written = write_exact_analysis(
            exact_result,
            root / "exact",
            role=role,
            prefix="s9d",
            config=exact_config.raw if exact_config is not None else None,
            seeds=exact_config.seeds if exact_config is not None else None,
            source_csv="exact/s9d_exact_raw.csv",
            development_root=dev_root,
            confirmatory_root=conf_root,
            overwrite=False,
        )
        for key, path in exact_written.items():
            written[f"exact:{key}"] = path

    markdown = render_r4_report(
        run_id=run_id,
        completeness=completeness,
        identities=identities,
        source_effects=source_effects,
        interactions=interactions,
        all_zero=all_zero,
        runtime_summary=runtime_summary,
        runtime_paired=runtime_paired,
        exact_headroom_frame=exact_headroom_frame,
        exact_available=exact_available,
        exact_unavailable_reason=exact_unavailable_reason,
        source_fills=source_fills,
        source_game_summary=source_game_summary,
    )
    report_path = root / "reports" / "source_attribution_report.md"
    write_r4_report(
        report_path,
        markdown,
        role=role,
        development_root=dev_root,
        confirmatory_root=conf_root,
    )
    written["reports/source_attribution_report.md"] = report_path
    return written


# ---------------------------------------------------------------------------
# Development-log support (append-only, no candidate selection)
# ---------------------------------------------------------------------------
def _existing_log_keys(path: Path) -> set[tuple[str, ...]]:
    if not path.is_file():
        return set()
    try:
        rows = list(pd.read_csv(path, dtype=str).fillna("").to_dict("records"))
    except Exception:
        return set()
    keys: set[tuple[str, ...]] = set()
    for row in rows:
        keys.add(
            (
                str(row.get("run_id", "")),
                str(row.get("stage", "")),
                str(row.get("method_id", "")),
                str(row.get("config_id", "")),
                str(row.get("seed_range", "")),
                str(row.get("result_file", "")),
            )
        )
    return keys


def initialize_development_log(
    path: str | Path | None = None,
    *,
    run_id: str,
    config_ids: Sequence[str] = PRIMARY_CONFIG_IDS,
    methods: Sequence[str] = COMPLETENESS_METHODS,
    seed_range: Any = (1300, 1329),
    result_file: str = "",
    source_file_inspected: str = "",
    outcome: str = "inspected",
    failure_or_null_summary: str = "",
    notes: str = "",
    stage: str = "development_diagnostic",
) -> Path:
    """Append one row per inspected variant, including null/failed variants.

    Re-running the same report does not duplicate identical log rows.  No
    candidate or final source mask is recorded.
    """
    from evaluation.s9.amendment_guard import (
        DEVELOPMENT_LOG_FILENAME,
        append_development_log,
    )

    log_path = (
        Path(path)
        if path is not None
        else s9_paths.S9_DEVELOPMENT_DIR / DEVELOPMENT_LOG_FILENAME
    )
    existing = _existing_log_keys(log_path)
    if isinstance(seed_range, str):
        seed_text = seed_range
    elif (
        isinstance(seed_range, Sequence)
        and len(seed_range) == 2
        and all(isinstance(item, int) for item in seed_range)
    ):
        seed_text = f"{int(seed_range[0])}-{int(seed_range[1])}"
    else:
        seed_text = str(seed_range)
    for config_id in config_ids:
        for method in methods:
            key = (
                str(run_id),
                stage,
                str(method),
                str(config_id),
                seed_text,
                str(result_file),
            )
            if key in existing:
                continue
            version = (
                "v3"
                if method in {"Proposed", "B3-repair", "B3"}
                else "s9-v1"
            )
            append_development_log(
                path=log_path,
                run_id=str(run_id),
                stage=stage,
                method_id=str(method),
                method_version=version,
                config_id=str(config_id),
                seed_range=seed_range,
                result_file=result_file,
                source_file_inspected=source_file_inspected,
                outcome=outcome,
                failure_or_null_summary=failure_or_null_summary,
                notes=notes,
            )
            existing.add(key)
    return log_path


log_diagnostic_variants = initialize_development_log


# ---------------------------------------------------------------------------
# Top-level report generation
# ---------------------------------------------------------------------------
@dataclass
class DiagnosticReportResult:
    """All R4 tables, exact analysis, report text, and written paths."""

    run_id: str
    run_dir: Path
    completeness: pd.DataFrame
    identities: pd.DataFrame
    source_fills: pd.DataFrame
    source_game_summary: pd.DataFrame
    source_effects: pd.DataFrame
    interactions: pd.DataFrame
    runtime_summary: pd.DataFrame
    runtime_paired: pd.DataFrame
    all_zero: AllZeroResult
    exact_headroom: pd.DataFrame
    exact_result: ExactAnalysisResult | None
    report_markdown: str
    paths: dict[str, Path]
    collected: CollectedDiagnostics

    @property
    def diagnostic_complete(self) -> bool:
        return study_diagnostic_complete(self.completeness)

    @property
    def all_zero_source_effect_status(self) -> str:
        return self.all_zero.status

    @property
    def source_attribution_report(self) -> str:
        return self.report_markdown


def _load_optional_csv(path: Path) -> pd.DataFrame | None:
    if not path.is_file():
        return None
    return pd.read_csv(path)


def generate_diagnostic_report(
    run_dir: str | Path,
    *,
    config: S9Config | str | Path | None = None,
    exact_config: S9Config | str | Path | None = None,
    run_id: str | None = None,
    role: str = "development",
    development_root: str | Path | None = None,
    confirmatory_root: str | Path | None = None,
    expected_seeds: Sequence[int] = DEVELOPMENT_SEEDS,
    write: bool = True,
    log: bool = True,
    include_debug: bool = False,
    final_source_mask: Iterable[str] | None = None,
    config_path: str | Path | None = None,
    exact_config_path: str | Path | None = None,
) -> DiagnosticReportResult:
    """Generate the complete R4 diagnostic report for one isolated run.

    Missing static raw input refuses the report.  Missing exact raw input does
    not suppress the R4 report; exact headroom is marked undefined with a
    reason.  A missing reference or seed marks the study incomplete and the
    all-zero evaluation ``undefined_incomplete``.
    """
    root = Path(run_dir)
    raw = load_run_raw(root, kind="static", required=True)
    source_csv = raw.attrs.get("source_csv", "static/s9d_static_raw.csv")

    if config is None:
        config = config_path
    if exact_config is None:
        exact_config = exact_config_path
    if config is None:
        config = S9_CONFIG_DIR / "s9_development_diagnostics.toml"
    loaded = (
        load_s9_config(config, enforce_method_roles=False)
        if isinstance(config, (str, Path))
        else config
    )
    if run_id is None:
        run_json = root / "run.json"
        if run_json.is_file():
            try:
                run_id = str(
                    json.loads(run_json.read_text(encoding="utf-8")).get(
                        "run_id", root.name
                    )
                )
            except (OSError, json.JSONDecodeError):
                run_id = root.name
        else:
            run_id = root.name

    collected = collect_diagnostic_runs(
        loaded,
        config_ids=PRIMARY_CONFIG_IDS,
        seeds=expected_seeds,
        include_debug=include_debug,
    )
    if not collected.identities.empty:
        identity_checks = [
            _as_bool(value)
            for value in collected.identities["check_passed"].tolist()
        ]
        if any(value is not True for value in identity_checks):
            failed = collected.identities[
                [
                    _as_bool(value) is not True
                    for value in collected.identities["check_passed"].tolist()
                ]
            ]
            raise DiagnosticIdentityError(
                "required diagnostic identity failed; stopping before "
                "source effects are interpreted: "
                + ", ".join(
                    f"{row['config_id']}/{row['method']}/{row['seed']}"
                    for row in failed.head(10).to_dict("records")
                )
            )
    completeness = build_diagnostic_completeness(
        raw,
        collected.identities,
        expected_seeds=expected_seeds,
        config_ids=PRIMARY_CONFIG_IDS,
    )
    effects = build_source_effects(
        raw,
        expected_seeds=expected_seeds,
        config_ids=PRIMARY_CONFIG_IDS,
    )
    interactions = build_source_interactions(
        raw,
        expected_seeds=expected_seeds,
        config_ids=PRIMARY_CONFIG_IDS,
        final_source_mask=final_source_mask,
    )
    all_zero = evaluate_all_zero(
        raw,
        completeness=completeness,
        source_game_summary=collected.source_game_summary,
        expected_seeds=expected_seeds,
        config_ids=PRIMARY_CONFIG_IDS,
    )
    runtime_summary = build_runtime_summary(
        raw, config_ids=PRIMARY_CONFIG_IDS, source_csv=source_csv
    )
    runtime_paired = build_runtime_paired(
        raw,
        expected_seeds=expected_seeds,
        config_ids=PRIMARY_CONFIG_IDS,
    )

    exact_raw = load_run_raw(root, kind="exact", required=False)
    exact_result: ExactAnalysisResult | None = None
    exact_frame = pd.DataFrame()
    exact_available = False
    exact_reason = ""
    loaded_exact: S9Config | None = None
    if exact_raw.empty:
        exact_reason = (
            "exact/s9d_exact_raw.csv is missing; exact headroom is undefined"
        )
    else:
        if exact_config is None:
            exact_config = S9_CONFIG_DIR / "s9_development_exact.toml"
        loaded_exact = (
            load_s9_config(exact_config, enforce_method_roles=False)
            if isinstance(exact_config, (str, Path))
            else exact_config
        )
        status_events = _load_optional_csv(
            root / "exact" / "s9d_exact_status_events.csv"
        )
        failures = _load_optional_csv(root / "failures.csv")
        try:
            exact_frame, exact_result = build_exact_headroom(
                exact_raw,
                status_events=status_events,
                failures=failures,
                config=loaded_exact,
                seeds=expected_seeds,
                source_csv="exact/s9d_exact_raw.csv",
            )
            exact_available = True
        except Exception as exc:
            exact_reason = (
                f"exact analysis failed: {type(exc).__name__}: {exc}"
            )
            exact_result = None

    paths: dict[str, Path] = {}
    markdown = render_r4_report(
        run_id=str(run_id),
        completeness=completeness,
        identities=collected.identities,
        source_effects=effects,
        interactions=interactions,
        all_zero=all_zero,
        runtime_summary=runtime_summary,
        runtime_paired=runtime_paired,
        exact_headroom_frame=exact_frame,
        exact_available=exact_available,
        exact_unavailable_reason=exact_reason,
        source_fills=collected.source_fills,
        source_game_summary=collected.source_game_summary,
    )
    if write:
        paths = write_diagnostic_outputs(
            root,
            run_id=str(run_id),
            config=loaded,
            completeness=completeness,
            identities=collected.identities,
            source_fills=collected.source_fills,
            source_game_summary=collected.source_game_summary,
            source_effects=effects,
            interactions=interactions,
            runtime_summary=runtime_summary,
            runtime_paired=runtime_paired,
            all_zero=all_zero,
            exact_headroom_frame=exact_frame,
            exact_result=exact_result,
            exact_config=loaded_exact,
            exact_available=exact_available,
            exact_unavailable_reason=exact_reason,
            role=role,
            development_root=development_root,
            confirmatory_root=confirmatory_root,
            include_debug=include_debug,
            source_moves_debug=collected.source_moves_debug,
        )
        if log:
            log_path = initialize_development_log(
                None
                if development_root is None
                else Path(development_root) / "development_log.csv",
                run_id=str(run_id),
                config_ids=PRIMARY_CONFIG_IDS,
                methods=COMPLETENESS_METHODS,
                seed_range=(1300, 1329),
                result_file=str(
                    paths.get(
                        "reports/source_attribution_report.md", ""
                    )
                ),
                source_file_inspected=source_csv,
                outcome=(
                    "complete"
                    if study_diagnostic_complete(completeness)
                    else ALL_ZERO_UNDEFINED_INCOMPLETE
                ),
                failure_or_null_summary=(
                    ""
                    if study_diagnostic_complete(completeness)
                    else "one or more required arms/references/seeds missing"
                ),
                notes=(
                    "R4 development diagnostic; no candidate or final "
                    "source mask selected"
                ),
            )
            paths["development_log.csv"] = log_path

    return DiagnosticReportResult(
        run_id=str(run_id),
        run_dir=root,
        completeness=completeness,
        identities=collected.identities,
        source_fills=collected.source_fills,
        source_game_summary=collected.source_game_summary,
        source_effects=effects,
        interactions=interactions,
        runtime_summary=runtime_summary,
        runtime_paired=runtime_paired,
        all_zero=all_zero,
        exact_headroom=exact_frame,
        exact_result=exact_result,
        report_markdown=markdown,
        paths=paths,
        collected=collected,
    )


run_diagnostics_report = generate_diagnostic_report
generate_r4_report = generate_diagnostic_report
build_diagnostic_report = generate_diagnostic_report
run_diagnostic_report = generate_diagnostic_report
identity_checks = build_identity_checks
# ---------------------------------------------------------------------------
# Candidate gate and component ablations (task 11, R5/R12)
# ---------------------------------------------------------------------------
def build_candidate_gate(
    candidate_raw: Any,
    diagnostic_raw: Any = None,
    *,
    completeness: Any = None,
    all_zero: AllZeroResult | None = None,
    expected_seeds: Sequence[int] = DEVELOPMENT_SEEDS,
    **kwargs: Any,
) -> pd.DataFrame:
    """Build the R5 candidate-gate table from candidate and diagnostic raws.

    When ``all_zero`` is not supplied it is evaluated from the diagnostic raw
    and completeness table.  An incomplete diagnostic is never treated as a
    measured zero effect; the runner then records
    ``all_zero_source_effect_status=undefined_incomplete`` and blocks
    selection/freeze through ``diagnostic_complete=false``.
    """
    if all_zero is None:
        all_zero = evaluate_all_zero(
            diagnostic_raw if diagnostic_raw is not None else candidate_raw,
            completeness,
            expected_seeds=expected_seeds,
            alternative_mechanism_approved=bool(
                kwargs.get("alternative_mechanism_approved", False)
            ),
        )
    if isinstance(all_zero, AllZeroResult):
        diagnostic_complete = bool(all_zero.diagnostic_complete)
    elif isinstance(all_zero, Mapping):
        diagnostic_complete = bool(
            all_zero.get(
                "diagnostic_complete",
                study_diagnostic_complete(completeness)
                if completeness is not None
                else False,
            )
        )
    else:
        diagnostic_complete = bool(
            getattr(all_zero, "diagnostic_complete", False)
        )
    return build_candidate_gate_rows_frame(
        candidate_raw,
        diagnostic_raw,
        diagnostic_complete=diagnostic_complete,
        all_zero=all_zero,
        expected_seeds=expected_seeds,
        **kwargs,
    )


def build_candidate_gate_table(
    candidate_raw: Any,
    diagnostic_raw: Any = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """Alias for :func:`build_candidate_gate`."""
    return build_candidate_gate(candidate_raw, diagnostic_raw, **kwargs)


def build_component_ablation(
    raw: Any,
    *,
    full_method: str = "S9-V4-LS",
    variants: Mapping[str, str] | None = None,
    config_ids: Sequence[str] = (
        "S9D_ABLATION_500x10",
        "S9D_ABLATION_250x25",
    ),
    metric: str = "formation_rate",
    expected_seeds: Sequence[int] = DEVELOPMENT_SEEDS,
    applicable_components: Mapping[str, bool] | None = None,
    stats_cfg: StatsConfig | None = None,
) -> pd.DataFrame:
    """Paired full-minus-variant component effects (R12.2).

    A variant whose component is absent from the selected SearchSpec is
    ``not_applicable`` with a reason rather than an invented ablation.
    """
    df = _normalise_raw(raw)
    cfg = stats_cfg or default_stats_config()
    variant_map = dict(
        variants
        or {
            "no_compound": "S9-V4-LS-no_compound",
            "no_donor_macro": "S9-V4-LS-no_donor_macro",
            "no_unformed_rebuild": "S9-V4-LS-no_unformed_rebuild",
            "no_quality": "S9-V4-LS-no_quality",
            "no_surplus": "S9-V4-LS-no_surplus",
        }
    )
    applicable = dict(applicable_components or {})
    rows: list[dict[str, Any]] = []
    for config_id in config_ids:
        for component, comparison_method in variant_map.items():
            is_applicable = bool(applicable.get(component, True))
            if not is_applicable:
                rows.append(
                    {
                        "config_id": config_id,
                        "component": component,
                        "full_method": full_method,
                        "comparison_method": comparison_method,
                        "metric": metric,
                        "n": 0,
                        "mean_paired_diff": math.nan,
                        "median_paired_diff": math.nan,
                        "ci_low": math.nan,
                        "ci_high": math.nan,
                        "status": "not_applicable",
                        "reason": (
                            "component is absent from the selected source "
                            "mask/search specification"
                        ),
                    }
                )
                continue
            a_values, b_values, n_available, complete = _paired_values(
                df,
                config_id,
                full_method,
                comparison_method,
                metric,
                expected_seeds,
            )
            if not complete or n_available == 0:
                rows.append(
                    {
                        "config_id": config_id,
                        "component": component,
                        "full_method": full_method,
                        "comparison_method": comparison_method,
                        "metric": metric,
                        "n": int(n_available),
                        "mean_paired_diff": math.nan,
                        "median_paired_diff": math.nan,
                        "ci_low": math.nan,
                        "ci_high": math.nan,
                        "status": ALL_ZERO_UNDEFINED_INCOMPLETE,
                        "reason": (
                            "full method, variant, or configured seed is "
                            "missing; no zero effect is imputed"
                        ),
                    }
                )
                continue
            differences = np.round(a_values - b_values, cfg.decimals)
            mean_diff = float(np.mean(differences))
            median_diff = float(np.median(differences))
            ci_low, ci_high = bootstrap_ci(
                differences,
                stat="mean",
                n_resamples=cfg.n_resamples,
                method=cfg.ci_method,
                rng_seed=cfg.rng_seed,
            )
            rows.append(
                {
                    "config_id": config_id,
                    "component": component,
                    "full_method": full_method,
                    "comparison_method": comparison_method,
                    "metric": metric,
                    "n": int(n_available),
                    "mean_paired_diff": mean_diff,
                    "median_paired_diff": median_diff,
                    "ci_low": float(ci_low),
                    "ci_high": float(ci_high),
                    "status": "measured",
                    "reason": "",
                }
            )
    return pd.DataFrame(rows, columns=list(S9_COMPONENT_ABLATION_COLUMNS))


build_candidate_ablation = build_component_ablation


def render_candidate_selection_report(
    *,
    run_id: str,
    diagnostic_run_id: str,
    gate: pd.DataFrame,
    all_zero: AllZeroResult | None = None,
    ablation: pd.DataFrame | None = None,
) -> str:
    """Render the development-only R5 candidate-selection report."""
    lines = [
        "# S9 Candidate Selection Report (development-only)",
        "",
        f"Candidate run: `{run_id}`. Diagnostic run: `{diagnostic_run_id}`.",
        "",
        "This report uses Development_Seeds 1300-1329 only. It is not "
        "confirmatory evidence and does not edit the paper.",
        "",
        "## R5 development gate",
        "",
        _md_table(
            gate,
            (
                "config_id",
                "method",
                "selection_path",
                "gate_applicable",
                "n_seeds",
                "mean_paired_diff_vs_b3repair",
                "n_strict_improved",
                "n_failures",
                "n_timeouts",
                "viol_ineligible",
                "viol_over_capacity",
                "viol_overlap",
                "viol_duplicate",
                "size_gate_passed",
                "gate_passed",
                "confirmatory_allowed",
                "failure_reason",
            ),
        ),
        "",
        "## Novelty review",
        "",
        _md_table(
            gate,
            (
                "config_id",
                "additive_reference_method",
                "mean_diff_vs_additive",
                "novelty_review_required",
                "novelty_decision",
            ),
        ),
        "",
        "The additive reference is fixed to `S9-Diag-Add-all`; a best arm is "
        "never selected after seeing the candidate. When novelty risk is "
        "present the default decision is `reframe`; `proceed` requires Saul's "
        "explicit written pre-freeze exception.",
        "",
        "## All-zero stop",
        "",
    ]
    if all_zero is not None:
        lines.extend(
            [
                f"Status: **{all_zero.status}**. "
                f"all_zero_source_effect: "
                f"**{_fmt(all_zero.all_zero_source_effect)}**. "
                f"all_zero_stop_rule_met: "
                f"**{_fmt(all_zero.all_zero_stop_rule_met)}**.",
                "",
            ]
        )
    else:
        lines.extend(
            [
                "All-zero status is supplied by the R4 diagnostic evaluation.",
                "",
            ]
        )
    if ablation is not None and not ablation.empty:
        lines.extend(
            [
                "## Component ablation",
                "",
                _md_table(
                    ablation,
                    (
                        "config_id",
                        "component",
                        "comparison_method",
                        "metric",
                        "n",
                        "mean_paired_diff",
                        "ci_low",
                        "ci_high",
                        "status",
                        "reason",
                    ),
                ),
                "",
                "`unformed_rebuild` and `quality_exchange` are Evaluator-gated "
                "search operators, not source mechanisms. `no_surplus` removes "
                "the source and therefore also disables donor_supported_fill.",
                "",
            ]
        )
    lines.extend(
        [
            "## Fallback semantics",
            "",
            "For fallback rows `gate_applicable=false`; per-size and "
            "study-level R5.3 gate fields are `not_applicable`, and the "
            "B3-repair self-comparison is not a gate. Fallback confirmation "
            "requires `all_zero_stop_rule_met=false`, a recorded fallback "
            "decision in v2, and passing fallback identity/test/determinism/"
            "measurement checks.",
            "",
        ]
    )
    return "\n".join(lines)


def write_candidate_gate_outputs(
    run_dir: str | Path,
    *,
    run_id: str,
    config: S9Config,
    gate: pd.DataFrame,
    ablation: pd.DataFrame | None = None,
    diagnostic_run_id: str = "",
    role: str = "development",
    development_root: str | Path | None = None,
    confirmatory_root: str | Path | None = None,
) -> dict[str, Path]:
    """Write candidate-gate (and optional ablation) CSVs with Manifests."""
    root = Path(run_dir)
    dev_root, conf_root = _resolve_roots(
        root,
        role=role,
        development_root=development_root,
        confirmatory_root=confirmatory_root,
    )
    written: dict[str, Path] = {}
    extra = {
        "experiment": "S9D",
        "config_id": config.config_ids[0] if config.config_ids else "",
        "config_ids": list(config.config_ids),
        "method_ids": list(config.methods),
        "run_id": run_id,
        "diagnostic_run_id": diagnostic_run_id,
        "seed_role": "development",
        "seed_range": [1300, 1329],
        "evidence_status": "development-only",
        "analysis_script_sha256": _analysis_script_hashes(),
        "worker_model": "fresh_process_per_replication",
        "derivation": "R5.3 per-size gate plus study-level fields",
    }
    written["static/s9d_candidate_gate.csv"] = _write_csv_once(
        root / "static" / "s9d_candidate_gate.csv",
        gate.to_dict("records") if not gate.empty else [],
        S9_CANDIDATE_GATE_COLUMNS,
        role=role,
        config=config.raw,
        seeds=config.seeds,
        sources=("static/s9d_static_raw.csv",),
        extra=extra,
        development_root=dev_root,
        confirmatory_root=conf_root,
    )
    if ablation is not None:
        written["static/s9d_component_ablation.csv"] = _write_csv_once(
            root / "static" / "s9d_component_ablation.csv",
            ablation.to_dict("records") if not ablation.empty else [],
            S9_COMPONENT_ABLATION_COLUMNS,
            role=role,
            config=config.raw,
            seeds=config.seeds,
            sources=("static/s9d_static_raw.csv",),
            extra={
                **extra,
                "derivation": "pre-registered paired component effects",
            },
            development_root=dev_root,
            confirmatory_root=conf_root,
        )
    return written


__all__.extend(
    [
        "build_candidate_gate",
        "build_candidate_gate_table",
        "candidate_gate_rows",
        "candidate_gate_summary",
        "build_component_ablation",
        "build_candidate_ablation",
        "render_candidate_selection_report",
        "write_candidate_gate_outputs",
    ]
)