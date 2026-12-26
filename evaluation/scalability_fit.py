"""V3.A26: log-log scalability fit (Requirement 20.6; the size grid comes from Requirement 14.4).

Reads the V3.12 scalability raw CSV (``evaluation/results/scalability_raw.csv``) and writes
three result files under ``evaluation/results/``. Each file gets a Manifest.

* ``scalability_fit.csv`` (primary). Uses only the complete cells. A cell is complete when
  every Method in the file has exactly 30 rows in it. For each Method, two OLS fits on the
  pooled rows of those cells: log(runtime_total_s) on log(n_edges), and log(peak_rss_mb)
  on log(n_edges).
* ``scalability_fit_sensitivity.csv``. The same fits on every row in the file, including the
  partial 32000 cell and the partial 256000 cell. Adds ``included_cells`` (the cells that
  contributed rows to that fit) and ``methods_missing_from_fit`` (every Method with no rows
  at one or more cells of the fit, so the 256000 gap is visible).
* ``scalability_256000_table.csv``. Descriptive means at 256000 players x 100 games for each
  Method, with status ``present``, ``partial (n of 30)``, or ``absent``. Nothing is fitted on
  this table.

INTERPRETATION RULE. The log-log slope is an elasticity. A slope of 1 means runtime grows in
proportion to candidate edges. A slope of 2 means runtime grows with the square of candidate
edges. The paper may call growth "linear" for a Method only when that Method's
``slope_interval_includes_1`` is True in the primary file.

Statistics. Natural logs are used throughout; the slope does not depend on the log base.
``slope_ci95_low`` and ``slope_ci95_high`` form a two-sided 95% t interval with n - 2
degrees of freedom. ``residual_sd`` is the residual standard error, sqrt(SSE / (n - 2)).
``r_squared`` is 1 - SSE / SST on the log response. ``max_abs_residual`` is the largest
absolute residual on the log scale.

Refusal rule. If any row used by a fit or table has a blank, non-numeric, or non-positive
value in ``n_edges``, ``runtime_total_s``, or ``peak_rss_mb``, the module raises ValueError
and writes nothing. Rows outside the fit's cells are excluded, not used. Their count and
cells are printed and recorded in each Manifest.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from evaluation.manifest import write_manifest

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "evaluation" / "results"
RAW_PATH = RESULTS_DIR / "scalability_raw.csv"
PRIMARY_NAME = "scalability_fit.csv"
SENSITIVITY_NAME = "scalability_fit_sensitivity.csv"
TABLE_256000_NAME = "scalability_256000_table.csv"

SEEDS_PER_CELL = 30
EXPECTED_COMPLETE_CELLS = 31
CI_LEVEL = 0.95
RESPONSES = ("runtime_total_s", "peak_rss_mb")
REQUIRED_COLUMNS = (
    "config_id",
    "method",
    "seed",
    "n_players",
    "n_games",
    "n_edges",
    "runtime_total_s",
    "peak_rss_mb",
)
POSITIVE_COLUMNS = ("n_edges", "runtime_total_s", "peak_rss_mb")
TABLE_PLAYERS = 256000
TABLE_GAMES = 100

FIT_COLUMNS = [
    "response",
    "method",
    "n_runs",
    "slope",
    "slope_ci95_low",
    "slope_ci95_high",
    "intercept",
    "r_squared",
    "residual_sd",
    "max_abs_residual",
    "slope_interval_includes_1",
    "n_cells",
]
SENSITIVITY_COLUMNS = FIT_COLUMNS + ["included_cells", "methods_missing_from_fit"]
TABLE_COLUMNS = [
    "n_players",
    "n_games",
    "method",
    "n_rows",
    "n_seeds",
    "mean_runtime_total_s",
    "mean_peak_rss_mb",
    "mean_n_edges",
    "status",
]


def expected_complete_cells() -> frozenset[str]:
    """Return the 31 cell names the V3.12 grid should produce as complete cells.

    The base grid is players in {50, 100, 250, 500, 1000} crossed with games in
    {5, 10, 25, 50, 100}. Requirement 14.4 extends the grid at 100 games to 2000, 4000,
    8000, 16000, 64000, and 128000 players. The 32000 and 256000 cells are partial and
    are not expected here.
    """
    base = {
        f"scalability_{players}x{games}"
        for players in (50, 100, 250, 500, 1000)
        for games in (5, 10, 25, 50, 100)
    }
    extended = {
        f"scalability_{players}x100"
        for players in (2000, 4000, 8000, 16000, 64000, 128000)
    }
    return frozenset(base | extended)


def load_raw(path: str | Path) -> pd.DataFrame:
    """Read a scalability raw CSV and check that every column the fit needs is present."""
    raw = pd.read_csv(path)
    missing = [column for column in REQUIRED_COLUMNS if column not in raw.columns]
    if missing:
        raise ValueError(
            f"{path}: missing required column(s) {missing}; "
            f"the scalability fit needs {list(REQUIRED_COLUMNS)}"
        )
    return raw


def complete_cells(raw: pd.DataFrame) -> list[str]:
    """Return the sorted config_ids in which every Method in ``raw`` has exactly 30 rows.

    A Method with no rows in a cell counts as 0 rows, so the cell is incomplete.
    """
    counts = raw.groupby(["config_id", "method"]).size().unstack(fill_value=0)
    done = counts.index[(counts == SEEDS_PER_CELL).all(axis=1)]
    return sorted(str(cell) for cell in done)


def check_expected_cells(cells: Sequence[str], expected: Iterable[str]) -> None:
    """Raise ValueError unless ``cells`` has exactly 31 entries and matches ``expected``."""
    expected_set = set(expected)
    got = set(cells)
    if len(cells) != EXPECTED_COMPLETE_CELLS or got != expected_set:
        raise ValueError(
            f"expected {EXPECTED_COMPLETE_CELLS} complete cells, got {len(cells)}; "
            f"missing from data: {sorted(expected_set - got)}; "
            f"unexpected in data: {sorted(got - expected_set)}"
        )


def _usable_rows(raw: pd.DataFrame, cells: Sequence[str] | None) -> pd.DataFrame:
    """Return the rows in ``cells`` (all rows when ``cells`` is None) with numeric columns.

    Raises ValueError when any returned row has a blank, non-numeric, or non-positive value
    in a column the fit takes a log of or averages.
    """
    rows = raw if cells is None else raw[raw["config_id"].isin(list(cells))]
    rows = rows.copy()
    for column in POSITIVE_COLUMNS:
        values = pd.to_numeric(rows[column], errors="coerce")
        bad = rows.index[(values.isna() | (values <= 0)).to_numpy()]
        if len(bad):
            offenders = rows.loc[bad[:5], ["config_id", "method", "seed"]].to_dict("records")
            raise ValueError(
                f"{len(bad)} row(s) have a blank, non-numeric, or non-positive {column}; "
                f"the scalability fit refuses to run. First offenders: {offenders}"
            )
        rows[column] = values.astype(float)
    return rows


def fit_loglog(n_edges: Sequence[float], response: Sequence[float]) -> dict[str, Any]:
    """OLS of log(response) on log(n_edges) with a 95% t interval on the slope.

    Returns the slope, its interval, the intercept, R squared, the residual standard
    error, the largest absolute residual, the run count, and whether the interval
    contains 1. Raises ValueError with fewer than 3 runs or when every n_edges is equal.
    """
    x = np.log(np.asarray(n_edges, dtype=float))
    y = np.log(np.asarray(response, dtype=float))
    n = int(x.size)
    if n < 3:
        raise ValueError(f"a log-log fit needs at least 3 runs, got {n}")
    x_mean = float(x.mean())
    y_mean = float(y.mean())
    sxx = float(np.sum((x - x_mean) ** 2))
    if sxx == 0.0:
        raise ValueError("every run has the same n_edges, so the slope is undefined")
    slope = float(np.sum((x - x_mean) * (y - y_mean)) / sxx)
    intercept = y_mean - slope * x_mean
    residuals = y - (intercept + slope * x)
    sse = float(np.sum(residuals**2))
    sst = float(np.sum((y - y_mean) ** 2))
    dof = n - 2
    residual_sd = math.sqrt(sse / dof)
    standard_error = residual_sd / math.sqrt(sxx)
    t_crit = float(stats.t.ppf(0.5 + CI_LEVEL / 2, dof))
    low = slope - t_crit * standard_error
    high = slope + t_crit * standard_error
    r_squared = 1.0 - sse / sst if sst > 0.0 else float("nan")
    return {
        "n_runs": n,
        "slope": slope,
        "slope_ci95_low": low,
        "slope_ci95_high": high,
        "intercept": intercept,
        "r_squared": r_squared,
        "residual_sd": residual_sd,
        "max_abs_residual": float(np.max(np.abs(residuals))),
        "slope_interval_includes_1": bool(low <= 1.0 <= high),
    }


def fit_table(
    raw: pd.DataFrame,
    cells: Sequence[str] | None = None,
    *,
    sensitivity: bool = False,
) -> pd.DataFrame:
    """Fit both responses for every Method on the rows in ``cells``.

    ``cells=None`` uses every row in ``raw``. The primary file calls this with the complete
    cells and ``sensitivity=False``. The sensitivity file calls it with ``cells=None`` and
    ``sensitivity=True``, which adds ``included_cells`` and ``methods_missing_from_fit``.
    One row is returned per (response, method). A Method with no rows in the fit is skipped.
    """
    rows = _usable_rows(raw, cells)
    fit_cells = sorted(rows["config_id"].unique())
    methods = sorted(raw["method"].unique())
    missing = [
        method
        for method in methods
        if set(rows.loc[rows["method"] == method, "config_id"]) != set(fit_cells)
    ]
    out: list[dict[str, Any]] = []
    for response in RESPONSES:
        for method in methods:
            sub = rows[rows["method"] == method]
            if sub.empty:
                continue
            fit = fit_loglog(sub["n_edges"], sub[response])
            record: dict[str, Any] = {"response": response, "method": method, **fit}
            record["n_cells"] = int(sub["config_id"].nunique())
            if sensitivity:
                record["included_cells"] = ";".join(sorted(sub["config_id"].unique()))
                record["methods_missing_from_fit"] = ";".join(missing)
            out.append(record)
    columns = SENSITIVITY_COLUMNS if sensitivity else FIT_COLUMNS
    return pd.DataFrame(out, columns=columns)


def size_table(
    raw: pd.DataFrame,
    n_players: int = TABLE_PLAYERS,
    n_games: int = TABLE_GAMES,
) -> pd.DataFrame:
    """Describe one size (default 256000 x 100) per Method. Nothing is fitted here.

    Every Method in ``raw`` gets one row. A Method with zero rows at that size is listed
    with ``n_rows`` 0, ``status`` "absent", and blank means.
    """
    cell = raw[(raw["n_players"] == n_players) & (raw["n_games"] == n_games)]
    cell = _usable_rows(cell, None)
    out: list[dict[str, Any]] = []
    nan = float("nan")
    for method in sorted(raw["method"].unique()):
        sub = cell[cell["method"] == method]
        n = len(sub)
        if n == 0:
            status = "absent"
        elif n == SEEDS_PER_CELL:
            status = "present"
        else:
            status = f"partial ({n} of {SEEDS_PER_CELL})"
        out.append(
            {
                "n_players": n_players,
                "n_games": n_games,
                "method": method,
                "n_rows": n,
                "n_seeds": int(sub["seed"].nunique()),
                "mean_runtime_total_s": float(sub["runtime_total_s"].mean()) if n else nan,
                "mean_peak_rss_mb": float(sub["peak_rss_mb"].mean()) if n else nan,
                "mean_n_edges": float(sub["n_edges"].mean()) if n else nan,
                "status": status,
            }
        )
    return pd.DataFrame(out, columns=TABLE_COLUMNS)


def run(
    raw_path: str | Path = RAW_PATH,
    results_dir: str | Path = RESULTS_DIR,
    expected_cells: Iterable[str] | None = None,
) -> list[Path]:
    """Write the primary, sensitivity, and 256000 outputs with their Manifests.

    When ``expected_cells`` is given, the complete cells must match it exactly (31 cells),
    or the function raises before writing anything. Returns the three written paths.
    """
    raw = load_raw(raw_path)
    cells = complete_cells(raw)
    if expected_cells is not None:
        check_expected_cells(cells, expected_cells)

    in_fit = raw["config_id"].isin(cells)
    excluded_counts = {
        str(cell): int(count)
        for cell, count in raw.loc[~in_fit, "config_id"].value_counts().sort_index().items()
    }
    primary = fit_table(raw, cells)
    sensitivity = fit_table(raw, None, sensitivity=True)
    table = size_table(raw)

    print(
        f"scalability fit: {len(cells)} complete cells, {int(in_fit.sum())} rows used, "
        f"{int((~in_fit).sum())} rows excluded as outside complete cells: {excluded_counts}"
    )

    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    primary_path = out_dir / PRIMARY_NAME
    primary.to_csv(primary_path, index=False)
    write_manifest(
        primary_path,
        sources=[Path(raw_path)],
        seeds=sorted(int(s) for s in raw.loc[in_fit, "seed"].unique()),
        extra={
            "fit": _fit_description("primary: complete cells only"),
            "complete_cells": cells,
            "n_complete_cells": len(cells),
            "seeds_per_cell": SEEDS_PER_CELL,
            "rows_used": int(in_fit.sum()),
            "rows_excluded": int((~in_fit).sum()),
            "excluded_rows_by_cell": excluded_counts,
        },
    )
    written.append(primary_path)

    sensitivity_path = out_dir / SENSITIVITY_NAME
    sensitivity.to_csv(sensitivity_path, index=False)
    write_manifest(
        sensitivity_path,
        sources=[Path(raw_path)],
        seeds=sorted(int(s) for s in raw["seed"].unique()),
        extra={
            "fit": _fit_description("sensitivity: every row in the raw file"),
            "rows_used": int(len(raw)),
            "rows_excluded": 0,
        },
    )
    written.append(sensitivity_path)

    table_path = out_dir / TABLE_256000_NAME
    table.to_csv(table_path, index=False)
    write_manifest(
        table_path,
        sources=[Path(raw_path)],
        extra={
            "table": "descriptive means at one size; no model is fitted on this table",
            "size": {"n_players": TABLE_PLAYERS, "n_games": TABLE_GAMES},
            "seeds_per_cell": SEEDS_PER_CELL,
        },
    )
    written.append(table_path)
    return written


def _fit_description(scope: str) -> dict[str, Any]:
    return {
        "scope": scope,
        "model": "OLS of log(response) on log(n_edges), one fit per response and Method, pooled over the rows in scope",
        "responses": list(RESPONSES),
        "log_base": "natural",
        "ci": f"two-sided {CI_LEVEL:.0%} t interval on the slope, df = n_runs - 2",
        "residual_sd": "residual standard error, sqrt(SSE / (n_runs - 2)), on the log scale",
        "interpretation": "log-log slope is an elasticity; slope 1 means growth in proportion to candidate edges",
        "linear_claim_rule": "the paper may say linear only where slope_interval_includes_1 is True",
    }


def main() -> int:
    """Write the three scalability fit outputs from the V3.12 raw CSV."""
    run(RAW_PATH, RESULTS_DIR, expected_cells=expected_complete_cells())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
