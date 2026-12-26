"""V3.A26: the scalability fit recovers a known power-law slope and refuses bad input.

Requirement 20.6 (log-log fit with a 95% slope interval and residual diagnostics) and
Requirement 14.4 (the scalability grid). Every test works on synthetic CSVs written to
``tmp_path``. None of them reads or writes ``evaluation/results/``.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from evaluation import scalability_fit as sf

SEEDS = 30
SIZES = (100, 400, 1600, 6400, 25600, 102400)
TRUE_SLOPE = 1.3


def _rows(
    config_id: str,
    method: str,
    n_rows: int,
    edges_base: float,
    rng: np.random.Generator,
    *,
    slope: float = TRUE_SLOPE,
    seed_offset: int = 0,
) -> pd.DataFrame:
    """Build ``n_rows`` raw-style rows for one (cell, method) with a power-law runtime."""
    edges = np.maximum(1, np.rint(edges_base * np.exp(rng.normal(0.0, 0.05, n_rows))))
    runtime = 0.5 * edges**slope * np.exp(rng.normal(0.0, 0.2, n_rows))
    rss = 40.0 * edges**0.8 * np.exp(rng.normal(0.0, 0.1, n_rows))
    return pd.DataFrame(
        {
            "config_id": config_id,
            "method": method,
            "seed": np.arange(seed_offset, seed_offset + n_rows),
            "n_players": 1000,
            "n_games": 10,
            "n_edges": edges.astype(int),
            "runtime_total_s": runtime,
            "peak_rss_mb": rss,
        }
    )


def _write(df: pd.DataFrame, path) -> str:
    df.to_csv(path, index=False)
    return str(path)


def test_power_law_slope_lies_inside_reported_interval(tmp_path) -> None:
    """A synthetic runtime = 0.5 * edges^1.3 * lognormal noise fit recovers 1.3 inside its 95% CI."""
    rng = np.random.default_rng(20260117)
    frames = [
        _rows(f"syn_{i}", "M", SEEDS, float(size), rng)
        for i, size in enumerate(SIZES)
    ]
    raw = pd.concat(frames, ignore_index=True)

    cells = sf.complete_cells(raw)
    assert len(cells) == len(SIZES)
    table = sf.fit_table(raw, cells)

    runtime = table[table["response"] == "runtime_total_s"].iloc[0]
    assert runtime["method"] == "M"
    assert runtime["n_runs"] == SEEDS * len(SIZES)
    assert runtime["n_cells"] == len(SIZES)
    assert runtime["slope_ci95_low"] < TRUE_SLOPE < runtime["slope_ci95_high"]
    assert runtime["slope"] == pytest.approx(TRUE_SLOPE, abs=0.05)
    assert bool(runtime["slope_interval_includes_1"]) is False
    assert runtime["residual_sd"] > 0
    assert runtime["max_abs_residual"] >= 0
    assert 0.0 < runtime["r_squared"] <= 1.0


def test_input_without_n_edges_fails_and_names_the_column(tmp_path) -> None:
    """A raw CSV with no n_edges column is refused with a message that names n_edges."""
    rng = np.random.default_rng(1)
    df = _rows("syn_0", "M", SEEDS, 100.0, rng).drop(columns=["n_edges"])
    path = _write(df, tmp_path / "no_edges.csv")

    with pytest.raises(ValueError, match="n_edges"):
        sf.run(path, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_complete_cell_selection_excludes_short_and_incomplete_cells() -> None:
    """A cell with 29 seeds for one Method, or with a Method missing entirely, is not complete."""
    rng = np.random.default_rng(2)
    complete = pd.concat(
        [
            _rows("cell_ok", "M1", SEEDS, 200.0, rng),
            _rows("cell_ok", "M2", SEEDS, 200.0, rng),
        ],
        ignore_index=True,
    )
    short_seed = pd.concat(
        [
            _rows("cell_29", "M1", SEEDS, 400.0, rng),
            _rows("cell_29", "M2", SEEDS - 1, 400.0, rng),
        ],
        ignore_index=True,
    )
    missing_method = _rows("cell_missing", "M1", SEEDS, 800.0, rng)
    raw = pd.concat([complete, short_seed, missing_method], ignore_index=True)

    assert sf.complete_cells(raw) == ["cell_ok"]

    table = sf.fit_table(raw, sf.complete_cells(raw))
    assert set(table["method"]) == {"M1", "M2"}
    assert set(table["n_cells"]) == {1}
    assert set(table["n_runs"]) == {SEEDS}


def test_256000_style_table_marks_missing_method_absent_and_does_not_fit_it() -> None:
    """A method with zero rows at the size is listed as absent with blank means, not fitted."""
    rng = np.random.default_rng(3)
    elsewhere = pd.concat(
        [
            _rows("scalability_1000x100", "M1", SEEDS, 1000.0, rng),
            _rows("scalability_1000x100", "M2", SEEDS, 1000.0, rng),
            _rows("scalability_1000x100", "M3", SEEDS, 1000.0, rng),
        ],
        ignore_index=True,
    )
    big = pd.concat(
        [
            _rows("scalability_256000x100", "M1", SEEDS, 256000.0, rng),
            _rows("scalability_256000x100", "M3", 12, 256000.0, rng),
        ],
        ignore_index=True,
    )
    big["n_players"] = 256000
    big["n_games"] = 100
    raw = pd.concat([elsewhere, big], ignore_index=True)

    table = sf.size_table(raw, n_players=256000, n_games=100).set_index("method")

    assert list(table.index) == ["M1", "M2", "M3"]
    assert table.loc["M1", "status"] == "present"
    assert table.loc["M1", "n_rows"] == SEEDS
    assert table.loc["M3", "status"] == "partial (12 of 30)"
    assert table.loc["M3", "n_rows"] == 12
    assert table.loc["M2", "status"] == "absent"
    assert table.loc["M2", "n_rows"] == 0
    assert table.loc["M2", "n_seeds"] == 0
    assert math.isnan(table.loc["M2", "mean_runtime_total_s"])
    assert math.isnan(table.loc["M2", "mean_peak_rss_mb"])
    assert math.isnan(table.loc["M2", "mean_n_edges"])
    assert "slope" not in table.columns


def test_blank_runtime_total_s_makes_the_script_raise(tmp_path) -> None:
    """A blank runtime_total_s on any row used by the fit stops the run before any output is written."""
    rng = np.random.default_rng(4)
    df = pd.concat(
        [
            _rows(f"syn_{i}", "M", SEEDS, float(size), rng)
            for i, size in enumerate(SIZES)
        ],
        ignore_index=True,
    )
    df.loc[17, "runtime_total_s"] = np.nan
    path = _write(df, tmp_path / "blank.csv")

    with pytest.raises(ValueError, match="runtime_total_s"):
        sf.run(path, tmp_path / "out")
    assert not (tmp_path / "out").exists()
