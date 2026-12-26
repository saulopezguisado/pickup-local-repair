"""V3 step 9: dynamic configurations write run time, and static rows keep their shape.

The dynamic worker times the Simulator run (``runtime_s``), the scoring graph build
(``graph_build_s``), their sum (``runtime_total_s``) and the worker's peak memory
(``peak_rss_mb``), as the static worker does. Both tests run through
``evaluation.smoke_run`` with the smoke root and the temporary parent under
``tmp_path``, so the real ``evaluation/smoke/`` and ``/tmp`` are not written.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from evaluation import run_all, smoke_run
from evaluation import runner
from evaluation.runner import RAW_COLUMNS

_REPO_ROOT = Path(__file__).resolve().parents[2]
_E3 = _REPO_ROOT / "evaluation" / "configs" / "e3_cancellation.toml"
_BASELINE = _REPO_ROOT / "evaluation" / "configs" / "baseline.toml"

_N_SEEDS = 3
# E3 sweeps six cancellation probabilities over eight methods (e3_cancellation.toml):
# B1 to B4, Proposed, and the three recovery variants added under V3.A17 (D29).
_E3_ROWS = 6 * 8 * _N_SEEDS

_TIMING_COLS = ("runtime_s", "runtime_total_s", "graph_build_s", "peak_rss_mb")


def _read_raw(out: Path, stem: str) -> tuple[list[str], list[dict[str, str]]]:
    with (out / f"{stem}_raw.csv").open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        return list(reader.fieldnames or []), rows


def _small_static_config(config_dir: Path) -> Path:
    """Write a 12-player, 3-game static config that inherits the baseline by absolute path."""
    config_dir.mkdir(parents=True, exist_ok=True)
    path = config_dir / "static_shape.toml"
    base = json.dumps(str(_BASELINE.with_suffix("")))
    path.write_text(
        'id = "STATIC_SHAPE"\n'
        f"base = {base}\n"
        "simulate = false\n"
        "[run]\n"
        'methods = ["B1", "Proposed"]\n'
        "n_seeds = 30\n"
        "[scenario]\n"
        "n_players = 12\n"
        "n_games = 3\n",
        encoding="utf-8",
    )
    return path


@pytest.mark.criteria("14.5", "16.1", "20.6")
def test_e3_dynamic_rows_have_nonblank_runtime(tmp_path):
    """Every dynamic E3 row over three seeds carries runtime_s and runtime_total_s."""
    smoke_root = tmp_path / "evaluation" / "smoke"
    smoke_root.mkdir(parents=True)
    out = smoke_root / "e3_three_seeds"
    code = smoke_run.main(
        [str(_E3), "--out", str(out), "--seeds", str(_N_SEEDS)],
        smoke_root=smoke_root,
        temp_parent=tmp_path,
    )
    assert code == smoke_run.EXIT_OK

    _, rows = _read_raw(out, "e3")
    assert len(rows) == _E3_ROWS
    for row in rows:
        where = (row["config_id"], row["method"], row["seed"])
        for col in _TIMING_COLS:
            assert row[col] != "", (where, col)
            assert float(row[col]) >= 0.0, (where, col)
        assert float(row["runtime_s"]) > 0.0, where
        # runtime_total_s is runtime_s plus graph_build_s, so it cannot be smaller.
        assert float(row["runtime_total_s"]) >= float(row["runtime_s"]), where


@pytest.mark.criteria("14.5", "16.1")
def test_static_rows_keep_columns_and_timing_fields(tmp_path):
    """A static run keeps the full RAW_COLUMNS shape and its own timing fields."""
    config = _small_static_config(tmp_path / "configs")
    smoke_root = tmp_path / "evaluation" / "smoke"
    smoke_root.mkdir(parents=True)
    out = smoke_root / "static_shape"
    code = smoke_run.main(
        [str(config), "--out", str(out), "--seeds", "2"],
        smoke_root=smoke_root,
        temp_parent=tmp_path,
    )
    assert code == smoke_run.EXIT_OK

    header, rows = _read_raw(out, "static_shape")
    assert header == list(RAW_COLUMNS)
    assert len(rows) == 2 * 2
    for row in rows:
        for col in _TIMING_COLS:
            assert row[col] != "", (row["method"], row["seed"], col)
        # Dynamic-only metrics stay undefined on a static row (Req 6.11).
        assert row["recovery_rate_undefined"] == "True"
        assert row["donor_candidate_events_undefined"] == "True"


@pytest.mark.criteria("16.7")
def test_dynamic_agg_includes_runtime_s_and_stats_do_not():
    """runtime_s is a descriptive aggregate for dynamic runs, but not a stats (Holm) metric."""
    assert "runtime_s" in runner._DYNAMIC_AGG_METRICS
    assert "runtime_s" in runner._STATIC_AGG_METRICS
    assert "runtime_s" not in run_all._DYNAMIC_STATS_METRICS
