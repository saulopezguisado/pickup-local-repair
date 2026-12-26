"""Exact B5 one-solve runner and configured-seed gap analysis (task 6).

Covers S9-R4.7, R6.7, R8.1-R8.9, R10.5, R13.7, and R13.8:

* one timed B5 solve supplies the raw row, status/failure evidence, D18
  accounting, and exact reference;
* the configured seed frame is preserved with left joins, including failed
  solves whose raw row is absent;
* FEASIBLE, blank-status, failed, and missing-row cases reconcile to the
  configured seed count;
* raw exact gaps stay blank and derived gaps use Evaluator objective levels,
  exact/zero-formation/equal-formation domains, type-7 quantiles, and the
  B5 reference identity;
* development exact grids use all seeds without a keep/drop rule.
"""

from __future__ import annotations

import math
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from evaluation.manifest import manifest_path_for
from evaluation.runner import _config_from, _scenario_from
from evaluation.s9 import analyze_exact as ax
from evaluation.s9.runner import (
    B5SolveRecord,
    S9CellRun,
    S9RunSpec,
    create_run_context,
    exact_reference_records,
    run_cells,
)
from evaluation.s9.schemas import (
    S9_B5_REFERENCE_IDENTITY_COLUMNS,
    S9_EXACT_CELL_STATUS_COLUMNS,
    S9_EXACT_DROPPED_SIZE_COLUMNS,
    S9_EXACT_GAP_SUMMARY_COLUMNS,
    S9_EXACT_RUNTIME_COLUMNS,
    S9_EXACT_STATUS_EVENT_COLUMNS,
)

ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT / "evaluation" / "configs" / "baseline.toml"
NAN = float("nan")


# ---------------------------------------------------------------------------
# Fixture helpers
# ---------------------------------------------------------------------------
def _seed_frame(config_id: str, seeds, n_players=None, n_games=None):
    if n_players is None or n_games is None:
        parsed = ax.size_for_config_id(config_id)
        n_players = parsed[0] if n_players is None else n_players
        n_games = parsed[1] if n_games is None else n_games
    return pd.DataFrame(
        {
            "config_id": [config_id] * len(seeds),
            "seed": list(seeds),
            "n_players": [n_players] * len(seeds),
            "n_games": [n_games] * len(seeds),
        }
    )


def _raw_row(
    config_id: str,
    method: str,
    seed: int,
    *,
    solver_status="",
    exact_label="",
    formed_count=0,
    quality=0.0,
    formation_gap=NAN,
    quality_gap=NAN,
    formation_gap_undefined=True,
    quality_gap_undefined=True,
    runtime_s=0.1,
    runtime_total_s=0.2,
    peak_rss_mb=10.0,
    n_players=None,
    n_games=None,
    include_gap_schema=True,
):
    row = {
        "config_id": config_id,
        "method": method,
        "seed": int(seed),
        "solver_status": solver_status,
        "exact_label": exact_label,
        "formed_count": formed_count,
        "quality": quality,
        "runtime_s": runtime_s,
        "runtime_total_s": runtime_total_s,
        "peak_rss_mb": peak_rss_mb,
    }
    if n_players is not None:
        row["n_players"] = n_players
    if n_games is not None:
        row["n_games"] = n_games
    if include_gap_schema:
        row.update(
            {
                "formation_gap": formation_gap,
                "quality_gap": quality_gap,
                "formation_gap_undefined": formation_gap_undefined,
                "quality_gap_undefined": quality_gap_undefined,
            }
        )
    return row


def _event(
    config_id: str,
    seed: int,
    event_type: str,
    *,
    solver_status="",
    exact_label="",
    stage_status="completed",
    bound="",
    reason="",
):
    return {
        "config_id": config_id,
        "seed": int(seed),
        "solver_status": solver_status,
        "exact_label": exact_label,
        "stage_status": stage_status,
        "bound": bound,
        "event_type": event_type,
        "gaps_defined": False,
        "reason": reason,
        "source_csv": "",
    }


def _failure(config_id: str, seed: int, failure_type: str, method="B5"):
    return {
        "config_id": config_id,
        "method": method,
        "seed": int(seed),
        "failure_type": failure_type,
    }


def _tiny_scenario(name: str = "s9_exact_fixture"):
    raw = tomllib.loads(BASELINE.read_text(encoding="utf-8"))
    scenario = dict(raw["scenario"])
    scenario.update(
        {
            "name": name,
            "n_players": 40,
            "n_games": 4,
            "n_fields": 4,
            "region": "bbox",
        }
    )
    return _scenario_from(scenario)


def _engine_config(seed: int = 1300):
    raw = tomllib.loads(BASELINE.read_text(encoding="utf-8"))
    return _config_from(raw["config"], seed)


def _context(tmp_path: Path, run_id: str = "exact-test"):
    spec = S9RunSpec(
        run_id=run_id,
        run_type="diagnostic",
        experiment="S9D",
        config_ids=("S9D_EXACT_50x5",),
        method_ids=("B5",),
        method_roles={"B5": "exact_benchmark"},
        seed_role="development",
        family_id="S9_DEVELOPMENT",
        seeds=(1300, 1301),
        amendment_sha256="a" * 64,
        amendment_ancestor_sha256="a" * 64,
        evidence_status="development-only",
    )
    return create_run_context(
        spec,
        role="diagnostic",
        amendment={"amendment_version": 1},
        output_root=tmp_path,
        in_process=True,
    )


def _cell(methods=("B5",), seeds=(1300, 1301), config_id="S9D_EXACT_50x5"):
    return S9CellRun(
        config_id=config_id,
        scenario=_tiny_scenario(),
        config=_engine_config(),
        methods=tuple(methods),
        seeds=tuple(seeds),
        simulate=False,
        sim_params=None,
    )


# ---------------------------------------------------------------------------
# One timed B5 solve supplies every B5 view
# ---------------------------------------------------------------------------
@pytest.mark.criteria("8.1", "8.3", "8.8", "8.9", "13.7", "13.8")
def test_one_timed_b5_solve_supplies_raw_status_and_exact_reference(
    tmp_path, monkeypatch
):
    calls: list[int] = []

    def fake_b5_worker(payload):
        seed = int(payload["seed"])
        calls.append(seed)
        return B5SolveRecord(
            config_id=str(payload["config_id"]),
            seed=seed,
            raw=(),
            evaluation=None,
            metrics={"runtime_s": (0.01, False)},
            info={
                "formed_count": 0,
                "quality": 0.0,
                "solver_status": "OPTIMAL",
                "solver_bound": None,
                "exact_label": "exact",
                "runtime_total_s": 0.011,
            },
            status="OPTIMAL",
            bound=None,
            label="exact",
            runtime_s=0.01,
            graph_build_s=0.001,
            peak_rss_mb=1.0,
        )

    monkeypatch.setattr("evaluation.s9.runner.b5_worker", fake_b5_worker)
    context = _context(tmp_path)
    rows = run_cells(
        context,
        [_cell(methods=("B5",), seeds=(1300, 1301))],
        write_outputs=False,
    )
    # Repeating the cell must reuse the same records, never solve B5 again.
    run_cells(
        context,
        [_cell(methods=("B5",), seeds=(1300, 1301))],
        write_outputs=False,
    )

    assert calls == [1300, 1301]
    assert len(rows) == 2
    assert set(context.b5_records) == {
        ("S9D_EXACT_50x5", 1300),
        ("S9D_EXACT_50x5", 1301),
    }
    references = exact_reference_records(context.b5_records)
    assert set(references) == set(context.b5_records)
    for row in rows:
        assert row["method"] == "B5"
        assert math.isnan(row["formation_gap"])
        assert math.isnan(row["quality_gap"])
        assert row["formation_gap_undefined"] is True
        assert row["quality_gap_undefined"] is True
        assert row["search_stop_reason"] == "completed_no_improvement"
        assert row["runtime_s"] == pytest.approx(0.01)
        assert row["runtime_total_s"] == pytest.approx(0.011)


@pytest.mark.criteria("8.3", "13.8")
def test_solver_failed_and_timeout_records_have_no_raw_row():
    failed = B5SolveRecord(
        config_id="S9D_EXACT_50x5",
        seed=1300,
        status="INFEASIBLE",
        label="failed",
    )
    timeout = B5SolveRecord(
        config_id="S9D_EXACT_50x5",
        seed=1301,
        failure_type="timeout",
        error="exceeded 300s",
    )
    assert failed.is_failed and not failed.is_exact
    assert timeout.is_failed and not timeout.is_exact
    assert not exact_reference_records(
        {("S9D_EXACT_50x5", 1300): failed, ("S9D_EXACT_50x5", 1301): timeout}
    )


# ---------------------------------------------------------------------------
# Configured-seed accounting and reconciliation
# ---------------------------------------------------------------------------
@pytest.mark.criteria("8.2", "8.3", "8.4", "8.5", "13.7", "13.8")
def test_feasible_blank_failed_and_missing_rows_reconcile_to_configured_seeds():
    config_id = "S9C_EXACT_50x5"
    seeds = list(range(1400, 1406))
    seed_frame = _seed_frame(config_id, seeds)
    raw = pd.DataFrame(
        [
            _raw_row(
                config_id,
                "B5",
                1400,
                solver_status="OPTIMAL",
                exact_label="exact",
                formed_count=1,
                quality=1.0,
            ),
            _raw_row(
                config_id,
                "B5",
                1401,
                solver_status="FEASIBLE",
                exact_label="non-exact",
                formed_count=1,
                quality=0.5,
            ),
            _raw_row(
                config_id,
                "B5",
                1402,
                solver_status="",
                exact_label="",
                formed_count=1,
                quality=0.5,
            ),
            _raw_row(
                config_id,
                "B5",
                1405,
                solver_status="OPTIMAL",
                exact_label="exact",
                formed_count=0,
                quality=0.0,
            ),
            _raw_row(
                config_id,
                "M",
                1400,
                formed_count=1,
                quality=0.4,
            ),
            _raw_row(
                config_id,
                "M",
                1401,
                formed_count=0,
                quality=0.0,
            ),
            _raw_row(
                config_id,
                "M",
                1402,
                formed_count=1,
                quality=0.5,
            ),
            _raw_row(
                config_id,
                "M",
                1403,
                formed_count=0,
                quality=0.0,
            ),
        ]
    )
    events = pd.DataFrame(
        [
            _event(
                config_id,
                1401,
                "non_exact",
                solver_status="FEASIBLE",
                exact_label="non-exact",
            ),
            _event(
                config_id,
                1402,
                "non_exact",
                solver_status="",
                exact_label="",
            ),
            _event(
                config_id,
                1403,
                "solver_failed",
                solver_status="INFEASIBLE",
                exact_label="failed",
            ),
            _event(
                config_id,
                1404,
                "timeout",
                stage_status="timeout",
            ),
        ]
    )
    failures = pd.DataFrame(
        [
            _failure(config_id, 1403, "solver_failed"),
            _failure(config_id, 1404, "timeout"),
        ]
    )

    result = ax.analyze_exact(
        raw,
        seed_frame=seed_frame,
        status_events=events,
        failures=failures,
        source_csv="exact/s9c_exact_raw.csv",
    )
    cell = result.cell_status.iloc[0]
    assert int(cell["n_total_seeds"]) == 6
    assert int(cell["n_optimal"]) == 2
    assert int(cell["n_non_exact"]) == 2
    assert int(cell["n_failed"]) == 2
    assert int(cell["n_solver_status_blank"]) == 1
    assert int(cell["n_exact_label_exact"]) == 2
    assert int(cell["min_required"]) == ax.d18_min_required(6) == 6
    assert bool(cell["kept"]) is False
    assert cell["cell_gap_status"] == ax.DROPPED_BY_D18

    dropped = result.dropped_sizes.iloc[0]
    assert int(dropped["n_seeds"]) == 6
    assert int(dropped["n_optimal"]) == 2
    assert int(dropped["min_required"]) == 6
    assert ax.DROPPED_BY_D18 in dropped["reason"]

    assert list(result.status_events["event_type"]) == [
        "non_exact",
        "non_exact",
        "solver_failed",
        "timeout",
    ]

    identity = result.b5_reference_identity.iloc[0]
    assert int(identity["n_total_seeds"]) == 6
    assert int(identity["n_raw"]) == 4
    assert int(identity["n_missing"]) == 2
    assert int(identity["n_failed"]) == 2
    assert int(identity["n_optimal"]) == 2
    assert int(identity["n_exact_reference"]) == 2
    assert int(identity["raw_formation_gap_nonblank"]) == 0
    # 1400 has Y=1; 1405 is exact but forms zero games.
    assert int(identity["derived_gap_n_defined"]) == 1
    assert int(identity["derived_gap_zero_n"]) == 1
    assert float(identity["derived_gap_mean"]) == 0.0
    assert float(identity["derived_zero_gap_share"]) == 1.0
    assert identity["formula"] == ax.B5_REFERENCE_FORMULA

    # Dropped size: no gap claim, but the undefined cells remain explicit.
    assert set(result.gap_summary["n_gap_defined"]) == {0}
    assert set(result.gap_summary["n_gap_undefined"]) == {6}
    assert set(result.gap_summary["cell_gap_status"]) == {ax.DROPPED_BY_D18}


@pytest.mark.criteria("8.4", "13.8")
def test_unaccounted_missing_b5_row_is_analysis_failure():
    config_id = "S9C_EXACT_50x5"
    seed_frame = _seed_frame(config_id, [1400, 1401])
    raw = pd.DataFrame(
        [
            _raw_row(
                config_id,
                "B5",
                1400,
                solver_status="OPTIMAL",
                exact_label="exact",
                formed_count=1,
                quality=1.0,
            )
        ]
    )
    with pytest.raises(ax.ExactAnalysisError, match="no raw row"):
        ax.analyze_exact(raw, seed_frame=seed_frame)

    lenient = ax.analyze_exact(raw, seed_frame=seed_frame, strict=False)
    assert int(lenient.cell_status.iloc[0]["n_failed"]) == 1
    assert lenient.issues == (f"{config_id}/1401",)


@pytest.mark.criteria("8.3", "8.4")
def test_optimal_without_exact_label_is_rejected():
    config_id = "S9D_EXACT_50x5"
    seed_frame = _seed_frame(config_id, [1300])
    raw = pd.DataFrame(
        [
            _raw_row(
                config_id,
                "B5",
                1300,
                solver_status="OPTIMAL",
                exact_label="non-exact",
                formed_count=1,
                quality=1.0,
            )
        ]
    )
    with pytest.raises(ax.ExactAnalysisError, match="exact_label=exact"):
        ax.analyze_exact(raw, seed_frame=seed_frame)


@pytest.mark.criteria("8.4", "13.8")
def test_duplicate_raw_keys_status_events_and_failures_are_rejected():
    config_id = "S9D_EXACT_50x5"
    seed_frame = _seed_frame(config_id, [1300])
    duplicate_raw = pd.DataFrame(
        [
            _raw_row(
                config_id,
                "B5",
                1300,
                solver_status="OPTIMAL",
                exact_label="exact",
                formed_count=1,
                quality=1.0,
            ),
            _raw_row(
                config_id,
                "B5",
                1300,
                solver_status="OPTIMAL",
                exact_label="exact",
                formed_count=1,
                quality=1.0,
            ),
        ]
    )
    with pytest.raises(ax.ExactAnalysisError, match="duplicate raw"):
        ax.analyze_exact(duplicate_raw, seed_frame=seed_frame)

    raw = pd.DataFrame(
        [
            _raw_row(
                config_id,
                "B5",
                1300,
                solver_status="FEASIBLE",
                exact_label="non-exact",
                formed_count=1,
                quality=1.0,
            )
        ]
    )
    duplicate_events = pd.DataFrame(
        [
            _event(config_id, 1300, "non_exact"),
            _event(config_id, 1300, "non_exact"),
        ]
    )
    with pytest.raises(ax.ExactAnalysisError, match="duplicate status event"):
        ax.analyze_exact(
            raw, seed_frame=seed_frame, status_events=duplicate_events
        )

    duplicate_failures = pd.DataFrame(
        [
            _failure(config_id, 1300, "solver_failed"),
            _failure(config_id, 1300, "solver_failed"),
        ]
    )
    with pytest.raises(ax.ExactAnalysisError, match="duplicate failure"):
        ax.analyze_exact(
            raw, seed_frame=seed_frame, failures=duplicate_failures
        )


# ---------------------------------------------------------------------------
# Raw-gap invariant and derived domains
# ---------------------------------------------------------------------------
@pytest.mark.criteria("8.3", "8.8", "8.9")
def test_nonblank_raw_gap_or_bad_undefined_flag_is_rejected():
    config_id = "S9D_EXACT_50x5"
    seed_frame = _seed_frame(config_id, [1300])
    good = _raw_row(
        config_id,
        "B5",
        1300,
        solver_status="OPTIMAL",
        exact_label="exact",
        formed_count=1,
        quality=1.0,
    )
    with pytest.raises(ax.ExactAnalysisError, match="formation_gap"):
        ax.analyze_exact(
            pd.DataFrame([{**good, "formation_gap": 0.0}]),
            seed_frame=seed_frame,
        )
    with pytest.raises(ax.ExactAnalysisError, match="quality_gap"):
        ax.analyze_exact(
            pd.DataFrame([{**good, "quality_gap": 0.0}]),
            seed_frame=seed_frame,
        )
    with pytest.raises(ax.ExactAnalysisError, match="formation_gap_undefined"):
        ax.analyze_exact(
            pd.DataFrame([{**good, "formation_gap_undefined": False}]),
            seed_frame=seed_frame,
        )
    missing_flag = {k: v for k, v in good.items() if k != "quality_gap_undefined"}
    with pytest.raises(ax.ExactAnalysisError, match="incomplete"):
        ax.analyze_exact(
            pd.DataFrame([missing_flag]), seed_frame=seed_frame
        )


@pytest.mark.criteria("8.6", "8.7", "8.8", "8.9")
def test_gap_domains_type7_quantiles_and_zero_gap_shares():
    config_id = "S9D_EXACT_50x5"
    seeds = [1300, 1301, 1302, 1303]
    seed_frame = _seed_frame(config_id, seeds)
    raw = pd.DataFrame(
        [
            _raw_row(
                config_id,
                "B5",
                1300,
                solver_status="OPTIMAL",
                exact_label="exact",
                formed_count=2,
                quality=1.0,
            ),
            _raw_row(
                config_id,
                "B5",
                1301,
                solver_status="OPTIMAL",
                exact_label="exact",
                formed_count=4,
                quality=2.0,
            ),
            _raw_row(
                config_id,
                "B5",
                1302,
                solver_status="OPTIMAL",
                exact_label="exact",
                formed_count=0,
                quality=0.0,
            ),
            _raw_row(
                config_id,
                "B5",
                1303,
                solver_status="OPTIMAL",
                exact_label="exact",
                formed_count=2,
                quality=3.0,
            ),
            _raw_row(
                config_id,
                "M",
                1300,
                formed_count=1,
                quality=0.5,
            ),
            _raw_row(
                config_id,
                "M",
                1301,
                formed_count=4,
                quality=1.0,
            ),
            _raw_row(
                config_id,
                "M",
                1302,
                formed_count=0,
                quality=0.0,
            ),
            _raw_row(
                config_id,
                "M",
                1303,
                formed_count=1,
                quality=0.4,
            ),
        ]
    )
    result = ax.analyze_exact(raw, seed_frame=seed_frame)
    formation = result.gap_summary.loc[
        (result.gap_summary["method"] == "M")
        & (result.gap_summary["gap_type"] == "formation")
    ].iloc[0]
    assert int(formation["n_gap_defined"]) == 3
    assert int(formation["n_gap_undefined"]) == 1
    assert float(formation["mean"]) == pytest.approx(1.0 / 3.0)
    assert float(formation["median"]) == pytest.approx(0.5)
    assert float(formation["q1"]) == pytest.approx(0.25)
    assert float(formation["q3"]) == pytest.approx(0.5)
    assert int(formation["n_gap_zero"]) == 1
    assert float(formation["zero_gap_share"]) == pytest.approx(1.0 / 3.0)
    assert formation["quantile_method"] == "linear"
    assert formation["condition"] == ax.FORMATION_CONDITION

    quality = result.gap_summary.loc[
        (result.gap_summary["method"] == "M")
        & (result.gap_summary["gap_type"] == "quality")
    ].iloc[0]
    # Only 1301 has Y_method == Y_exact and Q_exact > 0.
    assert int(quality["n_gap_defined"]) == 1
    assert int(quality["n_gap_undefined"]) == 3
    assert float(quality["mean"]) == pytest.approx(0.5)
    assert math.isnan(float(quality["sd"]))
    assert int(quality["n_gap_zero"]) == 0
    assert float(quality["zero_gap_share"]) == 0.0
    assert quality["condition"] == ax.QUALITY_CONDITION

    b5_formation = result.gap_summary.loc[
        (result.gap_summary["method"] == "B5")
        & (result.gap_summary["gap_type"] == "formation")
    ].iloc[0]
    assert int(b5_formation["n_gap_defined"]) == 3
    assert int(b5_formation["n_gap_zero"]) == 3
    assert float(b5_formation["zero_gap_share"]) == 1.0
    assert "reference identity" in b5_formation["gap_basis"]


@pytest.mark.criteria("6.7", "8.6", "8.9")
def test_candidate_dominance_violation_against_exact_b5_is_rejected():
    config_id = "S9D_EXACT_50x5"
    seed_frame = _seed_frame(config_id, [1300])
    raw = pd.DataFrame(
        [
            _raw_row(
                config_id,
                "B5",
                1300,
                solver_status="OPTIMAL",
                exact_label="exact",
                formed_count=1,
                quality=1.0,
            ),
            _raw_row(
                config_id,
                "M",
                1300,
                formed_count=2,
                quality=1.0,
            ),
        ]
    )
    with pytest.raises(ax.ExactAnalysisError, match="dominance"):
        ax.analyze_exact(raw, seed_frame=seed_frame)

    equal_formation = pd.DataFrame(
        [
            _raw_row(
                config_id,
                "B5",
                1300,
                solver_status="OPTIMAL",
                exact_label="exact",
                formed_count=1,
                quality=1.0,
            ),
            _raw_row(
                config_id,
                "M",
                1300,
                formed_count=1,
                quality=2.0,
            ),
        ]
    )
    with pytest.raises(ax.ExactAnalysisError, match="quality gap"):
        ax.analyze_exact(equal_formation, seed_frame=seed_frame)


@pytest.mark.criteria("8.5", "8.6", "8.8")
def test_zero_formation_exact_cell_has_undefined_not_zero_share():
    config_id = "S9D_EXACT_50x5"
    seed_frame = _seed_frame(config_id, [1300, 1301])
    raw = pd.DataFrame(
        [
            _raw_row(
                config_id,
                "B5",
                seed,
                solver_status="OPTIMAL",
                exact_label="exact",
                formed_count=0,
                quality=0.0,
            )
            for seed in (1300, 1301)
        ]
    )
    result = ax.analyze_exact(raw, seed_frame=seed_frame)
    identity = result.b5_reference_identity.iloc[0]
    assert int(identity["n_exact_reference"]) == 2
    assert int(identity["derived_gap_n_defined"]) == 0
    assert int(identity["derived_gap_zero_n"]) == 0
    assert math.isnan(float(identity["derived_gap_mean"]))
    assert math.isnan(float(identity["derived_zero_gap_share"]))
    b5 = result.gap_summary.loc[
        (result.gap_summary["method"] == "B5")
        & (result.gap_summary["gap_type"] == "formation")
    ].iloc[0]
    assert int(b5["n_gap_defined"]) == 0
    assert int(b5["n_gap_undefined"]) == 2
    assert math.isnan(float(b5["zero_gap_share"]))


@pytest.mark.criteria("8.2", "8.6", "8.7")
def test_development_grid_uses_all_seeds_without_keep_drop_rule():
    config_id = "S9D_EXACT_50x5"
    seeds = list(range(1300, 1330))
    seed_frame = _seed_frame(config_id, seeds)
    rows = []
    for seed in seeds:
        formed = 1 if seed == 1300 else 0
        rows.append(
            _raw_row(
                config_id,
                "B5",
                seed,
                solver_status="OPTIMAL",
                exact_label="exact",
                formed_count=formed,
                quality=float(formed),
            )
        )
        rows.append(
            _raw_row(
                config_id,
                "M",
                seed,
                formed_count=0,
                quality=0.0,
            )
        )
    result = ax.analyze_exact(pd.DataFrame(rows), seed_frame=seed_frame)
    cell = result.cell_status.iloc[0]
    assert int(cell["n_total_seeds"]) == 30
    assert int(cell["n_optimal"]) == 30
    assert int(cell["min_required"]) == 0
    assert bool(cell["kept"]) is True
    assert cell["cell_gap_status"] == ax.DEVELOPMENT_NO_KEEP_RULE
    assert result.dropped_sizes.empty

    b5_formation = result.gap_summary.loc[
        (result.gap_summary["method"] == "B5")
        & (result.gap_summary["gap_type"] == "formation")
    ].iloc[0]
    assert int(b5_formation["n_gap_defined"]) == 1
    assert int(b5_formation["n_gap_undefined"]) == 29
    assert float(b5_formation["zero_gap_share"]) == 1.0


@pytest.mark.criteria("8.2")
def test_d18_ceiling_and_confirmatory_keep_boundary():
    assert ax.d18_min_required(100) == 90
    assert ax.d18_min_required(30) == 27
    assert ax.d18_min_required(10) == 9
    assert ax.d18_min_required(1) == 1
    assert ax.d18_min_required(0) == 0

    config_id = "S9C_EXACT_100x10"
    seeds = list(range(1400, 1410))
    seed_frame = _seed_frame(config_id, seeds)

    def make(n_optimal: int):
        rows = []
        events = []
        for index, seed in enumerate(seeds):
            if index < n_optimal:
                rows.append(
                    _raw_row(
                        config_id,
                        "B5",
                        seed,
                        solver_status="OPTIMAL",
                        exact_label="exact",
                        formed_count=1,
                        quality=1.0,
                    )
                )
            else:
                rows.append(
                    _raw_row(
                        config_id,
                        "B5",
                        seed,
                        solver_status="FEASIBLE",
                        exact_label="non-exact",
                        formed_count=1,
                        quality=0.5,
                    )
                )
                events.append(
                    _event(
                        config_id,
                        seed,
                        "non_exact",
                        solver_status="FEASIBLE",
                        exact_label="non-exact",
                    )
                )
        return ax.analyze_exact(
            pd.DataFrame(rows),
            seed_frame=seed_frame,
            status_events=pd.DataFrame(events),
        )

    dropped = make(8)
    assert int(dropped.cell_status.iloc[0]["min_required"]) == 9
    assert bool(dropped.cell_status.iloc[0]["kept"]) is False
    assert len(dropped.dropped_sizes) == 1

    kept = make(9)
    assert bool(kept.cell_status.iloc[0]["kept"]) is True
    assert kept.dropped_sizes.empty
    assert set(kept.gap_summary["cell_gap_status"]) == {ax.KEPT_CELL}


# ---------------------------------------------------------------------------
# Runtime beside B5 status
# ---------------------------------------------------------------------------
@pytest.mark.criteria("8.4", "10.5")
def test_runtime_reports_b5_status_beside_heuristic_runtime():
    config_id = "S9D_EXACT_50x5"
    seeds = [1300, 1301, 1302]
    seed_frame = _seed_frame(config_id, seeds)
    raw = pd.DataFrame(
        [
            _raw_row(
                config_id,
                "B5",
                1300,
                solver_status="OPTIMAL",
                exact_label="exact",
                formed_count=1,
                quality=1.0,
                runtime_s=0.1,
                runtime_total_s=0.2,
                peak_rss_mb=10.0,
            ),
            _raw_row(
                config_id,
                "B5",
                1301,
                solver_status="OPTIMAL",
                exact_label="exact",
                formed_count=1,
                quality=1.0,
                runtime_s=0.2,
                runtime_total_s=0.3,
                peak_rss_mb=20.0,
            ),
            _raw_row(
                config_id,
                "B5",
                1302,
                solver_status="OPTIMAL",
                exact_label="exact",
                formed_count=1,
                quality=1.0,
                runtime_s=0.3,
                runtime_total_s=0.4,
                peak_rss_mb=30.0,
            ),
            _raw_row(
                config_id,
                "M",
                1300,
                formed_count=1,
                quality=0.5,
                runtime_s=1.0,
                runtime_total_s=1.1,
                peak_rss_mb=40.0,
            ),
            _raw_row(
                config_id,
                "M",
                1301,
                formed_count=1,
                quality=0.5,
                runtime_s=3.0,
                runtime_total_s=3.1,
                peak_rss_mb=50.0,
            ),
        ]
    )
    result = ax.analyze_exact(raw, seed_frame=seed_frame)
    b5 = result.runtime.loc[result.runtime["method"] == "B5"].iloc[0]
    assert int(b5["n_total_seeds"]) == 3
    assert int(b5["n_optimal"]) == 3
    assert int(b5["n_failed"]) == 0
    assert "OPTIMAL=3" in b5["b5_status_summary"]
    assert "failed_or_missing=0" in b5["b5_status_summary"]
    assert float(b5["runtime_mean"]) == pytest.approx(0.2)
    assert float(b5["runtime_median"]) == pytest.approx(0.2)
    assert float(b5["runtime_sd"]) == pytest.approx(0.1)
    assert int(b5["runtime_n"]) == 3
    assert float(b5["runtime_total_mean"]) == pytest.approx(0.3)
    assert float(b5["peak_rss_mb_mean"]) == pytest.approx(20.0)

    heuristic = result.runtime.loc[result.runtime["method"] == "M"].iloc[0]
    # Heuristic rows repeat the cell's B5 status so timing cannot be read apart
    # from exactness.
    assert heuristic["b5_status_summary"] == b5["b5_status_summary"]
    assert int(heuristic["runtime_n"]) == 2
    assert float(heuristic["runtime_mean"]) == pytest.approx(2.0)


# ---------------------------------------------------------------------------
# Output schemas and Manifests
# ---------------------------------------------------------------------------
@pytest.mark.criteria("8.4", "8.5", "8.8", "10.5", "13.9")
def test_exact_outputs_have_design_schemas_and_sibling_manifests(tmp_path):
    config_id = "S9D_EXACT_50x5"
    seed_frame = _seed_frame(config_id, [1300])
    raw = pd.DataFrame(
        [
            _raw_row(
                config_id,
                "B5",
                1300,
                solver_status="OPTIMAL",
                exact_label="exact",
                formed_count=1,
                quality=1.0,
            ),
            _raw_row(config_id, "M", 1300, formed_count=1, quality=0.5),
        ]
    )
    result = ax.analyze_exact(raw, seed_frame=seed_frame)

    assert tuple(result.cell_status.columns) == S9_EXACT_CELL_STATUS_COLUMNS
    assert tuple(result.dropped_sizes.columns) == S9_EXACT_DROPPED_SIZE_COLUMNS
    assert tuple(result.status_events.columns) == S9_EXACT_STATUS_EVENT_COLUMNS
    assert tuple(result.runtime.columns) == S9_EXACT_RUNTIME_COLUMNS
    assert tuple(result.gap_summary.columns) == S9_EXACT_GAP_SUMMARY_COLUMNS
    assert (
        tuple(result.b5_reference_identity.columns)
        == S9_B5_REFERENCE_IDENTITY_COLUMNS
    )

    written = ax.write_exact_analysis(
        result,
        tmp_path / "exact",
        role="development",
        config={"config_id": config_id, "seeds": [1300]},
        seeds=[1300],
        development_root=tmp_path,
    )
    expected = {
        "cell_status": "s9d_exact_cell_status.csv",
        "dropped_sizes": "s9d_exact_dropped_sizes.csv",
        "status_events": "s9d_exact_status_events.csv",
        "runtime": "s9d_exact_runtime.csv",
        "gap_summary": "s9d_exact_gap_summary.csv",
        "b5_reference_identity": "s9d_b5_reference_identity.csv",
    }
    assert set(written) == set(expected)
    for key, filename in expected.items():
        path = written[key]
        assert path.name == filename
        assert path.is_file()
        assert manifest_path_for(path).is_file()
    # Development dropped-size output is header-only but still Manifest-covered.
    assert written["dropped_sizes"].read_text().splitlines() == [
        ",".join(S9_EXACT_DROPPED_SIZE_COLUMNS)
    ]


# ---------------------------------------------------------------------------
# Property checks (design Property 8)
# ---------------------------------------------------------------------------
@pytest.mark.criteria("8.2")
@given(st.integers(min_value=0, max_value=500))
@settings(max_examples=100, deadline=None)
def test_d18_integer_ceiling_matches_float_definition(n_seeds):
    # Feature: s9-static-formation-recovery-v4, Property 8: D18 keep threshold
    assert ax.d18_min_required(n_seeds) == math.ceil(0.9 * n_seeds)


@pytest.mark.criteria("8.6", "8.7")
@given(
    y_exact=st.integers(min_value=0, max_value=6),
    y_method=st.integers(min_value=0, max_value=6),
    q_exact=st.floats(min_value=0.0, max_value=5.0, allow_nan=False),
    q_method=st.floats(min_value=0.0, max_value=5.0, allow_nan=False),
    exact_reference=st.booleans(),
)
@settings(max_examples=100, deadline=None)
def test_gap_domains_follow_exact_and_equal_formation_rules(
    y_exact, y_method, q_exact, q_method, exact_reference
):
    # Feature: s9-static-formation-recovery-v4, Property 8: gap domains
    formation, quality = ax.derive_gap_values(
        float(y_exact),
        float(y_method),
        q_exact,
        q_method,
        exact_reference=exact_reference,
    )
    if exact_reference and y_exact > 0:
        assert formation == pytest.approx((y_exact - y_method) / y_exact)
    else:
        assert math.isnan(formation)
    if exact_reference and y_method == y_exact and q_exact > 0:
        assert quality == pytest.approx((q_exact - q_method) / q_exact)
    else:
        assert math.isnan(quality)