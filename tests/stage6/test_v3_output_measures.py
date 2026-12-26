"""Stage 6 tests for the Req 20.2 and 20.3 output measures (V3.A3, step 1).

- ``arrivals`` (Req 20.3) equals the number of ``arrive_player`` events in the
  event log, on every row of a dynamic run. The row comes from the runner's
  worker path and row writer; the log comes from the Simulator with the same seed.
- The six V3.A3 names (``arrivals``, ``recruits_total``, ``same_event_share``,
  ``displaced_per_recovery_mean``, ``handler_wall_s_mean``,
  ``recovery_later_mean_min``) are flagged metrics, appear in ``RAW_COLUMNS``
  with their ``<name>_undefined`` flags, and are aggregated. The aggregate table
  is long-format, so the names are values of its ``metric`` column and are wired
  through ``_DYNAMIC_AGG_METRICS``.
- ``recovery_later_mean_min`` (Req 20.2) is the mean over repairs of C_r that
  came after their cancellation event. It is NaN with its flag set, never 0,
  when there are none. The event logs here are hand-built.

The values of ``recruits_total``, ``same_event_share``,
``displaced_per_recovery_mean`` and ``handler_wall_s_mean`` are checked by a
later step, after the simulator recovery-instant fix. This file checks only
their names, flags and aggregation wiring.
"""

from __future__ import annotations

import dataclasses
import math
import tomllib
from datetime import datetime, timezone
from pathlib import Path

import pytest

from engine import Instance
from engine.events import Event, EventRecord
from engine.metrics import dynamic_metrics
from engine.model import Game
from evaluation import generator as gen
from evaluation import runner as rn
from evaluation import simulator as sim
from evaluation.simulator import SimParams

ROOT = Path(__file__).resolve().parents[2]

# The baseline arrival rate (D5, D5b), as used by the V3.A22 arrival test.
_ARRIVAL_RATE = 0.0063
_SEEDS = (1000, 1001, 1002)
_METHODS = ("B1", "Proposed")

_V3_MEASURES = (
    "arrivals",
    "recruits_total",
    "same_event_share",
    "displaced_per_recovery_mean",
    "handler_wall_s_mean",
    "recovery_later_mean_min",
)


def _baseline_scenario_and_config_table():
    """The baseline [scenario] (shrunk to 60 Players, 8 Games) and [config] tables."""
    raw = tomllib.loads((ROOT / "evaluation" / "configs" / "baseline.toml").read_text(encoding="utf-8"))
    scenario = dataclasses.replace(rn._scenario_from(raw["scenario"]), n_players=60, n_games=8)
    return scenario, raw["config"]


def _assert_undefined(mv) -> None:
    """Undefined means NaN value, flag set, and never 0 (Req 6.11)."""
    assert mv.undefined is True
    assert math.isnan(mv.value)
    assert mv.value != 0


# --------------------------------------------------------------------------- #
# arrivals (Req 20.3): every dynamic row against its event log
# --------------------------------------------------------------------------- #
@pytest.mark.criteria("20.3")
def test_arrivals_column_equals_arrive_player_events_on_every_row():
    """``arrivals`` on each dynamic row equals the arrive_player count in its log (Req 20.3).

    The row is built by the worker path (``_run_dynamic_replication``) and the row
    writer (``_fill_row``). The event log comes from a second Simulator call with
    the same seed and parameters, which is deterministic, so the expected count is
    read from that log.
    """
    scenario, config_table = _baseline_scenario_and_config_table()
    params = SimParams(
        arrival_rate_per_min=_ARRIVAL_RATE,
        horizon_min=180.0,
        cancel_prob=0.3,
        cancel_time_dist="uniform",
    )
    rows_checked = 0
    total_arrivals = 0
    total_cancels = 0
    for method in _METHODS:
        for seed in _SEEDS:
            config = rn._config_from(config_table, seed)
            repl = rn._run_dynamic_replication(scenario, config, seed, method, params)
            assert repl.error is None
            row = rn._fill_row(rn._blank_row("E3L", "arrivals_check", method, seed), repl)

            inst = gen.generate(seed, scenario)
            exp_inst = Instance(
                players=inst.players,
                games=inst.games,
                config=config,
                metadata=inst.metadata,
            )
            run = sim.run(exp_inst, params, seed, method)
            assert run.failure is None
            expected = sum(1 for rec in run.event_log if rec.event.kind == "arrive_player")

            assert row["arrivals"] == expected
            assert row["arrivals_undefined"] is False
            rows_checked += 1
            total_arrivals += expected
            total_cancels += sum(1 for rec in run.event_log if rec.event.kind == "cancel")

    assert rows_checked == len(_METHODS) * len(_SEEDS)
    # Not vacuous: arrivals occur, and the logs also hold cancellations, so the
    # count is not just the log length.
    assert total_arrivals > 0
    assert total_cancels > 0


# --------------------------------------------------------------------------- #
# Name, flag and aggregate wiring for the six V3.A3 names (Req 16.1, 16.7)
# --------------------------------------------------------------------------- #
@pytest.mark.criteria("16.1", "16.7", "20.2", "20.3")
def test_v3_measure_names_are_flagged_written_and_aggregated():
    """Each V3.A3 name is a flagged metric, a RAW column with its flag, and an aggregated metric.

    The aggregation check runs the real ``_fill_row`` and ``_aggregate`` on one
    raw row in which all six measures are defined, and checks that every name
    comes out of the aggregate table with one defined replication.
    """
    for name in _V3_MEASURES:
        assert name in rn._FLAGGED_METRIC_KEYS, name
        assert name in rn.RAW_COLUMNS, name
        assert f"{name}_undefined" in rn.RAW_COLUMNS, name
        assert name in rn._DYNAMIC_AGG_METRICS, name
    # The aggregate table is long-format: a metric name is a value of this column.
    assert "metric" in rn.AGG_COLUMNS

    repl = rn._ReplResult(
        metrics={name: (1.0, False) for name in _V3_MEASURES},
        info={},
        violations={},
    )
    row = rn._fill_row(rn._blank_row("E3L", "wiring_check", "B1", 1000), repl)
    for name in _V3_MEASURES:
        assert row[name] == 1.0, name
        assert row[f"{name}_undefined"] is False, name

    agg = rn._aggregate([row], rn._DYNAMIC_AGG_METRICS, n_excluded={})
    counted = {r["metric"]: r["n_replications"] for r in agg if r["config_id"] == "wiring_check"}
    for name in _V3_MEASURES:
        assert counted.get(name) == 1, name


# --------------------------------------------------------------------------- #
# recovery_later_mean_min (Req 20.2): hand-built event logs
# --------------------------------------------------------------------------- #
_G1, _G2, _G3 = "g1", "g2", "g3"
_T1 = 1_000_000  # Engine_Time (integer seconds) of each cancellation
_T2 = 2_000_000
_T3 = 3_000_000


def _games() -> dict:
    """game_id -> Game, each with L = 2 so the set C test drops from 2 to 1."""
    start = datetime(2025, 6, 2, 18, 0, 0, tzinfo=timezone.utc)
    end = datetime(2025, 6, 2, 20, 0, 0, tzinfo=timezone.utc)
    games = [
        Game(id=gid, lat=0.0, lon=0.0, start=start, end=end, min_players=2, max_players=4)
        for gid in (_G1, _G2, _G3)
    ]
    return {g.id: g for g in games}


def _same_event_cancel(time_s: int, gid: str) -> EventRecord:
    """A cancellation on ``gid`` restored within its own event (replacement added)."""
    return EventRecord(
        event=Event(time_s=time_s, kind="cancel", entity_id=f"p_{gid}"),
        accepted=True,
        reason=None,
        added=frozenset({(f"repl_{gid}", gid)}),
        removed=frozenset({(f"p_{gid}", gid)}),
        affected_game=gid,
        n_before=2,
        n_after=1,
        n_end=2,
        churn=1,
        reassignments=1,
        recovered_at_s=time_s,
    )


def _unrestored_cancel(time_s: int, gid: str) -> EventRecord:
    """A cancellation on ``gid`` that leaves the Game below L with no restoration yet."""
    return EventRecord(
        event=Event(time_s=time_s, kind="cancel", entity_id=f"p_{gid}"),
        accepted=True,
        reason=None,
        added=frozenset(),
        removed=frozenset({(f"p_{gid}", gid)}),
        affected_game=gid,
        n_before=2,
        n_after=1,
        n_end=1,
        churn=0,
        reassignments=0,
        recovered_at_s=None,
    )


@pytest.mark.criteria("6.11", "20.2")
def test_recovery_later_is_nan_with_flag_and_not_zero_without_later_repairs():
    """No later repair gives NaN with the flag set, never 0 (Req 20.2, 6.11).

    Case A: the only recovered cancellation was restored within its own event. Its
    Req 6.6 mean is a defined 0 minutes, but it is not a later repair, so the later
    mean is undefined.
    Case B: the only cancellation is still below L_j at kickoff, so C_r is empty and
    both means are undefined.
    """
    games = _games()

    log_a = [_same_event_cancel(_T1, _G1)]
    m_a = dynamic_metrics(log_a, kickoff_formed={_G1: True}, games=games)
    assert m_a["recovery_time_mean_min"].undefined is False
    assert m_a["recovery_time_mean_min"].value == 0.0
    _assert_undefined(m_a["recovery_later_mean_min"])

    log_b = [_unrestored_cancel(_T2, _G2)]
    m_b = dynamic_metrics(log_b, kickoff_formed={_G2: False}, games=games)
    _assert_undefined(m_b["recovery_time_mean_min"])
    _assert_undefined(m_b["recovery_later_mean_min"])


@pytest.mark.criteria("20.2")
def test_recovery_later_mean_uses_only_repairs_after_the_cancellation_event():
    """The later mean averages repairs after their cancellation, not same-event ones (Req 20.2).

    Three cancellations, all in C_r at kickoff:
    - g1 is restored within its own event (0 min). It is excluded from the later mean.
    - g2 is repaired by a later arrival 10 minutes after its cancellation.
    - g3 is repaired by a later arrival 20 minutes after its cancellation.
    The later mean is (10 + 20) / 2 = 15 minutes. The Req 6.6 mean over all of C_r
    includes the same-event 0 and is (0 + 10 + 20) / 3 = 10 minutes.
    """
    log = [
        _same_event_cancel(_T1, _G1),
        _unrestored_cancel(_T2, _G2),
        _unrestored_cancel(_T3, _G3),
    ]
    kickoff_formed = {_G1: True, _G2: True, _G3: True}
    recovery_time_by_game = {_G2: _T2 + 600, _G3: _T3 + 1200}

    m = dynamic_metrics(
        log,
        kickoff_formed,
        games=_games(),
        recovery_time_by_game=recovery_time_by_game,
    )

    assert m["recovery_later_mean_min"].undefined is False
    assert m["recovery_later_mean_min"].value == pytest.approx(15.0)
    assert m["recovery_time_mean_min"].value == pytest.approx(10.0)
