"""Stage 6 tests for ``kickoff_left_min_mean`` (V3.A4, Req 6.6, 20.2).

``kickoff_left_min_mean`` is the mean, over the recovered cancellations of C_r, of
(kickoff time minus recovery instant) in minutes. The recovery instant is the one
``dynamic_metrics`` uses for ``recovery_time_mean_min`` (V3.5). The kickoff comes from
the Game object. A unit without a recovery instant is left out. The value is NaN with
its flag set when there is no such unit, and never 0.

Three groups of tests:

* B1 on seeds 1000 to 1002 at the shipped baseline (500 Players, 10 Games). The
  value lies between 0 and the largest minutes-to-kickoff of its units, and it equals
  the mean of those units, computed here from the same run.
* a hand case with three cancellations, one of them without a recovery instant.
* the undefined cases, and the name wiring in ``evaluation/runner.py``.
"""

from __future__ import annotations

import math
import tomllib
from datetime import datetime, timezone
from pathlib import Path

import pytest

from engine import Instance
from engine.events import Event, EventRecord
from engine.metrics import _c_r_repairs, _c_units, dynamic_metrics
from engine.model import Game
from engine.timeutil import to_engine_time
from evaluation import generator as gen
from evaluation import runner as rn
from evaluation import simulator as sim
from evaluation.simulator import SimParams

ROOT = Path(__file__).resolve().parents[2]

# Verification settings, as in tests/stage5/test_v3_recovery_instants.py (V3.A3 block).
_PARAMS = SimParams(arrival_rate_per_min=0.0125, horizon_min=180.0, cancel_prob=0.3)
_SEEDS = (1000, 1001, 1002)

_START = datetime(2024, 6, 1, 18, 0, 0, tzinfo=timezone.utc)
_END = datetime(2024, 6, 1, 20, 0, 0, tzinfo=timezone.utc)
_K = to_engine_time(_START, "g", "start")  # kickoff of every hand-case Game


def _game(gid: str) -> Game:
    return Game(id=gid, lat=0.0, lon=0.0, start=_START, end=_END, min_players=2, max_players=4)


def _cancel(time_s: int, gid: str, recovered_at_s) -> EventRecord:
    """An accepted cancellation that takes ``gid`` from 2 to 1 players, below L = 2."""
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
        recovered_at_s=recovered_at_s,
    )


def _arrival(time_s: int, gid: str) -> EventRecord:
    """An accepted arrival that adds a new Player to ``gid``."""
    return EventRecord(
        event=Event(time_s=time_s, kind="arrive_player", entity_id="p_new"),
        accepted=True,
        reason=None,
        added=frozenset({("p_new", gid)}),
        removed=frozenset(),
        affected_game=None,
        n_before=None,
        n_after=None,
        n_end=None,
        churn=0,
        reassignments=0,
        recovered_at_s=None,
    )


def _assert_undefined(mv) -> None:
    """Undefined means NaN value, flag set, and never 0 (Req 6.11)."""
    assert mv.undefined is True
    assert math.isnan(mv.value)
    assert mv.value != 0


# ---------------------------------------------------------------------------
# B1 on seeds 1000 to 1002 at 500 Players: range and replay
# ---------------------------------------------------------------------------
@pytest.mark.criteria("20.2")
def test_b1_kickoff_left_mean_is_between_zero_and_minutes_to_kickoff():
    """Each B1 value lies in [0, largest minutes-to-kickoff] and equals the unit mean.

    The units and their recovery instants come from the same run through the
    metric's own helpers, so the instant is the one the metric uses. The kickoff is
    read from the Simulator's helper, a second source. The value must be NaN with its
    flag set when no unit has a recovery instant, and never 0 in that case.
    """
    raw = tomllib.loads((ROOT / "evaluation" / "configs" / "baseline.toml").read_text(encoding="utf-8"))
    scenario = rn._scenario_from(raw["scenario"])
    assert scenario.n_players == 500
    defined_rows = 0
    for seed in _SEEDS:
        inst = gen.generate(seed, scenario)
        config = rn._config_from(raw["config"], seed)
        exp = Instance(players=inst.players, games=inst.games, config=config, metadata=inst.metadata)
        run = sim.run(exp, _PARAMS, seed, "B1")
        assert run.failure is None, run.failure

        games = {g.id: g for g in exp.games}
        kickoff = sim._kickoff_seconds(exp)
        minutes = [
            (kickoff[unit.affected_game] - instant) / 60.0
            for _idx, unit, instant in _c_r_repairs(
                _c_units(run.event_log, games),
                run.kickoff_formed,
                run.recovery_time_by_game,
                run.viability_instants_by_game,
            )
            if instant is not None
        ]
        # A recovery instant never comes after the kickoff it is measured against.
        assert all(m >= 0.0 for m in minutes), (seed, minutes)

        worker = rn._run_dynamic_replication(scenario, config, seed, "B1", _PARAMS)
        assert worker.error is None
        value, undefined = worker.metrics["kickoff_left_min_mean"]
        row = rn._fill_row(rn._blank_row("E3L", "kickoff_range_check", "B1", seed), worker)
        assert row["kickoff_left_min_mean"] == pytest.approx(value, nan_ok=True)
        assert row["kickoff_left_min_mean_undefined"] is bool(undefined)

        if not minutes:
            assert undefined is True, seed
            assert math.isnan(value), seed
            assert value != 0, seed
            continue

        defined_rows += 1
        assert undefined is False, seed
        assert 0.0 <= value <= max(minutes), (seed, value, max(minutes))
        assert value == pytest.approx(sum(minutes) / len(minutes), abs=1e-9)

    # Not vacuous: at least one seed has a recovered cancellation with an instant.
    assert defined_rows > 0


# ---------------------------------------------------------------------------
# Hand case: three cancellations, one without a recovery instant
# ---------------------------------------------------------------------------
@pytest.mark.criteria("20.2", "6.6")
def test_hand_case_kickoff_left_mean_averages_units_with_an_instant():
    """Two units with an instant are averaged; the unit without one is left out.

    - g1: cancelled 60 min before kickoff, not restored in its event, restored by a
      later arrival 30 min before kickoff. Kickoff minus recovery = 30 min.
    - g2: cancelled and restored in the same event, 10 min before kickoff. = 10 min.
    - g3: cancelled 15 min before kickoff, no recovery instant. Left out.
    Mean over the two units with an instant: (30 + 10) / 2 = 20 min. Each value lies
    in [0, minutes to kickoff], here [0, 30].
    """
    games = {gid: _game(gid) for gid in ("g1", "g2", "g3")}
    log = [
        _cancel(_K - 3600, "g1", recovered_at_s=None),
        _arrival(_K - 1800, "g1"),
        _cancel(_K - 600, "g2", recovered_at_s=_K - 600),
        _cancel(_K - 900, "g3", recovered_at_s=None),
    ]
    viability = {"g1": ((1, _K - 1800),), "g3": ()}
    kickoff_formed = {"g1": True, "g2": True, "g3": True}

    m = dynamic_metrics(log, kickoff_formed, games, viability_instants_by_game=viability)

    assert m["kickoff_left_min_mean"].undefined is False
    assert m["kickoff_left_min_mean"].value == pytest.approx(20.0)
    assert 0.0 <= m["kickoff_left_min_mean"].value <= 30.0


# ---------------------------------------------------------------------------
# Undefined cases
# ---------------------------------------------------------------------------
@pytest.mark.criteria("20.2", "6.11")
def test_kickoff_left_is_nan_with_flag_when_nothing_is_recovered_or_no_games_given():
    """NaN with the flag set, never 0, in each case where no kickoff can be measured.

    - No recovery instant for the only cancellation.
    - The Game is not formed at kickoff, so C_r is empty.
    - ``games`` is not given, so no kickoff can be read and none is invented.
    """
    games = {"g1": _game("g1")}

    no_instant = dynamic_metrics(
        [_cancel(_K - 3600, "g1", recovered_at_s=None)],
        {"g1": True},
        games,
        viability_instants_by_game={"g1": ()},
    )
    _assert_undefined(no_instant["kickoff_left_min_mean"])

    not_formed = dynamic_metrics(
        [_cancel(_K - 3600, "g1", recovered_at_s=_K - 3600)],
        {"g1": False},
        games,
    )
    _assert_undefined(not_formed["kickoff_left_min_mean"])

    no_games = dynamic_metrics(
        [_cancel(_K - 3600, "g1", recovered_at_s=_K - 3600)],
        {"g1": True},
        None,
    )
    _assert_undefined(no_games["kickoff_left_min_mean"])


# ---------------------------------------------------------------------------
# Name, flag and aggregate wiring
# ---------------------------------------------------------------------------
@pytest.mark.criteria("16.1", "16.7", "20.2")
def test_kickoff_left_min_mean_is_flagged_written_and_aggregated():
    """The name is a flagged metric, a RAW column with its flag, and an aggregated metric.

    Follows ``tests/stage6/test_v3_output_measures.py``. The aggregation check runs
    the real ``_fill_row`` and ``_aggregate`` on one row with the value defined.
    """
    name = "kickoff_left_min_mean"
    assert name in rn._FLAGGED_METRIC_KEYS
    assert name in rn.RAW_COLUMNS
    assert f"{name}_undefined" in rn.RAW_COLUMNS
    assert name in rn._DYNAMIC_AGG_METRICS
    assert "metric" in rn.AGG_COLUMNS

    repl = rn._ReplResult(metrics={name: (20.0, False)}, info={}, violations={})
    row = rn._fill_row(rn._blank_row("E3L", "kickoff_wiring", "B1", 1000), repl)
    assert row[name] == 20.0
    assert row[f"{name}_undefined"] is False

    agg = rn._aggregate([row], rn._DYNAMIC_AGG_METRICS, n_excluded={})
    counted = {r["metric"]: r["n_replications"] for r in agg if r["config_id"] == "kickoff_wiring"}
    assert counted.get(name) == 1
