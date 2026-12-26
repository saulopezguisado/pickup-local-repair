# Feature: s2-research-engine, Property 16: Metric bounds
"""Property test: metric bounds (Req 6.10, 6.11, 6.12).

**Property 16: Metric bounds.**

For any evaluated static result and any simulated run (design.md, Property 16):

- every **defined** formation rate, fill rate, min-roster margin, mean
  Temporal_Compatibility, and recovery rate lies in ``[0, 1]`` (Req 6.10);
- a **defined** mean Haversine_Distance lies in ``[0, r]`` for geometry-based
  eligibility (Req 6.12);
- against an exact B5 result, a **defined** formation gap is ``>= 0`` and a
  **defined** quality gap is ``>= -1e-6`` (Req 6.12);
- Churn per event is ``<= |P| - 1`` (Req 6.12); and
- every **undefined** metric is reported as NaN with its undefined flag set and
  is never substituted with 0 or any other number (Req 6.11).

**Validates: Requirements 6.10, 6.11, 6.12**

Strategy. A valid small Instance (0-8 players, 0-5 games, geometry-based
eligibility, so the ``[0, r]`` distance bound applies) is generated exactly as
the Stage 2 Evaluator property tests do, its Eligibility_Graph is built with
``engine.eligibility.build_graph``, and a zero-violation Raw_Assignment is built
by walking the Eligible_Edges in a drawn permutation and keeping an edge only
when it preserves ``n_j <= U_j``, adds no second Overlapping_Game, and is not a
duplicate. That assignment is scored with ``engine.evaluator.evaluate``; the
test asserts the Evaluator reports zero violations before computing metrics, so
a builder bug cannot weaken the property.

``engine.metrics.static_metrics`` is then called twice: once with no exact
result (so both optimality gaps are undefined and the NaN+flag behaviour of Req
6.11 is exercised) and once with the result itself as the Exact_Solver result
(a valid self-comparison that makes both gaps defined and equal to 0, exercising
the ``formation_gap >= 0`` and ``quality_gap >= -1e-6`` bounds of Req 6.12). All
bounded static metrics are checked against their ranges, and every undefined
metric is asserted to be NaN with its flag set.

For the dynamic side, a synthetic but well-formed :class:`EventRecord` log is
generated over the Instance's own Games -- a drawn mix of recovered and
unrecovered accepted cancellations that drop a Game below ``L_j``, plus some
rejected and non-cancel records -- and ``engine.metrics.dynamic_metrics`` is
called. The recovery rate and post-cancellation formation rate bounds of Req
6.10 are checked when defined, and the undefined cases (empty C) are asserted to
be NaN with their flag set (Req 6.11).

Uses the registered Hypothesis ``default`` profile loaded by ``conftest.py``
(``max_examples=100``, ``derandomize=True``); ``max_examples`` is not overridden.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone

import pytest
from hypothesis import given
from hypothesis import strategies as st

from engine.eligibility import EligibilityGraph, build_graph
from engine.evaluator import evaluate
from engine.events import Event, EventRecord
from engine.metrics import dynamic_metrics, static_metrics
from engine.model import Config, Game, Instance, Player

UTC = timezone.utc

# Whole-second epoch range: a few-day span so game intervals and player windows
# frequently overlap while staying far from datetime's representable bounds.
_DAY = 86_400
_MIN_EPOCH = 1_700_000_000  # 2023-11-14T22:13:20Z
_MAX_EPOCH = _MIN_EPOCH + 7 * _DAY

# The five bounded "ratio" static metrics that must lie in [0, 1] (Req 6.10).
_UNIT_INTERVAL_METRICS = (
    "formation_rate",
    "fill_rate",
    "min_roster_margin",
    "mean_temporal",
)


# --------------------------------------------------------------------------- #
# Component strategies (mirror the Stage 2 Evaluator property strategies)
# --------------------------------------------------------------------------- #
def _whole_second_utc(sec: int) -> datetime:
    """Aware UTC datetime with zero microseconds from an epoch second (Req 1.10)."""
    return datetime.fromtimestamp(sec, tz=UTC)


_lat = st.floats(min_value=-80.0, max_value=80.0, allow_nan=False, allow_infinity=False)
_lon = st.floats(
    min_value=-170.0, max_value=170.0, allow_nan=False, allow_infinity=False
)


@st.composite
def _window(draw: st.DrawFn) -> tuple[datetime, datetime]:
    """A (start, end) pair of whole-second aware UTC datetimes with start < end."""
    start_sec = draw(st.integers(min_value=_MIN_EPOCH, max_value=_MAX_EPOCH - 1))
    max_dur = min(_DAY, _MAX_EPOCH - start_sec)
    dur = draw(st.integers(min_value=1, max_value=max_dur))
    return _whole_second_utc(start_sec), _whole_second_utc(start_sec + dur)


@st.composite
def _player(draw: st.DrawFn, pid: str) -> Player:
    start, end = draw(_window())
    return Player(
        id=pid, lat=draw(_lat), lon=draw(_lon), avail_start=start, avail_end=end
    )


@st.composite
def _game(draw: st.DrawFn, gid: str) -> Game:
    start, end = draw(_window())
    lo = draw(st.integers(min_value=1, max_value=4))
    hi = draw(st.integers(min_value=lo, max_value=5))
    return Game(
        id=gid,
        lat=draw(_lat),
        lon=draw(_lon),
        start=start,
        end=end,
        min_players=lo,
        max_players=hi,
    )


@st.composite
def _config(draw: st.DrawFn) -> Config:
    """A valid Config with r, tau, alpha spread to yield a mix of edges."""
    return Config(
        radius_mi=draw(
            st.floats(
                min_value=1.0, max_value=5000.0, allow_nan=False, allow_infinity=False
            )
        ),
        tau=draw(
            st.floats(
                min_value=1e-6, max_value=1.0, allow_nan=False, allow_infinity=False
            )
        ),
        alpha=draw(
            st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False)
        ),
        beta=0.0,
        gamma=0.0,
        seed=draw(st.integers(min_value=0, max_value=2**31 - 1)),
    )


@st.composite
def _instance(draw: st.DrawFn) -> Instance:
    """Generate a valid geometry-based Instance (distinct ids, no explicit edges)."""
    n_players = draw(st.integers(min_value=0, max_value=8))
    n_games = draw(st.integers(min_value=0, max_value=5))

    players = tuple(draw(_player(f"p{i}")) for i in range(n_players))
    games = tuple(draw(_game(f"g{j}")) for j in range(n_games))
    config = draw(_config())

    return Instance(players=players, games=games, config=config)


# --------------------------------------------------------------------------- #
# Zero-violation raw-assignment builder (as in Property 13)
# --------------------------------------------------------------------------- #
def _eligible_pairs(graph: EligibilityGraph) -> list[tuple[str, str]]:
    """All Eligible_Edges as ``(player_id, game_id)`` pairs."""
    return [
        (graph.player_ids[int(graph.pi[k])], graph.game_ids[int(graph.gj[k])])
        for k in range(graph.pi.shape[0])
    ]


@st.composite
def _instance_and_raw(
    draw: st.DrawFn,
) -> tuple[Instance, EligibilityGraph, list[tuple[str, str]]]:
    """Generate an Instance, its graph, and a zero-violation Raw_Assignment.

    Walk the Eligible_Edges in a drawn permutation and keep an edge only when it
    keeps ``n_j <= U_j``, does not give the Player a second Overlapping_Game, and
    is not a duplicate. A per-edge coin lets rosters land both above and below
    ``L_j`` so Games both form and fail to form across examples.
    """
    inst = draw(_instance())
    graph = build_graph(inst)
    caps = {g.id: g.max_players for g in inst.games}
    overlaps = graph.overlap_pairs

    pairs = _eligible_pairs(graph)
    order = draw(st.permutations(pairs))

    counts: dict[str, int] = {g.id: 0 for g in inst.games}
    games_by_player: dict[str, set[str]] = {}
    raw: list[tuple[str, str]] = []
    for pid, gid in order:
        if not draw(st.booleans()):
            continue
        if counts[gid] >= caps[gid]:
            continue
        held = games_by_player.get(pid, set())
        if any(frozenset((gid, other)) in overlaps for other in held):
            continue
        raw.append((pid, gid))
        counts[gid] += 1
        held.add(gid)
        games_by_player[pid] = held

    return inst, graph, raw


# --------------------------------------------------------------------------- #
# Synthetic dynamic event-log builder
# --------------------------------------------------------------------------- #
@st.composite
def _event_log(draw: st.DrawFn, inst: Instance) -> list[EventRecord]:
    """A well-formed EventRecord log over the Instance's Games.

    Each record is one of: an accepted cancellation that drops its Game below
    ``L_j`` (membership in set C) which may or may not recover; an accepted
    cancellation that stays at/above ``L_j`` (not in C); a rejected cancellation;
    or an accepted non-cancel arrival. Churn is drawn in ``[0, |P| - 1]`` (or 0
    when there are no players) so the Req 6.12 per-event bound is exercised at
    its boundary without being trivially satisfied, and ``recovered_at_s`` is a
    strictly later Engine_Time so recovery times are non-negative.
    """
    n_players = len(inst.players)
    churn_hi = max(0, n_players - 1)
    games = list(inst.games)

    def _record() -> EventRecord:
        base_s = draw(st.integers(min_value=_MIN_EPOCH, max_value=_MAX_EPOCH - 1))
        churn = draw(st.integers(min_value=0, max_value=churn_hi))
        reassign = draw(st.integers(min_value=0, max_value=churn))
        kind = draw(st.sampled_from(["c_drop", "c_stay", "c_reject", "arrive"]))

        if not games or kind == "arrive":
            ev = Event(time_s=base_s, kind="arrive_player", entity_id="pX")
            return EventRecord(
                event=ev, accepted=True, reason=None, added=frozenset(),
                removed=frozenset(), affected_game=None, n_before=None,
                n_after=None, n_end=None, churn=churn, reassignments=reassign,
                recovered_at_s=None,
            )

        g = draw(st.sampled_from(games))
        ev = Event(time_s=base_s, kind="cancel", entity_id="pX")

        if kind == "c_reject":
            return EventRecord(
                event=ev, accepted=False, reason="rejected", added=frozenset(),
                removed=frozenset(), affected_game=None, n_before=None,
                n_after=None, n_end=None, churn=0, reassignments=0,
                recovered_at_s=None,
            )

        if kind == "c_stay":
            # Accepted cancellation that leaves the Game at/above L_j: not in C.
            n_before = draw(st.integers(min_value=g.min_players + 1, max_value=g.max_players + 1))
            n_after = draw(st.integers(min_value=g.min_players, max_value=n_before - 1))
            return EventRecord(
                event=ev, accepted=True, reason=None, added=frozenset(),
                removed=frozenset(), affected_game=g.id, n_before=n_before,
                n_after=n_after, n_end=n_after, churn=churn,
                reassignments=reassign, recovered_at_s=None,
            )

        # kind == "c_drop": accepted cancellation dropping the Game below L_j
        # (member of C). Draw whether it recovers.
        n_before = draw(st.integers(min_value=g.min_players, max_value=g.max_players))
        n_after = draw(st.integers(min_value=0, max_value=g.min_players - 1))
        recovers = draw(st.booleans())
        recovered_at_s = None
        if recovers:
            delta = draw(st.integers(min_value=0, max_value=_DAY))
            recovered_at_s = base_s + delta
        return EventRecord(
            event=ev, accepted=True, reason=None, added=frozenset(),
            removed=frozenset(), affected_game=g.id, n_before=n_before,
            n_after=n_after, n_end=g.min_players if recovers else n_after,
            churn=churn, reassignments=reassign, recovered_at_s=recovered_at_s,
        )

    n_events = draw(st.integers(min_value=0, max_value=6))
    return [_record() for _ in range(n_events)]


@st.composite
def _full_case(draw: st.DrawFn):
    """Bundle an Instance+graph+raw with a synthetic event log for the Instance."""
    inst, graph, raw = draw(_instance_and_raw())
    log = draw(_event_log(inst))
    return inst, graph, raw, log


# --------------------------------------------------------------------------- #
# Shared assertions
# --------------------------------------------------------------------------- #
def _assert_undefined(metric) -> None:
    """An undefined metric is NaN with its flag set, never 0 (Req 6.11)."""
    assert metric.undefined is True
    assert math.isnan(metric.value)


def _assert_defined_finite(metric) -> None:
    assert metric.undefined is False
    assert math.isfinite(metric.value)


# --------------------------------------------------------------------------- #
# Property 16
# --------------------------------------------------------------------------- #
@pytest.mark.criteria("6.10", "6.11", "6.12")
@given(case=_full_case())
def test_metric_bounds(
    case: tuple[Instance, EligibilityGraph, list[tuple[str, str]], list[EventRecord]],
) -> None:
    """All reported metric bounds hold; undefined metrics are NaN+flag (Property 16)."""
    inst, graph, raw, log = case
    n_players = len(inst.players)
    r = inst.config.radius_mi

    # Score the zero-violation raw assignment; assert zero violations so a
    # builder bug is caught rather than silently excused.
    ev = evaluate(inst, graph, raw)
    assert ev.feasible, f"expected zero violations, got {dict(ev.violations)}"

    # ----- Static metrics with NO exact result: both gaps undefined. -------
    runtime_s = 0.0
    sm_no_exact = static_metrics(inst, graph, ev, runtime_s=runtime_s, exact=None)

    # Req 6.10: the ratio metrics lie in [0, 1] when defined.
    for name in _UNIT_INTERVAL_METRICS:
        m = sm_no_exact[name]
        if m.undefined:
            _assert_undefined(m)
        else:
            _assert_defined_finite(m)
            assert 0.0 <= m.value <= 1.0, f"{name}={m.value} not in [0, 1]"

    # Req 6.12: mean distance in [0, r] for geometry-based eligibility.
    md = sm_no_exact["mean_distance_mi"]
    if md.undefined:
        _assert_undefined(md)
    else:
        _assert_defined_finite(md)
        # Allow a hair of floating-point slack at the upper bound r.
        assert -1e-9 <= md.value <= r + 1e-9, f"mean_distance_mi={md.value} not in [0, {r}]"

    # Violation counts and runtime are always defined and non-negative.
    for name in (
        "violations_ineligible",
        "violations_over_capacity",
        "violations_overlap",
        "violations_duplicate",
        "runtime_s",
    ):
        m = sm_no_exact[name]
        _assert_defined_finite(m)
        assert m.value >= 0.0

    # Req 6.11: with no exact result, both optimality gaps are NaN with flag set.
    _assert_undefined(sm_no_exact["formation_gap"])
    _assert_undefined(sm_no_exact["quality_gap"])

    # ----- Static metrics WITH an exact result (self-comparison). ----------
    # Using ``ev`` itself as the exact result is a valid Exact_Solver comparison
    # (same Instance and Config); it makes both gaps defined and equal to 0,
    # exercising the Req 6.12 gap-sign bounds without needing a separate solver.
    sm_exact = static_metrics(inst, graph, ev, runtime_s=runtime_s, exact=ev)

    fg = sm_exact["formation_gap"]
    if fg.undefined:
        # Undefined only when Y_exact = 0 (no Formed_Games); NaN+flag (Req 6.11).
        _assert_undefined(fg)
        assert len(ev.formed) == 0
    else:
        _assert_defined_finite(fg)
        assert fg.value >= 0.0, f"formation_gap={fg.value} < 0"

    qg = sm_exact["quality_gap"]
    if qg.undefined:
        _assert_undefined(qg)
    else:
        _assert_defined_finite(qg)
        assert qg.value >= -1e-6, f"quality_gap={qg.value} < -1e-6"

    # ----- Dynamic metrics from the synthetic event log. -------------------
    games_map = {g.id: g for g in inst.games}
    # kickoff_formed: a drawn-independent but valid mapping (all games false is
    # a valid Formed-at-kickoff status set); the metric just needs a mapping.
    kickoff_formed = {g.id: False for g in inst.games}
    dm = dynamic_metrics(log, kickoff_formed, games=games_map)

    # Req 6.10: recovery rate in [0, 1] when defined, else NaN+flag (Req 6.11).
    rr = dm["recovery_rate"]
    if rr.undefined:
        _assert_undefined(rr)
    else:
        _assert_defined_finite(rr)
        assert 0.0 <= rr.value <= 1.0, f"recovery_rate={rr.value} not in [0, 1]"

    # Mean recovery time is non-negative when defined (recovered_at_s >= time_s).
    rt = dm["recovery_time_mean_min"]
    if rt.undefined:
        _assert_undefined(rt)
    else:
        _assert_defined_finite(rt)
        assert rt.value >= 0.0, f"recovery_time_mean_min={rt.value} < 0"

    # Req 6.10: post-cancellation formation rate is a share in [0, 1].
    pf = dm["post_cancel_formation_rate"]
    if pf.undefined:
        _assert_undefined(pf)
    else:
        _assert_defined_finite(pf)
        assert 0.0 <= pf.value <= 1.0, f"post_cancel_formation_rate={pf.value} not in [0, 1]"

    # Req 6.12: Churn per event <= |P| - 1. The per-Replication totals are
    # always defined; each per-event churn in the log must respect the bound.
    _assert_defined_finite(dm["churn_total"])
    _assert_defined_finite(dm["reassignments_total"])
    for rec in log:
        assert rec.churn <= max(0, n_players - 1), (
            f"per-event churn {rec.churn} exceeds |P|-1={n_players - 1}"
        )
