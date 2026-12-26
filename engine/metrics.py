"""The Metrics_Module: every reported metric defined once (Req 6).

The paper's numbers all come from here, so each metric is implemented exactly as
defined in Requirement 6 and the Glossary, computed from Evaluator output and
from the dynamic :class:`~engine.events.EventRecord` log -- never recomputed in
experiment code (P2, P6, P12).

Public surface (design.md, "Metrics"):

- :class:`MetricValue` -- a ``(value, undefined)`` pair. An undefined metric
  carries ``value = NaN`` and ``undefined = True`` and is **never** reported as
  0 or any other number (Req 6.11).
- :func:`static_metrics` -- the per-Replication static metrics: formation rate,
  fill rate, minimum-roster margin, mean Haversine_Distance, mean
  Temporal_Compatibility, the four Constraint_Violation counts, runtime, and the
  two optimality gaps against an exact B5 result (Req 6.1-6.4, 6.9, 6.11).
- :func:`equal_formation_share` -- per configuration x Method, the share of
  exact seeds on which Y_method = Y_exact (Req 6.9).
- :func:`dynamic_metrics` -- the cancellation-recovery metrics from an event
  log: recovery rate, mean recovery time (minutes), post-cancellation formation
  rate, and Churn / reassignment totals (Req 6.5-6.8, 6.11).

Edge values are the single source of truth: mean Haversine_Distance and mean
Temporal_Compatibility read the ``d`` and ``t`` arrays of the Eligibility_Graph
via ``graph.lookup`` (Req 3.10), never a re-derivation of distance or temporal
compatibility here. Roster bounds L_j and U_j come from the Instance's Games.

Only the standard library, NumPy, and engine internals are used here (Req 1.2).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Optional, Sequence

from engine.eligibility import EligibilityGraph
from engine.evaluator import EvaluationResult
from engine.events import EventRecord, LossUnit, first_viability_at_or_after, loss_units
from engine.model import Instance
from engine.timeutil import to_engine_time

__all__ = [
    "MetricValue",
    "DEFINED",
    "UNDEFINED",
    "static_metrics",
    "equal_formation_share",
    "dynamic_metrics",
    "later_repair_instants",
]


@dataclass(frozen=True)
class MetricValue:
    """One reported metric value and whether it is undefined (Req 6.11).

    When ``undefined`` is ``True`` the metric was undefined under Requirement
    6.1-6.9 and ``value`` is NaN; the Metrics_Module never substitutes 0 or any
    other number for an undefined metric (Req 6.11). When ``undefined`` is
    ``False`` the metric is defined and ``value`` is its finite value.
    """

    value: float
    undefined: bool


def DEFINED(value: float) -> MetricValue:
    """A defined :class:`MetricValue` carrying ``value``."""
    return MetricValue(value=float(value), undefined=False)


# A single shared undefined marker: NaN value, undefined flag set (Req 6.11).
UNDEFINED = MetricValue(value=math.nan, undefined=True)


# ---------------------------------------------------------------------------
# Static metrics (Req 6.1-6.4, 6.9)
# ---------------------------------------------------------------------------
def _games_by_id(inst: Instance) -> dict:
    """Return a map game_id -> Game for roster-bound lookups."""
    return {g.id: g for g in inst.games}


def _final_n_per_game(ev: EvaluationResult) -> dict[str, int]:
    """Return a map game_id -> n_j (distinct Players) over the Final_Assignment.

    Only Formed_Games have pairs in the Final_Assignment (Req 5.3), so every
    key here is a Formed_Game and its count is L_j <= n_j <= U_j.
    """
    n_per: dict[str, int] = {}
    for _pid, gid in ev.final:
        n_per[gid] = n_per.get(gid, 0) + 1
    return n_per


def static_metrics(
    inst: Instance,
    graph: EligibilityGraph,
    ev: EvaluationResult,
    runtime_s: float,
    exact: Optional[EvaluationResult] = None,
) -> dict[str, MetricValue]:
    """Compute the per-Replication static metrics (Req 6.1-6.4, 6.9, 6.11).

    ``ev`` is the Evaluator output for the Method being measured; ``runtime_s``
    is the Method's wall-clock runtime in seconds (Req 6.9); ``exact`` is the
    Evaluator output of an Exact_Solver result marked exact for the same
    Instance and Config, or ``None`` when no such result exists (Req 6.9).

    Every undefined metric is reported as NaN with its flag set, never 0 (Req
    6.11). Distances and temporal values are read from the Eligibility_Graph so
    the Metrics_Module shares the Methods' edge values (Req 3.10).
    """
    games_by_id = _games_by_id(inst)
    n_games = len(games_by_id)
    formed = ev.formed  # the Formed_Games G_f (Req 6.1)
    n_formed = len(formed)

    metrics: dict[str, MetricValue] = {}

    # --- Req 6.1: formation rate = |G_f| / |G|, undefined when |G| = 0. ---
    if n_games == 0:
        metrics["formation_rate"] = UNDEFINED
    else:
        metrics["formation_rate"] = DEFINED(n_formed / n_games)

    # Distinct players per Formed_Game on the Final_Assignment (Req 6.2, 6.3).
    final_n = _final_n_per_game(ev)

    # --- Req 6.2: fill rate = sum n_j / sum U_j over G_f, undefined when G_f empty. ---
    if n_formed == 0:
        metrics["fill_rate"] = UNDEFINED
    else:
        num = sum(final_n.get(gid, 0) for gid in formed)
        den = sum(games_by_id[gid].max_players for gid in formed)
        # Every Formed_Game has U_j >= L_j >= 1, so den > 0 whenever G_f is
        # non-empty; the undefined case is exactly G_f empty (Req 6.2).
        metrics["fill_rate"] = DEFINED(num / den)

    # --- Req 6.3: minimum-roster margin, mean over G_f of (n-L)/(U-L), ---
    # --- using 1 when L = U; undefined when G_f empty. ---
    if n_formed == 0:
        metrics["min_roster_margin"] = UNDEFINED
    else:
        total = 0.0
        # Sorted, so the float sum does not depend on the hash seed (D37, Req 16.5).
        for gid in sorted(formed):
            g = games_by_id[gid]
            lo = g.min_players
            hi = g.max_players
            if hi == lo:
                total += 1.0  # L = U -> margin 1 (Req 6.3)
            else:
                total += (final_n.get(gid, 0) - lo) / (hi - lo)
        metrics["min_roster_margin"] = DEFINED(total / n_formed)

    # --- Req 6.4: mean Haversine_Distance (miles) and mean ---
    # --- Temporal_Compatibility over all Final pairs; undefined when none. ---
    n_pairs = len(ev.final)
    if n_pairs == 0:
        metrics["mean_distance_mi"] = UNDEFINED
        metrics["mean_temporal"] = UNDEFINED
    else:
        dist_sum = 0.0
        temp_sum = 0.0
        # Sorted, so the float sums do not depend on the hash seed (D37, Req 16.5).
        for pid, gid in sorted(ev.final):
            idx = graph.lookup(pid, gid)
            # Every Final pair is an Eligible_Edge, so idx is never None; d and
            # t are read straight from the graph arrays (Req 3.10).
            dist_sum += float(graph.d[idx])
            temp_sum += float(graph.t[idx])
        metrics["mean_distance_mi"] = DEFINED(dist_sum / n_pairs)
        metrics["mean_temporal"] = DEFINED(temp_sum / n_pairs)

    # --- Req 6.9: the four Constraint_Violation counts and runtime. ---
    metrics["violations_ineligible"] = DEFINED(ev.violations["ineligible"])
    metrics["violations_over_capacity"] = DEFINED(ev.violations["over_capacity"])
    metrics["violations_overlap"] = DEFINED(ev.violations["overlap"])
    metrics["violations_duplicate"] = DEFINED(ev.violations["duplicate"])
    metrics["runtime_s"] = DEFINED(runtime_s)

    # --- Req 6.9: optimality gaps against an exact B5 result. ---
    # Y = Formed_Game count (primary level); Q = secondary quality term. Both
    # come from the Evaluator-recomputed Static_Objective (never a Method's own
    # reported objective).
    y_method = ev.static_obj[0]
    q_method = ev.static_obj[1]
    if exact is None:
        # No result marked exact -> both gaps undefined (Req 6.9).
        metrics["formation_gap"] = UNDEFINED
        metrics["quality_gap"] = UNDEFINED
    else:
        y_exact = exact.static_obj[0]
        q_exact = exact.static_obj[1]
        # formation gap = (Y_exact - Y) / Y_exact, undefined when Y_exact = 0.
        if y_exact == 0:
            metrics["formation_gap"] = UNDEFINED
        else:
            metrics["formation_gap"] = DEFINED((y_exact - y_method) / y_exact)
        # quality gap = (Q_exact - Q) / Q_exact, only when Y = Y_exact and
        # Q_exact != 0; undefined otherwise (Req 6.9).
        if y_method != y_exact or q_exact == 0:
            metrics["quality_gap"] = UNDEFINED
        else:
            metrics["quality_gap"] = DEFINED((q_exact - q_method) / q_exact)

    return metrics


def equal_formation_share(rows: Sequence[Mapping[str, object]]) -> float:
    """Share of exact seeds on which Y_method = Y_exact (Req 6.9).

    ``rows`` is one entry per seed for a single configuration x Method, each a
    mapping that carries whether an Exact_Solver result marked exact exists for
    that seed (key ``"exact"``, truthy) and the two Formed_Game counts
    ``"y_method"`` and ``"y_exact"``. The share is the fraction, over the seeds
    that have an exact result, on which the Method matched the exact
    Formed_Game count. Returns NaN when no seed in ``rows`` has an exact result
    (an undefined share is never reported as 0, Req 6.11).
    """
    exact_rows = [row for row in rows if row.get("exact")]
    if not exact_rows:
        return math.nan
    matched = sum(1 for row in exact_rows if row["y_method"] == row["y_exact"])
    return matched / len(exact_rows)


# ---------------------------------------------------------------------------
# Dynamic metrics (Req 6.5-6.8)
# ---------------------------------------------------------------------------
def _dropped_below_min(unit: LossUnit, games: Optional[Mapping[str, object]]) -> bool:
    """Whether the unit's affected Game dropped below L_j at this event (Req 6.5)."""
    if unit.n_before is None or unit.n_after is None:
        return False
    if games is not None and unit.affected_game in games:
        lo = games[unit.affected_game].min_players  # type: ignore[attr-defined]
        return unit.n_before >= lo and unit.n_after < lo
    # Fallback without L_j: a strict roster drop on the affected Game is the
    # handler's signal that recovery was needed (the handler only enters the
    # recovery path when the Game fell below L_j, Req 11.3).
    return unit.n_after < unit.n_before


def _c_units(
    event_log: Sequence[EventRecord], games: Optional[Mapping[str, object]]
) -> list[tuple[int, LossUnit]]:
    """Units of the set C, each with its event index in ``event_log`` (Req 6.5).

    C holds accepted cancellations whose affected Game went from viable to below
    viable. v3: one unit per affected Game, so a Player who held several Games counts
    each lost Game once (Req 6.5, 11.1). The event index puts each unit in event order,
    which the recovery lookup needs.
    """
    return [
        (idx, unit)
        for idx, rec in enumerate(event_log)
        if rec.accepted and rec.event.kind == "cancel"
        for unit in loss_units(rec)
        if unit.affected_game is not None and _dropped_below_min(unit, games)
    ]


def _recovery_instant(
    event_index: int,
    unit: LossUnit,
    recovery_time_by_game: Mapping[str, int],
    viability_instants_by_game: Optional[Mapping[str, Sequence[tuple[int, int]]]],
) -> Optional[int]:
    """Return the Engine_Time at which the unit's Game was restored, or None (Req 6.6).

    Order of preference: a restoration within the cancellation event (``recovered_at_s``);
    then, when per-Game viability records are given (V3.5), the first record of the Game
    at or after the loss in event order; then, as a fallback, the single instant per
    Game. That single instant belongs to the Game's latest loss, so it cannot resolve an
    earlier loss of the same Game.
    """
    if unit.recovered_at_s is not None:
        return unit.recovered_at_s
    if viability_instants_by_game is not None:
        records = viability_instants_by_game.get(unit.affected_game, ())
        return first_viability_at_or_after(records, event_index)
    return recovery_time_by_game.get(unit.affected_game)


def _c_r_repairs(
    c_units: Sequence[tuple[int, LossUnit]],
    kickoff_formed: Mapping[str, bool],
    recovery_time_by_game: Mapping[str, int],
    viability_instants_by_game: Optional[Mapping[str, Sequence[tuple[int, int]]]],
) -> list[tuple[int, LossUnit, Optional[int]]]:
    """Units of C_r (viable at kickoff, Req 6.5) with their recovery instant or None."""
    return [
        (
            idx,
            unit,
            _recovery_instant(idx, unit, recovery_time_by_game, viability_instants_by_game),
        )
        for idx, unit in c_units
        if bool(kickoff_formed.get(unit.affected_game, False))
    ]


def _later(
    c_r_repairs: Sequence[tuple[int, LossUnit, Optional[int]]],
) -> list[tuple[int, str, int, int]]:
    """Later repairs (Req 20.2): C_r units restored strictly after their cancellation."""
    return [
        (idx, unit.affected_game, unit.event_time_s, instant)
        for idx, unit, instant in c_r_repairs
        if instant is not None and instant > unit.event_time_s
    ]


def later_repair_instants(
    event_log: Sequence[EventRecord],
    kickoff_formed: Mapping[str, bool],
    games: Optional[Mapping[str, object]] = None,
    recovery_time_by_game: Optional[Mapping[str, int]] = None,
    viability_instants_by_game: Optional[Mapping[str, Sequence[tuple[int, int]]]] = None,
) -> list[tuple[int, str, int, int]]:
    """List the later repairs of C_r as ``(event index, game id, cancellation s, repair s)``.

    These are the repairs that ``recovery_later_mean_min`` averages (Req 20.2). The
    list is exposed so that a replay can compare each repair, not only the mean. The
    arguments have the same meaning as in :func:`dynamic_metrics`.
    """
    c_r = _c_r_repairs(
        _c_units(event_log, games),
        kickoff_formed,
        recovery_time_by_game or {},
        viability_instants_by_game,
    )
    return _later(c_r)


def dynamic_metrics(
    event_log: Sequence[EventRecord],
    kickoff_formed: Mapping[str, bool],
    games: Optional[Mapping[str, object]] = None,
    recovery_time_by_game: Optional[Mapping[str, int]] = None,
    viability_instants_by_game: Optional[Mapping[str, Sequence[tuple[int, int]]]] = None,
) -> dict[str, MetricValue]:
    """Compute the cancellation-recovery metrics from an event log (Req 6.5-6.8).

    ``event_log`` is the ordered sequence of :class:`EventRecord` from one
    Replication; ``kickoff_formed`` maps each Game id to its Formed_Game status
    at its own kickoff s_j, used for post-cancellation formation (Req 6.7).
    ``games`` optionally maps game_id -> Game so L_j is available for the exact
    C-membership test of Req 6.5 (``n_before >= L_j and n_after < L_j``); when it
    is omitted, membership in C uses the handler's recorded roster drop
    (``n_before`` and ``n_after`` with ``n_after < n_before``) as the signal
    that the affected Game dropped below viability.

    ``viability_instants_by_game`` (V3.5) maps each Game id to its ordered
    ``(event index, Engine_Time)`` viability records from the Simulator. A loss is
    resolved to the first record at or after it in event order, so an earlier loss
    keeps its own repair when the same Game is lost again. ``recovery_time_by_game``
    is the older single instant per Game. It is used only when no viability records
    are given, and it cannot resolve an earlier loss of a Game that was lost twice.

    Metrics (all undefined values are NaN with the flag set, never 0, Req 6.11):

    - ``recovery_rate`` = |C_r| / |C|, undefined when C is empty (Req 6.5).
    - ``recovery_time_mean_min`` = mean recovery time in minutes over C_r,
      undefined when C_r is empty (Req 6.6).
    - ``post_cancel_formation_rate`` = share of Games affected by a cancellation
      in C that are Formed_Games at their kickoff (Req 6.7), undefined when no
      Game is affected by a cancellation in C.
    - ``churn_total`` and ``reassignments_total`` -- the per-Replication sums of
      the per-event Churn and reassignment counts over every handled event (Req
      6.8).
    - ``arrivals`` -- the number of ``arrive_player`` events in the event log,
      always defined (Req 20.3).
    - ``recovery_later_mean_min`` -- mean minutes from cancellation to viability
      over the repairs of C_r that came after their cancellation event (Req
      20.2), undefined when there are none.
    - ``kickoff_left_min_mean`` -- mean over the units of C_r with a recovery instant
      of (kickoff s_j minus recovery instant) in minutes (V3.A4). The kickoff is
      ``Game.start`` converted with ``to_engine_time``. Undefined when ``games`` is not
      given (no kickoff can be read) or when no unit has a recovery instant.
    - ``donor_candidate_events`` -- the number of event records whose recovery had at
      least one case (b) candidate, a candidate holding one overlapping Game it would
      move from (V3.A25 a). Undefined when the log has no cancellation event.
    """

    # Set C: accepted cancellations whose affected Game went from viable to
    # below viable (Req 6.5), one unit per affected Game (v3, Req 11.1).
    c_units = _c_units(event_log, games)
    c_records = [unit for _idx, unit in c_units]

    metrics: dict[str, MetricValue] = {}
    recovery_time_by_game = recovery_time_by_game or {}

    # --- Req 6.5: cancellation recovery rate = |C_r| / |C|. ---
    # A cancellation in C is RECOVERED iff its affected Game returned to
    # n_j >= L_j by its kickoff s_j (Req 6.5, 11.6). The authoritative signal for
    # "viable at kickoff" is ``kickoff_formed`` (the Simulator freezes each Game's
    # roster at s_j and records n_j >= L_j, Req 12.8). This credits recovery no
    # matter WHICH event restored viability -- the recovery may complete on the
    # cancel event itself or on a later arrival through the pending set D
    # (Req 11.11). (Earlier code read only the cancel record's recovered_at_s,
    # which is never set for the pending->arrival path, so arrival-based recovery
    # was invisible and recovery_rate was stuck at 0.)
    c_r_repairs = _c_r_repairs(
        c_units,
        kickoff_formed,
        recovery_time_by_game,
        viability_instants_by_game,
    )
    c_r_records = [unit for _idx, unit, _instant in c_r_repairs]
    if not c_records:
        metrics["recovery_rate"] = UNDEFINED
    else:
        metrics["recovery_rate"] = DEFINED(len(c_r_records) / len(c_records))
    # D40: the counts behind recovery_rate, so its denominators are visible.
    metrics["lost_games"] = DEFINED(len(c_records))
    metrics["restored_games"] = DEFINED(len(c_r_records))

    # --- Req 6.6: mean recovery time in minutes over C_r. ---
    # Recovery time is (recovery instant - cancellation time) / 60 minutes on
    # Engine_Time (Req 6.6, 1.9). The recovery instant comes from, in order of
    # preference: the cancel record's own recovered_at_s (same-event recovery),
    # then the Simulator's viability records (the first viability instant of the
    # Game at or after the loss, V3.5), or the single per-game instant when no
    # records are given. A game in C_r with no known recovery instant is omitted
    # from the time mean but still counts toward recovery_rate.
    if not c_r_records:
        metrics["recovery_time_mean_min"] = UNDEFINED
    else:
        deltas_min: list[float] = []
        for _idx, unit, instant in c_r_repairs:
            if instant is None:
                continue
            deltas_min.append((instant - unit.event_time_s) / 60.0)
        if not deltas_min:
            metrics["recovery_time_mean_min"] = UNDEFINED
        else:
            metrics["recovery_time_mean_min"] = DEFINED(sum(deltas_min) / len(deltas_min))

    # --- Req 20.2: simulated minutes to viability for later repairs. ---
    # A later repair is a unit of C_r restored after its cancellation event, not
    # within it. Its instant is read as in the Req 6.6 mean above (recovered_at_s,
    # then the viability records, else recovery_time_by_game). An instant equal to
    # the event time is a same-event restoration and an instant before it is not a
    # repair, so both are skipped (see _later). Undefined when no unit qualifies: a 0
    # would read as "restored within the event" (Req 20.2, 6.11).
    later_deltas_min: list[float] = [
        (instant - t_c) / 60.0 for _idx, _gid, t_c, instant in _later(c_r_repairs)
    ]
    if later_deltas_min:
        metrics["recovery_later_mean_min"] = DEFINED(
            sum(later_deltas_min) / len(later_deltas_min)
        )
    else:
        metrics["recovery_later_mean_min"] = UNDEFINED

    # --- V3.A4: kickoff time left, over C_r units with a recovery instant. ---
    # Same instant as Req 6.6 (c_r_repairs). The kickoff is read from the Game object,
    # so without ``games`` there is no kickoff and the metric is undefined. A unit whose
    # Game is not in ``games`` or that has no instant is left out.
    if games is None:
        metrics["kickoff_left_min_mean"] = UNDEFINED
    else:
        kickoff_left_min: list[float] = []
        for _idx, unit, instant in c_r_repairs:
            if instant is None or unit.affected_game not in games:
                continue
            kickoff_s = to_engine_time(
                games[unit.affected_game].start,  # type: ignore[attr-defined]
                unit.affected_game,
                "start",
            )
            kickoff_left_min.append((kickoff_s - instant) / 60.0)
        metrics["kickoff_left_min_mean"] = (
            DEFINED(sum(kickoff_left_min) / len(kickoff_left_min))
            if kickoff_left_min
            else UNDEFINED
        )

    # --- Req 6.7: post-cancellation formation rate over Games affected by C. ---
    # One boolean per Game affected by at least one cancellation in C, true iff
    # that Game is a Formed_Game at its kickoff s_j (Req 6.7).
    affected_games = {rec.affected_game for rec in c_records}
    affected_games.discard(None)
    if not affected_games:
        metrics["post_cancel_formation_rate"] = UNDEFINED
    else:
        formed_count = sum(
            1 for gid in affected_games if bool(kickoff_formed.get(gid, False))
        )
        metrics["post_cancel_formation_rate"] = DEFINED(
            formed_count / len(affected_games)
        )

    # --- Req 6.8: per-Replication Churn and reassignment totals. ---
    # Summed over every handled event; a rejected or no-op event contributes 0.
    churn_total = sum(rec.churn for rec in event_log)
    reassignments_total = sum(rec.reassignments for rec in event_log)
    metrics["churn_total"] = DEFINED(churn_total)
    metrics["reassignments_total"] = DEFINED(reassignments_total)

    # --- v3 timing and displacement measures (Req 11.6, 20.2, 20.3) ---
    metrics["recruits_total"] = DEFINED(sum(rec.recruits for rec in event_log))
    # Req 20.3: arrivals per run = every arrive_player event in the log (a count, so
    # a run with no arrivals is 0, which is defined).
    metrics["arrivals"] = DEFINED(
        sum(1 for rec in event_log if rec.event.kind == "arrive_player")
    )

    timed = [rec.wall_s for rec in event_log if rec.wall_s > 0.0]
    metrics["handler_wall_s_mean"] = (
        DEFINED(sum(timed) / len(timed)) if timed else UNDEFINED
    )

    # Each lost Game in C (one unit per Game): share restored within its own event.
    lost_units = [
        unit
        for rec in event_log
        if rec.accepted and rec.event.kind == "cancel"
        for unit in loss_units(rec)
        if unit.affected_game is not None and _dropped_below_min(unit, games)
    ]
    if lost_units:
        same_event = sum(
            1 for unit in lost_units if unit.recovered_at_s == unit.event_time_s
        )
        metrics["same_event_share"] = DEFINED(same_event / len(lost_units))
    else:
        metrics["same_event_share"] = UNDEFINED

    # Players displaced from other Games by the events that recovered a Game.
    displaced = []
    for rec in event_log:
        if not (rec.accepted and rec.event.kind == "cancel"):
            continue
        recovered = any(
            unit.recovered_at_s is not None and _dropped_below_min(unit, games)
            for unit in loss_units(rec)
        )
        if recovered:
            donors = {
                pid for (pid, _gid) in rec.removed if pid != rec.event.entity_id
            }
            displaced.append(len(donors))
    metrics["displaced_per_recovery_mean"] = (
        DEFINED(sum(displaced) / len(displaced)) if displaced else UNDEFINED
    )

    # --- V3.A25 (a): events with at least one donor candidate (case (b)). ---
    # Undefined (NaN, flag set) when the log has no cancellation event at all. A run
    # with cancellations but no donor candidate reports a defined 0.
    if any(rec.event.kind == "cancel" for rec in event_log):
        metrics["donor_candidate_events"] = DEFINED(
            sum(1 for rec in event_log if rec.donor_candidate)
        )
    else:
        metrics["donor_candidate_events"] = UNDEFINED

    return metrics
