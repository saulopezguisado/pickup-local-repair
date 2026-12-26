"""S9 recovery mechanism competitors (task 17).

Three designed recovery baselines share one wrapper:

* ``LQ-Greedy`` -- B3 direct effect, then the all-source lower-quota repair of
  :func:`engine.methods.s9_sources.repair_from_assignment` run to closure on the
  post-direct-effect assignment.
* ``CPSAT`` -- B3 direct effect, then one global lexicographic CP-SAT
  reoptimization after each accepted cancellation.
* ``Rolling`` -- B3 direct effect, then a Delta-gated, horizon-limited CP-SAT
  reoptimization after every event.

These are our own benchmarks. None of them is a published method of a cited
author (``evaluation/s9_development/competitor_mechanism_spec.md``).

Common wrapper
--------------
Every event runs the unchanged ``BaselineHandler("B3")`` first. A cancellation
removes only the cancelling player's future pairs; an arrival places the player
into every open eligible, non-overlapping game. The wrapper then applies only its
own mechanism and merges both effects into one
:class:`~engine.events.EventRecord` (``added = after - before``,
``removed = before - after``). A game is frozen at an event when
``kickoff_s <= event.time_s``: its pairs are snapshotted before the direct effect
and restored exactly after the direct effect and after the mechanism, and a
changed frozen pair is a defect (:class:`CompetitorFeasibilityError`). The
Simulator's own rollback is a defensive backstop only.

CP-SAT competitors are built on ``_B5Model`` from ``b5_exact.py`` without editing
that module. A per-solve *reduced* working Instance and EligibilityGraph is
built, so that the model is never edited after construction:

* a fixed (frozen, or beyond the rolling horizon) game with a formed roster is
  kept with its ``x`` fixed and ``y = 1``;
* a fixed game with no pairs is kept with ``y = 0`` and ``x = 0``;
* a fixed game with pairs below ``L`` cannot be expressed with the B5 linking
  and minimum-roster constraints, so it is removed from the reduced Instance;
  the pairs on the removed game are restored verbatim after the solve, and
  every player holding one of them has ``x = 0`` on each game that overlaps
  the removed game (``graph.overlap_pairs``). The holder's other games stay
  free, so the solver may dissolve them (superseding addendum v2; the v1 rule
  fixed every other ``x`` of a holder and made 60 of 60 captured rolling
  solves INFEASIBLE);
* a player who is ineligible or has not yet arrived has ``x = 0`` on every
  non-frozen game, and that precedence beats restoration;
* every non-fixed game that is formed after the direct effect keeps
  ``sum(x) >= L`` (donor protection).

The fixings are added inside ``_add_base_constraints`` of a ``_B5Model``
subclass, i.e. as part of construction; ``b5_exact.py`` is untouched.

Solver trace
------------
:func:`reset_solver_trace` starts a worker-local per-replication trace. The
handler appends one record per attempted solve; the worker returns
:func:`solver_trace` in its picklable result (the main process never reads worker
memory).

Rolling constants
-----------------
``SELECTED_H_MINUTES`` and ``SELECTED_DELTA_MINUTES`` were ``None`` until the
task-19 development selection wrote the chosen values into this file
(``evaluation/s9_development/rolling_selection.json``, tuning run
``s9d-20261207T011906Z-tune3``). While either is ``None`` the final and
development rolling ids raise :class:`RollingNotSelectedError`; the nine fixed
grid ids never depend on them.
"""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import replace
from typing import Any, Iterable, Mapping, Optional

from ortools.sat.python import cp_model

from engine.eligibility import EligibilityGraph, build_graph
from engine.events import Event, EventRecord, displacement_counts
from engine.methods import s9_sources
from engine.methods.b5_exact import (
    _apply_params,
    _B5Model,
    _solve_two_stage,
    _solve_weighted,
    _validate_params,
)
from engine.methods.dynamic_base import (
    DynamicState,
    _is_eligible_pair,
    make_baseline_handler,
)
from engine.model import Instance

__all__ = [
    "SELECTED_H_MINUTES",
    "SELECTED_DELTA_MINUTES",
    "RollingNotSelectedError",
    "CompetitorFeasibilityError",
    "ROLLING_H_MINUTES",
    "ROLLING_DELTA_MINUTES",
    "ROLLING_GRID_METHOD_IDS",
    "COMPETITOR_CLASSES",
    "SOLVER_TRACE_COLUMNS",
    "TRACE_REASONS",
    "DYNAMIC_RULE_LABELS",
    "LQGreedyHandler",
    "CPSATHandler",
    "RollingHandler",
    "make_competitor_handler",
    "parse_competitor_spec",
    "is_solver_competitor_spec",
    "rolling_grid_method_id",
    "parse_rolling_grid_id",
    "reset_solver_trace",
    "solver_trace",
    "finalize_solver_trace",
    "aggregate_solver_trace",
    "merge_event_records",
]

#: Selected rolling horizon / re-solve gap in simulated minutes, written by the
#: task-19 development selection (rolling_selection.json); hashed by the runner
#: via ``evaluation.s9.amendment_guard.rolling_constants_sha256``.
SELECTED_H_MINUTES: Optional[int] = 120
SELECTED_DELTA_MINUTES: Optional[int] = 30

#: Design-choice grids (simulated minutes). Not measured results.
ROLLING_H_MINUTES: tuple[int, ...] = (30, 60, 120)
ROLLING_DELTA_MINUTES: tuple[int, ...] = (15, 30, 60)
ROLLING_GRID_METHOD_IDS: tuple[str, ...] = tuple(
    f"S9D-Recovery-Rolling-H{h}-D{d}"
    for h in ROLLING_H_MINUTES
    for d in ROLLING_DELTA_MINUTES
)

COMPETITOR_CLASSES: tuple[str, ...] = ("LQ-Greedy", "CPSAT", "Rolling")

#: Canonical dynamic-rule labels recorded in the addendum.
DYNAMIC_RULE_LABELS: Mapping[str, str] = {
    "LQ-Greedy": "LQ_greedy",
    "CPSAT": "CPSAT_global",
    "Rolling": "rolling_cpsat",
}

SOLVER_TRACE_COLUMNS: tuple[str, ...] = (
    "config_id",
    "method",
    "seed",
    "event_index",
    "event_time_s",
    "event_kind",
    "solver_status",
    "solver_bound",
    "exact_label",
    "stage_status",
    "solve_runtime_s",
    "H",
    "Delta",
    "applied",
    "reason",
)

REASON_OPTIMAL = "optimal_applied"
REASON_FEASIBLE = "feasible_non_exact_applied"
REASON_FAILED = "solver_failed_post_direct_retained"
REASON_TIMEOUT = "timeout"
REASON_WORKER_ERROR = "worker_error"
REASON_NO_SOLVE = "no_solve_attempted"
TRACE_REASONS: tuple[str, ...] = (
    REASON_OPTIMAL,
    REASON_FEASIBLE,
    REASON_FAILED,
    REASON_TIMEOUT,
    REASON_WORKER_ERROR,
    REASON_NO_SOLVE,
)
_SOLVE_REASONS = frozenset({REASON_OPTIMAL, REASON_FEASIBLE, REASON_FAILED})


class RollingNotSelectedError(RuntimeError):
    """The rolling H/Delta constants were not selected yet (task 19)."""


class CompetitorFeasibilityError(RuntimeError):
    """A competitor published an infeasible, frozen-violating or non-viable state."""


# ---------------------------------------------------------------------------
# Spec parsing
# ---------------------------------------------------------------------------
def rolling_grid_method_id(h_minutes: int, delta_minutes: int) -> str:
    """Return the development grid id for ``(H, Delta)``."""
    return f"S9D-Recovery-Rolling-H{int(h_minutes)}-D{int(delta_minutes)}"


def parse_rolling_grid_id(method_id: str) -> Optional[tuple[int, int]]:
    """Return ``(H, Delta)`` minutes for a grid id, else ``None``."""
    if method_id not in ROLLING_GRID_METHOD_IDS:
        return None
    body = method_id[len("S9D-Recovery-Rolling-H"):]
    h_text, _, d_text = body.partition("-D")
    return int(h_text), int(d_text)


def parse_competitor_spec(spec: str) -> tuple[str, Optional[tuple[int, int]]]:
    """Parse a dispatch spec (``LQ-Greedy``, ``CPSAT``, ``Rolling``, ``Rolling-H30-D15``)."""
    if spec in COMPETITOR_CLASSES:
        return spec, None
    if spec.startswith("Rolling-H"):
        parsed = parse_rolling_grid_id(f"S9D-Recovery-{spec}")
        if parsed is not None:
            return "Rolling", parsed
    raise ValueError(f"unknown competitor spec {spec!r}")


def is_solver_competitor_spec(spec: str) -> bool:
    """True for CPSAT and every rolling spec (they write solver traces)."""
    mechanism, _ = parse_competitor_spec(spec)
    return mechanism in ("CPSAT", "Rolling")


# ---------------------------------------------------------------------------
# Worker-local solver trace
# ---------------------------------------------------------------------------
_TRACE: list[dict[str, Any]] = []
_TRACE_CONTEXT: dict[str, Any] = {"config_id": "", "method": "", "seed": None}


def reset_solver_trace(
    *, config_id: str = "", method: str = "", seed: Optional[int] = None
) -> None:
    """Clear the worker-local trace and set the active replication identity.

    The worker entry point calls this before simulation; handlers read the
    identity when they append a record.
    """
    _TRACE.clear()
    _TRACE_CONTEXT.update(
        {"config_id": str(config_id), "method": str(method), "seed": seed}
    )


def solver_trace() -> list[dict[str, Any]]:
    """Return a picklable copy of the current worker-local trace."""
    return [dict(record) for record in _TRACE]


def _blank_record(**overrides: Any) -> dict[str, Any]:
    record: dict[str, Any] = {column: None for column in SOLVER_TRACE_COLUMNS}
    record["config_id"] = _TRACE_CONTEXT["config_id"]
    record["method"] = _TRACE_CONTEXT["method"]
    record["seed"] = _TRACE_CONTEXT["seed"]
    record["applied"] = False
    record.update(overrides)
    return record


def finalize_solver_trace(
    method_id: str, *, h_minutes: Optional[int] = None, delta_minutes: Optional[int] = None
) -> list[dict[str, Any]]:
    """Return the trace; add one ``no_solve_attempted`` row when needed.

    A solver competitor (CPSAT/Rolling) replication with no attempted solve gets
    exactly one ``no_solve_attempted`` row with blank event and status fields. A
    replication that attempted solves is returned unchanged, and LQ-Greedy (no
    solver) gets no row.
    """
    rows = solver_trace()
    spec = _spec_from_method_id(method_id)
    if spec is None or not is_solver_competitor_spec(spec):
        return rows
    if any(row["reason"] in _SOLVE_REASONS for row in rows):
        return rows
    if not any(row["reason"] == REASON_NO_SOLVE for row in rows):
        rows.append(
            _blank_record(
                method=method_id,
                H=h_minutes,
                Delta=delta_minutes,
                reason=REASON_NO_SOLVE,
            )
        )
    return rows


def _spec_from_method_id(method_id: str) -> Optional[str]:
    for prefix in ("S9D-Recovery-", "S9-Recovery-"):
        if method_id.startswith(prefix):
            spec = method_id[len(prefix):]
            try:
                parse_competitor_spec(spec)
            except ValueError:
                return None
            return spec
    return None


def aggregate_solver_trace(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Deterministic multi-solve raw status aggregation (design).

    * every attempted solve OPTIMAL -> ``OPTIMAL`` / ``exact``;
    * at least one FEASIBLE and none failed -> ``FEASIBLE`` / ``non_exact``;
    * any failed solve -> ``excluded=True`` (``solver_failed``), no raw row;
    * no solve attempted -> blank status, ``not_applicable``.

    ``solver_bound`` is always blank for a competitor raw row. ``timeout`` and
    ``worker_error`` markers are not solves and are never converted into a status.
    """
    solves = [row for row in rows if row.get("reason") in _SOLVE_REASONS]
    if not solves:
        return {
            "solver_status": "",
            "exact_label": "not_applicable",
            "solver_bound": None,
            "excluded": False,
            "n_solves": 0,
            "n_failed": 0,
        }
    n_failed = sum(1 for row in solves if row["reason"] == REASON_FAILED)
    if n_failed:
        return {
            "solver_status": "",
            "exact_label": "failed",
            "solver_bound": None,
            "excluded": True,
            "n_solves": len(solves),
            "n_failed": n_failed,
        }
    if all(row["reason"] == REASON_OPTIMAL for row in solves):
        status, label = "OPTIMAL", "exact"
    else:
        status, label = "FEASIBLE", "non_exact"
    return {
        "solver_status": status,
        "exact_label": label,
        "solver_bound": None,
        "excluded": False,
        "n_solves": len(solves),
        "n_failed": 0,
    }


# ---------------------------------------------------------------------------
# EventRecord merge
# ---------------------------------------------------------------------------
def merge_event_records(
    direct: EventRecord,
    before: Iterable[tuple[str, str]],
    after: Iterable[tuple[str, str]],
    state: DynamicState,
) -> EventRecord:
    """Merge the B3 direct record and the mechanism effect into one record.

    ``added``/``removed`` come from the wrapper snapshots ``before``/``after``
    (taken around the complete handler call, after frozen-pair restoration).
    ``accepted``, ``reason`` and the affected-game bookkeeping come from the
    direct record. For a cancellation, ``n_end`` and ``recovered_at_s`` are set
    per lost game from the final roster by the rule the Proposed handler uses:
    a game that fell below ``L`` and is back at ``L`` or above at the end of the
    event is recovered at the event time. Churn, reassignments and recruits use
    the engine's single definition; the Simulator recomputes them from the same
    before/after sets.
    """
    before_set = frozenset(before)
    after_set = frozenset(after)
    event = direct.event
    lower = {g.id: int(g.min_players) for g in state.instance.games}
    roster = Counter(gid for _pid, gid in after_set)

    per_game = direct.per_game
    scalars: dict[str, Any] = {}
    if direct.accepted and per_game:
        new_entries = []
        for gid, n_before, n_after, _n_end, rta in per_game:
            n_end = roster.get(gid, 0)
            recovered = rta
            lo = lower.get(gid)
            if (
                recovered is None
                and lo is not None
                and n_after is not None
                and n_after < lo
                and n_end >= lo
            ):
                recovered = int(event.time_s)
            new_entries.append((gid, n_before, n_after, n_end, recovered))
        per_game = tuple(new_entries)
        first = per_game[0]
        scalars = {"n_end": first[3], "recovered_at_s": first[4]}

    churn, reassignments, recruits = displacement_counts(
        before_set,
        after_set,
        exclude=event.entity_id if event.kind == "cancel" else None,
    )
    return replace(
        direct,
        added=frozenset(after_set - before_set),
        removed=frozenset(before_set - after_set),
        per_game=per_game,
        churn=churn,
        reassignments=reassignments,
        recruits=recruits,
        **scalars,
    )


# ---------------------------------------------------------------------------
# Reduced CP-SAT reoptimization model
# ---------------------------------------------------------------------------
class _ReoptPlan:
    """Per-solve fixing plan (built from the post-direct-effect state)."""

    def __init__(
        self,
        state: DynamicState,
        frozen: frozenset[str],
        fixed_games: frozenset[str],
        unavailable: frozenset[str],
    ) -> None:
        inst = state.instance
        self.current: frozenset[tuple[str, str]] = frozenset(state.assignment)
        roster = Counter(gid for _pid, gid in self.current)
        self.lower = {g.id: int(g.min_players) for g in inst.games}
        self.frozen = frozen
        self.unavailable = unavailable
        self.fixed_formed: set[str] = set()
        self.fixed_empty: set[str] = set()
        self.excluded: set[str] = set()
        for gid in sorted(fixed_games):
            n = roster.get(gid, 0)
            if n >= self.lower[gid]:
                self.fixed_formed.add(gid)
            elif n == 0:
                self.fixed_empty.add(gid)
            else:
                self.excluded.add(gid)
        self.fixed_games = frozenset(self.fixed_formed | self.fixed_empty)
        self.holders = frozenset(
            pid for pid, gid in self.current if gid in self.excluded
        )
        # A holder keeps the pair restored on an excluded game, which is not in
        # the reduced model, so the model's own overlap constraint cannot see
        # it. Block every game that overlaps an excluded game the holder holds
        # (engine Overlapping_Games definition: ``graph.overlap_pairs``). The
        # holder's other games stay free.
        self.holder_blocked: dict[str, frozenset[str]] = {}
        if self.excluded and self.holders:
            neighbours: dict[str, set[str]] = {gid: set() for gid in self.excluded}
            for pair in state.graph.overlap_pairs:
                first, second = tuple(pair)
                if first in neighbours:
                    neighbours[first].add(second)
                if second in neighbours:
                    neighbours[second].add(first)
            blocked: dict[str, set[str]] = {}
            for pid, gid in self.current:
                if gid in self.excluded:
                    blocked.setdefault(pid, set()).update(neighbours[gid])
            self.holder_blocked = {
                pid: frozenset(gids) for pid, gids in blocked.items()
            }
        # Donor protection: formed after the direct effect and not fixed.
        self.protect = frozenset(
            gid
            for gid in self.lower
            if gid not in fixed_games and roster.get(gid, 0) >= self.lower[gid]
        )

    def fixed_value(self, pid: str, gid: str) -> Optional[int]:
        """Return the fixed ``x`` value for an edge, or ``None`` when free."""
        if gid in self.fixed_games:
            return 1 if (pid, gid) in self.current else 0
        if pid in self.unavailable:
            return 0
        if gid in self.holder_blocked.get(pid, ()):
            return 0
        return None

    def restored_pairs(self) -> set[tuple[str, str]]:
        """Pairs restored verbatim on removed (excluded) games."""
        out = set()
        for pid, gid in self.current:
            if gid not in self.excluded:
                continue
            if gid not in self.frozen and pid in self.unavailable:
                continue  # the unavailable-player rule takes precedence
            out.add((pid, gid))
        return out


class _ReoptModel(_B5Model):
    """``_B5Model`` plus the conflict-free fixings, applied during construction."""

    def __init__(self, inst: Instance, graph: EligibilityGraph, plan: _ReoptPlan) -> None:
        self._plan = plan
        super().__init__(inst, graph)

    def _add_base_constraints(self) -> None:
        super()._add_base_constraints()
        plan = self._plan
        graph = self.graph
        model = self.model
        for e in range(len(self.x)):
            pid = graph.player_ids[int(graph.pi[e])]
            gid = graph.game_ids[int(graph.gj[e])]
            value = plan.fixed_value(pid, gid)
            if value is not None:
                model.add(self.x[e] == value)
        for j, gid in enumerate(graph.game_ids):
            if gid in plan.fixed_formed:
                model.add(self.y[j] == 1)
            elif gid in plan.fixed_empty:
                model.add(self.y[j] == 0)
            elif gid in plan.protect:
                edges = self._edges_by_game[j]
                model.add(sum(self.x[e] for e in edges) >= int(self.L[j]))


# ---------------------------------------------------------------------------
# Handlers
# ---------------------------------------------------------------------------
class _CompetitorHandler:
    """Common B3-direct wrapper shared by the three competitors."""

    mechanism_class = ""

    def __init__(self, method_id: str, config: Any) -> None:
        self.method_id = method_id
        self.config = config
        self._direct = make_baseline_handler("B3")
        self._event_index = 0
        self.last_reopt_s: Optional[int] = None
        self.h_minutes: Optional[int] = None
        self.delta_minutes: Optional[int] = None
        #: Append-only repair/audit evidence (diagnostic only).
        self.audit_events: list[dict[str, Any]] = []
        #: Counters of the most recent LQ-Greedy repair call (diagnostic only).
        self.last_repair_counters: Optional[dict[str, Any]] = None

    # -- public entry point ------------------------------------------------
    def handle(self, state: DynamicState, event: Event) -> EventRecord:
        index = self._event_index
        self._event_index += 1
        t = int(event.time_s)
        frozen = frozenset(
            g.id for g in state.instance.games if state.kickoff_s(g.id) <= t
        )
        before = frozenset(state.assignment)
        frozen_snapshot = frozenset(pair for pair in before if pair[1] in frozen)

        direct = self._direct.handle(state, event)
        self._restore_frozen(state, frozen_snapshot, frozen)
        post_direct = frozenset(state.assignment)

        self._mechanism(state, event, index, frozen, direct)
        self._restore_frozen(state, frozen_snapshot, frozen)

        after = frozenset(state.assignment)
        self._verify(state, event, frozen, frozen_snapshot, post_direct, after)
        return merge_event_records(direct, before, after, state)

    # -- helpers -------------------------------------------------------------
    @staticmethod
    def _restore_frozen(
        state: DynamicState,
        snapshot: frozenset[tuple[str, str]],
        frozen: frozenset[str],
    ) -> None:
        current = {pair for pair in state.assignment if pair[1] in frozen}
        if current != snapshot:
            state.assignment.difference_update(current)
            state.assignment.update(snapshot)

    @staticmethod
    def _unavailable(state: DynamicState, t: int) -> frozenset[str]:
        late = {pid for pid in state.graph.player_ids if state.arrival_of(pid) > t}
        return frozenset(set(state.ineligible) | late)

    def _mechanism(
        self,
        state: DynamicState,
        event: Event,
        index: int,
        frozen: frozenset[str],
        direct: EventRecord,
    ) -> None:  # pragma: no cover - overridden
        raise NotImplementedError

    def _verify(
        self,
        state: DynamicState,
        event: Event,
        frozen: frozenset[str],
        frozen_snapshot: frozenset[tuple[str, str]],
        post_direct: frozenset[tuple[str, str]],
        after: frozenset[tuple[str, str]],
    ) -> None:
        """Defect checks run before a record can be published."""
        t = int(event.time_s)
        if frozenset(p for p in after if p[1] in frozen) != frozen_snapshot:
            raise CompetitorFeasibilityError(
                f"{self.method_id}: frozen pair changed at t={t}"
            )
        roster = Counter(gid for _pid, gid in after)
        for gid, n in roster.items():
            if n > state.capacity(gid):
                raise CompetitorFeasibilityError(
                    f"{self.method_id}: game {gid} over capacity ({n}) at t={t}"
                )
        held: dict[str, list[str]] = {}
        for pid, gid in after:
            held.setdefault(pid, []).append(gid)
            if not _is_eligible_pair(state.graph, pid, gid):
                raise CompetitorFeasibilityError(
                    f"{self.method_id}: ineligible pair ({pid}, {gid}) at t={t}"
                )
        overlap = state.graph.overlap_pairs
        for pid, gids in held.items():
            ordered = sorted(gids)
            for i, a in enumerate(ordered):
                for b in ordered[i + 1:]:
                    if frozenset((a, b)) in overlap:
                        raise CompetitorFeasibilityError(
                            f"{self.method_id}: player {pid} holds overlapping "
                            f"games {a} and {b} at t={t}"
                        )
        unavailable = self._unavailable(state, t)
        for pid, gid in after - post_direct:
            if pid in unavailable:
                raise CompetitorFeasibilityError(
                    f"{self.method_id}: unavailable player {pid} added to {gid} at t={t}"
                )
            if gid in frozen:
                raise CompetitorFeasibilityError(
                    f"{self.method_id}: pair added on frozen game {gid} at t={t}"
                )
        # Donor rule: a formed game that lost a player (other than through the
        # direct effect) must stay at or above L.
        lower = {g.id: int(g.min_players) for g in state.instance.games}
        post_roster = Counter(gid for _pid, gid in post_direct)
        donors = {gid for _pid, gid in post_direct - after}
        for gid in sorted(donors):
            if post_roster.get(gid, 0) >= lower[gid] and roster.get(gid, 0) < lower[gid]:
                raise CompetitorFeasibilityError(
                    f"{self.method_id}: donor game {gid} fell below L at t={t}"
                )

    @staticmethod
    def _apply(state: DynamicState, new_assignment: Iterable[tuple[str, str]]) -> None:
        new = set(new_assignment)
        state.assignment.clear()
        state.assignment.update(new)


class LQGreedyHandler(_CompetitorHandler):
    """B3 direct effect plus all-source lower-quota repair to closure."""

    mechanism_class = "LQ-Greedy"

    def _mechanism(self, state, event, index, frozen, direct) -> None:
        t = int(event.time_s)
        raw, counters, _audit = s9_sources.repair_from_assignment(
            state.instance,
            state.graph,
            sorted(state.assignment),
            s9_sources.SOURCE_ORDER,
            self.audit_events,
            frozen_game_ids=frozen,
            unavailable_player_ids=self._unavailable(state, t),
        )
        self.last_repair_counters = counters
        self._apply(state, raw)


class _SolverHandler(_CompetitorHandler):
    """Shared reduced-model reoptimization for CPSAT and Rolling."""

    def _solve_trace_record(
        self,
        event: Event,
        index: int,
        *,
        status: str,
        bound: Optional[float],
        exact_label: str,
        runtime_s: float,
        applied: bool,
        reason: str,
    ) -> None:
        seed = _TRACE_CONTEXT["seed"]
        if seed is None:
            seed = int(self.config.seed)
        _TRACE.append(
            _blank_record(
                method=self.method_id,
                seed=seed,
                event_index=index,
                event_time_s=int(event.time_s),
                event_kind=event.kind,
                solver_status=status,
                solver_bound=bound,
                exact_label=exact_label,
                stage_status=exact_label,
                solve_runtime_s=runtime_s,
                H=self.h_minutes,
                Delta=self.delta_minutes,
                applied=applied,
                reason=reason,
            )
        )

    def _reoptimize(
        self,
        state: DynamicState,
        event: Event,
        index: int,
        frozen: frozenset[str],
        *,
        horizon_s: Optional[int] = None,
    ) -> bool:
        """Run one reduced-model solve. Returns True when a solve was attempted."""
        t = int(event.time_s)
        inst = state.instance
        fixed = set(frozen)
        if horizon_s is not None:
            fixed |= {
                g.id for g in inst.games if state.kickoff_s(g.id) > t + horizon_s
            }
        plan = _ReoptPlan(state, frozen, frozenset(fixed), self._unavailable(state, t))

        reduced_games = tuple(g for g in inst.games if g.id not in plan.excluded)
        if not reduced_games:
            return False  # nothing to optimize: no solve is attempted

        started = time.perf_counter()
        status = "CONSTRUCTION_ERROR"
        bound: Optional[float] = None
        label = "failed"
        raw: Optional[tuple] = None
        try:
            explicit = inst.explicit_edges
            if explicit is not None:
                keep = {g.id for g in reduced_games}
                explicit = frozenset(e for e in explicit if e[1] in keep)
            reduced_inst = Instance(
                players=inst.players,
                games=reduced_games,
                config=inst.config,
                metadata=inst.metadata,
                explicit_edges=explicit,
            )
            _validate_params(inst.config)
            reduced_graph = build_graph(reduced_inst)
            b5 = _ReoptModel(reduced_inst, reduced_graph, plan)
            solver = cp_model.CpSolver()
            params_record = _apply_params(solver, inst.config)
            encoding = str(inst.config.encoding)
            info: dict[str, Any] = {
                "objective": "lexicographic",
                "beta": None,
                "encoding": "weighted" if encoding == "weighted" else "two-stage",
                "S": b5.S,
                "W": None,
                "params": params_record,
            }
            if encoding == "weighted":
                raw, info = _solve_weighted(b5, solver, info, len(b5.x), b5.S)
            else:
                raw, info = _solve_two_stage(b5, solver, info, b5.S)
            status = str(info.get("status", "UNKNOWN"))
            label = {"exact": "exact", "non-exact": "non_exact"}.get(
                str(info.get("label")), "failed"
            )
            raw_bound = info.get("bound")
            bound = None if raw_bound is None else float(raw_bound)
        except Exception:  # noqa: BLE001 -- a construction/solver error is solver_failed
            label = "failed"
            status = "CONSTRUCTION_ERROR"
            raw = None
        runtime = time.perf_counter() - started

        if label == "failed" or raw is None:
            self._solve_trace_record(
                event, index, status=status, bound=None, exact_label="failed",
                runtime_s=runtime, applied=False, reason=REASON_FAILED,
            )
            return True

        new_assignment = set(raw) | plan.restored_pairs()
        self._apply(state, new_assignment)
        self._solve_trace_record(
            event, index, status=status, bound=bound, exact_label=label,
            runtime_s=runtime, applied=True,
            reason=REASON_OPTIMAL if label == "exact" else REASON_FEASIBLE,
        )
        return True


class CPSATHandler(_SolverHandler):
    """B3 direct effect plus global CP-SAT reoptimization after a cancellation."""

    mechanism_class = "CPSAT"

    def _mechanism(self, state, event, index, frozen, direct) -> None:
        if event.kind != "cancel" or not direct.accepted:
            return  # arrivals (and rejected cancellations) make no solve
        self._reoptimize(state, event, index, frozen)


class RollingHandler(_SolverHandler):
    """B3 direct effect plus Delta-gated, horizon-limited CP-SAT reoptimization."""

    mechanism_class = "Rolling"

    def __init__(
        self, method_id: str, config: Any, *, h_minutes: int, delta_minutes: int
    ) -> None:
        super().__init__(method_id, config)
        self.h_minutes = int(h_minutes)
        self.delta_minutes = int(delta_minutes)

    def _mechanism(self, state, event, index, frozen, direct) -> None:
        t = int(event.time_s)
        gap_s = self.delta_minutes * 60
        if self.last_reopt_s is not None and t - self.last_reopt_s < gap_s:
            return
        attempted = self._reoptimize(
            state, event, index, frozen, horizon_s=self.h_minutes * 60
        )
        if attempted:
            # Updated after every attempted solve, including a failed one.
            self.last_reopt_s = t


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------
def make_competitor_handler(method_id: str, spec: str, config: Any):
    """Build the handler for a dispatch ``spec`` (see :func:`parse_competitor_spec`).

    Final ``Rolling`` and development ``Rolling`` read the module-level
    ``SELECTED_H_MINUTES`` / ``SELECTED_DELTA_MINUTES`` at call time and raise
    :class:`RollingNotSelectedError` while either is ``None``. Grid ids carry
    their own fixed H and Delta.
    """
    mechanism, grid = parse_competitor_spec(spec)
    if mechanism == "LQ-Greedy":
        return LQGreedyHandler(method_id, config)
    if mechanism == "CPSAT":
        return CPSATHandler(method_id, config)
    if grid is None:
        h, delta = SELECTED_H_MINUTES, SELECTED_DELTA_MINUTES
        if h is None or delta is None:
            raise RollingNotSelectedError(
                f"{method_id}: rolling H/Delta are not selected yet; run the "
                "task-19 development selection and write SELECTED_H_MINUTES and "
                "SELECTED_DELTA_MINUTES before using this id"
            )
    else:
        h, delta = grid
    return RollingHandler(method_id, config, h_minutes=h, delta_minutes=delta)
