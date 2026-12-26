"""Dynamic-event records shared across the engine (Req 11, 12, design "Events").

A dynamic experiment is a stream of :class:`Event` values (a cancellation, an
arriving Player, or an arriving Game) applied in simulated time, and the handler
for each event returns an :class:`EventRecord` describing what it did. These two
types are the single contract between four components:

- the Proposed_Dynamic handler and the baseline dynamic handlers, which consume
  an :class:`Event` and produce an :class:`EventRecord` (Req 11.1-11.13, 8.10);
- the Simulator, which samples the :class:`Event` stream and collects the
  :class:`EventRecord` log (Req 12.2-12.4); and
- :mod:`engine.metrics`, whose :func:`~engine.metrics.dynamic_metrics` reads the
  :class:`EventRecord` log to compute the cancellation-recovery metrics (Req
  6.5-6.8).

They live in their own module (not in ``proposed_dynamic``) so that the metrics
code can read event records without importing any Method module, and both are
re-exported from :mod:`engine` so the Simulator and S4 use only the public API
(Req 1.3). This module is pure data: only the standard library is imported here
(Req 1.2).

Time convention: ``time_s`` and ``recovered_at_s`` are Engine_Time (integer
seconds since 1970-01-01T00:00:00Z, Req 1.9). Simulated minutes relative to a
run origin are ``(time_s - origin_s) / 60`` (Req 12.1); the Metrics_Module
converts the recovery-time delta to minutes as ``delta_s / 60`` (Req 6.6).
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from typing import Literal, NamedTuple, Optional

__all__ = ["EventKind", "Event", "EventRecord"]

# The three dynamic-event kinds (design "Proposed_Dynamic"). A cancellation
# removes a Player; the two arrival kinds introduce a new Player or a new Game.
EventKind = Literal["cancel", "arrive_player", "arrive_game"]


@dataclass(frozen=True)
class Event:
    """One dynamic event in a simulated run (design "Events").

    Fields:

    - ``time_s`` -- the Engine_Time (integer seconds since the epoch) at which
      the event fires; simulated minutes relative to a run origin ``origin_s``
      are ``(time_s - origin_s) / 60`` (Req 12.1, 1.9).
    - ``kind`` -- ``"cancel"``, ``"arrive_player"``, or ``"arrive_game"``.
    - ``entity_id`` -- the Player id (for ``"cancel"`` and ``"arrive_player"``)
      or Game id (for ``"arrive_game"``) the event concerns.

    Equal-time events are ordered by ``(kind, entity_id)`` by the Simulator
    (Req 12.4); the ordering key is left to the caller, not baked in here.
    """

    time_s: int
    kind: EventKind
    entity_id: str


@dataclass(frozen=True)
class EventRecord:
    """The outcome of handling one :class:`Event` (design "Events", Req 11.6).

    One record is produced per handled event by every dynamic handler (the
    Proposed_Dynamic handler and the baseline handlers), logged by the Simulator
    (Req 12.4), and read by :func:`engine.metrics.dynamic_metrics` (Req 6.5-6.8).

    Fields:

    - ``event`` -- the :class:`Event` that was handled.
    - ``accepted`` -- ``False`` for a rejected event (e.g. a cancellation naming
      an unknown Player or a Player holding no later Game), ``True`` otherwise
      (Req 11.12). A rejected event leaves the assignment identical to x0.
    - ``reason`` -- a human-readable reason when ``accepted`` is ``False``, else
      ``None`` (Req 11.12).
    - ``added`` / ``removed`` -- the ``(player_id, game_id)`` pairs added to and
      removed from the Raw_Assignment as a result of the event (Req 12.4). For a
      no-op these are empty.
    - ``affected_game`` -- for a cancellation, the Game the cancelling Player
      left (its roster is the one checked for recovery); ``None`` when no Game
      was affected.
    - ``n_before`` / ``n_after`` -- the affected Game's roster size n_j
      immediately before and immediately after the event's direct effect
      (before any recovery search), or ``None`` when no Game was affected. The
      Metrics_Module uses these to decide set C: a cancellation is in C iff
      ``n_before >= L_j`` and ``n_after < L_j`` (Req 6.5).
    - ``n_end`` -- the affected Game's roster size after the handler finished
      (after any recovery), or ``None`` when no Game was affected.
    - ``churn`` -- the number of Players, excluding the cancelling Player, whose
      Game assignment changed between x0 and the re-optimized assignment (Req
      6.8, Glossary Churn).
    - ``reassignments`` -- the subset of ``churn`` consisting of moves and
      additions only (Req 6.8, Glossary).
    - ``recovered_at_s`` -- for a recovered cancellation, the Engine_Time at
      which the affected Game first returned to n_j >= L_j, else ``None``; the
      recovery time is ``(recovered_at_s - event.time_s) / 60`` minutes (Req
      6.6).
    """

    event: Event
    accepted: bool
    reason: Optional[str]
    added: frozenset
    removed: frozenset
    affected_game: Optional[str]
    n_before: Optional[int]
    n_after: Optional[int]
    n_end: Optional[int]
    churn: int
    reassignments: int
    recovered_at_s: Optional[int]
    # v3 (Req 11.1, 11.6): one entry per Game affected by a cancellation, as
    # (game_id, n_before, n_after, n_end, recovered_at_s). Empty for records that
    # affect at most one Game; ``loss_units`` then falls back to the scalar fields.
    per_game: tuple = ()
    # v3 (Req 6.8, 20.3): Recruits are Players with no Game before the event who
    # hold a Game after it. Set by the Simulator for every Method.
    recruits: int = 0
    # v3 (Req 20.2): wall-clock seconds spent in the handler for this event.
    wall_s: float = 0.0
    # V3.A25 (a): True iff a candidate considered for this event's recovery held
    # exactly one overlapping Game and would move from it (a case (b) candidate).
    # Set only by the Proposed_Dynamic handler; the baseline handlers leave False.
    donor_candidate: bool = False


def displacement_counts(before, after, exclude):
    """Return ``(churn, reassignments, recruits)`` for one event (v3).

    - Churn (displacement, decision D3): Players, other than ``exclude``, who held
      a Game before the event and whose set of Games changed. A Player who was
      only removed from a Game counts as churn.
    - Reassignments: the churned Players who hold a Game they did not hold before
      (a move), per the Glossary.
    - Recruits: Players who held no Game before the event and hold one after it.
      They are reported separately and are not churn.
    """
    before_by = {}
    after_by = {}
    for pid, gid in before:
        before_by.setdefault(pid, set()).add(gid)
    for pid, gid in after:
        after_by.setdefault(pid, set()).add(gid)

    churn = reassignments = recruits = 0
    for pid in set(before_by) | set(after_by):
        if pid == exclude:
            continue
        b = before_by.get(pid, set())
        a = after_by.get(pid, set())
        if not b:
            if a:
                recruits += 1
            continue
        if a != b:
            churn += 1
            if a - b:
                reassignments += 1
    return churn, reassignments, recruits


class LossUnit(NamedTuple):
    """One affected Game of one event, the unit used by the recovery metrics (v3).

    A cancellation of a Player who held several future Games yields one unit per
    Game, so each lost Game is counted once (Req 6.5, 11.1).
    """

    affected_game: Optional[str]
    n_before: Optional[int]
    n_after: Optional[int]
    n_end: Optional[int]
    recovered_at_s: Optional[int]
    event_time_s: int


def loss_units(rec: "EventRecord") -> list[LossUnit]:
    """Return the affected-Game units of ``rec`` (v3).

    Uses ``rec.per_game`` when the handler filled it; otherwise one unit from the
    scalar fields of the record (the v2 layout).
    """
    if rec.per_game:
        return [LossUnit(*entry, rec.event.time_s) for entry in rec.per_game]
    return [
        LossUnit(
            rec.affected_game,
            rec.n_before,
            rec.n_after,
            rec.n_end,
            rec.recovered_at_s,
            rec.event.time_s,
        )
    ]


def first_viability_at_or_after(records, event_index: int) -> Optional[int]:
    """Return the Engine_Time of the first viability record at or after ``event_index``.

    ``records`` is a sequence of ``(event index, Engine_Time)`` pairs in ascending
    event-index order, as the Simulator writes them (V3.5). A loss at ``event_index``
    is repaired by the first record whose event index is not smaller. The comparison
    uses event order, not Engine_Time, so a viability record that has the same time as
    the loss but comes earlier in the log is not counted. Returns None when no record
    qualifies.

    Uses ``bisect.bisect_left`` with its ``key`` argument, which Python 3.10 added
    (Python documentation, bisect module).
    """
    position = bisect.bisect_left(records, event_index, key=lambda rec: rec[0])
    if position == len(records):
        return None
    return int(records[position][1])
