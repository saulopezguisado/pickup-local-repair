"""Frozen-game-aware effective replay and donor audit (R11.13, R11.14).

The Simulator's ``_apply_event`` may roll back a state change for a Game whose
kickoff has already passed while leaving ``EventRecord.added`` and
``EventRecord.removed`` unchanged.  A recovery audit therefore must never
apply raw record pairs blindly.  This module:

* snapshots each Game's kickoff, lower bound, and upper bound;
* removes pairs on Games with ``kickoff_s <= event.time_s`` from the effective
  added/removed sets and records the ignored frozen pairs;
* reverse-applies the effective sets from ``SimRun.final_assignment`` to
  recover the time-zero Raw_Assignment;
* replays forward from that recovered set and requires the same final
  assignment;
* derives donor moves only from effective removed pairs (a cancellation
  excludes the cancelling Player; an arrival treats every removed pair as a
  donor move), checks donor viability, and produces event/detail audit rows;
* computes the raw replay counters used by the runner's publication gate.

No production static re-solve happens here.  The only inputs are the
unchanged ``SimRun`` and the Instance's frozen Game facts.  A direct static
raw assignment is optional test-only evidence (``time_zero_raw_equal``).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from typing import Any, Iterable, Mapping, Optional, Sequence

from engine import Event, EventRecord, Instance, to_engine_time

__all__ = [
    "FrozenGameSnapshot",
    "EffectiveEvent",
    "ReplayTrace",
    "RecoveryAuditResult",
    "RECOVERY_IDENTITY_DESIGN_COLUMNS",
    "snapshot_frozen_games",
    "effective_event",
    "build_effective_events",
    "effective_events",
    "reverse_recover",
    "reverse_recover_time_zero",
    "replay_forward",
    "replay_effective_events",
    "time_zero_raw_sha256",
    "event_stream_sha256",
    "audit_sim_run",
    "audit_recovery",
    "donor_event_rows",
    "donor_audit_rows",
    "recovery_identity_row",
    "identity_check_row",
    "recovery_rate_identity",
]

#: The design's identity-check layout (the runner's CSV schema is registered
#: separately; this is the audit evidence row).
RECOVERY_IDENTITY_DESIGN_COLUMNS: tuple[str, ...] = (
    "config_id",
    "method",
    "seed",
    "lost_games",
    "restored_games",
    "recovery_rate",
    "identity_applicable",
    "identity_passed",
    "time_zero_raw_equal",
    "final_after_evaluator_equal",
    "replay_final_equal",
    "event_stream_sha256",
    "check_passed",
    "failure_reason",
)


def _pair_set(pairs: Iterable[Sequence[str]]) -> frozenset[tuple[str, str]]:
    return frozenset((str(pid), str(gid)) for pid, gid in pairs)


def _canonical_pairs(pairs: Iterable[Sequence[str]]) -> list[list[str]]:
    return [[pid, gid] for pid, gid in sorted((str(p), str(g)) for p, g in pairs)]


def time_zero_raw_sha256(raw: Iterable[Sequence[str]]) -> str:
    """SHA-256 of canonical sorted ``(player_id, game_id)`` pairs.

    The encoding matches the S9 raw-assignment hash convention: compact JSON,
    UTF-8, no trailing newline, sorted pair order.
    """
    payload = json.dumps(
        _canonical_pairs(raw), ensure_ascii=False, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def event_stream_sha256(events: Iterable[Event]) -> str:
    """SHA-256 of the ordered ``(time_s, kind, entity_id)`` event stream."""
    payload = json.dumps(
        [
            [int(event.time_s), str(event.kind), str(event.entity_id)]
            for event in events
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class FrozenGameSnapshot:
    """The Game facts needed to decide whether a pair is frozen at an event."""

    kickoff_s: Mapping[str, int]
    lower: Mapping[str, int]
    upper: Mapping[str, int]

    @classmethod
    def from_instance(cls, inst: Instance) -> "FrozenGameSnapshot":
        kickoff = {
            game.id: int(to_engine_time(game.start, game.id, "start"))
            for game in inst.games
        }
        lower = {game.id: int(game.min_players) for game in inst.games}
        upper = {game.id: int(game.max_players) for game in inst.games}
        return cls(kickoff_s=kickoff, lower=lower, upper=upper)

    def is_frozen(self, game_id: str, time_s: int) -> bool:
        """True when ``game_id`` kicked off at or before ``time_s``."""
        kickoff = self.kickoff_s.get(game_id)
        return kickoff is not None and int(kickoff) <= int(time_s)


@dataclass(frozen=True)
class EffectiveEvent:
    """One EventRecord's effective (non-frozen) state change."""

    event_index: int
    event: Event
    target_game: Optional[str]
    effective_added: frozenset[tuple[str, str]]
    effective_removed: frozenset[tuple[str, str]]
    frozen_added_ignored: int
    frozen_removed_ignored: int
    replay_consistent: bool = True

    @property
    def event_time_s(self) -> int:
        return int(self.event.time_s)

    @property
    def event_kind(self) -> str:
        return str(self.event.kind)

    @property
    def entity_id(self) -> str:
        return str(self.event.entity_id)


@dataclass(frozen=True)
class ReplayTrace:
    """Result of replaying effective sets forward from a time-zero set."""

    time_zero_raw: frozenset[tuple[str, str]]
    final_assignment: frozenset[tuple[str, str]]
    pre_event_states: tuple[frozenset[tuple[str, str]], ...]
    post_event_states: tuple[frozenset[tuple[str, str]], ...]
    event_consistent: tuple[bool, ...]
    final_equal: bool

    @property
    def consistent(self) -> bool:
        return bool(self.final_equal and all(self.event_consistent))


@dataclass(frozen=True)
class RecoveryAuditResult:
    """Complete effective-replay and donor audit for one dynamic run."""

    snapshot: FrozenGameSnapshot
    effective_events: tuple[EffectiveEvent, ...]
    time_zero_raw: frozenset[tuple[str, str]]
    replay_final_assignment: frozenset[tuple[str, str]]
    pre_event_states: tuple[frozenset[tuple[str, str]], ...]
    post_event_states: tuple[frozenset[tuple[str, str]], ...]
    event_replay_consistent: tuple[bool, ...]
    replay_final_equal: bool
    reverse_consistent: bool
    event_replay_mismatch: bool
    time_zero_raw_sha256: str
    event_stream_sha256: str
    donor_games_used: int
    donor_players_displaced: int
    donor_viability_failures: int
    _donor_event_rows: tuple[Mapping[str, Any], ...]
    _donor_audit_rows: tuple[Mapping[str, Any], ...]

    def raw_fields(self) -> dict[str, Any]:
        """The scalar fields appended to an S9 raw recovery row."""
        return {
            "time_zero_raw_sha256": self.time_zero_raw_sha256,
            "donor_games_used": int(self.donor_games_used),
            "donor_players_displaced": int(self.donor_players_displaced),
            "donor_viability_failures": int(self.donor_viability_failures),
            "event_replay_mismatch": bool(self.event_replay_mismatch),
        }


def snapshot_frozen_games(inst: Instance) -> FrozenGameSnapshot:
    """Snapshot kickoff/lower/upper Game facts for effective replay."""
    return FrozenGameSnapshot.from_instance(inst)


def effective_event(
    record: EventRecord,
    event_index: int,
    snapshot: FrozenGameSnapshot | Mapping[str, int],
) -> EffectiveEvent:
    """Filter one EventRecord to changes on Games not frozen at its time.

    ``snapshot`` may be a :class:`FrozenGameSnapshot` or a plain
    ``game_id -> kickoff_s`` mapping for focused fixtures.
    """
    if not isinstance(snapshot, FrozenGameSnapshot):
        snapshot = FrozenGameSnapshot(
            kickoff_s={str(gid): int(value) for gid, value in snapshot.items()},
            lower={},
            upper={},
        )
    time_s = int(record.event.time_s)
    frozen_added = {
        (pid, gid)
        for pid, gid in record.added
        if snapshot.is_frozen(str(gid), time_s)
    }
    frozen_removed = {
        (pid, gid)
        for pid, gid in record.removed
        if snapshot.is_frozen(str(gid), time_s)
    }
    added = _pair_set(record.added) - _pair_set(frozen_added)
    removed = _pair_set(record.removed) - _pair_set(frozen_removed)
    return EffectiveEvent(
        event_index=int(event_index),
        event=record.event,
        target_game=record.affected_game,
        effective_added=added,
        effective_removed=removed,
        frozen_added_ignored=len(frozen_added),
        frozen_removed_ignored=len(frozen_removed),
    )


def build_effective_events(
    event_log: Sequence[EventRecord],
    snapshot: FrozenGameSnapshot | Mapping[str, int],
) -> tuple[EffectiveEvent, ...]:
    """Build effective events in exact log order (no re-sorting)."""
    return tuple(
        effective_event(record, index, snapshot)
        for index, record in enumerate(event_log)
    )


# Short aliases used by callers/tests.
effective_events = build_effective_events


def reverse_recover(
    final_assignment: Iterable[Sequence[str]],
    events: Sequence[EffectiveEvent | EventRecord],
    snapshot: FrozenGameSnapshot | Mapping[str, int] | None = None,
) -> frozenset[tuple[str, str]]:
    """Reverse-apply effective sets to recover the time-zero assignment.

    ``events`` may be effective events or raw EventRecords; raw records are
    filtered with ``snapshot`` (required in that form).
    """
    if events and isinstance(events[0], EventRecord):
        if snapshot is None:
            raise ValueError("snapshot is required to replay raw EventRecords")
        events = build_effective_events(events, snapshot)
    current = {(str(pid), str(gid)) for pid, gid in final_assignment}
    for event in reversed(tuple(events)):
        current = (current - set(event.effective_added)) | set(
            event.effective_removed
        )
    return frozenset(current)


reverse_recover_time_zero = reverse_recover


def replay_forward(
    time_zero: Iterable[Sequence[str]],
    events: Sequence[EffectiveEvent | EventRecord],
    *,
    expected_final: Optional[Iterable[Sequence[str]]] = None,
    snapshot: FrozenGameSnapshot | Mapping[str, int] | None = None,
) -> ReplayTrace:
    """Replay effective sets forward, checking each event's local inverse.

    ``events`` may be effective events or raw EventRecords; raw records are
    filtered with ``snapshot`` (required in that form).
    """
    if events and isinstance(events[0], EventRecord):
        if snapshot is None:
            raise ValueError("snapshot is required to replay raw EventRecords")
        events = build_effective_events(events, snapshot)
    current = {(str(pid), str(gid)) for pid, gid in time_zero}
    pre_states: list[frozenset[tuple[str, str]]] = []
    post_states: list[frozenset[tuple[str, str]]] = []
    local_consistency: list[bool] = []

    for event in events:
        pre = frozenset(current)
        current = (current - set(event.effective_removed)) | set(
            event.effective_added
        )
        post = frozenset(current)
        # Local inverse: reversing this event from its post-state must restore
        # the pre-state.  This catches non-invertible/misreported pair sets
        # even when the final assignment happens to agree.
        reverse_pre = (set(post) - set(event.effective_added)) | set(
            event.effective_removed
        )
        pre_states.append(pre)
        post_states.append(post)
        local_consistency.append(frozenset(reverse_pre) == pre)

    final = frozenset(current)
    final_equal = (
        True
        if expected_final is None
        else final == frozenset((str(p), str(g)) for p, g in expected_final)
    )
    return ReplayTrace(
        time_zero_raw=frozenset((str(p), str(g)) for p, g in time_zero),
        final_assignment=final,
        pre_event_states=tuple(pre_states),
        post_event_states=tuple(post_states),
        event_consistent=tuple(local_consistency),
        final_equal=final_equal,
    )


replay_effective_events = replay_forward


def _roster_counts(assignment: Iterable[Sequence[str]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for _pid, gid in assignment:
        counts[str(gid)] = counts.get(str(gid), 0) + 1
    return counts


def _donor_pairs(event: EffectiveEvent) -> set[tuple[str, str]]:
    """Donor pairs: non-cancelling removed pairs; all removed on arrival."""
    if event.event_kind == "cancel":
        return {
            (pid, gid)
            for pid, gid in event.effective_removed
            if pid != event.entity_id
        }
    return set(event.effective_removed)


def _post_direct_roster(
    event: EffectiveEvent, game_id: str, n_before: int
) -> int:
    """Roster of ``game_id`` right after the event's B3 direct effect.

    The direct effect of a cancellation removes the cancelling player's pairs;
    the direct effect of an arrival adds the arriving player's pairs.  Both are
    visible in the effective event as pairs of ``event.entity_id``.
    """
    if event.event_kind == "cancel":
        removed_self = sum(
            1
            for pid, gid in event.effective_removed
            if gid == game_id and pid == event.entity_id
        )
        return n_before - removed_self
    added_self = sum(
        1
        for pid, gid in event.effective_added
        if gid == game_id and pid == event.entity_id
    )
    return n_before + added_self


def _build_donor_rows(
    events: Sequence[EffectiveEvent],
    pre_states: Sequence[frozenset[tuple[str, str]]],
    post_states: Sequence[frozenset[tuple[str, str]]],
    snapshot: FrozenGameSnapshot,
    event_consistent: Sequence[bool],
    final_equal: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int, int, int]:
    """Return (event rows, detail rows, raw donor counters)."""
    event_rows: list[dict[str, Any]] = []
    detail_rows: list[dict[str, Any]] = []
    total_games = 0
    total_players = 0
    total_viability_failures = 0

    for index, event in enumerate(events):
        pre = pre_states[index]
        post = post_states[index]
        pre_counts = _roster_counts(pre)
        post_counts = _roster_counts(post)
        donors = _donor_pairs(event)
        # Design: displaced players are distinct donor players in the event.
        # Under the overlap rule a player may hold several games, so one
        # player can leave two donor games in one event (e.g. a CP-SAT
        # re-solve); that player is displaced once, not once per pair.
        n_displaced = len({pid for pid, _ in donors})
        by_game: dict[str, list[str]] = {}
        for pid, gid in sorted(donors):
            by_game.setdefault(gid, []).append(pid)

        event_viable_failures = 0
        consistent = bool(event_consistent[index] and final_equal)
        for donor_game in sorted(by_game):
            players = sorted(by_game[donor_game])
            lower = int(snapshot.lower.get(donor_game, 0))
            n_before = int(pre_counts.get(donor_game, 0))
            n_after = int(post_counts.get(donor_game, 0))
            n_direct = _post_direct_roster(event, donor_game, n_before)
            # A donor move protects a Formed_Game: the game must be formed
            # (n >= L) at move time, i.e. after the event's B3 direct effect.
            # Players leaving a game that the direct effect already dropped
            # below L (the "unformed" source of the move-time classification)
            # have no formed game to protect, so n_after < L is not a viability
            # failure there.  The row stays visible with the flag below.
            formed_after_direct = n_direct >= lower
            viable = (n_after >= lower) or (not formed_after_direct)
            if not viable:
                event_viable_failures += 1
            for player in players:
                detail_rows.append(
                    {
                        "event_index": int(event.event_index),
                        "event_time_s": int(event.event_time_s),
                        "event_kind": event.event_kind,
                        "target_game": event.target_game,
                        "donor_game": donor_game,
                        "donor_player": player,
                        "donor_n_before": n_before,
                        "donor_n_after": n_after,
                        "donor_lower": lower,
                        "donor_kickoff_s": int(
                            snapshot.kickoff_s.get(donor_game, 0)
                        ),
                        "donor_viable": bool(viable),
                        "displaced_player_count": len(players),
                        "replay_consistent": consistent,
                        "donor_formed_after_direct": bool(formed_after_direct),
                    }
                )

        event_rows.append(
            {
                "event_index": int(event.event_index),
                "event_time_s": int(event.event_time_s),
                "event_kind": event.event_kind,
                "target_game": event.target_game,
                "frozen_added_ignored": int(event.frozen_added_ignored),
                "frozen_removed_ignored": int(event.frozen_removed_ignored),
                "donor_games_used": len(by_game),
                "displaced_players": n_displaced,
                "donor_viability_failures": int(event_viable_failures),
                "replay_consistent": consistent,
            }
        )
        total_games += len(by_game)
        total_players += n_displaced
        total_viability_failures += event_viable_failures

    return (
        event_rows,
        detail_rows,
        total_games,
        total_players,
        total_viability_failures,
    )


def audit_sim_run(
    inst: Instance,
    sim_run: Any,
    *,
    direct_time_zero_raw: Optional[Iterable[Sequence[str]]] = None,
    metrics: Optional[Mapping[str, Any]] = None,
) -> RecoveryAuditResult:
    """Audit one ``SimRun`` using frozen-game-aware effective replay.

    ``direct_time_zero_raw`` is optional test-only evidence.  ``metrics`` is
    accepted for symmetry with the identity helper; the scalar replay counters
    do not depend on it.  For convenience, ``(sim_run, inst)`` is accepted as
    well as the documented ``(inst, sim_run)`` order.
    """
    if isinstance(sim_run, Instance) and not isinstance(inst, Instance):
        inst, sim_run = sim_run, inst
    snapshot = snapshot_frozen_games(inst)
    effective = build_effective_events(tuple(sim_run.event_log), snapshot)
    time_zero = reverse_recover(sim_run.final_assignment, effective)
    trace = replay_forward(
        time_zero, effective, expected_final=sim_run.final_assignment
    )
    final_equal = bool(trace.final_equal)
    reverse_consistent = all(trace.event_consistent)
    consistent_events = tuple(
        bool(local and final_equal) for local in trace.event_consistent
    )
    effective = tuple(
        replace(event, replay_consistent=consistent_events[index])
        for index, event in enumerate(effective)
    )
    (
        donor_event_rows_raw,
        donor_audit_rows_raw,
        donor_games_used,
        donor_players_displaced,
        donor_viability_failures,
    ) = _build_donor_rows(
        effective,
        trace.pre_event_states,
        trace.post_event_states,
        snapshot,
        trace.event_consistent,
        final_equal,
    )
    mismatch = not (final_equal and reverse_consistent)
    return RecoveryAuditResult(
        snapshot=snapshot,
        effective_events=effective,
        time_zero_raw=time_zero,
        replay_final_assignment=trace.final_assignment,
        pre_event_states=trace.pre_event_states,
        post_event_states=trace.post_event_states,
        event_replay_consistent=consistent_events,
        replay_final_equal=final_equal,
        reverse_consistent=bool(reverse_consistent),
        event_replay_mismatch=bool(mismatch),
        time_zero_raw_sha256=time_zero_raw_sha256(time_zero),
        event_stream_sha256=event_stream_sha256(
            record.event for record in sim_run.event_log
        ),
        donor_games_used=int(donor_games_used),
        donor_players_displaced=int(donor_players_displaced),
        donor_viability_failures=int(donor_viability_failures),
        _donor_event_rows=tuple(donor_event_rows_raw),
        _donor_audit_rows=tuple(donor_audit_rows_raw),
    )


# Compatibility alias used by callers/tests.
audit_recovery = audit_sim_run


def donor_event_rows(
    result: RecoveryAuditResult,
    *,
    config_id: str,
    method: str,
    seed: int,
) -> list[dict[str, Any]]:
    """Return event-level donor audit rows with run keys attached."""
    rows: list[dict[str, Any]] = []
    for source in result._donor_event_rows:
        row = {
            "config_id": config_id,
            "method": method,
            "seed": int(seed),
            **source,
        }
        rows.append(row)
    return rows


def donor_audit_rows(
    result: RecoveryAuditResult,
    *,
    config_id: str,
    method: str,
    seed: int,
) -> list[dict[str, Any]]:
    """Return per-donor detail rows with run keys attached."""
    rows: list[dict[str, Any]] = []
    for source in result._donor_audit_rows:
        row = {
            "config_id": config_id,
            "method": method,
            "seed": int(seed),
            **source,
        }
        rows.append(row)
    return rows


def recovery_rate_identity(
    lost_games: Any,
    restored_games: Any,
    recovery_rate: Any,
) -> tuple[bool, Optional[bool]]:
    """Return ``(applicable, passed)`` for the R11 rate identity.

    The identity is asserted only when ``lost_games > 0``.  A zero-loss row is
    undefined, not zero, and is never an identity failure.
    """
    try:
        lost = int(lost_games)
    except (TypeError, ValueError):
        return False, None
    if lost <= 0:
        return False, None
    try:
        restored = int(restored_games)
        rate = float(recovery_rate)
    except (TypeError, ValueError):
        return True, False
    return True, abs(rate * lost - restored) <= 1e-12


def recovery_identity_row(
    result: RecoveryAuditResult,
    *,
    config_id: str,
    method: str,
    seed: int,
    lost_games: Any = None,
    restored_games: Any = None,
    recovery_rate: Any = None,
    direct_time_zero_raw: Optional[Iterable[Sequence[str]]] = None,
) -> dict[str, Any]:
    """Build the design's per-seed recovery identity-check evidence row."""
    applicable, identity_passed = recovery_rate_identity(
        lost_games, restored_games, recovery_rate
    )
    if direct_time_zero_raw is None:
        time_zero_equal: Any = "not_checked"
        direct_ok = True
    else:
        direct_set = frozenset(
            (str(pid), str(gid)) for pid, gid in direct_time_zero_raw
        )
        time_zero_equal = direct_set == result.time_zero_raw
        direct_ok = bool(time_zero_equal)

    final_after_evaluator_equal = bool(result.replay_final_equal)
    reasons: list[str] = []
    if not result.replay_final_equal:
        reasons.append("replay final assignment differs from SimRun")
    if not result.reverse_consistent:
        reasons.append("effective reverse/forward replay is inconsistent")
    if not direct_ok:
        reasons.append("reverse-recovered time-zero raw differs from direct raw")
    if result.donor_viability_failures:
        reasons.append(
            f"{result.donor_viability_failures} donor game(s) below L_j"
        )
    if applicable and identity_passed is not True:
        reasons.append("recovery_rate * lost_games != restored_games")
    check_passed = not reasons
    return {
        "config_id": config_id,
        "method": method,
        "seed": int(seed),
        "lost_games": lost_games if lost_games is not None else "",
        "restored_games": restored_games if restored_games is not None else "",
        "recovery_rate": recovery_rate if recovery_rate is not None else "",
        "identity_applicable": bool(applicable),
        "identity_passed": identity_passed if applicable else "not_applicable",
        "time_zero_raw_equal": time_zero_equal,
        "final_after_evaluator_equal": final_after_evaluator_equal,
        "replay_final_equal": bool(result.replay_final_equal),
        "event_stream_sha256": result.event_stream_sha256,
        "check_passed": bool(check_passed),
        "failure_reason": "; ".join(reasons),
    }


# Short alias used by callers/tests.
identity_check_row = recovery_identity_row