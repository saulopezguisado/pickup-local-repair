"""S9 shared source-repair skeleton (R4.1-R4.5, R7).

One deterministic repair skeleton is used by both diagnostic directions. It
starts from a supplied Raw_Assignment and an allowed move-source set, then
repeatedly tries to fill unformed Games in the B3-repair order:

* targets: ``(L_j - roster[j], game_id)``;
* candidates: ``(edge_cost, player_id)`` from the Eligibility_Graph;
* source games: ``(not unformed(h), h)`` (unformed first, then game id).

A move is classified at the instant it is applied:

* ``free`` -- the Player holds no Game;
* ``unformed`` -- the Game left is below its minimum roster;
* ``surplus`` -- the formed Game left stays at or above its minimum roster.

A multi-game holder contributes exactly one source, the Game actually left.
A source is usable only when its class is in the allowed mask and the Player's
remaining Games do not overlap the target. A formed donor at exactly ``L_j`` is
protected. A donor at ``L_j + 1`` may donate and remains at ``L_j``.

Each target fill is tentative. It commits only when the target reaches ``L_j``.
A failed fill is undone in exact reverse order, restoring ``held``, ``roster``
and the working counters. The audit is separate and append-only: failed
attempts remain available for mechanism analysis but are never used to rebuild
the assignment.

The subtractive all-sources configuration mirrors :func:`b3_repair.core`
exactly, including its pass order and output ordering, so its ordered raw
tuples and v3-equivalent ``commits``/``moves`` counters are identical. The
no-source direct returns are handled in :mod:`engine.methods.s9_diagnostics`
because they bypass the skeleton.

Only the standard library and engine internals are used here.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Mapping, Optional

from engine.eligibility import EligibilityGraph
from engine.model import Instance

__all__ = [
    "SOURCE_FREE",
    "SOURCE_UNFORMED",
    "SOURCE_SURPLUS",
    "MOVE_SOURCES",
    "SOURCE_ORDER",
    "ROLLBACK_TARGET_DID_NOT_REACH_L",
    "FillRecord",
    "MoveRecord",
    "SourceAudit",
    "normalize_source_mask",
    "source_mask_tuple",
    "repair_from_assignment",
    "direct_return_result",
    "fill_rows",
    "move_rows",
    "game_summary_rows",
    "reconciliation_errors",
    "assert_reconciled",
    "v3_equivalent_counters",
]


# ---------------------------------------------------------------------------
# Source labels
# ---------------------------------------------------------------------------
SOURCE_FREE = "free"
SOURCE_UNFORMED = "unformed"
SOURCE_SURPLUS = "surplus"

#: Canonical order used for masks and counter columns.
SOURCE_ORDER: tuple[str, ...] = (SOURCE_FREE, SOURCE_UNFORMED, SOURCE_SURPLUS)
MOVE_SOURCES: tuple[str, ...] = SOURCE_ORDER

ROLLBACK_TARGET_DID_NOT_REACH_L = "target_did_not_reach_L"


def normalize_source_mask(allowed_sources: Iterable[str] | str) -> frozenset[str]:
    """Return a validated source mask.

    A single source label is accepted for convenience. Unknown labels raise
    ``ValueError`` so a typo cannot silently disable a source.
    """
    if isinstance(allowed_sources, str):
        allowed_sources = (allowed_sources,)
    mask = frozenset(allowed_sources)
    unknown = mask.difference(MOVE_SOURCES)
    if unknown:
        raise ValueError(
            f"unknown move source(s) {sorted(unknown)!r}; "
            f"valid sources are {list(MOVE_SOURCES)!r}"
        )
    return mask


def source_mask_tuple(allowed_sources: Iterable[str] | str) -> tuple[str, ...]:
    """Return the enabled sources in canonical ``SOURCE_ORDER`` order."""
    mask = normalize_source_mask(allowed_sources)
    return tuple(source for source in SOURCE_ORDER if source in mask)


# ---------------------------------------------------------------------------
# Append-only audit records
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FillRecord:
    """One target-fill attempt (the ``s9d_source_fills.csv`` row body)."""

    fill_id: int
    target_game: str
    pass_index: int
    target_order_index: int
    target_n_start: int
    target_n_end: int
    lower: int
    upper: int
    attempted_moves: int
    kept_moves: int
    attempted_free: int
    attempted_unformed: int
    attempted_surplus: int
    kept_free: int
    kept_unformed: int
    kept_surplus: int
    successful: bool
    target_reached_L: bool
    committed_at_pass: Optional[int]

    def as_row(self) -> dict[str, Any]:
        """Return the fill-level row body (caller adds run identifiers)."""
        return asdict(self)


@dataclass(frozen=True)
class MoveRecord:
    """One tentatively applied elementary move (debug audit row body)."""

    fill_id: int
    move_index: int
    target_game: str
    player_id: str
    source_game: Optional[str]
    source_class: str
    target_n_before: int
    target_n_after: int
    source_n_before: Optional[int]
    source_n_after: Optional[int]
    attempted: bool
    kept: bool
    rollback_reason: Optional[str]
    edge_cost: float
    target_deficit_before: int

    def as_row(self) -> dict[str, Any]:
        """Return the debug move row body (caller adds run identifiers)."""
        return asdict(self)


@dataclass
class SourceAudit:
    """Separate append-only audit for the repair skeleton.

    ``fills`` and ``moves`` are typed views for the runner/tests. ``events`` is
    the append-only chronological log; a caller-provided list sink receives the
    same event dictionaries when one is supplied to
    :func:`repair_from_assignment`.
    """

    fills: list[FillRecord] = field(default_factory=list)
    moves: list[MoveRecord] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    direct_return: bool = False
    direct_reference: Optional[str] = None
    sink: Optional[list] = None

    def _emit(self, event: Mapping[str, Any]) -> None:
        record = dict(event)
        self.events.append(record)
        if self.sink is not None and self.sink is not self.events:
            self.sink.append(record)

    def add_fill(self, fill: FillRecord) -> None:
        self.fills.append(fill)
        self._emit({"record_type": "fill", **fill.as_row()})

    def add_move(self, move: MoveRecord) -> None:
        self.moves.append(move)
        self._emit({"record_type": "move", **move.as_row()})


def _coerce_audit(audit: Optional[SourceAudit | list]) -> tuple[SourceAudit, Any]:
    """Return ``(audit_object, value_to_return)`` for the public signature."""
    if audit is None:
        obj = SourceAudit()
        return obj, obj
    if isinstance(audit, SourceAudit):
        return audit, audit
    if isinstance(audit, list):
        obj = SourceAudit(sink=audit)
        return obj, audit
    raise TypeError(
        "audit must be None, a SourceAudit, or a list sink; "
        f"got {type(audit).__name__}"
    )


# ---------------------------------------------------------------------------
# Counter structures
# ---------------------------------------------------------------------------
_GAME_COUNTER_KEYS: tuple[str, ...] = (
    "attempted_fills",
    "successful_fills",
    "failed_fills",
    "target_reached_L_count",
    "attempted_moves",
    "kept_moves",
    "attempted_free",
    "attempted_unformed",
    "attempted_surplus",
    "kept_free",
    "kept_unformed",
    "kept_surplus",
)

_TOTAL_COUNTER_KEYS: tuple[str, ...] = (
    "commits",
    "moves",
    "kept_moves",
    "attempted_moves",
    "attempted_fills",
    "successful_fills",
    "failed_fills",
    "target_reached_L_count",
    "attempted_free",
    "attempted_unformed",
    "attempted_surplus",
    "kept_free",
    "kept_unformed",
    "kept_surplus",
)


def _new_counter_block() -> dict[str, int]:
    return {key: 0 for key in _GAME_COUNTER_KEYS}


def _new_working_counters() -> dict[str, int]:
    """Working counters that must be restored when a fill rolls back.

    These are the committed-state counters only. Attempted-move counters live
    in the append-only audit and are never rolled back.
    """
    return {
        "commits": 0,
        "moves_kept": 0,
        "kept_free": 0,
        "kept_unformed": 0,
        "kept_surplus": 0,
    }


def _new_counters(
    game_ids: Iterable[str], allowed_sources: Iterable[str] | str
) -> dict[str, Any]:
    counters: dict[str, Any] = {key: 0 for key in _TOTAL_COUNTER_KEYS}
    counters.update(
        {
            "passes": 0,
            "source_mask": source_mask_tuple(allowed_sources),
            "games": {gid: _new_counter_block() for gid in game_ids},
            "working": _new_working_counters(),
            "direct_return": False,
            "direct_reference": None,
        }
    )
    return counters


def _sync_working(counters: Mapping[str, Any]) -> None:
    """Copy committed totals into the rollback-protected working counters."""
    working = counters["working"]
    working["commits"] = counters["commits"]
    working["moves_kept"] = counters["moves"]
    working["kept_free"] = counters["kept_free"]
    working["kept_unformed"] = counters["kept_unformed"]
    working["kept_surplus"] = counters["kept_surplus"]


# ---------------------------------------------------------------------------
# Public direct-return helper (used by the two no-source diagnostic arms)
# ---------------------------------------------------------------------------
def direct_return_result(
    raw: Iterable[tuple[str, str]],
    *,
    game_ids: Iterable[str],
    allowed_sources: Iterable[str] | str = (),
    reference: str,
) -> tuple[list[tuple[str, str]], dict[str, Any], SourceAudit]:
    """Return a reference core's raw directly, with zero repair counters.

    The direct return is recorded in the audit. The raw sequence is not
    re-sorted or reconstructed: ordered-tuple identity with the reference core
    is the decisive check.
    """
    raw_list = list(raw)
    counters = _new_counters(game_ids, allowed_sources)
    counters["direct_return"] = True
    counters["direct_reference"] = reference
    audit = SourceAudit(direct_return=True, direct_reference=reference)
    audit._emit({"record_type": "direct_return", "reference": reference})
    return raw_list, counters, audit


# ---------------------------------------------------------------------------
# Shared repair skeleton
# ---------------------------------------------------------------------------
def repair_from_assignment(
    inst: Instance,
    graph: EligibilityGraph,
    start_raw: Iterable[tuple[str, str]],
    allowed_sources: Iterable[str] | str,
    audit: Optional[SourceAudit | list] = None,
    frozen_game_ids: Iterable[str] = frozenset(),
    unavailable_player_ids: Iterable[str] = frozenset(),
) -> tuple[list[tuple[str, str]], dict[str, Any], Any]:
    """Run the deterministic source-masked repair skeleton.

    Parameters
    ----------
    inst, graph:
        The validated Instance and its unchanged Eligibility_Graph.
    start_raw:
        The starting Raw_Assignment. It is treated as a set of pairs, matching
        the design's ``assignment`` state; duplicate input pairs therefore
        cannot produce duplicate output pairs.
    allowed_sources:
        Any subset of ``free``, ``unformed``, ``surplus``.
    audit:
        ``None`` to create a :class:`SourceAudit`, an existing
        :class:`SourceAudit` to append to, or a list sink that receives the
        append-only event dictionaries. The same object is returned.
    frozen_game_ids:
        Games that have kicked off at the event being repaired (task 17,
        recovery competitors). A frozen Game stays in ``held``/``roster`` so
        roster, capacity, overlap and donor accounting still see it, but it can
        never be a fill target, a move source, or a donor. Defaults to the
        empty set, which reproduces the task-4 behaviour byte for byte.
    unavailable_player_ids:
        Players that are ineligible (cancelled) or have not arrived yet. They
        can be neither added to a Game nor moved. Defaults to the empty set.

    Returns
    -------
    ``(raw, counters, audit)`` where ``raw`` is ordered by ``player_ids`` then
    ascending game id within each player, exactly like ``b3_repair.core``.
    """
    mask = normalize_source_mask(allowed_sources)
    audit_obj, audit_return = _coerce_audit(audit)
    frozen = frozenset(frozen_game_ids)
    unavailable = frozenset(unavailable_player_ids)

    player_ids = graph.player_ids
    game_ids = graph.game_ids
    game_by_id = {g.id: g for g in inst.games}
    lo = {gid: int(game_by_id[gid].min_players) for gid in game_ids}
    hi = {gid: int(game_by_id[gid].max_players) for gid in game_ids}
    overlap = graph.overlap_pairs

    # B3-repair candidate order: (edge_cost, player_id) per target.
    eligible: dict[str, list[tuple[float, str]]] = {gid: [] for gid in game_ids}
    for e in range(int(graph.pi.size)):
        pid = player_ids[int(graph.pi[e])]
        gid = game_ids[int(graph.gj[e])]
        eligible[gid].append((float(graph.c[e]), pid))
    for gid in game_ids:
        eligible[gid].sort()

    # Working assignment state. ``assignment`` is a set, so duplicate input
    # pairs are collapsed before any roster/source decision.
    held: dict[str, set[str]] = {pid: set() for pid in player_ids}
    roster: dict[str, int] = {gid: 0 for gid in game_ids}
    assignment: set[tuple[str, str]] = set()
    for pid, gid in start_raw:
        pair = (pid, gid)
        if pair in assignment:
            continue
        assignment.add(pair)
        held[pid].add(gid)
        roster[gid] += 1

    counters = _new_counters(game_ids, mask)

    def unformed(gid: str) -> bool:
        return roster[gid] < lo[gid]

    def overlaps_any(gid: str, others: set[str]) -> bool:
        return any(frozenset((gid, h)) in overlap for h in others)

    progress = True
    pass_index = -1
    fill_id = 0
    while progress:
        progress = False
        pass_index += 1
        order = sorted(
            (gid for gid in game_ids if unformed(gid) and gid not in frozen),
            key=lambda g: (lo[g] - roster[g], g),
        )
        for target_order_index, gid in enumerate(order):
            if not unformed(gid):
                continue

            target_n_start = roster[gid]
            working_snapshot = dict(counters["working"])
            counters["attempted_fills"] += 1
            counters["games"][gid]["attempted_fills"] += 1
            tentative: list[dict[str, Any]] = []
            fill_attempted = {source: 0 for source in SOURCE_ORDER}

            for edge_cost, pid in eligible[gid]:
                if roster[gid] >= lo[gid] or roster[gid] >= hi[gid]:
                    break
                if gid in held[pid]:
                    continue
                if pid in unavailable:
                    continue

                others = held[pid]
                chosen: Optional[str] = None
                source_class: Optional[str] = None
                if not others:
                    if SOURCE_FREE not in mask:
                        continue
                    source_class = SOURCE_FREE
                else:
                    # B3-repair source preference: unformed first, then game id.
                    candidates = sorted(others, key=lambda h: (not unformed(h), h))
                    for h in candidates:
                        if h in frozen:
                            # A frozen Game is never a source or a donor.
                            continue
                        if unformed(h):
                            candidate_class = SOURCE_UNFORMED
                        elif roster[h] - 1 >= lo[h]:
                            candidate_class = SOURCE_SURPLUS
                        else:
                            # Formed donor at exactly L_j: protected.
                            continue
                        if candidate_class not in mask:
                            continue
                        if overlaps_any(gid, others - {h}):
                            continue
                        chosen = h
                        source_class = candidate_class
                        break
                    else:
                        # No enabled, protected, non-overlapping source.
                        continue

                target_n_before = roster[gid]
                target_deficit_before = lo[gid] - target_n_before
                source_n_before: Optional[int] = None
                source_n_after: Optional[int] = None
                if chosen is not None:
                    source_n_before = roster[chosen]
                    held[pid].discard(chosen)
                    roster[chosen] -= 1
                    source_n_after = roster[chosen]
                held[pid].add(gid)
                roster[gid] += 1
                target_n_after = roster[gid]

                assert source_class is not None
                move = {
                    "move_index": len(tentative),
                    "player_id": pid,
                    "source_game": chosen,
                    "source_class": source_class,
                    "target_game": gid,
                    "edge_cost": float(edge_cost),
                    "target_n_before": target_n_before,
                    "target_n_after": target_n_after,
                    "source_n_before": source_n_before,
                    "source_n_after": source_n_after,
                    "target_deficit_before": target_deficit_before,
                }
                tentative.append(move)
                fill_attempted[source_class] += 1

                # Attempted counters are append-only audit, not working state.
                counters["attempted_moves"] += 1
                counters[f"attempted_{source_class}"] += 1
                game_counter = counters["games"][gid]
                game_counter["attempted_moves"] += 1
                game_counter[f"attempted_{source_class}"] += 1

            success = roster[gid] >= lo[gid]
            if success:
                commits = 1
                kept = len(tentative)
                counters["commits"] += commits
                counters["moves"] += kept
                counters["kept_moves"] += kept
                counters["successful_fills"] += 1
                counters["target_reached_L_count"] += 1
                game_counter = counters["games"][gid]
                game_counter["successful_fills"] += 1
                game_counter["target_reached_L_count"] += 1
                game_counter["kept_moves"] += kept
                for source in SOURCE_ORDER:
                    counters[f"kept_{source}"] += fill_attempted[source]
                    game_counter[f"kept_{source}"] += fill_attempted[source]
                _sync_working(counters)
                progress = True
                rollback_reason = None
            else:
                # Exact reverse-order rollback of every elementary move.
                for move in reversed(tentative):
                    pid = move["player_id"]
                    source = move["source_game"]
                    held[pid].discard(gid)
                    roster[gid] -= 1
                    if source is not None:
                        held[pid].add(source)
                        roster[source] += 1
                # Restore the rollback-protected working counters exactly.
                counters["working"].clear()
                counters["working"].update(working_snapshot)
                counters["failed_fills"] += 1
                counters["games"][gid]["failed_fills"] += 1
                rollback_reason = ROLLBACK_TARGET_DID_NOT_REACH_L

            target_reached_L = roster[gid] >= lo[gid]
            fill = FillRecord(
                fill_id=fill_id,
                target_game=gid,
                pass_index=pass_index,
                target_order_index=target_order_index,
                target_n_start=target_n_start,
                target_n_end=roster[gid],
                lower=lo[gid],
                upper=hi[gid],
                attempted_moves=len(tentative),
                kept_moves=len(tentative) if success else 0,
                attempted_free=fill_attempted[SOURCE_FREE],
                attempted_unformed=fill_attempted[SOURCE_UNFORMED],
                attempted_surplus=fill_attempted[SOURCE_SURPLUS],
                kept_free=fill_attempted[SOURCE_FREE] if success else 0,
                kept_unformed=fill_attempted[SOURCE_UNFORMED] if success else 0,
                kept_surplus=fill_attempted[SOURCE_SURPLUS] if success else 0,
                successful=success,
                target_reached_L=target_reached_L,
                committed_at_pass=pass_index if success else None,
            )
            audit_obj.add_fill(fill)

            for move in tentative:
                audit_obj.add_move(
                    MoveRecord(
                        fill_id=fill_id,
                        move_index=move["move_index"],
                        target_game=gid,
                        player_id=move["player_id"],
                        source_game=move["source_game"],
                        source_class=move["source_class"],
                        target_n_before=move["target_n_before"],
                        target_n_after=move["target_n_after"],
                        source_n_before=move["source_n_before"],
                        source_n_after=move["source_n_after"],
                        attempted=True,
                        kept=success,
                        rollback_reason=rollback_reason,
                        edge_cost=move["edge_cost"],
                        target_deficit_before=move["target_deficit_before"],
                    )
                )
            fill_id += 1

    counters["passes"] = pass_index + 1
    out = [(pid, gid) for pid in player_ids for gid in sorted(held[pid])]
    return out, counters, audit_return


# ---------------------------------------------------------------------------
# Row/reconciliation helpers for the runner and tests
# ---------------------------------------------------------------------------
def fill_rows(audit: SourceAudit) -> list[dict[str, Any]]:
    """Return fill-level row bodies in append order."""
    return [fill.as_row() for fill in audit.fills]


def move_rows(audit: SourceAudit) -> list[dict[str, Any]]:
    """Return debug move row bodies in append order."""
    return [move.as_row() for move in audit.moves]


def game_summary_rows(counters: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return compact per-game source counters, one row per game id."""
    rows: list[dict[str, Any]] = []
    for gid in sorted(counters["games"]):
        row = {"target_game": gid}
        row.update(counters["games"][gid])
        rows.append(row)
    return rows


def v3_equivalent_counters(counters: Mapping[str, Any]) -> dict[str, int]:
    """Return only the counters that exist on ``b3_repair.core``.

    S9 labels, source masks, and extra audit fields are deliberately excluded
    from identity decisions.
    """
    return {"commits": int(counters["commits"]), "moves": int(counters["moves"])}


def reconciliation_errors(
    counters: Mapping[str, Any], audit: SourceAudit
) -> list[str]:
    """Return every counter/audit reconciliation failure (empty when valid).

    Checks the R4.5/R7.6 invariants: fill outcomes, source totals, per-game
    sums, successful fills reaching ``L_j``, and the v3-equivalent counters.
    """
    errors: list[str] = []
    fills = list(audit.fills)

    if counters["attempted_fills"] != len(fills):
        errors.append(
            f"attempted_fills={counters['attempted_fills']} != fill rows={len(fills)}"
        )
    if counters["attempted_fills"] != (
        counters["successful_fills"] + counters["failed_fills"]
    ):
        errors.append("attempted_fills != successful_fills + failed_fills")
    if counters["successful_fills"] != counters["target_reached_L_count"]:
        errors.append("successful_fills != target_reached_L_count")
    if counters["commits"] != counters["successful_fills"]:
        errors.append("commits != successful_fills")
    if counters["moves"] != counters["kept_moves"]:
        errors.append("moves != kept_moves")

    for source in SOURCE_ORDER:
        if counters[f"attempted_{source}"] < 0 or counters[f"kept_{source}"] < 0:
            errors.append(f"negative {source} counter")
    if counters["attempted_moves"] != sum(
        counters[f"attempted_{source}"] for source in SOURCE_ORDER
    ):
        errors.append("attempted source totals != attempted_moves")
    if counters["kept_moves"] != sum(
        counters[f"kept_{source}"] for source in SOURCE_ORDER
    ):
        errors.append("kept source totals != kept_moves")

    working = counters["working"]
    if working["commits"] != counters["commits"]:
        errors.append("working commits not restored/synced")
    if working["moves_kept"] != counters["moves"]:
        errors.append("working moves not restored/synced")
    for source in SOURCE_ORDER:
        if working[f"kept_{source}"] != counters[f"kept_{source}"]:
            errors.append(f"working kept_{source} not restored/synced")

    for fill in fills:
        label = f"fill {fill.fill_id} ({fill.target_game})"
        if fill.attempted_moves != (
            fill.attempted_free
            + fill.attempted_unformed
            + fill.attempted_surplus
        ):
            errors.append(f"{label}: attempted source totals != attempted_moves")
        if fill.kept_moves != (
            fill.kept_free + fill.kept_unformed + fill.kept_surplus
        ):
            errors.append(f"{label}: kept source totals != kept_moves")
        if fill.successful:
            if not fill.target_reached_L:
                errors.append(f"{label}: successful fill did not reach L_j")
            if fill.kept_moves != fill.attempted_moves:
                errors.append(f"{label}: successful fill did not keep all moves")
            if fill.target_n_end - fill.target_n_start != fill.kept_moves:
                errors.append(
                    f"{label}: target roster delta != kept_moves"
                )
            if fill.committed_at_pass is None:
                errors.append(f"{label}: successful fill has no committed pass")
        else:
            if fill.target_reached_L:
                errors.append(f"{label}: failed fill reached L_j")
            if fill.kept_moves != 0:
                errors.append(f"{label}: failed fill kept moves")
            if fill.target_n_end != fill.target_n_start:
                errors.append(f"{label}: failed fill did not restore target")
            if fill.committed_at_pass is not None:
                errors.append(f"{label}: failed fill has a committed pass")

    # Per-game summaries must equal the sum of their fill rows.
    for gid, block in counters["games"].items():
        rows = [fill for fill in fills if fill.target_game == gid]
        expected = {
            "attempted_fills": len(rows),
            "successful_fills": sum(1 for f in rows if f.successful),
            "failed_fills": sum(1 for f in rows if not f.successful),
            "target_reached_L_count": sum(1 for f in rows if f.target_reached_L),
            "attempted_moves": sum(f.attempted_moves for f in rows),
            "kept_moves": sum(f.kept_moves for f in rows),
            "attempted_free": sum(f.attempted_free for f in rows),
            "attempted_unformed": sum(f.attempted_unformed for f in rows),
            "attempted_surplus": sum(f.attempted_surplus for f in rows),
            "kept_free": sum(f.kept_free for f in rows),
            "kept_unformed": sum(f.kept_unformed for f in rows),
            "kept_surplus": sum(f.kept_surplus for f in rows),
        }
        for key, value in expected.items():
            if block[key] != value:
                errors.append(
                    f"game {gid}: {key}={block[key]} != fill-row sum={value}"
                )

    # Debug move rows reconcile to their parent fill.
    moves_by_fill: dict[int, list[MoveRecord]] = {}
    for move in audit.moves:
        moves_by_fill.setdefault(move.fill_id, []).append(move)
    for fill in fills:
        rows = moves_by_fill.get(fill.fill_id, [])
        if len(rows) != fill.attempted_moves:
            errors.append(
                f"fill {fill.fill_id}: debug move rows={len(rows)} != "
                f"attempted_moves={fill.attempted_moves}"
            )
        for move in rows:
            if not move.attempted:
                errors.append(f"fill {fill.fill_id}: debug move not attempted")
            if move.kept != fill.successful:
                errors.append(
                    f"fill {fill.fill_id}: debug kept={move.kept} != "
                    f"successful={fill.successful}"
                )
            if not fill.successful and move.rollback_reason is None:
                errors.append(
                    f"fill {fill.fill_id}: rolled-back move has no reason"
                )
    return errors


def assert_reconciled(
    counters: Mapping[str, Any], audit: SourceAudit
) -> None:
    """Raise ``AssertionError`` with every reconciliation failure."""
    errors = reconciliation_errors(counters, audit)
    assert not errors, "source counter reconciliation failed:\n  - " + "\n  - ".join(
        errors
    )