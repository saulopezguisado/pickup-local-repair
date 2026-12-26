"""3-Dimensional Matching (3DM) -> Instance reduction (Req 17).

This module provides the many-one reduction used as *coded evidence* for the
NP-hardness of the minimum-viability matching problem (Req 17.1). Given a 3DM
instance ``(X, Y, Z, M)`` -- three pairwise-disjoint ground sets of equal size
``q`` and a set ``M`` of triples drawn from ``X x Y x Z`` -- :func:`reduce_3dm`
builds an engine :class:`~engine.model.Instance` whose primary-level decision
("do ``q`` Games form?") answers the 3DM decision question ("does ``M`` contain
a perfect matching?").

Construction (Req 17.1):

- **Players.** One Player per element of ``X union Y union Z`` -- exactly ``3q``
  Players. Each element becomes a Player whose id is the element's own string;
  the three ground sets are disjoint, so these ids are unique.
- **Games.** One Game per triple in ``M`` -- exactly ``|M|`` Games. Every Game
  has ``L_j = U_j = 3`` (a triple is viable iff all three of its elements join).
- **One shared interval.** All Games share a single time interval, so every pair
  of Games overlaps and the Instance has exactly ``|M|*(|M|-1)/2`` Overlapping
  pairs. Because overlapping Games cannot share a Player, each Player joins at
  most one Game -- the structural counterpart of "each element is matched by at
  most one triple".
- **Explicit eligibility.** The Instance is built with an explicitly supplied
  Eligible_Edge set of exactly ``3*|M|`` pairs: each Game is connected to exactly
  the three element-Players of its triple. Explicit edges bypass the geometry and
  temporal filters and carry ``c = 0`` (Req 4.7, Design Decision D), so the
  reduction does **not** rely on Haversine_Distance or Temporal_Compatibility --
  this is the scope caveat documented in ``COMPLEXITY.md`` (Req 17.3).
- **Decision.** The 3DM instance has a perfect matching iff the maximum
  Formed_Game count equals ``K = q`` (the primary level of the Static_Objective,
  Req 17.1 / Design Decision C).

Malformed 3DM input raises :class:`~engine.model.ValidationError` naming the
offending element or triple, and no Instance is returned (Req 17.6).

Coordinates and times attached to the synthetic Players and Games are arbitrary
but valid: they exist only to satisfy the model's validation. Because the edge
set is explicit, these values never affect eligibility.

Only the standard library and engine internals are used here (Req 1.2).
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Iterable, Sequence

from engine.model import Config, Game, Instance, Player, ValidationError

__all__ = ["reduce_3dm", "ReductionResult"]


# A single fixed, valid interval shared by every Game, and a player availability
# window that contains it. The exact values are irrelevant (explicit edges skip
# all geometry/temporal filters); they only have to pass model validation.
_GAME_START = datetime(2024, 1, 1, 18, 0, 0, tzinfo=timezone.utc)
_GAME_END = datetime(2024, 1, 1, 20, 0, 0, tzinfo=timezone.utc)
_PLAYER_START = datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
_PLAYER_END = datetime(2024, 1, 2, 0, 0, 0, tzinfo=timezone.utc)

# Arbitrary but valid coordinates (origin). Shared by every entity.
_LAT = 0.0
_LON = 0.0


class ReductionResult:
    """The Instance produced by :func:`reduce_3dm` plus its decision threshold.

    Attributes
    ----------
    instance:
        The reduced :class:`~engine.model.Instance` (``3q`` Players, ``|M|``
        Games sharing one interval, ``3|M|`` explicit edges, ``L = U = 3``).
    q:
        The 3DM ground-set size, i.e. the decision threshold ``K`` on the
        primary level of the Static_Objective. The 3DM instance has a perfect
        matching iff the maximum Formed_Game count equals ``q`` (Req 17.1).
    triples:
        The triples of ``M`` in the order their Games appear in
        ``instance.games``; ``triples[j]`` is the ``(x, y, z)`` roster of Game
        ``j``.
    """

    __slots__ = ("instance", "q", "triples")

    def __init__(
        self,
        instance: Instance,
        q: int,
        triples: tuple[tuple[str, str, str], ...],
    ) -> None:
        self.instance = instance
        self.q = q
        self.triples = triples

    # The decision threshold K is exactly q (Req 17.1); expose it under both
    # names so callers can read whichever reads more clearly.
    @property
    def k(self) -> int:
        """Decision threshold ``K = q`` for the primary objective level."""
        return self.q

    def __repr__(self) -> str:  # pragma: no cover - debugging aid only
        return (
            f"ReductionResult(q={self.q}, "
            f"players={len(self.instance.players)}, "
            f"games={len(self.instance.games)}, "
            f"edges={len(self.instance.explicit_edges or ())})"
        )


def _as_element_id(value: object) -> str:
    """Return the canonical string id for a 3DM ground-set element.

    3DM elements may be supplied as strings or other hashable scalars (e.g.
    ints); the Player id must be a non-empty string, so each element is rendered
    with ``str``. The caller is responsible for the disjointness / membership
    checks that make this mapping unambiguous.
    """
    return str(value)


def _triple_game_id(index: int, triple: tuple[str, str, str]) -> str:
    """Return a unique, deterministic Game id for the ``index``-th triple.

    The index guarantees uniqueness even if two triples render to the same text,
    and keeps Game ids distinct from element-Player ids (which never start with
    ``"m"``-prefixed index text of this form). The triple is embedded for
    readability in test output and the reduction CSV.
    """
    x, y, z = triple
    return f"m{index}:({x},{y},{z})"


def reduce_3dm(
    x_set: Iterable[object],
    y_set: Iterable[object],
    z_set: Iterable[object],
    triples: Iterable[Sequence[object]],
    config: Config,
) -> ReductionResult:
    """Reduce a 3DM instance ``(X, Y, Z, M)`` to an engine :class:`Instance`.

    Parameters
    ----------
    x_set, y_set, z_set:
        The three pairwise-disjoint ground sets, each of size ``q >= 1``.
    triples:
        The set ``M`` of triples ``(x, y, z)`` with ``x in X``, ``y in Y``,
        ``z in Z``. Must contain no duplicate triple.
    config:
        A validated :class:`~engine.model.Config`. Its geometry parameters are
        irrelevant to the reduction (explicit edges skip all filters) but a
        Config is required to build an Instance.

    Returns
    -------
    ReductionResult
        The reduced Instance together with the decision threshold ``K = q`` and
        the per-Game triples.

    Raises
    ------
    ValidationError
        If the 3DM instance is malformed (Req 17.6): ground sets of unequal size
        or ``q < 1``; an element appearing in more than one ground set; a triple
        of the wrong arity or whose component is not in the matching ground set;
        or a duplicate triple in ``M``. The error names the offending element or
        triple and no Instance is returned.
    """
    failures: list[tuple[str, str, str]] = []

    # --- Ground sets: canonicalize to ordered id lists, catch intra-set dupes.
    x_ids = [_as_element_id(v) for v in x_set]
    y_ids = [_as_element_id(v) for v in y_set]
    z_ids = [_as_element_id(v) for v in z_set]

    def _check_intra_dupes(ids: list[str], set_name: str) -> None:
        seen: set[str] = set()
        for e in ids:
            if e in seen:
                failures.append(
                    ("3DM", set_name, f"duplicate element {e!r} within {set_name}")
                )
            seen.add(e)

    _check_intra_dupes(x_ids, "X")
    _check_intra_dupes(y_ids, "Y")
    _check_intra_dupes(z_ids, "Z")

    x_members = set(x_ids)
    y_members = set(y_ids)
    z_members = set(z_ids)

    # --- Equal sizes and q >= 1 (Req 17.6: |X|, |Y|, |Z| not all equal; q < 1).
    q = len(x_ids)
    if not (len(x_ids) == len(y_ids) == len(z_ids)):
        failures.append(
            (
                "3DM",
                "ground_sets",
                "ground sets must have equal size |X| = |Y| = |Z| = q "
                f"(got |X|={len(x_ids)}, |Y|={len(y_ids)}, |Z|={len(z_ids)})",
            )
        )
    if q < 1:
        failures.append(("3DM", "q", "q must be >= 1 (ground sets are empty)"))

    # --- Disjointness: an element in more than one of X, Y, Z (Req 17.6).
    for e in sorted(x_members & y_members):
        failures.append(("3DM", e, f"element {e!r} appears in both X and Y"))
    for e in sorted(x_members & z_members):
        failures.append(("3DM", e, f"element {e!r} appears in both X and Z"))
    for e in sorted(y_members & z_members):
        failures.append(("3DM", e, f"element {e!r} appears in both Y and Z"))

    # --- Triples: arity, membership, duplicates (Req 17.6).
    triple_list: list[tuple[str, str, str]] = []
    seen_triples: set[tuple[str, str, str]] = set()
    for raw in triples:
        raw_seq = tuple(raw)
        if len(raw_seq) != 3:
            failures.append(
                ("3DM", str(tuple(str(c) for c in raw_seq)),
                 "triple must have exactly three components (x, y, z)")
            )
            continue
        tx, ty, tz = (_as_element_id(c) for c in raw_seq)
        triple = (tx, ty, tz)
        label = f"({tx},{ty},{tz})"
        if tx not in x_members:
            failures.append(("3DM", label, f"triple component x={tx!r} is not in X"))
        if ty not in y_members:
            failures.append(("3DM", label, f"triple component y={ty!r} is not in Y"))
        if tz not in z_members:
            failures.append(("3DM", label, f"triple component z={tz!r} is not in Z"))
        if triple in seen_triples:
            failures.append(("3DM", label, "duplicate triple in M"))
        seen_triples.add(triple)
        triple_list.append(triple)

    if failures:
        raise ValidationError(failures)

    # ------------------------------------------------------------------
    # Build the Instance. From here the 3DM instance is known well-formed.
    # ------------------------------------------------------------------
    # Players: one per element of X union Y union Z (exactly 3q). The ground
    # sets are disjoint, so these ids are unique.
    element_ids = list(x_ids) + list(y_ids) + list(z_ids)
    players = tuple(
        Player(
            id=eid,
            lat=_LAT,
            lon=_LON,
            avail_start=_PLAYER_START,
            avail_end=_PLAYER_END,
        )
        for eid in element_ids
    )

    # Games: one per triple (exactly |M|), all sharing one interval, L = U = 3.
    game_ids: list[str] = []
    games_list: list[Game] = []
    explicit_edges: list[tuple[str, str]] = []
    for j, triple in enumerate(triple_list):
        gid = _triple_game_id(j, triple)
        game_ids.append(gid)
        games_list.append(
            Game(
                id=gid,
                lat=_LAT,
                lon=_LON,
                start=_GAME_START,
                end=_GAME_END,
                min_players=3,
                max_players=3,
            )
        )
        # 3 explicit edges per Game, to exactly the three element-Players.
        for element in triple:
            explicit_edges.append((element, gid))

    games = tuple(games_list)

    instance = Instance(
        players=players,
        games=games,
        config=config,
        metadata={
            "source": "3dm_reduction",
            "q": q,
            "m": len(triple_list),
            # The decision threshold on the primary objective level (Req 17.1).
            "decision_K": q,
            "decision_level": "primary",
        },
        explicit_edges=frozenset(explicit_edges),
    )

    return ReductionResult(instance=instance, q=q, triples=tuple(triple_list))
