"""Bipartite eligibility graph for the PitchUp engine (Req 4).

Builds the Eligibility_Graph B = (P union G, E) that links the model to standard
matching problems and lets |E| be reported for scalability (P19, P20).

Public surface (design.md, "Eligibility graph"):

- :class:`EligibilityGraph` -- a frozen dataclass holding the index spaces
  (``player_ids``, ``game_ids`` tuples), the edge-endpoint arrays (``pi``,
  ``gj``: int32, sorted by ``(player_id, game_id)``), the per-edge geometry
  (``d``, ``t``, ``c``: float64), the set of Overlapping_Games pairs
  (``overlap_pairs``), and the ``explicit`` flag. Methods ``edges_of_player``,
  ``edges_of_game``, and ``lookup`` index into the edge arrays.
- :func:`build_graph` -- vectorized builder over the full |P| x |G| distance and
  temporal matrices, masked by the inclusive ``(d <= r) & (t >= tau)`` filter
  (Req 4.1), with per-player-block chunking for large sizes (same results). With
  an explicit edge set the filters are skipped, ``c = 0`` per edge, and ``d``/
  ``t`` are still computed for reporting (Req 4.7).
- :func:`overlapping_pairs` -- the Overlapping_Games pairs via a sort-by-start
  sweep (Req 4.5).

Index convention: ``player_ids`` and ``game_ids`` are the Instance identifiers
in **sorted ascending** order. Edge endpoints ``pi``/``gj`` are indices into
those sorted spaces. Because index order equals id order, sorting the edges by
``(pi, gj)`` is exactly sorting by ``(player_id, game_id)`` (Req 4.1), and each
player's edges form a contiguous block -- so ``edges_of_player`` returns a
slice.

Unknown ids or duplicate pairs in an explicit edge set raise
:class:`engine.model.ValidationError` before any Method runs; ``Instance``
already enforces this (Req 4.8), and :func:`build_graph` re-checks defensively.
An Instance with zero Players or zero Games yields ``|E| = 0`` without error
(Req 4.9).

Only the standard library, NumPy, and engine internals are used here (Req 1.2).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from engine.cost import edge_cost, haversine_mi_np, temporal_compat
from engine.model import Instance, ValidationError
from engine.timeutil import to_engine_time

__all__ = ["EligibilityGraph", "build_graph", "overlapping_pairs"]

# Chunk the |P| x |G| matrices by player block when the dense matrix would be
# large. 2**22 cells (~ 4.2M doubles ~ 32 MB per matrix) keeps peak memory
# bounded while producing bit-identical results to the unchunked path.
_MAX_MATRIX_CELLS = 1 << 22


@dataclass(frozen=True)
class EligibilityGraph:
    """The bipartite Eligibility_Graph for one Instance.

    ``player_ids`` and ``game_ids`` are the sorted-ascending identifier spaces.
    ``pi`` and ``gj`` are ``int32`` arrays of equal length |E| holding, for each
    edge, the player index and game index into those spaces; they are sorted by
    ``(pi, gj)`` which equals ``(player_id, game_id)`` order. ``d``, ``t``, and
    ``c`` are ``float64`` arrays of length |E| carrying the per-edge
    Haversine_Distance (miles), Temporal_Compatibility, and Edge_Cost (Req 4.1).
    ``overlap_pairs`` holds each Overlapping_Games pair once as a
    ``frozenset{game_id, game_id}`` (Req 4.5). ``explicit`` records whether the
    edge set was supplied explicitly (Req 4.7).
    """

    player_ids: tuple[str, ...]
    game_ids: tuple[str, ...]
    pi: np.ndarray
    gj: np.ndarray
    d: np.ndarray
    t: np.ndarray
    c: np.ndarray
    overlap_pairs: frozenset
    explicit: bool

    def edges_of_player(self, i: int) -> slice:
        """Return a ``slice`` over the edge arrays for player index ``i``.

        Edges are sorted by ``(player_id, game_id)``, so a single player's edges
        are contiguous and can be addressed by a slice. ``i`` indexes into
        ``player_ids``. An out-of-range index yields an empty slice.
        """
        start = int(np.searchsorted(self.pi, i, side="left"))
        stop = int(np.searchsorted(self.pi, i, side="right"))
        return slice(start, stop)

    def edges_of_game(self, j: int) -> np.ndarray:
        """Return the edge indices incident to game index ``j`` (Req 4.1).

        ``j`` indexes into ``game_ids``. The returned ``int64`` array is sorted
        ascending (hence by ``player_id`` for a fixed game). An out-of-range
        index yields an empty array.
        """
        return np.nonzero(self.gj == j)[0]

    def lookup(self, pid: str, gid: str) -> Optional[int]:
        """Return the edge index for pair ``(pid, gid)`` or ``None``.

        Resolves the identifiers to indices, then binary-searches the sorted
        ``(pi, gj)`` ordering within the player's contiguous block. Returns
        ``None`` when either id is unknown or the pair is not an Eligible_Edge.
        """
        i = _index_of(self.player_ids, pid)
        j = _index_of(self.game_ids, gid)
        if i is None or j is None:
            return None
        block = self.edges_of_player(i)
        if block.start == block.stop:
            return None
        local = np.searchsorted(self.gj[block], j, side="left")
        idx = block.start + int(local)
        if idx < block.stop and int(self.gj[idx]) == j:
            return idx
        return None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _index_of(ids: tuple[str, ...], value: str) -> Optional[int]:
    """Return the index of ``value`` in the sorted tuple ``ids`` or ``None``."""
    pos = np.searchsorted(np.asarray(ids, dtype=object), value, side="left")
    pos = int(pos)
    if pos < len(ids) and ids[pos] == value:
        return pos
    return None


def _engine_times(entities, start_field: str, end_field: str):
    """Return two int64 arrays of Engine_Time starts and ends for ``entities``.

    Times come from the already-validated aware UTC datetimes on the entities,
    reusing :func:`engine.timeutil.to_engine_time` so the integer-seconds
    representation matches the rest of the Engine (Req 1.9).
    """
    starts = np.empty(len(entities), dtype=np.int64)
    ends = np.empty(len(entities), dtype=np.int64)
    for k, ent in enumerate(entities):
        starts[k] = to_engine_time(getattr(ent, start_field), ent.id, start_field)
        ends[k] = to_engine_time(getattr(ent, end_field), ent.id, end_field)
    return starts, ends


def _temporal_matrix(
    a: np.ndarray, b: np.ndarray, s: np.ndarray, e: np.ndarray, norm: str = "game"
) -> np.ndarray:
    """Vectorized Temporal_Compatibility over all player x game pairs.

    ``a``/``b`` are player window bounds (shape ``(nP, 1)``); ``s``/``e`` are
    game interval bounds (shape ``(1, nG)``). Implements the same definition as
    :func:`engine.cost.temporal_compat`::

        T = max(0, (min(b, e) - max(a, s)) / (e - s))

    With ``norm="player"`` (decision D22) the denominator is ``b - a`` (shape
    ``(nP, 1)``) instead of ``e - s``. T = 0 when the intervals do not overlap or
    only touch at an endpoint; values are clamped to a maximum of 1 to match the
    scalar contract (Req 3.4). All arithmetic is on integer Engine_Time, so the
    sweep is exact.
    """
    overlap = np.minimum(b, e) - np.maximum(a, s)
    if norm == "game":
        duration = (e - s).astype(np.float64)  # (1, nG), strictly positive
    else:
        duration = (b - a).astype(np.float64)  # (nP, 1), strictly positive
    t = np.where(overlap > 0, overlap.astype(np.float64) / duration, 0.0)
    return np.minimum(t, 1.0)


def _sorted_ids_and_index(entities) -> tuple[tuple[str, ...], dict[str, int]]:
    """Return the sorted id tuple and an id -> sorted-index map for ``entities``."""
    ids = tuple(sorted(ent.id for ent in entities))
    index = {pid: k for k, pid in enumerate(ids)}
    return ids, index


# ---------------------------------------------------------------------------
# Overlapping games
# ---------------------------------------------------------------------------
def overlapping_pairs(games) -> frozenset:
    """Return the set of Overlapping_Games pairs (Req 4.5).

    Two distinct Games ``j, k`` overlap iff ``max(s_j, s_k) < min(e_j, e_k)``;
    Games that only touch at an endpoint (``e_j = s_k``) do **not** overlap. Each
    unordered pair is returned exactly once as ``frozenset{game_id, game_id}``.

    Uses a sort-by-start sweep: scanning games in start order, an active set
    holds games whose end is still after the current game's start, and every
    active game that strictly overlaps forms a pair.
    """
    games = tuple(games)
    if len(games) < 2:
        return frozenset()

    starts, ends = _engine_times(games, "start", "end")
    order = sorted(range(len(games)), key=lambda k: (int(starts[k]), games[k].id))

    pairs: set = set()
    # active holds indices (into games) of still-open intervals, i.e. intervals
    # whose end is strictly after the current game's start.
    active: list[int] = []
    for idx in order:
        s_cur = int(starts[idx])
        # Drop intervals that have ended at or before the current start; a
        # touching endpoint (e == s_cur) does not overlap, so use <=.
        active = [k for k in active if int(ends[k]) > s_cur]
        for k in active:
            # k opened no later than idx (start order); they overlap iff k's end
            # is strictly after idx's start, which the active filter guarantees.
            if int(ends[k]) > s_cur:
                pairs.add(frozenset((games[k].id, games[idx].id)))
        active.append(idx)

    return frozenset(pairs)


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------
def _empty_graph(
    player_ids: tuple[str, ...],
    game_ids: tuple[str, ...],
    games,
    explicit: bool,
) -> EligibilityGraph:
    """Build an |E| = 0 graph (Req 4.9), still reporting overlapping pairs."""
    return EligibilityGraph(
        player_ids=player_ids,
        game_ids=game_ids,
        pi=np.empty(0, dtype=np.int32),
        gj=np.empty(0, dtype=np.int32),
        d=np.empty(0, dtype=np.float64),
        t=np.empty(0, dtype=np.float64),
        c=np.empty(0, dtype=np.float64),
        overlap_pairs=overlapping_pairs(games),
        explicit=explicit,
    )


def _assemble(
    player_ids: tuple[str, ...],
    game_ids: tuple[str, ...],
    games,
    pi: np.ndarray,
    gj: np.ndarray,
    d: np.ndarray,
    t: np.ndarray,
    c: np.ndarray,
    explicit: bool,
) -> EligibilityGraph:
    """Sort edges by ``(player_id, game_id)`` and build the graph object.

    Because ``player_ids``/``game_ids`` are sorted and ``pi``/``gj`` are indices
    into those spaces, lexsort on ``(pi, gj)`` yields ``(player_id, game_id)``
    order (Req 4.1).
    """
    if pi.size == 0:
        return _empty_graph(player_ids, game_ids, games, explicit)
    order = np.lexsort((gj, pi))  # primary key pi, secondary gj
    return EligibilityGraph(
        player_ids=player_ids,
        game_ids=game_ids,
        pi=pi[order].astype(np.int32, copy=False),
        gj=gj[order].astype(np.int32, copy=False),
        d=d[order].astype(np.float64, copy=False),
        t=t[order].astype(np.float64, copy=False),
        c=c[order].astype(np.float64, copy=False),
        overlap_pairs=overlapping_pairs(games),
        explicit=explicit,
    )


def _build_explicit(inst: Instance) -> EligibilityGraph:
    """Build the graph from an explicitly supplied edge set (Req 4.7).

    The ``(d <= r) & (t >= tau)`` filters are skipped and ``c = 0`` for every
    supplied pair; ``d`` and ``t`` are still computed from the Instance
    coordinates and times for reporting. Unknown ids or duplicate pairs raise
    before any edges are built (Req 4.8); ``Instance`` already validates these,
    and this is a defensive re-check.
    """
    players = inst.players
    games = inst.games
    player_ids, p_index = _sorted_ids_and_index(players)
    game_ids, g_index = _sorted_ids_and_index(games)

    # Defensive validation (Req 4.8): Instance already checks this, but
    # build_graph must be safe on its own.
    failures: list[tuple[str, str, str]] = []
    seen: set = set()
    for pair in inst.explicit_edges:
        pid, gid = pair
        if pid not in p_index:
            failures.append(("explicit_edges", f"({pid}, {gid})", f"unknown Player id {pid!r}"))
        if gid not in g_index:
            failures.append(("explicit_edges", f"({pid}, {gid})", f"unknown Game id {gid!r}"))
        if pair in seen:
            failures.append(("explicit_edges", f"({pid}, {gid})", "duplicate explicit edge pair"))
        seen.add(pair)
    if failures:
        raise ValidationError(failures)

    if not inst.explicit_edges:
        return _empty_graph(player_ids, game_ids, games, explicit=True)

    # Per-entity lookups by id for the reporting-only d and T.
    player_by_id = {p.id: p for p in players}
    p_start, p_end = _engine_times(players, "avail_start", "avail_end")
    g_start, g_end = _engine_times(games, "start", "end")
    p_time_by_id = {p.id: k for k, p in enumerate(players)}
    g_time_by_id = {g.id: k for k, g in enumerate(games)}
    game_by_id = {g.id: g for g in games}

    m = len(inst.explicit_edges)
    pi = np.empty(m, dtype=np.int32)
    gj = np.empty(m, dtype=np.int32)
    d = np.empty(m, dtype=np.float64)
    t = np.empty(m, dtype=np.float64)
    c = np.zeros(m, dtype=np.float64)  # c = 0 for every Explicit_Edge (Req 4.7)

    for k, (pid, gid) in enumerate(inst.explicit_edges):
        pi[k] = p_index[pid]
        gj[k] = g_index[gid]
        p = player_by_id[pid]
        g = game_by_id[gid]
        d[k] = float(haversine_mi_np(p.lat, p.lon, g.lat, g.lon))
        pti = p_time_by_id[pid]
        gti = g_time_by_id[gid]
        t[k] = temporal_compat(
            int(p_start[pti]),
            int(p_end[pti]),
            int(g_start[gti]),
            int(g_end[gti]),
            norm=inst.config.overlap_norm,
        )

    return _assemble(player_ids, game_ids, games, pi, gj, d, t, c, explicit=True)


def _build_geometry(inst: Instance) -> EligibilityGraph:
    """Build the geometry-based graph by masking the dense |P| x |G| matrices.

    Computes the full distance and temporal matrices with NumPy broadcasting,
    masks ``(d <= r) & (t >= tau)`` inclusively (Req 4.1), and extracts the
    surviving pairs. When the dense matrix would exceed the cell budget, players
    are processed in blocks (same results, bounded memory).
    """
    players = inst.players
    games = inst.games
    cfg = inst.config
    r = float(cfg.radius_mi)
    tau = float(cfg.tau)
    alpha = float(cfg.alpha)
    overlap_norm = cfg.overlap_norm

    player_ids, p_index = _sorted_ids_and_index(players)
    game_ids, g_index = _sorted_ids_and_index(games)

    n_p = len(players)
    n_g = len(games)

    # Coordinates and times in Instance order; map Instance order -> sorted idx.
    p_lat = np.fromiter((p.lat for p in players), dtype=np.float64, count=n_p)
    p_lon = np.fromiter((p.lon for p in players), dtype=np.float64, count=n_p)
    g_lat = np.fromiter((g.lat for g in games), dtype=np.float64, count=n_g)
    g_lon = np.fromiter((g.lon for g in games), dtype=np.float64, count=n_g)

    p_start, p_end = _engine_times(players, "avail_start", "avail_end")
    g_start, g_end = _engine_times(games, "start", "end")

    p_sorted_idx = np.fromiter(
        (p_index[p.id] for p in players), dtype=np.int32, count=n_p
    )
    g_sorted_idx = np.fromiter(
        (g_index[g.id] for g in games), dtype=np.int32, count=n_g
    )

    # Game-side broadcast rows, shared across player blocks.
    g_lat_row = g_lat[np.newaxis, :]
    g_lon_row = g_lon[np.newaxis, :]
    s_row = g_start[np.newaxis, :]
    e_row = g_end[np.newaxis, :]
    g_sorted_row = g_sorted_idx[np.newaxis, :]

    # Choose a player block size so the dense block stays within the cell budget.
    rows_per_block = max(1, _MAX_MATRIX_CELLS // max(1, n_g))

    pi_parts: list[np.ndarray] = []
    gj_parts: list[np.ndarray] = []
    d_parts: list[np.ndarray] = []
    t_parts: list[np.ndarray] = []
    c_parts: list[np.ndarray] = []

    for lo in range(0, n_p, rows_per_block):
        hi = min(lo + rows_per_block, n_p)
        p_lat_col = p_lat[lo:hi][:, np.newaxis]
        p_lon_col = p_lon[lo:hi][:, np.newaxis]
        a_col = p_start[lo:hi][:, np.newaxis]
        b_col = p_end[lo:hi][:, np.newaxis]
        p_sorted_col = p_sorted_idx[lo:hi][:, np.newaxis]

        d_block = haversine_mi_np(p_lat_col, p_lon_col, g_lat_row, g_lon_row)
        t_block = _temporal_matrix(a_col, b_col, s_row, e_row, norm=overlap_norm)

        # Inclusive mask (Req 4.1).
        mask = (d_block <= r) & (t_block >= tau)
        rows, cols = np.nonzero(mask)
        if rows.size == 0:
            continue

        d_sel = d_block[rows, cols]
        t_sel = t_block[rows, cols]
        # Edge cost is vectorized here; inside the mask d <= r and t in [0, 1]
        # so c in [0, 1] (Req 3.5). alpha=1 -> d/r, alpha=0 -> 1 - t.
        c_sel = alpha * (d_sel / r) + (1.0 - alpha) * (1.0 - t_sel)

        # Map block-local rows/cols to sorted player/game indices.
        pi_parts.append(np.broadcast_to(p_sorted_col, mask.shape)[rows, cols])
        gj_parts.append(np.broadcast_to(g_sorted_row, mask.shape)[rows, cols])
        d_parts.append(d_sel)
        t_parts.append(t_sel)
        c_parts.append(c_sel)

    if not pi_parts:
        return _empty_graph(player_ids, game_ids, games, explicit=False)

    pi = np.concatenate(pi_parts).astype(np.int32, copy=False)
    gj = np.concatenate(gj_parts).astype(np.int32, copy=False)
    d = np.concatenate(d_parts)
    t = np.concatenate(t_parts)
    c = np.concatenate(c_parts)

    return _assemble(player_ids, game_ids, games, pi, gj, d, t, c, explicit=False)


def build_graph(inst: Instance) -> EligibilityGraph:
    """Build the Eligibility_Graph for ``inst`` (Req 4.1, 4.5, 4.7, 4.8, 4.9).

    When ``inst.explicit_edges`` is ``None`` the graph is geometry based: exactly
    the pairs with ``d <= r`` and ``t >= tau`` (both inclusive), each carrying
    its ``d``, ``t``, and ``c`` (Req 4.1). When an explicit edge set is supplied
    the filters are skipped, ``c = 0`` per edge, and ``d``/``t`` are still
    computed for reporting (Req 4.7). Edges are sorted by ``(player_id,
    game_id)``. Zero Players or zero Games yields ``|E| = 0`` without error
    (Req 4.9). Unknown ids or duplicate explicit pairs raise before any Method
    runs (Req 4.8).
    """
    if not isinstance(inst, Instance):
        raise ValidationError(
            [("Instance", "inst", f"expected an Instance, got {type(inst).__name__}")]
        )

    # Zero players or zero games -> empty edge set (Req 4.9). Still report
    # overlapping pairs and the correct id spaces / explicit flag.
    if len(inst.players) == 0 or len(inst.games) == 0:
        player_ids, _ = _sorted_ids_and_index(inst.players)
        game_ids, _ = _sorted_ids_and_index(inst.games)
        return _empty_graph(
            player_ids,
            game_ids,
            inst.games,
            explicit=inst.explicit_edges is not None,
        )

    if inst.explicit_edges is not None:
        return _build_explicit(inst)
    return _build_geometry(inst)
