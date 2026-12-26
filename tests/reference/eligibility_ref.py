"""Brute-force reference builders for the Eligibility_Graph (Req 4.2, 4.5).

Test-only. This module is a *genuine cross-check* for the vectorized
``engine.eligibility.build_graph`` and ``engine.eligibility.overlapping_pairs``:
it recomputes the same objects with obviously-correct plain-Python loops rather
than NumPy broadcasting.

- :func:`build_graph_reference` -- a simple double loop over all ``|P| x |G|``
  pairs. It uses the **same** scalar cost functions as the engine
  (:func:`engine.cost.haversine_mi`, :func:`engine.cost.temporal_compat` on
  Engine_Time via :func:`engine.timeutil.to_engine_time`,
  :func:`engine.cost.edge_cost`) so that only the *graph assembly* differs, not
  the arithmetic. A pair is eligible iff ``(d <= r) & (t >= tau)`` inclusively
  (geometry case, Req 4.1/4.2). For an explicit edge set it mirrors the engine:
  it uses exactly the supplied pairs, sets ``c = 0``, and still computes ``d``
  and ``t`` for reporting (Req 4.7). The returned object is the engine's own
  :class:`engine.eligibility.EligibilityGraph`, with edges sorted by
  ``(player_id, game_id)`` and the same ``int32``/``float64`` dtypes, so a
  property test can compare edge sets and per-edge ``d``/``t``/``c`` directly.

- :func:`overlapping_pairs_reference` -- an ``O(|G|^2)`` double loop computing
  the Overlapping_Games pairs directly as
  ``max(s_j, s_k) < min(e_j, e_k)`` (endpoint touch excluded), returning the
  same frozenset-of-frozenset form as ``engine.eligibility.overlapping_pairs``
  (Req 4.5).

**This module MUST NEVER be imported by** ``engine/`` **-- it is a test helper.**
It MAY import from ``engine`` (public names and submodules) because it is a test
helper, not engine code.
"""

from __future__ import annotations

import numpy as np

from engine.cost import edge_cost, haversine_mi, temporal_compat
from engine.eligibility import EligibilityGraph
from engine.model import Instance
from engine.timeutil import to_engine_time

__all__ = ["build_graph_reference", "overlapping_pairs_reference"]


def overlapping_pairs_reference(games) -> frozenset:
    """Brute-force O(|G|^2) Overlapping_Games pairs (Req 4.5).

    A plain double loop over every unordered pair of distinct Games ``{j, k}``.
    They overlap iff ``max(s_j, s_k) < min(e_j, e_k)``; Games that only touch at
    an endpoint (``e_j == s_k``) do not overlap. Each pair appears once, as a
    ``frozenset{game_id, game_id}``.
    """
    games = tuple(games)
    # Engine_Time (integer seconds) for every game interval, computed with the
    # engine's own converter so the comparison is exact.
    starts = [to_engine_time(g.start, g.id, "start") for g in games]
    ends = [to_engine_time(g.end, g.id, "end") for g in games]

    pairs: set = set()
    for j in range(len(games)):
        for k in range(j + 1, len(games)):
            if max(starts[j], starts[k]) < min(ends[j], ends[k]):
                pairs.add(frozenset((games[j].id, games[k].id)))
    return frozenset(pairs)


def _ref_time(entity, start_field: str, end_field: str) -> tuple[int, int]:
    """Return the (start, end) Engine_Time pair for one entity."""
    start = to_engine_time(getattr(entity, start_field), entity.id, start_field)
    end = to_engine_time(getattr(entity, end_field), entity.id, end_field)
    return start, end


def build_graph_reference(inst: Instance) -> EligibilityGraph:
    """Brute-force Eligibility_Graph via a double Python loop (Req 4.1, 4.2, 4.7).

    Iterates over all ``|P| x |G|`` pairs using the scalar cost functions. In
    the geometry case a pair is included iff ``d <= r`` and ``t >= tau`` (both
    inclusive) and carries ``c = edge_cost(d, t, r, alpha)``. In the explicit
    case the supplied pairs are used verbatim with ``c = 0``, while ``d`` and
    ``t`` are still computed for reporting. The result is sorted by
    ``(player_id, game_id)`` and uses the same dtypes as
    :func:`engine.eligibility.build_graph`, so the two graphs compare directly.
    """
    if not isinstance(inst, Instance):
        raise TypeError(f"expected an Instance, got {type(inst).__name__}")

    players = inst.players
    games = inst.games
    cfg = inst.config

    # Sorted-ascending id spaces and the id -> sorted-index maps, matching the
    # engine's index convention (edges indexed into sorted id tuples).
    player_ids = tuple(sorted(p.id for p in players))
    game_ids = tuple(sorted(g.id for g in games))
    p_index = {pid: k for k, pid in enumerate(player_ids)}
    g_index = {gid: k for k, gid in enumerate(game_ids)}

    explicit = inst.explicit_edges is not None

    # Per-entity Engine_Time windows / intervals, keyed by id.
    p_window = {p.id: _ref_time(p, "avail_start", "avail_end") for p in players}
    g_interval = {g.id: _ref_time(g, "start", "end") for g in games}
    player_by_id = {p.id: p for p in players}
    game_by_id = {g.id: g for g in games}

    # Each eligible edge collected as (pi, gj, d, t, c); sorted at the end.
    rows: list[tuple[int, int, float, float, float]] = []

    if explicit:
        # Mirror engine behavior: use the supplied pairs, c = 0, still compute
        # d and t for reporting (Req 4.7).
        for pid, gid in inst.explicit_edges:
            p = player_by_id[pid]
            g = game_by_id[gid]
            d = haversine_mi(p.lat, p.lon, g.lat, g.lon)
            a, b = p_window[pid]
            s, e = g_interval[gid]
            t = temporal_compat(a, b, s, e)
            rows.append((p_index[pid], g_index[gid], d, t, 0.0))
    else:
        r = float(cfg.radius_mi)
        tau = float(cfg.tau)
        alpha = float(cfg.alpha)
        # Obviously-correct double loop over all |P| x |G| pairs (Req 4.2).
        for p in players:
            a, b = p_window[p.id]
            for g in games:
                d = haversine_mi(p.lat, p.lon, g.lat, g.lon)
                s, e = g_interval[g.id]
                t = temporal_compat(a, b, s, e)
                # Inclusive eligibility test (Req 4.1).
                if (d <= r) and (t >= tau):
                    c = edge_cost(d, t, r, alpha)
                    rows.append((p_index[p.id], g_index[g.id], d, t, c))

    overlap = overlapping_pairs_reference(games)

    if not rows:
        return EligibilityGraph(
            player_ids=player_ids,
            game_ids=game_ids,
            pi=np.empty(0, dtype=np.int32),
            gj=np.empty(0, dtype=np.int32),
            d=np.empty(0, dtype=np.float64),
            t=np.empty(0, dtype=np.float64),
            c=np.empty(0, dtype=np.float64),
            overlap_pairs=overlap,
            explicit=explicit,
        )

    # Sort by (player_id, game_id); since pi/gj are indices into the sorted id
    # tuples, (pi, gj) order equals (player_id, game_id) order (Req 4.1).
    rows.sort(key=lambda row: (row[0], row[1]))

    pi = np.fromiter((row[0] for row in rows), dtype=np.int32, count=len(rows))
    gj = np.fromiter((row[1] for row in rows), dtype=np.int32, count=len(rows))
    d_arr = np.fromiter((row[2] for row in rows), dtype=np.float64, count=len(rows))
    t_arr = np.fromiter((row[3] for row in rows), dtype=np.float64, count=len(rows))
    c_arr = np.fromiter((row[4] for row in rows), dtype=np.float64, count=len(rows))

    return EligibilityGraph(
        player_ids=player_ids,
        game_ids=game_ids,
        pi=pi,
        gj=gj,
        d=d_arr,
        t=t_arr,
        c=c_arr,
        overlap_pairs=overlap,
        explicit=explicit,
    )
