"""Stage 1 unit tests for the Eligibility_Graph (Req 3.5, 4.5, 4.7, 4.8, 4.9).

These are example/edge-case tests that complement the eligibility property
tests (``test_prop_eligibility_ref.py``, ``test_prop_eligibility_monotone.py``)
and the explicit/geometry-part cost property (``test_prop_edge_cost.py``). They
are *not* optional: the Req 19.7 coverage check (task 21.1) needs each listed
acceptance criterion exercised by at least one test, so every test carries
``@pytest.mark.criteria(...)``.

They assert against the public contract of :mod:`engine.eligibility` and
:class:`engine.model.Instance`:

* An explicitly supplied edge set is used *exactly*: ``build_graph`` yields the
  supplied pairs and only those, ``c = 0`` for every explicit edge (the
  explicit-edge part of Property 7 / Req 3.5), ``graph.explicit`` is ``True``,
  and the geometry filters are skipped -- proven with an explicit edge that is
  not geometry-eligible (far away and no temporal overlap) (Req 4.7).
* Unknown ids and duplicate pairs in an explicit edge set raise a
  ``ValidationError`` naming the offending identifier pair, before any Method or
  graph build (Req 4.8). ``Instance`` construction itself enforces this.
* Zero Players or zero Games each give ``|E| = 0`` without error (Req 4.9).
* Overlapping_Games: games touching at an endpoint do not overlap; genuinely
  overlapping games do; each overlapping pair is listed exactly once (Req 4.5).

Edge pairs are reconstructed from the graph via
``g.player_ids[int(pi)]`` / ``g.game_ids[int(gj)]`` so the comparison is in
identifier space, independent of the internal sorted-index layout.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from engine.eligibility import build_graph, overlapping_pairs
from engine.model import Config, Game, Instance, Player, ValidationError

# --------------------------------------------------------------------------- #
# Shared fixtures / helpers
# --------------------------------------------------------------------------- #

UTC = timezone.utc

# A valid aware availability / interval window used wherever a time field is not
# the thing under test.
_T0 = datetime(2024, 6, 1, 18, 0, 0, tzinfo=UTC)
_T1 = datetime(2024, 6, 1, 20, 0, 0, tzinfo=UTC)


def _player(pid="p1", lat=40.0, lon=-80.0, start=_T0, end=_T1):
    """Construct a valid Player."""
    return Player(id=pid, lat=lat, lon=lon, avail_start=start, avail_end=end)


def _game(gid="g1", lat=40.0, lon=-80.0, start=_T0, end=_T1, lo=7, hi=11):
    """Construct a valid Game."""
    return Game(
        id=gid, lat=lat, lon=lon, start=start, end=end, min_players=lo, max_players=hi
    )


def _config(**overrides):
    """Construct a valid Config, overriding only the named fields."""
    kwargs = dict(
        radius_mi=10.0,
        tau=0.5,
        alpha=0.5,
        beta=1.0,
        gamma=0.0,
        seed=0,
    )
    kwargs.update(overrides)
    return Config(**kwargs)


def _edge_pairs(graph) -> set[tuple[str, str]]:
    """Reconstruct the graph's edge set in (player_id, game_id) identifier space.

    Rebuilds each edge from the index arrays via
    ``player_ids[int(pi)]`` / ``game_ids[int(gj)]`` (as the task specifies), so
    the assertion is independent of the internal sorted-index layout.
    """
    return {
        (graph.player_ids[int(pi)], graph.game_ids[int(gj)])
        for pi, gj in zip(graph.pi, graph.gj)
    }


def _fields(exc) -> set[tuple[str, str]]:
    """Return the ``(entity, field)`` pairs named by a ValidationError."""
    return {(entity, field) for entity, field, _ in exc.value.failures}


# --------------------------------------------------------------------------- #
# Req 4.7 / Req 3.5 — explicit edge set used exactly, c = 0, filters skipped
# --------------------------------------------------------------------------- #


@pytest.mark.criteria("4.7", "3.5")
def test_explicit_edge_set_used_exactly():
    """``build_graph`` uses exactly the supplied pairs and marks the graph.

    One explicit edge is deliberately *not* geometry-eligible (the player is far
    outside the radius and shares no time with the game), proving the
    ``d <= r`` / ``t >= tau`` filters are skipped (Req 4.7). ``graph.explicit``
    is ``True`` and the edge set equals the supplied set exactly.
    """
    # p1 is co-located and time-compatible with both games (would be eligible).
    p1 = _player("p1", lat=40.0, lon=-80.0, start=_T0, end=_T1)
    # p2 is on the far side of the planet with a disjoint availability window,
    # so (p2, g1) could never be a Geometry_Based_Edge.
    far_start = datetime(2024, 1, 1, 0, 0, 0, tzinfo=UTC)
    far_end = datetime(2024, 1, 1, 1, 0, 0, tzinfo=UTC)
    p2 = _player("p2", lat=-40.0, lon=100.0, start=far_start, end=far_end)

    g1 = _game("g1")
    g2 = _game("g2")

    # Supply a specific subset of pairs, including the non-geometry-eligible one
    # (p2, g1). Note (p1, g2) is intentionally omitted even though it would be
    # geometry-eligible, so "exactly the supplied set" is a real constraint.
    supplied = {("p1", "g1"), ("p2", "g1"), ("p1", "g2")}
    inst = Instance(
        players=(p1, p2),
        games=(g1, g2),
        config=_config(radius_mi=1.0),  # tiny radius: geometry would reject p2
        explicit_edges=frozenset(supplied),
    )

    graph = build_graph(inst)

    assert graph.explicit is True
    assert _edge_pairs(graph) == supplied
    # Sanity: the non-geometry-eligible pair really is present.
    assert ("p2", "g1") in _edge_pairs(graph)


@pytest.mark.criteria("3.5", "4.7")
def test_explicit_edge_cost_is_zero_for_every_edge():
    """Every Explicit_Edge has Edge_Cost 0 (explicit part of Property 7 / Req 3.5)."""
    p1 = _player("p1")
    p2 = _player("p2", lat=10.0, lon=10.0)
    g1 = _game("g1")

    supplied = {("p1", "g1"), ("p2", "g1")}
    inst = Instance(
        players=(p1, p2),
        games=(g1,),
        config=_config(),
        explicit_edges=frozenset(supplied),
    )

    graph = build_graph(inst)

    assert _edge_pairs(graph) == supplied
    # c = 0 for every explicit edge; d and t are still finite reporting values.
    assert graph.c.shape == (len(supplied),)
    assert all(float(c) == 0.0 for c in graph.c)


# --------------------------------------------------------------------------- #
# Req 4.8 — unknown id / duplicate pair raise before any build or Method
# --------------------------------------------------------------------------- #


@pytest.mark.criteria("4.8")
def test_explicit_unknown_player_id_rejected():
    """An explicit edge naming an absent Player id raises, naming the pair."""
    p1 = _player("p1")
    g1 = _game("g1")

    with pytest.raises(ValidationError) as exc:
        Instance(
            players=(p1,),
            games=(g1,),
            config=_config(),
            explicit_edges=frozenset({("ghost", "g1")}),
        )
    assert ("explicit_edges", "(ghost, g1)") in _fields(exc)
    messages = [m for _, _, m in exc.value.failures]
    assert any("ghost" in m for m in messages)


@pytest.mark.criteria("4.8")
def test_explicit_unknown_game_id_rejected():
    """An explicit edge naming an absent Game id raises, naming the pair."""
    p1 = _player("p1")
    g1 = _game("g1")

    with pytest.raises(ValidationError) as exc:
        Instance(
            players=(p1,),
            games=(g1,),
            config=_config(),
            explicit_edges=frozenset({("p1", "nogame")}),
        )
    assert ("explicit_edges", "(p1, nogame)") in _fields(exc)
    messages = [m for _, _, m in exc.value.failures]
    assert any("nogame" in m for m in messages)


@pytest.mark.criteria("4.8")
def test_explicit_duplicate_pair_rejected():
    """A duplicated explicit pair raises, naming the offending pair.

    A ``frozenset`` cannot carry duplicates, so a list is supplied to exercise
    the duplicate-pair check; ``Instance`` scans the raw iterable (Req 4.8).
    """
    p1 = _player("p1")
    g1 = _game("g1")

    with pytest.raises(ValidationError) as exc:
        Instance(
            players=(p1,),
            games=(g1,),
            config=_config(),
            explicit_edges=[("p1", "g1"), ("p1", "g1")],
        )
    assert ("explicit_edges", "(p1, g1)") in _fields(exc)
    messages = [m for _, _, m in exc.value.failures]
    assert any("duplicate" in m.lower() for m in messages)


@pytest.mark.criteria("4.8")
def test_explicit_validation_happens_before_any_method_at_construction():
    """Validation fires at Instance construction, so no graph/Method ever runs.

    Because the invalid Instance is never constructed, ``build_graph`` can never
    be reached for it; the error is raised strictly before any Method (Req 4.8).
    """
    p1 = _player("p1")
    g1 = _game("g1")

    with pytest.raises(ValidationError):
        Instance(
            players=(p1,),
            games=(g1,),
            config=_config(),
            explicit_edges=frozenset({("ghost", "nogame")}),
        )


# --------------------------------------------------------------------------- #
# Req 4.9 — zero players / zero games give |E| = 0 without error
# --------------------------------------------------------------------------- #


@pytest.mark.criteria("4.9")
def test_zero_players_gives_empty_edge_set():
    """An Instance with no Players yields |E| = 0 without raising (Req 4.9)."""
    g1 = _game("g1")
    inst = Instance(players=(), games=(g1,), config=_config())

    graph = build_graph(inst)

    assert graph.pi.shape == (0,)
    assert graph.gj.shape == (0,)
    assert _edge_pairs(graph) == set()
    assert graph.player_ids == ()


@pytest.mark.criteria("4.9")
def test_zero_games_gives_empty_edge_set():
    """An Instance with no Games yields |E| = 0 without raising (Req 4.9)."""
    p1 = _player("p1")
    inst = Instance(players=(p1,), games=(), config=_config())

    graph = build_graph(inst)

    assert graph.pi.shape == (0,)
    assert graph.gj.shape == (0,)
    assert _edge_pairs(graph) == set()
    assert graph.game_ids == ()


@pytest.mark.criteria("4.9")
def test_zero_players_and_zero_games_gives_empty_edge_set():
    """An empty Instance (no Players, no Games) yields |E| = 0 (Req 4.9)."""
    inst = Instance(players=(), games=(), config=_config())

    graph = build_graph(inst)

    assert graph.pi.shape == (0,)
    assert _edge_pairs(graph) == set()
    assert graph.overlap_pairs == frozenset()


# --------------------------------------------------------------------------- #
# Req 4.5 — Overlapping_Games edge cases
# --------------------------------------------------------------------------- #

# Three abutting one-hour intervals: [09, 10), [10, 11), [11, 12) UTC.
_H09 = datetime(2024, 6, 1, 9, 0, 0, tzinfo=UTC)
_H10 = datetime(2024, 6, 1, 10, 0, 0, tzinfo=UTC)
_H11 = datetime(2024, 6, 1, 11, 0, 0, tzinfo=UTC)
_H12 = datetime(2024, 6, 1, 12, 0, 0, tzinfo=UTC)


@pytest.mark.criteria("4.5")
def test_games_touching_at_endpoint_do_not_overlap():
    """Games sharing only an endpoint (e_j = s_k) are not Overlapping_Games."""
    g_a = _game("ga", start=_H09, end=_H10)
    g_b = _game("gb", start=_H10, end=_H11)  # touches g_a at 10:00

    assert overlapping_pairs((g_a, g_b)) == frozenset()


@pytest.mark.criteria("4.5")
def test_genuinely_overlapping_games_overlap():
    """Games with a strictly positive intersection are Overlapping_Games."""
    g_a = _game("ga", start=_H09, end=_H11)  # [09, 11)
    g_b = _game("gb", start=_H10, end=_H12)  # [10, 12), overlaps on [10, 11)

    pairs = overlapping_pairs((g_a, g_b))

    assert pairs == frozenset({frozenset({"ga", "gb"})})


@pytest.mark.criteria("4.5")
def test_containment_counts_as_overlap():
    """A game fully contained in another is an Overlapping_Games pair."""
    outer = _game("outer", start=_H09, end=_H12)  # [09, 12)
    inner = _game("inner", start=_H10, end=_H11)  # [10, 11) ⊂ [09, 12)

    pairs = overlapping_pairs((outer, inner))

    assert pairs == frozenset({frozenset({"outer", "inner"})})


@pytest.mark.criteria("4.5")
def test_each_overlapping_pair_listed_exactly_once():
    """Each unordered Overlapping_Games pair appears exactly once (Req 4.5).

    Three games all share the window [10, 11): ga=[09,11), gb=[10,12),
    gc=[10,11). The abutting-only pair (ga ends at 11, a game starting at 11
    would not count) is excluded; the three mutually overlapping games yield the
    3 distinct unordered pairs and no duplicates.
    """
    g_a = _game("ga", start=_H09, end=_H11)  # [09, 11)
    g_b = _game("gb", start=_H10, end=_H12)  # [10, 12)
    g_c = _game("gc", start=_H10, end=_H11)  # [10, 11)
    g_late = _game("glate", start=_H11, end=_H12)  # [11, 12): touches ga/gc at 11

    pairs = overlapping_pairs((g_a, g_b, g_c, g_late))

    expected = frozenset(
        {
            frozenset({"ga", "gb"}),
            frozenset({"ga", "gc"}),
            frozenset({"gb", "gc"}),
            frozenset({"gb", "glate"}),  # gb=[10,12) overlaps glate=[11,12)
        }
    )
    assert pairs == expected
    # Each pair stored once: the number of distinct pairs equals the set size.
    assert len(pairs) == len(expected)


@pytest.mark.criteria("4.5")
def test_overlap_pairs_reported_on_graph():
    """The graph object reports the Overlapping_Games pairs (Req 4.5)."""
    p1 = _player("p1")
    g_a = _game("ga", start=_H09, end=_H11)
    g_b = _game("gb", start=_H10, end=_H12)
    inst = Instance(players=(p1,), games=(g_a, g_b), config=_config())

    graph = build_graph(inst)

    assert graph.overlap_pairs == frozenset({frozenset({"ga", "gb"})})
