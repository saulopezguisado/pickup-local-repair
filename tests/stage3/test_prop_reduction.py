# Feature: s2-research-engine, Property 29: 3DM reduction structure and correctness
"""Property test: the 3DM -> Instance reduction is structurally sound and the
engine's exact solver (B5) answers the 3DM decision question (Req 17.1, 17.2).

**Property 29: 3DM reduction structure and correctness.**

For any valid 3DM instance ``(X, Y, Z, M)`` with **1 <= q <= 4** and
**1 <= |M| <= 3q**, :func:`engine.reduction.reduce_3dm` builds an Instance that:

- has exactly ``3q`` Players (one per element of ``X union Y union Z``),
- has exactly ``|M|`` Games (one per triple),
- carries exactly ``3|M|`` explicit Eligible_Edges (three per Game, to its
  triple's element-Players),
- gives every Game ``L_j = U_j = 3``,
- shares one time interval across every Game, so all Games overlap and the
  Eligibility_Graph reports ``|M|(|M|-1)/2`` Overlapping_Games pairs.

Running the Exact_Solver **B5** on that Instance (through the engine's own
``build_graph`` -> ``solve_static`` -> ``evaluate`` pipeline, which honours the
explicit edge set) must return an **exact** optimum, and the maximum
Formed_Game count must equal ``q`` **iff** an independent brute-force 3DM
reference (:mod:`tests.reference.tdm_bruteforce`) finds a perfect matching. When
it does form ``q`` Games, each formed roster is a triple of ``M`` and the formed
rosters together cover ``X union Y union Z`` exactly once.

Unlike the other B5-based properties, a **non-exact** B5 result here is a **test
failure, not a discard** (Req 17.2): the generated instances are tiny
(``|M| <= 12``, ``3q <= 12`` Players) so B5 must solve them exactly.

**Validates: Requirements 17.1, 17.2**

Uses the registered Hypothesis ``solver`` profile loaded by ``conftest.py``
(``max_examples=20``, ``derandomize=True``) via the ``HYPOTHESIS_PROFILE``
environment variable; this file does not override ``max_examples``.
"""

from __future__ import annotations

from itertools import product

import pytest
from hypothesis import given
from hypothesis import strategies as st

from engine import Config
from engine.eligibility import build_graph
from engine.evaluator import evaluate
from engine.methods import b5_exact
from engine.reduction import reduce_3dm
from tests.reference.tdm_bruteforce import (
    has_perfect_matching,
    max_3dm_matching_size,
)


# --------------------------------------------------------------------------- #
# A valid Config. Its geometry parameters are irrelevant to the reduction
# (explicit edges skip all filters, Req 4.7); it only has to pass validation and
# carry CP-SAT parameters that let B5 solve these tiny models exactly.
# --------------------------------------------------------------------------- #
def _config() -> Config:
    return Config(
        radius_mi=1.0,
        tau=1.0,
        alpha=0.0,
        beta=0.0,
        gamma=0.0,
        seed=0,
    )


def _ground_sets(q: int) -> tuple[list[str], list[str], list[str]]:
    """The three pairwise-disjoint ground sets of size ``q`` used everywhere.

    Prefixed ids (``x*`` / ``y*`` / ``z*``) keep ``X``, ``Y``, ``Z`` disjoint, as
    :func:`reduce_3dm` requires.
    """
    x = [f"x{i}" for i in range(q)]
    y = [f"y{i}" for i in range(q)]
    z = [f"z{i}" for i in range(q)]
    return x, y, z


def _all_triples(q: int) -> list[tuple[str, str, str]]:
    """Every triple in ``X x Y x Z`` for ground sets of size ``q`` (``q**3`` of them)."""
    x, y, z = _ground_sets(q)
    return [(a, b, c) for a, b, c in product(x, y, z)]


# --------------------------------------------------------------------------- #
# Hypothesis strategy: valid 3DM instances with 1 <= q <= 4 and 1 <= |M| <= 3q.
# --------------------------------------------------------------------------- #
@st.composite
def _tdm_instance(
    draw: st.DrawFn,
) -> tuple[int, list[str], list[str], list[str], list[tuple[str, str, str]]]:
    """Draw ``(q, X, Y, Z, M)`` with 1 <= q <= 4, 1 <= |M| <= 3q, M distinct.

    Triples are sampled without replacement from the full ``X x Y x Z`` product,
    so ``M`` never contains a duplicate (which :func:`reduce_3dm` would reject)
    and every component is a valid ground-set element. The ``|M| <= 3q`` cap is
    Property 29's bound; ``3q <= 12`` keeps the whole product available for
    sampling.
    """
    q = draw(st.integers(min_value=1, max_value=4))
    x, y, z = _ground_sets(q)
    universe = _all_triples(q)
    # |M| is bounded by Property 29's 3q cap and, since triples are distinct,
    # by how many triples exist at all (q**3). At q=1 only one triple exists,
    # so |M| is pinned to 1 there.
    m = draw(st.integers(min_value=1, max_value=min(3 * q, len(universe))))
    triples = draw(
        st.lists(
            st.sampled_from(universe),
            min_size=m,
            max_size=m,
            unique=True,
        )
    )
    return q, x, y, z, triples


# --------------------------------------------------------------------------- #
# Shared checker: reduce, solve with B5, and assert structure + the iff.
# --------------------------------------------------------------------------- #
def _check_reduction(
    q: int,
    x: list[str],
    y: list[str],
    z: list[str],
    triples: list[tuple[str, str, str]],
) -> None:
    """Reduce ``(X, Y, Z, M)``, run B5 exactly, and assert Property 29."""
    result = reduce_3dm(x, y, z, triples, _config())
    inst = result.instance
    m = len(triples)

    # --- Structure (Req 17.1): 3q players, |M| games, 3|M| edges, L=U=3. ---
    assert result.q == q
    assert result.k == q
    assert len(inst.players) == 3 * q, (
        f"expected {3 * q} players, got {len(inst.players)}"
    )
    assert len(inst.games) == m, f"expected {m} games, got {len(inst.games)}"
    assert inst.explicit_edges is not None
    assert len(inst.explicit_edges) == 3 * m, (
        f"expected {3 * m} explicit edges, got {len(inst.explicit_edges)}"
    )
    for game in inst.games:
        assert game.min_players == 3, f"game {game.id} has L != 3"
        assert game.max_players == 3, f"game {game.id} has U != 3"

    # --- One shared interval => every pair of Games overlaps. ---
    graph = build_graph(inst)
    assert graph.explicit is True
    assert len(graph.overlap_pairs) == m * (m - 1) // 2, (
        "all games share one interval, so every pair must overlap: "
        f"expected {m * (m - 1) // 2} pairs, got {len(graph.overlap_pairs)}"
    )
    # The explicit edge set must survive into the graph as exactly 3|M| edges.
    assert int(graph.pi.size) == 3 * m

    # --- Solve exactly with B5 over the explicit-edge Instance (Req 17.1). ---
    raw, solver_info = b5_exact.solve_static(inst, graph)
    assert solver_info["label"] == "exact", (
        "B5 must solve this small reduced instance exactly (Req 17.2); "
        f"got label={solver_info['label']!r}, status={solver_info.get('status')!r}"
    )

    evaluation = evaluate(inst, graph, raw)
    assert evaluation.feasible, "B5's assignment must be feasible"
    formed_count = len(evaluation.formed)

    # --- Correctness: formed count == q IFF a perfect matching exists. ---
    perfect = has_perfect_matching(x, y, z, triples)
    assert (formed_count == q) == perfect, (
        "B5 max Formed_Game count must equal q iff 3DM has a perfect matching: "
        f"q={q}, formed={formed_count}, brute_force_perfect={perfect}"
    )

    # The max Formed_Game count can never exceed q (there are only q elements per
    # ground set and each formed game consumes one of each), and must equal the
    # brute-force maximum matching size.
    bf_max = max_3dm_matching_size(x, y, z, triples)
    assert formed_count == bf_max, (
        "B5 max Formed_Game count must equal the brute-force max 3DM matching "
        f"size: formed={formed_count}, brute_force_max={bf_max}"
    )
    assert formed_count <= q

    # --- When q games form, the rosters are M-triples covering X U Y U Z once. ---
    if perfect:
        triple_set = {(a, b, c) for a, b, c in triples}
        rosters: dict[str, set[str]] = {}
        for pid, gid in evaluation.final:
            rosters.setdefault(gid, set()).add(pid)

        assert len(rosters) == q, "a perfect matching must form exactly q games"
        covered: set[str] = set()
        for gid, members in rosters.items():
            assert len(members) == 3, f"formed game {gid} must have a 3-player roster"
            # The roster must be a triple of M (one element from each of X, Y, Z).
            rx = members & set(x)
            ry = members & set(y)
            rz = members & set(z)
            assert len(rx) == 1 and len(ry) == 1 and len(rz) == 1, (
                f"formed roster {members} is not one element from each of X, Y, Z"
            )
            triple = (next(iter(rx)), next(iter(ry)), next(iter(rz)))
            assert triple in triple_set, (
                f"formed roster {triple} is not a triple of M"
            )
            # No element reused across formed rosters (perfect = covers once).
            assert covered.isdisjoint(members), (
                f"element reused across formed rosters: {covered & members}"
            )
            covered |= members
        # Together the rosters cover X U Y U Z exactly once.
        assert covered == set(x) | set(y) | set(z), (
            "formed rosters must cover X U Y U Z exactly once"
        )


# --------------------------------------------------------------------------- #
# The required property test (solver profile, >= 20 examples via conftest).
# --------------------------------------------------------------------------- #
@pytest.mark.criteria("17.1", "17.2")
@given(instance=_tdm_instance())
def test_reduction_structure_and_correctness(
    instance: tuple[int, list[str], list[str], list[str], list[tuple[str, str, str]]],
) -> None:
    """B5 on the reduced Instance answers the 3DM decision question exactly."""
    q, x, y, z, triples = instance
    _check_reduction(q, x, y, z, triples)


# --------------------------------------------------------------------------- #
# Fixed fixtures: one perfect-matching and one non-perfect 3DM instance per q.
#
# For each q in 1..4 we hand-build:
#   * a PERFECT instance whose M contains the identity matching
#     {(x_i, y_i, z_i)} (so a perfect matching exists), plus padding triples;
#   * a NON-PERFECT instance whose M deliberately omits any way to cover one
#     element, so no q disjoint triples exist.
# Both directions of the iff are asserted by the shared checker.
# --------------------------------------------------------------------------- #
def _perfect_fixture(q: int) -> list[tuple[str, str, str]]:
    """An ``M`` (<= 3q triples) that admits a perfect matching for size ``q``."""
    x, y, z = _ground_sets(q)
    # The diagonal/identity matching is a perfect matching on its own.
    m = [(x[i], y[i], z[i]) for i in range(q)]
    # Add distractor triples (still within |M| <= 3q) that cannot all be used
    # together, exercising that B5 picks the perfect matching among options.
    if q >= 2:
        m.append((x[0], y[1], z[0]))
        m.append((x[1], y[0], z[1]))
    if q >= 3:
        m.append((x[2], y[0], z[1]))
    return m[: 3 * q]


def _non_perfect_fixture(q: int) -> list[tuple[str, str, str]]:
    """An ``M`` (1 <= |M| <= 3q) that admits NO perfect matching for size ``q``.

    Only defined for ``q >= 2``: at ``q == 1`` the ground sets are singletons, so
    the one and only valid triple ``(x0, y0, z0)`` is always a perfect matching
    and an empty ``M`` is disallowed (``|M| >= 1``) -- no non-perfect instance
    exists. For ``q >= 2`` the element ``z[q-1]`` never appears in any triple, so
    it can never be covered and no set of ``q`` element-disjoint triples exists.
    """
    if q < 2:
        raise ValueError(
            "q=1 has no non-perfect 3DM instance over size-1 ground sets"
        )
    x, y, z = _ground_sets(q)
    reachable_z = z[:-1]  # the pool of z-elements we are allowed to use (omit z[q-1])
    m: list[tuple[str, str, str]] = []
    for i in range(q):
        # Map every triple's z-component into the reachable (q-1)-sized pool, so
        # z[q-1] is never used and therefore never covered.
        m.append((x[i], y[i], reachable_z[i % len(reachable_z)]))
    return m[: 3 * q]


@pytest.mark.criteria("17.1", "17.2")
@pytest.mark.parametrize("q", [1, 2, 3, 4])
def test_fixed_perfect_fixture(q: int) -> None:
    """A hand-built M with a perfect matching forms exactly q games (Req 17.2)."""
    x, y, z = _ground_sets(q)
    triples = _perfect_fixture(q)
    assert has_perfect_matching(x, y, z, triples) is True
    _check_reduction(q, x, y, z, triples)


@pytest.mark.criteria("17.1", "17.2")
@pytest.mark.parametrize("q", [2, 3, 4])
def test_fixed_non_perfect_fixture(q: int) -> None:
    """A hand-built M with no perfect matching forms fewer than q games (Req 17.2)."""
    x, y, z = _ground_sets(q)
    triples = _non_perfect_fixture(q)
    assert has_perfect_matching(x, y, z, triples) is False
    _check_reduction(q, x, y, z, triples)
