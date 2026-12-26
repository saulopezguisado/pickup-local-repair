"""Independent brute-force 3-Dimensional Matching (3DM) reference.

This module is the *independent oracle* for Property 29 (Req 17.1, 17.2). Given a
3DM instance ``(X, Y, Z, M)`` -- three pairwise-disjoint ground sets of equal
size ``q`` and a set ``M`` of triples drawn from ``X x Y x Z`` -- it decides, by
exhaustive search, whether ``M`` contains a **perfect matching**: a set of ``q``
triples that together cover every element of ``X union Y union Z`` exactly once.

The search is a plain recursive backtracking over the triples, enumerating every
subset of ``M`` that uses each ground-set element at most once; the largest such
subset is the maximum 3DM matching, and ``M`` has a perfect matching iff that
maximum equals ``q``. No engine code, OR-Tools, or NumPy is used -- this is a
deliberately simple, slow-but-obviously-correct reference the engine is checked
against. The ``1 <= q <= 4`` and ``1 <= |M| <= 3q`` bounds of Property 29 keep
``|M| <= 12``, so exhaustive search is trivial.

This file lives under ``tests/reference/`` and is **never** imported by
``engine/`` (design "Brute-force references ... never imported by engine/").
"""

from __future__ import annotations

from typing import Iterable, Sequence

__all__ = [
    "max_3dm_matching_size",
    "has_perfect_matching",
    "find_perfect_matching",
]

Triple = tuple[str, str, str]


def _normalize(triples: Iterable[Sequence[object]]) -> list[Triple]:
    """Render each triple's three components to strings, matching the reduction.

    The engine reduction keys Players by ``str(element)`` (``engine.reduction``),
    so the reference compares on the same canonical string ids. The caller is
    responsible for well-formedness (arity 3); this reference only ever runs on
    instances the property test already built to be valid.
    """
    out: list[Triple] = []
    for raw in triples:
        x, y, z = tuple(raw)
        out.append((str(x), str(y), str(z)))
    return out


def _search_max(triples: list[Triple]) -> list[Triple]:
    """Return a maximum-size set of pairwise element-disjoint triples.

    Exhaustive backtracking: at each triple decide to include it (only if none of
    its three elements is already used) or skip it, tracking the best disjoint
    subset found. Elements are compared as the canonical string ids produced by
    :func:`_normalize`; because ``X``, ``Y``, ``Z`` are pairwise disjoint, a used
    element can belong to only one coordinate, so a single ``used`` set is
    sufficient to enforce "each element covered at most once".
    """
    n = len(triples)
    best: list[Triple] = []
    used: set[str] = set()
    current: list[Triple] = []

    def recurse(i: int) -> None:
        nonlocal best
        # Prune: even taking every remaining triple cannot beat the best so far.
        if len(current) + (n - i) <= len(best):
            return
        if i == n:
            if len(current) > len(best):
                best = list(current)
            return

        x, y, z = triples[i]
        # Branch 1: include triple i if its elements are all still free.
        if x not in used and y not in used and z not in used:
            used.add(x)
            used.add(y)
            used.add(z)
            current.append(triples[i])
            recurse(i + 1)
            current.pop()
            used.discard(x)
            used.discard(y)
            used.discard(z)
        # Branch 2: skip triple i.
        recurse(i + 1)

    recurse(0)
    return best


def max_3dm_matching_size(
    x_set: Iterable[object],
    y_set: Iterable[object],
    z_set: Iterable[object],
    triples: Iterable[Sequence[object]],
) -> int:
    """Return the size of a maximum 3DM matching in ``M`` (Req 17.2).

    A matching is a set of triples that pairwise share no element; its size is
    the number of triples. ``x_set``/``y_set``/``z_set`` are accepted for a
    symmetric signature but do not affect the maximum (the triples alone
    determine element-disjointness); they are consumed so the caller may pass
    one-shot iterables.
    """
    tuple(x_set)
    tuple(y_set)
    tuple(z_set)
    return len(_search_max(_normalize(triples)))


def find_perfect_matching(
    x_set: Iterable[object],
    y_set: Iterable[object],
    z_set: Iterable[object],
    triples: Iterable[Sequence[object]],
) -> list[Triple] | None:
    """Return a perfect matching (``q`` disjoint triples) if one exists, else ``None``.

    A perfect matching covers every element of ``X union Y union Z`` exactly
    once, i.e. it is a maximum matching of size exactly ``q = |X|``. The returned
    triples are canonical-string (``str``-rendered) triples.
    """
    x_ids = [str(v) for v in x_set]
    tuple(y_set)
    tuple(z_set)
    q = len(x_ids)
    best = _search_max(_normalize(triples))
    if len(best) == q:
        return best
    return None


def has_perfect_matching(
    x_set: Iterable[object],
    y_set: Iterable[object],
    z_set: Iterable[object],
    triples: Iterable[Sequence[object]],
) -> bool:
    """Decide whether ``M`` contains a perfect matching (Req 17.2).

    ``True`` iff the maximum 3DM matching has size exactly ``q = |X|``: ``q``
    triples that cover every element of ``X union Y union Z`` exactly once.
    """
    x_ids = [str(v) for v in x_set]
    q = len(x_ids)
    return max_3dm_matching_size(x_ids, y_set, z_set, triples) == q
