"""The common ``match`` wrapper shared by every Method (Req 1.1, 1.4, 1.7, 4.6).

Every Method is written as a small ``core`` function and wrapped by
:func:`make_match`, so the validate -> normalize -> build graph -> time ->
evaluate pipeline is identical across B1-B5, Proposed_Static, Proposed_Dynamic,
and every Ablation_Variant (Req 1.4). ``make_match`` is the only place that
constructs a :class:`~engine.results.MatchResult`, which guarantees every Method
returns the same result type with every Req 1.1 field present.

``core`` contract (design.md, "Method registry and common wrapper")::

    core(instance, graph) -> (raw, reported_obj, solver_info)

where ``raw`` is the Raw_Assignment as an iterable of ``(player_id, game_id)``
pairs (duplicates allowed and preserved, Req 5.1d), ``reported_obj`` is the
Method's own objective value for the Evaluator's mismatch check (``None`` when
the Method does not report one, Req 5.13), and ``solver_info`` is a mapping of
Method-specific solver detail (``None`` is normalized to an empty mapping).

:func:`make_match` returns a ``match(players, games, config)`` callable that:

1. Builds the :class:`~engine.model.Instance` from ``players``, ``games``, and
   ``config``. The Instance constructors validate every input and normalize all
   aware datetimes to UTC before any Method runs (Req 1.5, 1.8, 2.1-2.5); an
   invalid input raises :class:`~engine.model.ValidationError` so no result is
   returned (Req 1.5).
2. Builds the Eligibility_Graph (Req 4.1, 4.7-4.9).
3. Starts a :func:`time.perf_counter` timer, runs ``core`` (short-circuited to an
   empty Raw_Assignment when ``players`` or ``games`` is empty, Req 1.1, 4.9),
   scores the Raw_Assignment with :func:`engine.evaluator.evaluate`, and stops
   the timer. ``runtime_s`` is the entry-to-return wall-clock time and is always
   ``>= 0`` (Req 1.1).
4. Assembles a :class:`~engine.results.MatchResult` reporting |P|, |G|, |E|, the
   Overlapping_Games pair count, the explicit-eligibility flag, and
   ``solver_info`` (Req 4.6).

Input immutability (Req 1.7): the public data types are frozen dataclasses backed
by tuples, so a Method cannot mutate them. As a defensive extra check, in test
mode (see :data:`_CHECK_INPUTS`) ``make_match`` deep-copies ``players``,
``games``, and ``config`` on entry and asserts they are unchanged on **both** the
return path and the raise path, matching the design's "deep-compares inputs
before and after in debug/test mode" note.

Only the standard library and engine internals are used here (Req 1.2).
"""

from __future__ import annotations

import copy
import os
import sys
import time
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

from engine.eligibility import build_graph
from engine.evaluator import evaluate
from engine.model import Config, Game, Instance, Player
from engine.results import MatchResult

__all__ = ["make_match"]


# The ``core`` a Method supplies: given the Instance and its Eligibility_Graph,
# return the Raw_Assignment, the Method's own objective value (or None), and a
# solver_info mapping (or None).
Core = Callable[
    [Instance, Any],
    tuple[Iterable[tuple[str, str]], Any, Optional[Mapping[str, Any]]],
]


def _check_inputs_enabled() -> bool:
    """Return whether the test-mode input deep-compare guard should run.

    The guard is a defensive, test-only check (design "debug/test mode"); it is
    off by default so production ``match`` calls skip the extra deep-copy. It is
    enabled when the ``PITCHUP_DEBUG_CHECK_INPUTS`` environment variable is set
    to a truthy value, or implicitly when running under pytest (``pytest`` on
    ``sys.modules``) so the Req 1.7 tests exercise it without extra setup.
    """
    flag = os.environ.get("PITCHUP_DEBUG_CHECK_INPUTS")
    if flag is not None:
        return flag not in ("", "0", "false", "False", "no", "No")
    return "pytest" in sys.modules


# Resolved once at import time from the environment / interpreter state above.
_CHECK_INPUTS = _check_inputs_enabled()


def _as_raw_tuple(raw: Iterable[tuple[str, str]]) -> tuple[tuple[str, str], ...]:
    """Normalize a Raw_Assignment to a tuple of 2-tuples, preserving order.

    Duplicates are kept (not collapsed to a set) so the Evaluator can count
    repeated ``(player, game)`` pairs as type (d) Constraint_Violations
    (Req 5.1d).
    """
    return tuple((pid, gid) for pid, gid in raw)


def make_match(core: Core) -> Callable[
    [Sequence[Player], Sequence[Game], Config], MatchResult
]:
    """Wrap a Method ``core`` into the common ``match`` callable (Req 1.1, 1.4).

    The returned ``match(players, games, config)`` has the identical signature
    required of every Method (Req 1.1) and produces a :class:`MatchResult` with
    every Req 1.1 field present (Req 1.4). See the module docstring for the
    pipeline and the ``core`` contract.
    """

    def match(
        players: Sequence[Player],
        games: Sequence[Game],
        config: Config,
    ) -> MatchResult:
        # Test-mode immutability guard: snapshot the inputs so we can assert they
        # are unchanged on both the return and the raise path (Req 1.7).
        snapshot = None
        if _CHECK_INPUTS:
            snapshot = (
                copy.deepcopy(tuple(players)),
                copy.deepcopy(tuple(games)),
                copy.deepcopy(config),
            )

        try:
            # --- Validate & normalize to UTC by constructing the Instance. ---
            # Instance (and the Player/Game/Config constructors) reject naive or
            # sub-second datetimes and every other malformed field before any
            # Method runs (Req 1.5, 1.8, 1.10, 2.1-2.5).
            inst = Instance(players=players, games=games, config=config)

            # --- Build the Eligibility_Graph (Req 4.1, 4.7-4.9). ---
            graph = build_graph(inst)

            # --- Time core -> evaluate (Req 1.1 runtime). ---
            start = time.perf_counter()

            # Empty players or games short-circuit core with an empty
            # Raw_Assignment: there is nothing to assign and |E| = 0 (Req 1.1,
            # 4.9).
            if len(inst.players) == 0 or len(inst.games) == 0:
                raw_pairs: tuple[tuple[str, str], ...] = ()
                reported_obj: Any = None
                solver_info: Optional[Mapping[str, Any]] = None
            else:
                raw, reported_obj, solver_info = core(inst, graph)
                raw_pairs = _as_raw_tuple(raw)

            evaluation = evaluate(inst, graph, raw_pairs, reported_obj=reported_obj)

            runtime_s = time.perf_counter() - start
            # perf_counter is monotonic, so the difference is >= 0; clamp any
            # zero/negative rounding artifact to a non-negative value (Req 1.1).
            if runtime_s < 0.0:
                runtime_s = 0.0

            result = MatchResult(
                method_id=_method_id_from_core(core),
                raw=raw_pairs,
                evaluation=evaluation,
                runtime_s=runtime_s,
                n_players=len(inst.players),
                n_games=len(inst.games),
                n_edges=int(graph.pi.size),
                n_overlap_pairs=len(graph.overlap_pairs),
                eligibility_explicit=graph.explicit,
                solver_info=dict(solver_info) if solver_info is not None else {},
            )
        except BaseException:
            # Raise path: inputs must still be unchanged (Req 1.7).
            if snapshot is not None:
                _assert_inputs_unchanged(snapshot, players, games, config)
            raise

        # Return path: inputs must be unchanged (Req 1.7).
        if snapshot is not None:
            _assert_inputs_unchanged(snapshot, players, games, config)
        return result

    return match


def _method_id_from_core(core: Core) -> str:
    """Return a Method identifier label for ``core`` for the result object.

    A ``core`` may carry an explicit ``method_id`` attribute (set by the Method
    module); otherwise the function's ``__name__`` is used as a readable
    fallback. The registry (Req 1.6) is what maps the eleven official ids to
    Method modules; this label is informational on the result object.
    """
    return getattr(core, "method_id", getattr(core, "__name__", "unknown"))


def _assert_inputs_unchanged(
    snapshot: tuple,
    players: Sequence[Player],
    games: Sequence[Game],
    config: Config,
) -> None:
    """Assert the inputs equal their pre-call snapshot (Req 1.7, test mode).

    Frozen dataclasses already make mutation impossible through the public API;
    this deep comparison is the design's extra debug/test-mode safeguard. A
    mismatch raises ``AssertionError`` naming which argument changed.
    """
    snap_players, snap_games, snap_config = snapshot
    assert tuple(players) == snap_players, "match mutated its `players` argument"
    assert tuple(games) == snap_games, "match mutated its `games` argument"
    assert config == snap_config, "match mutated its `config` argument"
