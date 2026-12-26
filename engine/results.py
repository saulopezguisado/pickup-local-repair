"""The ``MatchResult`` returned by every Method (Req 1.1, 4.6).

Every Method's ``match(players, games, config)`` returns a single
:class:`MatchResult`. It carries the Method identifier, the Raw_Assignment as a
tuple (so duplicate ``(player, game)`` pairs stay observable for the Evaluator's
type (d) count, Req 5.1d), the Evaluator's :class:`~engine.evaluator.EvaluationResult`
(the single source of feasibility, formation, waitlist, unfilled counts, and the
objectives, Req 1.1, 5.*), the wall-clock ``runtime_s`` measured from entry to
return of the call (Req 1.1), the instance-size reports ``n_players``,
``n_games``, ``n_edges``, and ``n_overlap_pairs`` (Req 4.6), whether eligibility
was supplied explicitly (Req 4.7), and a ``solver_info`` mapping that Methods use
to record solver-specific detail (status, bound, stages, cost scale S, W, CP-SAT
params for B3/B5).

The fields of Req 1.1 (Raw_Assignment, Final_Assignment, Formed_Games,
Waitlisted_Players, per-Game unfilled, Constraint_Violation counts, and
Static_Objective) are reachable from a ``MatchResult``: ``raw`` holds the
Raw_Assignment and ``evaluation`` holds the rest. Keeping the Evaluator output as
a nested object (rather than copying its fields up) guarantees every Method is
scored by the same component (Req 1.4, "same result type ... every field
present").

Only the standard library and engine internals are used here (Req 1.2).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from engine.evaluator import EvaluationResult

__all__ = ["MatchResult"]


@dataclass(frozen=True)
class MatchResult:
    """The result object returned by every Method's ``match`` call (Req 1.1).

    Fields (design.md, "Results"):

    - ``method_id`` -- the Method identifier the result was produced for.
    - ``raw`` -- the Raw_Assignment as a ``tuple`` of ``(player_id, game_id)``
      pairs; a tuple rather than a set so repeated pairs remain observable for
      the Evaluator's duplicate count (Req 5.1d).
    - ``evaluation`` -- the Evaluator's :class:`EvaluationResult` for ``raw``,
      the single source of the Final_Assignment, Formed_Games,
      Waitlisted_Players, per-Game unfilled counts, Constraint_Violation counts,
      and the objectives (Req 1.1, 5.*).
    - ``runtime_s`` -- wall-clock seconds from entry to return of the ``match``
      call, measured with :func:`time.perf_counter`; always ``>= 0`` (Req 1.1).
    - ``n_players`` / ``n_games`` / ``n_edges`` / ``n_overlap_pairs`` -- |P|,
      |G|, |E|, and the number of Overlapping_Games pairs for the Instance
      (Req 4.6).
    - ``eligibility_explicit`` -- ``True`` iff the Eligibility_Graph edge set was
      supplied explicitly rather than built from geometry (Req 4.7).
    - ``solver_info`` -- a mapping of Method-specific solver detail (e.g. status,
      bound, stages, cost scale S, W, CP-SAT params); empty for Methods that have
      no solver detail to report.
    """

    method_id: str
    raw: tuple[tuple[str, str], ...]
    evaluation: EvaluationResult
    runtime_s: float
    n_players: int
    n_games: int
    n_edges: int
    n_overlap_pairs: int
    eligibility_explicit: bool
    solver_info: Mapping[str, Any]
