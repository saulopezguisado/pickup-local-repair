"""Exact solver B5 — CP-SAT model of the full formulation (Req 9).

B5 is the ground-truth solver on Small_Instances: a CP-SAT model of the exact
formulation in Requirement 9, used to measure the proposed method's optimality
gaps (Req 6.9). This module implements the **static** solve (``solve_static``,
task 14.1), the **dynamic** solve (``solve_dynamic``, Req 9.8, task 14.2), and the
Weighted_Variant single solve (``solve_weighted_variant``, Req 9.12, task 14.3).
All three share the model builder, parameter validation, and status-labeling
helpers.

Weighted_Variant (``solve_weighted_variant``, Req 9.12). The explicitly
**non-lexicographic** objective ``Z_β = Σ y + β·Σ (1 − c)·x`` with
``β = config.beta`` is maximized in a single solve as the integer-scaled
``Σ S·y + Σ round(β·(1 − c)·S)·x`` (reusing the static variables and
constraints). There is no dominating weight ``W`` and no second stage — β blends
the two levels on purpose. ``solver_info`` records ``objective =
"weighted_variant"``, ``beta``, and ``S``; a FEASIBLE bound is divided by ``S``.

Dynamic solve (``solve_dynamic``, Req 9.8). Given a prior assignment ``x⁰`` (a
Raw_Assignment of (player, game) pairs after a dynamic event), the solver adds a
binary auxiliary ``z[i,j]`` per Eligible_Edge linearizing the churn
``|x[i,j] − x⁰[i,j]|`` against the **constant** prior::

    z[i,j] >= x[i,j] - x⁰[i,j]        ∀ (i,j) ∈ E
    z[i,j] >= x⁰[i,j] - x[i,j]        ∀ (i,j) ∈ E

Because ``x⁰`` is a constant (0 or 1 per edge), these two lower bounds plus the
secondary objective's downward pressure on ``Σ z`` make ``z`` equal the exact
absolute difference at the optimum — no upper-bound constraints are needed. The
integer churn weight is ``g = round(γ · S)`` with ``γ = config.gamma``, applied
**in stage 2 only** (the churn penalty lives inside the secondary level of the
lexicographic Dynamic_Objective and never touches the primary Formed_Game count,
Req 9.8). The two-stage stage-2 objective is ``Σ q·x − g·Σ z``; the weighted
fallback uses ``W = (S + g)·|E| + 1`` (the secondary term now ranges over
``[−g·|E|, S·|E|]``, so one extra formed game still dominates it). Any prior pair
``(i, j) ∉ E`` raises :class:`~engine.model.ValidationError` naming the pair
**before** CP-SAT is invoked (Req 9.11). The Dynamic_Objective and Churn are
recomputed by the Evaluator from the returned assignment (Req 9.8), so this core,
like the static one, reports no scaled solver value.

Formulation (design "B5 variables and constraints", Req 9.1). One binary
``x[i,j]`` per Eligible_Edge ``(i, j) ∈ E`` and one binary ``y[j]`` per Game
``j``; no ``x`` variable outside E::

    x[i,j] <= y[j]                              (linking)        ∀ (i,j) ∈ E
    Σ_i x[i,j] <= U_j · y[j]                     (capacity)       ∀ j
    Σ_i x[i,j] >= L_j · y[j]                     (min roster)     ∀ j
    x[i,j] + x[i,k] <= 1                         (overlap)        ∀ i, {j,k} overlap

Integer secondary coefficients ``q[i,j] = round((1 − c[i,j]) · S)`` with
``S = config.cost_scale`` (Req 9.2). Each ``q ∈ [0, S]`` so the scaled secondary
term lies in ``[0, S·|E|]``.

Lexicographic Static_Objective (primary: Formed_Game count ``Σ y``; secondary:
``Σ q·x``) realized by one of two encodings selected by ``config.encoding``:

* ``"two-stage"`` (default) — stage 1 maximizes ``Σ y``; stage 2 fixes
  ``Σ y == y*``, clears the objective, re-seeds the solver with the stage-1
  solution via ``clear_hints`` + ``add_hint``, and maximizes ``Σ q·x``.
* ``"weighted"`` — a single solve of ``W·Σ y + Σ q·x`` with ``W = S·|E| + 1``.
  Because ``Σ q·x ∈ [0, S·|E|]``, one extra formed game (worth ``W``) dominates
  any possible change in the secondary term, so the argmax is lexicographic.

Status labeling (Req 9.4): OPTIMAL → ``exact``; FEASIBLE → ``non-exact`` with the
objective bound of the stage that stopped (a stage-1 bound is a Formed_Game count
and is **unscaled**; a stage-2 bound is divided by ``S``); INFEASIBLE / UNKNOWN /
MODEL_INVALID → ``failed``.

CP-SAT parameters (Req 9.3): ``max_time_in_seconds``, ``random_seed``,
``num_workers`` plus the design's reproducibility controls
``max_deterministic_time`` and ``interleave_search``; ``relative_gap_limit`` left
at default. Parameters are validated (Req 9.11) **before** any CP-SAT call; an
invalid parameter raises :class:`~engine.model.ValidationError` naming it.

The reported objective is always the Evaluator's recomputation on the returned
assignment, never the scaled solver value (Req 9.2); the common wrapper
(:func:`engine.methods.base.make_match`) runs the Evaluator, so this ``core``
returns ``reported_obj = None``.

Only the standard library, NumPy, and OR-Tools are used here (Req 1.2).
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

import numpy as np
from ortools.sat.python import cp_model

from engine.eligibility import EligibilityGraph
from engine.model import Config, Instance, ValidationError

__all__ = ["match", "solve_static", "solve_dynamic", "solve_weighted_variant"]

# Raw_Assignment: an iterable of (player_id, game_id) pairs (base.Core contract).
Assignment = tuple[tuple[str, str], ...]
# SolverInfo mapping recorded on the result object (design "Exact solver B5").
SolverInfo = dict[str, Any]


# --------------------------------------------------------------------------- #
# CP-SAT parameter validation (Req 9.11) — runs before any solve.
# --------------------------------------------------------------------------- #
def _validate_params(config: Config) -> None:
    """Validate the CP-SAT parameters B5 reads, before invoking CP-SAT (Req 9.11).

    Raises :class:`ValidationError` naming the offending field when
    ``max_time_in_seconds`` (``config.cpsat_max_time_s``) ≤ 0 or
    ``num_workers`` (``config.cpsat_num_workers``) < 1. The design also drives
    search with ``max_deterministic_time``, so a non-positive deterministic-time
    limit is rejected here too. ``Config`` already validates most of these on
    construction; this is B5's own guard so it is safe called directly on any
    Config.
    """
    failures: list[tuple[str, str, str]] = []

    max_time = config.cpsat_max_time_s
    if not isinstance(max_time, (int, float)) or isinstance(max_time, bool) or not (
        float(max_time) > 0.0
    ):
        failures.append(
            ("Config", "max_time_in_seconds", "max_time_in_seconds must be > 0")
        )

    max_det = config.cpsat_max_deterministic_time
    if not isinstance(max_det, (int, float)) or isinstance(max_det, bool) or not (
        float(max_det) > 0.0
    ):
        failures.append(
            (
                "Config",
                "max_deterministic_time",
                "max_deterministic_time must be > 0",
            )
        )

    num_workers = config.cpsat_num_workers
    if type(num_workers) is not int or num_workers < 1:
        failures.append(("Config", "num_workers", "num_workers must be >= 1"))

    if failures:
        raise ValidationError(failures)


def _validate_prior(graph: EligibilityGraph, prior: Assignment) -> list[int]:
    """Validate a prior assignment x⁰ and return its edge indices (Req 9.11).

    Each pair ``(player_id, game_id)`` in ``prior`` must be an Eligible_Edge of
    the Instance. The first pair that is not — because either identifier is
    unknown or the pair is simply not in ``E`` — triggers a
    :class:`ValidationError` naming the offending pair, raised **before** any
    CP-SAT call (Req 9.11). Duplicate pairs collapse to the same edge index and
    are harmless. The returned list is the (deduplicated) set of edge indices
    with ``x⁰ = 1``; every other edge has ``x⁰ = 0``.
    """
    failures: list[tuple[str, str, str]] = []
    indices: list[int] = []
    seen: set[int] = set()
    for pair in prior:
        pid, gid = pair
        e = graph.lookup(str(pid), str(gid))
        if e is None:
            failures.append(
                (
                    "prior",
                    f"({pid}, {gid})",
                    f"prior pair ({pid}, {gid}) is not an Eligible_Edge",
                )
            )
            continue
        if e not in seen:
            seen.add(e)
            indices.append(e)
    if failures:
        raise ValidationError(failures)
    return indices


def _apply_params(solver: cp_model.CpSolver, config: Config) -> dict[str, Any]:
    """Configure ``solver.parameters`` from ``config`` and return a record dict.

    Sets the five SatParameters fields the design relies on (verified available
    at the pinned OR-Tools version in task 1.5): ``max_time_in_seconds``,
    ``random_seed``, ``num_workers``, ``interleave_search``, and
    ``max_deterministic_time``. ``relative_gap_limit`` is left at its default
    (Req 9.3). The returned mapping is recorded in ``solver_info["params"]`` and
    the Manifest (Req 9.3, 16.5).
    """
    params = solver.parameters
    params.max_time_in_seconds = float(config.cpsat_max_time_s)
    params.max_deterministic_time = float(config.cpsat_max_deterministic_time)
    params.random_seed = int(config.seed)
    params.num_workers = int(config.cpsat_num_workers)
    params.interleave_search = bool(config.cpsat_interleave_search)
    return {
        "max_time_in_seconds": float(config.cpsat_max_time_s),
        "max_deterministic_time": float(config.cpsat_max_deterministic_time),
        "random_seed": int(config.seed),
        "num_workers": int(config.cpsat_num_workers),
        "interleave_search": bool(config.cpsat_interleave_search),
    }


# --------------------------------------------------------------------------- #
# Model construction (Req 9.1) — shared by static / dynamic / weighted.
# --------------------------------------------------------------------------- #
class _B5Model:
    """The B5 CP-SAT variables and the base constraints (Req 9.1).

    Holds the model, the per-edge ``x`` variables (indexed by edge position in
    the graph's edge arrays), the per-game ``y`` variables (indexed by sorted
    game index), and the integer secondary coefficients ``q`` (one per edge).
    The linking, capacity, min-roster, and overlap constraints are added on
    construction. The dynamic and weighted builders (later tasks) add their
    auxiliary variables and objectives on top of this.
    """

    def __init__(self, inst: Instance, graph: EligibilityGraph) -> None:
        self.inst = inst
        self.graph = graph
        self.model = cp_model.CpModel()

        n_edges = int(graph.pi.size)
        n_games = len(graph.game_ids)
        self.S = int(inst.config.cost_scale)

        # Per-game roster bounds L_j, U_j, indexed by sorted game index.
        game_by_id = {g.id: g for g in inst.games}
        self.L = np.empty(n_games, dtype=np.int64)
        self.U = np.empty(n_games, dtype=np.int64)
        for j, gid in enumerate(graph.game_ids):
            g = game_by_id[gid]
            self.L[j] = int(g.min_players)
            self.U[j] = int(g.max_players)

        # Decision variables: x on each Eligible_Edge, y per Game (Req 9.1).
        self.x = [
            self.model.new_bool_var(f"x_{e}") for e in range(n_edges)
        ]
        self.y = [
            self.model.new_bool_var(f"y_{j}") for j in range(n_games)
        ]

        # Integer secondary coefficients q[e] = round((1 - c[e]) * S) in [0, S]
        # (Req 9.2). numpy rint uses round-half-to-even; cast to python int.
        self.q = [
            int(v) for v in np.rint((1.0 - graph.c) * float(self.S)).astype(np.int64)
        ]

        # Group edge indices by game and by player for the aggregate
        # constraints and the overlap constraint.
        self._edges_by_game: list[list[int]] = [[] for _ in range(n_games)]
        self._edges_by_player: dict[int, dict[int, int]] = {}
        pi = graph.pi
        gj = graph.gj
        for e in range(n_edges):
            i = int(pi[e])
            j = int(gj[e])
            self._edges_by_game[j].append(e)
            self._edges_by_player.setdefault(i, {})[j] = e

        self._add_base_constraints()

    def _add_base_constraints(self) -> None:
        """Add linking, capacity, min-roster, and overlap constraints (Req 9.1)."""
        model = self.model
        x = self.x
        y = self.y

        # Linking x[i,j] <= y[j] for every edge (Req 9.1).
        pi = self.graph.pi
        gj = self.graph.gj
        for e in range(int(self.graph.pi.size)):
            model.add(x[e] <= y[int(gj[e])])

        # Capacity Σ_i x[i,j] <= U_j · y[j] and min roster Σ_i x[i,j] >= L_j · y[j]
        # for every Game j (Req 9.1). A Game with no edges has an empty sum: the
        # capacity constraint is trivially satisfied and the min-roster
        # constraint forces y[j] = 0, i.e. such a Game can never be formed.
        for j in range(len(self.y)):
            edges = self._edges_by_game[j]
            if edges:
                roster = sum(x[e] for e in edges)
            else:
                roster = 0
            model.add(roster <= int(self.U[j]) * y[j])
            model.add(roster >= int(self.L[j]) * y[j])

        # Overlap x[i,j] + x[i,k] <= 1 for every Player i and every pair of
        # Overlapping_Games {j, k} with both (i,j) and (i,k) in E (Req 9.1).
        # graph.overlap_pairs holds frozenset{game_id, game_id}; map ids to
        # sorted indices and emit the constraint only where the Player has both
        # edges.
        if self.graph.overlap_pairs:
            game_index = {gid: j for j, gid in enumerate(self.graph.game_ids)}
            overlap_idx: list[tuple[int, int]] = []
            for pair in self.graph.overlap_pairs:
                a, b = tuple(pair)
                overlap_idx.append((game_index[a], game_index[b]))
            for i, by_game in self._edges_by_player.items():
                for ja, jb in overlap_idx:
                    ea = by_game.get(ja)
                    eb = by_game.get(jb)
                    if ea is not None and eb is not None:
                        model.add(x[ea] + x[eb] <= 1)

    def add_dynamic_terms(self, prior_edges: list[int]) -> None:
        """Add the churn linearization ``z`` against the constant prior x⁰ (Req 9.8).

        ``prior_edges`` is the list of edge indices with ``x⁰ = 1`` (every other
        edge has ``x⁰ = 0``), as returned by :func:`_validate_prior`. One binary
        ``z[e]`` is created per edge with the two lower bounds::

            z[e] >= x[e] - x⁰[e]
            z[e] >= x⁰[e] - x[e]

        Since ``x⁰[e]`` is a constant, these two inequalities plus the secondary
        objective's downward pressure on ``Σ z`` pin ``z[e]`` to the exact
        ``|x[e] − x⁰[e]|`` at the optimum. The ``z`` variables are stored on
        ``self.z``; :meth:`churn_terms` exposes ``Σ z``.
        """
        model = self.model
        n_edges = len(self.x)
        prior_set = set(prior_edges)
        self.z = [self.model.new_bool_var(f"z_{e}") for e in range(n_edges)]
        for e in range(n_edges):
            x0 = 1 if e in prior_set else 0
            # z[e] >= x[e] - x0  and  z[e] >= x0 - x[e].
            model.add(self.z[e] >= self.x[e] - x0)
            model.add(self.z[e] >= x0 - self.x[e])

    def churn_terms(self):
        """Churn expression Σ z over all edges (defined after add_dynamic_terms)."""
        return sum(self.z[e] for e in range(len(self.z)))

    def primary_terms(self) -> list[cp_model.IntVar]:
        """Primary-objective terms: the ``y`` variables (Σ y = Formed count)."""
        return list(self.y)

    def secondary_terms(self):
        """Secondary-objective expression Σ q·x over all edges (Req 9.2)."""
        return sum(self.q[e] * self.x[e] for e in range(len(self.x)))

    def weighted_variant_terms(self, beta: float):
        """Weighted_Variant objective Σ S·y + Σ w·x with w = round(β·(1−c)·S) (Req 9.12).

        The Weighted_Variant maximizes the explicitly non-lexicographic
        ``Z_β = Σ y + β·Σ (1 − c)·x`` in a single solve. Scaling by the integer
        ``S = config.cost_scale`` keeps everything integral: ``S·Z_β`` becomes
        ``Σ S·y + Σ (β·(1 − c)·S)·x``, and the per-edge coefficient is rounded to
        the integer ``w[e] = round(β·(1 − c[e])·S)`` (round-half-to-even), which
        reproduces ``S·Z_β`` up to a rounding error of at most ``1/(2S)`` per
        edge (design "Weighted_Variant"). With ``β = 0`` every ``w[e] = 0`` and
        the objective reduces to formation only ``Σ S·y``. Unlike the
        lexicographic encodings there is no dominating weight ``W`` and no second
        stage — the two levels are deliberately blended by ``β``.
        """
        w = [
            int(v)
            for v in np.rint(
                float(beta) * (1.0 - self.graph.c) * float(self.S)
            ).astype(np.int64)
        ]
        return self.S * sum(self.y) + sum(
            w[e] * self.x[e] for e in range(len(self.x))
        )

    def extract_assignment(self, solver: cp_model.CpSolver) -> Assignment:
        """Return the Raw_Assignment of (player_id, game_id) pairs with x = 1.

        Only edges whose Game ``y[j] = 1`` are emitted. The min-roster and
        capacity constraints already guarantee ``L_j <= Σ x <= U_j`` whenever
        ``y[j] = 1`` and ``Σ x = 0`` whenever ``y[j] = 0``, so this yields a
        Raw_Assignment the Evaluator scores with zero Constraint_Violations
        (Req 9.6). Pairs are returned in ``(player_id, game_id)`` sorted order
        (the edge arrays are already sorted that way).
        """
        pi = self.graph.pi
        gj = self.graph.gj
        player_ids = self.graph.player_ids
        game_ids = self.graph.game_ids
        pairs: list[tuple[str, str]] = []
        for e in range(len(self.x)):
            if solver.boolean_value(self.x[e]):
                pairs.append((player_ids[int(pi[e])], game_ids[int(gj[e])]))
        return tuple(pairs)


# --------------------------------------------------------------------------- #
# Status labeling (Req 9.4) — shared by every B5 solve.
# --------------------------------------------------------------------------- #
def _label_for_status(status: int) -> str:
    """Map a CP-SAT status to B5's result label (Req 9.4).

    OPTIMAL → ``exact``; FEASIBLE → ``non-exact``; INFEASIBLE / UNKNOWN /
    MODEL_INVALID → ``failed``.
    """
    if status == cp_model.OPTIMAL:
        return "exact"
    if status == cp_model.FEASIBLE:
        return "non-exact"
    return "failed"


# --------------------------------------------------------------------------- #
# Static solve (Req 9.1–9.4) — task 14.1.
# --------------------------------------------------------------------------- #
def solve_static(inst: Instance, graph: EligibilityGraph) -> tuple[Assignment, SolverInfo]:
    """Solve the static lexicographic Static_Objective exactly (Req 9.1–9.4).

    Builds the B5 model (:class:`_B5Model`), then uses the encoding selected by
    ``config.encoding``: ``"two-stage"`` (default) runs the lexicographic
    two-ordered-solve; ``"weighted"`` runs the single dominating-weight solve.
    Returns the Raw_Assignment and the :data:`SolverInfo` mapping (status, label,
    per-stage status, FEASIBLE bound, objective name, encoding, ``S``, ``W``, and
    the CP-SAT params). The objective itself is recomputed by the Evaluator in
    the common wrapper (Req 9.2), so no scaled solver value is returned here.

    CP-SAT parameters are validated before any solve (Req 9.11).
    """
    _validate_params(inst.config)

    b5 = _B5Model(inst, graph)
    n_edges = len(b5.x)
    S = b5.S
    encoding = str(inst.config.encoding)

    solver = cp_model.CpSolver()
    params_record = _apply_params(solver, inst.config)

    info: SolverInfo = {
        "objective": "lexicographic",
        "beta": None,
        "encoding": "weighted" if encoding == "weighted" else "two-stage",
        "S": S,
        "W": None,
        "params": params_record,
    }

    if encoding == "weighted":
        return _solve_weighted(b5, solver, info, n_edges, S)
    return _solve_two_stage(b5, solver, info, S)


def _solve_two_stage(
    b5: _B5Model,
    solver: cp_model.CpSolver,
    info: SolverInfo,
    S: int,
) -> tuple[Assignment, SolverInfo]:
    """Two-stage lexicographic encoding (design "Lexicographic objective").

    Stage 1 maximizes ``Σ y``. If stage 1 does not reach OPTIMAL the solve stops:
    a FEASIBLE stage-1 result is ``non-exact`` with the stage-1 bound recorded
    **unscaled** (it is a Formed_Game count); anything else is ``failed``.

    Stage 2 fixes ``Σ y == y*`` (the stage-1 Formed count), clears the stage-1
    objective, re-seeds the solver with the stage-1 solution (``clear_hints``
    then ``add_hint`` on every variable), and maximizes ``Σ q·x``. OPTIMAL →
    ``exact``; FEASIBLE → ``non-exact`` with the stage-2 bound divided by ``S``;
    otherwise ``failed``.
    """
    model = b5.model

    # --- Stage 1: maximize the Formed_Game count Σ y. ---
    model.maximize(sum(b5.primary_terms()))
    status1 = solver.solve(model)
    info["stage_status"] = [solver.status_name(status1)]
    info["status"] = solver.status_name(status1)

    if status1 != cp_model.OPTIMAL:
        # Stage 1 stopped early. FEASIBLE -> non-exact with an unscaled
        # Formed_Game-count bound; anything else -> failed (Req 9.4).
        label = _label_for_status(status1)
        info["label"] = label
        if label == "non-exact":
            info["bound"] = float(solver.best_objective_bound)  # unscaled count
            raw = b5.extract_assignment(solver)
        else:
            info["bound"] = None
            raw = ()
        return raw, info

    y_star = int(round(solver.objective_value))

    # Capture the stage-1 solution to seed stage 2 (add_hint below).
    stage1_x = [solver.boolean_value(v) for v in b5.x]
    stage1_y = [solver.boolean_value(v) for v in b5.y]

    # --- Stage 2: fix Σ y == y*, maximize the secondary quality Σ q·x. ---
    model.add(sum(b5.primary_terms()) == y_star)
    model.clear_objective()
    model.clear_hints()
    for v, val in zip(b5.x, stage1_x):
        model.add_hint(v, int(val))
    for v, val in zip(b5.y, stage1_y):
        model.add_hint(v, int(val))
    model.maximize(b5.secondary_terms())

    status2 = solver.solve(model)
    info["stage_status"].append(solver.status_name(status2))
    info["status"] = solver.status_name(status2)
    label = _label_for_status(status2)
    info["label"] = label

    if label == "exact":
        info["bound"] = None
        raw = b5.extract_assignment(solver)
    elif label == "non-exact":
        # Stage-2 bound is a scaled secondary value; record it divided by S
        # (Req 9.4).
        info["bound"] = float(solver.best_objective_bound) / float(S)
        raw = b5.extract_assignment(solver)
    else:
        info["bound"] = None
        raw = ()
    return raw, info


def _solve_weighted(
    b5: _B5Model,
    solver: cp_model.CpSolver,
    info: SolverInfo,
    n_edges: int,
    S: int,
) -> tuple[Assignment, SolverInfo]:
    """Single weighted solve fallback (design "Fallback — single weighted solve").

    Maximizes ``W·Σ y + Σ q·x`` with ``W = S·|E| + 1``. Since ``Σ q·x`` lies in
    ``[0, S·|E|]``, one extra formed game (worth ``W``) exceeds any change in the
    secondary term, so the argmax is lexicographic. Status labeling follows
    Req 9.4; a FEASIBLE bound is the full weighted objective bound (reported as
    is, since it mixes both levels), and the Evaluator recomputes the objective
    regardless (Req 9.2).
    """
    model = b5.model
    W = S * n_edges + 1
    info["W"] = W

    model.maximize(W * sum(b5.primary_terms()) + b5.secondary_terms())
    status = solver.solve(model)
    info["status"] = solver.status_name(status)
    info["stage_status"] = [solver.status_name(status)]
    label = _label_for_status(status)
    info["label"] = label

    if label in ("exact", "non-exact"):
        info["bound"] = (
            float(solver.best_objective_bound) if label == "non-exact" else None
        )
        raw = b5.extract_assignment(solver)
    else:
        info["bound"] = None
        raw = ()
    return raw, info


# --------------------------------------------------------------------------- #
# Dynamic solve (Req 9.8) — task 14.2.
# --------------------------------------------------------------------------- #
def solve_dynamic(
    inst: Instance, graph: EligibilityGraph, prior: Assignment
) -> tuple[Assignment, SolverInfo]:
    """Solve the lexicographic Dynamic_Objective exactly against a prior x⁰ (Req 9.8).

    ``prior`` is the Raw_Assignment ``x⁰`` from just before the dynamic event (a
    sequence of ``(player_id, game_id)`` pairs). The solver reuses the static B5
    model and constraints, adds the churn linearization ``z`` (see
    :meth:`_B5Model.add_dynamic_terms`), and maximizes the lexicographic
    objective whose primary level is the Formed_Game count ``Σ y`` and whose
    secondary level is the Dynamic_Objective quality ``Σ q·x − g·Σ z`` with
    ``g = round(γ · S)`` and ``γ = config.gamma``. The churn penalty is applied
    **in stage 2 only** and never affects the primary count (Req 9.8).

    Validation runs before any CP-SAT call (Req 9.11): the CP-SAT parameters are
    checked first, then every ``prior`` pair is confirmed to be an Eligible_Edge
    — the first offending pair raises :class:`ValidationError` naming it.

    The returned :data:`SolverInfo` mirrors the static one and additionally
    records ``gamma`` and ``g``. The Dynamic_Objective and Churn are recomputed
    by the Evaluator from the returned assignment (Req 9.8), so no scaled solver
    value is returned here.
    """
    _validate_params(inst.config)
    prior_edges = _validate_prior(graph, prior)

    b5 = _B5Model(inst, graph)
    b5.add_dynamic_terms(prior_edges)
    n_edges = len(b5.x)
    S = b5.S
    gamma = float(inst.config.gamma)
    g = int(np.rint(gamma * float(S)))
    encoding = str(inst.config.encoding)

    solver = cp_model.CpSolver()
    params_record = _apply_params(solver, inst.config)

    info: SolverInfo = {
        "objective": "lexicographic",
        "beta": None,
        "gamma": gamma,
        "g": g,
        "encoding": "weighted" if encoding == "weighted" else "two-stage",
        "S": S,
        "W": None,
        "params": params_record,
    }

    if encoding == "weighted":
        return _solve_dynamic_weighted(b5, solver, info, n_edges, S, g)
    return _solve_dynamic_two_stage(b5, solver, info, S, g)


def _solve_dynamic_two_stage(
    b5: _B5Model,
    solver: cp_model.CpSolver,
    info: SolverInfo,
    S: int,
    g: int,
) -> tuple[Assignment, SolverInfo]:
    """Two-stage lexicographic dynamic encoding (Req 9.8).

    Stage 1 is identical to the static solve — maximize the Formed_Game count
    ``Σ y`` — because the churn penalty lives only in the secondary level
    (Req 9.8). Status handling matches :func:`_solve_two_stage`: a FEASIBLE
    stage-1 result is ``non-exact`` with an unscaled Formed_Game-count bound.

    Stage 2 fixes ``Σ y == y*``, clears and re-seeds the solver with the stage-1
    solution, and maximizes the Dynamic_Objective quality ``Σ q·x − g·Σ z``.
    OPTIMAL → ``exact``; FEASIBLE → ``non-exact`` with the stage-2 bound divided
    by ``S`` (the bound is a scaled secondary value, as in the static case);
    otherwise ``failed``.
    """
    model = b5.model

    # --- Stage 1: maximize the Formed_Game count Σ y (churn-free, Req 9.8). ---
    model.maximize(sum(b5.primary_terms()))
    status1 = solver.solve(model)
    info["stage_status"] = [solver.status_name(status1)]
    info["status"] = solver.status_name(status1)

    if status1 != cp_model.OPTIMAL:
        label = _label_for_status(status1)
        info["label"] = label
        if label == "non-exact":
            info["bound"] = float(solver.best_objective_bound)  # unscaled count
            raw = b5.extract_assignment(solver)
        else:
            info["bound"] = None
            raw = ()
        return raw, info

    y_star = int(round(solver.objective_value))

    stage1_x = [solver.boolean_value(v) for v in b5.x]
    stage1_y = [solver.boolean_value(v) for v in b5.y]
    stage1_z = [solver.boolean_value(v) for v in b5.z]

    # --- Stage 2: fix Σ y == y*, maximize Σ q·x − g·Σ z (Req 9.8). ---
    model.add(sum(b5.primary_terms()) == y_star)
    model.clear_objective()
    model.clear_hints()
    for v, val in zip(b5.x, stage1_x):
        model.add_hint(v, int(val))
    for v, val in zip(b5.y, stage1_y):
        model.add_hint(v, int(val))
    for v, val in zip(b5.z, stage1_z):
        model.add_hint(v, int(val))
    model.maximize(b5.secondary_terms() - g * b5.churn_terms())

    status2 = solver.solve(model)
    info["stage_status"].append(solver.status_name(status2))
    info["status"] = solver.status_name(status2)
    label = _label_for_status(status2)
    info["label"] = label

    if label == "exact":
        info["bound"] = None
        raw = b5.extract_assignment(solver)
    elif label == "non-exact":
        info["bound"] = float(solver.best_objective_bound) / float(S)
        raw = b5.extract_assignment(solver)
    else:
        info["bound"] = None
        raw = ()
    return raw, info


def _solve_dynamic_weighted(
    b5: _B5Model,
    solver: cp_model.CpSolver,
    info: SolverInfo,
    n_edges: int,
    S: int,
    g: int,
) -> tuple[Assignment, SolverInfo]:
    """Single weighted dynamic solve fallback (Req 9.8).

    Maximizes ``W·Σ y + (Σ q·x − g·Σ z)`` with ``W = (S + g)·|E| + 1``. The
    secondary term now ranges over ``[−g·|E|, S·|E|]`` (``Σ q·x ∈ [0, S·|E|]``
    and ``−g·Σ z ∈ [−g·|E|, 0]``), so one extra formed game (worth ``W``) still
    dominates any change in it and the argmax stays lexicographic. Status
    labeling follows Req 9.4; a FEASIBLE bound is the full weighted objective
    bound, and the Evaluator recomputes the Dynamic_Objective regardless.
    """
    model = b5.model
    W = (S + g) * n_edges + 1
    info["W"] = W

    model.maximize(
        W * sum(b5.primary_terms()) + b5.secondary_terms() - g * b5.churn_terms()
    )
    status = solver.solve(model)
    info["status"] = solver.status_name(status)
    info["stage_status"] = [solver.status_name(status)]
    label = _label_for_status(status)
    info["label"] = label

    if label in ("exact", "non-exact"):
        info["bound"] = (
            float(solver.best_objective_bound) if label == "non-exact" else None
        )
        raw = b5.extract_assignment(solver)
    else:
        info["bound"] = None
        raw = ()
    return raw, info


# --------------------------------------------------------------------------- #
# Weighted_Variant solve (Req 9.12) — task 14.3.
# --------------------------------------------------------------------------- #
def solve_weighted_variant(
    inst: Instance, graph: EligibilityGraph
) -> tuple[Assignment, SolverInfo]:
    """Solve the Weighted_Variant Z_β in a single CP-SAT solve (Req 9.12).

    The Weighted_Variant is the explicitly **non-lexicographic** objective
    ``Z_β = Σ y + β·Σ (1 − c)·x`` with ``β = config.beta``; it is used only for
    the β sensitivity study on Small_Instances (Req 14.1(ii)) and deliberately
    blends the two levels with weight β instead of ordering them. The solve
    reuses the static B5 model (:class:`_B5Model`) — same variables and
    constraints — and maximizes the integer-scaled objective
    ``Σ S·y + Σ w·x`` with ``w[e] = round(β·(1 − c[e])·S)``
    (:meth:`_B5Model.weighted_variant_terms`), which equals ``S·Z_β`` up to a
    per-edge rounding error ≤ ``1/(2S)``. There is no dominating weight ``W`` and
    no second stage; ``β = 0`` reduces the objective to formation only.

    CP-SAT parameters are validated before the solve (Req 9.11). The returned
    :data:`SolverInfo` records ``objective = "weighted_variant"``, ``beta``, and
    ``S`` (vs ``"lexicographic"`` for every other B5 run). Status labeling
    follows Req 9.4; a FEASIBLE bound is a scaled Z_β value and is recorded
    divided by ``S``. The reported objective is recomputed by the Evaluator from
    the returned assignment (Req 9.2), so no scaled solver value is returned.
    """
    _validate_params(inst.config)

    b5 = _B5Model(inst, graph)
    S = b5.S
    beta = float(inst.config.beta)

    solver = cp_model.CpSolver()
    params_record = _apply_params(solver, inst.config)

    info: SolverInfo = {
        "objective": "weighted_variant",
        "beta": beta,
        "encoding": "weighted",
        "S": S,
        "W": None,
        "params": params_record,
    }

    model = b5.model
    model.maximize(b5.weighted_variant_terms(beta))
    status = solver.solve(model)
    info["status"] = solver.status_name(status)
    info["stage_status"] = [solver.status_name(status)]
    label = _label_for_status(status)
    info["label"] = label

    if label == "exact":
        info["bound"] = None
        raw = b5.extract_assignment(solver)
    elif label == "non-exact":
        # FEASIBLE bound is a scaled Z_β value; record it divided by S (Req 9.4).
        info["bound"] = float(solver.best_objective_bound) / float(S)
        raw = b5.extract_assignment(solver)
    else:
        info["bound"] = None
        raw = ()
    return raw, info


# --------------------------------------------------------------------------- #
# core + match (base.Core contract) — static B5 (task 14.1).
# --------------------------------------------------------------------------- #
def _core(
    inst: Instance, graph: EligibilityGraph
) -> tuple[Assignment, Any, Optional[Mapping[str, Any]]]:
    """B5 ``core`` for :func:`engine.methods.base.make_match` (static solve).

    Returns ``(raw, reported_obj, solver_info)`` where ``reported_obj`` is
    ``None`` because the Evaluator (run by the wrapper) is the single source of
    the reported objective (Req 9.2). The wrapper short-circuits empty-``P`` /
    empty-``G`` instances before calling this, so ``core`` always sees at least
    one Player and one Game.
    """
    raw, info = solve_static(inst, graph)
    return raw, None, info


_core.method_id = "B5"  # type: ignore[attr-defined]


# The registry resolves "B5" to engine.methods.b5_exact:match (Req 1.6).
from engine.methods.base import make_match  # noqa: E402  (after _core is defined)

match = make_match(_core)
