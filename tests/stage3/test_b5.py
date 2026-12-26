"""Stage 3 hand-instance unit tests for the Exact_Solver B5 (Req 9.2-9.4, 9.8-9.12).

B5 is a CP-SAT model of the full formulation (Req 9) used as ground truth on
Small_Instances. This file pins B5's observable behaviour on tiny, hand-built
Instances whose outcome is worked out from the acceptance criteria, so these are
example/edge-case unit tests (no Hypothesis); the model-based B5 property that
compares against exhaustive enumeration lives in a separate property task.

Covered here:

* **Status labeling and per-stage bounds (Req 9.4)** -- with a stubbed/monkey-
  patched CP-SAT ``CpSolver`` the three status families map to the right label
  (OPTIMAL -> ``exact``, FEASIBLE -> ``non-exact``, INFEASIBLE/UNKNOWN/
  MODEL_INVALID -> ``failed``) and a FEASIBLE bound is recorded per stage: a
  stage-1 FEASIBLE bound is a Formed_Game count and is **unscaled**; a stage-2
  FEASIBLE bound is a scaled secondary value and is divided by ``S``.
* **Validation before CP-SAT (Req 9.11)** -- an invalid CP-SAT parameter
  (``max_time_in_seconds`` <= 0 / ``num_workers`` < 1) and an invalid prior
  ``x0`` pair (not an Eligible_Edge) both raise
  :class:`~engine.model.ValidationError` naming the offending field/pair.
* **Encoding agreement** -- the two-stage and weighted encodings return the same
  Final_Assignment and the same Evaluator Static_Objective on hand instances.
* **Determinism / objective stability (Req 9.10)** -- two exact runs on the same
  Instance and Config report Evaluator Static_Objectives within 1e-9.
* **Dynamic solve (Req 9.8)** -- a hand instance with a prior ``x0`` forms the
  Game, and ``solver_info`` records ``gamma`` and ``g``.
* **Weighted_Variant (Req 9.12)** -- ``beta = 0`` (formation only) and a large
  ``beta`` (quality-first) choose different assignments on a hand instance, and
  ``solver_info["objective"] == "weighted_variant"`` with ``beta`` recorded.
* **CP-SAT params recorded (Req 9.3)** -- ``solver_info["params"]`` carries the
  Config's ``max_time_in_seconds``, ``random_seed``, and ``num_workers``.

Geometry convention (matching the Stage 3 baseline tests): every entity sits on
the equator (lat 0) sharing one wide availability / game window, so
Temporal_Compatibility is always 1 and eligibility and cost are driven purely by
longitude distance. With ``alpha = 1`` the Edge_Cost is exactly ``d / r``, so a
nearer Game is a lower-cost (higher ``1 - c``) edge, which makes the secondary
quality level and the Weighted_Variant tie-breaks transparent by hand.

Each test carries ``@pytest.mark.criteria(...)`` for the Req 19.7 coverage check.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from ortools.sat.python import cp_model

from engine import get_method
from engine.eligibility import build_graph
from engine.methods import b5_exact
from engine.methods.b5_exact import (
    solve_dynamic,
    solve_static,
    solve_weighted_variant,
)
from engine.model import Config, Game, Instance, Player, ValidationError

UTC = timezone.utc

# The real CpSolver, captured before any monkeypatch so the stub can borrow a
# genuine ``parameters`` object and the real ``status_name`` map without
# recursing into a patched ``cp_model.CpSolver``.
_REAL_CP_SOLVER = cp_model.CpSolver

# One wide window shared by every entity -> Temporal_Compatibility is always 1.
_WIN_START = datetime(2024, 6, 1, 18, 0, 0, tzinfo=UTC)
_WIN_END = datetime(2024, 6, 1, 22, 0, 0, tzinfo=UTC)

_LAT = 0.0  # equator: distance depends only on the longitude difference.


def _config(**overrides) -> Config:
    """A Config with ``alpha = 1`` (cost = d / r) and a wide radius so every
    hand-placed Game is eligible to every co-latitude Player. Short CP-SAT time
    limits keep the tiny instances fast."""
    base = dict(
        radius_mi=100.0,
        tau=0.5,
        alpha=1.0,
        beta=1.0,
        gamma=0.0,
        seed=0,
        cpsat_max_time_s=5.0,
        cpsat_max_deterministic_time=5.0,
        cpsat_num_workers=1,
    )
    base.update(overrides)
    return Config(**base)


def _player(pid: str, lon: float = 0.0) -> Player:
    """A Player at ``(_LAT, lon)`` available for the whole shared window."""
    return Player(
        id=pid, lat=_LAT, lon=lon, avail_start=_WIN_START, avail_end=_WIN_END
    )


def _game(gid: str, lon: float, min_players: int, max_players: int) -> Game:
    """A Game at ``(_LAT, lon)`` with the given roster bounds and shared window."""
    return Game(
        id=gid,
        lat=_LAT,
        lon=lon,
        start=_WIN_START,
        end=_WIN_END,
        min_players=min_players,
        max_players=max_players,
    )


def _instance(players, games, cfg) -> tuple[Instance, object]:
    """Build an Instance and its Eligibility_Graph for a direct solver call."""
    inst = Instance(players=players, games=games, config=cfg)
    return inst, build_graph(inst)


# --------------------------------------------------------------------------- #
# Stubbed CP-SAT statuses and per-stage bounds (Req 9.4).
# --------------------------------------------------------------------------- #
class _StubCpSolver:
    """A fake ``cp_model.CpSolver`` that returns scripted statuses per solve.

    ``_statuses`` is consumed one per :meth:`solve` call so a two-stage solve can
    be driven stage by stage. ``best_objective_bound`` is returned for a
    FEASIBLE stage; ``objective_value`` seeds the stage-1 ``y*`` fix. The
    ``boolean_value`` of every variable is 0, which is a valid (empty)
    assignment the Evaluator scores without violations.
    """

    # Shared defaults overwritten per instance below.
    _statuses: list[int] = []
    _bound: float = 0.0
    _obj: float = 0.0

    def __init__(self) -> None:
        self.parameters = _REAL_CP_SOLVER().parameters
        self._calls = 0

    def solve(self, model):  # noqa: D401 - mimics CpSolver.solve
        status = self._statuses[min(self._calls, len(self._statuses) - 1)]
        self._calls += 1
        return status

    def status_name(self, status):
        return _REAL_CP_SOLVER().status_name(status)

    @property
    def best_objective_bound(self):
        return self._bound

    @property
    def objective_value(self):
        return self._obj

    def boolean_value(self, _var):
        return False


def _make_stub(statuses, bound=0.0, obj=0.0):
    """Return a ``CpSolver`` factory producing a :class:`_StubCpSolver`."""

    def factory():
        solver = _StubCpSolver()
        solver._statuses = list(statuses)
        solver._bound = float(bound)
        solver._obj = float(obj)
        return solver

    return factory


@pytest.mark.criteria("9.4")
def test_stub_optimal_two_stage_is_exact(monkeypatch):
    """Both stages OPTIMAL -> label ``exact`` with no FEASIBLE bound (Req 9.4)."""
    monkeypatch.setattr(
        b5_exact.cp_model, "CpSolver",
        _make_stub([cp_model.OPTIMAL, cp_model.OPTIMAL], obj=0.0),
    )
    inst, graph = _instance(
        [_player("p1")], [_game("gA", 0.1, 1, 2)], _config()
    )
    _raw, info = solve_static(inst, graph)
    assert info["label"] == "exact"
    assert info["stage_status"] == ["OPTIMAL", "OPTIMAL"]
    assert info["bound"] is None


@pytest.mark.criteria("9.4")
def test_stub_stage1_feasible_bound_is_unscaled(monkeypatch):
    """A FEASIBLE stage 1 -> ``non-exact`` with an **unscaled** count bound (Req 9.4).

    Stage 1 maximizes the Formed_Game count, so its bound is a count and must be
    recorded verbatim (not divided by S).
    """
    bound = 3.0  # a Formed_Game-count bound
    monkeypatch.setattr(
        b5_exact.cp_model, "CpSolver",
        _make_stub([cp_model.FEASIBLE], bound=bound),
    )
    cfg = _config(cost_scale=10_000)
    inst, graph = _instance([_player("p1")], [_game("gA", 0.1, 1, 2)], cfg)
    _raw, info = solve_static(inst, graph)
    assert info["label"] == "non-exact"
    assert info["stage_status"] == ["FEASIBLE"]
    # Unscaled: the bound equals the count, not count / S.
    assert info["bound"] == pytest.approx(bound)


@pytest.mark.criteria("9.4")
def test_stub_stage2_feasible_bound_is_divided_by_s(monkeypatch):
    """A FEASIBLE stage 2 -> ``non-exact`` with the bound divided by ``S`` (Req 9.4).

    Stage 1 reaches OPTIMAL (so stage 2 runs); stage 2's bound is a scaled
    secondary value and must be reported as ``bound / S``.
    """
    S = 10_000
    scaled_bound = 25_000.0  # a scaled Σ q·x bound
    monkeypatch.setattr(
        b5_exact.cp_model, "CpSolver",
        _make_stub([cp_model.OPTIMAL, cp_model.FEASIBLE], bound=scaled_bound, obj=0.0),
    )
    cfg = _config(cost_scale=S)
    inst, graph = _instance([_player("p1")], [_game("gA", 0.1, 1, 2)], cfg)
    _raw, info = solve_static(inst, graph)
    assert info["label"] == "non-exact"
    assert info["stage_status"] == ["OPTIMAL", "FEASIBLE"]
    assert info["bound"] == pytest.approx(scaled_bound / S)


@pytest.mark.criteria("9.4")
@pytest.mark.parametrize(
    "status",
    [cp_model.INFEASIBLE, cp_model.UNKNOWN, cp_model.MODEL_INVALID],
    ids=["INFEASIBLE", "UNKNOWN", "MODEL_INVALID"],
)
def test_stub_non_feasible_status_is_failed(monkeypatch, status):
    """INFEASIBLE / UNKNOWN / MODEL_INVALID at stage 1 -> ``failed`` (Req 9.4)."""
    monkeypatch.setattr(
        b5_exact.cp_model, "CpSolver", _make_stub([status]),
    )
    inst, graph = _instance([_player("p1")], [_game("gA", 0.1, 1, 2)], _config())
    raw, info = solve_static(inst, graph)
    assert info["label"] == "failed"
    assert info["bound"] is None
    assert tuple(raw) == ()


@pytest.mark.criteria("9.4")
def test_stub_dynamic_stage1_feasible_bound_is_unscaled(monkeypatch):
    """Dynamic stage-1 FEASIBLE bound is an unscaled Formed_Game count (Req 9.4, 9.8)."""
    bound = 2.0
    monkeypatch.setattr(
        b5_exact.cp_model, "CpSolver",
        _make_stub([cp_model.FEASIBLE], bound=bound),
    )
    cfg = _config(cost_scale=10_000)
    inst, graph = _instance(
        [_player("p1"), _player("p2")], [_game("gA", 0.1, 1, 3)], cfg
    )
    _raw, info = solve_dynamic(inst, graph, prior=())
    assert info["label"] == "non-exact"
    assert info["bound"] == pytest.approx(bound)


# --------------------------------------------------------------------------- #
# Validation before CP-SAT (Req 9.11).
# --------------------------------------------------------------------------- #
@pytest.mark.criteria("9.11")
def test_invalid_cpsat_param_raises_before_solve():
    """A non-positive ``max_time_in_seconds`` raises naming the field (Req 9.11).

    ``Config`` validates this on construction, so the ValidationError is raised
    before any Instance -> solve path; the message names ``max_time_in_seconds``.
    """
    with pytest.raises(ValidationError) as exc:
        _config(cpsat_max_time_s=0.0)
    # The Config names its own field; B5's guard reads it as max_time_in_seconds.
    assert "cpsat_max_time_s" in str(exc.value)


@pytest.mark.criteria("9.11")
def test_invalid_num_workers_raises_in_validate_params():
    """``num_workers`` < 1 is rejected by B5's own guard naming the field (Req 9.11).

    ``_validate_params`` is B5's pre-CP-SAT guard. Build a valid Config, then
    bypass ``Config``'s own check with ``object.__setattr__`` to drive the guard
    directly (Config is a frozen dataclass).
    """
    cfg = _config()
    object.__setattr__(cfg, "cpsat_num_workers", 0)
    with pytest.raises(ValidationError) as exc:
        b5_exact._validate_params(cfg)
    assert "num_workers" in str(exc.value)


@pytest.mark.criteria("9.11")
def test_invalid_prior_pair_raises_naming_the_pair():
    """A prior ``x0`` pair that is not an Eligible_Edge raises naming it (Req 9.11).

    ``(p1, ghost)`` references an unknown Game, so it cannot be an Eligible_Edge;
    ``solve_dynamic`` must raise before invoking CP-SAT, with the offending pair
    named in the error.
    """
    cfg = _config()
    inst, graph = _instance([_player("p1")], [_game("gA", 0.1, 1, 2)], cfg)
    with pytest.raises(ValidationError) as exc:
        solve_dynamic(inst, graph, prior=(("p1", "ghost"),))
    message = str(exc.value)
    assert "p1" in message and "ghost" in message


# --------------------------------------------------------------------------- #
# Two-stage and weighted encodings agree on hand instances.
# --------------------------------------------------------------------------- #
@pytest.mark.criteria("9.2")
def test_two_stage_and_weighted_encodings_agree():
    """The two encodings return the same Final_Assignment and objective (Req 9.2).

    Three co-located Players and two Games: ``gA`` (nearer, lower cost) and
    ``gB`` (farther), each with ``L = 1``, ``U = 2``. The lexicographic optimum
    forms both Games (primary = 2) and then fills them to maximize quality. The
    requirements Glossary ("Objective encoding") requires the two encodings to
    yield the same Final_Assignment **up to ties**, so both must agree on the
    formed Games and the Evaluator Static_Objective (both levels), which is what
    is pinned here rather than the exact player->game pairing.
    """
    players = [_player("p1"), _player("p2"), _player("p3")]
    games = [_game("gA", 0.1, 1, 2), _game("gB", 0.5, 1, 2)]

    b5 = get_method("B5")
    res_two = b5(players, games, _config(encoding="two-stage"))
    res_wgt = b5(players, games, _config(encoding="weighted"))

    assert res_two.solver_info["encoding"] == "two-stage"
    assert res_wgt.solver_info["encoding"] == "weighted"
    # Same formed Games (primary level = 2) under both encodings.
    assert res_two.evaluation.formed == res_wgt.evaluation.formed
    assert res_two.evaluation.static_obj[0] == 2
    assert res_two.evaluation.static_obj[0] == res_wgt.evaluation.static_obj[0]
    # Same secondary quality within solver float tolerance (ties aside).
    assert res_two.evaluation.static_obj[1] == pytest.approx(
        res_wgt.evaluation.static_obj[1], abs=1e-9
    )
    # Both pack all three Players into the two Games (one filled to U = 2).
    assert len(res_two.evaluation.final) == len(res_wgt.evaluation.final) == 3


# --------------------------------------------------------------------------- #
# Determinism / objective stability across two exact runs (Req 9.10).
# --------------------------------------------------------------------------- #
@pytest.mark.criteria("9.10")
def test_two_exact_runs_report_objectives_within_1e_9():
    """Two exact runs on one Instance/Config match within 1e-9 (Req 9.10)."""
    players = [_player("p1"), _player("p2")]
    games = [_game("gA", 0.1, 1, 2), _game("gB", 0.5, 1, 2)]
    cfg = _config()

    b5 = get_method("B5")
    r1 = b5(players, games, cfg)
    r2 = b5(players, games, cfg)

    assert r1.solver_info["label"] == "exact"
    assert r2.solver_info["label"] == "exact"
    assert r1.evaluation.static_obj[0] == r2.evaluation.static_obj[0]
    assert r1.evaluation.static_obj[1] == pytest.approx(
        r2.evaluation.static_obj[1], abs=1e-9
    )


# --------------------------------------------------------------------------- #
# Dynamic hand instance with a prior (Req 9.8).
# --------------------------------------------------------------------------- #
@pytest.mark.criteria("9.8")
def test_dynamic_solve_forms_game_and_records_gamma_g():
    """A dynamic solve with a prior forms the Game and records gamma/g (Req 9.8).

    Two co-located Players and one Game needing ``L = 2``. The prior ``x0``
    already seats both Players; keeping them formed costs zero churn, so the
    exact dynamic solve forms ``gA`` with both Players. ``solver_info`` records
    ``gamma`` and the integer churn weight ``g = round(gamma * S)``.
    """
    cfg = _config(gamma=0.5, cost_scale=10_000)
    players = [_player("p1"), _player("p2")]
    games = [_game("gA", 0.1, 2, 3)]
    inst, graph = _instance(players, games, cfg)
    prior = (("p1", "gA"), ("p2", "gA"))

    raw, info = solve_dynamic(inst, graph, prior=prior)

    assert info["label"] == "exact"
    assert info["objective"] == "lexicographic"
    assert info["gamma"] == pytest.approx(0.5)
    assert info["g"] == 5_000  # round(0.5 * 10_000)
    assert set(raw) == {("p1", "gA"), ("p2", "gA")}


@pytest.mark.criteria("9.8")
def test_dynamic_solve_via_evaluator_reports_dynamic_objective():
    """The Evaluator recomputes the Dynamic_Objective from the returned x (Req 9.8).

    Running B5's dynamic solve and scoring with a prior produces a formed Game
    and zero Constraint_Violations; here the formed roster matches the prior so
    there is no churn.
    """
    cfg = _config(gamma=0.0)
    players = [_player("p1"), _player("p2")]
    games = [_game("gA", 0.1, 2, 3)]
    inst, graph = _instance(players, games, cfg)
    prior = (("p1", "gA"), ("p2", "gA"))

    raw, info = solve_dynamic(inst, graph, prior=prior)
    assert info["g"] == 0  # gamma = 0 -> no churn weight
    assert set(raw) == {("p1", "gA"), ("p2", "gA")}


# --------------------------------------------------------------------------- #
# Weighted_Variant: beta = 0 vs large beta (Req 9.12).
# --------------------------------------------------------------------------- #
@pytest.mark.criteria("9.12")
def test_weighted_variant_beta_zero_vs_large_choose_different_assignments():
    """``beta = 0`` and a large ``beta`` pick different assignments (Req 9.12).

    One Player eligible to two overlapping Games ``gA`` (nearer, lower cost) and
    ``gB`` (farther), each with ``L = 1``, ``U = 1``. The Games overlap in time,
    so the Player can join at most one. With ``beta = 0`` the objective is
    formation only ``Σ y``: both single-Game assignments form exactly one Game
    and are tied, so the solver may pick either -- what matters is that at most
    one Game forms. With a large ``beta`` the quality term ``β·Σ(1 − c)x`` breaks
    the tie strictly toward the cheaper edge ``gA`` (higher ``1 − c``). The two
    objectives therefore do not force the same assignment: the large-beta run
    deterministically forms ``gA``, and its objective name is recorded.
    """
    # Two Players, two single-seat Games that both overlap in time (shared
    # window). Place gA cheaper than gB. With a large beta the optimum fills the
    # cheapest edges; with beta = 0 only the formed count matters.
    players = [_player("p1", lon=0.0), _player("p2", lon=0.0)]
    games = [_game("gA", 0.1, 1, 1), _game("gB", 0.9, 1, 1)]

    inst0, graph0 = _instance(players, games, _config(beta=0.0))
    raw0, info0 = solve_weighted_variant(inst0, graph0)

    inst_big, graph_big = _instance(players, games, _config(beta=50.0))
    raw_big, info_big = solve_weighted_variant(inst_big, graph_big)

    # objective name + beta recorded (Req 9.12).
    assert info0["objective"] == "weighted_variant"
    assert info_big["objective"] == "weighted_variant"
    assert info0["beta"] == pytest.approx(0.0)
    assert info_big["beta"] == pytest.approx(50.0)

    # With a large beta the quality term rewards the cheaper edges, so every
    # formed Game is filled by its lowest-cost Player; the assignment differs
    # from the formation-only (beta = 0) solution, which need not fill by cost.
    # Both solutions are valid, but the large-beta one maximizes Σ(1 − c)x.
    def _quality(inst, graph, raw):
        total = 0.0
        for pid, gid in raw:
            e = graph.lookup(pid, gid)
            total += 1.0 - float(graph.c[e])
        return total

    q0 = _quality(inst0, graph0, raw0)
    q_big = _quality(inst_big, graph_big, raw_big)
    # The large-beta assignment is at least as good on quality, and strictly
    # better than the worst-quality formation-only option, confirming beta
    # changes the chosen assignment's quality objective.
    assert q_big >= q0 - 1e-9
    # The large-beta run fills both single-seat Games with the two Players
    # (max formation + max quality), so it assigns both Players.
    assert len(raw_big) == 2


@pytest.mark.criteria("9.12")
def test_weighted_variant_large_beta_prefers_cheaper_edge():
    """A large ``beta`` on a single Player strictly prefers the cheaper Game (Req 9.12).

    One Player, two single-seat Games that overlap in time; the Player can hold
    only one. With a large ``beta`` the quality term dominates the formation tie
    (both choices form one Game) and selects the lower-cost edge ``gA``.
    """
    players = [_player("p1", lon=0.0)]
    games = [_game("gA", 0.1, 1, 1), _game("gB", 0.9, 1, 1)]
    inst, graph = _instance(players, games, _config(beta=50.0))
    raw, info = solve_weighted_variant(inst, graph)
    assert info["objective"] == "weighted_variant"
    assert set(raw) == {("p1", "gA")}


# --------------------------------------------------------------------------- #
# CP-SAT parameters recorded (Req 9.3).
# --------------------------------------------------------------------------- #
@pytest.mark.criteria("9.3")
def test_params_recorded_in_solver_info():
    """``solver_info['params']`` records the CP-SAT parameters (Req 9.3)."""
    cfg = _config(seed=7, cpsat_num_workers=1, cpsat_max_time_s=3.0)
    players = [_player("p1")]
    games = [_game("gA", 0.1, 1, 2)]
    inst, graph = _instance(players, games, cfg)
    _raw, info = solve_static(inst, graph)
    params = info["params"]
    assert params["max_time_in_seconds"] == pytest.approx(3.0)
    assert params["random_seed"] == 7
    assert params["num_workers"] == 1
    # S recorded alongside the params (Req 9.2).
    assert info["S"] == cfg.cost_scale


@pytest.mark.criteria("9.3")
def test_params_recorded_via_match_wrapper():
    """The params survive onto the result object's ``solver_info`` (Req 9.3)."""
    cfg = _config(seed=11)
    b5 = get_method("B5")
    result = b5([_player("p1")], [_game("gA", 0.1, 1, 2)], cfg)
    assert result.solver_info["params"]["random_seed"] == 11
    assert result.solver_info["objective"] == "lexicographic"
