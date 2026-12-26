"""S9 recovery mechanism competitors (task 17).

Covers LQ-Greedy, CPSAT and Rolling: determinism, feasibility, the shared
time-zero static assignment, frozen-pair preservation, donor viability, the
reduced working model, solver trace and status aggregation, rolling grid
resolution, and the pending/development/final id split. Hand-built explicit-edge
states give exact expectations; the two fixed generator instances give end-to-end
Simulator runs. No experiment seed (1400+) is used.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import pickle
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from engine import DynamicState, Event, build_graph, evaluate, get_method
from engine.methods import registry
from engine.methods import s9_recovery_competitors as comp
from engine.methods.dynamic_base import make_baseline_handler
from engine.methods.registry import (
    S9_ALL_PENDING_FREEZE_IDS,
    S9_DEVELOPMENT_ONLY_IDS,
    S9_DEVELOPMENT_RECOVERY_IDS,
    S9_RECOVERY_COMPETITOR_IDS,
    S9_ROLLING_GRID_IDS,
    UnknownMethodError,
)
from engine.methods.s9_pending_freeze import NotFrozenError
from engine.methods.s9_recovery import (
    S9_RECOVERY_HANDLER_TARGETS,
    resolve_handler,
)
from engine.model import Config, Game, Instance, Player
from engine.timeutil import to_engine_time
from evaluation import simulator as sim
from evaluation.s9 import config as s9_config
from evaluation.s9.amendment_guard import (
    AmendmentError,
    assert_no_development_only_ids,
    rolling_constants_sha256,
)
from evaluation.s9.recovery_audit import audit_sim_run
from tests.s9.capture_v3_golden_fixtures import _fixed_instances

UTC = timezone.utc
BASE = datetime(2024, 6, 1, 18, 0, 0, tzinfo=UTC)
ROOT = Path(__file__).resolve().parents[2]
SELECTION_RECORD = (
    ROOT
    / "evaluation"
    / "s9_development"
    / "candidate_selection_freeze_20261204T014526Z.json"
)
FROZEN_DIGESTS = ROOT / "evaluation" / "s9_development" / "frozen_digests.json"
DEV_STATIC_TARGET = "engine.methods.s9_v4_local_search:match"


# ---------------------------------------------------------------------------
# Hand-built explicit-edge states
# ---------------------------------------------------------------------------
def at(hours: float = 0.0) -> datetime:
    return BASE + timedelta(hours=hours)


def ts(hours: float = 0.0) -> int:
    return to_engine_time(at(hours), "t", "t")


def player(pid: str) -> Player:
    return Player(id=pid, lat=0.0, lon=0.0, avail_start=at(-24), avail_end=at(48))


def game(gid: str, start_h: float, lo: int, hi: int) -> Game:
    return Game(
        id=gid,
        lat=0.0,
        lon=0.0,
        start=at(start_h),
        end=at(start_h + 1.0),
        min_players=lo,
        max_players=hi,
    )


def config(seed: int = 0) -> Config:
    return Config(
        radius_mi=100.0, tau=0.5, alpha=0.5, beta=0.0, gamma=0.0, seed=seed
    )


def make_state(
    games,
    edges,
    assignment,
    *,
    players=None,
    arrival=None,
    ineligible=(),
) -> DynamicState:
    pids = players or sorted({p for p, _ in edges})
    inst = Instance(
        players=tuple(player(p) for p in pids),
        games=tuple(games),
        config=config(),
        explicit_edges=frozenset(edges),
    )
    return DynamicState(
        instance=inst,
        graph=build_graph(inst),
        assignment=set(assignment),
        ineligible=set(ineligible),
        arrival_s=dict(arrival or {}),
    )


def cancel(pid: str, hours: float) -> Event:
    return Event(time_s=ts(hours), kind="cancel", entity_id=pid)


def arrive(pid: str, hours: float) -> Event:
    return Event(time_s=ts(hours), kind="arrive_player", entity_id=pid)


def scenario_recover():
    """A (L2) loses p1; p5, p6 are free and eligible; B is formed at L."""
    games = [game("A", 4, 2, 3), game("B", 8, 2, 3)]
    edges = (
        [("p1", "A"), ("p2", "A"), ("p3", "B"), ("p4", "B")]
        + [("p5", "A"), ("p5", "B"), ("p6", "A")]
    )
    assignment = {("p1", "A"), ("p2", "A"), ("p3", "B"), ("p4", "B")}
    return games, edges, assignment


def scenario_frozen():
    """Adds a kicked-off, unformed, frozen game F holding two players."""
    games, edges, assignment = scenario_recover()
    games = games + [game("F", 0.5, 3, 4)]
    edges = edges + [
        ("p7", "F"), ("p7", "B"), ("p8", "F"), ("p9", "F"), ("p9", "A"),
    ]
    assignment = assignment | {("p7", "F"), ("p8", "F"), ("p7", "B")}
    return games, edges, assignment


def handler_for(spec: str, method_id: str | None = None, **kwargs):
    method_id = method_id or f"S9D-Recovery-{spec}"
    return comp.make_competitor_handler(method_id, spec, config())


@pytest.fixture(autouse=True)
def _clean_trace():
    comp.reset_solver_trace(config_id="T", method="t", seed=0)
    yield
    comp.reset_solver_trace()


def handle(spec: str, state: DynamicState, event: Event, **kwargs):
    handler = handler_for(spec, **kwargs)
    return handler, handler.handle(state, event)


# ---------------------------------------------------------------------------
# LQ-Greedy
# ---------------------------------------------------------------------------
@pytest.mark.criteria("7.1", "11.17")
def test_lq_greedy_repairs_after_b3_direct_effect():
    games, edges, assignment = scenario_recover()
    state = make_state(games, edges, assignment)
    handler, rec = handle("LQ-Greedy", state, cancel("p1", 1))
    assert state.assignment == {("p2", "A"), ("p5", "A"), ("p3", "B"), ("p4", "B")}
    assert rec.accepted and rec.reason is None
    assert rec.added == {("p5", "A")}
    assert rec.removed == {("p1", "A")}
    # n_end/recovered_at_s reflect the final roster, like the Proposed handler.
    assert rec.per_game == (("A", 2, 1, 2, ts(1)),)
    assert rec.n_end == 2 and rec.recovered_at_s == ts(1)
    assert handler.last_repair_counters["commits"] == 1


@pytest.mark.criteria("7.1", "13.4")
def test_lq_greedy_deterministic():
    games, edges, assignment = scenario_frozen()
    results = []
    for _ in range(2):
        state = make_state(games, edges, assignment)
        _, rec = handle("LQ-Greedy", state, cancel("p1", 1))
        results.append(
            (frozenset(state.assignment), dataclasses.replace(rec, wall_s=0.0))
        )
    assert results[0] == results[1]


@pytest.mark.criteria("7.1", "13.2")
def test_lq_greedy_frozen_pairs_preserved():
    games, edges, assignment = scenario_frozen()
    state = make_state(games, edges, assignment)
    frozen_before = {p for p in state.assignment if p[1] == "F"}
    _, rec = handle("LQ-Greedy", state, cancel("p1", 1))
    assert {p for p in state.assignment if p[1] == "F"} == frozen_before
    # p9 is free and eligible to the frozen unformed game F but never added.
    assert ("p9", "F") not in state.assignment
    assert all(gid != "F" for _pid, gid in rec.added | rec.removed)


@pytest.mark.criteria("7.1", "11.24")
def test_lq_greedy_donor_never_below_L():
    # Surplus donor (B at L+1) may donate and stays at L.
    games = [game("A", 4, 2, 3), game("B", 8, 2, 3)]
    edges = [
        ("p1", "A"), ("p2", "A"), ("p3", "B"), ("p4", "B"), ("p5", "B"), ("p5", "A"),
    ]
    start = {("p1", "A"), ("p2", "A"), ("p3", "B"), ("p4", "B"), ("p5", "B")}
    state = make_state(games, edges, start)
    handle("LQ-Greedy", state, cancel("p1", 1))
    assert ("p5", "A") in state.assignment and ("p5", "B") not in state.assignment
    assert sum(1 for _p, g in state.assignment if g == "B") == 2  # == L

    # A donor at exactly L is protected: nothing moves, A stays unformed.
    start = {("p1", "A"), ("p2", "A"), ("p3", "B"), ("p5", "B")}
    edges = [
        ("p1", "A"), ("p2", "A"), ("p3", "B"), ("p5", "B"), ("p5", "A"),
    ]
    state = make_state(games, edges, start)
    handle("LQ-Greedy", state, cancel("p1", 1))
    assert sum(1 for _p, g in state.assignment if g == "B") == 2
    assert sum(1 for _p, g in state.assignment if g == "A") == 1


@pytest.mark.criteria("7.1", "11.22")
def test_lq_greedy_unavailable_players_not_moved():
    games = [game("A", 4, 2, 3), game("B", 8, 2, 3)]
    edges = [
        ("p1", "A"), ("p2", "A"), ("p3", "B"), ("p4", "B"), ("p5", "B"),
        ("p5", "A"), ("p6", "A"),
    ]
    start = {("p1", "A"), ("p2", "A"), ("p3", "B"), ("p4", "B"), ("p5", "B")}
    # p5 (a surplus donor) is ineligible and p6 (free) has not arrived yet.
    state = make_state(
        games,
        edges,
        start,
        ineligible={"p5"},
        arrival={"p6": ts(3)},
    )
    handle("LQ-Greedy", state, cancel("p1", 1))
    assert ("p5", "B") in state.assignment and ("p5", "A") not in state.assignment
    assert not any(p == "p6" for p, _g in state.assignment)


@pytest.mark.criteria("7.1", "11.17")
def test_lq_greedy_failed_fill_rolls_back_state_keeps_audit():
    # A needs 2 more players after the cancel but only p5 is eligible.
    games = [game("A", 4, 3, 4), game("B", 8, 2, 3)]
    edges = [
        ("p1", "A"), ("p2", "A"), ("p3", "A"), ("p4", "B"), ("p6", "B"),
        ("p5", "A"),
    ]
    start = {("p1", "A"), ("p2", "A"), ("p3", "A"), ("p4", "B"), ("p6", "B")}
    state = make_state(games, edges, start)
    handler, rec = handle("LQ-Greedy", state, cancel("p1", 1))
    # Two players remain; p5 would be a third (target reaches 3 = L): fills.
    assert sum(1 for _p, g in state.assignment if g == "A") == 3

    # Make the fill impossible: p5 cannot join (no edge) -> failed fill.
    edges_no = [e for e in edges if e != ("p5", "A")] + [("p5", "B")]
    state = make_state(games, edges_no, start)
    handler, rec = handle("LQ-Greedy", state, cancel("p1", 1))
    assert {p for p in state.assignment if p[1] == "A"} == {("p2", "A"), ("p3", "A")}
    assert rec.added == frozenset()
    fills = [e for e in handler.audit_events if e["record_type"] == "fill"]
    assert fills and all(not f["successful"] for f in fills)
    assert handler.last_repair_counters["commits"] == 0
    assert handler.last_repair_counters["failed_fills"] >= 1


# ---------------------------------------------------------------------------
# CPSAT
# ---------------------------------------------------------------------------
@pytest.mark.criteria("7.2", "11.23")
def test_cpsat_reoptimizes_after_cancellation_and_traces_solve():
    games, edges, assignment = scenario_recover()
    state = make_state(games, edges, assignment)
    handler, rec = handle("CPSAT", state, cancel("p1", 1))
    roster = {g: {p for p, gg in state.assignment if gg == g} for g in ("A", "B")}
    assert roster["A"] >= {"p2"} and len(roster["A"]) >= 2
    assert "p1" not in roster["A"]
    trace = comp.solver_trace()
    assert len(trace) == 1
    row = trace[0]
    assert tuple(row) == comp.SOLVER_TRACE_COLUMNS
    assert row["method"] == "S9D-Recovery-CPSAT"
    assert row["event_index"] == 0 and row["event_kind"] == "cancel"
    assert row["solver_status"] == "OPTIMAL" and row["exact_label"] == "exact"
    assert row["reason"] == "optimal_applied" and row["applied"] is True
    assert row["H"] is None and row["Delta"] is None
    assert rec.recovered_at_s == ts(1)


@pytest.mark.criteria("7.2", "13.4")
def test_cpsat_deterministic_fixed_seed():
    games, edges, assignment = scenario_frozen()
    outcomes = []
    for _ in range(2):
        comp.reset_solver_trace(config_id="T", method="m", seed=0)
        state = make_state(games, edges, assignment)
        handle("CPSAT", state, cancel("p1", 1))
        outcomes.append(frozenset(state.assignment))
    assert outcomes[0] == outcomes[1]


@pytest.mark.criteria("7.2", "13.2")
def test_cpsat_frozen_pairs_unchanged():
    games, edges, assignment = scenario_frozen()
    state = make_state(games, edges, assignment)
    frozen_before = {p for p in state.assignment if p[1] == "F"}
    _, rec = handle("CPSAT", state, cancel("p1", 1))
    assert {p for p in state.assignment if p[1] == "F"} == frozen_before
    assert all(gid != "F" for _pid, gid in rec.added | rec.removed)


@pytest.mark.criteria("7.2", "11.24")
def test_cpsat_donor_protection_constraint_holds():
    games, edges, assignment = scenario_recover()
    state = make_state(games, edges, assignment)
    event = cancel("p1", 1)
    handler = handler_for("CPSAT")
    direct = make_baseline_handler("B3")
    direct.handle(state, event)
    plan = comp._ReoptPlan(state, frozenset(), frozenset(), frozenset({"p1"}))
    # B is formed after the direct effect and not fixed -> protected; A is not.
    assert plan.protect == {"B"}
    from ortools.sat.python import cp_model

    model = comp._ReoptModel(state.instance, state.graph, plan)
    j_b = state.graph.game_ids.index("B")
    model.model.add(model.y[j_b] == 0)  # forcing B unformed must be infeasible
    solver = cp_model.CpSolver()
    model.model.maximize(sum(model.primary_terms()))
    assert solver.solve(model.model) == cp_model.INFEASIBLE
    assert handler.mechanism_class == "CPSAT"


@pytest.mark.criteria("7.2", "11.22")
def test_cpsat_unformed_fixed_game_excluded_model_conflict_free(monkeypatch):
    games, edges, assignment = scenario_frozen()
    state = make_state(games, edges, assignment)
    seen = {}
    original = comp._ReoptModel.__init__

    def spy(self, inst, graph, plan):
        seen["games"] = {g.id for g in inst.games}
        seen["plan"] = plan
        original(self, inst, graph, plan)

    monkeypatch.setattr(comp._ReoptModel, "__init__", spy)
    handle("CPSAT", state, cancel("p1", 1))
    plan = seen["plan"]
    assert plan.excluded == {"F"} and "F" not in seen["games"]
    assert plan.holders == {"p7", "p8"}
    row = comp.solver_trace()[0]
    # Conflict-free: the solve is optimal, never infeasible, and F is verbatim.
    assert row["solver_status"] == "OPTIMAL" and row["applied"] is True
    assert {p for p in state.assignment if p[1] == "F"} == {("p7", "F"), ("p8", "F")}
    # The holder's pair on the other game is fixed to its direct-effect value.
    assert ("p7", "B") in state.assignment


@pytest.mark.criteria("7.2", "11.22")
def test_cpsat_unavailable_player_not_readded():
    games, edges, assignment = scenario_recover()
    edges = edges + [("p1", "B"), ("p9", "A"), ("p9", "B")]
    state = make_state(games, edges, assignment, arrival={"p9": ts(5)})
    handle("CPSAT", state, cancel("p1", 1))
    assert not any(p in {"p1", "p9"} for p, _g in state.assignment)


def _wrap_two_stage(monkeypatch, *, label, status, bound=None, raw=None):
    original = comp._solve_two_stage

    def fake(b5, solver, info, S):
        real_raw, real_info = original(b5, solver, info, S)
        real_info = dict(real_info)
        real_info.update({"label": label, "status": status, "bound": bound})
        return (real_raw if raw is None else raw), real_info

    monkeypatch.setattr(comp, "_solve_two_stage", fake)


@pytest.mark.criteria("7.2", "13.7")
def test_cpsat_status_optimal_feasible_failed_mapping(monkeypatch):
    games, edges, assignment = scenario_recover()

    _wrap_two_stage(monkeypatch, label="non-exact", status="FEASIBLE", bound=1.5)
    state = make_state(games, edges, assignment)
    handle("CPSAT", state, cancel("p1", 1))
    row = comp.solver_trace()[-1]
    assert (row["solver_status"], row["exact_label"], row["stage_status"]) == (
        "FEASIBLE", "non_exact", "non_exact",
    )
    assert row["reason"] == "feasible_non_exact_applied" and row["applied"] is True
    assert row["solver_bound"] == 1.5

    comp.reset_solver_trace(config_id="T", method="m", seed=0)
    _wrap_two_stage(monkeypatch, label="failed", status="INFEASIBLE", raw=())
    state = make_state(games, edges, assignment)
    handle("CPSAT", state, cancel("p1", 1))
    row = comp.solver_trace()[-1]
    assert row["solver_status"] == "INFEASIBLE" and row["applied"] is False
    assert row["reason"] == "solver_failed_post_direct_retained"
    assert row["exact_label"] == "failed" and row["solver_bound"] is None
    # The post-direct-effect assignment is retained unchanged.
    assert state.assignment == {("p2", "A"), ("p3", "B"), ("p4", "B")}

    comp.reset_solver_trace(config_id="T", method="m", seed=0)

    def boom(*_a, **_k):
        raise RuntimeError("construction error")

    monkeypatch.setattr(comp, "_solve_two_stage", boom)
    state = make_state(games, edges, assignment)
    handle("CPSAT", state, cancel("p1", 1))
    row = comp.solver_trace()[-1]
    assert row["solver_status"] == "CONSTRUCTION_ERROR"
    assert row["reason"] == "solver_failed_post_direct_retained"
    assert state.assignment == {("p2", "A"), ("p3", "B"), ("p4", "B")}


@pytest.mark.criteria("7.2", "13.7")
def test_multi_solve_status_aggregation():
    def row(reason):
        return {"reason": reason}

    agg = comp.aggregate_solver_trace
    assert agg([])["exact_label"] == "not_applicable"
    assert agg([row("no_solve_attempted")])["solver_status"] == ""
    out = agg([row("optimal_applied")] * 3)
    assert (out["solver_status"], out["exact_label"], out["excluded"]) == (
        "OPTIMAL", "exact", False,
    )
    out = agg([row("optimal_applied"), row("feasible_non_exact_applied")])
    assert (out["solver_status"], out["exact_label"], out["excluded"]) == (
        "FEASIBLE", "non_exact", False,
    )
    out = agg(
        [row("optimal_applied"), row("solver_failed_post_direct_retained")]
    )
    assert out["excluded"] is True and out["exact_label"] == "failed"
    # Timeout and worker-error markers are not solves and give no raw status.
    out = agg([row("timeout"), row("worker_error")])
    assert out["n_solves"] == 0 and out["solver_bound"] is None
    assert agg([row("optimal_applied")])["solver_bound"] is None


@pytest.mark.criteria("7.2", "13.7")
def test_cpsat_arrival_makes_no_solve():
    games, edges, assignment = scenario_recover()
    state = make_state(games, edges, assignment, arrival={"p5": ts(1)})
    _, rec = handle("CPSAT", state, arrive("p5", 1))
    assert comp.solver_trace() == []
    # The direct effect alone: p5 joins every open eligible non-overlapping game.
    assert {("p5", "A"), ("p5", "B")} <= state.assignment
    assert rec.added == {("p5", "A"), ("p5", "B")}
    rows = comp.finalize_solver_trace("S9D-Recovery-CPSAT")
    assert [r["reason"] for r in rows] == ["no_solve_attempted"]
    assert rows[0]["event_index"] is None and rows[0]["solver_status"] is None
    # LQ-Greedy never writes a solver row.
    assert comp.finalize_solver_trace("S9D-Recovery-LQ-Greedy") == []


@pytest.mark.criteria("7.2")
def test_cpsat_does_not_edit_b5_module():
    digests = json.loads(FROZEN_DIGESTS.read_text(encoding="utf-8"))["files"]
    for relative in (
        "engine/methods/b5_exact.py",
        "engine/methods/dynamic_base.py",
        "engine/events.py",
    ):
        actual = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        assert actual == digests[relative], relative


@pytest.mark.criteria("7.2", "13.3")
def test_cpsat_solver_trace_returned_from_worker():
    spec = _fixed_instances()[1]
    with ProcessPoolExecutor(max_workers=1) as pool:
        trace = pool.submit(_worker_trace, (spec, "S9D-Recovery-CPSAT")).result()
    assert trace and pickle.loads(pickle.dumps(trace)) == trace
    assert all(tuple(r) == comp.SOLVER_TRACE_COLUMNS for r in trace)
    assert [r["event_index"] for r in trace] == sorted(r["event_index"] for r in trace)
    assert {r["config_id"] for r in trace} == {"T_FIXED"}
    assert {r["seed"] for r in trace} == {spec.seed}
    assert {r["event_kind"] for r in trace} == {"cancel"}
    assert aggregate_ok(trace)
    # The parent process never saw the worker's trace.
    assert comp.solver_trace() == []


def aggregate_ok(trace) -> bool:
    return comp.aggregate_solver_trace(trace)["excluded"] is False


def _worker_trace(args):
    spec, method_id = args
    inst = spec.build()
    comp.reset_solver_trace(config_id="T_FIXED", method=method_id, seed=spec.seed)
    run = sim.run(inst, spec.sim_params, spec.seed, method_id)
    assert run.failure is None
    return comp.finalize_solver_trace(method_id)


# ---------------------------------------------------------------------------
# Rolling
# ---------------------------------------------------------------------------
def _rolling(h: int, delta: int):
    return comp.make_competitor_handler(
        f"S9D-Recovery-Rolling-H{h}-D{delta}", f"Rolling-H{h}-D{delta}", config()
    )


def _arrival_state():
    games, edges, assignment = scenario_recover()
    return make_state(
        games,
        edges,
        assignment,
        arrival={"p5": ts(1), "p6": ts(1) + 600},
    )


@pytest.mark.criteria("7.3", "11.25")
def test_rolling_trigger_first_event_and_delta_gate():
    state = _arrival_state()
    handler = _rolling(60, 30)
    assert handler.last_reopt_s is None
    handler.handle(state, arrive("p5", 1))  # first event always solves
    assert handler.last_reopt_s == ts(1)
    e1 = Event(time_s=ts(1) + 600, kind="arrive_player", entity_id="p6")
    handler.handle(state, e1)  # 10 min < Delta: no solve
    assert handler.last_reopt_s == ts(1)
    e2 = Event(time_s=ts(1) + 2400, kind="cancel", entity_id="p2")
    handler.handle(state, e2)  # 40 min >= Delta: solve
    assert handler.last_reopt_s == ts(1) + 2400
    trace = comp.solver_trace()
    assert [r["event_index"] for r in trace] == [0, 2]
    assert [r["event_kind"] for r in trace] == ["arrive_player", "cancel"]
    assert {(r["H"], r["Delta"]) for r in trace} == {(60, 30)}


@pytest.mark.criteria("7.3", "13.7")
def test_rolling_last_reopt_updated_after_failed_solve(monkeypatch):
    _wrap_two_stage(monkeypatch, label="failed", status="UNKNOWN", raw=())
    state = _arrival_state()
    handler = _rolling(60, 30)
    handler.handle(state, arrive("p5", 1))
    assert handler.last_reopt_s == ts(1)  # updated although the solve failed
    handler.handle(
        state, Event(time_s=ts(1) + 600, kind="arrive_player", entity_id="p6")
    )
    handler.handle(
        state, Event(time_s=ts(1) + 2400, kind="cancel", entity_id="p2")
    )
    trace = comp.solver_trace()
    assert [r["event_index"] for r in trace] == [0, 2]
    assert {r["reason"] for r in trace} == {"solver_failed_post_direct_retained"}
    assert comp.aggregate_solver_trace(trace)["excluded"] is True


@pytest.mark.criteria("7.3", "13.2")
def test_rolling_horizon_fixed_pairs_unchanged():
    games = [game("N", 1.5, 2, 3), game("Z", 10, 2, 4)]
    edges = [
        ("p1", "N"), ("p2", "N"), ("p5", "N"), ("p5", "Z"),
        ("p7", "Z"), ("p8", "Z"), ("p9", "Z"),
    ]
    start = {("p1", "N"), ("p2", "N"), ("p7", "Z"), ("p8", "Z")}
    event = cancel("p1", 0.5)

    rolling_state = make_state(games, edges, start)
    _rolling(60, 15).handle(rolling_state, event)
    far = {p for p in rolling_state.assignment if p[1] == "Z"}
    assert far == {("p7", "Z"), ("p8", "Z")}  # beyond t + H: fixed
    assert ("p5", "N") in rolling_state.assignment  # inside the horizon: recovered

    cpsat_state = make_state(games, edges, start)
    handle("CPSAT", cpsat_state, event)
    # Global reoptimization may (and here does) change the far game.
    assert {p for p in cpsat_state.assignment if p[1] == "Z"} > far


@pytest.mark.criteria("7.3", "11.26")
def test_rolling_grid_ids_resolve_fixed_h_delta(monkeypatch):
    assert comp.ROLLING_GRID_METHOD_IDS == registry.S9_ROLLING_GRID_IDS
    assert comp.ROLLING_GRID_METHOD_IDS == s9_config.ROLLING_GRID_METHOD_IDS
    assert len(set(comp.ROLLING_GRID_METHOD_IDS)) == 9
    for h in (30, 60, 120):
        for delta in (15, 30, 60):
            method_id = f"S9D-Recovery-Rolling-H{h}-D{delta}"
            handler = resolve_handler(method_id, config())
            assert isinstance(handler, comp.RollingHandler)
            assert (handler.h_minutes, handler.delta_minutes) == (h, delta)
            assert handler.method_id == method_id
            assert comp.parse_rolling_grid_id(method_id) == (h, delta)
    # Grid ids ignore the module constants entirely.
    monkeypatch.setattr(comp, "SELECTED_H_MINUTES", 120)
    monkeypatch.setattr(comp, "SELECTED_DELTA_MINUTES", 60)
    handler = resolve_handler("S9D-Recovery-Rolling-H30-D15", config())
    assert (handler.h_minutes, handler.delta_minutes) == (30, 15)
    # The non-grid ids use the selected constants at call time.
    for method_id in ("S9D-Recovery-Rolling", "S9-Recovery-Rolling"):
        handler = resolve_handler(method_id, config())
        assert (handler.h_minutes, handler.delta_minutes) == (120, 60)


@pytest.mark.criteria("7.3", "11.26")
def test_rolling_not_selected_error_for_final_id_before_selection(monkeypatch):
    # Task 19 selected H/Delta; restore the pre-selection state to test it.
    assert (comp.SELECTED_H_MINUTES, comp.SELECTED_DELTA_MINUTES) == (120, 30)
    monkeypatch.setattr(comp, "SELECTED_H_MINUTES", None)
    monkeypatch.setattr(comp, "SELECTED_DELTA_MINUTES", None)
    for method_id in ("S9-Recovery-Rolling", "S9D-Recovery-Rolling"):
        with pytest.raises(comp.RollingNotSelectedError, match="not selected"):
            resolve_handler(method_id, config())
    monkeypatch.setattr(comp, "SELECTED_H_MINUTES", 60)
    with pytest.raises(comp.RollingNotSelectedError):  # one constant is not enough
        resolve_handler("S9-Recovery-Rolling", config())
    # The module constants are hashable by the amendment guard once selected.
    assert rolling_constants_sha256(60, 30) != rolling_constants_sha256(30, 60)
    # Grid ids are never blocked by the missing selection.
    assert resolve_handler("S9D-Recovery-Rolling-H60-D30", config()) is not None


# ---------------------------------------------------------------------------
# Registry, dispatch and protected-run behaviour
# ---------------------------------------------------------------------------
@pytest.mark.criteria("1.3", "11.13")
def test_final_ids_pending_development_ids_resolve_to_selected_static_target():
    record = json.loads(SELECTION_RECORD.read_text(encoding="utf-8"))
    assert registry._METHOD_TARGETS[record["method_id"]] == DEV_STATIC_TARGET
    for method_id in S9_RECOVERY_COMPETITOR_IDS:
        assert registry._METHOD_TARGETS[method_id] == registry.S9_FINAL_STATIC_TARGET
        if not registry.S9_FREEZE_APPLIED:
            with pytest.raises(NotFrozenError, match="R5 method/config freeze"):
                get_method(method_id)([], [], object())
    assert set(S9_RECOVERY_COMPETITOR_IDS) <= set(S9_ALL_PENDING_FREEZE_IDS)
    for method_id in S9_DEVELOPMENT_RECOVERY_IDS + S9_ROLLING_GRID_IDS:
        assert registry._METHOD_TARGETS[method_id] == DEV_STATIC_TARGET
        assert get_method(method_id) is get_method("S9-V4-LS")
    assert not any("Ramjattan" in m for m in registry._METHOD_TARGETS)
    assert not any("Ramjattan" in m for m in S9_RECOVERY_HANDLER_TARGETS)
    with pytest.raises(UnknownMethodError):
        get_method("S9-Recovery-Ramjattan")


@pytest.mark.criteria("11.13", "11.16")
def test_development_and_final_pairs_share_one_handler_factory():
    for dev_id in S9_DEVELOPMENT_RECOVERY_IDS:
        final_id = "S9-Recovery-" + dev_id[len("S9D-Recovery-"):]
        assert (
            S9_RECOVERY_HANDLER_TARGETS[dev_id]
            == S9_RECOVERY_HANDLER_TARGETS[final_id]
        )
    labels = comp.DYNAMIC_RULE_LABELS
    assert labels == {
        "LQ-Greedy": "LQ_greedy", "CPSAT": "CPSAT_global", "Rolling": "rolling_cpsat",
    }
    cfg = config()
    assert isinstance(resolve_handler("S9D-Recovery-LQ-Greedy", cfg), comp.LQGreedyHandler)
    assert isinstance(resolve_handler("S9-Recovery-CPSAT", cfg), comp.CPSATHandler)
    # Ids outside the mapping leave v3 dispatch untouched.
    assert resolve_handler("S9-Static-Main", cfg) is None
    assert resolve_handler("S9D-Recovery-Ramjattan", cfg) is None


@pytest.mark.criteria("11.16", "11.19")
def test_protected_runs_reject_every_development_only_id():
    s9d = {m for m in registry.S9_METHOD_IDS if m.startswith("S9D-")}
    assert S9_DEVELOPMENT_ONLY_IDS == s9d
    assert len(S9_DEVELOPMENT_ONLY_IDS) == 18
    assert set(S9_ROLLING_GRID_IDS) <= S9_DEVELOPMENT_ONLY_IDS
    assert all(s9_config.is_development_only_method_id(m) for m in s9d)
    for method_id in sorted(S9_DEVELOPMENT_ONLY_IDS):
        with pytest.raises(AmendmentError, match="development-only"):
            assert_no_development_only_ids(["B1", method_id])
    assert_no_development_only_ids(["B1", *S9_RECOVERY_COMPETITOR_IDS])
    assert set(registry.S9_METHOD_IDS) >= S9_DEVELOPMENT_ONLY_IDS
    assert not set(registry.METHOD_IDS) & set(registry.S9_METHOD_IDS)
    assert len(registry.METHOD_IDS) == 16


# ---------------------------------------------------------------------------
# End-to-end Simulator runs on the fixed instances
# ---------------------------------------------------------------------------
COMPETITOR_IDS = (
    "S9D-Recovery-LQ-Greedy",
    "S9D-Recovery-CPSAT",
    "S9D-Recovery-Rolling-H60-D30",
)


def _sim_run(spec, method_id):
    inst = spec.build()
    comp.reset_solver_trace(config_id="T", method=method_id, seed=spec.seed)
    run = sim.run(inst, spec.sim_params, spec.seed, method_id)
    return inst, run


@pytest.mark.criteria("7.4", "13.4")
@pytest.mark.parametrize("spec", _fixed_instances(), ids=lambda s: s.fixture_id)
def test_competitors_deterministic_and_feasible_on_fixtures(spec):
    for method_id in COMPETITOR_IDS:
        inst, run = _sim_run(spec, method_id)
        assert run.failure is None, run.failure
        _, again = _sim_run(spec, method_id)
        assert run.final_assignment == again.final_assignment
        assert [
            (r.event, r.added, r.removed, r.per_game) for r in run.event_log
        ] == [(r.event, r.added, r.removed, r.per_game) for r in again.event_log]
        players = tuple(inst.players) + tuple(run.arriving_players)
        full = Instance(
            players=players, games=inst.games, config=inst.config,
            metadata=inst.metadata,
        )
        result = evaluate(full, build_graph(full), tuple(sorted(run.final_assignment)))
        assert result.feasible and all(v == 0 for v in result.violations.values())
        audit = audit_sim_run(inst, run)
        assert audit.event_replay_mismatch is False
        # Formed-after-direct donors stay at or above L for every competitor
        # (the fx_a dissolved-below-L case is covered by its own test).
        assert audit.donor_viability_failures == 0


@pytest.mark.criteria("7.4", "11.17")
def test_development_runs_share_time_zero_static_assignment():
    spec = _fixed_instances()[0]
    inst = spec.build()
    direct = frozenset(
        (p, g) for p, g in get_method("S9-V4-LS")(inst.players, inst.games, inst.config).raw
    )
    hashes = set()
    for method_id in ("S9D-Recovery-Main", *COMPETITOR_IDS):
        _, run = _sim_run(spec, method_id)
        assert run.failure is None
        audit = audit_sim_run(inst, run)
        assert audit.time_zero_raw == direct
        hashes.add(audit.time_zero_raw_sha256)
    assert len(hashes) == 1


@pytest.mark.criteria("7.4", "11.17")
def test_final_runs_share_time_zero_static_assignment_after_transition(monkeypatch):
    spec = _fixed_instances()[1]
    inst = spec.build()
    for method_id in S9_ALL_PENDING_FREEZE_IDS:
        monkeypatch.setitem(registry._METHOD_TARGETS, method_id, DEV_STATIC_TARGET)
    monkeypatch.setattr(comp, "SELECTED_H_MINUTES", 60)
    monkeypatch.setattr(comp, "SELECTED_DELTA_MINUTES", 30)
    direct = frozenset(
        (p, g) for p, g in get_method("S9-V4-LS")(inst.players, inst.games, inst.config).raw
    )
    for method_id in (
        "S9-Recovery-Main",
        "S9-Recovery-LQ-Greedy",
        "S9-Recovery-CPSAT",
        "S9-Recovery-Rolling",
    ):
        _, run = _sim_run(spec, method_id)
        assert run.failure is None, (method_id, run.failure)
        assert audit_sim_run(inst, run).time_zero_raw == direct


@pytest.mark.criteria("7.4", "11.24")
def test_competitor_runs_never_change_frozen_pairs_or_break_formed_donors():
    """No CompetitorFeasibilityError occurs and frozen games never change."""
    for spec in _fixed_instances():
        for method_id in COMPETITOR_IDS:
            inst, run = _sim_run(spec, method_id)
            assert run.failure is None
            kickoff = {
                g.id: to_engine_time(g.start, g.id, "start") for g in inst.games
            }
            for rec in run.event_log:
                t = rec.event.time_s
                changed = {g for _p, g in rec.added | rec.removed}
                assert all(kickoff[g] > t for g in changed)
# ---------------------------------------------------------------------------
# Task 18: donor audit rule for games already below L after the direct effect
# ---------------------------------------------------------------------------
from types import SimpleNamespace  # noqa: E402

from evaluation.s9.recovery_audit import donor_audit_rows, donor_event_rows  # noqa: E402


@pytest.mark.criteria("11.24", "13.4")
def test_cpsat_dissolving_a_game_already_below_L_is_not_a_donor_failure():
    """fx_a: the cancellation drops g0 from L=3 to 2; the solver then releases
    both remaining players.  g0 is no longer a Formed_Game after the direct
    effect, so n_after < L is not a donor-viability failure.  The rows stay
    visible and carry ``donor_formed_after_direct=False``; the handler's own
    donor rule (post-direct formed games only) agrees."""
    spec = next(s for s in _fixed_instances() if s.fixture_id == "fx_a")
    inst, run = _sim_run(spec, "S9D-Recovery-CPSAT")
    assert run.failure is None
    audit = audit_sim_run(inst, run)
    assert audit.donor_viability_failures == 0
    rows = donor_audit_rows(audit, config_id="T", method="S9D-Recovery-CPSAT", seed=spec.seed)
    below = [r for r in rows if r["donor_formed_after_direct"] is False]
    assert below, "fx_a must exercise the dissolved-below-L case"
    assert all(
        r["donor_viable"] is True
        and r["donor_n_after"] < r["donor_lower"]
        and r["event_kind"] == "cancel"
        for r in below
    )
    # Every game that was still formed after the direct effect stays at or above L.
    formed = [r for r in rows if r["donor_formed_after_direct"] is True]
    assert all(r["donor_n_after"] >= r["donor_lower"] and r["donor_viable"] for r in formed)
    # The event rows agree with the detail rows.
    assert sum(1 for r in donor_event_rows(audit, config_id="T", method="m", seed=1)
               if r["donor_viability_failures"]) == 0


@pytest.mark.criteria("11.24")
def test_audit_still_flags_a_formed_game_pushed_below_L():
    """The relaxed rule never hides a real violation: a game formed after the
    direct effect that ends below L is a failure."""
    from evaluation.s9.recovery_audit import EffectiveEvent, _build_donor_rows

    cancel_event = Event(time_s=100, kind="cancel", entity_id="p9")
    snapshot = SimpleNamespace(lower={"G": 3}, kickoff_s={"G": 10_000})
    pre = frozenset({("p1", "G"), ("p2", "G"), ("p3", "G"), ("p4", "G")})  # n=4
    # direct effect removes p9 (not on G); the mechanism then removes p1, p2.
    post = frozenset({("p3", "G"), ("p4", "G")})
    effective = EffectiveEvent(
        event_index=0, event=cancel_event, target_game=None,
        effective_added=frozenset(),
        effective_removed=frozenset({("p1", "G"), ("p2", "G")}),
        frozen_added_ignored=0, frozen_removed_ignored=0,
    )
    _events, detail, _g, _p, failures = _build_donor_rows(
        [effective], [pre], [post], snapshot, [True], True
    )
    assert failures == 1
    assert all(r["donor_formed_after_direct"] is True and r["donor_viable"] is False for r in detail)
    # Same removals when the cancelling player was the third holder: the game is
    # at 3 -> 2 after the direct effect (not formed), so it is not protected.
    pre2 = frozenset({("p1", "G"), ("p2", "G"), ("p9", "G")})
    post2 = frozenset()
    effective2 = EffectiveEvent(
        event_index=0, event=cancel_event, target_game=None,
        effective_added=frozenset(),
        effective_removed=frozenset({("p1", "G"), ("p2", "G"), ("p9", "G")}),
        frozen_added_ignored=0, frozen_removed_ignored=0,
    )
    _e, detail2, _g2, _p2, failures2 = _build_donor_rows(
        [effective2], [pre2], [post2], snapshot, [True], True
    )
    assert failures2 == 0
    assert all(r["donor_formed_after_direct"] is False and r["donor_viable"] for r in detail2)


# ---------------------------------------------------------------------------
# Corrected holder rule (superseding addendum v2): a holder keeps its restored
# pair on the excluded game, is blocked only on games overlapping it, and is
# free elsewhere.  The v1 rule fixed every other x of a holder.
# ---------------------------------------------------------------------------
import importlib.util  # noqa: E402
import sys  # noqa: E402

HOLDER_CHECK = (
    ROOT / "evaluation" / "s9_development" / "rolling_holder_mechanism_check.py"
)
CAPTURED_CASES = (
    ROOT / "evaluation" / "s9_development" / "rolling_holder_diagnostic.csv"
)


def _holder_check_module():
    name = "rolling_holder_mechanism_check"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, HOLDER_CHECK)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def scenario_holder():
    """E (L3) is kicked off holding p1, p2: excluded.  p1 also holds G (L3),
    which drops to 2 after p3 cancels and cannot be refilled.  O overlaps E,
    is formed (p5, p6) and p1 is eligible for it."""
    games = [
        game("E", 0.5, 3, 4),
        game("O", 1.0, 2, 3),
        game("G", 6, 3, 4),
    ]
    edges = [
        ("p1", "E"), ("p1", "O"), ("p1", "G"),
        ("p2", "E"),
        ("p3", "G"), ("p9", "G"),
        ("p5", "O"), ("p6", "O"),
    ]
    assignment = {
        ("p1", "E"), ("p2", "E"),
        ("p1", "G"), ("p3", "G"), ("p9", "G"),
        ("p5", "O"), ("p6", "O"),
    }
    return games, edges, assignment


def _holder_cancel() -> Event:
    return cancel("p3", 0.75)


def _plan_for(state, event, spec_horizon_s=None):
    t = int(event.time_s)
    frozen = frozenset(
        g.id for g in state.instance.games if state.kickoff_s(g.id) <= t
    )
    handler = handler_for("CPSAT")
    return comp._ReoptPlan(
        state, frozen, frozen, handler._unavailable(state, t)
    )


@pytest.mark.criteria("7.2", "11.22")
def test_holder_rule_blocks_only_overlapping_games():
    games, edges, assignment = scenario_holder()
    state = make_state(games, edges, assignment - {("p3", "G")})
    state.ineligible.add("p3")
    plan = _plan_for(state, _holder_cancel())
    assert plan.excluded == {"E"}
    assert plan.holders == {"p1", "p2"}
    # O overlaps E (engine Overlapping_Games), G does not.
    assert frozenset(("E", "O")) in state.graph.overlap_pairs
    assert plan.fixed_value("p1", "O") == 0
    assert plan.fixed_value("p1", "G") is None
    assert plan.fixed_value("p2", "O") == 0  # every holder of E is blocked on O
    assert plan.fixed_value("p5", "O") is None


@pytest.mark.criteria("7.2", "11.22")
def test_cpsat_holder_keeps_excluded_pair_and_dissolves_unfillable_game():
    games, edges, assignment = scenario_holder()
    state = make_state(games, edges, assignment)
    handler, record = handle("CPSAT", state, _holder_cancel())
    trace = comp.solver_trace()
    assert [r["solver_status"] for r in trace] == ["OPTIMAL"]
    assert record.accepted
    # Restored pairs on the excluded game survive.
    assert {("p1", "E"), ("p2", "E")} <= state.assignment
    # The holder's other game was free: the unfillable game G is dissolved.
    assert not any(gid == "G" for _pid, gid in state.assignment)
    # The holder is not on the game that overlaps the excluded game.
    assert ("p1", "O") not in state.assignment
    # Feasibility: capacity, eligibility, overlap, duplicates.
    ev = evaluate(state.instance, state.graph, sorted(state.assignment))
    assert ev.feasible and all(v == 0 for v in ev.violations.values())


@pytest.mark.criteria("7.2", "11.22")
def test_v1_holder_rule_is_infeasible_on_the_same_state(monkeypatch):
    """The fixture reproduces the captured failure mode under the v1 rule."""
    check = _holder_check_module()
    monkeypatch.setattr(comp, "_ReoptPlan", check.legacy_plan("all"))
    games, edges, assignment = scenario_holder()
    state = make_state(games, edges, assignment)
    handle("CPSAT", state, _holder_cancel())
    trace = comp.solver_trace()
    assert [r["solver_status"] for r in trace] == ["INFEASIBLE"]
    assert trace[0]["reason"] == comp.REASON_FAILED


@pytest.mark.criteria("7.2", "13.2", "13.4")
def test_holder_rule_frozen_pairs_and_determinism():
    results = []
    for _ in range(2):
        games, edges, assignment = scenario_holder()
        state = make_state(games, edges, assignment)
        frozen_before = {p for p in state.assignment if p[1] == "E"}
        handle("CPSAT", state, _holder_cancel())
        assert {p for p in state.assignment if p[1] == "E"} == frozen_before
        results.append(frozenset(state.assignment))
    assert results[0] == results[1]


@pytest.mark.criteria("7.3", "11.26")
def test_rolling_shares_the_corrected_holder_rule():
    """Rolling uses the same plan; a pair beyond the horizon is excluded and
    its holder is free on games inside the horizon."""
    games = [
        game("E", 4.0, 3, 4),   # beyond a 30-minute horizon, 2 pairs: excluded
        game("G", 0.9, 3, 4),   # inside the horizon, drops below L, unfillable
    ]
    edges = [
        ("p1", "E"), ("p2", "E"), ("p1", "G"), ("p3", "G"), ("p9", "G"),
    ]
    assignment = {("p1", "E"), ("p2", "E"), ("p1", "G"), ("p3", "G"), ("p9", "G")}
    state = make_state(games, edges, assignment)
    handler = comp.make_competitor_handler(
        "S9D-Recovery-Rolling-H30-D15", "Rolling-H30-D15", config()
    )
    handler.handle(state, cancel("p3", 0.5))
    trace = comp.solver_trace()
    assert [r["solver_status"] for r in trace] == ["OPTIMAL"]
    assert {("p1", "E"), ("p2", "E")} <= state.assignment
    assert not any(gid == "G" for _pid, gid in state.assignment)


def _captured_cases() -> dict[str, dict[int, set[int]]]:
    import csv

    out: dict[str, dict[int, set[int]]] = {}
    with CAPTURED_CASES.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            out.setdefault(row["run_id"], {}).setdefault(int(row["seed"]), set()).add(
                int(row["event_index"])
            )
    return out


def _replay_and_assert(run_ids, seeds_by_run):
    check = _holder_check_module()
    captured = _captured_cases()
    rows = check.replay(run_ids, seeds_by_run)
    expected = {
        (run_id, seed, index)
        for run_id in run_ids
        for seed, indexes in captured[run_id].items()
        if seed in seeds_by_run[run_id]
        for index in indexes
    }
    assert {(r["run_id"], int(r["seed"]), int(r["event_index"])) for r in rows} == expected
    assert rows, "no captured case was replayed"
    # Faithful replay: every captured case is INFEASIBLE under the v1 rule ...
    assert {r["legacy"] for r in rows} == {"INFEASIBLE"}
    # ... and none is INFEASIBLE under the corrected rule.
    assert "INFEASIBLE" not in {r["corrected"] for r in rows}
    assert {r["corrected"] for r in rows} <= {"OPTIMAL", "FEASIBLE"}
    return rows


@pytest.mark.criteria("7.2", "7.3", "11.22")
def test_all_60_captured_rolling_infeasible_cases_now_feasible():
    """Replay all nine captured grid runs (60 failed solves, cancellations and
    arrivals) under the v1 rule, then re-solve each with the corrected plan."""
    captured = _captured_cases()
    for run_id in captured:
        assert (ROOT / "evaluation/s9_development/runs" / run_id).is_dir(), run_id
    rows = _replay_and_assert(
        sorted(captured), {run_id: set(seeds) for run_id, seeds in captured.items()}
    )
    assert len(rows) == 60


# ---------------------------------------------------------------------------
# Task 19: rolling H/Delta selection rule (addendum parameter_selection)
# ---------------------------------------------------------------------------
from evaluation.s9.rolling_selection import (  # noqa: E402
    RollingAllIneligibleError,
    select_rolling,
    summarize_grid_point,
    write_rolling_selection,
)


def _grid_rows(method_id, rates, runtimes, *, seeds=tuple(range(1300, 1310))):
    rows = []
    for seed, rate, runtime in zip(seeds, rates, runtimes):
        rows.append(
            {
                "method": method_id,
                "seed": str(seed),
                "recovery_rate": "" if rate is None else repr(rate),
                "recovery_rate_undefined": "True" if rate is None else "False",
                "runtime_s": repr(runtime),
            }
        )
    return rows


@pytest.mark.criteria("11.24", "11.25")
def test_rolling_selection_tie_break_order():
    ten = [0.5] * 10
    def summary(h, d, rates, runtime):
        method_id = f"S9D-Recovery-Rolling-H{h}-D{d}"
        return summarize_grid_point(method_id, _grid_rows(method_id, rates, [runtime] * 10), [])
    # The metric wins first, whatever the runtime.
    best = summary(120, 60, [0.6] * 10, 9.0)
    assert select_rolling([summary(30, 15, ten, 0.1), best]) is best
    # Equal metric: lower mean runtime_s wins.
    fast = summary(120, 60, ten, 0.2)
    assert select_rolling([summary(30, 15, ten, 0.3), fast]) is fast
    # Equal metric and runtime: smaller H, then smaller Delta.
    small_h = summary(30, 60, ten, 0.2)
    assert select_rolling([summary(60, 15, ten, 0.2), small_h]) is small_h
    small_d = summary(60, 15, ten, 0.2)
    assert select_rolling([summary(60, 30, ten, 0.2), small_d]) is small_d
    # Undefined per-seed rates are excluded from the mean, not counted as zero.
    partial = summary(30, 15, [None] + [0.7] * 9, 0.2)
    assert partial.eligible and partial.mean_per_seed_recovery_rate == pytest.approx(0.7)
    # An ineligible point never wins, even with the best metric.
    failing_id = "S9D-Recovery-Rolling-H30-D30"
    failing = summarize_grid_point(
        failing_id,
        _grid_rows(failing_id, [1.0] * 10, [0.01] * 10),
        [{"method": failing_id, "seed": "1304", "failure_type": "solver_failed"}],
    )
    assert not failing.eligible
    assert select_rolling([failing, fast]) is fast


@pytest.mark.criteria("11.24", "11.26")
def test_rolling_all_ineligible_stops_without_selection(tmp_path):
    a_id, b_id, c_id = (
        "S9D-Recovery-Rolling-H30-D15",
        "S9D-Recovery-Rolling-H60-D30",
        "S9D-Recovery-Rolling-H120-D60",
    )
    timed_out = summarize_grid_point(
        a_id,
        _grid_rows(a_id, [0.5] * 9, [0.1] * 9, seeds=tuple(range(1300, 1309))),
        [{"method": a_id, "seed": "1309", "failure_type": "timeout"}],
    )
    missing = summarize_grid_point(
        b_id, _grid_rows(b_id, [0.5] * 9, [0.1] * 9, seeds=tuple(range(1300, 1309))), []
    )
    undefined = summarize_grid_point(c_id, _grid_rows(c_id, [None] * 10, [0.1] * 10), [])
    assert timed_out.ineligibility_reasons[0] == "failed_or_timed_out_replication"
    assert missing.ineligibility_reasons == ("planned_seed_without_raw_row",)
    assert undefined.ineligibility_reasons == ("no_defined_recovery_rate",)
    assert select_rolling([timed_out, missing, undefined]) is None
    # The artifact writer refuses and writes nothing.
    target = tmp_path / "rolling_selection.json"
    with pytest.raises(RollingAllIneligibleError):
        write_rolling_selection(target, [timed_out, missing, undefined], fields={})
    assert not target.exists()
# ---------------------------------------------------------------------------
# Task 20: cross-process determinism (PYTHONHASHSEED 1, 2, 3)
# ---------------------------------------------------------------------------
import subprocess  # noqa: E402
import sys  # noqa: E402

_CROSS_PROCESS_PROBE = r"""
import json
from dataclasses import asdict
from engine.methods import s9_recovery_competitors as comp
from evaluation import simulator as sim
from evaluation.s9.rolling_selection import select_rolling, summarize_grid_point
from tests.s9.capture_v3_golden_fixtures import _fixed_instances
from tests.s9.test_recovery_competitors import _grid_rows

spec = _fixed_instances()[1]
out = {}
for mid in ("S9D-Recovery-Main", "S9D-Recovery-LQ-Greedy", "S9D-Recovery-CPSAT",
            "S9D-Recovery-Rolling-H60-D30"):
    inst = spec.build()
    comp.reset_solver_trace(config_id="T", method=mid, seed=spec.seed)
    run = sim.run(inst, spec.sim_params, spec.seed, mid)
    assert run.failure is None
    solver = mid.split("-")[-1] in ("CPSAT",) or "Rolling" in mid
    trace = comp.finalize_solver_trace(mid) if solver else []
    out[mid] = {
        "final": sorted(map(list, run.final_assignment)),
        "events": [
            [repr(r.event), sorted(map(list, r.added)), sorted(map(list, r.removed))]
            for r in run.event_log
        ],
        "trace": [{k: v for k, v in dict(t).items() if k != "solve_runtime_s"} for t in trace],
    }
summaries = []
for h, d, rate in ((30, 15, 0.5), (60, 30, 0.5), (120, 60, 0.5)):
    mid = f"S9D-Recovery-Rolling-H{h}-D{d}"
    summaries.append(summarize_grid_point(mid, _grid_rows(mid, [rate] * 10, [0.2 + d / 1000] * 10), []))
chosen = select_rolling(summaries)
out["rolling_selection"] = {
    "summaries": [sorted(asdict(s).items()) for s in summaries],
    "chosen": chosen.method_id,
}
print(json.dumps(out, sort_keys=True, default=str))
"""


@pytest.mark.criteria("7.2", "11.24", "13.3", "13.4")
def test_competitor_runs_and_rolling_selection_are_cross_process_deterministic():
    """Assignments, event logs, solver traces (without wall time) and the
    rolling-selection inputs/choice agree across three hash seeds."""
    import os

    outputs = []
    for hash_seed in ("1", "2", "3"):
        env = dict(os.environ)
        env["PYTHONHASHSEED"] = hash_seed
        env["HYPOTHESIS_PROFILE"] = "solver"
        completed = subprocess.run(
            [sys.executable, "-c", _CROSS_PROCESS_PROBE],
            cwd=ROOT, env=env, check=True, capture_output=True, text=True,
        )
        outputs.append(json.loads(completed.stdout))
    assert outputs[0] == outputs[1] == outputs[2]
    assert outputs[0]["S9D-Recovery-CPSAT"]["trace"]
