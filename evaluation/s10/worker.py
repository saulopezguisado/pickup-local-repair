"""S10 replication, reference and shadow workers (design P1, P2 and "Workers"; R2.7, R4.8, R8.1, R8.5, R10.1, R10.5).

``replication_worker`` repeats, in the same order, the steps of the unchanged
``evaluation.s9.runner.dynamic_worker`` (runner lines 1590 to 1704) and calls the same frozen
functions. The only differences are: the instance comes from the S10 instance builder (the
generator, plus the placement overlay in placement Cells), the sampler is substituted only in
the two arrival Cells and only around ``sim.run``, and the result carries the ``SimRun`` and a
few per-Replication values. Only ``sim.run`` is timed. The worker never runs the Observer or
the Shadow_Pass (R8.2): it has no instrumentation branch.

``reference_worker`` builds the instance and the Cell's stream directly (no substitution) and
describes them. ``shadow_worker`` delegates to ``evaluation.s10.shadow`` (task 7).

Every function takes one picklable payload and runs through
``evaluation.s9.runner.run_one_worker`` in a fresh process.
"""
from __future__ import annotations

import functools
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

from engine import Instance, build_graph, dynamic_metrics, evaluate
from evaluation import simulator as sim
from evaluation.runner import _metric_pairs, _peak_rss_mb
from evaluation.s9 import recovery_audit
from evaluation.s9.runner import (
    S9WorkerResult,
    _build_exp_instance,
    _competitor_module,
    _rolling_parameters_for,
    competitor_mechanism_for,
)
from evaluation.s10 import arrivals, substitution
from evaluation.s10.descriptors import (
    InstanceDescriptors,
    StreamDescriptors,
    instance_descriptors,
    stream_descriptors,
)
from evaluation.s10.placement import build_instance
from evaluation.s10.shadow import ShadowResult, shadow_run

_VIOLATION_KEYS = ("ineligible", "over_capacity", "overlap", "duplicate")


@dataclass
class S10WorkerResult:
    """The v4 worker result plus what the Observer and the Raw_Row need."""

    worker: S9WorkerResult
    sim_run: Any = None
    #: accepted ``cancel`` records of the event log (R7.3); ``None`` when the run failed
    accepted_cancellations: Optional[int] = None
    #: Evaluator on the time-zero assignment (R10.5); ``None`` formation rate when no games
    formation_rate_t0: Optional[float] = None
    formed_count_t0: Optional[int] = None
    #: solves by status from the solver trace of a traced method (R4.8); ``None`` otherwise
    solve_counts: Optional[dict[str, int]] = None
    stream_builder: str = ""
    stream_substituted: bool = False
    replication_inner_s: float = 0.0


@dataclass
class ReferenceResult:
    """What the reference worker returns for one Cell and seed (R2.7, R3.8, R5.14, R6.18)."""

    config_id: str
    seed: int
    reference_event_stream_sha256: str
    instance: InstanceDescriptors
    stream: StreamDescriptors
    wall_s: float = 0.0


def _solve_counts(trace_rows) -> dict[str, int]:
    """Number of solves ending OPTIMAL, FEASIBLE and failed, from the solver trace (R4.8)."""
    comp = _competitor_module()
    reasons = [row.get("reason") for row in trace_rows]
    return {
        "optimal": sum(1 for r in reasons if r == comp.REASON_OPTIMAL),
        "feasible": sum(1 for r in reasons if r == comp.REASON_FEASIBLE),
        "failed": sum(1 for r in reasons if r == comp.REASON_FAILED),
    }


def _accepted_cancellations(sim_run) -> int:
    return sum(1 for rec in sim_run.event_log if rec.event.kind == "cancel" and rec.accepted)


def replication_worker(payload: Mapping[str, Any]) -> S10WorkerResult:
    """One fresh S10 Replication (design P1). Payload: ``cell``, ``seed``, ``method``, ``config_id``.

    The sampler is substituted only when the Cell's arrival mode is ``peak_hour`` or ``bursty``.
    """
    cell = payload["cell"]
    mode = cell.arrival_mode if arrivals.cell_uses_substitution(cell) else None
    return _replicate(payload, mode)


def _replicate(payload: Mapping[str, Any], substitute_mode: Optional[str]) -> S10WorkerResult:
    """Body of ``replication_worker``. ``substitute_mode`` names the S10 stream builder to
    substitute around ``sim.run`` (``None``: the frozen sampler stays in place).

    Only ``replication_worker`` calls this in production. The R6.17 test calls it with
    ``"constant"`` to show that substituting the Constant stream changes nothing.
    """
    cell = payload["cell"]
    seed = int(payload["seed"])
    method = str(payload["method"])
    config_id = str(payload.get("config_id", cell.config_id))

    inst = build_instance(cell, seed)
    exp_inst = _build_exp_instance(inst, cell.config)

    mechanism = competitor_mechanism_for(method)
    traced = mechanism in ("CPSAT", "Rolling")
    competitors = _competitor_module()
    competitors.reset_solver_trace(config_id=config_id, method=method, seed=seed)

    substituted = substitute_mode is not None
    if substituted:
        builder = functools.partial(arrivals.build_stream, mode=substitute_mode)
        with substitution.substituted_event_stream(builder):
            t_sim = time.perf_counter()
            sim_run = sim.run(exp_inst, cell.sim_params, seed, method)
            sim_run_s = time.perf_counter() - t_sim
    else:
        substitution.assert_original_in_place()
        t_sim = time.perf_counter()
        sim_run = sim.run(exp_inst, cell.sim_params, seed, method)
        sim_run_s = time.perf_counter() - t_sim
        substitution.assert_original_in_place()
    builder_name = arrivals.BUILDER_NAMES[substitute_mode or cell.arrival_mode]

    trace_rows = None
    if traced:
        h_minutes, delta_minutes = _rolling_parameters_for(method, competitors)
        trace_rows = tuple(
            competitors.finalize_solver_trace(
                method, h_minutes=h_minutes, delta_minutes=delta_minutes
            )
        )
    solve_counts = _solve_counts(trace_rows) if trace_rows is not None else None

    if sim_run.failure is not None:
        worker = S9WorkerResult(
            metrics={},
            info={"n_players": len(exp_inst.players), "n_games": len(exp_inst.games)},
            violations={},
            error=sim_run.failure.error,
            solver_trace=trace_rows,
        )
        return S10WorkerResult(
            worker=worker,
            sim_run=sim_run,
            solve_counts=solve_counts,
            stream_builder=builder_name,
            stream_substituted=substituted,
            replication_inner_s=float(sim_run_s),
        )

    games_by_id = {game.id: game for game in exp_inst.games}
    dyn = dynamic_metrics(
        sim_run.event_log,
        sim_run.kickoff_formed,
        games_by_id,
        viability_instants_by_game=sim_run.viability_instants_by_game,
    )

    sim_players = list(exp_inst.players) + list(sim_run.arriving_players)
    sim_inst = Instance(
        players=tuple(sim_players),
        games=exp_inst.games,
        config=exp_inst.config,
        metadata=exp_inst.metadata,
    )
    t_graph = time.perf_counter()
    graph = build_graph(sim_inst)
    graph_build_s = time.perf_counter() - t_graph
    scorable = tuple(sim_run.final_assignment)
    ev = evaluate(sim_inst, graph, scorable)

    audit = recovery_audit.audit_sim_run(exp_inst, sim_run)

    # R10.5: the Evaluator applied to the time-zero assignment (initial players only).
    t0_raw = tuple(sorted((str(p), str(g)) for p, g in audit.time_zero_raw))
    ev_t0 = evaluate(exp_inst, build_graph(exp_inst), t0_raw)
    formed_t0 = int(ev_t0.static_obj[0])
    n_games = len(exp_inst.games)
    rate_t0 = (formed_t0 / n_games) if n_games else None

    info: dict[str, Any] = {
        "n_players": len(exp_inst.players),
        "n_games": len(exp_inst.games),
        "n_edges": int(graph.pi.size),
        "n_overlap_pairs": len(graph.overlap_pairs),
        "solver_status": None,
        "solver_bound": None,
        "exact_label": None,
        "formed_count": ev.static_obj[0],
        "quality": ev.static_obj[1],
        "objective_name": None,
        "beta": None,
        "weighted_obj": None,
        "graph_build_s": graph_build_s,
        "runtime_total_s": float(sim_run_s) + float(graph_build_s),
        "peak_rss_mb": _peak_rss_mb(),
        **audit.raw_fields(),
        "recovery_audit": audit,
    }
    if traced and trace_rows is not None:
        aggregate = competitors.aggregate_solver_trace(trace_rows)
        info["solver_status"] = aggregate["solver_status"] or None
        info["exact_label"] = aggregate["exact_label"]
        info["solver_bound"] = None
        info["solver_failed"] = bool(aggregate["excluded"])
        info["solver_n_solves"] = int(aggregate["n_solves"])
        info["solver_n_failed"] = int(aggregate["n_failed"])
    metrics = _metric_pairs(dyn)
    for key in _VIOLATION_KEYS:
        metrics[f"violations_{key}"] = (float(ev.violations[key]), False)
    metrics["runtime_s"] = (float(sim_run_s), False)
    worker = S9WorkerResult(
        metrics=metrics,
        info=info,
        violations={key: int(ev.violations[key]) for key in _VIOLATION_KEYS},
        raw=scorable,
        evaluation=ev,
        solver_trace=trace_rows,
    )
    return S10WorkerResult(
        worker=worker,
        sim_run=sim_run,
        accepted_cancellations=_accepted_cancellations(sim_run),
        formation_rate_t0=rate_t0,
        formed_count_t0=formed_t0,
        solve_counts=solve_counts,
        stream_builder=builder_name,
        stream_substituted=substituted,
        replication_inner_s=float(sim_run_s),
    )


def reference_worker(payload: Mapping[str, Any]) -> ReferenceResult:
    """Instance and reference stream of one Cell and seed, with their descriptors (design P2).

    The stream is built by the Cell's own builder, called directly: no substitution happens
    here. A placement failure (``PlacementRejectionError``) propagates to the runner (R5.11).
    """
    cell = payload["cell"]
    seed = int(payload["seed"])
    t0 = time.perf_counter()
    inst = build_instance(cell, seed)
    exp_inst = _build_exp_instance(inst, cell.config)
    substitution.assert_original_in_place()
    stream_desc, _stream = stream_descriptors(cell, exp_inst, seed)
    inst_desc = instance_descriptors(exp_inst, cell.field_count)
    return ReferenceResult(
        config_id=cell.config_id,
        seed=seed,
        reference_event_stream_sha256=stream_desc.reference_event_stream_sha256,
        instance=inst_desc,
        stream=stream_desc,
        wall_s=time.perf_counter() - t0,
    )


def shadow_worker(payload: Mapping[str, Any]) -> ShadowResult:
    """Shadow_Pass process body (design P5): see ``evaluation.s10.shadow.shadow_run``.

    It runs in its own fresh process after the timed Replication returned; the replication
    worker never calls it.
    """
    return shadow_run(payload)
