"""Global-CP development diagnostic (R14.1 to R14.5, R14.7, R19.8; design "Global-CP diagnostic", Property 26).

Global-CP (``S9-Recovery-CPSAT``) and LR (``S9-Recovery-Main``) run on seeds 1300 to 1309 at the
Baseline_Cell (p = 0.30) with the unchanged code and the B3-repair start. From each ``SimRun``, its
S9 replay audit and its solver trace this module writes, under
``evaluation/s10_development/runs/<run_id>/diagnostic/`` and with the Evidence_Label ``development``:

* ``diag_lost_games.csv``: one row per Lost_Game (loss unit of an accepted cancellation with
  ``n_before >= L`` and ``n_after < L``, the test of ``engine.metrics``): event index and time, the
  roster before and after the event (replayed states), whether the game was formed at kickoff (R14.3);
* ``diag_emptied_games.csv``: one row per former player of every game that held at least one player
  before a cancellation event and none after it, with the player's destination in that event (R14.4);
* ``diag_solves.csv``: one row per solve of the solver trace with its status, time against the CP-SAT
  limit and the formed count and quality of the assignment after the event, scored by the Evaluator
  (R14.5);
* ``diag_replications.csv`` and ``diag_failures.csv``: what ran and what did not.

"Emptied" is an observed roster outcome (replayed pre and post event states), not the solver's internal
y value (R14.6). The extraction functions are pure: they read the instance, the ``SimRun`` and the audit
and call no handler.

Command: ``PYTHONPATH=. .venv/bin/python -m evaluation.s10.diagnostic --run-id <id>``. The command runs
the S10 start-up checks of design P4 (frozen files, approved V1, seed guard, test gate) before any write.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

from engine import build_graph, evaluate, loss_units
from evaluation.s10 import constants as C

__all__ = [
    "EMPTIED_COLUMNS",
    "FAILURE_COLUMNS",
    "LOST_GAME_COLUMNS",
    "REPLICATION_COLUMNS",
    "SOLVE_COLUMNS",
    "SOLVE_REASONS",
    "diagnose_replication",
    "extract_emptied_games",
    "extract_lost_games",
    "extract_solves",
    "main",
    "run_diagnostic",
]

LOST_GAME_COLUMNS: tuple[str, ...] = (
    "run_id",
    "config_id",
    "method",
    "seed",
    "event_index",
    "event_time_s",
    "cancelling_player",
    "game_id",
    "min_players",
    "kickoff_s",
    "n_before",
    "n_after_direct",
    "n_end",
    "roster_before",
    "roster_after",
    "emptied_in_event",
    "recovered_in_event",
    "formed_at_kickoff",
)
EMPTIED_COLUMNS: tuple[str, ...] = (
    "run_id",
    "config_id",
    "method",
    "seed",
    "event_index",
    "event_time_s",
    "cancelling_player",
    "game_id",
    "min_players",
    "kickoff_s",
    "players_before",
    "was_formed_before",
    "formed_at_kickoff",
    "refilled_before_kickoff",
    "player_id",
    "destination_kind",
    "destination",
)
SOLVE_COLUMNS: tuple[str, ...] = (
    "run_id",
    "config_id",
    "method",
    "seed",
    "event_index",
    "event_time_s",
    "event_kind",
    "solver_status",
    "stage_status",
    "solve_runtime_s",
    "time_limit_s",
    "share_of_limit",
    "applied",
    "reason",
    "formed_count_after",
    "quality_after",
)
REPLICATION_COLUMNS: tuple[str, ...] = (
    "run_id",
    "config_id",
    "method",
    "seed",
    "events",
    "lost_games",
    "restored_games",
    "recovery_rate",
    "solves",
    "runtime_s",
    "replay_mismatch",
)
FAILURE_COLUMNS: tuple[str, ...] = ("run_id", "config_id", "method", "seed", "failure_type", "description")

#: Trace reasons that denote a solve (``s9_recovery_competitors._SOLVE_REASONS``).
SOLVE_REASONS: frozenset[str] = frozenset(
    {"optimal_applied", "feasible_non_exact_applied", "solver_failed_post_direct_retained"}
)
_LIST_SEP = ";"


# ---------------------------------------------------------------------------------------
# Pure extraction
# ---------------------------------------------------------------------------------------
def _roster(state: Iterable[Sequence[str]], game_id: str) -> list[str]:
    return sorted(str(p) for p, g in state if str(g) == game_id)


def _counts(state: Iterable[Sequence[str]]) -> dict[str, int]:
    out: dict[str, int] = {}
    for _p, g in state:
        out[str(g)] = out.get(str(g), 0) + 1
    return out


def _games_of(state: Iterable[Sequence[str]]) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for p, g in state:
        out.setdefault(str(p), set()).add(str(g))
    return out


def _ident(run_id: str, config_id: str, method: str, seed: int) -> dict[str, Any]:
    return {"run_id": run_id, "config_id": config_id, "method": method, "seed": int(seed)}


def extract_lost_games(
    exp_inst: Any,
    sim_run: Any,
    audit: Any,
    *,
    run_id: str = "",
    config_id: str = "",
    method: str = "",
    seed: Optional[int] = None,
) -> list[dict[str, Any]]:
    """One row per Lost_Game of the run (R14.3).

    A Lost_Game is a loss unit of an accepted cancellation record whose affected game held
    ``n_before >= L`` players and ``n_after < L`` after the direct effect: the test of
    ``engine.metrics`` (R6.5 of S2). Rosters are read from the audit's replayed pre and post event
    states; ``formed_at_kickoff`` is ``sim_run.kickoff_formed``.
    """
    seed = int(sim_run.seed if seed is None else seed)
    games = {str(g.id): g for g in exp_inst.games}
    rows: list[dict[str, Any]] = []
    for idx, rec in enumerate(sim_run.event_log):
        if not (rec.accepted and rec.event.kind == "cancel"):
            continue
        for unit in loss_units(rec):
            gid = unit.affected_game
            if gid is None or unit.n_before is None or unit.n_after is None or str(gid) not in games:
                continue
            lower = int(games[str(gid)].min_players)
            if not (unit.n_before >= lower and unit.n_after < lower):
                continue
            before = _roster(audit.pre_event_states[idx], str(gid))
            after = _roster(audit.post_event_states[idx], str(gid))
            rows.append(
                {
                    **_ident(run_id, config_id, method, seed),
                    "event_index": idx,
                    "event_time_s": int(rec.event.time_s),
                    "cancelling_player": str(rec.event.entity_id),
                    "game_id": str(gid),
                    "min_players": lower,
                    "kickoff_s": int(audit.snapshot.kickoff_s[str(gid)]),
                    "n_before": int(unit.n_before),
                    "n_after_direct": int(unit.n_after),
                    "n_end": None if unit.n_end is None else int(unit.n_end),
                    "roster_before": _LIST_SEP.join(before),
                    "roster_after": _LIST_SEP.join(after),
                    "emptied_in_event": len(after) == 0,
                    "recovered_in_event": unit.recovered_at_s is not None,
                    "formed_at_kickoff": bool(sim_run.kickoff_formed.get(str(gid), False)),
                }
            )
    return rows


def extract_emptied_games(
    exp_inst: Any,
    sim_run: Any,
    audit: Any,
    *,
    run_id: str = "",
    config_id: str = "",
    method: str = "",
    seed: Optional[int] = None,
) -> list[dict[str, Any]]:
    """One row per former player of every emptied game (R14.4, R14.6).

    A game is emptied by a cancellation event when it held at least one player in the replayed state
    before the event and none after it. For each former player, the destination is ``cancelled`` for
    the cancelling player, ``moved`` with the games gained in the same event (a player may gain
    several), or ``none``. ``refilled_before_kickoff`` is true when a later event, at a time before the
    game's kickoff, leaves the game with at least one player.
    """
    seed = int(sim_run.seed if seed is None else seed)
    games = {str(g.id): g for g in exp_inst.games}
    log = sim_run.event_log
    rows: list[dict[str, Any]] = []
    for idx, rec in enumerate(log):
        if rec.event.kind != "cancel":
            continue
        pre, post = audit.pre_event_states[idx], audit.post_event_states[idx]
        pre_counts, post_counts = _counts(pre), _counts(post)
        emptied = sorted(g for g, n in pre_counts.items() if n > 0 and post_counts.get(g, 0) == 0)
        if not emptied:
            continue
        pre_games, post_games = _games_of(pre), _games_of(post)
        for gid in emptied:
            kickoff = int(audit.snapshot.kickoff_s[gid])
            lower = int(games[gid].min_players) if gid in games else None
            refilled = any(
                int(log[j].event.time_s) < kickoff and _roster(audit.post_event_states[j], gid)
                for j in range(idx + 1, len(log))
            )
            for pid in _roster(pre, gid):
                if pid == str(rec.event.entity_id):
                    kind, dest = "cancelled", ""
                else:
                    gained = sorted(post_games.get(pid, set()) - pre_games.get(pid, set()))
                    kind, dest = ("moved", _LIST_SEP.join(gained)) if gained else ("none", "")
                rows.append(
                    {
                        **_ident(run_id, config_id, method, seed),
                        "event_index": idx,
                        "event_time_s": int(rec.event.time_s),
                        "cancelling_player": str(rec.event.entity_id),
                        "game_id": gid,
                        "min_players": lower,
                        "kickoff_s": kickoff,
                        "players_before": pre_counts[gid],
                        "was_formed_before": lower is not None and pre_counts[gid] >= lower,
                        "formed_at_kickoff": bool(sim_run.kickoff_formed.get(gid, False)),
                        "refilled_before_kickoff": bool(refilled),
                        "player_id": pid,
                        "destination_kind": kind,
                        "destination": dest,
                    }
                )
    return rows


def extract_solves(
    sim_inst: Any,
    audit: Any,
    trace: Optional[Iterable[Mapping[str, Any]]],
    *,
    time_limit_s: float,
    run_id: str = "",
    config_id: str = "",
    method: str = "",
    seed: int = 0,
) -> list[dict[str, Any]]:
    """One row per solve of ``trace`` (R14.5).

    ``sim_inst`` holds the initial and the arriving players. ``formed_count_after`` and
    ``quality_after`` are the Evaluator's ``static_obj`` of the replayed post-event state of the
    solve's event (trace ``event_index`` is the event-log index). A trace row that is not a solve
    (timeout, worker error and no-solve markers) is skipped.
    """
    if trace is None:
        return []
    solves = [
        r
        for r in trace
        if r.get("reason") in SOLVE_REASONS and r.get("solve_runtime_s") is not None and r.get("event_index") is not None
    ]
    if not solves:
        return []
    graph = build_graph(sim_inst)
    scored: dict[int, tuple[Any, Any]] = {}
    rows: list[dict[str, Any]] = []
    for rec in solves:
        idx = int(rec["event_index"])
        if idx not in scored:
            state = sorted((str(p), str(g)) for p, g in audit.post_event_states[idx])
            result = evaluate(sim_inst, graph, state)
            scored[idx] = (result.static_obj[0], result.static_obj[1])
        runtime = float(rec["solve_runtime_s"])
        rows.append(
            {
                **_ident(run_id, config_id, method, seed),
                "event_index": idx,
                "event_time_s": rec.get("event_time_s"),
                "event_kind": rec.get("event_kind"),
                "solver_status": rec.get("solver_status"),
                "stage_status": rec.get("stage_status"),
                "solve_runtime_s": runtime,
                "time_limit_s": float(time_limit_s),
                "share_of_limit": runtime / float(time_limit_s),
                "applied": rec.get("applied"),
                "reason": rec.get("reason"),
                "formed_count_after": scored[idx][0],
                "quality_after": scored[idx][1],
            }
        )
    return rows


def _pair_value(metrics: Mapping[str, Any], name: str) -> Any:
    value = metrics.get(name)
    if isinstance(value, tuple):
        value = value[0]
    return value


def diagnose_replication(
    cell: Any,
    seed: int,
    method: str,
    result: Any,
    *,
    run_id: str = "",
) -> dict[str, list[dict[str, Any]]]:
    """Diagnostic tables of one finished Replication (an ``S10WorkerResult``).

    The instance is rebuilt in the calling process from the Cell and the seed (a pure function of
    both), exactly as the worker built it.
    """
    from evaluation.s9.runner import _build_exp_instance
    from evaluation.s10.observer import sim_instance
    from evaluation.s10.placement import build_instance

    exp_inst = _build_exp_instance(build_instance(cell, int(seed)), cell.config)
    sim_run, worker = result.sim_run, result.worker
    audit = worker.info["recovery_audit"]
    ident = dict(run_id=run_id, config_id=cell.config_id, method=method, seed=int(seed))
    sim_inst = sim_instance(exp_inst, sim_run)
    limit = float(getattr(exp_inst.config, "cpsat_max_time_s", 60.0))
    replication = {
        **_ident(run_id, cell.config_id, method, seed),
        "events": len(sim_run.event_log),
        "lost_games": _pair_value(worker.metrics, "lost_games"),
        "restored_games": _pair_value(worker.metrics, "restored_games"),
        "recovery_rate": _pair_value(worker.metrics, "recovery_rate"),
        "solves": sum(
            1 for r in (worker.solver_trace or ()) if r.get("reason") in SOLVE_REASONS
        ),
        "runtime_s": _pair_value(worker.metrics, "runtime_s"),
        "replay_mismatch": bool(audit.event_replay_mismatch),
    }
    return {
        "lost": extract_lost_games(exp_inst, sim_run, audit, **ident),
        "emptied": extract_emptied_games(exp_inst, sim_run, audit, **ident),
        "solves": extract_solves(sim_inst, audit, worker.solver_trace, time_limit_s=limit, **ident),
        "replication": [replication],
    }


# ---------------------------------------------------------------------------------------
# Run driver
# ---------------------------------------------------------------------------------------
def _default_startup(seeds: Sequence[int], cell_id: str):
    """The S10 start-up checks for a development run (design P4); writes nothing."""
    from evaluation.s10.guards import amendments as am
    from evaluation.s10.guards import startup

    result = startup.run_startup("diagnostic", {cell_id: list(seeds)})
    am.write_v1_lock(result.v1_state)
    return result


def run_diagnostic(
    run_id: str,
    *,
    cell: Any = None,
    seeds: Optional[Sequence[int]] = None,
    methods: Optional[Sequence[str]] = None,
    startup: Optional[Callable[..., Any]] = None,
    in_process: bool = False,
    development_root: str | Path = C.DEVELOPMENT_ROOT,
    results_root: str | Path = C.RESULTS_ROOT,
    repo_root: str | Path = C.REPO_ROOT,
) -> int:
    """Run the diagnostic and write its tables. Returns the exit code (0, or 8 with failure rows).

    In production ``cell``, ``seeds`` and ``methods`` are left out: they come from
    ``configs/diagnostic.toml`` and the start-up checks run first. A test supplies its own Cell,
    Fixture_Seeds, methods and a ``startup`` stub; a custom ``seeds`` without a ``startup`` is refused.
    """
    from evaluation.s9.runner import run_one_worker
    from evaluation.s10 import config as s10_config
    from evaluation.s10.outputs import ManifestContext, RunRecord
    from evaluation.s10.worker import replication_worker

    if seeds is not None and startup is None:
        raise ValueError("custom seeds need an explicit startup stub; the production run uses 1300 to 1309")
    if cell is None:
        cell = s10_config.load_cells("diagnostic", development_root=Path(development_root))[0]
    seeds = tuple(int(s) for s in (seeds if seeds is not None else cell.seeds))
    methods = tuple(methods if methods is not None else cell.methods)
    (startup or _default_startup)(seeds, cell.config_id)

    context = ManifestContext.from_cells(
        [cell], run_id=run_id, run_type="diagnostic", evidence_label="development"
    )
    record = RunRecord(
        context, development_root=development_root, results_root=results_root, repo_dir=repo_root
    )
    record.create()
    tables: dict[str, list[dict[str, Any]]] = {"lost": [], "emptied": [], "solves": [], "replication": []}
    failures: list[dict[str, Any]] = []
    planned = len(seeds) * len(methods)
    done = 0
    for seed in seeds:
        for method in methods:
            payload = {"cell": cell, "seed": int(seed), "method": method, "config_id": cell.config_id}
            outcome = run_one_worker(
                replication_worker, payload, timeout_s=float(cell.timeout_s), in_process=in_process
            )
            if outcome.result is None or outcome.result.worker.error is not None:
                failures.append(
                    {
                        **_ident(run_id, cell.config_id, method, seed),
                        "failure_type": outcome.failure_type or "error",
                        "description": outcome.description
                        or (outcome.result.worker.error if outcome.result is not None else ""),
                    }
                )
            else:
                part = diagnose_replication(cell, seed, method, outcome.result, run_id=run_id)
                for key, rows in part.items():
                    tables[key].extend(rows)
            done += 1
            record.write_progress(completed=done, planned=planned, current={"seed": seed, "method": method})

    writer = record.writer
    spec = {
        "diag_lost_games.csv": ("lost", LOST_GAME_COLUMNS, "loss units with n_before >= L and n_after < L (R14.3)"),
        "diag_emptied_games.csv": ("emptied", EMPTIED_COLUMNS, "games with a player before a cancellation event and none after it (R14.4)"),
        "diag_solves.csv": ("solves", SOLVE_COLUMNS, "one row per solve of the solver trace (R14.5)"),
        "diag_replications.csv": ("replication", REPLICATION_COLUMNS, "one row per finished Replication"),
    }
    for name, (key, columns, derivation) in spec.items():
        writer.write_csv(
            f"diagnostic/{name}",
            tables[key],
            columns,
            row_filter=f"every Replication of run {run_id}",
            derivation=derivation,
            evidence_label="development",
        )
    writer.write_csv(
        "diagnostic/diag_failures.csv",
        failures,
        FAILURE_COLUMNS,
        row_filter=f"every Replication of run {run_id}",
        derivation="Replications that timed out or raised",
        evidence_label="development",
    )
    return record.complete(failure_rows=len(failures))


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="evaluation.s10.diagnostic", description=__doc__.split("\n")[0])
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args(list(argv) if argv is not None else None)
    import multiprocessing

    multiprocessing.set_start_method("spawn", force=True)
    from evaluation.s10.guards.startup import StartupRefusal

    try:
        return run_diagnostic(args.run_id)
    except StartupRefusal as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return int(exc.exit_code)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
