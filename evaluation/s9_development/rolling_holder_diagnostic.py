"""Task-19 development diagnostic: attribute INFEASIBLE rolling solves.

Diagnostic only (development seeds 1300-1309, S9R_TUNE_p030); it writes one
CSV and no run output.  For each rolling grid run named on the command line,
it replays that run's ``solver_failed`` seeds in-process through the
production ``dynamic_worker``.  At every solve the production handler marks
failed, it rebuilds the same ``_ReoptPlan`` and reduced ``_ReoptModel``,
checks feasibility (objective cleared), then re-checks the identical model
with the fixed-holder fixings removed (``plan.holders = {}``).  INFEASIBLE
with holders and feasible without them attributes the failure to the
fixed-holder rule.  The production module is not edited; the wrapper is
installed by monkeypatching in this process only.

Usage::

    python3 evaluation/s9_development/rolling_holder_diagnostic.py \
        --out evaluation/s9_development/rolling_holder_diagnostic.csv \
        RUN_ID [RUN_ID ...]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ortools.sat.python import cp_model  # noqa: E402

import engine.methods.s9_recovery_competitors as comp  # noqa: E402
from evaluation.s9 import runner  # noqa: E402
from evaluation.s9.config import load_s9_config  # noqa: E402

TUNE_CONFIG = ROOT / "evaluation/configs/s9/s9_recovery_rolling_tuning.toml"
RUNS = ROOT / "evaluation/s9_development/runs"
COLUMNS = (
    "run_id", "method", "seed", "event_index", "event_kind",
    "production_solver_status", "n_excluded_games", "n_holders",
    "status_with_holder_fixings", "status_without_holder_fixings",
    "attributed_to_fixed_holder_rule",
)


def _feasibility(inst, plan) -> str:
    keep = tuple(g for g in inst.games if g.id not in plan.excluded)
    explicit = inst.explicit_edges
    if explicit is not None:
        ids = {g.id for g in keep}
        explicit = frozenset(e for e in explicit if e[1] in ids)
    reduced = comp.Instance(players=inst.players, games=keep, config=inst.config,
                            metadata=inst.metadata, explicit_edges=explicit)
    model = comp._ReoptModel(reduced, comp.build_graph(reduced), plan)
    model.model.clear_objective()
    solver = cp_model.CpSolver()
    solver.parameters.num_workers = 1
    solver.parameters.max_time_in_seconds = 30.0
    return solver.status_name(solver.solve(model.model))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("run_ids", nargs="+")
    args = parser.parse_args(argv)

    rows: list[dict] = []
    original = comp._SolverHandler._reoptimize
    current = {"run_id": ""}

    def wrapped(self, state, event, index, frozen, *, horizon_s=None):
        start = len(comp._TRACE)
        attempted = original(self, state, event, index, frozen, horizon_s=horizon_s)
        new = comp._TRACE[start:]
        if new and new[-1].get("reason") == comp.REASON_FAILED:
            t = int(event.time_s)
            fixed = set(frozen)
            if horizon_s is not None:
                fixed |= {g.id for g in state.instance.games
                          if state.kickoff_s(g.id) > t + horizon_s}
            plan = comp._ReoptPlan(state, frozen, frozenset(fixed),
                                   self._unavailable(state, t))
            with_h = _feasibility(state.instance, plan)
            n_holders = len(plan.holders)
            plan.holders = frozenset()
            without_h = _feasibility(state.instance, plan)
            rows.append({
                "run_id": current["run_id"], "method": self.method_id,
                "seed": comp._TRACE_CONTEXT["seed"], "event_index": index,
                "event_kind": event.kind,
                "production_solver_status": new[-1].get("solver_status"),
                "n_excluded_games": len(plan.excluded), "n_holders": n_holders,
                "status_with_holder_fixings": with_h,
                "status_without_holder_fixings": without_h,
                "attributed_to_fixed_holder_rule": (
                    with_h == "INFEASIBLE" and without_h in ("OPTIMAL", "FEASIBLE")
                ),
            })
        return attempted

    comp._SolverHandler._reoptimize = wrapped
    cfg = load_s9_config(TUNE_CONFIG, enforce_method_roles=True)
    (cell,) = runner.resolve_cells(cfg, run_type="development")
    for run_id in args.run_ids:
        run_dir = RUNS / run_id
        meta = json.loads((run_dir / "run.json").read_text())
        (method,) = meta["method_ids"]
        with (run_dir / "failures.csv").open(newline="") as fh:
            seeds = sorted({int(r["seed"]) for r in csv.DictReader(fh)
                            if r["failure_type"] == "solver_failed"})
        if any(not 1300 <= s <= 1309 for s in seeds):
            raise SystemExit("refusing a seed outside the tuning subset 1300-1309")
        current["run_id"] = run_id
        for seed in seeds:
            runner.dynamic_worker({
                "scenario": cell.scenario, "config": cell.config, "seed": seed,
                "method": method, "sim_params": cell.sim_params,
                "config_id": cell.config_id,
            })
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} failed solves; "
          f"{sum(r['attributed_to_fixed_holder_rule'] for r in rows)} attributed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
