"""Task-19 development diagnostic: test the fixed-holder mechanism directly.

Diagnostic only (development seeds 1300-1309, S9R_TUNE_p030); writes one CSV.
The captured rolling runs were produced under the v1 holder rule, which fixed
every other ``x`` of a holder to its current value.  ``LegacyHolderPlan``
re-creates that rule so the in-process replay of each run's ``solver_failed``
seeds reaches the same 60 failing solves.  At each one the identical reduced
model is rebuilt and checked for feasibility under variants of the holder rule:

* ``legacy``       -- v1 rule as built (production result: INFEASIBLE);
* ``relax_subL``   -- v1 rule, holder fixings dropped only on non-fixed games
                      whose post-direct roster is below L;
* ``relax_atL``    -- v1 rule, holder fixings dropped only on non-fixed games
                      whose post-direct roster is at or above L;
* ``relax_all``    -- v1 rule, every non-fixed-game holder fixing dropped;
* ``corrected``    -- the production ``_ReoptPlan`` (holder x = 0 only on games
                      overlapping an excluded game it holds).

Usage::

    python3 evaluation/s9_development/rolling_holder_mechanism_check.py \
        --out evaluation/s9_development/rolling_holder_mechanism_check.csv \
        RUN_ID [RUN_ID ...]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ortools.sat.python import cp_model  # noqa: E402

import engine.methods.s9_recovery_competitors as comp  # noqa: E402
from evaluation.s9 import runner  # noqa: E402
from evaluation.s9.config import load_s9_config  # noqa: E402

TUNE_CONFIG = ROOT / "evaluation/configs/s9/s9_recovery_rolling_tuning.toml"
RUNS = ROOT / "evaluation/s9_development/runs"
VARIANTS = ("legacy", "relax_subL", "relax_atL", "relax_all", "corrected")
COLUMNS = (
    "run_id", "method", "seed", "event_index", "event_kind",
    "n_excluded_games", "n_holders", "n_holder_pairs_free_subL",
    "n_holder_pairs_free_atL", *VARIANTS,
)


class LegacyHolderPlan(comp._ReoptPlan):
    """The v1 rule: every other x of a holder is fixed to its current value.

    ``mode`` selects which non-fixed games keep the holder fixing: ``"all"``
    (v1), ``"subL"`` (fixings only on games below L), ``"atL"`` (only on games
    at or above L), ``"none"`` (no holder fixings).
    """

    mode = "all"

    def fixed_value(self, pid: str, gid: str) -> Optional[int]:
        if gid in self.fixed_games:
            return 1 if (pid, gid) in self.current else 0
        if pid in self.unavailable:
            return 0
        if pid in self.holders:
            below = self._roster.get(gid, 0) < self.lower[gid]
            keep = (
                self.mode == "all"
                or (self.mode == "subL" and below)
                or (self.mode == "atL" and not below)
            )
            if keep:
                return 1 if (pid, gid) in self.current else 0
        return None

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._roster = Counter(gid for _pid, gid in self.current)


def legacy_plan(mode: str):
    """Return a LegacyHolderPlan subclass fixed to ``mode``."""
    return type(f"LegacyHolderPlan_{mode}", (LegacyHolderPlan,), {"mode": mode})


def feasibility(inst, plan) -> str:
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


def replay(run_ids, seeds_by_run=None) -> list[dict]:
    """Replay the captured runs' failed seeds under the v1 rule; return rows.

    ``seeds_by_run`` optionally limits a run to a subset of its failed seeds.
    """
    rows: list[dict] = []
    production_plan = comp._ReoptPlan
    comp._ReoptPlan = legacy_plan("all")  # drive the replay under the v1 rule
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
            args_ = (state, frozen, frozenset(fixed), self._unavailable(state, t))
            base = legacy_plan("all")(*args_)
            roster = Counter(gid for _p, gid in base.current)
            free_pairs = [(p, g) for p, g in base.current
                          if p in base.holders and g not in base.fixed_games
                          and g not in base.excluded and p not in base.unavailable]
            row = {
                "run_id": current["run_id"], "method": self.method_id,
                "seed": comp._TRACE_CONTEXT["seed"], "event_index": index,
                "event_kind": event.kind,
                "n_excluded_games": len(base.excluded),
                "n_holders": len(base.holders),
                "n_holder_pairs_free_subL": sum(
                    roster[g] < base.lower[g] for _p, g in free_pairs),
                "n_holder_pairs_free_atL": sum(
                    roster[g] >= base.lower[g] for _p, g in free_pairs),
            }
            # relax_subL drops fixings on sub-L games -> keep only atL fixings.
            for name, factory in (
                ("legacy", legacy_plan("all")),
                ("relax_subL", legacy_plan("atL")),
                ("relax_atL", legacy_plan("subL")),
                ("relax_all", legacy_plan("none")),
                ("corrected", production_plan),
            ):
                row[name] = feasibility(state.instance, factory(*args_))
            rows.append(row)
        return attempted

    comp._SolverHandler._reoptimize = wrapped
    try:
        cfg = load_s9_config(TUNE_CONFIG, enforce_method_roles=True)
        (cell,) = runner.resolve_cells(cfg, run_type="development")
        for run_id in run_ids:
            run_dir = RUNS / run_id
            meta = json.loads((run_dir / "run.json").read_text())
            (method,) = meta["method_ids"]
            with (run_dir / "failures.csv").open(newline="") as fh:
                seeds = sorted({int(r["seed"]) for r in csv.DictReader(fh)
                                if r["failure_type"] == "solver_failed"})
            if any(not 1300 <= s <= 1309 for s in seeds):
                raise SystemExit("refusing a seed outside the tuning subset 1300-1309")
            if seeds_by_run is not None:
                seeds = [s for s in seeds if s in seeds_by_run.get(run_id, ())]
            current["run_id"] = run_id
            for seed in seeds:
                runner.dynamic_worker({
                    "scenario": cell.scenario, "config": cell.config, "seed": seed,
                    "method": method, "sim_params": cell.sim_params,
                    "config_id": cell.config_id,
                })
    finally:
        comp._SolverHandler._reoptimize = original
        comp._ReoptPlan = production_plan
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("run_ids", nargs="+")
    args = parser.parse_args(argv)
    rows = replay(args.run_ids)
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    for name in VARIANTS:
        print(name, dict(Counter(r[name] for r in rows)))
    print(f"{len(rows)} failed solves")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
