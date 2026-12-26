"""Task 12 fallback identity/determinism/runtime/measurement checks.

The candidate failed R5.3, so the B3-repair reframing is the recommended
fallback.  This script runs only the permitted fallback checks: structural
identity S9-B3-repair == B3-repair, Evaluator-scored equality, zero
violations, determinism inputs, and runtime/edge measurements on development
seeds.  It does not run a B3-repair self-improvement gate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import pandas as pd

from engine import evaluate, get_method
from evaluation import generator as gen
from evaluation.s9 import runner as s9_runner
from evaluation.s9.config import load_s9_config

SEEDS = tuple(range(1300, 1330))
PRIMARY = ("S9D_CAND_500x10", "S9D_CAND_250x25")
COLUMNS = (
    "config_id",
    "seed",
    "alias_raw_sha256",
    "v3_raw_sha256",
    "ordered_tuple_equal",
    "evaluator_obj_equal",
    "viol_ineligible",
    "viol_over_capacity",
    "viol_overlap",
    "viol_duplicate",
    "runtime_s",
    "n_edges",
)


def _raw_sha(raw) -> str:
    payload = json.dumps([list(item) for item in raw], separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output", default="")
    parser.add_argument("--summary", required=True)
    args = parser.parse_args()

    cfg = load_s9_config(
        "evaluation/configs/s9/s9_candidate_development.toml",
        enforce_method_roles=True,
    )
    cells = {
        cell.config_id: cell
        for cell in s9_runner.resolve_cells(
            cfg, run_type="candidate_development"
        )
    }
    alias = get_method("S9-B3-repair")
    v3 = get_method("B3-repair")
    rows = []
    for config_id in PRIMARY:
        cell = cells[config_id]
        for seed in SEEDS:
            inst = gen.generate(seed, cell.scenario)
            exp_inst = s9_runner._build_exp_instance(inst, cell.config)
            graph = s9_runner.build_graph(exp_inst)
            t0 = time.perf_counter()
            alias_result = alias(
                exp_inst.players, exp_inst.games, exp_inst.config
            )
            runtime_s = time.perf_counter() - t0
            v3_result = v3(
                exp_inst.players, exp_inst.games, exp_inst.config
            )
            alias_raw = tuple(
                (str(pid), str(gid)) for pid, gid in alias_result.raw
            )
            v3_raw = tuple(
                (str(pid), str(gid)) for pid, gid in v3_result.raw
            )
            ev = evaluate(exp_inst, graph, alias_raw)
            rows.append(
                {
                    "config_id": config_id,
                    "seed": seed,
                    "alias_raw_sha256": _raw_sha(alias_raw),
                    "v3_raw_sha256": _raw_sha(v3_raw),
                    "ordered_tuple_equal": alias_raw == v3_raw,
                    "evaluator_obj_equal": (
                        ev.static_obj == alias_result.evaluation.static_obj
                    ),
                    "viol_ineligible": int(ev.violations["ineligible"]),
                    "viol_over_capacity": int(
                        ev.violations["over_capacity"]
                    ),
                    "viol_overlap": int(ev.violations["overlap"]),
                    "viol_duplicate": int(ev.violations["duplicate"]),
                    "runtime_s": runtime_s,
                    "n_edges": int(graph.pi.size),
                }
            )

    frame = pd.DataFrame(rows, columns=list(COLUMNS))
    out_path = Path(args.output)
    if args.output:
        s9_runner.write_s9_csv(
            out_path,
            frame.to_dict("records"),
            COLUMNS,
            role="development",
            config=cfg.raw,
            seeds=SEEDS,
            sources=("engine/methods/s9_b3_repair_fallback.py",),
            extra={
                "run_id": args.run_id,
                "selection_path": "fallback",
                "derivation": (
                    "S9-B3-repair structural identity to unchanged B3-repair, "
                    "Evaluator-scored equality, violations, runtime, edges"
                ),
                "evidence_status": "development-only",
            },
        )
    summary = {
        "run_id": args.run_id,
        "selection_path": "fallback",
        "method": "S9-B3-repair",
        "n_rows": len(frame),
        "identity_all": bool(frame["ordered_tuple_equal"].all()),
        "evaluator_obj_equal_all": bool(
            frame["evaluator_obj_equal"].all()
        ),
        "violations_zero": bool(
            (frame[
                [
                    "viol_ineligible",
                    "viol_over_capacity",
                    "viol_overlap",
                    "viol_duplicate",
                ]
            ] == 0).all().all()
        ),
        "runtime_mean": float(frame["runtime_s"].mean()),
        "runtime_median": float(frame["runtime_s"].median()),
        "n_edges_mean": float(frame["n_edges"].mean()),
        "raw_sha256_by_config_seed": {
            f"{row.config_id}:{int(row.seed)}": row.alias_raw_sha256
            for row in frame.itertuples()
        },
    }
    Path(args.summary).write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    print(
        json.dumps(
            {
                key: value
                for key, value in summary.items()
                if key != "raw_sha256_by_config_seed"
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())