"""Task 19 development competitor analysis (development-only evidence).

Reads one complete ``S9R_COMP`` run directory and writes, into its
``reports/`` folder:

* the recovery primary/exploratory/secondary statistics with ``S9D-`` ids;
* the addendum-bound ``S9_RECOVERY_MECHANISM`` and ``S9_RECOVERY_RUNTIME``
  families on ``S9R_COMP_p030`` with their independent Holm checks;
* the solver-trace completeness check;
* ``competitor_solver_failed_counts.csv``: per competitor and config, the
  replications with failed solves, read from the solver-event CSV and the raw
  ``solver_status`` column.

Nothing here is a confirmatory claim: the seeds are Development_Seeds
1300-1329 and the ids are ``S9D-`` ids.

    python3 -m evaluation.s9_development.task19_competitor_analysis \\
        --run-id <run_id> --addendum-path <approved addendum>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import pandas as pd

from evaluation.s9 import paths as s9_paths
from evaluation.s9.analyze_recovery import (
    analyze_recovery,
    competitor_pairs_from_addendum,
    write_recovery_analysis,
)
from evaluation.s9.config import sha256_file

DEVELOPMENT_SEEDS = tuple(range(1300, 1330))
PRIMARY = "S9R_COMP_p030"
EXPLORATORY = "S9R_COMP_p020"
MAIN = "S9D-Recovery-Main"
COMPETITORS = ("S9D-Recovery-LQ-Greedy", "S9D-Recovery-CPSAT", "S9D-Recovery-Rolling")


def solver_failed_counts(
    raw: pd.DataFrame, solver_events: pd.DataFrame, failures: pd.DataFrame
) -> pd.DataFrame:
    """Per (config, competitor): published rows, failed solves, failure rows."""
    rows = []
    events = solver_events.copy()
    events["applied_bool"] = events["applied"].astype(str).str.lower().eq("true")
    for config_id in (EXPLORATORY, PRIMARY):
        for method in COMPETITORS:
            r = raw[(raw["config_id"] == config_id) & (raw["method"] == method)]
            e = events[(events["config_id"] == config_id) & (events["method"] == method)]
            f = failures[(failures["config_id"] == config_id) & (failures["method"] == method)]
            solves = e[e["solver_status"].astype(str).str.len() > 0] if not e.empty else e
            failed = solves[~solves["solver_status"].isin(["OPTIMAL", "FEASIBLE"])] if not solves.empty else solves
            rows.append(
                {
                    "config_id": config_id,
                    "method": method,
                    "n_raw_rows": int(len(r)),
                    "n_planned": len(DEVELOPMENT_SEEDS),
                    "n_failure_rows_solver_failed": int((f["failure_type"] == "solver_failed").sum()) if not f.empty else 0,
                    "n_failure_rows_total": int(len(f)),
                    "n_solver_event_rows": int(len(e)),
                    "n_solves_failed_status": int(len(failed)),
                    "n_seeds_with_failed_solve": int(failed["seed"].nunique()) if not failed.empty else 0,
                    "solver_status_counts": json.dumps(
                        {str(k): int(v) for k, v in solves["solver_status"].value_counts().items()}
                        if not solves.empty else {},
                        sort_keys=True,
                    ),
                    "raw_solver_status_counts": json.dumps(
                        {str(k): int(v) for k, v in r["solver_status"].fillna("").astype(str).value_counts().items()},
                        sort_keys=True,
                    ),
                }
            )
    return pd.DataFrame(rows)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--addendum-path", required=True)
    args = parser.parse_args(argv)

    root = s9_paths.REPO_ROOT
    run_dir = s9_paths.S9_DEVELOPMENT_DIR / "runs" / args.run_id
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    if run.get("status") != "complete":
        raise SystemExit(f"{args.run_id} is not complete")
    if tuple(run["seeds"]) != DEVELOPMENT_SEEDS:
        raise SystemExit("run seeds are not Development_Seeds 1300-1329")
    rec = run_dir / "recovery"
    raw = pd.read_csv(rec / "s9r_recovery_raw.csv")
    reliability = pd.read_csv(rec / "s9r_recovery_reliability.csv")
    solver_events = pd.read_csv(rec / "s9r_recovery_solver_events.csv", keep_default_na=False)
    failures = pd.read_csv(run_dir / "failures.csv")
    addendum = json.loads((root / args.addendum_path).read_text(encoding="utf-8"))
    pairs = competitor_pairs_from_addendum(addendum, development=True)

    result = analyze_recovery(
        raw,
        main_id=MAIN,
        reliability=reliability,
        planned_seeds=DEVELOPMENT_SEEDS,
        primary_config_id=PRIMARY,
        exploratory_config_id=EXPLORATORY,
        competitor_pairs=pairs,
        failures=failures,
        solver_events=solver_events,
    )
    out = run_dir / "reports"
    out.mkdir(exist_ok=True)
    sources = [str(rec / "s9r_recovery_raw.csv")]
    written = write_recovery_analysis(result, out, sources=sources)
    trace = result.solver_trace_check
    trace.to_csv(out / "s9r_recovery_solver_trace_check.csv", index=False)
    counts = solver_failed_counts(raw, solver_events, failures)
    counts.to_csv(out / "competitor_solver_failed_counts.csv", index=False)
    provenance = {
        "run_id": args.run_id,
        "evidence_status": "development-only",
        "addendum_path": args.addendum_path,
        "addendum_sha256": sha256_file(root / args.addendum_path),
        "ordered_pairs": [list(p) for p in pairs],
        "primary_config_id": PRIMARY,
        "exploratory_config_id": EXPLORATORY,
        "planned_seeds": [DEVELOPMENT_SEEDS[0], DEVELOPMENT_SEEDS[-1]],
        "raw_sha256": sha256_file(rec / "s9r_recovery_raw.csv"),
        "solver_events_sha256": sha256_file(rec / "s9r_recovery_solver_events.csv"),
        "script_sha256": sha256_file(Path(__file__)),
        "outputs": sorted(
            [str(p.relative_to(run_dir)) for p in written.values()]
            + ["reports/s9r_recovery_solver_trace_check.csv",
               "reports/competitor_solver_failed_counts.csv"]
        ),
    }
    (out / "task19_analysis_provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(provenance, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
