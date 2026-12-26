"""Task 24 final recovery analysis driver (new file; calls frozen analysis code).

Reads one complete final recovery run (``S9R_FINAL_p020``/``S9R_FINAL_p030``,
Recovery_Seeds 1500-1699) and writes into its ``reports/`` folder the primary
(p=0.30), exploratory (p=0.20) and secondary statistics, the addendum-bound
mechanism and runtime families with independent Holm checks, the solver trace
check, and per-competitor solver_failed counts. All statistics come from the
frozen ``evaluation/s9/analyze_recovery.py``; this driver only supplies the
final ids and the addendum-ordered pairs.

    PYTHONPATH=. python3 evaluation/results_v4/task24_final_analysis.py --run-id <id>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from evaluation.s9 import paths as s9_paths
from evaluation.s9.analyze_recovery import (
    analyze_recovery,
    competitor_pairs_from_addendum,
    write_recovery_analysis,
)
from evaluation.s9.config import sha256_file

SEEDS = tuple(range(1500, 1700))
PRIMARY = "S9R_FINAL_p030"
EXPLORATORY = "S9R_FINAL_p020"
MAIN = "S9-Recovery-Main"
COMPETITORS = ("S9-Recovery-LQ-Greedy", "S9-Recovery-CPSAT", "S9-Recovery-Rolling")
ADDENDUM = ".kiro/specs/s9-static-formation-recovery-v4/amendment_recovery_v2.json"


def solver_failed_counts(raw, events, failures) -> pd.DataFrame:
    rows = []
    for config_id in (EXPLORATORY, PRIMARY):
        for method in COMPETITORS:
            r = raw[(raw["config_id"] == config_id) & (raw["method"] == method)]
            e = events[(events["config_id"] == config_id) & (events["method"] == method)]
            f = failures[(failures["config_id"] == config_id) & (failures["method"] == method)]
            solves = e[e["solver_status"].astype(str).str.len() > 0]
            failed = solves[~solves["solver_status"].isin(["OPTIMAL", "FEASIBLE"])]
            rows.append(
                {
                    "config_id": config_id,
                    "method": method,
                    "n_raw_rows": int(len(r)),
                    "n_planned": len(SEEDS),
                    "n_failure_rows_solver_failed": int((f["failure_type"] == "solver_failed").sum()),
                    "n_failure_rows_total": int(len(f)),
                    "n_solver_event_rows": int(len(e)),
                    "n_solves_failed_status": int(len(failed)),
                    "n_seeds_with_failed_solve": int(failed["seed"].nunique()),
                    "solver_status_counts": json.dumps(
                        {str(k): int(v) for k, v in solves["solver_status"].value_counts().items()},
                        sort_keys=True,
                    ),
                    "raw_solver_status_counts": json.dumps(
                        {str(k): int(v) for k, v in r["solver_status"].fillna("").astype(str).value_counts().items()},
                        sort_keys=True,
                    ),
                }
            )
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-id", required=True)
    args = ap.parse_args()
    root = s9_paths.REPO_ROOT
    run_dir = s9_paths.RESULTS_V4_DIR / "runs" / args.run_id
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    if run.get("status") != "complete":
        raise SystemExit(f"{args.run_id} is not complete")
    if tuple(run["seeds"]) != SEEDS:
        raise SystemExit("run seeds are not Recovery_Seeds 1500-1699")
    rec = run_dir / "recovery"
    raw = pd.read_csv(rec / "s9r_recovery_raw.csv")
    reliability = pd.read_csv(rec / "s9r_recovery_reliability.csv")
    events = pd.read_csv(rec / "s9r_recovery_solver_events.csv", keep_default_na=False, low_memory=False)
    failures = pd.read_csv(run_dir / "failures.csv")
    addendum = json.loads((root / ADDENDUM).read_text(encoding="utf-8"))
    pairs = competitor_pairs_from_addendum(addendum)
    result = analyze_recovery(
        raw,
        main_id=MAIN,
        reliability=reliability,
        planned_seeds=SEEDS,
        primary_config_id=PRIMARY,
        exploratory_config_id=EXPLORATORY,
        competitor_pairs=pairs,
        failures=failures,
        solver_events=events,
    )
    out = run_dir / "reports"
    out.mkdir(exist_ok=True)
    written = write_recovery_analysis(result, out, sources=[str(rec / "s9r_recovery_raw.csv")])
    result.solver_trace_check.to_csv(out / "s9r_recovery_solver_trace_check.csv", index=False)
    solver_failed_counts(raw, events, failures).to_csv(
        out / "competitor_solver_failed_counts.csv", index=False
    )
    prov = {
        "run_id": args.run_id,
        "evidence_status": "confirmatory (p=0.30 only); p=0.20 exploratory",
        "addendum_path": ADDENDUM,
        "addendum_sha256": sha256_file(root / ADDENDUM),
        "ordered_pairs": [list(p) for p in pairs],
        "primary_config_id": PRIMARY,
        "exploratory_config_id": EXPLORATORY,
        "raw_sha256": sha256_file(rec / "s9r_recovery_raw.csv"),
        "solver_events_sha256": sha256_file(rec / "s9r_recovery_solver_events.csv"),
        "driver_sha256": sha256_file(Path(__file__)),
        "outputs": sorted(str(p.relative_to(run_dir)) for p in written.values()),
    }
    (out / "task24_analysis_provenance.json").write_text(
        json.dumps(prov, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(prov, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
