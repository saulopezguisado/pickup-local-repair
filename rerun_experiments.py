"""Re-run the experiments of the paper and compare them with the saved results.

  python rerun_experiments.py --list
  python rerun_experiments.py static                 # final static run (Section 6)
  python rerun_experiments.py exact                  # final exact-solver grid (Section 8)
  python rerun_experiments.py recovery               # final recovery run (Section 7), a few hours
  python rerun_experiments.py S10_BASE               # one robustness setting (Sections 5.6 and 7.7)
  python rerun_experiments.py robustness             # all 21 settings, many hours
  python rerun_experiments.py recovery --seeds 3     # first 3 seeds only, a quick check

It runs the same replication functions, settings and seeds as the study, one after another in one
process, and writes rerun_output/<name>.csv. Compared: formed games (static and exact), and lost
games, restored games and already-assigned players moved (recovery and robustness). Runtimes are not
compared. Methods that use the solver under a wall-clock limit (Global-CP, Rolling, B5) can differ on
a slower machine.
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from engine.metrics import dynamic_metrics  # noqa: E402
from evaluation.s9 import runner as s9  # noqa: E402
from evaluation.s9.config import load_s9_config  # noqa: E402
from evaluation.s10 import config as s10_config  # noqa: E402
from evaluation.s10 import worker as s10_worker  # noqa: E402

V4 = ROOT / "evaluation/results_v4/runs"
FINAL = {
    "static": ("s9_confirmatory_static", "confirmatory_static", "s9c-20261207T063249Z-static/static/s9c_static_raw.csv"),
    "exact": ("s9_confirmatory_exact", "confirmatory_exact", "s9c-20261207T072809Z-exact/exact/s9c_exact_raw.csv"),
    "recovery": ("s9_recovery_final", "recovery", "s9c-20261207T082806Z-recovery/recovery/s9r_recovery_raw.csv"),
}
S10_RAW = ROOT / "evaluation/results_v5/runs/s10f-20261212T185232Z/raw"
AMENDMENT = ROOT / ".kiro/specs/s10-robustness-v5/amendment_s10_v2.json"


def number(x):
    x = getattr(x, "value", x)
    if isinstance(x, (tuple, list)):
        x = x[0]
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else int(x)


def recovery_counts(sim_run, games):
    m = dynamic_metrics(sim_run.event_log, sim_run.kickoff_formed, games,
                        viability_instants_by_game=sim_run.viability_instants_by_game)
    return {"lost_games": number(m["lost_games"].value), "restored_games": number(m["restored_games"].value),
            "churn_total": sum(e.churn for e in sim_run.event_log)}


def compare(name, rows):
    """rows: iterable of (key dict, got dict, saved row). Writes the CSV and returns the number that differ."""
    out_dir = ROOT / "rerun_output"
    out_dir.mkdir(exist_ok=True)
    total = differ = 0
    with open(out_dir / f"{name}.csv", "w", newline="") as fh:
        writer = None
        for key, got, saved in rows:
            same = all(number(saved[k]) == v for k, v in got.items())
            total += 1
            differ += not same
            line = {**key, **got, "matches_saved": "yes" if same else "no"}
            if writer is None:
                writer = csv.DictWriter(fh, fieldnames=list(line))
                writer.writeheader()
            writer.writerow(line)
            fh.flush()
    print(f"{name}: {total} replications re-run, {differ} differ from the saved results", flush=True)
    return differ


def final_rows(which, max_seeds):
    config_name, run_type, raw = FINAL[which]
    cfg = load_s9_config(str(ROOT / f"evaluation/configs/s9/{config_name}.toml"))
    saved = pd.read_csv(V4 / raw).set_index(["config_id", "method", "seed"]).sort_index()
    for cell in s9.resolve_cells(cfg, run_type=run_type):
        have = saved.loc[cell.config_id]
        seeds = sorted({s for _, s in have.index})[:max_seeds]
        for seed in seeds:
            for method in [m for m in have.index.get_level_values(0).unique() if (m, seed) in have.index]:
                payload = {"scenario": cell.scenario, "config": cell.config, "seed": seed, "method": method,
                           "config_id": cell.config_id, "sim_params": cell.sim_params}
                key = {"setting": cell.config_id, "method": method, "seed": seed}
                if which == "recovery":
                    r = s9.dynamic_worker(payload)
                    got = {k: number(r.metrics[k]) for k in ("lost_games", "restored_games", "churn_total")}
                else:
                    r = s9.b5_worker(payload) if method == "B5" else s9.static_worker(payload)
                    info = r.info if hasattr(r, "info") else r.to_worker_result().info
                    got = {"formed_count": number(info["formed_count"])}
                yield key, got, have.loc[(method, seed)]


def robustness_rows(cell, max_seeds):
    saved = pd.read_csv(S10_RAW / f"{cell.config_id}_raw.csv").set_index(["method", "seed"])
    for seed in sorted({s for _, s in saved.index})[:max_seeds]:
        inst = s10_worker.build_instance(cell, seed)
        games = {g.id: g for g in inst.games}
        for method in cell.methods:
            if (method, seed) not in saved.index:
                continue
            run = s10_worker.replication_worker(
                {"cell": cell, "seed": seed, "method": method, "config_id": cell.config_id}).sim_run
            yield ({"setting": cell.config_id, "method": method, "seed": seed}, recovery_counts(run, games),
                   saved.loc[(method, seed)])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", nargs="*", help="static, exact, recovery, robustness, a setting id, or all")
    ap.add_argument("--seeds", type=int, default=None, help="only the first N seeds of each setting")
    ap.add_argument("--list", action="store_true", help="list the run names")
    args = ap.parse_args(argv)
    amendment = json.loads(AMENDMENT.read_text(encoding="utf-8"))
    cells = {c.config_id: c for c in s10_config.load_cells("final", v2=amendment)}
    if args.list or not args.run:
        print("\n".join([*FINAL, "robustness", *cells, "all"]))
        return 0
    names = []
    for n in args.run:
        names += [*FINAL, *cells] if n == "all" else list(cells) if n == "robustness" else [n]
    unknown = [n for n in names if n not in FINAL and n not in cells]
    if unknown:
        print("unknown run:", ", ".join(unknown), "(use --list)")
        return 2
    differ = 0
    for n in names:
        differ += compare(n, final_rows(n, args.seeds) if n in FINAL else robustness_rows(cells[n], args.seeds))
    return 1 if differ else 0


if __name__ == "__main__":
    sys.exit(main())
