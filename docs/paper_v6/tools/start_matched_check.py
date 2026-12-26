"""Read-only: start-matched check for LR at p = 0.30 (paper Section 7.1) and the 'restored' recomputation.

Reads s9r_recovery_raw.csv only. Writes nothing. Run from the project root:
    python3 docs/paper_v6/tools/start_matched_check.py

time_zero_raw_sha256 is the SHA-256 of the sorted (player, game) pairs of a method's
time-zero assignment. LR starts from the B3-repair assignment and baseline B3 from the greedy B3
assignment. Equal hashes on a seed mean the two time-zero assignments are identical, so the
repair step of B3-repair changed nothing on that seed.
Ties use the frozen rounding of the statistics protocol (differences rounded to 6 decimals).
"""
from __future__ import annotations

import csv
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RAW = (ROOT / "evaluation" / "results_v4" / "runs" / "s9c-20261207T082806Z-recovery" / "recovery" / "s9r_recovery_raw.csv")
CFG = "S9R_FINAL_p030"


def num(x: str):
    return None if x == "" else float(x)


def main() -> None:
    with RAW.open(newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["config_id"] == CFG]
    by = {}
    for r in rows:
        by[(r["method"], int(r["seed"]))] = r
    seeds = sorted({int(r["seed"]) for r in rows})
    lr = {s: by[("S9-Recovery-Main", s)] for s in seeds}
    b3 = {s: by[("B3", s)] for s in seeds}
    matched = [s for s in seeds if lr[s]["time_zero_raw_sha256"] == b3[s]["time_zero_raw_sha256"]]
    print(f"seeds {len(seeds)}; seeds where LR and B3 have the same time-zero assignment: {len(matched)}")
    lr_def = [s for s in matched if num(lr[s]["recovery_rate"]) is not None]
    b3_def = [s for s in matched if num(b3[s]["recovery_rate"]) is not None]
    both = [s for s in matched if s in set(lr_def) and s in set(b3_def)]
    print(f"defined on matched seeds: LR {len(lr_def)}, B3 {len(b3_def)}, both (paired) {len(both)}")
    mlr = statistics.mean(num(lr[s]["recovery_rate"]) for s in both)
    mb3 = statistics.mean(num(b3[s]["recovery_rate"]) for s in both)
    print(f"mean per-seed recovery rate on the {len(both)} paired seeds: LR {mlr:.6f}, B3 {mb3:.6f}")
    print(f"  (LR over all {len(lr_def)} LR-defined matched seeds {statistics.mean(num(lr[s]['recovery_rate']) for s in lr_def):.6f}; "
          f"B3 over all {len(b3_def)} B3-defined {statistics.mean(num(b3[s]['recovery_rate']) for s in b3_def):.6f})")
    d = [round(num(lr[s]["recovery_rate"]) - num(b3[s]["recovery_rate"]), 6) for s in both]
    print(f"LR higher / equal / lower on paired seeds: {sum(x > 0 for x in d)} / {sum(x == 0 for x in d)} / {sum(x < 0 for x in d)}")
    print(f"mean paired difference {statistics.mean(d):.6f}")
    # pooled over matched seeds
    for name, tab in (("LR", lr), ("B3", b3)):
        rest = sum(int(float(tab[s]["restored_games"])) for s in matched)
        lost = sum(int(float(tab[s]["lost_games"])) for s in matched)
        rest_b = sum(int(float(tab[s]["restored_games"])) for s in both)
        lost_b = sum(int(float(tab[s]["lost_games"])) for s in both)
        print(f"{name}: pooled over all {len(matched)} matched seeds {rest} of {lost}; over the {len(both)} paired seeds {rest_b} of {lost_b}")
    # does the matched set differ from the others?
    other = [s for s in seeds if s not in set(matched)]
    for name, tab in (("LR", lr), ("B3", b3)):
        o = [num(tab[s]["recovery_rate"]) for s in other if num(tab[s]["recovery_rate"]) is not None]
        m = [num(tab[s]["recovery_rate"]) for s in matched if num(tab[s]["recovery_rate"]) is not None]
        print(f"{name} mean per-seed recovery rate: matched seeds {statistics.mean(m):.3f} (n={len(m)}); "
              f"other seeds {statistics.mean(o):.3f} (n={len(o)})")
    # formed games at the end: do matched seeds look different? (formed_count is the final count)
    for name, tab in (("LR", lr), ("B3", b3)):
        fm = statistics.mean(float(tab[s]["formed_count"]) for s in matched)
        fo = statistics.mean(float(tab[s]["formed_count"]) for s in other)
        print(f"{name} final formed_count: matched {fm:.2f}, other {fo:.2f}")
    for name, tab in (("LR", lr), ("B3", b3)):
        lm = statistics.mean(float(tab[s]["lost_games"]) for s in matched)
        lo = statistics.mean(float(tab[s]["lost_games"]) for s in other)
        print(f"{name} lost games per seed: matched {lm:.2f}, other {lo:.2f}")
    # does the B3-repair start of LR differ from B3 on the other seeds (repair changed something)?
    print(f"seeds where the starts differ: {len(other)}")

    # --- recomputation of what restored_games counts (see the 'restored' note) ---
    print("\n--- consistency of restored_games with the event-level definition (identity: rate = restored / lost)")
    for name in ("S9-Recovery-Main", "B3", "S9-Recovery-CPSAT", "S9-Recovery-LQ-Greedy"):
        sel = [r for r in rows if r["method"] == name]
        bad = 0
        n_def = 0
        for r in sel:
            rr = num(r["recovery_rate"])
            if rr is None:
                continue
            n_def += 1
            if abs(rr * float(r["lost_games"]) - float(r["restored_games"])) > 1e-9:
                bad += 1
        print(f"{name}: rows with defined rate {n_def}, identity failures {bad}, "
              f"sum restored {sum(int(float(r['restored_games'])) for r in sel)}, sum lost {sum(int(float(r['lost_games'])) for r in sel)}")


if __name__ == "__main__":
    main()
