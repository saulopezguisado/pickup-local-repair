"""Read-only: seeds where B3-repair forms fewer games than the exact solver (paper Section 8, A.5).

Reads the final exact run's raw file only. Writes nothing. Run from the project root:
    python3 docs/paper_v6/tools/exact_gap_seeds.py
Formation gap = (games formed by B5 - games formed by B3-repair) / games formed by B5, defined when
B5 forms at least one game. A positive gap means B3-repair formed fewer games than B5.
"""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RAW = (ROOT / "evaluation" / "results_v4" / "runs" / "s9c-20261207T072809Z-exact" / "exact" / "s9c_exact_raw.csv")
SIZES = [("S9C_EXACT_200x20", "200 × 20"), ("S9C_EXACT_250x25", "250 × 25"), ("S9C_EXACT_300x30", "300 × 30")]


def main() -> None:
    with RAW.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for cfg, label in SIZES:
        b5 = {int(r["seed"]): int(r["formed_count"]) for r in rows if r["config_id"] == cfg and r["method"] == "B5"}
        br = {int(r["seed"]): int(r["formed_count"]) for r in rows if r["config_id"] == cfg and r["method"] == "S9-Static-Main"}
        seeds = sorted(b5)
        assert seeds == sorted(br) and len(seeds) == 100
        defined = [s for s in seeds if b5[s] > 0]
        pos = [s for s in defined if br[s] < b5[s]]
        above = [s for s in seeds if br[s] > b5[s]]
        fewer = Counter(b5[s] - br[s] for s in pos)
        print(f"\n{label}: seeds {len(seeds)}, gap defined (B5 forms >= 1) {len(defined)}, "
              f"positive gap {len(pos)}, B3-repair above B5 on {len(above)}")
        print("  games fewer than B5 -> number of seeds:", dict(sorted(fewer.items())))
        print("  B5 games on positive-gap seeds:", dict(sorted(Counter(b5[s] for s in pos).items())),
              f"mean {sum(b5[s] for s in pos)/len(pos):.2f}")
        eq = [s for s in defined if br[s] == b5[s]]
        print("  B5 games on zero-gap seeds (B5 >= 1):", dict(sorted(Counter(b5[s] for s in eq).items())),
              f"mean {sum(b5[s] for s in eq)/len(eq):.2f}")
        by_level: dict[int, tuple[int, int]] = {}
        for s in defined:
            k = b5[s]
            a, b = by_level.get(k, (0, 0))
            by_level[k] = (a + (br[s] < b5[s]), b + 1)
        print("  positive-gap seeds / seeds, by number of games B5 forms:",
              {k: f"{a}/{b}" for k, (a, b) in sorted(by_level.items())})
        print("  seeds:", ", ".join(str(s) for s in pos))
        print("  per seed (seed: B5 games, B3-repair games):", "; ".join(f"{s}: {b5[s]}, {br[s]}" for s in pos))


if __name__ == "__main__":
    main()
