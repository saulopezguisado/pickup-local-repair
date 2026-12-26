"""Stream-building timing check on Fixture_Seeds (amendment A2, decision D14; R2.5, R6.22).

R6.22 asks the report to give the mean time that each arrival mode needs to build its event
stream, measured on Fixture_Seeds, beside the runtime comparison. This module measures it. It
runs no method and no simulation: for each of the Baseline_Cell (Constant, the frozen sampler),
``S10_AR_PEAK`` (Peak_Hour) and ``S10_AR_BURST`` (Bursty) it builds the instance, builds the
stream once per seed and records the wall-clock time of the stream build alone (the instance
build and one untimed warm-up call per mode are outside the timer).

It writes ``evaluation/s10_development/codechecks/stream_timing_<utc>/stream_build_timing.csv``
and the Manifest, with the Evidence_Label ``development``. It is not a run, so it does not go
through the run seed guard; it refuses any seed outside the Fixture_Seeds 0 to 999 instead.

Run: ``PYTHONPATH=. .venv/bin/python -m evaluation.s10.stream_timing_check``.
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Sequence

from evaluation.s10 import arrivals
from evaluation.s10 import constants as C
from evaluation.s10.config import BASELINE_PATH, BASELINE_SHA256, load_cells
from evaluation.s10.outputs import ManifestContext, OutputWriter

__all__ = ["COLUMNS", "CHECK_CELLS", "DEFAULT_SEEDS", "run_check", "main"]

CHECK_CELLS: tuple[str, ...] = (C.BASELINE_CELL, "S10_AR_PEAK", "S10_AR_BURST")
DEFAULT_SEEDS: tuple[int, ...] = tuple(range(20))
COLUMNS: tuple[str, ...] = (
    "config_id",
    "arrival_mode",
    "stream_builder",
    "seed",
    "stream_build_s",
    "realised_arrivals",
    "n_players",
    "n_games",
)


def _refuse_non_fixture(seeds: Sequence[int]) -> None:
    lo, hi = C.FIXTURE_SEED_RANGE
    bad = [s for s in seeds if not (lo <= int(s) <= hi)]
    if bad:
        raise ValueError(f"the stream-timing check uses Fixture_Seeds {lo} to {hi} only; got {bad}")


def run_check(
    *,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    development_root: Path = C.DEVELOPMENT_ROOT,
    results_root: Path = C.RESULTS_ROOT,
    utc: Optional[str] = None,
) -> Path:
    """Measure and write the CSV. Returns the CSV path."""
    from evaluation.s9.runner import _build_exp_instance
    from evaluation.s10.placement import build_instance

    seeds = tuple(int(s) for s in seeds)
    if not seeds:
        raise ValueError("no seeds given")
    _refuse_non_fixture(seeds)
    stamp = utc or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    by_id = {c.config_id: c for c in load_cells("pilot")}
    cells = [by_id[cid] for cid in CHECK_CELLS]

    rows = []
    for cell in cells:
        warm = _build_exp_instance(build_instance(cell, seeds[0]), cell.config)
        arrivals.cell_stream(cell, warm, seeds[0])  # untimed warm-up of the builder
        for seed in seeds:
            exp_inst = _build_exp_instance(build_instance(cell, seed), cell.config)
            stream, builder, build_s = arrivals.cell_stream(cell, exp_inst, seed)
            rows.append(
                {
                    "config_id": cell.config_id,
                    "arrival_mode": cell.arrival_mode,
                    "stream_builder": builder,
                    "seed": seed,
                    "stream_build_s": float(build_s),
                    "realised_arrivals": len(stream.arriving_players),
                    "n_players": len(exp_inst.players),
                    "n_games": len(exp_inst.games),
                }
            )

    run_id = f"stream_timing_{stamp}"
    context = ManifestContext.from_cells(
        cells,
        run_id=run_id,
        run_type="codecheck",
        evidence_label="development",
        parent_config_paths=(str(BASELINE_PATH.relative_to(C.REPO_ROOT)),),
        parent_config_sha256=(BASELINE_SHA256,),
    )
    # The cells carry their production seed lists; this check used Fixture_Seeds only.
    context = dataclasses.replace(context, seeds=seeds, seed_list_sha256={})
    out_dir = Path(development_root) / "codechecks" / run_id
    writer = OutputWriter(
        out_dir, context, development_root=development_root, results_root=results_root
    )
    return writer.write_csv(
        "stream_build_timing.csv",
        rows,
        COLUMNS,
        seeds=seeds,
        row_filter=f"Fixture_Seeds {seeds[0]} to {seeds[-1]} ({len(seeds)} seeds), no method run",
        derivation=(
            "wall-clock time of the stream build alone (arrivals.cell_stream), one build per "
            "seed after one untimed warm-up call per mode; instance build outside the timer"
        ),
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-seeds", type=int, default=len(DEFAULT_SEEDS), help="Fixture_Seeds 0..n-1")
    args = parser.parse_args(argv)
    path = run_check(seeds=tuple(range(args.n_seeds)))
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
