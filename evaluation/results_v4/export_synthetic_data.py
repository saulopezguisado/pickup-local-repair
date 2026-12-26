"""Export the synthetic instances used by the final runs of the paper as CSV files.

The instances are not stored by the experiments; the generator rebuilds each one
from its seed. This script rebuilds them the same way the runner does
(evaluation/s9/runner.py: resolve_cells, generate, sample_event_stream) and
writes them as plain CSV, so the data can be inspected without running anything.

Usage (from the project root):
    python evaluation/results_v4/export_synthetic_data.py --out synthetic_data

Writes one folder per run (static, exact, recovery), each with
    players.csv           player id, home location and availability window (UTC)
    games.csv             game id, field location, start and end (UTC), min and max roster
and, for the recovery run only,
    events.csv            the pre-sampled event stream: time (UTC), kind, entity id
    arriving_players.csv  players who join during the run, with their arrival time
The p = 0.20 and p = 0.30 recovery cells share the same instances and differ in
their event streams, so events.csv carries the config_id of each cell.
"""
from __future__ import annotations

import argparse
import csv
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from evaluation import generator as gen  # noqa: E402
from evaluation import simulator as sim  # noqa: E402
from evaluation.s9 import runner  # noqa: E402
from evaluation.s9.config import load_s9_config  # noqa: E402

RUNS = {
    "static": ("evaluation/configs/s9/s9_confirmatory_static.toml", "confirmatory_static"),
    "exact": ("evaluation/configs/s9/s9_confirmatory_exact.toml", "confirmatory_exact"),
    "recovery": ("evaluation/configs/s9/s9_recovery_final.toml", "recovery"),
}


def utc(value) -> str:
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc).isoformat()
    return datetime.fromtimestamp(int(value), tz=timezone.utc).isoformat()


def export(name: str, cfg_path: str, run_type: str, out: Path) -> None:
    config = load_s9_config(ROOT / cfg_path)
    cells = runner.resolve_cells(config, run_type=run_type)
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    players_f = (folder / "players.csv").open("w", newline="", encoding="utf-8")
    games_f = (folder / "games.csv").open("w", newline="", encoding="utf-8")
    pw, gw = csv.writer(players_f), csv.writer(games_f)
    pw.writerow(["size", "seed", "player_id", "lat", "lon", "avail_start_utc", "avail_end_utc"])
    gw.writerow(["size", "seed", "game_id", "lat", "lon", "start_utc", "end_utc", "min_players", "max_players"])
    ew = aw = None
    if name == "recovery":
        events_f = (folder / "events.csv").open("w", newline="", encoding="utf-8")
        arr_f = (folder / "arriving_players.csv").open("w", newline="", encoding="utf-8")
        ew, aw = csv.writer(events_f), csv.writer(arr_f)
        ew.writerow(["config_id", "cancel_prob", "seed", "time_utc", "kind", "entity_id"])
        aw.writerow(["config_id", "seed", "player_id", "arrival_utc", "lat", "lon", "avail_start_utc", "avail_end_utc"])
    done = set()
    for cell in cells:
        size = f"{cell.scenario.n_players}x{cell.scenario.n_games}"
        for seed in cell.seeds:
            inst = gen.generate(int(seed), cell.scenario)
            key = (size, int(seed))
            if key not in done:
                done.add(key)
                for p in inst.players:
                    pw.writerow([size, seed, p.id, p.lat, p.lon, utc(p.avail_start), utc(p.avail_end)])
                for g in inst.games:
                    gw.writerow([size, seed, g.id, g.lat, g.lon, utc(g.start), utc(g.end), g.min_players, g.max_players])
            if ew is not None and cell.sim_params is not None:
                stream = sim.sample_event_stream(runner._build_exp_instance(inst, cell.config), cell.sim_params, int(seed))
                for ev in stream.events:
                    ew.writerow([cell.config_id, cell.sim_params.cancel_prob, seed, utc(ev.time_s), ev.kind, ev.entity_id])
                for pid, ap in sorted(stream.arriving_players.items()):
                    p = ap.player
                    aw.writerow([cell.config_id, seed, pid, utc(ap.arrival_s), p.lat, p.lon, utc(p.avail_start), utc(p.avail_end)])
        print(f"{name}: {cell.config_id} ({size}), seeds {cell.seeds[0]} to {cell.seeds[-1]}")
    players_f.close()
    games_f.close()
    if ew is not None:
        events_f.close()
        arr_f.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--out", default="synthetic_data", help="output folder")
    args = ap.parse_args()
    out = Path(args.out)
    for name, (cfg, run_type) in RUNS.items():
        export(name, cfg, run_type, out)
    print("written to", out.resolve())


if __name__ == "__main__":
    main()
