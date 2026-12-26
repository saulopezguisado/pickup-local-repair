"""Share of arrival locations outside the city's land in the final recovery run (seeds 1500 to 1699).

Rebuilds the arrival stream with the same code and seeds and applies the land test used for the
initial players. Runs no experiment.

  .venv/bin/python docs/paper_v6/tools/arrival_land_share.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from engine import Instance  # noqa: E402
from evaluation import generator as gen  # noqa: E402
from evaluation import simulator as sim  # noqa: E402
from evaluation.s9 import runner as r9  # noqa: E402
from evaluation.s9.config import load_s9_config  # noqa: E402

cfg = load_s9_config(str(ROOT / "evaluation/configs/s9/s9_recovery_final.toml"))
cell = {c.config_id: c for c in r9.resolve_cells(cfg, run_type="recovery")}["S9R_FINAL_p030"]
region = gen._region_for("sf_city_land")
total = outside = 0
for seed in range(1500, 1700):
    inst = gen.generate(seed, cell.scenario)
    ei = Instance(players=inst.players, games=inst.games, config=cell.config, metadata=inst.metadata)
    stream = sim.sample_event_stream(ei, cell.sim_params, seed)
    for a in stream.arriving_players.values():
        total += 1
        outside += not region.contains(a.player.lat, a.player.lon)
out = {"arrivals": total, "outside_city_land": outside}
(Path(__file__).parent / "arrival_land_share.json").write_text(json.dumps(out) + "\n")
print(out, f"{100 * outside / total:.1f}%")
