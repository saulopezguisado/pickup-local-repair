"""Read-only replay: restored games = lost games whose game is formed at its kickoff, for the other 11 methods.
Usage: python3 restored_replay_check_all.py SEED [SEED ...]   (writes nothing; prints one line per replication)."""
import sys, pandas as pd
sys.path.insert(0, "/Users/saullopez/LTU Assignments/Senior Project")
from evaluation.s9.config import load_s9_config
from evaluation.s9 import runner as r9
from evaluation import simulator as sim, generator as gen
from engine import Instance
from engine.metrics import dynamic_metrics, loss_units
cfg = load_s9_config("evaluation/configs/s9/s9_recovery_final.toml")
cell = {c.config_id: c for c in r9.resolve_cells(cfg, run_type="recovery")}["S9R_FINAL_p030"]
raw = pd.read_csv("evaluation/results_v4/runs/s9c-20261207T082806Z-recovery/recovery/s9r_recovery_raw.csv")
raw = raw[raw.config_id == "S9R_FINAL_p030"].set_index(["method", "seed"])
methods = ["B1","B2","B3","B4","Proposed","S9-Recovery-no_recovery","S9-Recovery-no_arrival_repair",
           "S9-Recovery-NER","S9-Recovery-GR","S9-Recovery-BLR","S9-Recovery-Rolling"]
tot = {m: [0,0,0,0] for m in methods}
for seed in [int(s) for s in sys.argv[1:]]:
    inst = gen.generate(seed, cell.scenario)
    ei = Instance(players=inst.players, games=inst.games, config=cell.config, metadata=inst.metadata)
    gb = {g.id: g for g in ei.games}
    for m in methods:
        run = sim.run(ei, cell.sim_params, seed, m)
        dyn = dynamic_metrics(run.event_log, run.kickoff_formed, gb, viability_instants_by_game=run.viability_instants_by_game)
        lost = int(dyn["lost_games"].value); rest = int(dyn["restored_games"].value)
        units = fk = 0
        for rec in run.event_log:
            if not rec.accepted or rec.event.kind != "cancel":
                continue
            for u in loss_units(rec):
                if u.affected_game is None: continue
                L = gb[u.affected_game].min_players
                if u.n_before >= L and u.n_after < L:
                    units += 1; fk += int(bool(run.kickoff_formed.get(u.affected_game, False)))
        rr = raw.loc[(m, seed)]
        bad = int(lost != int(rr.lost_games) or rest != int(rr.restored_games) or units != lost or fk != rest)
        t = tot[m]; t[0]+=lost; t[1]+=rest; t[2]+=fk; t[3]+=bad
        print(seed, m, "lost", lost, "restored", rest, "formed_at_kickoff", fk, "raw", int(rr.lost_games), int(rr.restored_games), "MISMATCH" if bad else "ok", flush=True)
print("TOTALS (lost, restored, formed_at_kickoff, mismatching rows):", tot)
