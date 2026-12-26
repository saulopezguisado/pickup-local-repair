import sys, pandas as pd
sys.path.insert(0, "/Users/saullopez/LTU Assignments/Senior Project")
from evaluation.s9.config import load_s9_config
from evaluation.s9 import runner as r9
from evaluation import simulator as sim, generator as gen
from engine import Instance
from engine.metrics import dynamic_metrics
cfg = load_s9_config("evaluation/configs/s9/s9_recovery_final.toml")
cells = {c.config_id: c for c in r9.resolve_cells(cfg, run_type="recovery")}
cell = cells["S9R_FINAL_p030"]
raw = pd.read_csv("evaluation/results_v4/runs/s9c-20261207T082806Z-recovery/recovery/s9r_recovery_raw.csv")
raw = raw[raw.config_id == "S9R_FINAL_p030"].set_index(["method", "seed"])
methods = ["S9-Recovery-Main", "S9-Recovery-LQ-Greedy", "S9-Recovery-CPSAT"]
seeds = [int(s) for s in sys.argv[1:]] or list(range(1500, 1520))
tot = {m: [0, 0, 0, 0] for m in methods}   # lost, restored(metric), formed-at-kickoff among lost, rows mismatching raw
for seed in seeds:
    inst = gen.generate(seed, cell.scenario)
    ei = Instance(players=inst.players, games=inst.games, config=cell.config, metadata=inst.metadata)
    games_by_id = {g.id: g for g in ei.games}
    for m in methods:
        run = sim.run(ei, cell.sim_params, seed, m)
        dyn = dynamic_metrics(run.event_log, run.kickoff_formed, games_by_id,
                              viability_instants_by_game=run.viability_instants_by_game)
        lost = int(dyn["lost_games"].value); rest = int(dyn["restored_games"].value)
        # independent count: one unit per accepted cancellation and affected game with n_before>=L and n_after<L
        units = 0; formed_at_kick = 0
        for rec in run.event_log:
            if not rec.accepted or rec.event.kind != "cancel":
                continue
            for (gid, nb, na, ne, rta) in (rec.per_game or ()):
                L = games_by_id[gid].min_players
                if nb >= L and na < L:
                    units += 1
                    formed_at_kick += int(bool(run.kickoff_formed.get(gid, False)))
        rr = raw.loc[(m, seed)]
        mism = int(lost != int(rr.lost_games) or rest != int(rr.restored_games) or units != lost or formed_at_kick != rest)
        t = tot[m]; t[0]+=lost; t[1]+=rest; t[2]+=formed_at_kick; t[3]+=mism
        print(seed, m, "lost", lost, "metric_restored", rest, "formed_at_kickoff_among_lost", formed_at_kick,
              "raw", int(rr.lost_games), int(rr.restored_games), "MISMATCH" if mism else "ok", flush=True)
print("TOTALS (lost, restored, formed_at_kickoff, mismatching rows):", tot)
