"""Replay LR and LR-BLR on the final recovery seeds and count donor moves and per-event checks.

This is not a new experiment. It runs the same code, configuration and seeds as the final
recovery run, and every seed must reproduce the saved lost games, restored games, churn and
donor-move rows before its counts are used. It writes only next to this file.

  .venv/bin/python docs/paper_v6/tools/lr_donor_move_count.py [seed ...]
"""
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from engine import Instance, build_graph  # noqa: E402
from engine.metrics import dynamic_metrics  # noqa: E402
from evaluation import generator as gen  # noqa: E402
from evaluation import simulator as sim  # noqa: E402
from evaluation.s9 import runner as r9  # noqa: E402
from evaluation.s9.config import load_s9_config  # noqa: E402

RUN = ROOT / "evaluation/results_v4/runs/s9c-20261207T082806Z-recovery/recovery"
METHODS = {"LR": "S9-Recovery-Main", "LR-BLR": "S9-Recovery-BLR"}

cfg = load_s9_config(str(ROOT / "evaluation/configs/s9/s9_recovery_final.toml"))
cells = {c.config_id: c for c in r9.resolve_cells(cfg, run_type="recovery")}
raw = pd.read_csv(RUN / "s9r_recovery_raw.csv")

audit = pd.read_csv(RUN / "s9r_recovery_donor_audit.csv")

seeds = [int(s) for s in sys.argv[1:]] or list(range(1500, 1700))


def overlap(a, b):
    return max(a.start, b.start) < min(a.end, b.end)


out = {}
for label, cid in [(m, c) for m in METHODS for c in ("S9R_FINAL_p030", "S9R_FINAL_p020")]:
    METHOD = METHODS[label]
    cell = cells[cid]
    c = Counter()
    for seed in seeds:
        inst = gen.generate(seed, cell.scenario)
        ei = Instance(players=inst.players, games=inst.games, config=cell.config, metadata=inst.metadata)
        games = {g.id: g for g in ei.games}
        kick = sim._kickoff_seconds(ei)
        run = sim.run(ei, cell.sim_params, seed, METHOD)
        assert run.failure is None
        dyn = dynamic_metrics(run.event_log, run.kickoff_formed, games,
                              viability_instants_by_game=run.viability_instants_by_game)
        row = raw[(raw.method == METHOD) & (raw.config_id == cid) & (raw.seed == seed)].iloc[0]
        churn = sum(rec.churn for rec in run.event_log)
        same = (int(dyn["lost_games"].value) == int(row.lost_games)
                and int(dyn["restored_games"].value) == int(row.restored_games)
                and churn == int(row.churn_total))
        allp = tuple(ei.players) + tuple(run.arriving_players)
        graph = build_graph(Instance(players=allp, games=ei.games, config=cell.config, metadata=ei.metadata))
        stream = sim.sample_event_stream(ei, cell.sim_params, seed)
        arr = {pid: a.arrival_s for pid, a in stream.arriving_players.items()}
        state = set(sim._static_assignment(ei, METHOD))
        cancelled, moves = set(), []
        for i, rec in enumerate(run.event_log):
            t = rec.event.time_s
            canceller = rec.event.entity_id if (rec.accepted and rec.event.kind == "cancel") else None
            assert rec.removed <= state, "removed pair not held"
            state -= set(rec.removed)
            c["check_added_pairs"] += len(rec.added)
            c["fail_duplicate"] += len(set(rec.added) & state)
            state |= set(rec.added)
            if rec.event.kind == "cancel":
                cancelled.add(rec.event.entity_id)
            for p, g in rec.added:
                c["fail_eligible"] += graph.lookup(p, g) is None
                c["fail_arrival"] += arr.get(p, 0) > t
                c["fail_cancelled"] += p in cancelled
            for p, g in set(rec.added) | set(rec.removed):
                c["check_changed_pairs"] += 1
                c["fail_kickoff"] += kick[g] <= t
            roster = Counter(g for _, g in state)
            for g, n in roster.items():
                c["check_rosters"] += 1
                c["fail_capacity"] += n > games[g].max_players
            held = {}
            for p, g in state:
                held.setdefault(p, []).append(g)
            for gs in held.values():
                for x in range(len(gs)):
                    for y in range(x + 1, len(gs)):
                        c["check_player_game_pairs"] += 1
                        c["fail_overlap"] += overlap(games[gs[x]], games[gs[y]])
            donors = {p: g for p, g in rec.removed if p != canceller}
            for p, j in rec.added:
                if p in donors:
                    moves.append((i, p, donors[p], j, roster[j] < games[j].min_players))
        c["fail_replay"] += state != set(run.final_assignment)
        saved = audit[(audit.method == METHOD) & (audit.config_id == cid) & (audit.seed == seed)]
        # the audit's target_game is the first game the event affects (empty for arrivals), not the
        # game the player moved into, so rows are matched on event, player and donor game
        saved_keys = set(zip(saved.event_index, saved.donor_player, saved.donor_game))
        same = same and len(saved) == len(moves) and saved_keys == {(i, p, k) for i, p, k, _, _ in moves}
        c["seeds_mismatching_saved_results"] += not same
        for i, p, k, j, short in moves:
            formed = bool(run.kickoff_formed.get(j, False))
            c["donor_moves"] += 1
            c["moves_target_short_after_event"] += short
            c["moves_target_formed_at_kickoff"] += formed
            c["moves_short_then_formed"] += short and formed
            c["moves_target_not_formed_at_kickoff"] += not formed
            c["moves_donor_not_formed_at_kickoff"] += not run.kickoff_formed.get(k, False)
            c["moves_on_arrival_events"] += run.event_log[i].event.kind != "cancel"
            c["short_moves_on_cancel_events"] += short and run.event_log[i].event.kind == "cancel"
        # donor games that were not formed but would reach the minimum if the players moved out of
        # them into games that were not formed were added back to the final roster (a static count)
        final = Counter(g for _, g in run.final_assignment)
        back = Counter(k for _, _, k, j, _ in moves if not run.kickoff_formed.get(j))
        for k, n in back.items():
            c["donor_games_short_by_the_moved_players"] += (
                not run.kickoff_formed.get(k) and final[k] + n >= games[k].min_players)
        c["churn"] += churn
        c["restored"] += int(dyn["restored_games"].value)
        c["lost"] += int(dyn["lost_games"].value)
        c["seeds"] += 1
    out.setdefault(label, {})[cid] = {k: int(v) for k, v in sorted(c.items())}
    print(label, cid, json.dumps(out[label][cid]), flush=True)

if not sys.argv[1:]:
    (Path(__file__).parent / "lr_donor_move_count.json").write_text(json.dumps(out, indent=1) + "\n")
