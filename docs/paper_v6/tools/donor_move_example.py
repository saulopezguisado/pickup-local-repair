"""Run the constructed donor-move example of Section 4.5 through the LR handler.

This is an illustration, not an experiment. The script fails if the handler does anything other
than what the paper says.

  .venv/bin/python docs/paper_v6/tools/donor_move_example.py
"""
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from engine import Config, Event, Game, Instance, Player, build_graph  # noqa: E402
from engine.methods.dynamic_base import DynamicState  # noqa: E402
from engine.methods.proposed_dynamic import ProposedDynamicHandler  # noqa: E402


def at(h, m=0):
    return datetime(2025, 6, 2, h, m, tzinfo=timezone.utc)


def run(min_first):
    games = (Game("g1", 37.76, -122.44, at(18), at(19), min_first, 4),
             Game("g2", 37.76, -122.44, at(18, 30), at(19, 30), 2, 4))
    players = tuple(Player(f"p{i}", 37.76, -122.44, at(17), at(21)) for i in range(1, 7))
    edges = {("p1", "g1"), ("p2", "g1"), ("p6", "g1"), ("p3", "g2"), ("p4", "g2"),
             ("p5", "g2"), ("p5", "g1")}
    cfg = Config(radius_mi=10.0, tau=0.5, alpha=0.5, beta=0.0, gamma=0.0, seed=0)
    inst = Instance(players=players, games=games, config=cfg, explicit_edges=frozenset(edges))
    start = {("p1", "g1"), ("p2", "g1"), ("p6", "g1"), ("p3", "g2"), ("p4", "g2"), ("p5", "g2")}
    state = DynamicState(instance=inst, graph=build_graph(inst), assignment=set(start),
                         arrival_s={p.id: 0 for p in players})
    handler = ProposedDynamicHandler(gamma=0.0, no_recovery=False)
    rec = handler.handle(state, Event(time_s=int(at(17).timestamp()), kind="cancel", entity_id="p1"))
    return rec, state


# minimum 3 for g1: one donor move repairs it
rec, state = run(3)
assert set(rec.removed) == {("p1", "g1"), ("p5", "g2")} and set(rec.added) == {("p5", "g1")}
assert state.roster_size("g1") == 3 and state.roster_size("g2") == 2 and rec.churn == 1
print("minimum 3: p5 moves from g2 to g1; g1 has 3, g2 has 2; churn", rec.churn)

# minimum 4 for g1: the same move is made and kept although g1 stays short
rec, state = run(4)
assert set(rec.added) == {("p5", "g1")} and state.roster_size("g1") == 3 and state.roster_size("g2") == 2
assert rec.churn == 1 and rec.recovered_at_s is None
print("minimum 4: p5 still moves; g1 has 3 of 4; g2 has 2; churn", rec.churn)
