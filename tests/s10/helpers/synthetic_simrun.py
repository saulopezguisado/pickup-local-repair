"""Synthetic ``SimRun`` generator and the Observer reference model (design P8; Property 11).

``synthetic_runs`` draws a run on a real 60 x 4 fixture instance (Fixture_Seeds 0 to 3): the
last few players of the instance become arriving players, and the event log is a random sequence
of cancellation and arrival records whose added and removed pairs are random. Nothing forces a
record to be valid, so every must-be-zero Counter can be non-zero. ``reference_counters`` is an
independent, deliberately naive implementation of the design table: it replays the records itself
from the audit's time-zero set, takes kickoff times from ``game.start`` and the eligible edges
from the graph arrays.
"""
from __future__ import annotations

import functools
from dataclasses import dataclass
from datetime import timezone
from typing import Any

from hypothesis import strategies as st

from engine import Event, EventRecord, Instance, build_graph
from evaluation.simulator import SimRun
from evaluation.s10.placement import build_instance
from tests.s10.helpers.fixtures import small_cell

NOT_APPLICABLE = "not_applicable"
FIXTURE_INSTANCE_SEEDS = (0, 1, 2, 3)


@dataclass(frozen=True)
class SyntheticRun:
    exp_inst: Instance
    inst_sim: Instance
    sim_run: SimRun


@functools.lru_cache(maxsize=None)
def _base_instance(seed: int) -> Instance:
    inst = build_instance(small_cell(), seed)
    return inst


def _kickoff_s(game) -> int:
    return int(game.start.astimezone(timezone.utc).timestamp())


def make_run(
    *,
    instance_seed: int,
    n_arriving: int,
    events: list[dict],
    final_pairs: list[tuple[str, str]],
) -> SyntheticRun:
    """Assemble a run. ``events`` items: ``time_s``, ``kind``, ``entity_id``, ``accepted``,
    ``added``, ``removed``, ``per_game`` (a tuple of ``(game, nb, na, ne, rec)``)."""
    base = _base_instance(instance_seed)
    players = list(base.players)
    initial = players[: len(players) - n_arriving] if n_arriving else players
    arriving = players[len(players) - n_arriving :] if n_arriving else []
    exp_inst = Instance(
        players=tuple(initial), games=base.games, config=base.config, metadata=base.metadata
    )
    inst_sim = Instance(
        players=tuple(initial) + tuple(arriving),
        games=base.games,
        config=base.config,
        metadata=base.metadata,
    )
    log = []
    for ev in events:
        event = Event(time_s=int(ev["time_s"]), kind=ev["kind"], entity_id=ev["entity_id"])
        per_game = tuple(ev.get("per_game", ()))
        log.append(
            EventRecord(
                event=event,
                accepted=bool(ev.get("accepted", True)),
                reason=None,
                added=frozenset(ev.get("added", ())),
                removed=frozenset(ev.get("removed", ())),
                affected_game=per_game[0][0] if per_game else None,
                n_before=per_game[0][1] if per_game else None,
                n_after=per_game[0][2] if per_game else None,
                n_end=per_game[0][3] if per_game else None,
                churn=0,
                reassignments=0,
                recovered_at_s=None,
                per_game=per_game,
            )
        )
    kickoffs = [_kickoff_s(g) for g in base.games]
    sim_run = SimRun(
        method_id="synthetic",
        seed=instance_seed,
        event_log=tuple(log),
        kickoff_formed={g.id: True for g in base.games},
        origin_s=min(kickoffs) - 10800,
        final_assignment=frozenset(final_pairs),
        arriving_players=tuple(arriving),
    )
    return SyntheticRun(exp_inst=exp_inst, inst_sim=inst_sim, sim_run=sim_run)


@st.composite
def synthetic_runs(draw, *, force_empty_per_game: bool | None = None) -> SyntheticRun:
    seed = draw(st.sampled_from(FIXTURE_INSTANCE_SEEDS))
    base = _base_instance(seed)
    n_arriving = draw(st.integers(0, 4))
    pids = [p.id for p in base.players]
    gids = [g.id for g in base.games]
    kicks = [_kickoff_s(g) for g in base.games]
    lo, hi = min(kicks) - 10800, max(kicks) + 900
    pair = st.tuples(st.sampled_from(pids), st.sampled_from(gids))
    n_events = draw(st.integers(0, 14))
    times = sorted(draw(st.lists(st.integers(lo, hi), min_size=n_events, max_size=n_events)))
    empty_per_game = (
        draw(st.booleans()) if force_empty_per_game is None else force_empty_per_game
    )
    events = []
    for t in times:
        kind = draw(st.sampled_from(["cancel", "cancel", "arrive_player"]))
        entity = draw(st.sampled_from(pids))
        n_listed = 0 if empty_per_game else draw(st.integers(0, 3))
        events.append(
            {
                "time_s": t,
                "kind": kind,
                "entity_id": entity,
                "accepted": draw(st.booleans()) if kind == "cancel" else True,
                "added": draw(st.lists(pair, max_size=4)),
                "removed": draw(st.lists(pair, max_size=3)),
                "per_game": tuple(
                    (draw(st.sampled_from(gids)), 5, 4, 5, None) for _ in range(n_listed)
                ),
            }
        )
    final = draw(st.lists(pair, max_size=25))
    return make_run(
        instance_seed=seed, n_arriving=n_arriving, events=events, final_pairs=final
    )


def reference_counters(run: SyntheticRun, audit: Any) -> dict[str, Any]:
    """Independent naive implementation of the Counter table (all but the gamma Counters)."""
    log = list(run.sim_run.event_log)
    games = {g.id: g for g in run.inst_sim.games}
    kick = {gid: _kickoff_s(g) for gid, g in games.items()}
    graph = build_graph(run.inst_sim)
    edges = {
        (graph.player_ids[int(i)], graph.game_ids[int(j)])
        for i, j in zip(graph.pi, graph.gj)
    }
    overlap = {tuple(sorted(p)) for p in graph.overlap_pairs}
    initial = {p.id for p in run.exp_inst.players}
    arrives: dict[str, int] = {}
    for r in log:  # the first arrive_player record of a player gives its arrival time
        if r.event.kind == "arrive_player" and r.event.entity_id not in arrives:
            arrives[r.event.entity_id] = r.event.time_s

    out: dict[str, Any] = {}
    accepted_cancels = [r for r in log if r.event.kind == "cancel" and r.accepted]
    if all(len(r.per_game) == 0 for r in accepted_cancels):
        out["cx_multi_game_records"] = NOT_APPLICABLE
        out["cx_multi_game_games_listed"] = NOT_APPLICABLE
    else:
        out["cx_multi_game_records"] = sum(1 for r in accepted_cancels if len(r.per_game) >= 2)
        out["cx_multi_game_games_listed"] = sum(
            len(r.per_game) for r in accepted_cancels if len(r.per_game) >= 2
        )

    # forward replay of the records (effective = not on a game that kicked off by the event time)
    state = set(audit.time_zero_raw)
    states_before, states_after, added_eff = [], [], []
    for r in log:
        t = r.event.time_s
        add = {(p, g) for (p, g) in r.added if not kick[g] <= t}
        rem = {(p, g) for (p, g) in r.removed if not kick[g] <= t}
        states_before.append(set(state))
        state = (state - rem) | add
        states_after.append(set(state))
        added_eff.append(add)

    examined = readded = 0
    cancelled = set()
    seen_first = False
    for k, r in enumerate(log):
        is_c = r.event.kind == "cancel" and r.accepted
        if is_c:
            seen_first = True
        if seen_first:
            for p, _g in added_eff[k]:
                examined += 1
                if p in cancelled or (is_c and p == r.event.entity_id):
                    readded += 1
        if is_c:
            cancelled.add(r.event.entity_id)
    out["cx_excl_pairs_examined"] = examined
    out["cx_excl_readded"] = readded

    fe = fk = 0
    for r in log:
        for p, g in set(r.added) | set(r.removed):
            fe += 1
            fk += 1 if kick[g] <= r.event.time_s else 0
    out["cx_freeze_pairs_examined"] = fe
    out["cx_freeze_pairs_kicked_off"] = fk

    changed = 0
    for gid in games:
        before = [k for k, r in enumerate(log) if r.event.time_s < kick[gid]]
        roster_then = (
            {p for (p, g) in states_after[max(before)] if g == gid}
            if before
            else {p for (p, g) in audit.time_zero_raw if g == gid}
        )
        roster_final = {p for (p, g) in run.sim_run.final_assignment if g == gid}
        changed += 1 if roster_then != roster_final else 0
    out["cx_roster_changed_after_kickoff"] = changed

    ec = ef = cc = cf = oc = of = dc = df = ac = af = 0
    for k, r in enumerate(log):
        t = r.event.time_s
        for p, g in states_after[k]:
            ec += 1
            ef += 0 if (p, g) in edges else 1
        for gid, g in games.items():
            cc += 1
            n = sum(1 for (_p, gg) in states_after[k] if gg == gid)
            cf += 1 if n > g.max_players else 0
        for p in {p for (p, _g) in states_after[k]}:
            held = sorted(g for (pp, g) in states_after[k] if pp == p)
            for a in range(len(held)):
                for b in range(a + 1, len(held)):
                    oc += 1
                    of += 1 if (held[a], held[b]) in overlap else 0
        for p, g in added_eff[k]:
            dc += 1
            df += 1 if (p, g) in states_before[k] else 0
            ac += 1
            when = 0 if p in initial else arrives.get(p, None)
            af += 1 if (when is None or when > t) else 0
    out.update(
        cx_elig_checks=ec,
        cx_elig_failed=ef,
        cx_cap_checks=cc,
        cx_cap_failed=cf,
        cx_overlap_checks=oc,
        cx_overlap_failed=of,
        cx_dup_checks=dc,
        cx_dup_failed=df,
        cx_arrival_checks=ac,
        cx_arrival_failed=af,
        cx_donor_checks=audit.donor_games_used,
        cx_donor_failed=audit.donor_viability_failures,
        cx_events_handled=len(log),
        cx_state_pairs_sum=sum(len(s) for s in states_after),
    )
    return out
