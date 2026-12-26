"""S10 Observer: the Counters of design "Counter definitions" (R8.2, R9.1 to R9.9, R9.17).

``count`` is a pure function over the simulation instance, the returned ``SimRun`` and the S9
audit (``evaluation.s9.recovery_audit.audit_sim_run``). It calls no handler and no simulator
function, and the replication worker never calls it: the runner calls it in the parent process
after the worker returned, outside the Timed_Region (R8.2, R9.1).

The four gamma-decision Counters need a second simulation (the Shadow_Pass, ``shadow.py``).
``count`` writes ``not_applicable`` in them; the runner replaces them with the Shadow_Pass result
through ``with_gamma_counters``.

Counter units (the glossary's Invariant_Check_Units, applied to the replayed state after each
event):

* eligibility: one pair in the state;
* capacity: one game of the simulation instance;
* overlap: one pair of games held by one player;
* duplicate and arrival time: one effective added pair;
* donor viability: one donor game used (``audit.donor_games_used``).

Interpretations (each recorded in ``evaluation/s10_development/decision_log.md``):

* the "examined" pairs of the cancelled-player exclusion are the effective added pairs of every
  event from the first accepted cancellation on, that event included, because the Counter also
  tests the cancelling player of the same event (design table);
* the multi-game Counters are ``not_applicable`` when every accepted cancel record has an empty
  ``per_game`` (design Property 11), which includes a run with no accepted cancel record.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional

from engine import Instance, build_graph

__all__ = [
    "NOT_APPLICABLE",
    "NOT_PUBLISHED",
    "GAMMA_COUNTERS",
    "COUNTER_DEFINITIONS",
    "MUST_BE_ZERO",
    "sim_instance",
    "count",
    "with_gamma_counters",
    "must_be_zero_failures",
]

NOT_APPLICABLE = "not_applicable"
NOT_PUBLISHED = "not_published"

#: The four Counters the Shadow_Pass supplies (R9.10, R9.11).
GAMMA_COUNTERS: tuple[str, ...] = (
    "cx_gamma_sel_cancel",
    "cx_gamma_dec_cancel",
    "cx_gamma_sel_arrival",
    "cx_gamma_dec_arrival",
)


def _d(definition: str, unit: str, must_be_zero: bool = False) -> dict[str, Any]:
    return {"definition": definition, "unit": unit, "must_be_zero": must_be_zero}


#: Single source of the Counter text and units (design "Counter definitions"; V1 copies it).
#: Keys are, in order, ``evaluation.s10.outputs.COUNTER_COLUMNS``.
COUNTER_DEFINITIONS: dict[str, dict[str, Any]] = {
    "cx_multi_game_records": _d(
        "accepted cancel records whose per_game lists two or more games; not_applicable when "
        "every accepted cancel record of the run has an empty per_game (R9.2, R9.3)",
        "cancel record",
    ),
    "cx_multi_game_games_listed": _d(
        "sum of len(per_game) over the records counted in cx_multi_game_records; "
        "not_applicable under the same condition (R9.2, R9.3)",
        "game listed",
    ),
    "cx_excl_pairs_examined": _d(
        "effective added pairs at every event from the first accepted cancellation on, that "
        "event included (R9.5)",
        "added pair",
    ),
    "cx_excl_readded": _d(
        "examined pairs whose player had an accepted cancellation at an earlier event or is the "
        "cancelling player of the same event (R9.5)",
        "added pair",
        True,
    ),
    "cx_freeze_pairs_examined": _d(
        "pairs in the raw added and removed sets of every event record (R9.6)",
        "pair",
    ),
    "cx_freeze_pairs_kicked_off": _d(
        "examined pairs on a game whose kickoff is at or before the event time; reported as "
        "rolled-back attempts, not as changes of the assignment (R9.6, F11)",
        "pair",
    ),
    "cx_roster_changed_after_kickoff": _d(
        "games whose roster in the final assignment differs from the replayed roster at their "
        "kickoff (the state after the last event with time before the kickoff, or time zero) "
        "(R9.7)",
        "game",
        True,
    ),
    "cx_elig_checks": _d("pairs in the replayed state, summed over events (R9.8)", "pair"),
    "cx_elig_failed": _d(
        "checked pairs that are not an Eligible_Edge of the simulation graph (R9.8)",
        "pair",
        True,
    ),
    "cx_cap_checks": _d(
        "games of the simulation instance, summed over events (R9.8)", "game"
    ),
    "cx_cap_failed": _d("checked games whose roster exceeds U (R9.8)", "game", True),
    "cx_overlap_checks": _d(
        "pairs of games held by one player in the replayed state, summed over events (R9.8)",
        "game pair",
    ),
    "cx_overlap_failed": _d(
        "checked game pairs that are an Overlapping_Games pair of the simulation graph (R9.8)",
        "game pair",
        True,
    ),
    "cx_dup_checks": _d("effective added pairs, summed over events (R9.8)", "added pair"),
    "cx_dup_failed": _d(
        "added pairs already in the replayed state before the event (R9.8)",
        "added pair",
        True,
    ),
    "cx_arrival_checks": _d(
        "effective added pairs, summed over events (R9.8)", "added pair"
    ),
    "cx_arrival_failed": _d(
        "added pairs whose player arrives after the event time; initial players arrive at 0 "
        "(R9.8)",
        "added pair",
        True,
    ),
    "cx_donor_checks": _d("audit.donor_games_used (R9.8)", "donor game"),
    "cx_donor_failed": _d(
        "audit.donor_viability_failures: a donor game below L after the event (R9.8)",
        "donor game",
        True,
    ),
    "cx_events_handled": _d("number of event records (R9.9)", "event"),
    "cx_state_pairs_sum": _d(
        "sum over events of the number of pairs in the replayed state after the event (R9.9)",
        "pair",
    ),
    "cx_gamma_sel_cancel": _d(
        "candidate selections in the repair loop after cancellations; Gamma_Cells, S9-Recovery-"
        "Main and Proposed only, from the Shadow_Pass (R9.10, R9.11)",
        "selection",
    ),
    "cx_gamma_dec_cancel": _d(
        "selections after cancellations whose chosen candidate differs from the first candidate "
        "after re-scoring at gamma = 0 (R9.10, R9.11)",
        "selection",
    ),
    "cx_gamma_sel_arrival": _d(
        "candidate selections in the repair loop after arrivals; same scope (R9.10, R9.11)",
        "selection",
    ),
    "cx_gamma_dec_arrival": _d(
        "selections after arrivals whose chosen candidate differs after re-scoring at gamma = 0 "
        "(R9.10, R9.11)",
        "selection",
    ),
}

#: Counters that SHALL be 0 in every Replication (R9.17): a non-zero value stops the run.
MUST_BE_ZERO: tuple[str, ...] = tuple(
    name for name, meta in COUNTER_DEFINITIONS.items() if meta["must_be_zero"]
)


def sim_instance(exp_inst: Instance, sim_run: Any) -> Instance:
    """The instance the simulation used: initial players plus the arriving players (as the
    replication worker builds it for the Evaluator)."""
    return Instance(
        players=tuple(exp_inst.players) + tuple(sim_run.arriving_players),
        games=exp_inst.games,
        config=exp_inst.config,
        metadata=exp_inst.metadata,
    )


def _arrival_times(exp_inst: Instance, log) -> dict[str, float]:
    """Arrival time of each player: 0 for an initial player, the ``arrive_player`` event time
    for an arriving one. A player in neither group has no entry (its pairs fail the check)."""
    out: dict[str, float] = {str(p.id): 0 for p in exp_inst.players}
    for rec in log:
        if rec.event.kind == "arrive_player":
            out.setdefault(str(rec.event.entity_id), int(rec.event.time_s))
    return out


def count(
    inst_sim: Instance,
    exp_inst: Instance,
    sim_run: Any,
    audit: Any,
    *,
    graph: Optional[Any] = None,
) -> dict[str, Any]:
    """Every Counter of one Replication, as ``{column: value}`` (R9.1 to R9.9).

    ``inst_sim`` is the simulation instance (``sim_instance``), ``exp_inst`` the initial
    instance, ``audit`` the S9 audit of ``sim_run``. ``graph`` may be supplied to avoid building
    the simulation graph again. The gamma Counters are ``not_applicable`` here.
    """
    log = tuple(sim_run.event_log)
    effective = tuple(audit.effective_events)
    pre_states = tuple(audit.pre_event_states)
    post_states = tuple(audit.post_event_states)
    if not (len(log) == len(effective) == len(pre_states) == len(post_states)):
        raise ValueError("event log and audit states differ in length")
    snapshot = audit.snapshot
    if graph is None:
        graph = build_graph(inst_sim)
    out: dict[str, Any] = {}

    # -- multi-game cancellations (R9.2, R9.3) ---------------------------------------
    accepted_cancels = [r for r in log if r.event.kind == "cancel" and r.accepted]
    if all(not r.per_game for r in accepted_cancels):
        out["cx_multi_game_records"] = NOT_APPLICABLE
        out["cx_multi_game_games_listed"] = NOT_APPLICABLE
    else:
        multi = [r for r in accepted_cancels if len(r.per_game) >= 2]
        out["cx_multi_game_records"] = len(multi)
        out["cx_multi_game_games_listed"] = sum(len(r.per_game) for r in multi)

    # -- cancelled-player exclusion (R9.5) --------------------------------------------
    first_cancel: Optional[int] = None
    for idx, rec in enumerate(log):
        if rec.event.kind == "cancel" and rec.accepted:
            first_cancel = idx
            break
    examined = readded = 0
    cancelled_before: set[str] = set()
    for idx, rec in enumerate(log):
        is_cancel = rec.event.kind == "cancel" and rec.accepted
        if first_cancel is not None and idx >= first_cancel:
            same_event = {str(rec.event.entity_id)} if is_cancel else set()
            for pid, _gid in effective[idx].effective_added:
                examined += 1
                if pid in cancelled_before or pid in same_event:
                    readded += 1
        if is_cancel:
            cancelled_before.add(str(rec.event.entity_id))
    out["cx_excl_pairs_examined"] = examined
    out["cx_excl_readded"] = readded

    # -- kickoff freeze (R9.6) ----------------------------------------------------------
    f_examined = f_kicked = 0
    for rec in log:
        t = int(rec.event.time_s)
        for _pid, gid in set(rec.added) | set(rec.removed):
            f_examined += 1
            if snapshot.is_frozen(str(gid), t):
                f_kicked += 1
    out["cx_freeze_pairs_examined"] = f_examined
    out["cx_freeze_pairs_kicked_off"] = f_kicked

    # -- roster at kickoff against the final roster (R9.7) --------------------------------
    final_rosters: dict[str, set[str]] = {}
    for pid, gid in sim_run.final_assignment:
        final_rosters.setdefault(str(gid), set()).add(str(pid))
    t0_rosters: dict[str, set[str]] = {}
    for pid, gid in audit.time_zero_raw:
        t0_rosters.setdefault(str(gid), set()).add(str(pid))
    changed = 0
    for game in inst_sim.games:
        gid = str(game.id)
        kick = int(snapshot.kickoff_s[gid])
        last = -1
        for idx, rec in enumerate(log):
            if int(rec.event.time_s) < kick:
                last = idx
        if last < 0:
            at_kick = t0_rosters.get(gid, set())
        else:
            at_kick = {str(p) for p, g in post_states[last] if str(g) == gid}
        if at_kick != final_rosters.get(gid, set()):
            changed += 1
    out["cx_roster_changed_after_kickoff"] = changed

    # -- invariant checks on the replayed state after each event (R9.8, R9.9) ------------
    arrival = _arrival_times(exp_inst, log)
    caps = {str(g.id): int(g.max_players) for g in inst_sim.games}
    n_games = len(caps)
    overlap_pairs = graph.overlap_pairs
    elig_cache: dict[tuple[str, str], bool] = {}
    elig_checks = elig_failed = 0
    cap_checks = cap_failed = 0
    ov_checks = ov_failed = 0
    dup_checks = dup_failed = 0
    arr_checks = arr_failed = 0
    state_pairs = 0
    for idx, rec in enumerate(log):
        post = post_states[idx]
        pre = pre_states[idx]
        t = int(rec.event.time_s)
        state_pairs += len(post)
        sizes: dict[str, int] = {}
        held: dict[str, list[str]] = {}
        for pid, gid in post:
            elig_checks += 1
            ok = elig_cache.get((pid, gid))
            if ok is None:
                ok = graph.lookup(pid, gid) is not None
                elig_cache[(pid, gid)] = ok
            if not ok:
                elig_failed += 1
            sizes[gid] = sizes.get(gid, 0) + 1
            held.setdefault(pid, []).append(gid)
        cap_checks += n_games
        cap_failed += sum(1 for gid, n in sizes.items() if n > caps.get(gid, n))
        for games in held.values():
            if len(games) < 2:
                continue
            games.sort()
            for a in range(len(games)):
                for b in range(a + 1, len(games)):
                    ov_checks += 1
                    if frozenset((games[a], games[b])) in overlap_pairs:
                        ov_failed += 1
        for pair in effective[idx].effective_added:
            dup_checks += 1
            if pair in pre:
                dup_failed += 1
            arr_checks += 1
            if arrival.get(pair[0], float("inf")) > t:
                arr_failed += 1
    out.update(
        {
            "cx_elig_checks": elig_checks,
            "cx_elig_failed": elig_failed,
            "cx_cap_checks": cap_checks,
            "cx_cap_failed": cap_failed,
            "cx_overlap_checks": ov_checks,
            "cx_overlap_failed": ov_failed,
            "cx_dup_checks": dup_checks,
            "cx_dup_failed": dup_failed,
            "cx_arrival_checks": arr_checks,
            "cx_arrival_failed": arr_failed,
            "cx_donor_checks": int(audit.donor_games_used),
            "cx_donor_failed": int(audit.donor_viability_failures),
            "cx_events_handled": len(log),
            "cx_state_pairs_sum": state_pairs,
        }
    )
    for name in GAMMA_COUNTERS:
        out[name] = NOT_APPLICABLE
    return {name: out[name] for name in COUNTER_DEFINITIONS}


def with_gamma_counters(row: Mapping[str, Any], gamma: Mapping[str, Any]) -> dict[str, Any]:
    """Copy of ``row`` with the four gamma Counters taken from ``gamma`` (``shadow`` result)."""
    missing = [name for name in GAMMA_COUNTERS if name not in gamma]
    if missing:
        raise KeyError(f"gamma Counters lack {missing}")
    merged = dict(row)
    for name in GAMMA_COUNTERS:
        merged[name] = gamma[name]
    return merged


def must_be_zero_failures(row: Mapping[str, Any]) -> dict[str, Any]:
    """The must-be-zero Counters of ``row`` that are not 0 (R9.17). A value that is not an
    integer (``not_applicable``) is not a failure."""
    return {
        name: row[name]
        for name in MUST_BE_ZERO
        if isinstance(row.get(name), int) and not isinstance(row.get(name), bool) and row[name] != 0
    }
