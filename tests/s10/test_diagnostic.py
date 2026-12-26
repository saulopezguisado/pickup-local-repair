"""S10 task 11: the Global-CP diagnostic (R14.1 to R14.8, R19.8; Property 26).

Property 26 compares the extraction with a naive computation from the replayed pre and post states on
generated runs. The examples run real Replications of the 60 x 4 fixture Cell on Fixture_Seeds only (the
diagnostic seeds 1300 to 1309 are never used in a test, R2.5).
"""
from __future__ import annotations

import json

import pandas as pd
import pytest
from hypothesis import given, settings

from engine import dynamic_metrics
from evaluation.s9 import recovery_audit
from evaluation.s10 import constants as C
from evaluation.s10 import diagnostic as D
from evaluation.s10 import worker as W
from evaluation.s10.analysis import diagnostic_report as R
from evaluation.s10.analysis._cmp import read_text_csv
from tests.s10.helpers.fixtures import baseline_cell
from tests.s10.helpers.synthetic_simrun import make_run, synthetic_runs

SEP = D._LIST_SEP


def _naive_lost(run, audit):
    games = {g.id: g for g in run.exp_inst.games}
    out = set()
    for idx, rec in enumerate(run.sim_run.event_log):
        if not (rec.accepted and rec.event.kind == "cancel"):
            continue
        units = rec.per_game or ((rec.affected_game, rec.n_before, rec.n_after, rec.n_end, rec.recovered_at_s),)
        for gid, nb, na, _ne, _rec in units:
            if gid is None or nb is None or na is None:
                continue
            if nb >= games[gid].min_players and na < games[gid].min_players:
                out.add((idx, gid))
    return out


def _naive_emptied(run, audit):
    out = {}
    for idx, rec in enumerate(run.sim_run.event_log):
        if rec.event.kind != "cancel":
            continue
        pre, post = audit.pre_event_states[idx], audit.post_event_states[idx]
        for gid in {g for _p, g in pre}:
            before = {p for p, g in pre if g == gid}
            after = {p for p, g in post if g == gid}
            if before and not after:
                for p in before:
                    if p == rec.event.entity_id:
                        out[(idx, gid, p)] = ("cancelled", "")
                    else:
                        gained = sorted({g for q, g in post if q == p} - {g for q, g in pre if q == p})
                        out[(idx, gid, p)] = ("moved", SEP.join(gained)) if gained else ("none", "")
    return out


# Feature: s10-robustness-v5, Property 26: Diagnostic extraction equals direct computation
@pytest.mark.criteria("S10-R14.3", "S10-R14.4")
@settings(max_examples=100, deadline=None, derandomize=True)
@given(synthetic_runs())
def test_lost_and_emptied_rows_equal_direct_computation(run):
    audit = recovery_audit.audit_sim_run(run.exp_inst, run.sim_run)
    lost = D.extract_lost_games(run.exp_inst, run.sim_run, audit, method="m", config_id="c")
    assert {(r["event_index"], r["game_id"]) for r in lost} == _naive_lost(run, audit)
    assert len(lost) == len(_naive_lost(run, audit))
    for r in lost:
        pre, post = audit.pre_event_states[r["event_index"]], audit.post_event_states[r["event_index"]]
        assert r["roster_before"] == SEP.join(sorted(p for p, g in pre if g == r["game_id"]))
        assert r["roster_after"] == SEP.join(sorted(p for p, g in post if g == r["game_id"]))
        assert r["emptied_in_event"] == (r["roster_after"] == "")
    emptied = D.extract_emptied_games(run.exp_inst, run.sim_run, audit)
    got = {(r["event_index"], r["game_id"], r["player_id"]): (r["destination_kind"], r["destination"]) for r in emptied}
    assert got == _naive_emptied(run, audit) and len(got) == len(emptied)


@pytest.mark.criteria("S10-R14.3")
def test_lost_game_count_equals_the_metric_lost_games_on_generated_runs():
    # a hand-built run: two cancellations, one of which drops a formed game below L
    run = make_run(
        instance_seed=0,
        n_arriving=0,
        events=[{"time_s": 0, "kind": "cancel", "entity_id": "x", "per_game": (("g0", 99, 0, 0, None),)}],
        final_pairs=[],
    )
    audit = recovery_audit.audit_sim_run(run.exp_inst, run.sim_run)
    games = {g.id: g for g in run.exp_inst.games}
    rows = D.extract_lost_games(run.exp_inst, run.sim_run, audit)
    metrics = dynamic_metrics(run.sim_run.event_log, run.sim_run.kickoff_formed, games, viability_instants_by_game={})
    assert len(rows) == int(metrics["lost_games"].value) == 1


@pytest.mark.criteria("S10-R14.4")
def test_emptied_game_with_destinations_on_a_hand_built_run():
    base = make_run(instance_seed=0, n_arriving=0, events=[], final_pairs=[])
    gids = [g.id for g in base.exp_inst.games]
    pids = [p.id for p in base.exp_inst.players]
    g0, g1 = gids[0], gids[1]
    a, b, c = pids[0], pids[1], pids[2]
    run = make_run(
        instance_seed=0,
        n_arriving=0,
        events=[
            {
                "time_s": 0,
                "kind": "cancel",
                "entity_id": a,
                "removed": [(a, g0), (b, g0), (c, g0)],
                "added": [(b, g1)],
            }
        ],
        final_pairs=[(b, g1)],
    )
    audit = recovery_audit.audit_sim_run(run.exp_inst, run.sim_run)
    rows = D.extract_emptied_games(run.exp_inst, run.sim_run, audit)
    by = {r["player_id"]: (r["destination_kind"], r["destination"]) for r in rows}
    assert by == {a: ("cancelled", ""), b: ("moved", g1), c: ("none", "")}
    assert all(r["game_id"] == g0 and r["players_before"] == 3 for r in rows)


def _run(cell, seed, method):
    payload = {"cell": cell, "seed": seed, "method": method, "config_id": cell.config_id}
    return W.replication_worker(payload)


@pytest.mark.criteria("S10-R14.2", "S10-R14.3", "S10-R14.5")
@pytest.mark.parametrize("method", [C.METHOD_GLOBAL_CP, C.METHOD_LR])
def test_real_replications_give_consistent_tables(method):
    cell = baseline_cell()
    saw_solve = saw_lost = saw_emptied = False
    for seed in range(4):
        res = _run(cell, seed, method)
        tables = D.diagnose_replication(cell, seed, method, res, run_id="t")
        worker = res.worker
        lost_metric = int(worker.metrics["lost_games"][0])
        assert len(tables["lost"]) == lost_metric
        saw_lost |= bool(tables["lost"])
        saw_emptied |= bool(tables["emptied"])
        for r in tables["lost"]:
            # the replayed roster before the event has the logged size (the game is not frozen yet)
            assert len(r["roster_before"].split(SEP)) == r["n_before"]
            assert isinstance(r["formed_at_kickoff"], bool)
        for r in tables["emptied"]:
            assert r["destination_kind"] in ("cancelled", "moved", "none")
        rep = tables["replication"][0]
        assert rep["lost_games"] == lost_metric and rep["replay_mismatch"] is False
        if method == C.METHOD_LR:
            assert tables["solves"] == []
        else:
            n_solves = sum(1 for x in worker.solver_trace if x["reason"] in D.SOLVE_REASONS)
            assert len(tables["solves"]) == n_solves == rep["solves"]
            for s in tables["solves"]:
                saw_solve = True
                assert s["time_limit_s"] == 60.0 and s["share_of_limit"] == s["solve_runtime_s"] / 60.0
                assert s["formed_count_after"] >= 0 and 0 <= s["event_index"] < rep["events"]
    assert saw_lost, "no Lost_Game on Fixture_Seeds 0 to 3: the checks above would be vacuous"
    if method == C.METHOD_GLOBAL_CP:
        assert saw_solve and saw_emptied


@pytest.mark.criteria("S10-R14.5")
def test_solve_rows_score_the_post_event_state_with_the_evaluator():
    from engine import build_graph, evaluate
    from evaluation.s10.observer import sim_instance
    from evaluation.s10.placement import build_instance
    from evaluation.s9.runner import _build_exp_instance

    cell = baseline_cell()
    res = _run(cell, 1, C.METHOD_GLOBAL_CP)
    tables = D.diagnose_replication(cell, 1, C.METHOD_GLOBAL_CP, res)
    exp_inst = _build_exp_instance(build_instance(cell, 1), cell.config)
    sim_inst = sim_instance(exp_inst, res.sim_run)
    graph = build_graph(sim_inst)
    audit = res.worker.info["recovery_audit"]
    assert tables["solves"]
    for s in tables["solves"]:
        ev = evaluate(sim_inst, graph, sorted(audit.post_event_states[s["event_index"]]))
        assert (s["formed_count_after"], s["quality_after"]) == (ev.static_obj[0], ev.static_obj[1])


# ----------------------------------------------------------------------------- run driver
@pytest.mark.criteria("S10-R14.1", "S10-R14.7", "S10-R19.8", "S10-R18.5")
def test_run_diagnostic_writes_tables_with_manifests_and_the_development_label(tmp_path):
    dev, res = tmp_path / "dev", tmp_path / "res"
    cell = baseline_cell()
    code = D.run_diagnostic(
        "diag-test",
        cell=cell,
        seeds=(0, 1),
        methods=(C.METHOD_GLOBAL_CP, C.METHOD_LR),
        startup=lambda seeds, cell_id: None,
        in_process=True,
        development_root=dev,
        results_root=res,
        repo_root=tmp_path,
    )
    assert code == 0
    run_dir = dev / "runs" / "diag-test"
    assert json.loads((run_dir / "run.json").read_text())["status"] == "complete"
    folder = run_dir / "diagnostic"
    names = ("diag_lost_games", "diag_emptied_games", "diag_solves", "diag_replications", "diag_failures")
    for name in names:
        manifest = json.loads((folder / f"{name}.manifest.json").read_text())
        assert manifest["evidence_label"] == "development" and manifest["run_type"] == "diagnostic"
    assert not list(res.rglob("*"))
    reps = read_text_csv(folder / "diag_replications.csv")
    assert sorted(set(reps["method"])) == sorted([C.METHOD_GLOBAL_CP, C.METHOD_LR]) and len(reps) == 4
    assert (folder / "diag_lost_games.csv").read_text().splitlines()[0] == ",".join(D.LOST_GAME_COLUMNS)
    assert (folder / "diag_solves.csv").read_text().splitlines()[0] == ",".join(D.SOLVE_COLUMNS)
    # the report on the same folder
    statement = R.run_diagnostic_report(run_dir, development_root=dev, results_root=res, repo_root=tmp_path)
    assert statement["reading"] in ("consistent", "not consistent", "not assessable")
    for name in ("diag_summary", "diag_statement"):
        manifest = json.loads((folder / f"{name}.manifest.json").read_text())
        assert manifest["evidence_label"] == "development"
    assert "not a tested finding" in statement["text"]


@pytest.mark.criteria("S10-R2.5", "S10-R14.1")
def test_custom_seeds_without_a_startup_check_are_refused(tmp_path):
    with pytest.raises(ValueError):
        D.run_diagnostic("x", cell=baseline_cell(), seeds=(0,), development_root=tmp_path / "d", results_root=tmp_path / "r")


@pytest.mark.criteria("S10-R14.1", "S10-R14.2")
def test_the_production_config_is_baseline_global_cp_and_lr_on_the_diagnostic_seeds():
    from evaluation.s10 import config as cfg

    (cell,) = cfg.load_cells("diagnostic")
    assert cell.config_id == C.BASELINE_CELL
    assert cell.methods == (C.METHOD_GLOBAL_CP, C.METHOD_LR)
    assert cell.seeds == tuple(range(1300, 1310))
    assert cell.sim_params.cancel_prob == 0.30


# ----------------------------------------------------------------------------- report
def _frames(g_lost, g_emptied, r_lost, r_emptied):
    def lost(method, n, emptied, formed):
        return [
            {"method": method, "seed": "1300", "formed_at_kickoff": str(i < formed), "emptied_in_event": str(i < emptied),
             "recovered_in_event": "False"}
            for i in range(n)
        ]

    lost_df = pd.DataFrame(lost(C.METHOD_GLOBAL_CP, *g_lost) + lost(C.METHOD_LR, *r_lost), dtype=str)
    emp = [
        {"method": m, "seed": "1300", "event_index": str(i), "game_id": "g", "was_formed_before": "False",
         "formed_at_kickoff": "False", "refilled_before_kickoff": "False", "destination_kind": "moved"}
        for m, n in ((C.METHOD_GLOBAL_CP, g_emptied), (C.METHOD_LR, r_emptied)) for i in range(n)
    ]
    emp_df = pd.DataFrame(emp, columns=["method", "seed", "event_index", "game_id", "was_formed_before",
                                        "formed_at_kickoff", "refilled_before_kickoff", "destination_kind"], dtype=str)
    solves = pd.DataFrame(columns=["method", "solve_runtime_s", "share_of_limit", "reason"], dtype=str)
    reps = pd.DataFrame({"method": [C.METHOD_GLOBAL_CP, C.METHOD_LR]}, dtype=str)
    return lost_df, emp_df, solves, reps


@pytest.mark.criteria("S10-R14.8", "S10-R14.6")
def test_the_statement_reads_the_data_by_the_fixed_rule():
    # (lost, emptied-in-event, formed-at-kickoff) for Global-CP, then LR
    cases = {
        "consistent": ((10, 8, 1), 8, (10, 0, 5), 0),
        "not consistent": ((10, 1, 6), 1, (10, 0, 5), 0),
        "not assessable": ((0, 0, 0), 0, (10, 0, 5), 0),
    }
    for expected, (g, ge, r, re_) in cases.items():
        summary = R.build_summary(*_frames((g[0], g[1], g[2]), ge, (r[0], r[1], r[2]), re_))
        st = R.build_statement(summary)
        assert st["reading"] == expected, (expected, st)
        assert st["evidence_label"] == "development"
        assert "not a tested finding" in st["text"] and "not the solver's internal y value" in st["text"]
    # a missing method is not assessable
    assert R.build_statement([])["reading"] == "not assessable"


@pytest.mark.criteria("S10-R14.8")
def test_summary_shares_have_numerators_and_blank_when_the_denominator_is_zero():
    summary = {r["method"]: r for r in R.build_summary(*_frames((4, 2, 1), 2, (0, 0, 0), 0))}
    g, lr = summary[C.METHOD_GLOBAL_CP], summary[C.METHOD_LR]
    assert (g["lost_games"], g["lost_emptied_in_event"], g["share_lost_emptied_in_event"]) == (4, 2, 0.5)
    assert g["lost_formed_at_kickoff"] == 1 and g["emptied_games"] == 2
    assert lr["share_lost_emptied_in_event"] is None and lr["lost_games"] == 0
    assert tuple(g) == R.SUMMARY_COLUMNS
