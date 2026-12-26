"""S9 must-be-feasible policy, B5 handling, D38, and scoring regression.

The S9 runner does not reuse v3's ``_MUST_BE_FEASIBLE`` set: B3-repair and every
non-B5 S9 id must be covered.  Any Evaluator violation writes all four counts
and aborts with exit 5.  B5 follows exact/non-exact/failed handling, and a B5
``solver_failed`` does not increment D38 while a B5 timeout does.
"""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import pytest

from engine import build_graph, evaluate, get_method, static_metrics
from engine.methods.registry import ALL_METHOD_IDS, S9_METHOD_IDS
from evaluation.runner import _config_from, _scenario_from
from evaluation.s9.runner import (
    EXIT_D38,
    EXIT_VIOLATION,
    S9_MUST_BE_FEASIBLE,
    B5SolveRecord,
    ConstraintViolationAbort,
    D38Stop,
    FailureLog,
    S9RunSpec,
    S9WorkerResult,
    _WorkerOutcome,
    assert_method_policy_complete,
    create_run_context,
    policy_covers_method,
    process_b5_record,
    run_heuristic_replication,
    score_static_raw,
)
from evaluation.s9.schemas import S9_RAW_COLUMNS

ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT / "evaluation" / "configs" / "baseline.toml"


def _tiny_scenario():
    raw = tomllib.loads(BASELINE.read_text(encoding="utf-8"))
    scenario = dict(raw["scenario"])
    scenario.update(
        {
            "name": "s9_policy_fixture",
            "n_players": 40,
            "n_games": 4,
            "n_fields": 4,
            "region": "bbox",
        }
    )
    return _scenario_from(scenario)


def _engine_config(seed: int = 1300):
    raw = tomllib.loads(BASELINE.read_text(encoding="utf-8"))
    return _config_from(raw["config"], seed)


def _spec(run_id: str = "policy-run", **overrides) -> S9RunSpec:
    payload = dict(
        run_id=run_id,
        run_type="diagnostic",
        experiment="S9D",
        config_ids=("S9D_STATIC_500x10",),
        method_ids=("S9-B3-repair",),
        method_roles={"S9-B3-repair": "fallback"},
        seed_role="development",
        family_id="S9_DEVELOPMENT",
        seeds=tuple(range(1300, 1330)),
        amendment_sha256="a" * 64,
        amendment_ancestor_sha256="a" * 64,
        evidence_status="development-only",
    )
    payload.update(overrides)
    return S9RunSpec(**payload)


def _context(tmp_path: Path, **spec_overrides):
    spec = _spec(**spec_overrides)
    return create_run_context(
        spec,
        role="diagnostic",
        amendment={"amendment_version": 1, "status": "approved"},
        output_root=tmp_path,
        in_process=True,
    )


def _cell(method: str = "S9-B3-repair"):
    from evaluation.s9.runner import S9CellRun

    return S9CellRun(
        config_id="S9D_STATIC_500x10",
        scenario=_tiny_scenario(),
        config=_engine_config(),
        methods=(method,),
        seeds=(1300,),
        simulate=False,
        sim_params=None,
    )


# ---------------------------------------------------------------------------
# Policy coverage
# ---------------------------------------------------------------------------
@pytest.mark.criteria("6.2", "13.6")
def test_policy_covers_every_non_b5_registry_id_including_b3_repair_and_s9():
    assert assert_method_policy_complete()
    for method_id in ALL_METHOD_IDS:
        assert policy_covers_method(method_id)
        if method_id != "B5":
            assert method_id in S9_MUST_BE_FEASIBLE
    assert "B3-repair" in S9_MUST_BE_FEASIBLE
    assert set(S9_METHOD_IDS).issubset(S9_MUST_BE_FEASIBLE)
    assert "S9-Static-Main" in S9_MUST_BE_FEASIBLE
    assert "S9-Recovery-Main" in S9_MUST_BE_FEASIBLE
    assert "B5" not in S9_MUST_BE_FEASIBLE


@pytest.mark.criteria("6.2", "13.6")
def test_s9_method_violation_writes_all_four_counts_and_aborts(tmp_path, monkeypatch):
    context = _context(tmp_path, run_id="violation-run")
    violations = {
        "ineligible": 1,
        "over_capacity": 2,
        "overlap": 3,
        "duplicate": 4,
    }

    def fake_worker(*args, **kwargs):
        return _WorkerOutcome(
            result=S9WorkerResult(
                metrics={},
                info={"n_players": 1, "n_games": 1},
                violations=violations,
            )
        )

    monkeypatch.setattr(
        "evaluation.s9.runner.run_static_worker", fake_worker
    )
    with pytest.raises(ConstraintViolationAbort) as caught:
        run_heuristic_replication(
            context,
            _cell("S9-B3-repair"),
            "S9-B3-repair",
            1300,
            method_role="fallback",
            resolved_method_id="B3-repair",
        )
    assert caught.value.exit_code == EXIT_VIOLATION
    assert caught.value.violations == violations

    run_payload = json.loads((context.run_dir / "run.json").read_text())
    assert run_payload["status"] == "incomplete"
    assert run_payload["exit_code"] == EXIT_VIOLATION
    failures = context.failures.rows
    assert len(failures) == 1
    row = failures[0]
    assert row["failure_type"] == "constraint_violation"
    assert row["viol_ineligible"] == 1
    assert row["viol_over_capacity"] == 2
    assert row["viol_overlap"] == 3
    assert row["viol_duplicate"] == 4
    assert (context.run_dir / "failures.csv").is_file()
    assert (context.run_dir / "failures.manifest.json").is_file()


@pytest.mark.criteria("13.6")
@pytest.mark.parametrize(
    "method_id",
    ["B3-repair", "S9-B3-repair", "S9-Static-Main", "S9-V4-LS", "B1"],
)
def test_non_b5_ids_use_the_abort_policy(tmp_path, method_id):
    assert method_id in S9_MUST_BE_FEASIBLE
    context = _context(tmp_path, run_id=f"policy-{method_id}")
    with pytest.raises(ConstraintViolationAbort):
        context.abort_for_violations(
            config_id="S9D_STATIC_500x10",
            method=method_id,
            seed=1300,
            violations={"ineligible": 0, "over_capacity": 0, "overlap": 1, "duplicate": 0},
        )
    row = context.failures.rows[0]
    assert row["viol_overlap"] == 1
    assert row["viol_ineligible"] == 0
    assert row["viol_over_capacity"] == 0
    assert row["viol_duplicate"] == 0


# ---------------------------------------------------------------------------
# FailureLog and B5 exact/non-exact/failed handling
# ---------------------------------------------------------------------------
@pytest.mark.criteria("13.7")
def test_failure_log_dedup_and_d38_scope():
    log = FailureLog("run-1", "diagnostic")
    assert log.add(
        experiment="S9D",
        config_id="S9D_STATIC_500x10",
        method="B5",
        seed=1300,
        failure_type="solver_failed",
        description="CP-SAT failed",
    )
    assert log.consecutive_excluded == 0
    assert not log.add(
        experiment="S9D",
        config_id="S9D_STATIC_500x10",
        method="B5",
        seed=1300,
        failure_type="solver_failed",
        description="duplicate",
    )
    assert log.row_count == 1
    assert log.consecutive_excluded == 0

    log.add(
        experiment="S9D",
        config_id="S9D_STATIC_500x10",
        method="S9-V4-LS",
        seed=1300,
        failure_type="error",
        description="worker error",
    )
    assert log.consecutive_excluded == 1
    log.note_non_excluded()
    assert log.consecutive_excluded == 0
    log.add(
        experiment="S9D",
        config_id="S9D_STATIC_500x10",
        method="B5",
        seed=1301,
        failure_type="timeout",
        description="B5 timeout",
    )
    assert log.consecutive_excluded == 1
    log.add(
        experiment="S9D",
        config_id="S9D_STATIC_500x10",
        method="B5",
        seed=1301,
        failure_type="timeout",
        description="duplicate timeout",
    )
    assert log.consecutive_excluded == 1
    assert log.row_count == 3


@pytest.mark.criteria("8.3", "13.7")
def test_b5_solver_failed_does_not_increment_but_timeout_does(tmp_path):
    context = _context(tmp_path, run_id="b5-failed-run")
    failed = B5SolveRecord(
        config_id="S9D_EXACT_50x5",
        seed=1300,
        raw=None,
        evaluation=None,
        status="INFEASIBLE",
        label="failed",
    )
    assert not process_b5_record(
        context, failed, source_csv="exact/s9d_exact_raw.csv"
    )
    assert context.failures.row_count == 1
    assert context.failures.rows[0]["failure_type"] == "solver_failed"
    assert context.failures.consecutive_excluded == 0
    assert context.b5_status_events[-1]["event_type"] == "solver_failed"

    timeout = B5SolveRecord(
        config_id="S9D_EXACT_50x5",
        seed=1301,
        failure_type="timeout",
        error="exceeded 300s",
    )
    assert not process_b5_record(
        context, timeout, source_csv="exact/s9d_exact_raw.csv"
    )
    assert context.failures.rows[-1]["failure_type"] == "timeout"
    assert context.failures.consecutive_excluded == 1
    assert context.b5_status_events[-1]["event_type"] == "timeout"


@pytest.mark.criteria("8.3", "13.7")
def test_b5_non_exact_raw_remains_and_event_is_recorded(tmp_path):
    context = _context(tmp_path, run_id="b5-feasible-run")
    worker = S9WorkerResult(
        metrics={},
        info={"solver_status": "FEASIBLE"},
        violations={"ineligible": 0, "over_capacity": 0, "overlap": 0, "duplicate": 0},
        raw=(("p0000", "g0000"),),
    )
    record = B5SolveRecord(
        config_id="S9D_EXACT_50x5",
        seed=1300,
        raw=worker.raw,
        evaluation=None,
        status="FEASIBLE",
        label="non_exact",
        metrics={},
        info=worker.info,
        violations=worker.violations,
    )
    assert process_b5_record(
        context, record, source_csv="exact/s9d_exact_raw.csv"
    )
    assert context.b5_status_events[-1]["event_type"] == "non_exact"
    assert context.failures.row_count == 0


@pytest.mark.criteria("13.7")
def test_d38_stops_at_twenty_consecutive_timeout_or_worker_errors(tmp_path):
    context = _context(tmp_path, run_id="d38-run")
    for seed in range(1300, 1319):
        context.record_excluded(
            config_id="S9D_STATIC_500x10",
            method="S9-V4-LS",
            seed=seed,
            failure_type="timeout",
            description="timeout",
        )
    assert context.failures.consecutive_excluded == 19
    with pytest.raises(D38Stop) as caught:
        context.record_excluded(
            config_id="S9D_STATIC_500x10",
            method="S9-V4-LS",
            seed=1319,
            failure_type="error",
            description="worker error",
        )
    assert caught.value.count == 20
    payload = json.loads((context.run_dir / "run.json").read_text())
    assert payload["status"] == "incomplete"
    assert payload["exit_code"] == EXIT_D38
    assert (context.run_dir / "failures.csv").is_file()


# ---------------------------------------------------------------------------
# Regression scoring path
# ---------------------------------------------------------------------------
@pytest.mark.criteria("3.3", "3.4", "3.5", "3.8")
def test_stored_regression_fixture_matches_unchanged_scoring_path():
    import json

    from evaluation import generator as gen

    fixture_path = (
        ROOT / "tests" / "s9" / "fixtures" / "s9_scoring_regression.json"
    )
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    scenario = _scenario_from(fixture["scenario"])
    config = _config_from(fixture["config"], int(fixture["seed"]))
    inst = gen.generate(int(fixture["seed"]), scenario)
    exp_inst = type(inst)(
        players=inst.players,
        games=inst.games,
        config=config,
        metadata=inst.metadata,
    )
    graph = build_graph(exp_inst)

    for case in fixture["cases"]:
        raw = tuple((pid, gid) for pid, gid in case["raw"])
        ev, metrics = score_static_raw(
            exp_inst, graph, raw, runtime_s=float(case["runtime_s"]), exact=None
        )
        expected = case["expected"]
        assert sorted(ev.formed) == expected["formed"]
        assert sorted(ev.not_formed) == expected["not_formed"]
        assert sorted(ev.over_capacity) == expected["over_capacity"]
        assert [list(pair) for pair in sorted(ev.final)] == expected["final"]
        assert list(ev.static_obj) == expected["static_obj"]
        assert dict(ev.violations) == expected["violations"]
        for name, expected_metric in expected["metrics"].items():
            actual = metrics[name]
            assert actual.undefined == expected_metric["undefined"]
            if expected_metric["undefined"]:
                assert actual.value != actual.value
            else:
                assert actual.value == expected_metric["value"]


@pytest.mark.criteria("3.3", "3.4", "3.5", "3.8")
def test_regression_fixture_uses_unchanged_evaluator_and_metrics():
    from evaluation import generator as gen

    scenario = _tiny_scenario()
    config = _engine_config()
    inst = gen.generate(1300, scenario)
    exp_inst = type(inst)(
        players=inst.players,
        games=inst.games,
        config=config,
        metadata=inst.metadata,
    )
    graph = build_graph(exp_inst)

    for method_id in ("B1", "B3-repair"):
        match = get_method(method_id)
        result = match(exp_inst.players, exp_inst.games, exp_inst.config)
        raw = tuple((str(pid), str(gid)) for pid, gid in result.raw)
        ev, metrics = score_static_raw(
            exp_inst, graph, raw, result.runtime_s, exact=None
        )
        direct_ev = evaluate(exp_inst, graph, raw)
        direct_metrics = static_metrics(
            exp_inst, graph, direct_ev, result.runtime_s, None
        )
        assert ev.formed == direct_ev.formed
        assert ev.not_formed == direct_ev.not_formed
        assert ev.over_capacity == direct_ev.over_capacity
        assert ev.final == direct_ev.final
        assert ev.static_obj == direct_ev.static_obj
        assert ev.violations == direct_ev.violations
        assert set(metrics) == set(direct_metrics)
        for name in metrics:
            assert metrics[name].undefined == direct_metrics[name].undefined
            if not metrics[name].undefined:
                assert metrics[name].value == pytest.approx(
                    direct_metrics[name].value
                )

        worker = S9WorkerResult(
            metrics={
                name: (float(mv.value), bool(mv.undefined))
                for name, mv in metrics.items()
            },
            info={
                "n_players": len(exp_inst.players),
                "n_games": len(exp_inst.games),
                "n_edges": int(graph.pi.size),
                "n_overlap_pairs": len(graph.overlap_pairs),
                "solver_status": None,
                "solver_bound": None,
                "exact_label": None,
                "formed_count": ev.static_obj[0],
                "quality": ev.static_obj[1],
                "graph_build_s": 0.0,
                "runtime_total_s": float(result.runtime_s),
                "peak_rss_mb": 0.0,
            },
            violations=dict(ev.violations),
            raw=raw,
            evaluation=ev,
        )
        from evaluation.s9.runner import build_s9_raw_row

        row = build_s9_raw_row(
            worker,
            experiment="S9D",
            config_id="S9D_STATIC_500x10",
            method=method_id,
            seed=1300,
            run_id="regression",
            method_role="reference",
            family_id="S9_DEVELOPMENT",
            method_version="v3",
            method_code_sha256="0" * 64,
            resolved_method_id=method_id,
            dynamic_rule="not_applicable",
        )
        assert set(S9_RAW_COLUMNS).issubset(row)
        assert row["formed_count"] == direct_ev.static_obj[0]
        assert row["quality"] == direct_ev.static_obj[1]
        assert row["formation_rate"] == pytest.approx(
            direct_metrics["formation_rate"].value
        )
        if direct_metrics["fill_rate"].undefined:
            assert row["fill_rate_undefined"] is True
        else:
            assert row["fill_rate"] == pytest.approx(
                direct_metrics["fill_rate"].value
            )
        assert row["viol_ineligible"] == direct_ev.violations["ineligible"]
        assert row["viol_over_capacity"] == direct_ev.violations["over_capacity"]
        assert row["viol_overlap"] == direct_ev.violations["overlap"]
        assert row["viol_duplicate"] == direct_ev.violations["duplicate"]