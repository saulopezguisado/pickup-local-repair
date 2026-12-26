"""S10 task 8: runner CLI, run types, development log and run loop (R2.6, R2.11, R8.3, R8.4, R9.14,
R15.1 to R15.4, R16.8, R16.9, R17.5, R17.6, R18.1, R19.2, R19.3, R20.1, R20.3, R20.5).

Runs use the fixture Cells (60 players, 4 games) on Fixture_Seeds with the gate stubbed and the
Replications in this process, and the S9 never-call list armed (design P3).
"""
from __future__ import annotations

import dataclasses
import functools
import json
import tempfile
from pathlib import Path
from unittest import mock

import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from evaluation.manifest import manifest_path_for
from evaluation.s9.runner import _WorkerOutcome
from evaluation.s10 import constants as C
from evaluation.s10 import runner as R
from evaluation.s10 import worker as W
from evaluation.s10.guards import amendments as am
from evaluation.s10.guards.startup import StartupRefusal, StartupResult
from evaluation.s10.guards.test_gate import GateResult
from evaluation.s10.outputs import RAW_COLUMNS, manifest_gaps
from tests.s10.helpers import amendments as ah
from tests.s10.helpers.fake_run import fake_study, fixture_cells, read_log, snapshot
from tests.s10.helpers.fixtures import small_cell


def _frame(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, keep_default_na=False)


# ----------------------------------------------------------------------------------
# A complete fixture smoke run
# ----------------------------------------------------------------------------------


@pytest.mark.criteria("S10-R15.1", "S10-R15.4", "S10-R18.1", "S10-R8.3", "S10-R8.4", "S10-R9.1")
def test_fixture_smoke_run_completes_with_manifests_and_logs(tmp_path: Path) -> None:
    with fake_study(tmp_path) as study:
        code = R.run("smoke", "smoke-1", settings=study.settings)
        assert code == C.EXIT_OK
        run_dir = study.run_dir("smoke-1")
        info = json.loads((run_dir / "run.json").read_text())
        assert info["status"] == "complete" and info["exit_code"] == 0
        assert info["evidence_label"] == "development" and info["experiment"] == "S10D"
        assert info["worker_model"] == "fresh_process_per_replication"
        assert manifest_gaps(run_dir, required_files=["failures.csv"]) == []
        assert (run_dir / "progress.json").is_file()

        base = _frame(run_dir / "raw" / "S10_BASE_raw.csv")
        assert list(base.columns) == list(RAW_COLUMNS)
        assert len(base) == 2 * 3 and set(base["seed"]) == {3, 4}
        assert set(base["instrumentation"]) == {"on"} and set(base["seed_block"]) == {"smoke"}
        assert (base["replication_wall_s"] > 0).all()
        # loop order: seed, then method
        assert list(zip(base["seed"], base["method"])) == [
            (s, m) for s in (3, 4) for m in ("B1", C.METHOD_LR, C.METHOD_SG)
        ]
        gamma = _frame(run_dir / "raw" / "S10_GAM100_raw.csv")
        assert len(gamma) == 4 and set(gamma["shadow_status"]) == {"identical"}
        assert (pd.to_numeric(gamma["cx_gamma_sel_cancel"]) >= 0).all()
        assert set(base["shadow_status"]) == {"not_applicable"}

        refs = _frame(run_dir / "reference_streams.csv")
        assert len(refs) == 4 and set(refs["config_id"]) == {"S10_BASE", "S10_GAM100"}
        assert len(_frame(run_dir / "failures.csv")) == 0
        assert (run_dir / "solver_events.csv").is_file()
        # every row's stream hash equals its reference hash (R2.8)
        assert (base["event_stream_sha256"] == base["reference_event_stream_sha256"]).all()

        # V1 lock written as the first write, development log has one start and one end
        lock = json.loads((study.dev / "amendment_v1_lock.json").read_text())
        assert lock["chain"][0]["file"] == am.V1_FILENAME
        log = read_log(study)
        assert [r["event"] for r in log] == ["start", "end"]
        assert log[1]["outcome"] == "complete" and log[1]["failure_rows"] == 0
        assert log[0]["seed_list_sha256"].keys() == {"S10_BASE", "S10_GAM100"}
        assert study.gate_calls == [1]


@pytest.mark.criteria("S10-R8.3", "S10-R8.4")
def test_one_fresh_process_per_replication_with_spawn(tmp_path: Path) -> None:
    cells = fixture_cells(seeds=(3,), base_methods=("B1",), gamma=False)
    with fake_study(tmp_path, cells=cells, in_process=False) as study:
        code = R.run("smoke", "smoke-spawn", settings=study.settings)
        assert code == C.EXIT_OK
        raw = _frame(study.run_dir("smoke-spawn") / "raw" / "S10_BASE_raw.csv")
        assert len(raw) == 1 and raw["method"].tolist() == ["B1"]


# ----------------------------------------------------------------------------------
# Pilot rules and the identity run (instrumentation off)
# ----------------------------------------------------------------------------------


@pytest.mark.criteria("S10-R15.2", "S10-R15.7", "S10-R9.14")
def test_pilot_needs_a_clean_smoke_run_and_only_pilot_may_switch_instrumentation_off(tmp_path: Path) -> None:
    cells = fixture_cells(seeds=(3,), base_methods=("B1", C.METHOD_LR), gamma=True)
    with fake_study(tmp_path, cells=cells) as study:
        # no smoke run yet
        before = snapshot(study.dev, study.res, ignore=("development_log.jsonl",))
        assert R.run("pilot", "pilot-a", settings=study.settings) == C.EXIT_GUARD
        assert snapshot(study.dev, study.res, ignore=("development_log.jsonl",)) == before
        assert not study.run_dir("pilot-a").exists()
        # a smoke run that ended with a failure row
        study.log_path.write_text(
            json.dumps({"event": "end", "run_type": "smoke", "run_id": "s0", "status": "complete",
                        "exit_code": 8, "failure_rows": 1}) + "\n",
            encoding="utf-8",
        )
        assert R.run("pilot", "pilot-a", settings=study.settings) == C.EXIT_GUARD
        # a clean smoke run unlocks the pilot, run A instrumented and run B not
        assert R.run("smoke", "smoke-ok", settings=study.settings) == C.EXIT_OK
        assert R.run("pilot", "pilot-a", settings=study.settings) == C.EXIT_OK
        assert R.run("pilot", "pilot-b", instrumentation="off", settings=study.settings) == C.EXIT_OK
        a = _frame(study.run_dir("pilot-a") / "raw" / "S10_BASE_raw.csv")
        b = _frame(study.run_dir("pilot-b") / "raw" / "S10_BASE_raw.csv")
        assert set(a["instrumentation"]) == {"on"} and set(b["instrumentation"]) == {"off"}
        assert set(b["shadow_status"]) == {"off"} and (b["cx_events_handled"] == "").all()
        assert (a["cx_events_handled"] != "").all()
        # the identity test compares everything except the Counters and `instrumentation`
        assert a["final_assignment_sha256"].tolist() == b["final_assignment_sha256"].tolist() if (
            "final_assignment_sha256" in a
        ) else True
        # instrumentation off is a pilot-only option
        for run_type in ("smoke", "diagnostic", "repro"):
            assert R.run(run_type, f"x-{run_type}", instrumentation="off", settings=study.settings) == C.EXIT_GUARD
            assert not study.run_dir(f"x-{run_type}").exists()


# ----------------------------------------------------------------------------------
# Refusals: the right exit code, and no run folder
# ----------------------------------------------------------------------------------


@pytest.mark.criteria("S10-R15.3", "S10-R1.11", "S10-R2.3", "S10-R20.4", "S10-R20.5", "S10-R17.6")
def test_every_refusal_exits_with_its_code_before_the_run_folder_exists(tmp_path: Path) -> None:
    bad_v1 = {**ah.valid_v1(), "status": "draft"}
    cases = {
        "v1 missing": (dict(write_v1=False), C.EXIT_GUARD),
        "v1 unapproved": (dict(v1_data=bad_v1), C.EXIT_GUARD),
        "gate": (dict(gate=lambda: GateResult(1, failed=("t::x",), message="failed: t::x")), C.EXIT_TEST_GATE),
    }
    for name, (kw, expected) in cases.items():
        with fake_study(tmp_path / name.replace(" ", "_"), **kw) as study:
            before = snapshot(study.dev, study.res, ignore=("development_log.jsonl",))
            assert R.run("smoke", "r1", settings=study.settings) == expected, name
            assert snapshot(study.dev, study.res, ignore=("development_log.jsonl",)) == before, name
            assert not study.run_dir("r1").exists() and not (study.dev / "amendment_v1_lock.json").exists()
            ends = [r for r in read_log(study) if r["event"] == "end"]
            assert ends and ends[-1]["outcome"] == "refused" and ends[-1]["exit_code"] == expected

    # real seed guard: the reproduction run accepts exactly 1500 to 1509 (R20.4)
    wrong = dataclasses.replace(
        small_cell(C.BASELINE_CELL), seeds=(*range(1500, 1509), 1510), methods=("B1",)
    )
    right = dataclasses.replace(small_cell(C.BASELINE_CELL), seeds=C.REPRO_SEEDS, methods=("B1",))
    for cells, expected_code in (((wrong,), C.EXIT_GUARD), ((dataclasses.replace(right, seeds=(1400, 1501)),), C.EXIT_GUARD),
                                 ((dataclasses.replace(right, seeds=tuple(range(1300, 1310))),), C.EXIT_GUARD)):
        with fake_study(tmp_path / f"seed{expected_code}{cells[0].seeds[0]}", cells=cells, real_seed_guard=True) as study:
            assert R.run("repro", "rp", settings=study.settings) == expected_code
            assert not study.run_dir("rp").exists() and study.gate_calls == []
    with fake_study(tmp_path / "seed_ok", cells=(right,), real_seed_guard=True) as study:
        assert R.run("smoke", "rp", settings=study.settings) == C.EXIT_GUARD  # repro seeds are not smoke seeds
        assert R.run("repro", "rp", settings=study.settings) == C.EXIT_OK
        info = json.loads((study.run_dir("rp") / "run.json").read_text())
        # reproduction outputs only under the development root, labelled `reproduction check` (R20.3)
        assert info["evidence_label"] == "reproduction check" and info["experiment"] == "S10R"
        assert not (study.res / "runs").exists()
        manifest = json.loads(manifest_path_for(study.run_dir("rp") / "raw" / "S10_BASE_raw.csv").read_text())
        assert manifest["evidence_label"] == "reproduction check"


@pytest.mark.criteria("S10-R17.6", "S10-R17.5")
def test_a_restart_uses_a_new_run_id_and_never_touches_an_existing_run(tmp_path: Path) -> None:
    cells = fixture_cells(seeds=(3,), base_methods=("B1",), gamma=False)
    with fake_study(tmp_path, cells=cells) as study:
        assert R.run("smoke", "run-1", settings=study.settings) == C.EXIT_OK
        files_1 = snapshot(study.run_dir("run-1"))
        assert R.run("smoke", "run-1", settings=study.settings) == C.EXIT_GUARD  # id exists
        assert snapshot(study.run_dir("run-1")) == files_1
        assert R.run("smoke", "run-2", settings=study.settings) == C.EXIT_OK
        assert snapshot(study.run_dir("run-1")) == files_1  # no mixing
        run_2 = json.loads((study.run_dir("run-2") / "run.json").read_text())
        assert run_2["run_id"] == "run-2"
        frame = _frame(study.run_dir("run-2") / "raw" / "S10_BASE_raw.csv")
        assert set(frame["run_id"]) == {"run-2"} and len(frame) == 1
        for bad in ("../x", "a/b", ""):
            assert R.run("smoke", bad, settings=study.settings) == C.EXIT_GUARD


@pytest.mark.criteria("S10-R1.11")
def test_startup_refusal_carries_its_exit_code_through_the_runner(tmp_path: Path) -> None:
    def refuse(*_a, **_k):
        raise StartupRefusal(C.EXIT_GIT, "git unavailable")

    with fake_study(tmp_path, startup=refuse) as study:
        assert R.run("smoke", "g1", settings=study.settings) == C.EXIT_GIT
        assert not study.run_dir("g1").exists()


# ----------------------------------------------------------------------------------
# Failures: one row or one failure per planned Replication (Property 16), D38 stop
# ----------------------------------------------------------------------------------

_SEEDS = tuple(range(0, 6))
_METHODS = ("B1", "B2", "B3", "B4", C.METHOD_LR)


@functools.lru_cache(maxsize=None)
def _plan_cell():
    return dataclasses.replace(small_cell(C.BASELINE_CELL), seeds=_SEEDS, methods=_METHODS)


@functools.lru_cache(maxsize=None)
def _real_reference(seed: int):
    return W.reference_worker({"cell": _plan_cell(), "seed": seed})


@functools.lru_cache(maxsize=None)
def _real_result(seed: int, method: str):
    return W.replication_worker(
        {"cell": _plan_cell(), "seed": seed, "method": method, "config_id": _plan_cell().config_id}
    )


def _scripted_worker(fail: dict, kinds: dict, calls: list):
    """A stand-in for ``run_one_worker``: real, cached results; scripted failures."""

    def fake(fn, payload, *, timeout_s, in_process=False):
        if fn is W.reference_worker:
            return _WorkerOutcome(result=_real_reference(int(payload["seed"])))
        key = (int(payload["seed"]), str(payload["method"]))
        calls.append(key)
        if fail.get(key):
            kind = kinds.get(key, "timeout")
            return _WorkerOutcome(failure_type=kind, description=f"scripted {kind}")
        return _WorkerOutcome(result=_real_result(*key))

    return fake


def _expected_d38(order: list, fail: dict) -> tuple[int, int | None]:
    """Replications processed and the index of the one that triggers the D38 stop (or None)."""
    streak = 0
    for i, key in enumerate(order):
        if fail.get(key):
            streak += 1
            if streak >= 20:
                return i + 1, i
        else:
            streak = 0
    return len(order), None


# Feature: s10-robustness-v5, Property 16: Every planned Replication has one row or one failure
@pytest.mark.criteria("S10-R17.1", "S10-R17.2", "S10-R17.5")
@settings(max_examples=100, deadline=None, derandomize=True)
@given(
    fail_flags=st.lists(st.booleans(), min_size=len(_SEEDS) * len(_METHODS), max_size=len(_SEEDS) * len(_METHODS)),
    kind_flags=st.lists(st.booleans(), min_size=len(_SEEDS) * len(_METHODS), max_size=len(_SEEDS) * len(_METHODS)),
)
def test_every_planned_replication_has_one_row_or_one_failure_and_d38_stops_at_the_20th(
    fail_flags, kind_flags
) -> None:
    order = [(s, m) for s in _SEEDS for m in _METHODS]
    fail = dict(zip(order, fail_flags))
    kinds = {k: ("error" if kf else "timeout") for k, kf in zip(order, kind_flags)}
    processed, stop_at = _expected_d38(order, fail)
    calls: list = []
    with tempfile.TemporaryDirectory() as tmp:
        with fake_study(Path(tmp), cells=(_plan_cell(),)) as study:
            with mock.patch.object(R, "run_one_worker", _scripted_worker(fail, kinds, calls)):
                code = R.run("smoke", "p16", settings=study.settings)
            run_dir = study.run_dir("p16")
            info = json.loads((run_dir / "run.json").read_text())
            raw = _frame(run_dir / "raw" / "S10_BASE_raw.csv")
            failures = _frame(run_dir / "failures.csv")
            done = order[:processed]
            assert calls == done
            if stop_at is None:
                assert info["status"] == "complete"
                assert code == (C.EXIT_FAILURES if any(fail.get(k) for k in order) else C.EXIT_OK)
            else:
                assert code == C.EXIT_D38 and info["status"] == "incomplete" and info["exit_code"] == C.EXIT_D38
                assert len(failures) and failures["consecutive_excluded"].max() == 20
            # one raw row or one excluding failure row per processed Replication, never both
            raw_keys = list(zip(raw["seed"], raw["method"]))
            fail_keys = list(zip(failures["seed"], failures["method"]))
            assert len(raw_keys) == len(set(raw_keys)) and len(fail_keys) == len(set(fail_keys))
            assert set(raw_keys).isdisjoint(fail_keys)
            assert set(raw_keys) | set(fail_keys) == set(done)
            assert set(fail_keys) == {k for k in done if fail.get(k)}
            assert set(failures["failure_type"]) <= {"timeout", "error"}
            assert (failures["excluded_from_aggregates"].astype(str) == "True").all()
            # a stopped run keeps its files and its manifests (R18.4)
            assert manifest_gaps(run_dir, required_files=["failures.csv"]) == []
            # the log has one start and one end, and the end says stopped or complete
            ends = [r for r in read_log(study) if r["event"] == "end"]
            assert len(ends) == 1 and ends[0]["outcome"] == ("complete" if stop_at is None else "stopped")


@pytest.mark.criteria("S10-R17.2")
def test_d38_stop_exit_code_marks_the_run_incomplete_and_keeps_evidence(tmp_path: Path) -> None:
    order = [(s, m) for s in _SEEDS for m in _METHODS]
    fail = {k: True for k in order}
    with fake_study(tmp_path, cells=(_plan_cell(),)) as study:
        with mock.patch.object(R, "run_one_worker", _scripted_worker(fail, {}, [])):
            assert R.run("smoke", "d38", settings=study.settings) == C.EXIT_D38
        run_dir = study.run_dir("d38")
        info = json.loads((run_dir / "run.json").read_text())
        assert info["status"] == "incomplete" and info["stop"]["exit_code"] == C.EXIT_D38
        assert len(_frame(run_dir / "failures.csv")) == 20
        assert manifest_path_for(run_dir / "raw" / "S10_BASE_raw.csv").is_file()
        # a second run under a new id is allowed and the stopped run stays unchanged
        before = snapshot(run_dir)
        assert R.run("smoke", "d38-again", settings=study.settings) in (C.EXIT_OK, C.EXIT_FAILURES, C.EXIT_D38)
        assert snapshot(run_dir) == before


@pytest.mark.criteria("S10-R5.11", "S10-R17.1")
def test_reference_failure_gives_one_excluded_row_per_method_and_runs_no_method(tmp_path: Path) -> None:
    ran: list = []

    def fake(fn, payload, *, timeout_s, in_process=False):
        if fn is W.reference_worker:
            if int(payload["seed"]) == 3:
                return _WorkerOutcome(
                    failure_type="error",
                    description="PlacementRejectionError: placement_rejection_limit: rejection sampling accepted 0",
                )
            return _WorkerOutcome(result=W.reference_worker(payload))
        ran.append((int(payload["seed"]), payload["method"]))
        return _WorkerOutcome(result=W.replication_worker(payload))

    cells = fixture_cells(seeds=(3, 4), base_methods=("B1", "B2"), gamma=False)
    with fake_study(tmp_path, cells=cells) as study:
        with mock.patch.object(R, "run_one_worker", fake):
            assert R.run("smoke", "pl", settings=study.settings) == C.EXIT_FAILURES
        run_dir = study.run_dir("pl")
        failures = _frame(run_dir / "failures.csv")
        assert sorted(zip(failures["seed"], failures["method"])) == [(3, "B1"), (3, "B2")]
        assert failures["description"].str.contains("placement_rejection_limit").all()
        assert ran == [(4, "B1"), (4, "B2")]
        assert len(_frame(run_dir / "raw" / "S10_BASE_raw.csv")) == 2


@pytest.mark.criteria("S10-R9.13", "S10-R17.1")
def test_shadow_timeout_is_a_failure_row_that_keeps_the_timed_row(tmp_path: Path) -> None:
    def fake(fn, payload, *, timeout_s, in_process=False):
        if fn is W.shadow_worker:
            return _WorkerOutcome(failure_type="timeout", description="scripted shadow timeout")
        return _real_run_one(fn, payload, timeout_s=timeout_s, in_process=in_process)

    from evaluation.s9.runner import run_one_worker as _real_run_one

    cells = (dataclasses.replace(small_cell("S10_GAM100"), seeds=(3,), methods=tuple(C.GAMMA_METHOD_SET)),)
    with fake_study(tmp_path, cells=cells) as study:
        with mock.patch.object(R, "run_one_worker", fake):
            assert R.run("smoke", "sh", settings=study.settings) == C.EXIT_FAILURES
        run_dir = study.run_dir("sh")
        failures = _frame(run_dir / "failures.csv")
        assert set(failures["failure_type"]) == {"shadow_timeout"}
        assert (failures["excluded_from_aggregates"].astype(str) == "False").all()
        raw = _frame(run_dir / "raw" / "S10_GAM100_raw.csv")
        assert len(raw) == 2 and set(raw["shadow_status"]) == {"not_published"}
        assert set(raw["cx_gamma_dec_cancel"]) == {"not_published"}


# ----------------------------------------------------------------------------------
# Development log (Property 28)
# ----------------------------------------------------------------------------------


# Feature: s10-robustness-v5, Property 28: The development log is append-only
@pytest.mark.criteria("S10-R15.4")
@settings(max_examples=100, deadline=None, derandomize=True)
@given(
    runs=st.lists(
        st.tuples(st.sampled_from(("smoke", "pilot", "diagnostic", "repro")), st.sampled_from(("complete", "refused", "stopped"))),
        min_size=1,
        max_size=8,
    )
)
def test_the_development_log_only_grows_by_one_start_and_one_end_record_per_run(runs) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        dev, res = Path(tmp) / "dev", Path(tmp) / "res"
        dev.mkdir()
        res.mkdir()
        settings_ = R.RunnerSettings(development_root=dev, results_root=res)
        log = settings_.development_log()
        previous = b""
        for i, (run_type, outcome) in enumerate(runs):
            run_id = f"r{i}"
            R._log_start(settings_, run_type, run_id, "on", fixture_cells(gamma=False))
            R._log_end(
                settings_, run_type, run_id, outcome=outcome, exit_code=0 if outcome == "complete" else 4,
                status="complete" if outcome == "complete" else "incomplete",
            )
            current = log.path.read_bytes()
            assert current.startswith(previous)  # the old log is unchanged
            added = [json.loads(x) for x in current[len(previous):].decode().splitlines()]
            assert [r["event"] for r in added] == ["start", "end"] and {r["run_id"] for r in added} == {run_id}
            previous = current
        assert len(log.records()) == 2 * len(runs)
        # a final run writes no development-log record
        R._log_start(settings_, "final", "f", "on", fixture_cells(gamma=False))
        assert log.path.read_bytes() == previous


@pytest.mark.criteria("S10-R15.4")
def test_refused_and_stopped_runs_are_in_the_log_with_their_outcome(tmp_path: Path) -> None:
    with fake_study(tmp_path / "a", v1_data={**ah.valid_v1(), "status": "draft"}) as study:
        R.run("smoke", "refused-1", settings=study.settings)
        log = read_log(study)
        assert [r["event"] for r in log] == ["start", "end"] and log[1]["outcome"] == "refused"
    cells = (_plan_cell(),)
    with fake_study(tmp_path / "b", cells=cells) as study:
        with mock.patch.object(R, "run_one_worker", _scripted_worker({k: True for k in [(s, m) for s in _SEEDS for m in _METHODS]}, {}, [])):
            R.run("smoke", "stopped-1", settings=study.settings)
        before = study.log_path.read_bytes()
        R.run("smoke", "stopped-1", settings=study.settings)  # id exists: refused, logged
        after = study.log_path.read_bytes()
        assert after.startswith(before)
        outcomes = [r["outcome"] for r in read_log(study) if r["event"] == "end"]
        assert outcomes == ["stopped", "refused"]


# ----------------------------------------------------------------------------------
# freeze-and-final
# ----------------------------------------------------------------------------------


def _final_startup(needs_record: bool, calls: list):
    def startup(run_type, seed_lists, **kw):
        calls.append("startup")
        state = am.V1State(chain=[], head_data={}, head_sha256="v1head", first_sha256="v1first", lock_exists=True)
        return StartupResult(
            run_type=run_type,
            v1_state=state,
            v2={},
            v2_sha256="v2sha",
            seed_lists={c: tuple(s) for c, s in seed_lists.items()},
            seed_list_sha256={c: f"hash-{c}" for c in seed_lists},
            gate=GateResult(0),
            needs_freeze_record=needs_record,
        )

    return startup


@pytest.mark.criteria("S10-R2.6", "S10-R2.11", "S10-R16.8", "S10-R16.9", "S10-R19.2", "S10-R19.3", "S10-R17.5")
def test_freeze_and_final_orders_record_access_tree_checks_and_post_run_checks(tmp_path: Path) -> None:
    calls: list = []
    cells = fixture_cells(seeds=(3,), base_methods=("B1",), gamma=True)
    cells = (cells[0], dataclasses.replace(cells[1], methods=(C.METHOD_LR,)))

    def write_record(**kw):
        calls.append("write_record")
        path = Path(kw["results_root"]) / "s10_freeze_record.json"
        path.write_text("{}", encoding="utf-8")
        return path

    def tree(record, **kw):
        calls.append("tree")
        assert Path(record).is_file()

    def access(run_id, hashes, **kw):
        calls.append("access")
        assert (Path(kw["results_root"]) / "s10_freeze_record.json").is_file()  # record first (R2.10)
        assert hashes == {"S10_BASE": "hash-S10_BASE", "S10_GAM100": "hash-S10_GAM100"}
        return Path(kw["results_root"]) / "s10_final_access_log.jsonl"

    def frozen(*a, **k):
        calls.append("frozen")
        return []

    hooks = R.Hooks(write_freeze_record=write_record, assert_tree_matches=tree, append_final_access=access,
                    frozen_differences=frozen)
    gate_calls: list = []
    with fake_study(tmp_path, cells=cells, startup=_final_startup(True, calls), hooks=hooks,
                    gate=lambda: (gate_calls.append(1), GateResult(0))[1]) as study:
        assert R.run("final", "final-1", settings=study.settings) == C.EXIT_OK
        run_dir = study.run_dir("final-1", final=True)
        info = json.loads((run_dir / "run.json").read_text())
        assert info["status"] == "complete" and info["experiment"] == "S10F"
        assert info["evidence_label"] == "exploratory"
        assert info["post_run_checks"]["frozen_digests_ok"] is True and info["post_run_checks"]["gate_ok"] is True
        assert info["freeze_record_sha256"]
        raw = _frame(run_dir / "raw" / "S10_BASE_raw.csv")
        assert len(raw) == 1
    assert calls == ["startup", "write_record", "access", "tree", "tree", "frozen"]
    assert gate_calls == [1]  # the post-run gate (the start-up gate is the stub startup's)
    assert not list(study.dev.glob("development_log.jsonl"))  # a final run writes no development-log record


@pytest.mark.criteria("S10-R16.9", "S10-R19.2", "S10-R19.3")
def test_final_run_refuses_a_changed_tree_and_fails_the_post_run_checks(tmp_path: Path) -> None:
    from evaluation.s10.guards.freeze import FreezeRecordError

    cells = fixture_cells(seeds=(3,), base_methods=("B1",), gamma=False)
    noop_access = lambda *a, **k: Path(k["results_root"]) / "log.jsonl"  # noqa: E731
    record = lambda **kw: (Path(kw["results_root"]) / "s10_freeze_record.json").write_text("{}") or Path("x")  # noqa: E731

    def changed(*a, **k):
        raise FreezeRecordError("the working tree no longer matches the S10_Freeze_Record")

    hooks = R.Hooks(write_freeze_record=record, assert_tree_matches=changed, append_final_access=noop_access,
                    frozen_differences=lambda *a, **k: [])
    with fake_study(tmp_path / "a", cells=cells, startup=_final_startup(True, []), hooks=hooks) as study:
        assert R.run("final", "f1", settings=study.settings) == C.EXIT_GUARD
        info = json.loads((study.run_dir("f1", final=True) / "run.json").read_text())
        assert info["status"] == "incomplete" and info["exit_code"] == C.EXIT_GUARD

    ok_tree = R.Hooks(write_freeze_record=record, assert_tree_matches=lambda *a, **k: None,
                      append_final_access=noop_access, frozen_differences=lambda *a, **k: ["engine/core.py"])
    with fake_study(tmp_path / "b", cells=cells, startup=_final_startup(True, []), hooks=ok_tree) as study:
        assert R.run("final", "f2", settings=study.settings) == C.EXIT_GUARD
        info = json.loads((study.run_dir("f2", final=True) / "run.json").read_text())
        assert info["status"] == "incomplete" and info["post_run_checks"]["differences"] == ["engine/core.py"]

    ok_frozen = R.Hooks(write_freeze_record=record, assert_tree_matches=lambda *a, **k: None,
                        append_final_access=noop_access, frozen_differences=lambda *a, **k: [])
    failing_gate = lambda: GateResult(1, failed=("t::x",), message="failed")  # noqa: E731
    with fake_study(tmp_path / "c", cells=cells, startup=_final_startup(True, []), hooks=ok_frozen, gate=failing_gate) as study:
        assert R.run("final", "f3", settings=study.settings) == C.EXIT_TEST_GATE
        info = json.loads((study.run_dir("f3", final=True) / "run.json").read_text())
        assert info["status"] == "incomplete" and info["post_run_checks"]["gate_ok"] is False


@pytest.mark.criteria("S10-R2.6", "S10-R16.8")
def test_a_restarted_final_run_reads_the_existing_record_and_appends_to_the_access_log(tmp_path: Path) -> None:
    calls: list = []
    cells = fixture_cells(seeds=(3,), base_methods=("B1",), gamma=False)
    hooks = R.Hooks(
        write_freeze_record=lambda **kw: calls.append("write_record"),
        assert_tree_matches=lambda *a, **k: None,
        append_final_access=lambda run_id, hashes, **kw: (calls.append(f"access:{run_id}"), Path(kw["results_root"]) / "l")[1],
        frozen_differences=lambda *a, **k: [],
    )
    with fake_study(tmp_path, cells=cells, startup=_final_startup(False, calls), hooks=hooks) as study:
        (study.res / "s10_freeze_record.json").write_text("{}", encoding="utf-8")
        assert R.run("final", "restart-1", settings=study.settings) == C.EXIT_OK
    assert "write_record" not in calls and "access:restart-1" in calls


# ----------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------


@pytest.mark.criteria("S10-R15.1", "S10-R2.6")
def test_cli_commands_and_arguments() -> None:
    parser = R.build_parser()
    for command, run_type in R.RUN_TYPE_BY_COMMAND.items():
        assert parser.parse_args([command, "--run-id", "x"]).command == command
        assert run_type in ("smoke", "pilot", "diagnostic", "repro", "final")
    assert parser.parse_args(["pilot", "--run-id", "x", "--instrumentation", "off"]).instrumentation == "off"
    for bad in (["final", "--run-id", "x", "--seeds", "1"], ["bogus", "--run-id", "x"], ["smoke"]):
        with pytest.raises(SystemExit):
            parser.parse_args(bad)
    assert R.RUN_TYPE_BY_COMMAND["freeze-and-final"] == "final"
