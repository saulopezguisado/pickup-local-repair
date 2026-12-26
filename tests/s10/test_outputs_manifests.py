"""S10 task 6: Raw_Row, output writer, Manifests and run files (R2.12, R3.3, R3.8, R5.14, R5.15,
R6.18, R7.3, R8.5, R8.6, R10.2, R17.4, R18.1 to R18.6).

Real worker results of the 60 x 4 fixture Cell on Fixture_Seeds feed the Raw_Row tests. Output
roots are temporary directories; nothing is written under the real S10 roots.
"""
from __future__ import annotations

import csv
import dataclasses
import functools
import io
import json
import tempfile
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from evaluation.manifest import manifest_path_for
from evaluation.s9.runner import build_s9_raw_row
from evaluation.s9.schemas import S9_RAW_COLUMNS
from evaluation.s9.seed_guard import seed_set_hash
from evaluation.s10 import constants as C
from evaluation.s10 import outputs as O
from evaluation.s10 import worker as W
from evaluation.s10.failures import FAILURE_COLUMNS, FailureLog
from evaluation.s10.guards.paths import PathGuardError
from tests.s10.helpers.fixtures import small_cell

SEED = 3
V4_RAW = (
    C.REPO_ROOT
    / "evaluation/results_v4/runs/s9c-20261207T082806Z-recovery/recovery/s9r_recovery_raw.csv"
)
COUNTERS_ZERO = {c: 0 for c in O.COUNTER_COLUMNS}


@functools.lru_cache(maxsize=None)
def _result(method: str):
    c = small_cell()
    return W.replication_worker({"cell": c, "seed": SEED, "method": method, "config_id": c.config_id})


@functools.lru_cache(maxsize=None)
def _reference():
    return W.reference_worker({"cell": small_cell(), "seed": SEED})


def _row(method=C.METHOD_LR, **kw):
    args = dict(
        cell=small_cell(),
        method=method,
        seed=SEED,
        run_id="r1",
        run_type="smoke",
        seed_block="smoke",
        instrumentation="on",
        replication_wall_s=1.5,
        counters=COUNTERS_ZERO,
    )
    args.update(kw)
    return O.build_raw_row(_result(method), _reference(), **args)


def _context(run_id="r1", run_type="smoke"):
    cells = [small_cell()]
    return O.ManifestContext.from_cells(cells, run_id=run_id, run_type=run_type)


def _read(path: Path) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(path.read_text(encoding="utf-8"))))


# ---------------------------------------------------------------------------- Raw_Row


@pytest.mark.criteria("S10-R10.2")
@pytest.mark.skipif(not V4_RAW.is_file(), reason="v4 record file absent")
def test_first_88_columns_equal_the_v4_header():
    header = V4_RAW.read_text(encoding="utf-8").splitlines()[0].split(",")
    assert tuple(header) == tuple(S9_RAW_COLUMNS) == O.RAW_COLUMNS[:88]
    assert len(O.RAW_COLUMNS) == 88 + len(O.S10_RAW_APPEND_COLUMNS)
    assert O.S10_RAW_APPEND_COLUMNS[-1] == "shadow_status"


@pytest.mark.criteria("S10-R18.6", "S10-R3.8", "S10-R5.14", "S10-R6.18", "S10-R7.3", "S10-R8.5")
def test_raw_row_has_every_column_and_the_v4_part_equals_the_unchanged_builder():
    row = _row(C.METHOD_LR)
    assert tuple(row) == O.RAW_COLUMNS
    cell, ref, res = small_cell(), _reference(), _result(C.METHOD_LR)
    v4 = build_s9_raw_row(
        res.worker,
        experiment="S10D",
        config_id=cell.config_id,
        method=C.METHOD_LR,
        seed=SEED,
        run_id="r1",
        method_role="fallback",
        family_id=f"S10_FAMILY_{cell.config_id}",
        method_version="s9-v1",
        method_code_sha256=O._method_code_sha256(C.METHOD_LR),
        resolved_method_id="B3-repair",
        dynamic_rule="Proposed",
        wallclock_utc=row["wallclock_utc"],
    )
    for column in S9_RAW_COLUMNS:
        a, b = row[column], v4[column]
        assert a == b or (a != a and b != b), column
    assert row["field_count"] == 4 and row["game_pitch_set_size"] == ref.instance.game_pitch_set_size
    assert row["same_pitch_overlap_pairs"] == ref.instance.same_pitch_overlap_pairs
    assert row["eligible_edges_initial"] == ref.instance.eligible_edges_initial
    assert row["expected_arrivals"] == ref.stream.expected_arrivals
    assert row["realised_arrivals"] == ref.stream.realised_arrivals
    assert row["realised_cancellations"] == ref.stream.realised_cancellations
    assert row["accepted_cancellations"] == res.accepted_cancellations
    assert row["shock_added_cancellations"] == "not_applicable"
    assert row["placement_mode"] == "clustered" and row["arrival_mode"] == "constant"
    assert row["cancel_pattern"] == "uniform" and row["cell_timeout_s"] == small_cell().timeout_s
    assert row["replication_wall_s"] == 1.5 and row["seed_block"] == "smoke"
    assert row["formation_rate_t0"] == res.formation_rate_t0
    assert row["event_stream_sha256"] == row["reference_event_stream_sha256"]
    assert row["experiment"] == "S10D" and row["family_id"] == f"S10_FAMILY_{cell.config_id}"
    assert row["s10_method_label"] == "LR" and row["shadow_status"] == "not_applicable"


@pytest.mark.criteria("S10-R4.8")
def test_rolling_solve_counts_only_for_rolling():
    rolling, lr = _row(C.METHOD_ROLLING), _row(C.METHOD_LR)
    counts = _result(C.METHOD_ROLLING).solve_counts
    assert (rolling["rolling_solves_optimal"], rolling["rolling_solves_failed"]) == (
        counts["optimal"],
        counts["failed"],
    )
    assert lr["rolling_solves_optimal"] == "not_applicable"


@pytest.mark.criteria("S10-R9.14")
def test_instrumentation_off_leaves_counters_blank_and_on_needs_them():
    off = _row(instrumentation="off", counters=None)
    assert all(off[c] is None for c in O.COUNTER_COLUMNS) and off["shadow_status"] == "off"
    with pytest.raises(ValueError):
        _row(instrumentation="on", counters=None)
    with pytest.raises(KeyError):
        _row(counters={"cx_events_handled": 1})
    with pytest.raises(ValueError):
        _row(seed_block="nonsense")


@pytest.mark.criteria("S10-R17.4", "S10-R3.8")
def test_undefined_descriptors_are_written_blank_not_zero(tmp_path):
    ref = _reference()
    blank = dataclasses.replace(
        ref,
        instance=dataclasses.replace(
            ref.instance,
            mean_eligible_players_per_game=None,
            distance_binding_share=None,
            mean_player_nearest_pitch_mi=None,
        ),
    )
    row = O.build_raw_row(
        _result(C.METHOD_B1),
        blank,
        cell=small_cell(),
        method=C.METHOD_B1,
        seed=SEED,
        run_id="r1",
        run_type="smoke",
        seed_block="smoke",
        instrumentation="off",
        replication_wall_s=0.1,
    )
    writer = O.OutputWriter(
        tmp_path / "dev" / "runs" / "r1", _context(), development_root=tmp_path / "dev",
        results_root=tmp_path / "res", repo_dir=tmp_path,
    )
    path = writer.write_csv("raw/x_raw.csv", [row, _row(C.METHOD_LR, counters=COUNTERS_ZERO)], O.RAW_COLUMNS)
    first, second = _read(path)
    for column in ("mean_eligible_players_per_game", "distance_binding_share", "mean_player_nearest_pitch_mi"):
        assert first[column] == "" and second[column] != ""
    # integers stay integers when another row holds a blank in the same column
    assert first["field_count"] == "4" and first["eligible_edges_initial"] == str(
        ref.instance.eligible_edges_initial
    )
    assert first["cx_events_handled"] == "" and second["cx_events_handled"] == "0"


@pytest.mark.criteria("S10-R17.4")
def test_published_row_of_an_instance_without_eligible_edges_has_blank_undefined_metrics(tmp_path):
    c = small_cell()
    c0 = dataclasses.replace(c, config=dataclasses.replace(c.config, radius_mi=1e-9))
    res = W.replication_worker({"cell": c0, "seed": SEED, "method": C.METHOD_LR, "config_id": c0.config_id})
    ref = W.reference_worker({"cell": c0, "seed": SEED})
    row = O.build_raw_row(
        res, ref, cell=c0, method=C.METHOD_LR, seed=SEED, run_id="r1", run_type="smoke",
        seed_block="smoke", instrumentation="off", replication_wall_s=0.1,
    )
    assert row["eligible_edges_initial"] == 0 and row["recovery_rate_undefined"] is True
    writer = O.OutputWriter(
        tmp_path / "dev" / "runs" / "r1", _context(), development_root=tmp_path / "dev",
        results_root=tmp_path / "res", repo_dir=tmp_path,
    )
    (back,) = _read(writer.write_csv("raw/z_raw.csv", [row], O.RAW_COLUMNS))
    assert back["recovery_rate"] == "" and back["eligible_edges_initial"] == "0"


@pytest.mark.criteria("S10-R10.2")
def test_assignment_order_never_changes_the_row():
    res = _result(C.METHOD_LR)
    assert res.worker.raw is not None and len(res.worker.raw) > 1
    shuffled = dataclasses.replace(res, worker=dataclasses.replace(res.worker, raw=tuple(reversed(res.worker.raw))))
    a = _row(C.METHOD_LR)
    b = O.build_raw_row(
        shuffled, _reference(), cell=small_cell(), method=C.METHOD_LR, seed=SEED, run_id="r1",
        run_type="smoke", seed_block="smoke", instrumentation="on", replication_wall_s=1.5,
        counters=COUNTERS_ZERO, wallclock_utc=a["wallclock_utc"],
    )
    assert all(a[k] == b[k] or (a[k] != a[k] and b[k] != b[k]) for k in a)
    assert O.canonical_raw(reversed(res.worker.raw)) == tuple(sorted(res.worker.raw))
    assert O.canonical_raw(None) is None


@pytest.mark.criteria("S10-R2.7")
def test_reference_stream_row_and_reference_mismatch_refusal():
    ref = _reference()
    row = O.reference_stream_row(ref, run_id="r1")
    assert tuple(row) == O.REFERENCE_STREAM_COLUMNS
    assert row["reference_event_stream_sha256"] == ref.reference_event_stream_sha256
    assert json.loads(row["descriptors"])["field_count"] == 4
    with pytest.raises(ValueError):
        _row(seed=SEED + 1)


# ---------------------------------------------------------------------------- writer


@pytest.mark.criteria("S10-R18.3", "S10-R18.5", "S10-R8.6", "S10-R3.3", "S10-R2.12")
def test_every_csv_and_png_gets_a_manifest_with_the_required_keys(tmp_path):
    dev, res = tmp_path / "dev", tmp_path / "res"
    ctx = dataclasses.replace(
        _context(),
        parent_config_paths=("evaluation/configs/baseline.toml",),
        parent_config_sha256=("4f2a51fc",),
        amendment_v1_sha256="a" * 64,
        code_git_commit="deadbeef",
    )
    writer = O.OutputWriter(dev / "runs" / "r1", ctx, development_root=dev, results_root=res, repo_dir=tmp_path)
    csv_path = writer.write_csv(
        "failures.csv", [{"a": 1, "b": None}], ("a", "b"), sources=["src.csv"], row_filter="all", derivation="d",
    )
    png_path = writer.write_png("figures/f.png", b"\x89PNG\r\n\x1a\n", derivation="figure")
    for path in (csv_path, png_path):
        manifest = json.loads(manifest_path_for(path).read_text(encoding="utf-8"))
        for key in O.MANIFEST_EXTRA_KEYS + ("python", "packages", "git_commit", "argv", "hardware"):
            assert key in manifest, (path.name, key)
        assert manifest["worker_model"] == "fresh_process_per_replication"
        assert manifest["evidence_label"] == "development" and manifest["amendment_v1_sha256"] == "a" * 64
        assert manifest["parent_config_sha256"] == ["4f2a51fc"]
        cid = small_cell().config_id
        assert manifest["seed_list_sha256"][cid] == seed_set_hash(small_cell().seeds)
        assert manifest["start_method"] in ("spawn", "fork", "forkserver", "")
        assert "platform" in manifest["hardware"]
    assert json.loads(manifest_path_for(csv_path).read_text())["row_filter"] == "all"
    assert O.manifest_gaps(writer.run_dir) == []
    # an evidence label outside the glossary is refused
    with pytest.raises(ValueError):
        writer.write_csv("bad.csv", [], ("a",), evidence_label="robust")


@pytest.mark.criteria("S10-R18.2", "S10-R18.4")
def test_outside_roots_traversal_overwrite_and_missing_manifest(tmp_path, monkeypatch):
    dev, res = tmp_path / "dev", tmp_path / "res"
    writer = O.OutputWriter(dev / "runs" / "r1", _context(), development_root=dev, results_root=res, repo_dir=tmp_path)
    with pytest.raises(PathGuardError):
        writer.write_csv("../../../elsewhere.csv", [], ("a",))
    outside = O.OutputWriter(tmp_path / "other", _context(), development_root=dev, results_root=res, repo_dir=tmp_path)
    with pytest.raises(PathGuardError):
        outside.write_csv("x.csv", [], ("a",))
    writer.write_csv("x.csv", [{"a": 1}], ("a",))
    with pytest.raises(PathGuardError):
        writer.write_csv("x.csv", [{"a": 2}], ("a",))
    # the CSV is renamed into place before the Manifest: a failure in between leaves the run incomplete
    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(O.OutputWriter, "_write_manifest", boom)
    with pytest.raises(OSError):
        writer.write_csv("y.csv", [{"a": 1}], ("a",))
    assert (writer.run_dir / "y.csv").is_file()
    assert O.manifest_gaps(writer.run_dir) == ["y.csv"]


@pytest.mark.criteria("S10-R18.4")
def test_solver_events_and_failures_files_keep_integers_and_columns(tmp_path):
    rolling = _result(C.METHOD_ROLLING)
    rows = O.solver_trace_rows(
        rolling.worker.solver_trace, run_id="r1", config_id=small_cell().config_id, method=C.METHOD_ROLLING, seed=SEED
    )
    rows.append(O.solver_marker_row(run_id="r1", config_id="c", method=C.METHOD_ROLLING, seed=9, reason="timeout"))
    log = FailureLog("r1", "smoke")
    log.add(experiment="S10D", config_id="c", method="m", seed=1, failure_type="timeout", description="t")
    writer = O.OutputWriter(tmp_path / "dev" / "runs" / "r1", _context(), development_root=tmp_path / "dev",
                            results_root=tmp_path / "res", repo_dir=tmp_path)
    ev = _read(writer.write_csv("solver_events.csv", rows, O.SOLVER_EVENT_COLUMNS))
    assert tuple(ev[0]) == O.SOLVER_EVENT_COLUMNS and ev[-1]["reason"] == "timeout" and ev[-1]["event_index"] == ""
    assert "." not in ev[0]["event_index"] and "." not in ev[0]["seed"]
    fl = _read(writer.write_csv("failures.csv", log.rows, FAILURE_COLUMNS))
    assert tuple(fl[0]) == FAILURE_COLUMNS and fl[0]["excluded_from_aggregates"] == "True"


# ---------------------------------------------------------------------------- run files


@pytest.mark.criteria("S10-R18.1", "S10-R19.2")
def test_run_record_states_and_roots(tmp_path):
    dev, res = tmp_path / "dev", tmp_path / "res"
    kw = dict(development_root=dev, results_root=res, repo_dir=tmp_path)
    rec = O.RunRecord(_context("r1"), **kw)
    run_dir = rec.create()
    assert run_dir == (dev / "runs" / "r1").resolve()
    assert json.loads((run_dir / "run.json").read_text())["status"] == "running"
    with pytest.raises(PathGuardError):
        O.RunRecord(_context("r1"), **kw).create()  # an existing run id is never reused
    final = O.RunRecord(_context("f1", "final"), final=True, **kw)
    assert final.create() == (res / "runs" / "f1").resolve()
    rec.writer.write_csv("a.csv", [{"a": 1}], ("a",))
    assert rec.complete(failure_rows=0) == 0
    payload = json.loads((run_dir / "run.json").read_text())
    assert payload["status"] == "complete" and payload["row_counts"] == {"a.csv": 1}
    assert payload["worker_model"] == "fresh_process_per_replication"
    with pytest.raises(O.RunStateError):
        rec.transition("incomplete", exit_code=5)  # complete is immutable
    other = O.RunRecord(_context("r2"), **kw)
    other.create()
    other.mark_incomplete(5)
    with pytest.raises(O.RunStateError):
        other.transition("complete", exit_code=0)  # an incomplete run is never completed
    with pytest.raises(O.RunStateError):
        other.transition("running")
    done = O.RunRecord(_context("r3"), **kw)
    done.create()
    assert done.complete(failure_rows=2) == C.EXIT_FAILURES == 8


@pytest.mark.criteria("S10-R19.2")
def test_progress_projection_comes_from_measured_rate(tmp_path):
    ticks = iter([0.0, 100.0, 100.0, 200.0])
    rec = O.RunRecord(
        _context("p1"), development_root=tmp_path / "dev", results_root=tmp_path / "res",
        repo_dir=tmp_path, monotonic=lambda: next(ticks),
    )
    rec.create()
    rec.write_progress(completed=0, planned=40)
    first = json.loads((rec.run_dir / "progress.json").read_text())
    assert first["projected_end_utc"] is None and first["estimated_remaining_s"] is None
    rec.write_progress(completed=10, planned=40, current={"cell": "c", "seed": 1})
    second = json.loads((rec.run_dir / "progress.json").read_text())
    assert second["elapsed_s"] == 100.0 and second["estimated_remaining_s"] == pytest.approx(300.0)
    assert second["completed_replications"] == 10 and second["planned_replications"] == 40
    assert "estimate" in second["projection_label"] and second["projected_end_utc"].endswith("Z")


# Feature: s10-robustness-v5, Property 24: Manifest completeness decides run completeness
@pytest.mark.criteria("S10-R18.4")
@settings(max_examples=100, deadline=None, derandomize=True)
@given(
    st.lists(st.tuples(st.sampled_from(["csv", "png"]), st.booleans()), min_size=1, max_size=8)
)
def test_property_run_is_complete_exactly_when_every_manifest_exists(files):
    """**Validates: Requirements 18.3, 18.4**"""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        rec = O.RunRecord(
            O.ManifestContext(run_id="pp", run_type="smoke"),
            development_root=root / "dev", results_root=root / "res", repo_dir=root,
        )
        run_dir = rec.create()
        missing = 0
        for i, (kind, has_manifest) in enumerate(files):
            path = run_dir / f"f{i}.{kind}"
            path.write_bytes(b"x")
            if has_manifest:
                manifest_path_for(path).write_text("{}", encoding="utf-8")
            else:
                missing += 1
        assert (len(O.manifest_gaps(run_dir)) == missing) and ((missing == 0) == (O.manifest_gaps(run_dir) == []))
        if missing:
            with pytest.raises(O.ManifestIncompleteError) as err:
                rec.complete()
            assert err.value.exit_code == C.EXIT_MANIFEST and len(err.value.missing) == missing
            status = json.loads((run_dir / "run.json").read_text())
            assert status["status"] == "incomplete" and status["exit_code"] == 7
        else:
            assert rec.complete() == 0
            assert json.loads((run_dir / "run.json").read_text())["status"] == "complete"
