"""Worker stop rule and launch protection (D38; Req 16.6 as amended).

A run stops when WORKER_STOP_THRESHOLD Replications in a row are excluded. It writes the
failures CSV, writes no further result files, and exits with code 10. A successful
Replication resets the count. The launch script refuses to start on battery power.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from evaluation import run_all
from evaluation import runner as R

REPO = Path(__file__).resolve().parents[2]


def _always_excluded(rc, method, seed, exact_ev, *, per_run_timeout_s, failures):
    failures.add(
        experiment=rc.experiment, config_id=rc.config_id, method=method, seed=seed,
        failure_type="error", description="synthetic worker failure",
    )
    return None


@pytest.mark.criteria("16.6")
def test_batch_stops_at_threshold_and_writes_failures(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "_execute_one", _always_excluded)
    rc = SimpleNamespace(experiment="E1", config_id="E1", methods=("B1",),
                         seeds=list(range(1000, 1100)))
    failures = R.FailureLog()
    with pytest.raises(R.WorkerFailureStop) as info:
        R._run_batch([rc], results_dir=tmp_path, failures=failures, per_run_timeout_s=1.0)
    assert info.value.count == R.WORKER_STOP_THRESHOLD
    assert failures.row_count == R.WORKER_STOP_THRESHOLD
    assert (tmp_path / "failures.csv").exists()
    assert not any(p.name.endswith("_raw.csv") for p in tmp_path.iterdir())


@pytest.mark.criteria("16.6")
def test_a_success_resets_the_count(tmp_path):
    rc = SimpleNamespace(experiment="E1", config_id="E1")
    failures = R.FailureLog()
    for _ in range(R.WORKER_STOP_THRESHOLD - 1):
        R._record_excluded(failures, tmp_path, rc, "B1", 1000)
    failures.consecutive_excluded = 0  # what _run_batch does after a successful Replication
    for _ in range(R.WORKER_STOP_THRESHOLD - 1):
        R._record_excluded(failures, tmp_path, rc, "B1", 1000)  # must not raise
    with pytest.raises(R.WorkerFailureStop):
        R._record_excluded(failures, tmp_path, rc, "B1", 1000)


@pytest.mark.criteria("16.6")
def test_run_all_exits_10_when_the_stop_rule_fires(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "_execute_one", _always_excluded)
    code = run_all.main(["--only", "E1"], run_gates=False, results_dir=tmp_path)
    assert code == 10
    assert (tmp_path / "failures.csv").exists()
    assert not any(p.name.endswith("_raw.csv") for p in tmp_path.iterdir())


@pytest.mark.criteria("16.6")
def test_launch_script_refuses_on_battery(tmp_path):
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_pmset = fake_bin / "pmset"
    fake_pmset.write_text("#!/bin/bash\necho \"Now drawing from 'Battery Power'\"\n")
    fake_pmset.chmod(0o755)
    env = dict(os.environ, PATH=f"{fake_bin}:{os.environ['PATH']}")
    proc = subprocess.run(
        ["bash", str(REPO / "evaluation" / "launch_full_run.sh"), str(tmp_path / "run.log"), "E1"],
        capture_output=True, text=True, env=env, timeout=60,
    )
    assert proc.returncode == 11, proc.stderr
    assert "not on AC power" in proc.stderr
    assert not (tmp_path / "run.log").exists()
