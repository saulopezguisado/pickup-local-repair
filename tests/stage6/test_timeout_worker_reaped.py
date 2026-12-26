"""Timed-out replication workers must be killed, not leaked (Req 14.6).

Regression test for the orphan-accumulation bug that wedged the scalability
study. ``runner._execute_one`` runs each Replication in a fresh
``ProcessPoolExecutor(max_workers=1)`` with a per-run timeout. A CP-SAT solve
that overruns the limit has already *started*, so ``cancel_futures`` cannot stop
it; on macOS ``spawn`` the worker would be orphaned and keep burning CPU. The
fix kills the pool's worker process(es) on timeout. This test drives a worker
that sleeps well past a tiny timeout and asserts:

1. ``_execute_one`` returns ``None`` (the Replication is excluded), and
2. a single ``timeout`` failures row is recorded, and
3. the worker process that was spawned is dead after the call (reaped, not
   leaked).

The patched worker is a module-level function so the spawned worker can import
it (spawn pickles by qualified name). The worker ``Process`` objects are
captured *during* the call (the pool clears ``_processes`` on shutdown), then
checked for liveness afterwards.
"""

from __future__ import annotations

import concurrent.futures as _cf
import time

import pytest

from evaluation import runner as runner_mod
from evaluation.runner import FailureLog, RunConfig


def _sleep_forever(*_args, **_kwargs):  # pragma: no cover - runs in a worker
    """Stand-in worker that always overruns any small per-run timeout."""
    time.sleep(3600)


def _dummy_rc() -> RunConfig:
    # _execute_one only reads these fields; the patched worker ignores scenario
    # / config entirely, so None placeholders are fine for a static (non-sim) rc.
    return RunConfig(
        experiment="timeout_test",
        config_id="timeout_test_1x1",
        scenario=None,  # type: ignore[arg-type]
        config=None,  # type: ignore[arg-type]
        methods=("B5",),
        seeds=(0,),
        simulate=False,
        sim_params=None,
        exact_method=None,
        weighted_variant=False,
    )


@pytest.mark.criteria("14.6")
def test_timed_out_worker_is_killed_not_leaked(monkeypatch):
    monkeypatch.setattr(runner_mod, "_run_static_replication", _sleep_forever)

    failures = FailureLog()
    rc = _dummy_rc()

    # Capture the worker Process objects while the pool is alive (it clears
    # _processes on shutdown), so we can prove they are dead afterwards.
    captured_workers: list = []
    real_pool_cls = _cf.ProcessPoolExecutor

    class _RecordingPool(real_pool_cls):  # type: ignore[misc, valid-type]
        def submit(self, *a, **k):
            fut = super().submit(*a, **k)
            # After submit, the worker has been (or is being) spawned.
            captured_workers.extend(getattr(self, "_processes", {}).values())
            return fut

    monkeypatch.setattr(
        runner_mod.concurrent.futures, "ProcessPoolExecutor", _RecordingPool
    )

    result = runner_mod._execute_one(
        rc, "B5", 0, None, per_run_timeout_s=0.5, failures=failures
    )

    # 1. Replication excluded.
    assert result is None

    # 2. Exactly one timeout failures row.
    assert failures.row_count == 1
    row = failures._rows[0]
    assert row["failure_type"] == "timeout"
    assert row["method"] == "B5"

    # 3. The spawned worker is dead (reaped by the fix), not left alive.
    assert captured_workers, "expected a worker process to be spawned"
    deadline = time.time() + 5.0
    leaked = list(captured_workers)
    while time.time() < deadline:
        leaked = [p for p in captured_workers if p.is_alive()]
        if not leaked:
            break
        time.sleep(0.1)
    assert not leaked, f"{len(leaked)} worker process(es) leaked after timeout"
