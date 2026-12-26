"""Stage 6 end-to-end integration test for ``evaluation/run_all.py`` (task 25.5).

``evaluation/run_all.py`` (task 25.4) is the single command that reproduces every
number in the paper. It wires the Stage 6 pipeline together behind a fixed,
non-bypassable startup sequence: version gate -> Stage 0-5 test gate -> ``--only``
validation -> runner -> stats -> figures -> results index -> completeness check,
with a carefully defined exit code (Req 13.9, 16.8).

This file exercises that pipeline *as a whole* against a temp Results_Directory
and the TINY 3-seed test config tree in ``tests/stage6/configs/`` (``baseline.toml``,
``e1_baseline_comparison.toml``, ``stats.toml``). These are hand/integration tests
(no Hypothesis): each asserts a concrete, hand-reasoned property of a real run.

The key testability seam is ``main(..., run_gates=False, results_dir=<tmp>,
configs_dir=<tiny tree>, stats_config_path=<tiny stats>, per_run_timeout_s=<generous>)``.
``run_gates=False`` is the Python seam task 25.4 built so the integration test does
**not** trigger the full Stage 0-5 ``pytest`` gate (which, run from inside a Stage 6
test, would recurse). It still exercises validation-before-write and the full
runner -> stats -> figures -> index -> completeness path cheaply. ``run_gates`` is not a
user-facing CLI flag -- there is no command-line bypass for the gates (Req 18.7, 19.3).

What is covered (one group per concern), each tagged ``@pytest.mark.criteria(...)``:

* **File layout + Manifests (16.1, 16.2).** A clean tiny ``--only E1`` run writes
  the expected result files; the raw CSV carries exactly the :data:`RAW_COLUMNS`
  schema including the ``<metric>_undefined`` flags; every CSV/PNG result has a
  matching ``.manifest.json`` (via :func:`manifest_path_for`).
* **Results index + completeness (16.4, 16.8).** ``index.json`` is written and the
  completeness check passes.
* **Failures CSV present (16.6).** A ``failures.csv`` (+ Manifest) is always written.
* **Exit code (13.9).** A clean tiny run exits ``0``.
* **Unknown ``--only`` item (13.10, 13.13).** An unknown item exits ``4`` and writes
  NOTHING to the Results_Directory (validation happens before any write).
* **Injected violation aborts (19.4).** A must-be-feasible Method forced to report a
  Constraint_Violation makes the run exit ``5``, write a ``constraint_violation``
  failures row carrying the four violation counts, and abort (no later files).
* **Determinism (16.5).** Two runs into two temp dirs produce identical raw CSV rows
  except the ``runtime_s`` and ``wallclock_utc`` columns.

macOS spawn note
----------------
The runner executes each Replication inside a ``ProcessPoolExecutor`` whose workers
are *spawned* on macOS, so an in-process monkeypatch of the per-Replication worker
functions (``_run_static_replication`` / ``_run_dynamic_replication``) would NOT
propagate to the spawned workers. The injected-violation test therefore patches
``runner._execute_one`` instead: that function runs in the **main** process (it is
what submits to and reads back from the pool), so the patch is seen, and the real
must-be-feasible abort path (``_check_feasibility_or_abort`` -> ``_abort`` ->
``ConstraintViolationAbort`` -> ``run_all`` exit 5) is exercised end to end without
weakening the feasibility check itself.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from evaluation import run_all
from evaluation import runner as runner_mod
from evaluation.manifest import MANIFEST_SUFFIX, manifest_path_for
from evaluation.runner import RAW_COLUMNS

# ---------------------------------------------------------------------------
# Shared config: the tiny 3-seed test tree and a generous per-run timeout.
# ---------------------------------------------------------------------------
_CONFIGS_DIR = Path(__file__).parent / "configs"
_STATS_CONFIG = _CONFIGS_DIR / "stats.toml"
# Generous relative to the tiny instances (12 players / 2 games, 4x1 small) so a
# slow CI machine never spuriously times a Replication out; the real run uses the
# production default. The whole --only E1 run finishes in well under this.
_PER_RUN_TIMEOUT_S = 120.0


def _run_e1(results_dir: Path) -> int:
    """Run ``--only E1`` against ``results_dir`` with the tiny tree, gates off."""
    return run_all.main(
        ["--only", "E1"],
        run_gates=False,
        results_dir=results_dir,
        configs_dir=_CONFIGS_DIR,
        stats_config_path=_STATS_CONFIG,
        per_run_timeout_s=_PER_RUN_TIMEOUT_S,
    )


def _result_files(results_dir: Path) -> list[Path]:
    """Every CSV/PNG result file in ``results_dir`` (excludes Manifest sidecars)."""
    return [
        p
        for p in sorted(results_dir.iterdir())
        if p.is_file()
        and not p.name.endswith(MANIFEST_SUFFIX)
        and p.suffix.lower() in (".csv", ".png")
    ]


@pytest.fixture(scope="module")
def clean_run(tmp_path_factory) -> tuple[Path, int]:
    """Run a single clean ``--only E1`` tiny run once; share it across tests.

    The runner stage is the only slow part, so the layout / Manifest / index /
    failures / exit-code assertions all read the *same* completed run rather than
    re-running it per test. Returns ``(results_dir, exit_code)``.
    """
    results_dir = tmp_path_factory.mktemp("e1_clean_results")
    exit_code = _run_e1(results_dir)
    return results_dir, exit_code


# ===========================================================================
# File layout + Manifests (Req 16.1, 16.2)
# ===========================================================================
@pytest.mark.criteria("16.1", "16.2")
def test_file_layout_and_manifests(clean_run):
    """The tiny E1 run writes the expected files, each with a matching Manifest.

    The ``--only E1`` tiny config produces E1's raw/agg/stats CSVs, the shared
    ``failures.csv`` (Req 16.6), and the ``index.json`` map. Every CSV/PNG result
    file has a sibling ``.manifest.json`` resolved by :func:`manifest_path_for`
    (Req 16.2): a result file without a Manifest is treated as incomplete.
    """
    results_dir, _exit = clean_run
    names = {p.name for p in results_dir.iterdir() if p.is_file()}

    # The result files this subset must produce (Req 16.1, 16.6).
    for expected in ("e1_raw.csv", "e1_agg.csv", "e1_stats.csv", "failures.csv"):
        assert expected in names, f"expected result file {expected!r} not written"
    assert "index.json" in names  # Req 16.4

    # Every CSV/PNG result has a matching Manifest (Req 16.2).
    missing = [
        p.name for p in _result_files(results_dir) if not manifest_path_for(p).exists()
    ]
    assert missing == [], f"result files missing a Manifest: {missing}"


@pytest.mark.criteria("16.1")
def test_raw_csv_schema_includes_undefined_flags(clean_run):
    """The raw CSV carries exactly :data:`RAW_COLUMNS`, incl. ``<metric>_undefined``.

    Req 16.1: each raw-results row carries every metric column plus its boolean
    ``<name>_undefined`` flag (NaN value + flag True when the metric is undefined).
    The runner's :data:`RAW_COLUMNS` schema is the single source of truth, so the
    written CSV's columns must equal it, in order.
    """
    results_dir, _exit = clean_run
    df = pd.read_csv(results_dir / "e1_raw.csv")

    assert list(df.columns) == list(RAW_COLUMNS)

    # Spot-check that the undefined-flag columns are present and boolean-typed.
    flag_cols = [c for c in df.columns if c.endswith("_undefined")]
    assert flag_cols, "no <metric>_undefined flag columns in the raw CSV"
    for col in flag_cols:
        values = set(df[col].dropna().astype(str).str.lower().unique())
        assert values <= {"true", "false"}, f"flag column {col} is not boolean: {values}"

    # The tiny run is 5 methods x 3 seeds on the baseline + 6 methods x 3 seeds on
    # the 4x1 small instance (B1-B4, Proposed, B5) = 15 + 18 = 33 rows.
    assert len(df) == 33


# ===========================================================================
# Results index + completeness check (Req 16.4, 16.8)
# ===========================================================================
@pytest.mark.criteria("16.4", "16.8")
def test_index_written_and_completeness_passes(clean_run):
    """``index.json`` exists and the completeness check reports ``ok`` (Req 16.4, 16.8).

    The completeness check verifies both Req 16.8 invariants over the real run:
    every CSV/PNG has a Manifest, and every path named in ``index.json`` exists.
    """
    from evaluation import index as index_mod

    results_dir, _exit = clean_run
    assert (results_dir / "index.json").is_file()

    completeness = index_mod.completeness_check(results_dir)
    assert completeness.ok, completeness.report()
    assert completeness.missing_manifests == []
    assert completeness.missing_indexed == []

    # The E1 CSVs are indexed under section 5.1 (Baseline comparison).
    import json

    parsed = json.loads((results_dir / "index.json").read_text(encoding="utf-8"))
    section_51_csvs = parsed["5.1"]["csv"]
    assert "e1_raw.csv" in section_51_csvs


# ===========================================================================
# Failures CSV present (Req 16.6)
# ===========================================================================
@pytest.mark.criteria("16.6")
def test_failures_csv_present_and_empty_on_clean_run(clean_run):
    """A ``failures.csv`` (+ Manifest) is always written; clean run adds no rows.

    Req 16.6: one failures CSV covers the whole run. A clean run writes a
    header-only failures file (zero rows) with its Manifest, and the exit code
    stays 0 because no failure rows were added (Req 13.9).
    """
    results_dir, _exit = clean_run
    failures_path = results_dir / "failures.csv"
    assert failures_path.is_file()
    assert manifest_path_for(failures_path).exists()

    df = pd.read_csv(failures_path)
    assert list(df.columns) == list(runner_mod.FAILURE_COLUMNS)
    assert len(df) == 0  # clean run -> no failure rows


# ===========================================================================
# Exit code (Req 13.9)
# ===========================================================================
@pytest.mark.criteria("13.9")
def test_clean_run_exits_zero(clean_run):
    """A clean tiny run exits ``0`` (Req 13.9).

    Exit 0 requires: version gate passed (skipped here via ``run_gates=False``),
    test gate passed (ditto), ``--only`` validated, completeness ``ok``, and the
    failures CSV gained no rows -- all true for the clean tiny E1 run.
    """
    _results_dir, exit_code = clean_run
    assert exit_code == 0


# ===========================================================================
# Unknown --only item: exit non-zero and write NOTHING (Req 13.10, 13.13)
# ===========================================================================
@pytest.mark.criteria("13.10", "13.13")
def test_unknown_only_item_exits_four_and_writes_nothing(tmp_path):
    """An unknown ``--only`` item exits ``4`` and writes nothing (Req 13.10, 13.13).

    ``--only`` is validated against :data:`run_all.KNOWN_ITEMS` *before any write*;
    an unknown item exits with the dedicated code 4 and leaves the
    Results_Directory empty (no result files, no Manifests, no index.json).
    """
    results_dir = tmp_path / "unknown_results"
    results_dir.mkdir()

    exit_code = run_all.main(
        ["--only", "NONEXISTENT"],
        run_gates=False,
        results_dir=results_dir,
        configs_dir=_CONFIGS_DIR,
        stats_config_path=_STATS_CONFIG,
        per_run_timeout_s=_PER_RUN_TIMEOUT_S,
    )

    assert exit_code == 4
    # NOTHING was written: the directory is empty.
    assert list(results_dir.iterdir()) == []


# ===========================================================================
# Injected violation aborts (Req 19.4)
# ===========================================================================
@pytest.mark.criteria("19.4")
def test_injected_violation_aborts_with_failures_row(tmp_path, monkeypatch):
    """A forced Constraint_Violation in a must-be-feasible Method aborts (Req 19.4).

    B1 must be violation-free (Req 8.5), so a non-zero Constraint_Violation from it
    is a hard abort: the run writes a ``constraint_violation`` failures row carrying
    the four violation counts, flushes the failures CSV so the row survives, and
    exits non-zero (code 5). The injection patches ``runner._execute_one`` -- which
    runs in the *main* process, so it survives the macOS spawn boundary -- to stamp
    the violation onto B1's otherwise-real worker result; the feasibility check
    itself is untouched (the test does not weaken it).
    """
    results_dir = tmp_path / "violation_results"
    results_dir.mkdir()

    injected = {"ineligible": 2, "over_capacity": 0, "overlap": 1, "duplicate": 0}
    original_execute_one = runner_mod._execute_one

    def _execute_one_with_violation(rc, method, seed, exact_ev, *, per_run_timeout_s, failures):
        repl = original_execute_one(
            rc, method, seed, exact_ev,
            per_run_timeout_s=per_run_timeout_s, failures=failures,
        )
        if repl is None:
            return repl
        # Force a violation only for the first B1 Replication so the abort fires
        # deterministically at the very start of the run (B1 is the first method).
        if method == "B1":
            repl.violations = dict(injected)
        return repl

    monkeypatch.setattr(runner_mod, "_execute_one", _execute_one_with_violation)

    exit_code = run_all.main(
        ["--only", "E1"],
        run_gates=False,
        results_dir=results_dir,
        configs_dir=_CONFIGS_DIR,
        stats_config_path=_STATS_CONFIG,
        per_run_timeout_s=_PER_RUN_TIMEOUT_S,
    )

    # Exit 5: the dedicated ConstraintViolationAbort exit code (Req 19.4).
    assert exit_code == 5

    # The constraint_violation failures row was written with the four counts.
    failures_path = results_dir / "failures.csv"
    assert failures_path.is_file()
    assert manifest_path_for(failures_path).exists()
    df = pd.read_csv(failures_path)
    assert len(df) == 1
    row = df.iloc[0]
    assert row["failure_type"] == "constraint_violation"
    assert row["method"] == "B1"
    assert int(row["viol_ineligible"]) == injected["ineligible"]
    assert int(row["viol_over_capacity"]) == injected["over_capacity"]
    assert int(row["viol_overlap"]) == injected["overlap"]
    assert int(row["viol_duplicate"]) == injected["duplicate"]

    # The run aborted before writing any raw/agg/stats CSV or the index: the only
    # result file on disk is the failures CSV (plus its Manifest).
    result_files = {p.name for p in _result_files(results_dir)}
    assert result_files == {"failures.csv"}
    assert not (results_dir / "index.json").exists()


# ===========================================================================
# Determinism (Req 16.5)
# ===========================================================================
# Columns that legitimately differ between two runs on the same machine: the
# measured wall-clock runtime of each Replication, the mean handler wall-clock
# time per event (v3, Req 20.2), and the UTC timestamp stamped when the row is
# written. Everything else must be byte-for-byte identical.
_NONDETERMINISTIC_COLUMNS = ["runtime_s", "wallclock_utc", "graph_build_s", "runtime_total_s", "peak_rss_mb", "handler_wall_s_mean"]


@pytest.mark.criteria("16.5")
def test_two_runs_identical_except_runtime_and_timestamp(clean_run, tmp_path):
    """Two runs give identical raw CSV rows except runtime/timestamp (Req 16.5).

    Every random draw is seeded from the Replication seed and CP-SAT runs
    reproducibly, so two independent runs of the same tiny config into two
    different Results_Directories produce the same raw-results rows -- in the same
    order -- apart from the measured ``runtime_s`` and the ``wallclock_utc`` stamp.
    The first run is the shared ``clean_run``; this test performs a second run and
    compares after dropping the two non-deterministic columns.
    """
    first_results_dir, first_exit = clean_run
    assert first_exit == 0

    second_results_dir = tmp_path / "e1_second_results"
    second_results_dir.mkdir()
    assert _run_e1(second_results_dir) == 0

    first = pd.read_csv(first_results_dir / "e1_raw.csv")
    second = pd.read_csv(second_results_dir / "e1_raw.csv")

    first_stable = first.drop(columns=_NONDETERMINISTIC_COLUMNS)
    second_stable = second.drop(columns=_NONDETERMINISTIC_COLUMNS)

    # Identical rows, in identical order, after dropping the two expected-to-vary
    # columns (Req 16.5 reproducibility).
    pd.testing.assert_frame_equal(first_stable, second_stable)

    # Sanity: the dropped columns really are present (so the comparison is
    # meaningful) and the runs are otherwise non-empty.
    assert "runtime_s" in first.columns and "wallclock_utc" in first.columns
    assert len(first) == len(second) == 33
