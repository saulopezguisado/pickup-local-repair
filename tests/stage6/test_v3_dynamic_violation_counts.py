"""Dynamic raw rows carry the four Constraint_Violation counts (V3 fix).

The static worker writes ``violations_<key>`` into its metric mapping, and the row
writer copies them to ``viol_<key>``. The dynamic worker now writes the same four
names, so a dynamic raw row carries ``viol_ineligible``, ``viol_over_capacity``,
``viol_overlap`` and ``viol_duplicate`` instead of blanks.

* (a) The dynamic worker's metric mapping has the four keys (one E3 seed at p = 0.10).
* (b) The row writer used for dynamic rows writes the value it finds.
* (c) E3 seeds 1000 to 1002 through the normal smoke path give non-blank zero counts
  on every dynamic raw row. The run writes to a scratch folder under ``/tmp``, never
  under ``evaluation/results``.
"""

from __future__ import annotations

import csv
import tempfile
from pathlib import Path

import pytest

from evaluation import runner as rn
from evaluation import smoke_run

_REPO_ROOT = Path(__file__).resolve().parents[2]
_E3 = _REPO_ROOT / "evaluation" / "configs" / "e3_cancellation.toml"

_SCRATCH_PARENT = Path("/tmp")
_CANCEL_P = 0.10
_SEED = 1000
_N_SEEDS = 3  # seeds 1000, 1001, 1002: seed0 is 1000 in baseline.toml
# E3 sweeps six cancellation probabilities over eight methods (e3_cancellation.toml).
_E3_ROWS = 6 * 8 * _N_SEEDS

_VIOL_COLS = tuple(f"viol_{key}" for key in rn._VIOLATION_KEYS)


def _e3_run_config_at(p: float) -> rn.RunConfig:
    """The one E3 RunConfig whose sweep value is ``p``, resolved as run_experiment does."""
    ec = rn.load_config(_E3)
    matches = [
        rc
        for rc in rn._resolve_run_configs(ec)
        if rc.sim_params is not None and rc.sim_params.cancel_prob == p
    ]
    assert len(matches) == 1, [rc.config_id for rc in matches]
    return matches[0]


def _read_raw(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


@pytest.mark.criteria("11.7", "16.1")
def test_dynamic_metric_mapping_has_the_four_violation_keys():
    """The dynamic worker reports violations_<key> for each Constraint_Violation count.

    ``dynamic_metrics`` has no separate builder for this mapping, so the check runs
    ``_run_dynamic_replication`` on one E3 seed at p = 0.10. Each count is defined,
    and it equals the Evaluator count the feasibility gate reads.
    """
    rc = _e3_run_config_at(_CANCEL_P)
    repl = rn._run_dynamic_replication(rc.scenario, rc.config, _SEED, "Proposed", rc.sim_params)
    assert repl.error is None

    for key in rn._VIOLATION_KEYS:
        name = f"violations_{key}"
        assert name in repl.metrics, name
        value, undefined = repl.metrics[name]
        assert undefined is False, name
        assert value == float(repl.violations[key]), name


@pytest.mark.criteria("16.1")
def test_row_writer_writes_the_dynamic_violation_count_it_finds():
    """A dynamic-style result with violations_overlap = 2.0 fills viol_overlap = 2.

    The row goes through ``_blank_row`` and ``_fill_row``, the pair ``_run_batch``
    uses for every raw row. Keys absent from the metric mapping stay blank.
    """
    repl = rn._ReplResult(metrics={"violations_overlap": (2.0, False)}, info={}, violations={})
    row = rn._fill_row(rn._blank_row("E3", "E3_cancel_prob=0.1", "Proposed", _SEED), repl)

    assert row["viol_overlap"] == 2
    assert row["viol_ineligible"] == ""
    assert row["viol_over_capacity"] == ""
    assert row["viol_duplicate"] == ""


@pytest.mark.criteria("11.7", "16.1", "19.4")
def test_e3_three_seeds_dynamic_rows_have_zero_violation_counts():
    """Every dynamic E3 row over seeds 1000 to 1002 carries four zero violation counts.

    The run uses the normal smoke path (``run_experiment`` on a temporary config copy
    with three seeds). The output goes to a temporary folder under ``/tmp``.
    """
    with tempfile.TemporaryDirectory(prefix="pitchup_viol_counts_", dir=_SCRATCH_PARENT) as scratch:
        scratch_root = Path(scratch)
        out = scratch_root / "e3_three_seeds"
        code = smoke_run.main(
            [str(_E3), "--out", str(out), "--seeds", str(_N_SEEDS)],
            smoke_root=scratch_root,
            temp_parent=scratch_root,
        )
        assert code == smoke_run.EXIT_OK
        rows = _read_raw(out / "e3_raw.csv")

    assert len(rows) == _E3_ROWS
    assert {int(row["seed"]) for row in rows} == {1000, 1001, 1002}
    for row in rows:
        where = (row["config_id"], row["method"], row["seed"])
        for col in _VIOL_COLS:
            assert row[col] != "", (where, col)
            assert int(row[col]) == 0, (where, col)
