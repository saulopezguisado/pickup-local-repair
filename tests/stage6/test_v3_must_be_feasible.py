"""V3.12 pre-run fix (finding D8, design check V3.8): the violation gate covers the recovery variants.

``evaluation/runner.py`` lists the Methods whose Evaluator result must have zero
Constraint_Violations in ``_MUST_BE_FEASIBLE`` (Req 19.4). The three cancellation
recovery variants Proposed-NER, Proposed-GR and Proposed-BLR (V3.A17) were missing
from that set. Req 11.7 requires zero violations for every dynamic Proposed
variant, so they are now in the set (CTO decision, 2026-11-16).

These tests check the membership of the three ids. They also drive the real gate
function ``_check_feasibility_or_abort`` with a synthetic violation, so the
``_abort`` path (failures row, failures.csv flush, ``ConstraintViolationAbort``) runs
for each id. The Simulator is not run; only the gate is exercised.
"""
from __future__ import annotations

import pytest

from evaluation import runner
from evaluation.runner import ConstraintViolationAbort, FailureLog, _ReplResult

#: The cancellation recovery variants added to the gate by finding D8.
RECOVERY_VARIANTS: tuple[str, ...] = ("Proposed-NER", "Proposed-GR", "Proposed-BLR")


def _repl(violations: dict[str, int]) -> _ReplResult:
    """A dynamic-style replication result carrying the given Constraint_Violation counts."""
    return _ReplResult(metrics={}, info={}, violations=violations)


@pytest.mark.criteria("11.7", "19.4")
@pytest.mark.parametrize("method_id", RECOVERY_VARIANTS)
def test_recovery_variant_is_in_must_be_feasible(method_id):
    """Each of Proposed-NER, Proposed-GR and Proposed-BLR is in the must-be-feasible set."""
    assert method_id in runner._MUST_BE_FEASIBLE


@pytest.mark.criteria("11.7", "19.4")
@pytest.mark.parametrize("method_id", RECOVERY_VARIANTS)
def test_violation_in_recovery_variant_aborts_the_gate(method_id, tmp_path):
    """A violation for a recovery variant makes the gate raise ConstraintViolationAbort.

    The abort path writes one ``constraint_violation`` failures row and flushes
    ``failures.csv`` to the results directory before raising.
    """
    failures = FailureLog()
    violations = {"ineligible": 0, "over_capacity": 1, "overlap": 0, "duplicate": 0}

    with pytest.raises(ConstraintViolationAbort) as excinfo:
        runner._check_feasibility_or_abort(
            _repl(violations),
            experiment="E3",
            config_id="E3_test",
            method=method_id,
            seed=1000,
            failures=failures,
            results_dir=tmp_path,
        )

    assert excinfo.value.method == method_id
    assert excinfo.value.seed == 1000
    assert failures.row_count == 1
    assert (tmp_path / "failures.csv").is_file()


@pytest.mark.criteria("11.7", "19.4")
@pytest.mark.parametrize("method_id", RECOVERY_VARIANTS)
def test_zero_violations_in_recovery_variant_does_not_abort(method_id, tmp_path):
    """A recovery variant with zero violations passes the gate and writes no failures row."""
    failures = FailureLog()
    zero = {"ineligible": 0, "over_capacity": 0, "overlap": 0, "duplicate": 0}

    runner._check_feasibility_or_abort(
        _repl(zero),
        experiment="E3",
        config_id="E3_test",
        method=method_id,
        seed=1000,
        failures=failures,
        results_dir=tmp_path,
    )

    assert failures.row_count == 0
