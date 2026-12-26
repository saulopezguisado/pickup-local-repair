"""S10 test gate (design P4; R1.11, R1.12).

Runs the Existing_Test_Suite and the S10_Test_Suite through ``pytest.main`` with
``HYPOTHESIS_PROFILE=solver``, ``-p no:cacheprovider`` and ``-W error``. Zero failed,
errored and skipped tests, or the gate fails (exit 3). There is no option that skips
it. ``python -m evaluation.s10.guards.test_gate`` runs the gate alone, writes no file
of its own and takes no arguments.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from evaluation.s9.test_gates import _GateRecorder
from evaluation.s10 import constants as C

__all__ = ["GATE_TESTS", "GateFailure", "GateResult", "run_gate", "require_gate", "main"]

GATE_TESTS: tuple[str, ...] = (
    "tests/stage0",
    "tests/stage1",
    "tests/stage2",
    "tests/stage3",
    "tests/stage4",
    "tests/stage5",
    "tests/stage6",
    "tests/realgeo",
    "tests/s9",
    "tests/s10",
)


class GateFailure(RuntimeError):
    """The start-up test gate did not report zero failed, errored and skipped tests."""


@dataclass
class GateResult:
    exit_code: int
    failed: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()
    skipped: tuple[str, ...] = ()
    message: str = ""

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not (self.failed or self.errors or self.skipped)


def run_gate(
    *,
    tests_root: str | Path = C.REPO_ROOT,
    tests: Sequence[str] = GATE_TESTS,
    pytest_main: Callable[..., Any] | None = None,
) -> GateResult:
    """Run the gate. ``tests_root`` and ``pytest_main`` exist for fixtures only."""
    root = Path(tests_root)
    missing = [t for t in tests if not (root / t).exists()]
    if missing:
        return GateResult(C.EXIT_TEST_GATE, message="gate suite(s) missing: " + ", ".join(missing))
    main_fn = pytest_main if pytest_main is not None else pytest.main
    recorder = _GateRecorder()
    args = ["-p", "no:cacheprovider", "-W", "error", *[str(root / t) for t in tests]]
    previous = os.environ.get("HYPOTHESIS_PROFILE")
    os.environ["HYPOTHESIS_PROFILE"] = "solver"
    try:
        code = int(main_fn(args, plugins=[recorder]))
    except Exception as exc:  # a crash of the runner is a gate failure
        return GateResult(C.EXIT_TEST_GATE, message=f"pytest.main raised {type(exc).__name__}: {exc}")
    finally:
        if previous is None:
            os.environ.pop("HYPOTHESIS_PROFILE", None)
        else:
            os.environ["HYPOTHESIS_PROFILE"] = previous
    failed = tuple(dict.fromkeys(recorder.failed))
    errors = tuple(dict.fromkeys(recorder.errors))
    skipped = tuple(dict.fromkeys(recorder.skipped))
    if code != 0 or failed or errors or skipped:
        parts = [f"pytest exit code {code}"]
        for label, items in (("failed", failed), ("errors", errors), ("skipped", skipped)):
            if items:
                parts.append(f"{label}: " + ", ".join(items))
        return GateResult(
            C.EXIT_TEST_GATE if code == 0 else code, failed, errors, skipped, "; ".join(parts)
        )
    return GateResult(0)


def require_gate(**kwargs: Any) -> GateResult:
    result = run_gate(**kwargs)
    if not result.ok:
        raise GateFailure(f"test gate failed: {result.message}")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    """No flag exists: any argument is a usage error."""
    parser = argparse.ArgumentParser(description="S10 test gate (runs every suite, no options)")
    parser.parse_args(list(sys.argv[1:] if argv is None else argv))
    result = run_gate()
    if not result.ok:
        print(result.message)
        return C.EXIT_TEST_GATE
    print("test gate passed: zero failed, errored and skipped tests")
    return C.EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
