"""Stage-specific S9 test gates (R13.1, design "Startup gate").

The gate is selected from ``run_type``/config, never from a user bypass flag.
Every stage runs the full existing v3 suite plus the S9 files applicable to
that stage through :func:`pytest.main` with the ``solver`` Hypothesis profile,
``-p no:cacheprovider``, and ``-W error``.  A missing test file, collection
error, failure, error, or skip fails the gate before any result is written.

There is no ``--skip-tests``, ``--force``, or equivalent parameter.  The S9
runner calls :func:`run_startup_gate` and refuses to create a run directory
when it raises.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import pytest

from evaluation.s9 import paths as s9_paths
from evaluation.s9.config import S9Config, load_s9_config
from evaluation.s9.runner import EXIT_TEST_GATE, TestGateError

__all__ = [
    "V3_TEST_SUITE",
    "V3_SUITE",
    "V3_TESTS",
    "S9_CORE_TESTS",
    "S9_CORE_TEST_FILES",
    "S9_CANDIDATE_TESTS",
    "S9_CANDIDATE_TEST_FILES",
    "S9_ADAPTER_TESTS",
    "S9_RECOVERY_TESTS",
    "GateSelection",
    "GateResult",
    "select_tests",
    "select_test_files",
    "select_gate",
    "run_test_gate",
    "run_gate",
    "run_startup_gate",
    "main",
]


#: The full existing v3 suite.  tests/reference holds helpers, not tests.
V3_TEST_SUITE: tuple[str, ...] = (
    "tests/stage0",
    "tests/stage1",
    "tests/stage2",
    "tests/stage3",
    "tests/stage4",
    "tests/stage5",
    "tests/stage6",
    "tests/realgeo",
)
V3_SUITE = V3_TEST_SUITE
V3_TESTS = V3_TEST_SUITE

#: Core S9 tests collected by every stage, in the design's order.
S9_CORE_TESTS: tuple[str, ...] = (
    "tests/s9/test_sources.py",
    "tests/s9/test_diagnostics.py",
    "tests/s9/test_registry_s9.py",
    "tests/s9/test_amendment_seed_paths.py",
    "tests/s9/test_frozen_and_freeze.py",
    "tests/s9/test_run_outputs.py",
    "tests/s9/test_method_policy.py",
    "tests/s9/test_analysis_families.py",
    "tests/s9/test_exact_analysis.py",
    "tests/s9/test_schemas_manifests.py",
)

S9_CANDIDATE_TESTS: tuple[str, ...] = ("tests/s9/test_candidate.py",)
S9_ADAPTER_TESTS: tuple[str, ...] = (
    "tests/s9/test_simulator_adapter.py",
)
S9_RECOVERY_TESTS: tuple[str, ...] = (
    "tests/s9/test_simulator_adapter.py",
    "tests/s9/test_replay_frozen.py",
    "tests/s9/test_recovery_analysis.py",
    "tests/s9/test_recovery_competitors.py",
)
S9_CORE_TEST_FILES: tuple[str, ...] = tuple(
    Path(path).name for path in S9_CORE_TESTS
)
S9_CANDIDATE_TEST_FILES: tuple[str, ...] = tuple(
    Path(path).name for path in S9_CANDIDATE_TESTS
)


@dataclass(frozen=True)
class GateSelection:
    """The exact test files selected for one run stage."""

    stage: str
    tests: tuple[str, ...]
    selection_path: str = ""
    run_type: str = ""

    @property
    def test_files(self) -> tuple[str, ...]:
        return self.tests

    def __iter__(self):
        return iter(self.tests)

    def __len__(self) -> int:
        return len(self.tests)


@dataclass
class GateResult:
    """Outcome of one pytest gate invocation."""

    exit_code: int
    tests: tuple[str, ...]
    stage: str
    failed: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()
    skipped: tuple[str, ...] = ()
    message: str = ""
    pytest_args: tuple[str, ...] = ()
    selection_path: str = ""

    @property
    def ok(self) -> bool:
        return bool(
            self.exit_code == 0
            and not self.failed
            and not self.errors
            and not self.skipped
        )

    @property
    def passed(self) -> bool:
        return self.ok

    @property
    def failing_test_ids(self) -> tuple[str, ...]:
        return tuple(
            dict.fromkeys(self.failed + self.errors + self.skipped)
        )

    def __bool__(self) -> bool:
        return self.ok

    def __int__(self) -> int:
        return int(self.exit_code)


class _GateRecorder:
    """Pytest plugin recording failures/errors/skips by test id."""

    def __init__(self) -> None:
        self.failed: list[str] = []
        self.errors: list[str] = []
        self.skipped: list[str] = []

    def pytest_runtest_logreport(self, report: Any) -> None:
        nodeid = str(getattr(report, "nodeid", ""))
        when = str(getattr(report, "when", ""))
        if getattr(report, "skipped", False):
            self.skipped.append(nodeid)
        if getattr(report, "failed", False):
            if when == "call":
                self.failed.append(nodeid)
            else:
                self.errors.append(nodeid)


def _config_ids(config: S9Config | Mapping[str, Any] | str | Path | None) -> tuple[str, ...]:
    if config is None:
        return ()
    if isinstance(config, S9Config):
        return tuple(config.config_ids)
    if isinstance(config, Mapping):
        ids = config.get("config_ids")
        if ids is None and config.get("config_id") is not None:
            ids = (config.get("config_id"),)
        if isinstance(ids, str):
            return (ids,)
        if isinstance(ids, Sequence):
            return tuple(str(item) for item in ids)
        return ()
    path = Path(config)
    try:
        return tuple(
            load_s9_config(path, enforce_method_roles=False).config_ids
        )
    except Exception:
        name = path.name
        if "candidate" in name or "ablation" in name:
            return ("S9D_CAND_500x10",)
        if "recovery" in name:
            return ("S9R_p030",)
        if "confirmatory" in name:
            return ("S9C_STATIC_500x10",)
        if "exact" in name:
            return ("S9D_EXACT_50x5",)
        return ("S9D_STATIC_500x10",)


def _config_raw(
    config: S9Config | Mapping[str, Any] | str | Path | None,
) -> Mapping[str, Any]:
    if config is None:
        return {}
    if isinstance(config, S9Config):
        return config.raw
    if isinstance(config, Mapping):
        return config
    try:
        return load_s9_config(config, enforce_method_roles=False).raw
    except Exception:
        return {}


def _stage_for(
    run_type: str,
    config: S9Config | Mapping[str, Any] | str | Path | None,
) -> str:
    rt = str(run_type or "").strip().lower()
    ids = _config_ids(config)
    if rt == "recovery" or any(cid.startswith("S9R_") for cid in ids):
        return "recovery"
    if rt in s9_paths.CONFIRMATORY_ROLES or any(
        cid.startswith("S9C_") for cid in ids
    ):
        return "confirmatory"
    if (
        "candidate" in rt
        or "ablation" in rt
        or any(
            cid.startswith("S9D_CAND_") or cid.startswith("S9D_ABLATION_")
            for cid in ids
        )
    ):
        return "candidate"
    return "diagnostic"


def _selection_path(
    config: S9Config | Mapping[str, Any] | str | Path | None,
    explicit: str | None,
) -> str:
    if explicit is not None:
        return str(explicit).strip().lower()
    raw = _config_raw(config)
    for key in ("selection_path", "selected_path", "selected_method_path"):
        value = raw.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip().lower()
    nested = raw.get("candidate_selection")
    if isinstance(nested, Mapping):
        for key in ("selection_path", "selected_path", "path"):
            value = nested.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip().lower()
    return ""


def select_gate(
    run_type: str,
    config: S9Config | Mapping[str, Any] | str | Path | None = None,
    *,
    selection_path: str | None = None,
) -> GateSelection:
    """Select the full v3 suite plus exactly the stage-applicable S9 files."""
    stage = _stage_for(run_type, config)
    path = _selection_path(config, selection_path)
    s9_tests: list[str] = list(S9_CORE_TESTS)
    if stage == "diagnostic":
        pass
    elif stage == "candidate":
        # Candidate static/exact runs require candidate tests.  An explicitly
        # selected fallback does not collect candidate-only tests.
        if path != "fallback":
            s9_tests.extend(S9_CANDIDATE_TESTS)
    elif stage == "recovery":
        s9_tests.extend(S9_RECOVERY_TESTS)
        if path == "candidate":
            s9_tests.extend(S9_CANDIDATE_TESTS)
    elif stage == "confirmatory":
        s9_tests.extend(S9_ADAPTER_TESTS)
        if path == "candidate":
            s9_tests.extend(S9_CANDIDATE_TESTS)
    else:  # pragma: no cover - defensive
        raise TestGateError(f"unknown S9 test-gate stage: {stage!r}")
    tests = tuple(V3_TEST_SUITE) + tuple(dict.fromkeys(s9_tests))
    return GateSelection(
        stage=stage,
        tests=tests,
        selection_path=path,
        run_type=str(run_type),
    )


def select_tests(
    run_type: str,
    config: S9Config | Mapping[str, Any] | str | Path | None = None,
    *,
    selection_path: str | None = None,
) -> tuple[str, ...]:
    """Return the exact selected test paths (v3 suite first)."""
    return select_gate(
        run_type, config, selection_path=selection_path
    ).tests


select_test_files = select_tests


def _missing_paths(tests: Sequence[str], root: Path) -> list[str]:
    missing: list[str] = []
    for relative in tests:
        path = root / relative
        if relative.endswith(".py"):
            if not path.is_file():
                missing.append(relative)
        elif not path.is_dir():
            missing.append(relative)
    return missing


def run_test_gate(
    run_type: str,
    config: S9Config | Mapping[str, Any] | str | Path | None = None,
    *,
    selection_path: str | None = None,
    tests_root: str | Path | None = None,
    raise_on_missing: bool = True,
) -> GateResult:
    """Run the selected gate through ``pytest.main``.

    ``tests_root`` defaults to the repository root.  It exists so fixed
    fixtures can prove stage selection and missing-file refusal without
    touching the real suite.  There is deliberately no bypass parameter.
    """
    selection = select_gate(
        run_type, config, selection_path=selection_path
    )
    root = Path(tests_root) if tests_root is not None else s9_paths.REPO_ROOT
    missing = _missing_paths(selection.tests, root)
    if missing:
        message = (
            "S9 test gate is missing required test file(s)/suite(s): "
            + ", ".join(missing)
        )
        if raise_on_missing:
            raise TestGateError(message)
        return GateResult(
            exit_code=EXIT_TEST_GATE,
            tests=selection.tests,
            stage=selection.stage,
            message=message,
            selection_path=selection.selection_path,
        )

    recorder = _GateRecorder()
    args = [
        "-p",
        "no:cacheprovider",
        "-W",
        "error",
        *selection.tests,
    ]
    previous_profile = os.environ.get("HYPOTHESIS_PROFILE")
    os.environ["HYPOTHESIS_PROFILE"] = "solver"
    try:
        try:
            exit_code = int(pytest.main(args, plugins=[recorder]))
        except TypeError:
            # A test double may accept only the argv positional argument.
            exit_code = int(pytest.main(args))
    except Exception as exc:
        return GateResult(
            exit_code=EXIT_TEST_GATE,
            tests=selection.tests,
            stage=selection.stage,
            message=f"pytest.main raised {type(exc).__name__}: {exc}",
            pytest_args=tuple(args),
            selection_path=selection.selection_path,
        )
    finally:
        if previous_profile is None:
            os.environ.pop("HYPOTHESIS_PROFILE", None)
        else:
            os.environ["HYPOTHESIS_PROFILE"] = previous_profile

    failed = tuple(dict.fromkeys(recorder.failed))
    errors = tuple(dict.fromkeys(recorder.errors))
    skipped = tuple(dict.fromkeys(recorder.skipped))
    if exit_code != 0 or failed or errors or skipped:
        message_parts = [f"pytest exit code {exit_code}"]
        if failed:
            message_parts.append("failed: " + ", ".join(failed))
        if errors:
            message_parts.append("errors: " + ", ".join(errors))
        if skipped:
            message_parts.append("skipped: " + ", ".join(skipped))
        return GateResult(
            exit_code=EXIT_TEST_GATE if exit_code == 0 else exit_code,
            tests=selection.tests,
            stage=selection.stage,
            failed=failed,
            errors=errors,
            skipped=skipped,
            message="; ".join(message_parts),
            pytest_args=tuple(args),
            selection_path=selection.selection_path,
        )
    return GateResult(
        exit_code=0,
        tests=selection.tests,
        stage=selection.stage,
        pytest_args=tuple(args),
        selection_path=selection.selection_path,
    )


run_gate = run_test_gate


def run_startup_gate(
    run_type: str,
    config: S9Config | Mapping[str, Any] | str | Path | None = None,
    *,
    selection_path: str | None = None,
    tests_root: str | Path | None = None,
    **kwargs: Any,
) -> bool:
    """Runner entry point: return True only with zero failed/errored/skipped."""
    result = run_test_gate(
        run_type,
        config,
        selection_path=selection_path,
        tests_root=tests_root,
        **kwargs,
    )
    if not result.ok:
        raise TestGateError(
            "S9 startup test gate failed; no result file or Manifest may be "
            f"written. {result.message}"
        )
    return True


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point; there is intentionally no bypass flag."""
    parser = argparse.ArgumentParser(description="S9 stage test gate")
    parser.add_argument("--run-type", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--selection-path", default=None)
    args = parser.parse_args(argv)
    try:
        result = run_test_gate(
            args.run_type,
            args.config,
            selection_path=args.selection_path,
        )
    except TestGateError as exc:
        print(str(exc))
        return EXIT_TEST_GATE
    if not result.ok:
        print(result.message)
    return int(result.exit_code)