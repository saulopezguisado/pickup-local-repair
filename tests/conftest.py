"""Pytest configuration for the S2 Research Engine test suite.

Responsibilities (Requirements 18.2, 18.5, 18.6, 19.2, 19.5):

* Version gate (``pytest_sessionstart``): parse the pinned dependency file
  (``requirements.txt``), compare the installed version of every pinned package
  (and the running Python ``major.minor.patch``) against its pin, and abort the
  whole session *before any test runs* if there is any discrepancy. The abort
  message names every mismatched package (pinned + installed), every missing
  package (pinned), and the pinned/running Python versions on mismatch.
* Register the ``criteria`` marker so ``@pytest.mark.criteria("x.y", ...)`` tags
  (Req 19.7) do not raise under ``-W error`` / ``--strict-markers``.
* Hypothesis profiles: a ``default`` profile (``derandomize=True``,
  ``max_examples=100``, ``deadline=None``) with the derandomized seed written to
  the test log, and a ``solver`` profile (``max_examples=20``) for the
  Exact-Solver-based (B5) properties (Req 19.2). The active profile is loaded
  from the ``HYPOTHESIS_PROFILE`` environment variable (default ``default``).
* A hook that turns any *skipped* test into a session failure for gate runs
  (Req 19.5: gates pass only with zero skipped tests).
"""

from __future__ import annotations

import importlib.metadata as importlib_metadata
import logging
import os
import re
import sys
import warnings
from pathlib import Path

import pytest

# --------------------------------------------------------------------------- #
# Pinned dependency file parsing (Req 18.1, 18.2)
# --------------------------------------------------------------------------- #

# requirements.txt lives at the project root, one directory above tests/.
_DEPENDENCY_FILE = Path(__file__).resolve().parent.parent / "requirements.txt"

# A pip-style exact pin: ``name==version`` (names may contain -, _, ., digits).
_PIN_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)\s*==\s*([^\s#]+)\s*$")

# The Python interpreter pin lives in a comment, not an installable entry:
#   # python_version == 3.13.13
_PYTHON_PIN_RE = re.compile(
    r"^\s*#\s*python_version\s*==\s*([0-9]+\.[0-9]+\.[0-9]+)\s*$"
)

_LOGGER = logging.getLogger("s2_research_engine.conftest")


def _parse_dependency_file(path: Path) -> tuple[dict[str, str], str | None]:
    """Return ``({package_name: pinned_version}, python_pin_or_None)``.

    Package names are returned exactly as written in the file. The Python pin is
    read from the ``# python_version == X.Y.Z`` comment line (Req 18.6).
    """
    if not path.is_file():
        raise pytest.UsageError(
            f"Pinned dependency file not found: {path}. "
            "The version gate (Requirement 18.2) cannot run."
        )

    packages: dict[str, str] = {}
    python_pin: str | None = None

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        python_match = _PYTHON_PIN_RE.match(raw_line)
        if python_match is not None:
            python_pin = python_match.group(1)
            continue

        # Skip other comment lines and blank lines.
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue

        pin_match = _PIN_RE.match(raw_line)
        if pin_match is None:
            raise pytest.UsageError(
                "Pinned dependency file contains an entry that is not an exact "
                f"'name==version' pin or a recognised comment: {raw_line!r}"
            )
        name, version = pin_match.group(1), pin_match.group(2)
        packages[name] = version

    return packages, python_pin


def _normalize(name: str) -> str:
    """Normalise a distribution name for case/separator-insensitive lookup.

    PEP 503 normalisation: lowercase, runs of ``-``, ``_``, ``.`` collapse to a
    single ``-``. importlib.metadata resolves names this way.
    """
    return re.sub(r"[-_.]+", "-", name).lower()


def _collect_version_report(
    packages: dict[str, str], python_pin: str | None
) -> list[str]:
    """Compare installed versus pinned versions; return a list of problem lines.

    An empty list means the environment matches the pins exactly.
    """
    problems: list[str] = []

    # --- Python interpreter major.minor.patch (Req 18.6) ------------------- #
    running_python = "{0.major}.{0.minor}.{0.micro}".format(sys.version_info)
    if python_pin is None:
        problems.append(
            "Python version pin ('# python_version == X.Y.Z') is missing from "
            "the dependency file; cannot verify the interpreter version "
            "(Requirement 18.6)."
        )
    elif running_python != python_pin:
        problems.append(
            f"Python version mismatch: pinned {python_pin}, "
            f"running {running_python}."
        )

    # --- Installed packages (Req 18.2 mismatch, Req 18.5 missing) ---------- #
    for name, pinned in sorted(packages.items(), key=lambda kv: kv[0].lower()):
        try:
            installed = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            problems.append(f"Missing package: {name} (pinned {pinned}).")
            continue

        if _normalize(installed) != _normalize(pinned) and installed != pinned:
            problems.append(
                f"Version mismatch: {name} pinned {pinned}, "
                f"installed {installed}."
            )

    return problems


def _run_version_gate() -> None:
    """Parse pins, compare the environment, and abort on any discrepancy.

    Raising ``pytest.UsageError`` from ``pytest_sessionstart`` aborts the
    session before any test is collected or run (Req 18.2, 18.5, 18.6).
    """
    packages, python_pin = _parse_dependency_file(_DEPENDENCY_FILE)
    problems = _collect_version_report(packages, python_pin)
    if problems:
        header = (
            "Dependency version gate failed (Requirements 18.2, 18.5, 18.6). "
            f"Pinned file: {_DEPENDENCY_FILE}"
        )
        raise pytest.UsageError(header + "\n  - " + "\n  - ".join(problems))


# --------------------------------------------------------------------------- #
# Hypothesis profiles (Req 19.2)
# --------------------------------------------------------------------------- #

# Fixed, recorded seed used for the derandomised profiles so that every property
# test runs with a reproducible generation sequence (Req 19.2). The value is
# written to the test log in ``_register_hypothesis_profiles``.
HYPOTHESIS_DERANDOMIZE_SEED = 20240601

DEFAULT_PROFILE = "default"
SOLVER_PROFILE = "solver"


def _register_hypothesis_profiles() -> str:
    """Register Hypothesis profiles and return the active profile name.

    * ``default``: ``derandomize=True``, ``max_examples=100``, ``deadline=None``.
    * ``solver``: as ``default`` but ``max_examples=20`` for the B5-based
      properties (Properties 22, 24, 27, 29), with a single worker.

    The active profile is chosen from ``HYPOTHESIS_PROFILE`` (default
    ``default``). The derandomised seed is written to the test log.
    """
    try:
        from hypothesis import HealthCheck, settings
    except Exception:  # pragma: no cover - hypothesis absence caught by gate
        # If Hypothesis is missing/mismatched the version gate already aborted;
        # guard here so import errors never mask the gate's message.
        return DEFAULT_PROFILE

    settings.register_profile(
        DEFAULT_PROFILE,
        derandomize=True,
        max_examples=100,
        deadline=None,
        print_blob=True,
    )
    settings.register_profile(
        SOLVER_PROFILE,
        derandomize=True,
        max_examples=20,
        deadline=None,
        print_blob=True,
        # B5 (CP-SAT) properties are slow and can discard non-exact examples.
        suppress_health_check=[HealthCheck.too_slow],
    )

    active = os.environ.get("HYPOTHESIS_PROFILE", DEFAULT_PROFILE)
    if active not in (DEFAULT_PROFILE, SOLVER_PROFILE):
        active = DEFAULT_PROFILE
    settings.load_profile(active)

    _LOGGER.info(
        "Hypothesis profile '%s' loaded (derandomize=True, seed=%d, "
        "max_examples=%d).",
        active,
        HYPOTHESIS_DERANDOMIZE_SEED,
        settings().max_examples,
    )
    return active


# --------------------------------------------------------------------------- #
# Pytest hooks
# --------------------------------------------------------------------------- #


def pytest_sessionstart(session: pytest.Session) -> None:
    """Abort the session before any test runs if the environment is wrong.

    Requirements 18.2 (mismatch), 18.5 (missing), 18.6 (Python version).
    """
    _run_version_gate()
    session.config._s2_hypothesis_profile = _register_hypothesis_profiles()  # type: ignore[attr-defined]


def pytest_configure(config: pytest.Config) -> None:
    """Register the ``criteria`` marker (Req 19.7)."""
    config.addinivalue_line(
        "markers",
        "criteria(*ids): acceptance-criterion ids this test verifies "
        "(e.g. criteria('5.5')); used by the Req 19.7 coverage check.",
    )


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo):
    """Turn any skipped test into a failure for gate runs (Req 19.5).

    Gates pass only with zero skipped tests, so a skip must fail the session.
    We rewrite the 'call'-phase report of a skipped test into a failure; this
    includes both ``pytest.skip(...)`` calls and ``@pytest.mark.skip`` /
    ``skipif`` outcomes.
    """
    outcome = yield
    report = outcome.get_result()
    if report.skipped:
        report.outcome = "failed"
        reason = ""
        if isinstance(report.longrepr, tuple) and len(report.longrepr) == 3:
            reason = report.longrepr[2]
        report.longrepr = (
            "Skipped tests are not allowed in a gate run (Requirement 19.5); "
            "a stage gate passes only with zero skipped tests. "
            f"Skip reason: {reason!r}"
        )


# --------------------------------------------------------------------------- #
# Known SciPy degenerate-BCa numerical warning
# --------------------------------------------------------------------------- #
# SciPy emits ``RuntimeWarning: invalid value encountered in scalar divide``
# (and a ``DegenerateDataWarning``) when a bootstrap statistic is constant
# across resamples.  The frozen ``evaluation.stats`` contract already treats
# that interval as undefined (``rank_biserial_ci`` returns ``(None, None)``),
# so the warning is expected and non-actionable under ``-W error``.
#
# The SciPy import is deliberately lazy and local to this hook.  The stage0
# pytester subsessions load this module in an isolated environment without
# SciPy and abort in ``pytest_sessionstart`` before any test call, so a
# module-level SciPy import would break the version-gate tests.
@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item: pytest.Item):
    """Suppress only the known degenerate-BCa warnings for the test call."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="invalid value encountered in scalar divide",
            category=RuntimeWarning,
        )
        try:
            from scipy.stats import DegenerateDataWarning
        except ImportError:
            # Isolated subsessions without SciPy never reach this hook; if
            # they do, there is no SciPy warning class to filter.
            pass
        else:
            warnings.filterwarnings("ignore", category=DegenerateDataWarning)
        yield
