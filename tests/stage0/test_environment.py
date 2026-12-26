"""Stage 0 environment-gate tests (Requirements 18.2, 18.5, 18.6).

These tests verify that the ``tests/conftest.py`` version gate aborts the whole
pytest session *before any other test runs* when the environment does not match
the pinned dependency file, and that the abort message carries the content each
requirement mandates:

* **18.2** — a *mismatched* version pin: the message names the package, its
  pinned version, and its installed version.
* **18.5** — a *missing* package pin: the message names the missing package and
  its pinned version.
* **18.6** — a *wrong Python version* pin: the message states the pinned and the
  running Python versions.

Two complementary layers are exercised, both fast and bounded:

1. **Helper unit tests** against a *temporary* ``requirements.txt`` written to
   ``tmp_path``: ``_parse_dependency_file`` + ``_collect_version_report`` return
   a problem report whose lines contain the required content, and
   ``_run_version_gate`` raises ``pytest.UsageError`` (the abort mechanism) with
   that content when pointed at the temporary file.
2. **One inline ``pytester`` subsession** that proves the gate fires at
   ``pytest_sessionstart`` — i.e. before any collected test executes — by
   placing a sentinel test that must *never* run. This is a single, bounded
   inline run; it does not install packages or create virtualenvs.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

pytest_plugins = ["pytester"]

# --------------------------------------------------------------------------- #
# Import the conftest module under test by file path (it is a rootdir conftest,
# not an importable package), so we can unit-test its gate helpers directly.
# --------------------------------------------------------------------------- #

_CONFTEST_PATH = Path(__file__).resolve().parent.parent / "conftest.py"


def _load_conftest():
    spec = importlib.util.spec_from_file_location(
        "s2_conftest_under_test", _CONFTEST_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


conftest = _load_conftest()

# A package that is certainly installed (the gate itself depends on pytest), so
# the *only* intended problem in each helper test is the one under test.
_RUNNING_PYTHON = "{0.major}.{0.minor}.{0.micro}".format(sys.version_info)


def _write_requirements(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "requirements.txt"
    path.write_text(body, encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# (a) Mismatched version pin — Requirement 18.2
# --------------------------------------------------------------------------- #


@pytest.mark.criteria("18.2")
def test_version_mismatch_reported_by_helpers(tmp_path: Path) -> None:
    """A wrong pinned version for an installed package is reported (18.2)."""
    installed_pytest = conftest.importlib_metadata.version("pytest")
    bogus_version = installed_pytest + ".999"
    req = _write_requirements(
        tmp_path,
        f"# python_version == {_RUNNING_PYTHON}\n"
        f"pytest=={bogus_version}\n",
    )

    packages, python_pin = conftest._parse_dependency_file(req)
    assert packages == {"pytest": bogus_version}
    assert python_pin == _RUNNING_PYTHON

    problems = conftest._collect_version_report(packages, python_pin)

    mismatch_lines = [p for p in problems if p.startswith("Version mismatch")]
    assert len(mismatch_lines) == 1, problems
    line = mismatch_lines[0]
    # 18.2: name, pinned version, and installed version must all appear.
    assert "pytest" in line
    assert bogus_version in line
    assert installed_pytest in line


@pytest.mark.criteria("18.2")
def test_version_mismatch_aborts_gate(tmp_path: Path, monkeypatch) -> None:
    """``_run_version_gate`` raises UsageError on a version mismatch (18.2)."""
    installed_pytest = conftest.importlib_metadata.version("pytest")
    bogus_version = installed_pytest + ".999"
    req = _write_requirements(
        tmp_path,
        f"# python_version == {_RUNNING_PYTHON}\n"
        f"pytest=={bogus_version}\n",
    )
    monkeypatch.setattr(conftest, "_DEPENDENCY_FILE", req)

    with pytest.raises(pytest.UsageError) as excinfo:
        conftest._run_version_gate()

    message = str(excinfo.value)
    assert "pytest" in message
    assert bogus_version in message
    assert installed_pytest in message


# --------------------------------------------------------------------------- #
# (b) Missing package pin — Requirement 18.5
# --------------------------------------------------------------------------- #

# A distribution name that cannot be installed/resolved in any environment.
_MISSING_PKG = "pitchup-definitely-not-a-real-package"
_MISSING_PIN = "1.2.3"


@pytest.mark.criteria("18.5")
def test_missing_package_reported_by_helpers(tmp_path: Path) -> None:
    """A pinned-but-uninstalled package is reported as missing (18.5)."""
    req = _write_requirements(
        tmp_path,
        f"# python_version == {_RUNNING_PYTHON}\n"
        f"{_MISSING_PKG}=={_MISSING_PIN}\n",
    )

    packages, python_pin = conftest._parse_dependency_file(req)
    problems = conftest._collect_version_report(packages, python_pin)

    missing_lines = [p for p in problems if p.startswith("Missing package")]
    assert len(missing_lines) == 1, problems
    line = missing_lines[0]
    # 18.5: the missing package name and its pinned version must both appear.
    assert _MISSING_PKG in line
    assert _MISSING_PIN in line


@pytest.mark.criteria("18.5")
def test_missing_package_aborts_gate(tmp_path: Path, monkeypatch) -> None:
    """``_run_version_gate`` raises UsageError on a missing package (18.5)."""
    req = _write_requirements(
        tmp_path,
        f"# python_version == {_RUNNING_PYTHON}\n"
        f"{_MISSING_PKG}=={_MISSING_PIN}\n",
    )
    monkeypatch.setattr(conftest, "_DEPENDENCY_FILE", req)

    with pytest.raises(pytest.UsageError) as excinfo:
        conftest._run_version_gate()

    message = str(excinfo.value)
    assert _MISSING_PKG in message
    assert _MISSING_PIN in message


# --------------------------------------------------------------------------- #
# (c) Wrong Python version pin — Requirement 18.6
# --------------------------------------------------------------------------- #

_WRONG_PYTHON = "2.0.1"  # Cannot equal the running CPython 3.x interpreter.


@pytest.mark.criteria("18.6")
def test_wrong_python_version_reported_by_helpers(tmp_path: Path) -> None:
    """A pinned Python version != running interpreter is reported (18.6)."""
    assert _WRONG_PYTHON != _RUNNING_PYTHON
    req = _write_requirements(
        tmp_path,
        f"# python_version == {_WRONG_PYTHON}\n",
    )

    packages, python_pin = conftest._parse_dependency_file(req)
    assert packages == {}
    assert python_pin == _WRONG_PYTHON

    problems = conftest._collect_version_report(packages, python_pin)

    python_lines = [p for p in problems if p.startswith("Python version mismatch")]
    assert len(python_lines) == 1, problems
    line = python_lines[0]
    # 18.6: both the pinned and the running Python versions must appear.
    assert _WRONG_PYTHON in line
    assert _RUNNING_PYTHON in line


@pytest.mark.criteria("18.6")
def test_wrong_python_version_aborts_gate(tmp_path: Path, monkeypatch) -> None:
    """``_run_version_gate`` raises UsageError on a Python mismatch (18.6)."""
    req = _write_requirements(
        tmp_path,
        f"# python_version == {_WRONG_PYTHON}\n",
    )
    monkeypatch.setattr(conftest, "_DEPENDENCY_FILE", req)

    with pytest.raises(pytest.UsageError) as excinfo:
        conftest._run_version_gate()

    message = str(excinfo.value)
    assert _WRONG_PYTHON in message
    assert _RUNNING_PYTHON in message


# --------------------------------------------------------------------------- #
# The gate fires at session start — before any other test runs.
# One bounded inline pytester subsession per case (18.2, 18.5, 18.6).
# --------------------------------------------------------------------------- #

# A conftest that reuses the real gate helpers but points them at a temporary
# requirements file, and a sentinel test that must NEVER execute (its execution
# would write a marker file). If the gate truly aborts at session start, the
# sentinel never runs and the subsession ends in a usage error (exit code 4).
_SUBSESSION_CONFTEST = '''
import importlib.util
from pathlib import Path

import pytest

_REAL_CONFTEST = Path(r"{conftest_path}")
_REQ = Path(r"{req_path}")


def _load_real():
    spec = importlib.util.spec_from_file_location("s2_real_conftest", _REAL_CONFTEST)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pytest_sessionstart(session):
    real = _load_real()
    real._DEPENDENCY_FILE = _REQ
    real._run_version_gate()  # must raise before any test is collected/run
'''

_SENTINEL_TEST = '''
from pathlib import Path


def test_sentinel_must_not_run():
    # If the gate failed to abort at session start, this marker proves it.
    Path(r"{marker_path}").write_text("ran", encoding="utf-8")
    assert True
'''


def _run_subsession(
    pytester: pytest.Pytester, req_body: str
) -> tuple[pytest.RunResult, Path]:
    req_path = pytester.path / "temp_requirements.txt"
    req_path.write_text(req_body, encoding="utf-8")
    marker_path = pytester.path / "sentinel_ran.marker"

    pytester.makeconftest(
        _SUBSESSION_CONFTEST.format(
            conftest_path=str(_CONFTEST_PATH),
            req_path=str(req_path),
        )
    )
    pytester.makepyfile(
        test_sentinel=_SENTINEL_TEST.format(marker_path=str(marker_path))
    )
    result = pytester.runpytest_subprocess("-q")
    return result, marker_path


@pytest.mark.criteria("18.2")
def test_gate_aborts_before_tests_mismatch(pytester: pytest.Pytester) -> None:
    """A version mismatch aborts the subsession before the sentinel runs."""
    installed_pytest = conftest.importlib_metadata.version("pytest")
    bogus = installed_pytest + ".999"
    result, marker = _run_subsession(
        pytester,
        f"# python_version == {_RUNNING_PYTHON}\npytest=={bogus}\n",
    )
    assert not marker.exists(), "sentinel test ran; gate did not abort first"
    assert result.ret != 0
    result.stderr.fnmatch_lines(["*Version mismatch*pytest*"])


@pytest.mark.criteria("18.5")
def test_gate_aborts_before_tests_missing(pytester: pytest.Pytester) -> None:
    """A missing package aborts the subsession before the sentinel runs."""
    result, marker = _run_subsession(
        pytester,
        f"# python_version == {_RUNNING_PYTHON}\n{_MISSING_PKG}=={_MISSING_PIN}\n",
    )
    assert not marker.exists(), "sentinel test ran; gate did not abort first"
    assert result.ret != 0
    result.stderr.fnmatch_lines([f"*Missing package*{_MISSING_PKG}*"])


@pytest.mark.criteria("18.6")
def test_gate_aborts_before_tests_python(pytester: pytest.Pytester) -> None:
    """A wrong Python pin aborts the subsession before the sentinel runs."""
    result, marker = _run_subsession(
        pytester,
        f"# python_version == {_WRONG_PYTHON}\n",
    )
    assert not marker.exists(), "sentinel test ran; gate did not abort first"
    assert result.ret != 0
    result.stderr.fnmatch_lines(["*Python version mismatch*"])
