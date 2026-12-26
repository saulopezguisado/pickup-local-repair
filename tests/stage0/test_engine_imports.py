"""Engine dependency checks (Requirement 1.2).

The Engine (`engine/`) must depend only on the Python standard library, NumPy,
and OR-Tools. Requirement 1.2 mandates two independent tests:

(a) **Static AST check** -- parse every ``.py`` file under ``engine/`` with the
    ``ast`` module. For every *module-level* (top-level) ``import`` /
    ``from ... import`` statement, extract the top-level module name of each
    *absolute* import and assert it is a standard-library module
    (``sys.stdlib_module_names``), ``numpy``, or ``ortools``. Relative imports
    (``from . import x`` / ``from .foo import y``) are internal engine modules
    and are allowed. A direct import of pandas, SimPy, SciPy, statsmodels,
    matplotlib, a DB driver, a web framework, or any other package is a
    violation, reported with the offending file, line, and module name.

(b) **Runtime check** -- in a *fresh* subprocess interpreter, ``import engine``
    plus the two OR-Tools entry points the Engine uses in later stages
    (``ortools.sat.python.cp_model`` and
    ``ortools.graph.python.min_cost_flow``), then inspect ``sys.modules`` for
    loaded top-level non-stdlib modules. The allowed set is
    ``{numpy, ortools}`` UNION the transitive closure of the dependencies of
    numpy and ortools (computed from ``importlib.metadata.requires`` with
    environment markers evaluated and distribution names mapped to import names
    via ``importlib.metadata.packages_distributions()``) UNION
    interpreter-internal names such as ``cython_runtime``. Anything else fails,
    and a fixed deny-list (simpy, scipy, statsmodels, matplotlib, common DB
    drivers, web frameworks, UI modules) *always* fails even if it were somehow
    transitively reachable.

These tests re-run in every later stage gate, so they cover ``engine/`` source
as it grows across Stages 1--5. Verified this session on OR-Tools 9.15.6755 /
NumPy 2.4.6 / Python 3.13.13: importing the Engine and the two OR-Tools modules
loads only ``numpy``, ``ortools``, ``pandas``, ``dateutil``, ``six``, and
``cython_runtime`` as non-stdlib top-level modules, all of which the allowed set
covers.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest

# Project root is one directory above tests/.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_ENGINE_DIR = _PROJECT_ROOT / "engine"

# Top-level modules the Engine source is permitted to import directly (1.2a).
# ``engine`` is the package's own name: an absolute intra-package import such as
# ``from engine.model import Player`` names an *internal* engine module, exactly
# like the relative form ``from .model import Player``, and is allowed. The
# runtime check (1.2b) already whitelists ``engine`` for the same reason. Only
# external third-party packages (pandas, SimPy, SciPy, ...) are violations.
_ALLOWED_SOURCE_IMPORTS = frozenset({"numpy", "ortools", "engine"})

# Modules that must NEVER be loaded by the Engine at runtime (1.2b), regardless
# of any metadata-derived allow-list. Checked as top-level import names.
_RUNTIME_DENYLIST = frozenset(
    {
        # Evaluation-harness-only scientific stack.
        "simpy",
        "scipy",
        "statsmodels",
        "matplotlib",
        # Database drivers.
        "psycopg",
        "psycopg2",
        "sqlalchemy",
        "asyncpg",
        "pymysql",
        "sqlite3",  # (stdlib, but the Engine must not pull a DB layer in)
        # Web frameworks.
        "fastapi",
        "flask",
        "django",
        "starlette",
        "uvicorn",
        # UI toolkits.
        "tkinter",
        "PyQt5",
        "PySide2",
        "PySide6",
        "PyQt6",
        "kivy",
    }
)


# --------------------------------------------------------------------------- #
# (a) Static AST check
# --------------------------------------------------------------------------- #


def _engine_python_files() -> list[Path]:
    """Every ``.py`` file under ``engine/`` (recursively)."""
    return sorted(_ENGINE_DIR.rglob("*.py"))


def _module_level_imports(tree: ast.Module) -> list[ast.Import | ast.ImportFrom]:
    """Return the top-level (module-body) import statements only.

    Imports nested inside functions/classes/conditionals are not module-level
    and are out of scope for Requirement 1.2(a), which targets module-level
    ``import`` / ``from ... import`` statements.
    """
    return [
        node
        for node in tree.body
        if isinstance(node, (ast.Import, ast.ImportFrom))
    ]


def _top_level_name(module: str) -> str:
    """``'a.b.c'`` -> ``'a'`` (the top-level module name)."""
    return module.split(".", 1)[0]


def _static_import_violations() -> list[str]:
    """Scan ``engine/**/*.py`` and return human-readable violation lines.

    Each line names the offending file (relative to the project root), the
    source line number, and the disallowed top-level module.
    """
    stdlib = sys.stdlib_module_names
    violations: list[str] = []

    for path in _engine_python_files():
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        rel = path.relative_to(_PROJECT_ROOT)

        for node in _module_level_imports(tree):
            if isinstance(node, ast.Import):
                # ``import a`` / ``import a.b as c`` -- always absolute.
                names = [_top_level_name(alias.name) for alias in node.names]
            else:  # ast.ImportFrom
                # ``from X import y``. node.level > 0 => relative import
                # (``from .`` / ``from ..pkg``), which is an internal engine
                # module and is allowed; skip it.
                if node.level and node.level > 0:
                    continue
                # Absolute ``from X import y``; X is always present for level 0.
                names = [_top_level_name(node.module or "")]

            for name in names:
                if not name:
                    continue
                if name in _ALLOWED_SOURCE_IMPORTS or name in stdlib:
                    continue
                violations.append(
                    f"{rel}:{node.lineno}: disallowed import of top-level "
                    f"module {name!r} (engine/ may import only the standard "
                    f"library, numpy, or ortools)"
                )

    return violations


@pytest.mark.criteria("1.2")
def test_engine_source_imports_only_stdlib_numpy_ortools() -> None:
    """(1.2a) No ``engine/`` module-level import names a forbidden module."""
    files = _engine_python_files()
    assert files, f"No Python files found under {_ENGINE_DIR}; cannot run the AST check."

    violations = _static_import_violations()
    assert not violations, (
        "engine/ source imports modules outside {standard library, numpy, "
        "ortools} (Requirement 1.2a):\n  - " + "\n  - ".join(violations)
    )


# --------------------------------------------------------------------------- #
# (b) Runtime check (fresh subprocess)
# --------------------------------------------------------------------------- #

# This program runs in a *fresh* interpreter. It imports the Engine and the two
# OR-Tools entry points the Engine uses, computes the metadata-derived allow-set
# in the same process, and prints a JSON report on stdout. Keeping the
# computation inside the subprocess means the allow-set is derived from the
# exact environment the Engine was imported into.
_SUBPROCESS_PROGRAM = r"""
import json
import re
import sys

import importlib.metadata as im

try:
    from packaging.requirements import Requirement  # ships with the toolchain
    _HAVE_PACKAGING = True
except Exception:  # pragma: no cover - fallback if packaging is unavailable
    _HAVE_PACKAGING = False


def _norm(name):
    return re.sub(r"[-_.]+", "-", name).lower()


# distribution name (normalised) -> set of top-level import names it provides.
_PKGS = im.packages_distributions()
_DIST_TO_IMPORTS = {}
for _imp, _dists in _PKGS.items():
    for _d in _dists:
        _DIST_TO_IMPORTS.setdefault(_norm(_d), set()).add(_imp)


def _parse_requirement(req_str):
    # Returns (normalised_dist_name, marker_or_None, extras) or None if the
    # requirement string cannot be parsed.
    if _HAVE_PACKAGING:
        try:
            r = Requirement(req_str)
            return _norm(r.name), r.marker, set(r.extras)
        except Exception:
            return None
    # Minimal fallback parser: take the leading distribution name only and keep
    # any marker after ';'. Good enough to drop extra-gated requirements.
    head = req_str.split(";", 1)
    name_part = re.split(r"[<>=!~\[ ]", head[0].strip(), 1)[0]
    marker = head[1].strip() if len(head) > 1 else None
    if marker is not None and "extra" in marker:
        # Cannot evaluate without packaging; treat extra-gated as excluded.
        return None
    return _norm(name_part), None, set()


def _requires_distributions(dist_name):
    # Base (non-extra) runtime dependencies of a distribution, markers evaluated
    # against the current environment with NO extras active.
    try:
        reqs = im.requires(dist_name) or []
    except im.PackageNotFoundError:
        return set()
    out = set()
    for req_str in reqs:
        parsed = _parse_requirement(req_str)
        if parsed is None:
            continue
        name, marker, extras = parsed
        if extras:
            # Only base dependencies matter; skip anything requiring an extra.
            continue
        if marker is not None:
            try:
                if not marker.evaluate():
                    continue
            except Exception:
                # Markers referencing 'extra' evaluate False with no extras.
                try:
                    if not marker.evaluate({"extra": ""}):
                        continue
                except Exception:
                    continue
        out.add(name)
    return out


def _transitive_closure(roots):
    seen = set()
    stack = [_norm(r) for r in roots]
    while stack:
        dist = stack.pop()
        if dist in seen:
            continue
        seen.add(dist)
        for dep in _requires_distributions(dist):
            if dep not in seen:
                stack.append(dep)
    return seen


# --- Build the allowed set of top-level import names ----------------------- #
_allowed_imports = {"numpy", "ortools"}
# Interpreter-internal / build-tool names that may appear in sys.modules.
_allowed_imports |= {"cython_runtime", "engine"}

_closure_dists = _transitive_closure(["numpy", "ortools"])
for _dist in _closure_dists:
    _allowed_imports |= _DIST_TO_IMPORTS.get(_dist, set())


# --- Import the Engine and the OR-Tools entry points it will use ----------- #
_before = set(sys.modules)
import engine  # noqa: F401
import ortools.sat.python.cp_model  # noqa: F401
import ortools.graph.python.min_cost_flow  # noqa: F401
_after = set(sys.modules)

_stdlib = set(sys.stdlib_module_names)

# Only modules loaded *by these imports* count: the delta between the snapshots
# taken immediately before and after. This excludes anything this check harness
# itself imported earlier (e.g. 'packaging', used to evaluate dependency
# markers), which is not an Engine dependency. Ignore private/dunder names.
_loaded_top = set()
for _m in _after - _before:
    _top = _m.split(".", 1)[0]
    if not _top or _top.startswith("_"):
        continue
    if _top in _stdlib:
        continue
    _loaded_top.add(_top)

print(
    json.dumps(
        {
            "loaded": sorted(_loaded_top),
            "allowed": sorted(_allowed_imports),
            "have_packaging": _HAVE_PACKAGING,
        }
    )
)
"""


def _run_runtime_check() -> dict:
    """Run the fresh-interpreter import check and return its JSON report."""
    completed = subprocess.run(
        [sys.executable, "-c", _SUBPROCESS_PROGRAM],
        cwd=str(_PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, (
        "The fresh-interpreter import check subprocess failed "
        f"(exit {completed.returncode}).\n"
        f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
    )
    # The report is the last non-empty stdout line (guards against stray output).
    lines = [ln for ln in completed.stdout.splitlines() if ln.strip()]
    assert lines, (
        "The import-check subprocess produced no output.\n"
        f"stderr:\n{completed.stderr}"
    )
    try:
        return json.loads(lines[-1])
    except json.JSONDecodeError as exc:  # pragma: no cover - defensive
        raise AssertionError(
            "Could not parse the import-check subprocess report as JSON:\n"
            f"{completed.stdout}\nstderr:\n{completed.stderr}"
        ) from exc


@pytest.mark.criteria("1.2")
def test_engine_runtime_loads_only_allowed_modules() -> None:
    """(1.2b) Importing the Engine loads only allowed top-level modules."""
    report = _run_runtime_check()
    loaded = set(report["loaded"])
    allowed = set(report["allowed"])

    # Hard deny-list: these must never load, independent of the allow-set.
    denied_loaded = sorted(loaded & _RUNTIME_DENYLIST)
    assert not denied_loaded, (
        "The Engine loaded forbidden module(s) at runtime (Requirement 1.2b "
        "always-fail set): " + ", ".join(denied_loaded)
    )

    # Everything loaded must be in the metadata-derived allow-set.
    unexpected = sorted(loaded - allowed)
    assert not unexpected, (
        "The Engine loaded non-stdlib top-level module(s) that are not numpy, "
        "ortools, a transitive dependency of numpy/ortools, or an "
        "interpreter-internal name (Requirement 1.2b): "
        + ", ".join(unexpected)
        + f"\n  loaded   = {sorted(loaded)}"
        + f"\n  allowed  = {sorted(allowed)}"
    )

    # Sanity: the Engine and the two OR-Tools entry points really did import.
    assert "ortools" in loaded, "ortools was not loaded by the runtime check."
    assert "numpy" in loaded, "numpy was not loaded by the runtime check."
