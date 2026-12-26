"""S9 output-path, run-directory, and protected-v3 write guards.

S9 has exactly two writable output roots:

* ``evaluation/s9_development/`` for development diagnostics, candidates,
  exact probes, development logs, and the frozen-digest baseline;
* ``evaluation/results_v4/`` for the freeze record, access record, and
  confirmatory static/exact/recovery outputs.

The v3 result directories (``evaluation/results/``,
``evaluation/results_v2_archive/``, and ``evaluation/results_v3_pilot/``) are
read-only evidence. Every check resolves symlinks before comparing roots, so a
symlink cannot redirect an S9 write into a frozen directory. Development roles
may write only below the development root and confirmatory/recovery/freeze
roles may write only below Results_V4.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

__all__ = [
    "S9PathError",
    "PathGuardError",
    "OutputRoots",
    "REPO_ROOT",
    "EVALUATION_DIR",
    "S9_DEVELOPMENT_DIR",
    "RESULTS_V4_DIR",
    "V3_RESULTS_DIRS",
    "PROTECTED_V3_RESULTS_DIRS",
    "DEVELOPMENT_ROLES",
    "CONFIRMATORY_ROLES",
    "RUNS_DIRNAME",
    "resolve_path",
    "is_within",
    "is_v3_results_path",
    "assert_not_v3_results",
    "assert_output_path",
    "assert_output_root",
    "ensure_output_dir",
    "create_run_dir",
    "run_dir_for",
    "validate_run_id",
    "assert_new_output_file",
    "atomic_write_text",
    "atomic_write_json",
    "DEVELOPMENT_ROOT",
    "S9_DEV_ROOT",
    "RESULTS_V4_ROOT",
    "V3_RESULTS_ROOTS",
    "validate_output_path",
    "ensure_run_directory",
    "refuse_v3_write",
]

REPO_ROOT = Path(__file__).resolve().parents[2]
EVALUATION_DIR = REPO_ROOT / "evaluation"
S9_DEVELOPMENT_DIR = EVALUATION_DIR / "s9_development"
RESULTS_V4_DIR = EVALUATION_DIR / "results_v4"
V3_RESULTS_DIRS: tuple[Path, ...] = (
    EVALUATION_DIR / "results",
    EVALUATION_DIR / "results_v2_archive",
    EVALUATION_DIR / "results_v3_pilot",
)
PROTECTED_V3_RESULTS_DIRS = V3_RESULTS_DIRS

DEVELOPMENT_ROLES = frozenset(
    {
        "development",
        "dev",
        "diagnostic",
        "diagnostics",
        "development_diagnostic",
        "development_exact",
        "candidate",
        "candidate_development",
        "candidate_ablation",
    }
)
CONFIRMATORY_ROLES = frozenset(
    {
        "confirmatory",
        "confirmation",
        "confirmatory_static",
        "confirmatory_exact",
        "recovery",
        "freeze",
        "access",
        "results_v4",
    }
)
RUNS_DIRNAME = "runs"

# Convenience aliases used by runner/tests.
DEVELOPMENT_ROOT = S9_DEVELOPMENT_DIR
S9_DEV_ROOT = S9_DEVELOPMENT_DIR
RESULTS_V4_ROOT = RESULTS_V4_DIR
V3_RESULTS_ROOTS = V3_RESULTS_DIRS

_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*(?:\.[A-Za-z0-9_-]+)*$")


class S9PathError(ValueError):
    """An S9 output path or run directory is unsafe or not permitted."""


# Compatibility spelling used by callers that treat this as a guard failure.
PathGuardError = S9PathError


@dataclass(frozen=True)
class OutputRoots:
    """Resolved-on-use output roots, useful for tests and runner wiring."""

    development: Path = S9_DEVELOPMENT_DIR
    confirmatory: Path = RESULTS_V4_DIR
    protected_v3: tuple[Path, ...] = V3_RESULTS_DIRS


def resolve_path(path: str | os.PathLike[str]) -> Path:
    """Return the symlink-resolved absolute path, without requiring existence."""
    return Path(path).expanduser().resolve()


def is_within(path: str | os.PathLike[str], root: str | os.PathLike[str]) -> bool:
    """True when ``path`` is ``root`` or one of its descendants."""
    resolved = resolve_path(path)
    resolved_root = resolve_path(root)
    try:
        resolved.relative_to(resolved_root)
    except ValueError:
        return False
    return True


def is_v3_results_path(
    path: str | os.PathLike[str],
    *,
    protected_v3_roots: tuple[str | os.PathLike[str], ...] | None = None,
) -> bool:
    """True when the resolved path is a v3 results directory or its child."""
    roots = V3_RESULTS_DIRS if protected_v3_roots is None else protected_v3_roots
    return any(is_within(path, root) for root in roots)


def assert_not_v3_results(
    path: str | os.PathLike[str],
    *,
    protected_v3_roots: tuple[str | os.PathLike[str], ...] | None = None,
) -> Path:
    """Refuse any write into a v3 results directory, including via symlink."""
    resolved = resolve_path(path)
    if is_v3_results_path(resolved, protected_v3_roots=protected_v3_roots):
        raise S9PathError(
            f"refusing to write S9 output into a frozen v3 results path: "
            f"{resolved}"
        )
    return resolved


def _role_root(
    role: str,
    *,
    development_root: str | os.PathLike[str],
    confirmatory_root: str | os.PathLike[str],
) -> tuple[str, Path]:
    if role in DEVELOPMENT_ROLES:
        return "development", Path(development_root)
    if role in CONFIRMATORY_ROLES:
        return "confirmatory", Path(confirmatory_root)
    raise S9PathError(f"unknown S9 output role: {role!r}")


def assert_output_path(
    path: str | os.PathLike[str],
    *,
    role: str,
    development_root: str | os.PathLike[str] = S9_DEVELOPMENT_DIR,
    confirmatory_root: str | os.PathLike[str] = RESULTS_V4_DIR,
    protected_v3_roots: tuple[str | os.PathLike[str], ...] | None = None,
) -> Path:
    """Resolve and authorize one S9 output path before any write.

    The resolved path must be below the role's allowed root and must never be
    below a v3 results root. The v3 check is deliberately independent of the
    allowed-root check so a Results_V4 symlink pointing at v3 cannot authorize
    a frozen write.
    """
    resolved = assert_not_v3_results(path, protected_v3_roots=protected_v3_roots)
    role_name, allowed_root = _role_root(
        role,
        development_root=development_root,
        confirmatory_root=confirmatory_root,
    )
    resolved_root = resolve_path(allowed_root)
    if not is_within(resolved, resolved_root):
        raise S9PathError(
            f"{role_name} output must stay under {resolved_root}: {resolved}"
        )
    return resolved


def assert_output_root(
    root: str | os.PathLike[str],
    *,
    role: str,
    development_root: str | os.PathLike[str] = S9_DEVELOPMENT_DIR,
    confirmatory_root: str | os.PathLike[str] = RESULTS_V4_DIR,
    protected_v3_roots: tuple[str | os.PathLike[str], ...] | None = None,
) -> Path:
    """Authorize an output root itself (not an arbitrary path below it)."""
    return assert_output_path(
        root,
        role=role,
        development_root=development_root,
        confirmatory_root=confirmatory_root,
        protected_v3_roots=protected_v3_roots,
    )


def ensure_output_dir(
    path: str | os.PathLike[str],
    *,
    role: str,
    development_root: str | os.PathLike[str] = S9_DEVELOPMENT_DIR,
    confirmatory_root: str | os.PathLike[str] = RESULTS_V4_DIR,
    protected_v3_roots: tuple[str | os.PathLike[str], ...] | None = None,
) -> Path:
    """Authorize and create one output directory, returning its resolved path."""
    resolved = assert_output_path(
        path,
        role=role,
        development_root=development_root,
        confirmatory_root=confirmatory_root,
        protected_v3_roots=protected_v3_roots,
    )
    resolved.mkdir(parents=True, exist_ok=True)
    if not resolved.is_dir():
        raise S9PathError(f"output directory is not a directory: {resolved}")
    return resolved


def validate_run_id(run_id: str) -> str:
    """Reject path separators, traversal, and empty run ids."""
    if not isinstance(run_id, str) or not run_id:
        raise S9PathError(f"run_id must be a non-empty string: {run_id!r}")
    if "/" in run_id or "\\" in run_id or run_id in {".", ".."}:
        raise S9PathError(f"run_id may not contain path separators: {run_id!r}")
    if ".." in run_id or not _RUN_ID_RE.fullmatch(run_id):
        raise S9PathError(f"run_id is not a safe directory name: {run_id!r}")
    return run_id


def run_dir_for(
    run_id: str,
    *,
    role: str,
    development_root: str | os.PathLike[str] = S9_DEVELOPMENT_DIR,
    confirmatory_root: str | os.PathLike[str] = RESULTS_V4_DIR,
) -> Path:
    """Return the authorized run directory path without creating it."""
    validate_run_id(run_id)
    _, root = _role_root(
        role,
        development_root=development_root,
        confirmatory_root=confirmatory_root,
    )
    return resolve_path(Path(root) / RUNS_DIRNAME / run_id)


def create_run_dir(
    run_id: str,
    *,
    role: str,
    development_root: str | os.PathLike[str] = S9_DEVELOPMENT_DIR,
    confirmatory_root: str | os.PathLike[str] = RESULTS_V4_DIR,
    protected_v3_roots: tuple[str | os.PathLike[str], ...] | None = None,
) -> Path:
    """Create a unique run directory; an existing run_id is never overwritten."""
    run_dir = run_dir_for(
        run_id,
        role=role,
        development_root=development_root,
        confirmatory_root=confirmatory_root,
    )
    assert_output_path(
        run_dir,
        role=role,
        development_root=development_root,
        confirmatory_root=confirmatory_root,
        protected_v3_roots=protected_v3_roots,
    )
    try:
        run_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise S9PathError(f"run_id already exists; refusing to overwrite: {run_dir}") from exc
    return run_dir


def assert_new_output_file(
    path: str | os.PathLike[str],
    *,
    role: str,
    development_root: str | os.PathLike[str] = S9_DEVELOPMENT_DIR,
    confirmatory_root: str | os.PathLike[str] = RESULTS_V4_DIR,
    protected_v3_roots: tuple[str | os.PathLike[str], ...] | None = None,
) -> Path:
    """Authorize a result path that must not already exist (append-only runs)."""
    resolved = assert_output_path(
        path,
        role=role,
        development_root=development_root,
        confirmatory_root=confirmatory_root,
        protected_v3_roots=protected_v3_roots,
    )
    if resolved.exists():
        raise S9PathError(f"refusing to overwrite existing S9 output: {resolved}")
    return resolved


def atomic_write_text(
    path: str | os.PathLike[str],
    text: str,
    *,
    role: str,
    overwrite: bool = False,
    development_root: str | os.PathLike[str] = S9_DEVELOPMENT_DIR,
    confirmatory_root: str | os.PathLike[str] = RESULTS_V4_DIR,
    protected_v3_roots: tuple[str | os.PathLike[str], ...] | None = None,
) -> Path:
    """Write text atomically after the path guard, never across filesystems."""
    if overwrite:
        resolved = assert_output_path(
            path,
            role=role,
            development_root=development_root,
            confirmatory_root=confirmatory_root,
            protected_v3_roots=protected_v3_roots,
        )
    else:
        resolved = assert_new_output_file(
            path,
            role=role,
            development_root=development_root,
            confirmatory_root=confirmatory_root,
            protected_v3_roots=protected_v3_roots,
        )
    resolved.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        dir=str(resolved.parent), prefix=f".{resolved.name}.", suffix=".tmp"
    )
    temp_path = Path(temp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temp_path, 0o644)
        os.replace(temp_path, resolved)
    except BaseException:
        try:
            temp_path.unlink(missing_ok=True)
        finally:
            raise
    return resolved


def atomic_write_json(
    path: str | os.PathLike[str],
    payload: Mapping[str, Any],
    *,
    role: str,
    overwrite: bool = False,
    development_root: str | os.PathLike[str] = S9_DEVELOPMENT_DIR,
    confirmatory_root: str | os.PathLike[str] = RESULTS_V4_DIR,
    protected_v3_roots: tuple[str | os.PathLike[str], ...] | None = None,
) -> Path:
    """Serialize deterministic JSON and write it through the path guard."""
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    return atomic_write_text(
        path,
        text,
        role=role,
        overwrite=overwrite,
        development_root=development_root,
        confirmatory_root=confirmatory_root,
        protected_v3_roots=protected_v3_roots,
    )


# Compatibility aliases for callers that use verb/noun variants.
validate_output_path = assert_output_path
ensure_run_directory = create_run_dir
refuse_v3_write = assert_not_v3_results