"""S10 output-path guard around the S9 path guard (R1.3, R18.2, Property 14).

Only two roots are writable: the development root and the results root. Every path
is resolved first (symlinks included), so a link cannot lead a write elsewhere. The
S9 check that refuses the frozen v3 result folders runs as well. No source file is
ever written into either root (design "Module layout").
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping

from evaluation.s9 import paths as s9_paths
from evaluation.s10 import constants as C

__all__ = [
    "PathGuardError",
    "role_for",
    "assert_output_path",
    "atomic_write_text",
    "atomic_write_json",
    "create_run_dir",
]


class PathGuardError(ValueError):
    """A write target is outside the S10 output roots or otherwise refused."""


def role_for(
    path: str | os.PathLike[str],
    *,
    development_root: str | os.PathLike[str] = C.DEVELOPMENT_ROOT,
    results_root: str | os.PathLike[str] = C.RESULTS_ROOT,
) -> str:
    """Return the S9 role (``development`` or ``confirmatory``) that owns ``path``."""
    resolved = s9_paths.resolve_path(path)
    if s9_paths.is_within(resolved, development_root):
        return "development"
    if s9_paths.is_within(resolved, results_root):
        return "confirmatory"
    raise PathGuardError(
        f"refusing to write outside the S10 output roots "
        f"({s9_paths.resolve_path(development_root)}, {s9_paths.resolve_path(results_root)}): "
        f"{resolved}"
    )


def assert_output_path(
    path: str | os.PathLike[str],
    *,
    development_root: str | os.PathLike[str] = C.DEVELOPMENT_ROOT,
    results_root: str | os.PathLike[str] = C.RESULTS_ROOT,
) -> Path:
    """Resolve and authorize one write target before any write."""
    role = role_for(path, development_root=development_root, results_root=results_root)
    try:
        resolved = s9_paths.assert_output_path(
            path,
            role=role,
            development_root=development_root,
            confirmatory_root=results_root,
        )
    except ValueError as exc:
        raise PathGuardError(str(exc)) from exc
    if resolved.suffix == ".py":
        raise PathGuardError(f"no source file may be written under an output root: {resolved}")
    return resolved


def atomic_write_text(
    path: str | os.PathLike[str],
    text: str,
    *,
    overwrite: bool = False,
    development_root: str | os.PathLike[str] = C.DEVELOPMENT_ROOT,
    results_root: str | os.PathLike[str] = C.RESULTS_ROOT,
) -> Path:
    resolved = assert_output_path(
        path, development_root=development_root, results_root=results_root
    )
    role = role_for(resolved, development_root=development_root, results_root=results_root)
    try:
        return s9_paths.atomic_write_text(
            resolved,
            text,
            role=role,
            overwrite=overwrite,
            development_root=development_root,
            confirmatory_root=results_root,
        )
    except ValueError as exc:
        raise PathGuardError(str(exc)) from exc


def atomic_write_json(
    path: str | os.PathLike[str],
    payload: Mapping[str, Any],
    *,
    overwrite: bool = False,
    development_root: str | os.PathLike[str] = C.DEVELOPMENT_ROOT,
    results_root: str | os.PathLike[str] = C.RESULTS_ROOT,
) -> Path:
    resolved = assert_output_path(
        path, development_root=development_root, results_root=results_root
    )
    role = role_for(resolved, development_root=development_root, results_root=results_root)
    try:
        return s9_paths.atomic_write_json(
            resolved,
            payload,
            role=role,
            overwrite=overwrite,
            development_root=development_root,
            confirmatory_root=results_root,
        )
    except ValueError as exc:
        raise PathGuardError(str(exc)) from exc


def create_run_dir(
    run_id: str,
    *,
    final: bool = False,
    development_root: str | os.PathLike[str] = C.DEVELOPMENT_ROOT,
    results_root: str | os.PathLike[str] = C.RESULTS_ROOT,
) -> Path:
    """Create ``<root>/runs/<run_id>``; an existing id is refused, never reused."""
    try:
        s9_paths.validate_run_id(run_id)
        return s9_paths.create_run_dir(
            run_id,
            role="confirmatory" if final else "development",
            development_root=development_root,
            confirmatory_root=results_root,
        )
    except ValueError as exc:
        raise PathGuardError(str(exc)) from exc
