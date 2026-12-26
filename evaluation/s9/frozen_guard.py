"""Pre-/post-implementation SHA-256 guard for the frozen v3 boundary.

The baseline is recorded before the R11.13 Simulator dispatch edit in
``evaluation/s9_development/frozen_digests.json``. ``engine/methods/registry.py``
is deliberately excluded: R1.3 permits S9 additions there, and task 1's golden
registry fixture protects the v3 ids/targets. The Simulator remains in the
baseline because it is frozen except for the single reviewed adapter hunk; a
post-adapter verification must name it explicitly as an allowed change and
review the diff separately.

The digest set covers the protocol, S2 spec files, frozen configs, v3 result
directories, v3 engine/evaluation source, and the paper. S9 source, configs,
tests, and output roots are outside this frozen set.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

from . import paths as s9_paths
from .config import sha256_file

__all__ = [
    "FrozenDigestError",
    "FROZEN_DIGESTS_PATH",
    "FROZEN_DIGEST_PATH",
    "EXCLUDED_FROZEN_PATHS",
    "PERMITTED_ADAPTER_CHANGES",
    "REGISTRY_EXCLUDED_PATH",
    "FROZEN_DIGEST_ALGORITHM",
    "iter_frozen_files",
    "frozen_relative_paths",
    "collect_frozen_digests",
    "build_frozen_digest_manifest",
    "write_frozen_digests",
    "record_frozen_digests",
    "record_digests",
    "load_frozen_digests",
    "verify_frozen_digests",
    "verify_frozen",
    "verify_digest_mapping",
    "assert_registry_excluded",
    "current_git_commit",
    "frozen_file_set",
]

FROZEN_DIGEST_ALGORITHM = "sha256"
REGISTRY_EXCLUDED_PATH = "engine/methods/registry.py"
EXCLUDED_FROZEN_PATHS: tuple[str, ...] = (REGISTRY_EXCLUDED_PATH,)
PERMITTED_ADAPTER_CHANGES: frozenset[str] = frozenset(
    {"evaluation/simulator.py"}
)
FROZEN_DIGESTS_PATH = s9_paths.S9_DEVELOPMENT_DIR / "frozen_digests.json"

_SKIP_DIR_NAMES = frozenset(
    {
        "__pycache__",
        ".pytest_cache",
        ".hypothesis",
        ".git",
        "s9",
        "s9_development",
        "results_v4",
    }
)
_SKIP_FILE_NAMES = frozenset({".DS_Store"})
_SKIP_SUFFIXES = (".pyc", ".pyo", ".tmp")


class FrozenDigestError(RuntimeError):
    """A frozen file is missing, changed, or incorrectly included."""


def current_git_commit(repo_root: str | os.PathLike[str]) -> str:
    """Return HEAD's commit, or ``"unknown"`` outside a usable repository."""
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
    except (OSError, ValueError):
        return "unknown"
    commit = proc.stdout.strip()
    return commit if proc.returncode == 0 and commit else "unknown"


def _is_skipped_dir(path: Path) -> bool:
    return path.name in _SKIP_DIR_NAMES or path.name.startswith("s9_")


def _is_skipped_file(path: Path) -> bool:
    return path.name in _SKIP_FILE_NAMES or path.name.endswith(_SKIP_SUFFIXES)


def _add_file(files: dict[str, Path], repo_root: Path, path: Path) -> None:
    if not path.is_file() or _is_skipped_file(path):
        return
    try:
        relative = path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return
    if relative in EXCLUDED_FROZEN_PATHS:
        return
    files[relative] = path


def _add_tree(
    files: dict[str, Path],
    repo_root: Path,
    root: Path,
    *,
    exclude_dir_names: frozenset[str] = frozenset(),
    exclude_relative_prefixes: tuple[str, ...] = (),
) -> None:
    if not root.is_dir():
        return
    for dirpath, dirnames, filenames in os.walk(root):
        current = Path(dirpath)
        kept_dirs = []
        for dirname in sorted(dirnames):
            candidate = current / dirname
            if _is_skipped_dir(candidate) or dirname in exclude_dir_names:
                continue
            try:
                rel = candidate.resolve().relative_to(repo_root.resolve()).as_posix()
            except ValueError:
                continue
            if any(
                rel == prefix or rel.startswith(prefix.rstrip("/") + "/")
                for prefix in exclude_relative_prefixes
            ):
                continue
            kept_dirs.append(dirname)
        dirnames[:] = kept_dirs
        for filename in sorted(filenames):
            _add_file(files, repo_root, current / filename)


def iter_frozen_files(
    repo_root: str | os.PathLike[str] = s9_paths.REPO_ROOT,
) -> tuple[Path, ...]:
    """Return every frozen file, sorted by repo-relative POSIX path.

    S9 additions are excluded by construction: ``evaluation/s9/``,
    ``evaluation/configs/s9/``, ``evaluation/s9_development/``,
    ``evaluation/results_v4/``, ``engine/methods/s9_*.py``, and the registry.
    """
    root = Path(repo_root).resolve()
    files: dict[str, Path] = {}

    # Protocol and every S2 spec file.
    _add_file(files, root, root / "evaluation" / "PROTOCOL_v3.md")
    _add_tree(files, root, root / ".kiro" / "specs" / "s2-research-engine")

    # Frozen v3 configs (the S9 config directory is new, not frozen).
    _add_tree(
        files,
        root,
        root / "evaluation" / "configs",
        exclude_dir_names=frozenset({"s9"}),
        exclude_relative_prefixes=("evaluation/configs/s9",),
    )

    # All v3 result directories are read-only evidence.
    for name in ("results", "results_v2_archive", "results_v3_pilot"):
        _add_tree(files, root, root / "evaluation" / name)

    # Engine source, except the S9 additions and the registry.
    engine_root = root / "engine"
    if engine_root.is_dir():
        for dirpath, dirnames, filenames in os.walk(engine_root):
            current = Path(dirpath)
            dirnames[:] = [
                dirname
                for dirname in sorted(dirnames)
                if not _is_skipped_dir(current / dirname)
            ]
            for filename in sorted(filenames):
                candidate = current / filename
                if filename.startswith("s9_") and filename.endswith(".py"):
                    continue
                _add_file(files, root, candidate)

    # Evaluation source and its code subpackages. Output/data directories are
    # intentionally not part of the frozen source set.
    evaluation_root = root / "evaluation"
    if evaluation_root.is_dir():
        for child in sorted(evaluation_root.iterdir()):
            if child.is_file():
                _add_file(files, root, child)
        for subpackage in ("realgeo", "pilot", "calibration"):
            _add_tree(files, root, evaluation_root / subpackage)

    # The paper is frozen until Saul approves a separate paper edit.
    _add_tree(files, root, root / "docs" / "paper")

    return tuple(files[key] for key in sorted(files))


def frozen_relative_paths(
    repo_root: str | os.PathLike[str] = s9_paths.REPO_ROOT,
) -> tuple[str, ...]:
    """Repo-relative POSIX paths for the frozen digest set."""
    root = Path(repo_root).resolve()
    return tuple(
        path.resolve().relative_to(root).as_posix()
        for path in iter_frozen_files(root)
    )


def collect_frozen_digests(
    repo_root: str | os.PathLike[str] = s9_paths.REPO_ROOT,
) -> dict[str, str]:
    """Compute the current SHA-256 mapping for the frozen file set."""
    root = Path(repo_root).resolve()
    digests: dict[str, str] = {}
    for path in iter_frozen_files(root):
        relative = path.resolve().relative_to(root).as_posix()
        digests[relative] = sha256_file(path)
    return dict(sorted(digests.items()))


def build_frozen_digest_manifest(
    *,
    repo_root: str | os.PathLike[str] = s9_paths.REPO_ROOT,
    created_utc: str | None = None,
) -> dict[str, Any]:
    """Build the baseline manifest without writing it."""
    root = Path(repo_root).resolve()
    files = collect_frozen_digests(root)
    if REGISTRY_EXCLUDED_PATH in files:
        raise FrozenDigestError(
            f"{REGISTRY_EXCLUDED_PATH} must be excluded from the frozen set"
        )
    return {
        "algorithm": FROZEN_DIGEST_ALGORITHM,
        "created_utc": created_utc
        or datetime.now(timezone.utc).isoformat(),
        "source_git_commit": current_git_commit(root),
        "scope": "pre-S9 frozen boundary; recorded before the Simulator edit",
        "excluded_paths": list(EXCLUDED_FROZEN_PATHS),
        "file_count": len(files),
        "files": files,
    }


def write_frozen_digests(
    path: str | os.PathLike[str] = FROZEN_DIGESTS_PATH,
    *,
    repo_root: str | os.PathLike[str] = s9_paths.REPO_ROOT,
    overwrite: bool = False,
    created_utc: str | None = None,
) -> Path:
    """Write the baseline digest file through the development path guard."""
    target = Path(path)
    manifest = build_frozen_digest_manifest(
        repo_root=repo_root, created_utc=created_utc
    )
    return s9_paths.atomic_write_json(
        target,
        manifest,
        role="development",
        overwrite=overwrite,
        development_root=target.parent,
        confirmatory_root=s9_paths.RESULTS_V4_DIR,
    )


record_frozen_digests = write_frozen_digests


def load_frozen_digests(
    path: str | os.PathLike[str] = FROZEN_DIGESTS_PATH,
) -> dict[str, Any]:
    """Load and shape-check a frozen-digest manifest."""
    digest_path = Path(path)
    if not digest_path.is_file():
        raise FrozenDigestError(f"frozen digest baseline is missing: {digest_path}")
    try:
        payload = json.loads(digest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise FrozenDigestError(
            f"invalid frozen digest JSON in {digest_path}: {exc}"
        ) from exc
    if not isinstance(payload, Mapping):
        raise FrozenDigestError("frozen digest manifest must be a JSON object")
    if payload.get("algorithm") != FROZEN_DIGEST_ALGORITHM:
        raise FrozenDigestError("frozen digest algorithm must be sha256")
    files = payload.get("files")
    if not isinstance(files, Mapping) or not files:
        raise FrozenDigestError("frozen digest manifest has no file mapping")
    assert_registry_excluded(files)
    return dict(payload)


def assert_registry_excluded(files: Mapping[str, Any]) -> bool:
    """The registry is protected by task 1's golden fixture, not this digest."""
    if REGISTRY_EXCLUDED_PATH in files:
        raise FrozenDigestError(
            f"{REGISTRY_EXCLUDED_PATH} must not appear in frozen_digests.json"
        )
    return True


def verify_digest_mapping(
    files: Mapping[str, str],
    *,
    repo_root: str | os.PathLike[str] = s9_paths.REPO_ROOT,
    allowed_changed: Iterable[str] = (),
    approved_protocol_changes: Iterable[str] = (),
    protocol_approval: str | None = None,
) -> bool:
    """Recompute and compare a path-to-SHA-256 mapping, failing closed.

    The only change accepted without a new protocol decision is the R11.13
    Simulator dispatch adapter. Any other approved frozen change must be named
    in ``approved_protocol_changes`` together with Saul's written
    ``protocol_approval`` reference.
    """
    root = Path(repo_root).resolve()
    adapter_allowed = {Path(item).as_posix() for item in allowed_changed}
    outside_adapter = adapter_allowed - PERMITTED_ADAPTER_CHANGES
    if outside_adapter:
        raise FrozenDigestError(
            "only the R11.13 Simulator adapter may be allowed without a new "
            f"protocol decision: {sorted(outside_adapter)}"
        )
    protocol_changes = {Path(item).as_posix() for item in approved_protocol_changes}
    if protocol_changes and not (
        isinstance(protocol_approval, str) and protocol_approval.strip()
    ):
        raise FrozenDigestError(
            "approved_protocol_changes requires Saul's written "
            "protocol_approval reference"
        )
    allowed = adapter_allowed | protocol_changes
    if REGISTRY_EXCLUDED_PATH in files:
        raise FrozenDigestError(
            f"{REGISTRY_EXCLUDED_PATH} must be protected by the golden fixture"
        )

    current = collect_frozen_digests(root)
    expected_paths = set(files)
    current_paths = set(current)
    missing = sorted(expected_paths - current_paths)
    extra = sorted(current_paths - expected_paths)
    if missing or extra:
        raise FrozenDigestError(
            "frozen file set changed: "
            f"missing={missing[:5]}, unexpected={extra[:5]}"
        )

    changed = [
        relative
        for relative in sorted(expected_paths)
        if files[relative] != current[relative]
    ]
    unapproved = [relative for relative in changed if relative not in allowed]
    if unapproved:
        raise FrozenDigestError(
            "frozen file digest changed without an approved protocol decision: "
            + ", ".join(unapproved[:10])
        )
    for relative in changed:
        if relative in allowed and not (root / relative).is_file():
            raise FrozenDigestError(f"allowed-change file is missing: {relative}")
    return True


def verify_frozen_digests(
    path: str | os.PathLike[str] = FROZEN_DIGESTS_PATH,
    *,
    repo_root: str | os.PathLike[str] = s9_paths.REPO_ROOT,
    allowed_changed: Iterable[str] = (),
    approved_protocol_changes: Iterable[str] = (),
    protocol_approval: str | None = None,
) -> bool:
    """Verify the stored baseline against the current frozen file set."""
    manifest = load_frozen_digests(path)
    return verify_digest_mapping(
        manifest["files"],
        repo_root=repo_root,
        allowed_changed=allowed_changed,
        approved_protocol_changes=approved_protocol_changes,
        protocol_approval=protocol_approval,
    )


# Compatibility aliases used by runner/tests.
FROZEN_DIGEST_PATH = FROZEN_DIGESTS_PATH
record_digests = write_frozen_digests
verify_frozen = verify_frozen_digests
frozen_file_set = frozen_relative_paths