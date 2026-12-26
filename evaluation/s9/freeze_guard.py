"""R5 clean-commit freeze, access ledger, and post-access hash refusal.

The freeze guard is intentionally path-scoped:

* any staged or unstaged tracked modification anywhere in the repository is
  rejected;
* untracked files under ``engine/``, ``evaluation/``, ``tests/``, and
  ``.kiro/specs/s9-static-formation-recovery-v4/`` are rejected, so the clean
  code commit C contains the protocol, design, code, configs, analysis, test
  gates, and golden fixtures;
* ``evaluation/s9_development/`` and ``evaluation/results_v4/`` are ignored
  output roots;
* unrelated untracked paths outside the S9-relevant roots, such as
  ``docs/handoff/``, are allowed.

The generic Manifest ``git_commit`` may therefore be ``"uncommitted"``. The
freeze record's real ``code_git_commit`` and this path-scoped check are
authoritative. The freeze record is written after C, never hashes itself, and
its hash is stored only in later access/Manifest artifacts.
"""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from . import paths as s9_paths
from .amendment_guard import (
    AMENDMENT_V2_FILENAME,
    CONFIRMATORY_ACCESS_FILENAME,
    FREEZE_RECORD_FILENAME,
    SPEC_DIR,
    AmendmentError,
    assert_v2_allows_confirmation,
    compute_freeze_fingerprint,
    freeze_record_sha256,
    load_freeze_record,
    load_v1,
    load_v2,
    validate_freeze_record,
)
from .config import sha256_file
from .seed_guard import (
    SeedGuardError,
    canonical_role,
    seed_set_hash,
    validate_exact_seed_list,
)

__all__ = [
    "COMPETITOR_MODULE_PATH",
    "v2_names_competitors",
    "assert_competitor_module_bound",
    "FreezeGuardError",
    "DirtyFreezeStateError",
    "PostAccessChangeError",
    "S9_RELEVANT_UNTRACKED_ROOTS",
    "S9_OUTPUT_IGNORED_ROOTS",
    "GitStatusEntry",
    "git_status_entries",
    "tracked_modifications",
    "untracked_s9_violations",
    "dirty_freeze_entries",
    "assert_clean_for_freeze",
    "is_clean_for_freeze",
    "assert_clean_tree",
    "clean_freeze_guard",
    "git_head_commit",
    "write_freeze_record",
    "write_freeze",
    "verify_frozen_code",
    "register_seed_access",
    "load_access_record",
    "assert_post_access_unchanged",
    "assert_no_post_access_changes",
    "assert_post_access",
    "assert_no_post_freeze_edits",
]

S9_RELEVANT_UNTRACKED_ROOTS: tuple[str, ...] = (
    "engine",
    "evaluation",
    "tests",
    ".kiro/specs/s9-static-formation-recovery-v4",
)
S9_OUTPUT_IGNORED_ROOTS: tuple[str, ...] = (
    "evaluation/s9_development",
    "evaluation/results_v4",
)


#: The competitor module whose hash the freeze record must bind whenever the
#: approved v2 names competitor methods (task 20).  The per-run
#: ``method_code_sha256`` covers it too; this binds it in the freeze record.
COMPETITOR_MODULE_PATH = "engine/methods/s9_recovery_competitors.py"


class FreezeGuardError(RuntimeError):
    """The R5 freeze or post-access state is inconsistent."""


class DirtyFreezeStateError(FreezeGuardError):
    """The repository has tracked or S9-relevant untracked changes."""


class PostAccessChangeError(FreezeGuardError):
    """A frozen study changed after confirmatory seeds were accessed."""


@dataclass(frozen=True)
class GitStatusEntry:
    """One parsed ``git status --porcelain -z`` entry."""

    status: str
    path: str

    @property
    def is_untracked(self) -> bool:
        return self.status == "??"

    @property
    def is_ignored(self) -> bool:
        return self.status == "!!"

    @property
    def is_tracked_change(self) -> bool:
        return not self.is_untracked and not self.is_ignored


def _run_git(
    repo_root: str | os.PathLike[str], *args: str, check: bool = True
) -> subprocess.CompletedProcess[str]:
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_root), *args],
            capture_output=True,
            text=True,
            check=False,
        )
    except (OSError, ValueError) as exc:
        raise FreezeGuardError(
            f"could not run git in {repo_root}: {exc}"
        ) from exc
    if check and proc.returncode != 0:
        raise FreezeGuardError(
            f"git {' '.join(args)} failed in {repo_root}: "
            f"{proc.stderr.strip() or proc.stdout.strip()}"
        )
    return proc


def git_status_entries(
    repo_root: str | os.PathLike[str],
) -> tuple[GitStatusEntry, ...]:
    """Return all tracked changes and untracked files (``-uall``)."""
    proc = _run_git(
        repo_root, "status", "--porcelain=v1", "-z", "-uall", check=True
    )
    fields = proc.stdout.split("\0")
    entries: list[GitStatusEntry] = []
    index = 0
    while index < len(fields):
        field = fields[index]
        if not field:
            index += 1
            continue
        if len(field) < 4:
            raise FreezeGuardError(f"unrecognised git status entry: {field!r}")
        status = field[:2]
        path = field[3:]
        entries.append(GitStatusEntry(status=status, path=path))
        # In -z format a rename/copy has the destination in this field and
        # the source in the following NUL-separated field.
        if "R" in status or "C" in status:
            index += 2
        else:
            index += 1
    return tuple(entries)


def tracked_modifications(
    repo_root: str | os.PathLike[str],
) -> tuple[GitStatusEntry, ...]:
    """Every staged/unstaged tracked change anywhere in the repository."""
    return tuple(
        entry for entry in git_status_entries(repo_root) if entry.is_tracked_change
    )


def _lexical_under(path: str, root: str) -> bool:
    return path == root or path.startswith(root.rstrip("/") + "/")


def _resolved_under(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


def untracked_s9_violations(
    repo_root: str | os.PathLike[str],
) -> tuple[GitStatusEntry, ...]:
    """Untracked files that the path-scoped freeze guard must reject."""
    root = Path(repo_root).resolve()
    relevant_roots = tuple(
        (root / relative).resolve() for relative in S9_RELEVANT_UNTRACKED_ROOTS
    )
    output_roots = tuple(
        (root / relative).resolve() for relative in S9_OUTPUT_IGNORED_ROOTS
    )
    violations: list[GitStatusEntry] = []
    for entry in git_status_entries(root):
        if not entry.is_untracked:
            continue
        lexical = entry.path
        resolved = (root / entry.path).resolve()
        lexically_relevant = any(
            _lexical_under(lexical, relative)
            for relative in S9_RELEVANT_UNTRACKED_ROOTS
        )
        resolved_relevant = any(
            _resolved_under(resolved, relevant) for relevant in relevant_roots
        )
        lexically_output = any(
            _lexical_under(lexical, relative)
            for relative in S9_OUTPUT_IGNORED_ROOTS
        )
        in_output = any(
            _resolved_under(resolved, output) for output in output_roots
        )
        if lexically_output and in_output:
            # S9 output roots are ignored, including their untracked files.
            # A symlink that escapes the output root is not ignored.
            continue
        if lexically_relevant or resolved_relevant:
            violations.append(entry)
    return tuple(violations)


def dirty_freeze_entries(
    repo_root: str | os.PathLike[str],
) -> tuple[str, ...]:
    """Human-readable list of all clean-freeze violations."""
    problems = [
        f"tracked {entry.status.strip() or entry.status}: {entry.path}"
        for entry in tracked_modifications(repo_root)
    ]
    problems.extend(
        f"untracked S9 path: {entry.path}"
        for entry in untracked_s9_violations(repo_root)
    )
    return tuple(problems)


def assert_clean_for_freeze(
    repo_root: str | os.PathLike[str] = s9_paths.REPO_ROOT,
) -> bool:
    """Fail closed unless the path-scoped freeze state is clean."""
    problems = dirty_freeze_entries(repo_root)
    if problems:
        shown = "; ".join(problems[:12])
        raise DirtyFreezeStateError(
            "R5 freeze requires a clean, real code commit; found "
            f"{len(problems)} change(s): {shown}"
        )
    return True


def is_clean_for_freeze(
    repo_root: str | os.PathLike[str] = s9_paths.REPO_ROOT,
) -> bool:
    """Boolean form of the clean-freeze check (no exception)."""
    return not dirty_freeze_entries(repo_root)


def git_head_commit(
    repo_root: str | os.PathLike[str] = s9_paths.REPO_ROOT,
) -> str:
    """Return the real HEAD commit; ``uncommitted`` is never acceptable."""
    proc = _run_git(repo_root, "rev-parse", "HEAD", check=True)
    commit = proc.stdout.strip()
    if not commit or commit == "uncommitted":
        raise FreezeGuardError("freeze requires a real git commit, not 'uncommitted'")
    return commit


def v2_names_competitors(v2_data: Mapping[str, Any]) -> bool:
    """True when approved v2 carries competitor methods or their code hashes."""
    return bool(
        v2_data.get("competitor_method_code_hashes")
        or v2_data.get("competitor_methods")
    )


def assert_competitor_module_bound(
    method_code_hashes: Mapping[str, str],
    *,
    repo_root: str | os.PathLike[str] = s9_paths.REPO_ROOT,
) -> bool:
    """Require ``s9_recovery_competitors.py`` in the frozen method hashes.

    The entry must exist and equal the file's current SHA-256, so a freeze
    that omits the competitor module, or records a stale hash, is refused.
    """
    repo = Path(repo_root)
    recorded = None
    for key, digest in method_code_hashes.items():
        normalized = str(key).replace("\\", "/")
        if normalized == COMPETITOR_MODULE_PATH or normalized.endswith(
            "/" + COMPETITOR_MODULE_PATH
        ):
            recorded = digest
            break
    if recorded is None:
        raise FreezeGuardError(
            f"freeze method_code_hashes must bind {COMPETITOR_MODULE_PATH} "
            "when the approved v2 names competitor methods"
        )
    module_file = repo / COMPETITOR_MODULE_PATH
    if not module_file.is_file():
        raise FreezeGuardError(f"competitor module is missing: {module_file}")
    if sha256_file(module_file) != recorded:
        raise FreezeGuardError(
            f"{COMPETITOR_MODULE_PATH} hash differs from the freeze record"
        )
    return True


def write_freeze_record(
    *,
    selected_method_id: str,
    pseudocode_version: str,
    config_hashes: Mapping[str, str],
    method_code_hashes: Mapping[str, str],
    analysis_script_hashes: Mapping[str, str],
    exact_grid: Any,
    primary_family: Any,
    success_rule: Any,
    recovery_plan: Any,
    first_confirmatory_access_date: str | None = None,
    spec_dir: str | os.PathLike[str] | None = None,
    results_dir: str | os.PathLike[str] | None = None,
    repo_root: str | os.PathLike[str] | None = None,
    path: str | os.PathLike[str] | None = None,
    require_clean: bool = True,
    extra_fields: Mapping[str, Any] | None = None,
) -> Path:
    """Write the post-C freeze record, refusing dirty or inconsistent state.

    ``extra_fields`` adds provenance keys (for example the rolling selection
    artifact path/hash) that the design requires in the record.  It may not
    override a required field or carry the record's own hash.
    """
    repo = Path(repo_root) if repo_root is not None else s9_paths.REPO_ROOT
    spec = (
        Path(spec_dir)
        if spec_dir is not None
        else s9_paths.REPO_ROOT
        / ".kiro"
        / "specs"
        / "s9-static-formation-recovery-v4"
    )
    results = (
        Path(results_dir) if results_dir is not None else s9_paths.RESULTS_V4_DIR
    )
    if require_clean:
        assert_clean_for_freeze(repo)

    v1 = load_v1(spec_dir=spec)
    v2 = load_v2(spec_dir=spec, v1_sha256=v1.sha256)
    assert_v2_allows_confirmation(v2.data)
    if v2_names_competitors(v2.data):
        assert_competitor_module_bound(method_code_hashes, repo_root=repo)
    target = Path(path) if path is not None else results / FREEZE_RECORD_FILENAME
    declared = Path(str(v2.data["freeze_record_path"]))
    if declared.is_absolute():
        if target.resolve() != declared.resolve():
            raise FreezeGuardError(
                f"freeze path {target} does not match v2 freeze_record_path "
                f"{declared}"
            )
    elif declared.name != target.name:
        raise FreezeGuardError(
            f"freeze path {target} does not match v2 freeze_record_path "
            f"{declared}"
        )

    commit = git_head_commit(repo)
    record = {
        "selected_method_id": selected_method_id,
        "pseudocode_version": pseudocode_version,
        "code_git_commit": commit,
        "amendment_freeze_sha256": v2.sha256,
        "config_hashes": dict(config_hashes),
        "method_code_hashes": dict(method_code_hashes),
        "analysis_script_hashes": dict(analysis_script_hashes),
        "exact_grid": exact_grid,
        "primary_family": primary_family,
        "success_rule": success_rule,
        "recovery_plan": recovery_plan,
        "first_confirmatory_access_date": (
            first_confirmatory_access_date
            or datetime.now(timezone.utc).date().isoformat()
        ),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    if extra_fields:
        clash = sorted(set(extra_fields) & set(record))
        if clash:
            raise FreezeGuardError(
                f"extra_fields may not override required fields: {clash}"
            )
        record.update(dict(extra_fields))
    validate_freeze_record(record, v2_sha256=v2.sha256)
    return s9_paths.atomic_write_json(
        target,
        record,
        role="confirmatory",
        confirmatory_root=results,
        overwrite=False,
    )


def _resolve_hashed_path(repo: Path, recorded: str) -> Path:
    candidate = Path(recorded)
    if candidate.is_absolute():
        return candidate
    repo_candidate = repo / candidate
    if repo_candidate.exists():
        return repo_candidate
    cwd_candidate = Path.cwd() / candidate
    if cwd_candidate.exists():
        return cwd_candidate
    return repo_candidate


def verify_frozen_code(
    freeze_record: Mapping[str, Any],
    *,
    repo_root: str | os.PathLike[str] = s9_paths.REPO_ROOT,
    v2_data: Mapping[str, Any] | None = None,
) -> bool:
    """Recompute config/method/analysis hashes named by the freeze record.

    When ``v2_data`` (the approved v2) names competitor methods, the frozen
    method hashes must also bind the competitor module (task 20).
    """
    repo = Path(repo_root).resolve()
    if v2_data is not None and v2_names_competitors(v2_data):
        method_hashes = freeze_record.get("method_code_hashes")
        if isinstance(method_hashes, Mapping):
            try:
                assert_competitor_module_bound(method_hashes, repo_root=repo)
            except FreezeGuardError as exc:
                raise PostAccessChangeError(str(exc)) from exc
    for field in (
        "config_hashes",
        "method_code_hashes",
        "analysis_script_hashes",
    ):
        mapping = freeze_record.get(field)
        if not isinstance(mapping, Mapping) or not mapping:
            raise PostAccessChangeError(
                f"freeze record is missing {field}; cannot verify frozen code"
            )
        for recorded_path, expected in mapping.items():
            actual_path = _resolve_hashed_path(repo, str(recorded_path))
            if not actual_path.is_file():
                raise PostAccessChangeError(
                    f"frozen file is missing after freeze: {recorded_path}"
                )
            actual = sha256_file(actual_path)
            if actual != expected:
                raise PostAccessChangeError(
                    f"post-freeze edit detected in {field}: {recorded_path}"
                )
    return True


def load_access_record(
    path: str | os.PathLike[str],
) -> dict[str, Any]:
    """Load a confirmatory access ledger."""
    access_path = Path(path)
    if not access_path.is_file():
        raise PostAccessChangeError(
            f"confirmatory access record is missing: {access_path}"
        )
    try:
        payload = json.loads(access_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PostAccessChangeError(
            f"invalid access record {access_path}: {exc}"
        ) from exc
    if not isinstance(payload, Mapping):
        raise PostAccessChangeError("access record must be a JSON object")
    return dict(payload)


def _validate_access_role(role: str, seeds: Sequence[int]) -> str:
    role_name = canonical_role(role)
    if role_name not in {"confirmatory", "recovery"}:
        raise SeedGuardError(
            f"access ledger is only for confirmatory/recovery seeds: {role!r}"
        )
    validate_exact_seed_list(seeds, role_name)
    return role_name


def register_seed_access(
    *,
    role: str,
    seeds: Sequence[int],
    results_dir: str | os.PathLike[str] | None = None,
    freeze_record_path: str | os.PathLike[str] | None = None,
    access_path: str | os.PathLike[str] | None = None,
    repo_root: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Record first access, or verify an identical same-freeze resume.

    A different freeze hash, study fingerprint, or seed range for an already
    accessed role is refused. This is the R2.7/R13.10 post-access guard.
    """
    del repo_root  # the freeze record is the authoritative study identity
    results = (
        Path(results_dir) if results_dir is not None else s9_paths.RESULTS_V4_DIR
    )
    freeze_path = (
        Path(freeze_record_path)
        if freeze_record_path is not None
        else results / FREEZE_RECORD_FILENAME
    )
    access = (
        Path(access_path)
        if access_path is not None
        else results / CONFIRMATORY_ACCESS_FILENAME
    )
    role_name = _validate_access_role(role, seeds)
    freeze = load_freeze_record(freeze_path)
    freeze_hash = freeze_record_sha256(freeze_path)
    fingerprint = compute_freeze_fingerprint(freeze)
    seed_hash = seed_set_hash(seeds)
    seed_range = [min(seeds), max(seeds)]

    if access.is_file():
        payload = load_access_record(access)
        if payload.get("freeze_record_sha256") != freeze_hash:
            raise PostAccessChangeError(
                "freeze record changed after confirmatory access; "
                "re-running the same seeds is refused"
            )
        if payload.get("amendment_freeze_sha256") != freeze.get(
            "amendment_freeze_sha256"
        ):
            raise PostAccessChangeError(
                "v2 amendment changed after confirmatory access"
            )
        accesses = payload.get("accesses")
        if not isinstance(accesses, dict):
            raise PostAccessChangeError("access record has no accesses map")
        existing = accesses.get(role_name)
        if existing is not None:
            if (
                existing.get("seed_set_sha256") != seed_hash
                or existing.get("seed_range") != seed_range
                or existing.get("freeze_record_sha256") != freeze_hash
                or existing.get("study_fingerprint") != fingerprint
            ):
                raise PostAccessChangeError(
                    f"{role_name} seeds were already accessed under a "
                    "different freeze/range; a new amendment and fresh "
                    "seed range are required"
                )
            return payload
    else:
        payload = {
            "freeze_record_sha256": freeze_hash,
            "amendment_freeze_sha256": freeze.get("amendment_freeze_sha256"),
            "code_git_commit": freeze.get("code_git_commit"),
            "accesses": {},
        }

    payload["accesses"][role_name] = {
        "seed_range": seed_range,
        "seed_count": len(seeds),
        "seed_set_sha256": seed_hash,
        "freeze_record_sha256": freeze_hash,
        "study_fingerprint": fingerprint,
        "first_access_utc": datetime.now(timezone.utc).isoformat(),
    }
    s9_paths.atomic_write_json(
        access,
        payload,
        role="confirmatory",
        confirmatory_root=results,
        overwrite=access.is_file(),
    )
    return payload


def assert_post_access_unchanged(
    *,
    role: str,
    seeds: Sequence[int],
    results_dir: str | os.PathLike[str] | None = None,
    freeze_record_path: str | os.PathLike[str] | None = None,
    access_path: str | os.PathLike[str] | None = None,
    v2_path: str | os.PathLike[str] | None = None,
    spec_dir: str | os.PathLike[str] | None = None,
    repo_root: str | os.PathLike[str] | None = None,
) -> bool:
    """Refuse a changed freeze, v2, seed range, or frozen code after access."""
    results = (
        Path(results_dir) if results_dir is not None else s9_paths.RESULTS_V4_DIR
    )
    repo = Path(repo_root) if repo_root is not None else s9_paths.REPO_ROOT
    freeze_path = (
        Path(freeze_record_path)
        if freeze_record_path is not None
        else results / FREEZE_RECORD_FILENAME
    )
    access = (
        Path(access_path)
        if access_path is not None
        else results / CONFIRMATORY_ACCESS_FILENAME
    )
    if v2_path is None:
        candidate_v2 = (
            Path(spec_dir) if spec_dir is not None else SPEC_DIR
        ) / AMENDMENT_V2_FILENAME
        if candidate_v2.is_file():
            v2_path = candidate_v2
    role_name = _validate_access_role(role, seeds)
    payload = load_access_record(access)
    freeze = load_freeze_record(freeze_path)
    actual_freeze_hash = freeze_record_sha256(freeze_path)
    fingerprint = compute_freeze_fingerprint(freeze)

    if payload.get("freeze_record_sha256") != actual_freeze_hash:
        raise PostAccessChangeError(
            "freeze record changed after confirmatory access; "
            "re-running the same seeds is refused"
        )
    if payload.get("amendment_freeze_sha256") != freeze.get(
        "amendment_freeze_sha256"
    ):
        raise PostAccessChangeError("v2 amendment changed after access")
    if payload.get("code_git_commit") != freeze.get("code_git_commit"):
        raise PostAccessChangeError("frozen code commit changed after access")

    accesses = payload.get("accesses")
    if not isinstance(accesses, Mapping) or role_name not in accesses:
        raise PostAccessChangeError(
            f"no prior {role_name} access is recorded; use register_seed_access"
        )
    entry = accesses[role_name]
    if not isinstance(entry, Mapping):
        raise PostAccessChangeError("invalid access entry")
    if (
        entry.get("seed_set_sha256") != seed_set_hash(seeds)
        or entry.get("seed_range") != [min(seeds), max(seeds)]
        or entry.get("freeze_record_sha256") != actual_freeze_hash
        or entry.get("study_fingerprint") != fingerprint
    ):
        raise PostAccessChangeError(
            "seed range or frozen study changed after access; "
            "re-running the same seeds is refused"
        )

    if v2_path is not None:
        if sha256_file(v2_path) != freeze.get("amendment_freeze_sha256"):
            raise PostAccessChangeError(
                "v2 amendment was edited after freeze; a new amendment "
                "and fresh seed range are required"
            )
    verify_frozen_code(freeze, repo_root=repo)
    return True


# Descriptive alias used by runner checks.
assert_no_post_freeze_edits = assert_post_access_unchanged


# Compatibility aliases used by runner/tests.
assert_clean_tree = assert_clean_for_freeze
clean_freeze_guard = assert_clean_for_freeze
write_freeze = write_freeze_record
assert_no_post_access_changes = assert_post_access_unchanged
assert_post_access = assert_post_access_unchanged