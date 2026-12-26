"""Amendment guard (design P4; R3.1, R8.10, R15.3, R16.1 to R16.4, R16.7, R16.13).

V1 is the approved design. Its first SHA-256 is the first entry of an append-only
chain in ``evaluation/s10_development/amendment_v1_lock.json``. A successor
(``amendment_s10_v1b.json``, ``v1c``, ...) is accepted only when it names the
SHA-256 of the chain head, carries the same approval, states a ``reason`` and
``performance_independent: true``, and changes no key except ``counter_definitions``
(plus its own bookkeeping keys). Any other change refuses every development run.

V2 is validated here and is immutable by hash (its SHA-256 goes into the freeze
record). Nothing in this module writes except :func:`write_v1_lock`.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from evaluation.s10 import constants as C
from evaluation.s10.guards import paths as s10_paths
from evaluation.s10.guards.seeds import VALID_FINAL_N, extension_seeds_for

__all__ = [
    "AmendmentError",
    "APPROVER_D16",
    "APPROVERS",
    "S9_PARENT_SHA256",
    "V1_REQUIRED_KEYS",
    "V1_SUCCESSOR_BOOKKEEPING_KEYS",
    "V2_FORBIDDEN_KEYS",
    "V1State",
    "sha256_bytes",
    "sha256_path",
    "validate_v1_data",
    "validate_successor",
    "check_v1",
    "write_v1_lock",
    "load_v2",
    "validate_v2",
    "check_v2_unchanged",
    "timeouts_by_cell",
]

APPROVER_D16 = "Saul, delegated to the CTO agent by written delegation of 2026-12-10"
APPROVERS = frozenset({APPROVER_D16, "Saul"})

#: R16.1: the S9 amendments V1 builds on.
S9_PARENT_SHA256: dict[str, str] = {
    "amendment_freeze.json": "1e845d5538606d678b2cb4501115ae564c741da654b1f9c46898ec3971f669e0",
    "amendment_recovery_v2.json": "76f3faf75b8e30a60640d864846e42cc5dd93818910f70e040998a2e9a1bb190",
}

#: R16.1 / design "Amendment files": what V1 must record.
V1_REQUIRED_KEYS: tuple[str, ...] = (
    "status",
    "approved_by",
    "approval_date",
    "parent_amendment_sha256",
    "cells",
    "methods_by_cell",
    "seeds",
    "metrics",
    "cell_families",
    "reliability_threshold",
    "evidence_labels",
    "counter_definitions",
    "placement",
    "arrivals",
    "output_roots",
)

#: Keys a successor may change besides ``counter_definitions``.
V1_SUCCESSOR_BOOKKEEPING_KEYS = frozenset(
    {
        "previous_v1_sha256",
        "reason",
        "performance_independent",
        "approval_date",
        "approved_by",
        "status",
        "version",
    }
)

#: V2 may not carry any of these (R16.2, design P4): they would redefine a V1 value.
V2_FORBIDDEN_KEYS = frozenset(
    {
        "cells",
        "methods_by_cell",
        "methods",
        "seeds",
        "metrics",
        "cell_families",
        "families",
        "reliability_threshold",
        "evidence_labels",
        "counter_definitions",
        "placement",
        "arrivals",
        "output_roots",
        "reading_rules",
        "default_timeout_s",
        "loop_order",
        "worker_model",
    }
)
_V2_NOT_REDEFINING = frozenset({"status", "approved_by", "approval_date"})

V1_FILENAME = Path(C.AMENDMENT_V1_REL).name
V2_FILENAME = Path(C.AMENDMENT_V2_REL).name
_SUCCESSOR_RE = re.compile(r"^amendment_s10_v1([b-z])\.json$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_MISSING = object()


class AmendmentError(ValueError):
    """An amendment is missing, unapproved, changed or inconsistent."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_path(path: str | Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def _load_json_object(path: Path) -> tuple[dict[str, Any], str]:
    if not path.is_file():
        raise AmendmentError(f"amendment file is missing: {path}")
    raw = path.read_bytes()
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AmendmentError(f"amendment is not valid JSON: {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise AmendmentError(f"amendment must be a JSON object: {path}")
    return data, sha256_bytes(raw)


def _collect_hashes(value: Any) -> set[str]:
    if isinstance(value, str):
        return {value}
    if isinstance(value, Mapping):
        return set().union(*(_collect_hashes(v) for v in value.values())) if value else set()
    if isinstance(value, (list, tuple)):
        return set().union(*(_collect_hashes(v) for v in value)) if value else set()
    return set()


def _check_approval(data: Mapping[str, Any], label: str) -> None:
    if data.get("status") != "approved":
        raise AmendmentError(f"{label} is not approved (status={data.get('status')!r})")
    if data.get("approved_by") not in APPROVERS:
        raise AmendmentError(
            f"{label} approved_by must be {APPROVER_D16!r} or 'Saul', got {data.get('approved_by')!r}"
        )
    date = data.get("approval_date")
    if not isinstance(date, str) or not date.strip():
        raise AmendmentError(f"{label} has no approval_date")


# --------------------------------------------------------------------------- V1


def validate_v1_data(data: Mapping[str, Any]) -> None:
    """R16.1: approved, approver rule, date, both S9 parent hashes, required keys."""
    _check_approval(data, "V1")
    missing = [k for k in V1_REQUIRED_KEYS if k not in data]
    if missing:
        raise AmendmentError(f"V1 is missing required key(s): {missing}")
    parents = _collect_hashes(data["parent_amendment_sha256"])
    for name, digest in S9_PARENT_SHA256.items():
        if digest not in parents:
            raise AmendmentError(f"V1 parent_amendment_sha256 lacks the hash of {name}")


def validate_successor(
    data: Mapping[str, Any], prev: Mapping[str, Any], prev_sha256: str, label: str
) -> None:
    """A successor changes only ``counter_definitions`` (R15.3, R16.3)."""
    _check_approval(data, label)
    if data.get("previous_v1_sha256") != prev_sha256:
        raise AmendmentError(f"{label} does not name the chain head hash {prev_sha256}")
    reason = data.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        raise AmendmentError(f"{label} has no reason")
    if data.get("performance_independent") is not True:
        raise AmendmentError(f"{label} must state performance_independent: true")
    cds = data.get("counter_definitions")
    if not isinstance(cds, (Mapping, list)) or not cds:
        raise AmendmentError(f"{label} has no counter_definitions")
    for key in sorted(set(data) | set(prev)):
        if key == "counter_definitions" or key in V1_SUCCESSOR_BOOKKEEPING_KEYS:
            continue
        if data.get(key, _MISSING) != prev.get(key, _MISSING):
            raise AmendmentError(
                f"{label} changes {key!r}; only counter_definitions may change after V1 (R15.9)"
            )


@dataclass
class V1State:
    """The verified V1 chain. ``pending`` are valid successors not yet in the lock."""

    chain: list[dict[str, Any]]
    head_data: dict[str, Any]
    head_sha256: str
    first_sha256: str
    pending: list[dict[str, Any]] = field(default_factory=list)
    lock_exists: bool = False

    @property
    def needs_lock_write(self) -> bool:
        return (not self.lock_exists) or bool(self.pending)

    @property
    def full_chain(self) -> list[dict[str, Any]]:
        return [*self.chain, *self.pending]


def check_v1(
    spec_dir: str | Path = Path(C.REPO_ROOT) / C.SPEC_DIR_REL,
    lock_path: str | Path = C.REPO_ROOT / C.V1_LOCK_REL,
) -> V1State:
    """Verify V1, its lock and every successor; read-only."""
    spec = Path(spec_dir)
    v1_path = spec / V1_FILENAME
    v1_data, v1_sha = _load_json_object(v1_path)
    validate_v1_data(v1_data)

    stray = sorted(
        p.name
        for p in spec.glob("amendment_s10_v1*.json")
        if p.name != V1_FILENAME and not _SUCCESSOR_RE.match(p.name)
    )
    if stray:
        raise AmendmentError(f"unrecognised V1 successor file name(s): {stray}")
    letters = sorted(_SUCCESSOR_RE.match(p.name).group(1) for p in spec.glob("amendment_s10_v1[b-z].json"))
    expected_letters = [chr(ord("b") + i) for i in range(len(letters))]
    if letters != expected_letters:
        raise AmendmentError(f"V1 successors must be consecutive from 'b', found {letters}")

    entries: list[dict[str, Any]] = [
        {"index": 0, "file": V1_FILENAME, "sha256": v1_sha, "previous_sha256": None}
    ]
    prev_data, prev_sha = v1_data, v1_sha
    for i, letter in enumerate(letters, start=1):
        name = f"amendment_s10_v1{letter}.json"
        data, sha = _load_json_object(spec / name)
        validate_successor(data, prev_data, prev_sha, name)
        entries.append({"index": i, "file": name, "sha256": sha, "previous_sha256": prev_sha})
        prev_data, prev_sha = data, sha

    lock = Path(lock_path)
    recorded: list[dict[str, Any]] = []
    if lock.is_file():
        try:
            payload = json.loads(lock.read_text(encoding="utf-8"))
            recorded = list(payload["chain"])
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise AmendmentError(f"V1 lock is unreadable: {lock}: {exc}") from exc
        if not recorded:
            raise AmendmentError("V1 lock has an empty chain")
        if len(recorded) > len(entries):
            raise AmendmentError("V1 lock lists a successor whose file is missing (R16.3)")
        for have, want in zip(recorded, entries):
            if have.get("file") != want["file"] or have.get("sha256") != want["sha256"]:
                if have.get("index") == 0:
                    raise AmendmentError(
                        "V1 changed after the first development run: its SHA-256 differs from the "
                        "first entry of the lock (R15.3, R16.3)"
                    )
                raise AmendmentError(
                    f"V1 successor {have.get('file')!r} differs from the lock (R16.3)"
                )
    return V1State(
        chain=[dict(r) for r in recorded],
        head_data=dict(prev_data),
        head_sha256=prev_sha,
        first_sha256=v1_sha,
        pending=entries[len(recorded) :],
        lock_exists=lock.is_file(),
    )


def write_v1_lock(
    state: V1State,
    lock_path: str | Path = C.REPO_ROOT / C.V1_LOCK_REL,
    *,
    now: datetime | None = None,
    development_root: str | Path = C.DEVELOPMENT_ROOT,
    results_root: str | Path = C.RESULTS_ROOT,
) -> Path | None:
    """Create the lock (first entry = V1 hash) or append pending successors.

    The first entry is never rewritten. Returns ``None`` when nothing is pending.
    """
    if not state.needs_lock_write:
        return None
    stamp = (now or datetime.now(timezone.utc)).isoformat()
    chain = [dict(e) for e in state.chain]
    for entry in state.pending:
        chain.append({**entry, "recorded_utc": stamp})
    payload = {"schema": "s10_v1_lock_v1", "chain": chain}
    return s10_paths.atomic_write_json(
        lock_path,
        payload,
        overwrite=state.lock_exists,
        development_root=development_root,
        results_root=results_root,
    )


# --------------------------------------------------------------------------- V2


def load_v2(spec_dir: str | Path = Path(C.REPO_ROOT) / C.SPEC_DIR_REL) -> tuple[dict[str, Any], str]:
    return _load_json_object(Path(spec_dir) / V2_FILENAME)


def timeouts_by_cell(v2: Mapping[str, Any]) -> dict[str, float]:
    """R8.10: one value per Cell, at least 300, equal for every method of the Cell."""
    raw = v2.get("timeouts_by_cell")
    if not isinstance(raw, Mapping):
        raise AmendmentError("V2 has no timeouts_by_cell")
    unknown = sorted(set(raw) - set(C.CELL_IDS))
    missing = [c for c in C.CELL_IDS if c not in raw]
    if unknown or missing:
        raise AmendmentError(f"V2 timeouts_by_cell: unknown={unknown}, missing={missing}")
    out: dict[str, float] = {}
    for cell, value in raw.items():
        values = list(value.values()) if isinstance(value, Mapping) else [value]
        if not values or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in values):
            raise AmendmentError(f"V2 timeout of {cell} is not a number: {value!r}")
        if len(set(values)) != 1:
            raise AmendmentError(f"V2 timeout of {cell} differs between methods (R8.10)")
        if values[0] < 300:
            raise AmendmentError(f"V2 timeout of {cell} is below 300 s: {values[0]}")
        out[cell] = float(values[0])
    return out


def _run_ids(v2: Mapping[str, Any]) -> list[str]:
    ids: list[str] = []
    for key in ("smoke_run_id", "diagnostic_run_id", "repro_run_id"):
        value = v2.get(key)
        if not isinstance(value, str) or not value:
            raise AmendmentError(f"V2 has no {key}")
        ids.append(value)
    pilots = v2.get("pilot_run_ids")
    pilot_ids = list(pilots.values()) if isinstance(pilots, Mapping) else pilots
    if (
        not isinstance(pilot_ids, list)
        or len(pilot_ids) < 2
        or any(not isinstance(p, str) or not p for p in pilot_ids)
    ):
        raise AmendmentError("V2 pilot_run_ids must name the two pilot runs (A and B)")
    return ids + pilot_ids


def _check_run_complete(dev_root: Path, run_id: str) -> None:
    run_json = dev_root / "runs" / run_id / "run.json"
    if not run_json.is_file():
        raise AmendmentError(f"run id {run_id!r} has no run folder with run.json under {dev_root}")
    try:
        status = json.loads(run_json.read_text(encoding="utf-8")).get("status")
    except (OSError, ValueError, AttributeError) as exc:
        raise AmendmentError(f"run.json of {run_id!r} is unreadable: {exc}") from exc
    if status != "complete":
        raise AmendmentError(f"run {run_id!r} is not complete (status={status!r})")


def validate_v2(
    v2: Mapping[str, Any],
    v1_state: V1State,
    *,
    repo_root: str | Path = C.REPO_ROOT,
    development_root: str | Path = C.DEVELOPMENT_ROOT,
) -> None:
    """Every V2 refusal of the task: approval, V1 link, redefinition, timeouts, runs, files."""
    repo = Path(repo_root)
    dev = Path(development_root)
    _check_approval(v2, "V2")

    if v2.get("v1_sha256") != v1_state.first_sha256:
        raise AmendmentError("V2 does not name the SHA-256 of V1")
    chain = v1_state.full_chain
    if len(chain) > 1 and v2.get("v1_chain_head_sha256") != v1_state.head_sha256:
        raise AmendmentError("V2 does not name the V1 chain head hash")

    redefined = sorted(
        k
        for k in v2
        if k in V2_FORBIDDEN_KEYS or (k in v1_state.head_data and k not in _V2_NOT_REDEFINING)
    )
    if redefined:
        raise AmendmentError(f"V2 redefines V1 value(s): {redefined}")

    timeouts_by_cell(v2)

    identity = v2.get("identity_result")
    if not (identity == "pass" or (isinstance(identity, Mapping) and identity.get("result") == "pass")):
        raise AmendmentError("V2 identity_result is not 'pass' (R9.15, R9.20)")
    if v2.get("repro_result") not in ("pass", "no_difference"):
        raise AmendmentError("V2 repro_result must record a reproduction with no difference (R20.6)")
    for run_id in _run_ids(v2):
        _check_run_complete(dev, run_id)

    if "git_status_at_freeze_request" not in v2 or v2["git_status_at_freeze_request"] is None:
        raise AmendmentError("V2 lacks git_status_at_freeze_request (R16.7)")

    files = v2.get("development_file_sha256")
    if not isinstance(files, Mapping) or not files:
        raise AmendmentError("V2 development_file_sha256 is missing or empty (R16.13)")
    for rel, expected in files.items():
        path = (repo / rel).resolve()
        try:
            path.relative_to(dev.resolve())
        except ValueError as exc:
            raise AmendmentError(f"V2 development file is outside the development root: {rel}") from exc
        if not isinstance(expected, str) or not _HEX64.match(expected):
            raise AmendmentError(f"V2 development file hash is malformed: {rel}")
        if not path.is_file():
            raise AmendmentError(f"V2 development file is missing: {rel}")
        if sha256_path(path) != expected:
            raise AmendmentError(f"V2 development file changed since it was recorded: {rel} (R16.13)")

    _validate_v2_final_seed_counts(v2)


def _validate_v2_final_seed_counts(v2: Mapping[str, Any]) -> dict[str, int]:
    counts = v2.get("n_final_run_seeds_by_cell")
    if not isinstance(counts, Mapping):
        raise AmendmentError("V2 has no n_final_run_seeds_by_cell")
    unknown = sorted(set(counts) - set(C.CELL_IDS))
    missing = [c for c in C.CELL_IDS if c not in counts]
    if unknown or missing:
        raise AmendmentError(f"V2 n_final_run_seeds_by_cell: unknown={unknown}, missing={missing}")
    ext = v2.get("extension_seeds_by_cell", {})
    if not isinstance(ext, Mapping) or set(ext) - set(C.CELL_IDS):
        raise AmendmentError("V2 extension_seeds_by_cell is malformed")
    out: dict[str, int] = {}
    for cell, n in counts.items():
        if isinstance(n, bool) or not isinstance(n, int) or n not in VALID_FINAL_N:
            raise AmendmentError(f"V2 final seed count of {cell} must be 200 or a multiple of 50 up to 600")
        listed = list(ext.get(cell, []))
        if listed != list(extension_seeds_for(n)):
            raise AmendmentError(f"V2 Extension_Seeds of {cell} do not match N={n}")
        out[cell] = n
    return out


def final_seed_counts(v2: Mapping[str, Any]) -> dict[str, int]:
    """N Final_Run_Seeds per Cell as recorded in V2 (validated)."""
    return _validate_v2_final_seed_counts(v2)


def check_v2_unchanged(v2_path: str | Path, expected_sha256: str) -> None:
    """Immutability by hash (R16.3): V2 must still hash to the value in the freeze record."""
    if sha256_path(v2_path) != expected_sha256:
        raise AmendmentError("V2 changed after the freeze record was written (R16.3)")
