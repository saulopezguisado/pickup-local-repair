"""S10 start-up sequence (design "Runner"; R1.6 to R1.12, R2, R4.3, R4.6, R15.3, R16.x).

Order, all before any write (a refusal leaves no file behind):

1. start method ``spawn`` (set with ``force=True``, then asserted);
2. ``S9-Static-Main`` resolves to ``engine.methods.s9_b3_repair_fallback:match`` (R4.3);
3. Rolling constants and the selection file hashes (R4.6);
4. frozen parent check (R1.6, R1.7);
5. amendment checks (V1 chain; for ``final`` also V2);
6. seed guard;
7. test gate (R1.11);
8. for ``final``: freeze record and tree check (R2.10, R2.11, R16.9). A first launch of
   ``freeze-and-final`` has no record yet; it passes the clean freeze check instead and
   the caller writes the record.

A refusal raises :class:`StartupRefusal` with the design's exit code. The caller prints
it and exits; nothing here writes a file. :func:`write_v1_lock` is the caller's first
write, after this function returns.
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from evaluation.s10 import constants as C
from evaluation.s10.guards import amendments as am
from evaluation.s10.guards import freeze as freeze_guard
from evaluation.s10.guards import frozen as frozen_guard
from evaluation.s10.guards import seeds as seed_guard
from evaluation.s10.guards.test_gate import GateResult, run_gate

__all__ = [
    "StartupRefusal",
    "StartupResult",
    "STATIC_MAIN_TARGET",
    "ROLLING_H_MINUTES",
    "ROLLING_DELTA_MINUTES",
    "ROLLING_SELECTED_CONSTANTS_SHA256",
    "ROLLING_SELECTION_FILE_SHA256",
    "check_spawn",
    "check_static_main_target",
    "check_rolling",
    "run_startup",
]

STATIC_MAIN_TARGET = "engine.methods.s9_b3_repair_fallback:match"
ROLLING_H_MINUTES = 120
ROLLING_DELTA_MINUTES = 30
ROLLING_SELECTED_CONSTANTS_SHA256 = "3d668937acbbb8014266506add7f59a2c813d101d66f0354cd3b661c3ee30c9b"
ROLLING_SELECTION_FILE_SHA256 = "cba6c549f743fc9398c9d20c0ef8d17c8381471c5b9a41c761010a7a5649eb38"
ROLLING_SELECTION_REL = "evaluation/s9_development/rolling_selection.json"


class StartupRefusal(RuntimeError):
    """A start-up check refused the run. ``exit_code`` is the design's exit code."""

    def __init__(self, exit_code: int, message: str, paths: Sequence[str] = ()) -> None:
        self.exit_code = exit_code
        self.paths = tuple(paths)
        text = message if not self.paths else message + "\n" + "\n".join(self.paths)
        super().__init__(text)


@dataclass
class StartupResult:
    run_type: str
    v1_state: am.V1State
    v2: dict[str, Any] | None = None
    v2_sha256: str | None = None
    seed_lists: dict[str, tuple[int, ...]] = field(default_factory=dict)
    seed_list_sha256: dict[str, str] = field(default_factory=dict)
    gate: GateResult | None = None
    needs_freeze_record: bool = False

    @property
    def needs_lock_write(self) -> bool:
        return self.v1_state.needs_lock_write


# ------------------------------------------------------------------ single checks


def check_spawn(
    *,
    set_start_method: Callable[..., Any] | None = None,
    get_start_method: Callable[..., str] | None = None,
) -> None:
    setter = set_start_method or multiprocessing.set_start_method
    getter = get_start_method or multiprocessing.get_start_method
    try:
        setter("spawn", force=True)
    except (RuntimeError, ValueError) as exc:
        raise StartupRefusal(C.EXIT_GUARD, f"cannot set the start method to spawn: {exc}") from exc
    current = getter()
    if current != "spawn":
        raise StartupRefusal(C.EXIT_GUARD, f"start method is {current!r}, not 'spawn' (design P2)")


def check_static_main_target() -> None:
    from engine.methods import registry  # inside the function: engine submodule (import rule F7)

    target = str(getattr(registry, "_METHOD_TARGETS", {}).get("S9-Static-Main", ""))
    if target != STATIC_MAIN_TARGET:
        raise StartupRefusal(
            C.EXIT_GUARD,
            f"S9-Static-Main resolves to {target!r}, not {STATIC_MAIN_TARGET!r} (R4.3)",
        )


def _constants_sha256(h: int, delta: int) -> str:
    payload = json.dumps(
        {"SELECTED_DELTA_MINUTES": delta, "SELECTED_H_MINUTES": h},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def check_rolling(repo_root: str | Path = C.REPO_ROOT) -> None:
    """R4.6: constants 120 and 30, the constants hash, and the selection file hash."""
    from engine.methods import s9_recovery_competitors as competitors

    h = getattr(competitors, "SELECTED_H_MINUTES", None)
    delta = getattr(competitors, "SELECTED_DELTA_MINUTES", None)
    if h != ROLLING_H_MINUTES or delta != ROLLING_DELTA_MINUTES or isinstance(h, bool):
        raise StartupRefusal(
            C.EXIT_GUARD,
            f"Rolling constants are H={h!r}, Delta={delta!r}, not "
            f"{ROLLING_H_MINUTES} and {ROLLING_DELTA_MINUTES} (R4.6)",
        )
    if _constants_sha256(h, delta) != ROLLING_SELECTED_CONSTANTS_SHA256:
        raise StartupRefusal(C.EXIT_GUARD, "Rolling constants hash differs from the registered value (R4.6)")
    path = Path(repo_root) / ROLLING_SELECTION_REL
    if not path.is_file():
        raise StartupRefusal(C.EXIT_GUARD, f"Rolling selection file is missing: {path} (R4.6)")
    if am.sha256_path(path) != ROLLING_SELECTION_FILE_SHA256:
        raise StartupRefusal(C.EXIT_GUARD, f"Rolling selection file hash differs: {path} (R4.6)")
    try:
        recorded = json.loads(path.read_text(encoding="utf-8")).get("selected_constants_sha256")
    except (OSError, ValueError, AttributeError):
        recorded = None
    if recorded != ROLLING_SELECTED_CONSTANTS_SHA256:
        raise StartupRefusal(C.EXIT_GUARD, "Rolling selection file names a different constants hash (R4.6)")


# ------------------------------------------------------------------ the sequence


def run_startup(
    run_type: str,
    seed_lists: Mapping[str, Any],
    *,
    repo_root: str | Path = C.REPO_ROOT,
    spec_dir: str | Path | None = None,
    lock_path: str | Path | None = None,
    development_root: str | Path = C.DEVELOPMENT_ROOT,
    results_root: str | Path = C.RESULTS_ROOT,
    frozen_commit: str = C.FROZEN_COMMIT,
    start_commit: str = C.START_COMMIT,
    gate: Callable[[], GateResult] = run_gate,
    first_final_launch: bool = False,
) -> StartupResult:
    """Run every check in the design's order. Writes nothing."""
    if run_type not in seed_guard.RUN_TYPES:
        raise StartupRefusal(C.EXIT_GUARD, f"unknown run type: {run_type!r}")
    repo = Path(repo_root)
    spec = Path(spec_dir) if spec_dir is not None else repo / C.SPEC_DIR_REL
    lock = Path(lock_path) if lock_path is not None else repo / C.V1_LOCK_REL

    check_spawn()
    check_static_main_target()
    check_rolling(repo)

    try:
        differences = frozen_guard.find_differences(repo, frozen_commit, start_commit)
    except frozen_guard.GitUnavailableError as exc:
        raise StartupRefusal(C.EXIT_GIT, f"git unavailable: {exc}") from exc
    if differences:
        raise StartupRefusal(C.EXIT_GUARD, "frozen parent files differ (R1.6, R1.7):", differences)

    try:
        v1_state = am.check_v1(spec, lock)
        v2: dict[str, Any] | None = None
        v2_sha: str | None = None
        final_n: dict[str, int] | None = None
        if run_type == "final":
            v2, v2_sha = am.load_v2(spec)
            am.validate_v2(v2, v1_state, repo_root=repo, development_root=development_root)
            final_n = am.final_seed_counts(v2)
    except am.AmendmentError as exc:
        raise StartupRefusal(C.EXIT_GUARD, f"amendment check failed: {exc}") from exc

    try:
        checked = seed_guard.validate_cell_seed_lists(run_type, seed_lists, final_n_by_cell=final_n)
    except seed_guard.SeedGuardError as exc:
        raise StartupRefusal(C.EXIT_GUARD, f"seed guard refused the run: {exc}") from exc

    gate_result = gate()
    if not gate_result.ok:
        raise StartupRefusal(C.EXIT_TEST_GATE, f"test gate failed: {gate_result.message}")

    needs_record = False
    if run_type == "final":
        record_file = Path(results_root) / freeze_guard.FREEZE_RECORD_FILENAME
        try:
            if record_file.is_file():
                freeze_guard.assert_tree_matches_freeze(record_file, repo_root=repo, spec_dir=spec)
            elif first_final_launch:
                freeze_guard.assert_clean_for_freeze(repo)
                needs_record = True
            else:
                raise freeze_guard.FreezeRecordError(
                    f"no S10_Freeze_Record exists, so final seeds may not be accessed: {record_file} (R2.10)"
                )
        except freeze_guard.DirtyFreezeError as exc:
            raise StartupRefusal(C.EXIT_GUARD, "freeze refused:", exc.problems) from exc
        except freeze_guard.FreezeGuardError as exc:
            raise StartupRefusal(C.EXIT_GUARD, str(exc)) from exc
        except frozen_guard.GitUnavailableError as exc:
            raise StartupRefusal(C.EXIT_GIT, f"git unavailable: {exc}") from exc

    return StartupResult(
        run_type=run_type,
        v1_state=v1_state,
        v2=v2,
        v2_sha256=v2_sha,
        seed_lists=checked,
        seed_list_sha256={cell: seed_guard.seed_list_hash(s) for cell, s in checked.items()},
        gate=gate_result,
        needs_freeze_record=needs_record,
    )
