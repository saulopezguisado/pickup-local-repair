"""S10 seed guard (design P4; R2.1 to R2.5, R20.4, R20.8).

Every run type accepts exactly one list per Cell. A list is refused when it is a
subset, a superset, a reordering, has a duplicate, or holds a Fixture_Seed, a
Protected_Seed (other than 1500 to 1509 in ``repro``) or any other seed. The
checks run before any write.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from evaluation.s9.seed_guard import (
    canonical_seed_list,
    expand_seed_spec,
    seed_set_hash,
)
from evaluation.s10 import constants as C

__all__ = [
    "SeedGuardError",
    "RUN_TYPES",
    "VALID_FINAL_N",
    "classify_seed",
    "extension_seeds_for",
    "expected_seed_list",
    "validate_seed_list",
    "validate_cell_seed_lists",
    "seed_list_hash",
]


class SeedGuardError(ValueError):
    """A seed list is not the registered list for its run type."""


RUN_TYPES: tuple[str, ...] = ("smoke", "diagnostic", "pilot", "repro", "final")
#: N Final_Run_Seeds per Cell: 200, or a multiple of 50 up to 600 (R12.12, P4).
VALID_FINAL_N: tuple[int, ...] = tuple(range(200, 601, 50))
_EXT_FIRST = C.EXTENSION_SEED_RANGE[0]


def classify_seed(seed: int, *, run_type: str | None = None) -> str:
    """Name the seed population: fixture, protected, repro, registered or other."""
    lo, hi = C.FIXTURE_SEED_RANGE
    if lo <= seed <= hi:
        return "fixture"
    if run_type == "repro" and seed in C.REPRO_SEEDS:
        return "repro"
    for plo, phi in C.PROTECTED_SEED_RANGES:
        if plo <= seed <= phi:
            return "protected"
    return "other"


def extension_seeds_for(final_n: int) -> tuple[int, ...]:
    """Extension_Seeds 1900 to 1900 + N - 201 for a Cell with N Final_Run_Seeds."""
    if isinstance(final_n, bool) or not isinstance(final_n, int) or final_n not in VALID_FINAL_N:
        raise SeedGuardError(
            f"final seed count must be 200 or a multiple of 50 up to 600: {final_n!r}"
        )
    return tuple(range(_EXT_FIRST, _EXT_FIRST + final_n - 200))


def expected_seed_list(run_type: str, *, final_n: int = 200) -> tuple[int, ...]:
    """The one list a run type accepts (``final_n`` matters only for ``final``)."""
    if run_type not in RUN_TYPES:
        raise SeedGuardError(f"unknown run type: {run_type!r}")
    if run_type == "final":
        return tuple(C.FINAL_SEEDS) + extension_seeds_for(final_n)
    if final_n != 200:
        raise SeedGuardError("only a final run has Extension_Seeds")
    return tuple(C.SEEDS_BY_RUN_TYPE[run_type])


def validate_seed_list(
    run_type: str,
    seeds: Any,
    *,
    final_n: int = 200,
    field: str = "seeds",
) -> tuple[int, ...]:
    """Return ``seeds`` as a tuple when it equals the registered list, else raise."""
    expected = expected_seed_list(run_type, final_n=final_n)
    if isinstance(seeds, (str, bytes, Mapping)) or not isinstance(seeds, Sequence):
        raise SeedGuardError(f"{field} must be an explicit list of integers: {seeds!r}")
    try:
        result = expand_seed_spec(list(seeds), field=field)
    except ValueError as exc:  # S9 SeedGuardError derives from ValueError
        raise SeedGuardError(str(exc)) from exc
    if result == expected:
        return result
    kinds = sorted({classify_seed(s, run_type=run_type) for s in result} - {"other", "repro"})
    forbidden = [s for s in result if classify_seed(s, run_type=run_type) in ("fixture", "protected")]
    if forbidden:
        raise SeedGuardError(
            f"{field} for a {run_type} run contains {'/'.join(kinds)} seed(s) "
            f"{sorted(set(forbidden))[:5]}"
        )
    if len(set(result)) != len(result):
        detail = "duplicate seeds"
    elif set(result) == set(expected):
        detail = "the right seeds in the wrong order"
    elif run_type == "final" and final_n == 200 and set(result) > set(expected):
        detail = "Extension_Seeds are not allowed for a Cell whose N is 200"
    else:
        missing = sorted(set(expected) - set(result))
        extra = sorted(set(result) - set(expected))
        detail = f"missing={missing[:5]}, extra={extra[:5]}"
    raise SeedGuardError(
        f"{field} must be exactly the {run_type} list {expected[0]}-{expected[-1]} "
        f"({len(expected)} seeds); {detail}"
    )


def validate_cell_seed_lists(
    run_type: str,
    seed_lists: Mapping[str, Any],
    *,
    final_n_by_cell: Mapping[str, int] | None = None,
) -> dict[str, tuple[int, ...]]:
    """Validate the list of every Cell; one refusal names the Cell."""
    if not seed_lists:
        raise SeedGuardError("no seed list was given")
    out: dict[str, tuple[int, ...]] = {}
    for cell, seeds in seed_lists.items():
        n = 200
        if run_type == "final":
            if final_n_by_cell is None or cell not in final_n_by_cell:
                raise SeedGuardError(f"no recorded final seed count for Cell {cell!r}")
            n = final_n_by_cell[cell]
        try:
            out[cell] = validate_seed_list(run_type, seeds, final_n=n, field=f"{cell}.seeds")
        except SeedGuardError as exc:
            raise SeedGuardError(f"Cell {cell}: {exc}") from exc
    return out


def seed_list_hash(seeds: Sequence[int]) -> str:
    """SHA-256 of the canonical ascending seed list (R2.12)."""
    return seed_set_hash(seeds)


def canonical_list(seeds: Sequence[int]) -> str:
    return canonical_seed_list(seeds)
