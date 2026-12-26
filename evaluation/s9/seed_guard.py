"""S9 seed-role separation, exact configured lists, and protected-seed refusal.

The four seed populations are fixed and disjoint:

* development: 1300-1329 (30 seeds);
* confirmatory static/exact: 1400-1499 (100 seeds);
* recovery: 1500-1699 (200 seeds);
* protected v3 reported ranges: 1000-1099, 1000-1029, and 1100-1299.

A run must use the exact configured list for its role, not a subset or a
reordering. Protected v3 seeds are never valid S9 development, confirmation,
or recovery inputs. Confirmatory and recovery access additionally require the
R5 freeze; this module refuses them when the caller reports no freeze.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from typing import Any

from .config import (
    CONFIRMATORY_SEEDS,
    DEVELOPMENT_SEEDS,
    PROTECTED_V3_SEEDS,
    RECOVERY_SEEDS,
    REPORTED_SEED_RANGES,
    ROLLING_TUNING_SEEDS,
    S9R_COMPETITOR_TUNING_CONFIG_IDS,
    SEED_ROLE_RANGES,
)

__all__ = [
    "SeedGuardError",
    "SeedRoleError",
    "ProtectedSeedError",
    "SEED_ROLE_RANGES",
    "EXACT_SEED_RANGES",
    "DEVELOPMENT_SEEDS",
    "CONFIRMATORY_SEEDS",
    "RECOVERY_SEEDS",
    "REPORTED_SEED_RANGES",
    "PROTECTED_V3_SEEDS",
    "ROLE_ALIASES",
    "canonical_role",
    "expand_seed_spec",
    "seed_spec_bounds",
    "canonical_seed_list",
    "seed_set_hash",
    "paired_seed_set_hash",
    "assert_disjoint_seed_sets",
    "assert_no_protected_seeds",
    "validate_exact_seed_list",
    "require_exact_seed_list",
    "validate_config_seed_list",
    "is_rolling_tuning_config",
    "assert_seed_access_allowed",
    "assert_config_matches_seed_role",
]


class SeedGuardError(ValueError):
    """A seed list violates S9 role separation or exact pre-registration."""


class SeedRoleError(SeedGuardError):
    """The seed list does not match its declared role's exact range."""


class ProtectedSeedError(SeedGuardError):
    """A protected v3 reported seed was used as an S9 input."""


ROLE_ALIASES = {
    "development": "development",
    "dev": "development",
    "diagnostic": "development",
    "diagnostics": "development",
    "development_exact": "development",
    "development_diagnostic": "development",
    "candidate": "development",
    "candidate_development": "development",
    "candidate_ablation": "development",
    "s9d": "development",
    "confirmatory": "confirmatory",
    "confirmation": "confirmatory",
    "confirmatory_static": "confirmatory",
    "confirmatory_exact": "confirmatory",
    "s9c": "confirmatory",
    "recovery": "recovery",
    "s9r": "recovery",
}

_EXPECTED_ROLE_RANGES = {
    "development": DEVELOPMENT_SEEDS,
    "confirmatory": CONFIRMATORY_SEEDS,
    "recovery": RECOVERY_SEEDS,
}


def canonical_role(role: str) -> str:
    """Map a run-type/role alias to development, confirmatory, or recovery."""
    if not isinstance(role, str):
        raise SeedRoleError(f"seed role must be a string: {role!r}")
    resolved = ROLE_ALIASES.get(role)
    if resolved is None:
        raise SeedRoleError(f"unknown S9 seed role: {role!r}")
    return resolved


def _as_int(value: Any, *, field: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise SeedGuardError(f"{field} must contain only integers: {value!r}")
    return int(value)


def expand_seed_spec(value: Any, *, field: str = "seeds") -> tuple[int, ...]:
    """Normalize a seed list, ``{start, stop}``, ``{start, count}``, or range.

    Accepted mapping forms match the S9 config loader's seed declarations:
    ``start``/``stop`` (inclusive), ``start``/``count``, ``seed0``/``n_seeds``,
    or an explicit ``seeds`` list. A string such as ``"1300-1329"`` is accepted
    for amendment/run metadata. The returned tuple preserves the declared
    order; :func:`validate_exact_seed_list` is the authority for run order.
    """
    if isinstance(value, Mapping):
        if "seeds" in value:
            return expand_seed_spec(value["seeds"], field=f"{field}.seeds")
        start = value.get("start", value.get("seed0"))
        stop = value.get("stop", value.get("end"))
        count = value.get("count", value.get("n_seeds"))
        if start is None:
            raise SeedGuardError(f"{field} mapping needs start/seed0")
        start_i = _as_int(start, field=f"{field}.start")
        if stop is not None:
            stop_i = _as_int(stop, field=f"{field}.stop")
            if stop_i < start_i:
                raise SeedGuardError(f"{field} stop is below start")
            if count is not None:
                count_i = _as_int(count, field=f"{field}.count")
                if count_i != stop_i - start_i + 1:
                    raise SeedGuardError(
                        f"{field} count {count_i} disagrees with "
                        f"{start_i}-{stop_i}"
                    )
            return tuple(range(start_i, stop_i + 1))
        if count is None:
            raise SeedGuardError(f"{field} mapping needs stop or count")
        count_i = _as_int(count, field=f"{field}.count")
        if count_i < 1:
            raise SeedGuardError(f"{field} count must be >= 1")
        return tuple(range(start_i, start_i + count_i))

    if isinstance(value, str):
        text = value.strip()
        match = re.fullmatch(r"(\d+)\s*-\s*(\d+)", text)
        if match:
            lo, hi = int(match.group(1)), int(match.group(2))
            if hi < lo:
                raise SeedGuardError(f"{field} range stop is below start")
            return tuple(range(lo, hi + 1))
        match = re.fullmatch(r"(\d+)\s*\.\.\s*(\d+)", text)
        if match:
            lo, hi = int(match.group(1)), int(match.group(2))
            if hi < lo:
                raise SeedGuardError(f"{field} range stop is below start")
            return tuple(range(lo, hi + 1))
        raise SeedGuardError(f"{field} string must be 'first-last': {value!r}")

    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return tuple(_as_int(item, field=field) for item in value)

    raise SeedGuardError(f"{field} must be a seed list or range: {value!r}")


def seed_spec_bounds(value: Any, *, field: str = "seeds") -> tuple[int, int]:
    """Return inclusive bounds of a non-empty seed specification."""
    seeds = expand_seed_spec(value, field=field)
    if not seeds:
        raise SeedGuardError(f"{field} may not be empty")
    return min(seeds), max(seeds)


def canonical_seed_list(seeds: Sequence[int]) -> str:
    """Canonical ascending comma-separated seed list used by audit hashes."""
    return ",".join(str(seed) for seed in sorted(int(s) for s in seeds))


def seed_set_hash(seeds: Sequence[int]) -> str:
    """SHA-256 of the canonical ascending comma-separated seed list."""
    return hashlib.sha256(canonical_seed_list(seeds).encode("utf-8")).hexdigest()


# The static paired analysis calls the same construction paired_seed_set_hash.
paired_seed_set_hash = seed_set_hash


def assert_disjoint_seed_sets() -> bool:
    """Verify the fixed S9 roles are disjoint from each other and from v3."""
    dev = set(DEVELOPMENT_SEEDS)
    conf = set(CONFIRMATORY_SEEDS)
    recovery = set(RECOVERY_SEEDS)
    protected = set(PROTECTED_V3_SEEDS)
    pairs = (
        ("development", "confirmatory", dev & conf),
        ("development", "recovery", dev & recovery),
        ("confirmatory", "recovery", conf & recovery),
        ("development", "protected v3", dev & protected),
        ("confirmatory", "protected v3", conf & protected),
        ("recovery", "protected v3", recovery & protected),
    )
    for left, right, overlap in pairs:
        if overlap:
            raise SeedGuardError(
                f"{left} and {right} seed sets overlap: {sorted(overlap)[:5]}"
            )
    if len(dev) != 30 or len(conf) != 100 or len(recovery) != 200:
        raise SeedGuardError("S9 seed role counts are not 30/100/200")
    return True


def assert_no_protected_seeds(
    seeds: Sequence[int], *, field: str = "seeds"
) -> tuple[int, ...]:
    """Reject every protected v3 reported seed for S9 use."""
    result = tuple(_as_int(seed, field=field) for seed in seeds)
    protected = sorted(set(result).intersection(PROTECTED_V3_SEEDS))
    if protected:
        raise ProtectedSeedError(
            f"{field} contains protected v3 reported seed(s) {protected}; "
            "S9 may not tune or report on them"
        )
    return result


def validate_exact_seed_list(
    seeds: Sequence[int],
    role: str,
    *,
    field: str = "seeds",
) -> tuple[int, ...]:
    """Require the exact ascending configured seed list for ``role``.

    A subset, a superset, a different range, a duplicate, or a reordering is
    refused. This is deliberately stricter than the config loader's role
    membership check: it is the run-time pre-registration guard.
    """
    role_name = canonical_role(role)
    result = assert_no_protected_seeds(seeds, field=field)
    expected = _EXPECTED_ROLE_RANGES[role_name]
    if len(result) != len(expected) or tuple(result) != tuple(expected):
        if set(result) == set(expected) and len(result) == len(expected):
            detail = "the right seeds in the wrong order"
        else:
            missing = sorted(set(expected) - set(result))
            extra = sorted(set(result) - set(expected))
            detail = f"missing={missing[:5]}, extra={extra[:5]}"
        raise SeedRoleError(
            f"{field} must be the exact {role_name} list "
            f"{expected[0]}-{expected[-1]} ({len(expected)} seeds); {detail}"
        )
    return result


# Short alias used by runner/tests.
require_exact_seed_list = validate_exact_seed_list


def is_rolling_tuning_config(config: Any) -> bool:
    """True when every config id is the rolling tuning id ``S9R_TUNE_p030``."""
    if isinstance(config, Mapping):
        ids = config.get("config_ids")
        if ids is None and config.get("config_id") is not None:
            ids = (config.get("config_id"),)
    else:
        ids = getattr(config, "config_ids", None)
    ids = tuple(ids or ())
    return bool(ids) and set(ids) <= set(S9R_COMPETITOR_TUNING_CONFIG_IDS)


def validate_config_seed_list(
    config: Any,
    *,
    role: str | None = None,
    amendment: Mapping[str, Any] | None = None,
) -> tuple[int, ...]:
    """Validate a loaded config's seed list against its role and amendment.

    ``config`` may be an ``S9Config`` or a mapping with ``seeds`` and
    ``seed_role``/``role``. When an amendment mapping is supplied, its
    ``development_seeds``/``confirmatory_seeds``/``recovery_seeds`` value must
    also equal the exact role list, so a config cannot silently differ from
    the approved pre-registration.
    """
    if isinstance(config, Mapping):
        seeds = config.get("seeds")
        config_role = role or config.get("seed_role") or config.get("role")
    else:
        seeds = getattr(config, "seeds", None)
        config_role = role or getattr(config, "seed_role", None)
    if seeds is None:
        raise SeedGuardError("config has no explicit seed list")
    if config_role is None:
        raise SeedGuardError("config has no seed role")
    role_name = canonical_role(config_role)
    if is_rolling_tuning_config(config):
        # The rolling-grid tuning config is the one pre-registered development
        # subset: exactly seeds 1300-1309 (R11.19), never a different subset.
        seed_tuple = assert_no_protected_seeds(seeds, field="seeds")
        if role_name != "development" or tuple(seed_tuple) != tuple(
            ROLLING_TUNING_SEEDS
        ):
            raise SeedRoleError(
                "S9R_TUNE_p030 must use exactly the development seeds "
                f"{ROLLING_TUNING_SEEDS[0]}-{ROLLING_TUNING_SEEDS[-1]}"
            )
        return seed_tuple
    seed_tuple = validate_exact_seed_list(seeds, role_name)

    if amendment is not None:
        field = f"{role_name}_seeds"
        if field not in amendment:
            raise SeedGuardError(f"amendment is missing {field}")
        amendment_seeds = expand_seed_spec(amendment[field], field=field)
        if tuple(amendment_seeds) != tuple(seed_tuple):
            raise SeedGuardError(
                f"config seed list differs from the approved {field} list"
            )
    return seed_tuple


def assert_config_matches_seed_role(config: Any) -> tuple[int, ...]:
    """Convenience wrapper using the config's own declared role."""
    return validate_config_seed_list(config)


def assert_seed_access_allowed(
    role: str,
    seeds: Sequence[int],
    *,
    freeze_present: bool,
) -> tuple[int, ...]:
    """Validate the exact list and require freeze for protected seed roles."""
    role_name = canonical_role(role)
    result = validate_exact_seed_list(seeds, role_name)
    if role_name in {"confirmatory", "recovery"} and not freeze_present:
        raise SeedGuardError(
            f"{role_name} seeds {result[0]}-{result[-1]} are protected until "
            "the R5 freeze record exists"
        )
    return result


# Compatibility aliases used by runner/tests.
EXACT_SEED_RANGES = SEED_ROLE_RANGES
assert_exact_seeds = validate_exact_seed_list
assert_seed_sets_disjoint = assert_disjoint_seed_sets
reject_protected_seeds = assert_no_protected_seeds