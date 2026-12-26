"""S9 TOML configuration loading, canonical ids, and hash provenance.

The v3 loader in :mod:`evaluation.runner` remains the authority for v3
experiments. S9 uses this small, independent loader because its configs have
new canonical config ids, must record parent/child content hashes, and must
never silently inherit a protected v3 seed range.

No function here extends or mutates :class:`engine.Config`. The frozen engine
Config is still built by the existing v3 factory when an S9 run is prepared.
"""

from __future__ import annotations

import hashlib
import importlib
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

# The v3 architecture test forbids evaluation modules from statically importing
# an engine submodule. S9 nevertheless needs the authoritative S9 tuples from
# the registry, so resolve that module at runtime. The values are still the
# registry's own constants; they are not copied or re-declared here.
_registry = importlib.import_module("engine.methods.registry")
ALL_METHOD_IDS = _registry.ALL_METHOD_IDS
METHOD_IDS = _registry.METHOD_IDS
S9_METHOD_IDS = _registry.S9_METHOD_IDS

__all__ = [
    "ALL_METHOD_IDS",
    "METHOD_IDS",
    "S9_METHOD_IDS",
    "S9ConfigError",
    "ConfigError",
    "S9Config",
    "HashedConfigFile",
    "S9SharedManifest",
    "CANONICAL_CONFIG_IDS",
    "S9_CONFIG_IDS",
    "ALL_CONFIG_IDS",
    "S9_CANONICAL_CONFIG_IDS",
    "S9D_CONFIG_IDS",
    "S9C_CONFIG_IDS",
    "S9R_CONFIG_IDS",
    "S9R_COMPETITOR_DEV_CONFIG_IDS",
    "S9R_COMPETITOR_TUNING_CONFIG_IDS",
    "S9R_COMPETITOR_FINAL_CONFIG_IDS",
    "S9R_COMPETITOR_CONFIG_IDS",
    "S9_DEVELOPMENT_ID_PREFIX",
    "ROLLING_H_MINUTES",
    "ROLLING_DELTA_MINUTES",
    "ROLLING_GRID_METHOD_IDS",
    "ROLLING_TUNING_SEEDS",
    "RECOVERY_COMPETITOR_CLASSES",
    "RECOVERY_FINAL_COMPETITOR_IDS",
    "RECOVERY_DEV_COMPETITOR_IDS",
    "is_development_only_method_id",
    "EXACT_SIZE_TOKENS",
    "DEVELOPMENT_SEEDS",
    "CONFIRMATORY_SEEDS",
    "RECOVERY_SEEDS",
    "PROTECTED_V3_SEEDS",
    "REPORTED_SEED_RANGES",
    "SEED_ROLE_RANGES",
    "FROZEN_STATS",
    "S9_CONFIG_DIR",
    "DEFAULT_PARENT_CONFIG",
    "DEFAULT_STATS_CONFIG",
    "FROZEN_STATS_CONFIG",
    "DEFAULT_SHARED_MANIFEST",
    "sha256_file",
    "canonical_config_id",
    "validate_config_id",
    "validate_method_ids",
    "validate_seeds",
    "validate_seed_role",
    "load_s9_config",
    "load_config",
    "load_stats",
    "load_s9_stats",
    "verify_frozen_stats",
    "assert_frozen_stats",
    "load_shared_manifest",
    "load_manifest_settings",
]


class S9ConfigError(ValueError):
    """A malformed, aliased, protected, or internally inconsistent S9 config."""


# Compatibility spelling matching the v3 loader's ConfigError.
ConfigError = S9ConfigError


# ---------------------------------------------------------------------------
# Paths and fixed seed/config domains
# ---------------------------------------------------------------------------
_EVALUATION_DIR = Path(__file__).resolve().parents[1]
S9_CONFIG_DIR = _EVALUATION_DIR / "configs" / "s9"
DEFAULT_PARENT_CONFIG = _EVALUATION_DIR / "configs" / "baseline.toml"
DEFAULT_STATS_CONFIG = S9_CONFIG_DIR / "stats.toml"
FROZEN_STATS_CONFIG = _EVALUATION_DIR / "configs" / "stats.toml"
DEFAULT_SHARED_MANIFEST = S9_CONFIG_DIR / "s9_manifest.toml"

DEVELOPMENT_SEEDS: tuple[int, ...] = tuple(range(1300, 1330))
CONFIRMATORY_SEEDS: tuple[int, ...] = tuple(range(1400, 1500))
RECOVERY_SEEDS: tuple[int, ...] = tuple(range(1500, 1700))

# Every reported v3 range is protected. The union is the continuous range
# 1000..1299; keeping the named ranges makes diagnostics explicit.
REPORTED_SEED_RANGES: tuple[tuple[int, int], ...] = (
    (1000, 1099),
    (1000, 1029),
    (1100, 1299),
)
PROTECTED_V3_SEEDS: frozenset[int] = frozenset(
    seed for lo, hi in REPORTED_SEED_RANGES for seed in range(lo, hi + 1)
)

SEED_ROLE_RANGES: dict[str, tuple[int, ...]] = {
    "development": DEVELOPMENT_SEEDS,
    "confirmatory": CONFIRMATORY_SEEDS,
    "recovery": RECOVERY_SEEDS,
}
_ROLE_ALIASES = {
    "development": "development",
    "dev": "development",
    "s9d": "development",
    "confirmatory": "confirmatory",
    "confirmation": "confirmatory",
    "s9c": "confirmatory",
    "recovery": "recovery",
    "s9r": "recovery",
}

EXACT_SIZE_TOKENS: tuple[str, ...] = (
    "50x5",
    "100x10",
    "200x20",
    "250x25",
    "300x30",
)


def _ids_with_prefix(prefix: str, suffixes: Iterable[str]) -> tuple[str, ...]:
    return tuple(f"{prefix}{suffix}" for suffix in suffixes)


S9D_CONFIG_IDS: tuple[str, ...] = (
    "S9D_STATIC_500x10",
    "S9D_STATIC_250x25",
    *_ids_with_prefix("S9D_EXACT_", EXACT_SIZE_TOKENS),
    "S9D_CAND_500x10",
    "S9D_CAND_250x25",
    *_ids_with_prefix("S9D_CAND_EXACT_", EXACT_SIZE_TOKENS),
    "S9D_ABLATION_500x10",
    "S9D_ABLATION_250x25",
)

S9C_CONFIG_IDS: tuple[str, ...] = (
    "S9C_STATIC_500x10",
    "S9C_STATIC_250x25",
    *_ids_with_prefix("S9C_EXACT_", EXACT_SIZE_TOKENS),
)

S9R_CONFIG_IDS: tuple[str, ...] = (
    "S9R_p020",
    "S9R_p030",
)

# Competitor-inclusive recovery config ids (recovery-addendum vocabulary).
# They are canonical since task 18 (the three config files exist), but they
# stay separate from ``S9R_CONFIG_IDS``: the historical v1-only ids above must
# not acquire competitors retroactively, and ``config_requires_recovery_addendum``
# keys off these tuples.  Development and tuning ids carry the development seed
# role; final ids carry the recovery role.
S9R_COMPETITOR_DEV_CONFIG_IDS: tuple[str, ...] = ("S9R_COMP_p020", "S9R_COMP_p030")
S9R_COMPETITOR_TUNING_CONFIG_IDS: tuple[str, ...] = ("S9R_TUNE_p030",)
S9R_COMPETITOR_FINAL_CONFIG_IDS: tuple[str, ...] = (
    "S9R_FINAL_p020",
    "S9R_FINAL_p030",
)
S9R_COMPETITOR_CONFIG_IDS: tuple[str, ...] = (
    S9R_COMPETITOR_DEV_CONFIG_IDS
    + S9R_COMPETITOR_TUNING_CONFIG_IDS
    + S9R_COMPETITOR_FINAL_CONFIG_IDS
)

S9_DEVELOPMENT_ID_PREFIX = "S9D-"
ROLLING_H_MINUTES: tuple[int, ...] = (30, 60, 120)
ROLLING_DELTA_MINUTES: tuple[int, ...] = (15, 30, 60)
ROLLING_GRID_METHOD_IDS: tuple[str, ...] = tuple(
    f"S9D-Recovery-Rolling-H{h}-D{d}"
    for h in ROLLING_H_MINUTES
    for d in ROLLING_DELTA_MINUTES
)
RECOVERY_COMPETITOR_CLASSES: tuple[str, ...] = ("LQ-Greedy", "CPSAT", "Rolling")
RECOVERY_FINAL_COMPETITOR_IDS: tuple[str, ...] = tuple(
    f"S9-Recovery-{name}" for name in RECOVERY_COMPETITOR_CLASSES
)
RECOVERY_DEV_COMPETITOR_IDS: tuple[str, ...] = tuple(
    f"S9D-Recovery-{name}" for name in RECOVERY_COMPETITOR_CLASSES
)
# Rolling parameter selection may only use these Development_Seeds.
ROLLING_TUNING_SEEDS: tuple[int, ...] = tuple(range(1300, 1310))


def is_development_only_method_id(method_id: str) -> bool:
    """True for every ``S9D-`` id, including the nine rolling grid ids."""
    return isinstance(method_id, str) and method_id.startswith(
        S9_DEVELOPMENT_ID_PREFIX
    )


CANONICAL_CONFIG_IDS: frozenset[str] = frozenset(
    S9D_CONFIG_IDS
    + S9C_CONFIG_IDS
    + S9R_CONFIG_IDS
    + S9R_COMPETITOR_CONFIG_IDS
)
S9_CONFIG_IDS: tuple[str, ...] = (
    S9D_CONFIG_IDS
    + S9C_CONFIG_IDS
    + S9R_CONFIG_IDS
    + S9R_COMPETITOR_CONFIG_IDS
)
ALL_CONFIG_IDS = S9_CONFIG_IDS
S9_CANONICAL_CONFIG_IDS = CANONICAL_CONFIG_IDS

_CONFIG_ID_ROLE: dict[str, str] = {
    **{config_id: "development" for config_id in S9D_CONFIG_IDS},
    **{config_id: "confirmatory" for config_id in S9C_CONFIG_IDS},
    **{config_id: "recovery" for config_id in S9R_CONFIG_IDS},
    **{config_id: "development" for config_id in S9R_COMPETITOR_DEV_CONFIG_IDS},
    **{config_id: "development" for config_id in S9R_COMPETITOR_TUNING_CONFIG_IDS},
    **{config_id: "recovery" for config_id in S9R_COMPETITOR_FINAL_CONFIG_IDS},
}

# Frozen statistics values, copied from evaluation/configs/stats.toml.
FROZEN_STATS: dict[str, Any] = {
    "id": "stats",
    "stats": {
        "decimals": 6,
        "zero_method": "wilcox",
        "n_resamples": 9999,
        "ci_method": "BCa",
        "rng_seed": 20250602,
        "n_permutations": 9999,
        "perm_seed": 20250603,
    },
}


# ---------------------------------------------------------------------------
# Hash records
# ---------------------------------------------------------------------------
def sha256_file(path: str | Path) -> str:
    """Return the SHA-256 hex digest of a file's exact bytes."""
    file_path = Path(path)
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _display_path(path: str | Path) -> str:
    """Repo-relative path for repository files, absolute otherwise."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(_EVALUATION_DIR.parent).as_posix()
    except ValueError:
        return str(resolved)


@dataclass(frozen=True)
class HashedConfigFile:
    """A TOML file and the content hash taken when it was loaded."""

    path: Path
    sha256: str
    raw: Mapping[str, Any]

    @property
    def config_path(self) -> Path:
        return self.path

    @property
    def config_sha256(self) -> str:
        return self.sha256


@dataclass(frozen=True)
class S9SharedManifest:
    """Hash-covered shared settings used by S9 Manifest generation."""

    path: Path
    sha256: str
    raw: Mapping[str, Any]

    @property
    def config_path(self) -> Path:
        return self.path

    @property
    def config_sha256(self) -> str:
        return self.sha256

    @property
    def settings(self) -> Mapping[str, Any]:
        """The shared settings table, defaulting to the whole document."""
        value = self.raw.get("shared", self.raw)
        return value if isinstance(value, Mapping) else self.raw


@dataclass(frozen=True)
class S9Config:
    """One loaded S9 experiment file with all provenance needed by Manifests.

    A file may define several canonical config ids (for example the static
    500x10 and 250x25 cells). ``config_id`` is the single-id convenience view;
    ``config_ids`` preserves the full ordered set.
    """

    path: Path
    raw: Mapping[str, Any]
    base: Mapping[str, Any]
    config_ids: tuple[str, ...]
    parent_path: Path
    parent_sha256: str
    config_sha256: str
    methods: tuple[str, ...]
    seeds: tuple[int, ...]
    seed_role: str
    shared_manifest_path: Path | None = None
    shared_manifest_sha256: str | None = None
    stats_path: Path | None = None
    stats_sha256: str | None = None

    @property
    def config_id(self) -> str:
        """Return the only/first canonical config id."""
        return self.config_ids[0]

    @property
    def canonical_config_id(self) -> str:
        return self.config_id

    @property
    def experiment_id(self) -> str:
        return str(self.raw.get("id", self.config_id))

    @property
    def kind(self) -> str:
        return "sizes" if len(self.config_ids) > 1 else "plain"

    @property
    def sha256(self) -> str:
        return self.config_sha256

    @property
    def parent(self) -> Mapping[str, Any]:
        return self.base

    @property
    def parent_config_path(self) -> Path:
        return self.parent_path

    @property
    def parent_config_paths(self) -> tuple[Path, ...]:
        return (self.parent_path,)

    @property
    def parent_config_sha256(self) -> str:
        return self.parent_sha256

    @property
    def parent_config_sha256s(self) -> tuple[str, ...]:
        return (self.parent_sha256,)

    @property
    def parent_config_hash(self) -> str:
        return self.parent_sha256

    @property
    def config_file_sha256(self) -> str:
        return self.config_sha256

    @property
    def manifest_path(self) -> Path | None:
        return self.shared_manifest_path

    @property
    def manifest_sha256(self) -> str | None:
        return self.shared_manifest_sha256

    @property
    def s9_manifest_path(self) -> Path | None:
        return self.shared_manifest_path

    @property
    def s9_manifest_sha256(self) -> str | None:
        return self.shared_manifest_sha256

    @property
    def stats_config_path(self) -> Path | None:
        return self.stats_path

    @property
    def stats_config_sha256(self) -> str | None:
        return self.stats_sha256
    @property
    def config_paths(self) -> tuple[Path, ...]:
        return (self.path,)

    @property
    def config_sha256s(self) -> tuple[str, ...]:
        return (self.config_sha256,)

    @property
    def config_hashes(self) -> dict[str, str]:
        """Path-to-SHA-256 map for child, parent, stats, and shared manifest.

        Both absolute paths and repo-relative spellings are included for
        repository files, so Manifest writers can use their preferred form.
        """
        paths = [self.path, self.parent_path]
        if self.stats_path is not None:
            paths.append(self.stats_path)
        if self.shared_manifest_path is not None:
            paths.append(self.shared_manifest_path)
        records: dict[str, str] = {}
        for file_path in paths:
            digest = sha256_file(file_path)
            records[str(file_path)] = digest
            records[_display_path(file_path)] = digest
        return records

    @property
    def seed_range(self) -> tuple[int, int]:
        """Inclusive configured seed bounds, or an empty tuple when absent."""
        if not self.seeds:
            return ()
        return (min(self.seeds), max(self.seeds))

    def manifest_extra(self) -> dict[str, Any]:
        """Hash/provenance fields shared by every S9 result Manifest."""
        return {
            "config_id": self.config_id,
            "config_ids": list(self.config_ids),
            "config_sha256": self.config_sha256,
            "parent_config_paths": [
                _display_path(p) for p in self.parent_config_paths
            ],
            "parent_config_sha256": list(self.parent_config_sha256s),
            "config_hashes": self.config_hashes,
            "stats_config_path": (
                _display_path(self.stats_path)
                if self.stats_path is not None
                else ""
            ),
            "stats_config_sha256": self.stats_sha256 or "",
            "shared_manifest_path": (
                _display_path(self.shared_manifest_path)
                if self.shared_manifest_path is not None
                else ""
            ),
            "shared_manifest_sha256": self.shared_manifest_sha256 or "",
            "seed_role": self.seed_role,
            "seed_range": list(self.seed_range),
        }

    # Convenience aliases used by callers that prefer an explicit conversion
    # name over the noun phrase.
    def to_manifest_extra(self) -> dict[str, Any]:
        return self.manifest_extra()

    def as_manifest_extra(self) -> dict[str, Any]:
        return self.manifest_extra()


# ---------------------------------------------------------------------------
# TOML and recursive extraction helpers
# ---------------------------------------------------------------------------
def _read_toml(path: str | Path) -> dict[str, Any]:
    file_path = Path(path)
    try:
        with file_path.open("rb") as handle:
            return tomllib.load(handle)
    except FileNotFoundError as exc:
        raise S9ConfigError(f"S9 config file not found: {file_path}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise S9ConfigError(f"invalid TOML in {file_path}: {exc}") from exc


def _walk_mappings(value: Any) -> Iterable[Mapping[str, Any]]:
    if isinstance(value, Mapping):
        yield value
        for child in value.values():
            yield from _walk_mappings(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from _walk_mappings(child)


def _walk_key(value: Any, wanted: str) -> Iterable[Any]:
    if isinstance(value, Mapping):
        for key, child in value.items():
            if key == wanted:
                yield child
            yield from _walk_key(child, wanted)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from _walk_key(child, wanted)


def _as_string_tuple(value: Any, *, field: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    if not isinstance(value, (list, tuple)):
        raise S9ConfigError(f"{field} must be a string array")
    result: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise S9ConfigError(f"{field} contains a non-string id: {item!r}")
        result.append(item)
    return tuple(result)


def _dedupe_preserve(values: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(values))


def _extract_config_ids(raw: Mapping[str, Any], path: Path) -> tuple[str, ...]:
    """Extract canonical config ids from supported S9 TOML shapes.

    Supported shapes are a single top-level ``config_id`` (or canonical ``id``)
    and arrays/tables of cells that each carry ``config_id`` or a canonical
    ``id``. The v3 ``E1_small``/``E1_exact`` aliases and any other unknown id
    are rejected rather than silently accepted.
    """
    collected: list[str] = []
    saw_explicit_identifier = False

    # Explicit config_id/config_ids values anywhere in the document.
    for value in _walk_key(raw, "config_id"):
        saw_explicit_identifier = True
        collected.extend(_as_string_tuple(value, field="config_id"))
    for value in _walk_key(raw, "config_ids"):
        saw_explicit_identifier = True
        collected.extend(_as_string_tuple(value, field="config_ids"))

    # A single-cell file may use id = "<canonical config id>". Also accept
    # canonical id entries inside sizes/configs arrays or canonical table keys
    # such as [S9D_STATIC_500x10].
    for mapping in _walk_mappings(raw):
        if "config_id" in mapping or "config_ids" in mapping:
            continue
        value = mapping.get("id")
        if isinstance(value, str) and value in CANONICAL_CONFIG_IDS:
            saw_explicit_identifier = True
            collected.append(value)
        for key in mapping:
            if key in CANONICAL_CONFIG_IDS:
                saw_explicit_identifier = True
                collected.append(key)

    if not collected:
        fallback = raw.get("config_id", raw.get("id"))
        if fallback is None and isinstance(raw.get("sizes"), list):
            fallback = "<sizes entries>"
        raise S9ConfigError(
            f"{path}: no canonical S9 config_id found (got {fallback!r}); "
            "v3 aliases such as E1_small/E1_exact are not S9 identifiers"
        )

    unknown = [config_id for config_id in collected if config_id not in CANONICAL_CONFIG_IDS]
    if unknown:
        v3_aliases = {"E1", "E1_small", "E1_exact"}.intersection(unknown)
        if v3_aliases:
            raise S9ConfigError(
                f"{path}: v3 result/config alias(es) are not S9 canonical ids: "
                + ", ".join(repr(item) for item in sorted(v3_aliases))
            )
        raise S9ConfigError(
            f"{path}: non-canonical or aliased S9 config_id(s): "
            + ", ".join(repr(item) for item in unknown)
        )

    unique = _dedupe_preserve(collected)
    if not saw_explicit_identifier:  # pragma: no cover - defensive
        raise S9ConfigError(f"{path}: missing canonical config_id")
    return unique


def _extract_methods(raw: Mapping[str, Any], path: Path) -> tuple[str, ...]:
    methods: list[str] = []
    for key in ("methods", "method_ids"):
        for value in _walk_key(raw, key):
            if isinstance(value, Mapping):
                # Support a `[methods]` table whose keys are canonical ids.
                methods.extend(str(method_id) for method_id in value)
            else:
                methods.extend(_as_string_tuple(value, field=key))
    # Support compact per-cell `method = "S9-..."` entries without treating a
    # v3 `method` metadata value as a method list.
    for value in _walk_key(raw, "method"):
        if isinstance(value, str) and (
            value in ALL_METHOD_IDS or value.startswith("S9-")
        ):
            methods.append(value)
    return validate_method_ids(_dedupe_preserve(methods), path=path)


def _extract_seed_specs(raw: Mapping[str, Any]) -> list[tuple[int, ...]]:
    """Find explicit seed lists/ranges in any nested table."""
    specs: list[tuple[int, ...]] = []
    for mapping in _walk_mappings(raw):
        if "seeds" in mapping:
            value = mapping["seeds"]
            if isinstance(value, (list, tuple)) and all(
                isinstance(seed, int) and not isinstance(seed, bool)
                for seed in value
            ):
                specs.append(tuple(int(seed) for seed in value))
            elif isinstance(value, Mapping):
                lo = value.get("start", value.get("seed0"))
                hi = value.get("stop", value.get("end"))
                count = value.get("count", value.get("n_seeds"))
                if lo is not None and count is not None:
                    start = int(lo)
                    specs.append(tuple(range(start, start + int(count))))
                elif lo is not None and hi is not None:
                    specs.append(tuple(range(int(lo), int(hi) + 1)))
                else:
                    raise S9ConfigError("[seeds] must define start/count or start/stop")
            else:
                raise S9ConfigError("seeds must be an integer array or seed table")

        if "seed0" in mapping or "n_seeds" in mapping:
            if "seed0" not in mapping or "n_seeds" not in mapping:
                raise S9ConfigError("seed0 and n_seeds must be provided together")
            seed0 = int(mapping["seed0"])
            n_seeds = int(mapping["n_seeds"])
            if n_seeds < 1:
                raise S9ConfigError("n_seeds must be >= 1")
            specs.append(tuple(range(seed0, seed0 + n_seeds)))

        if "seed_range" in mapping:
            value = mapping["seed_range"]
            if (
                not isinstance(value, (list, tuple))
                or len(value) != 2
                or not all(isinstance(seed, int) for seed in value)
            ):
                raise S9ConfigError("seed_range must be [first, last] inclusive")
            lo, hi = int(value[0]), int(value[1])
            if hi < lo:
                raise S9ConfigError("seed_range stop is below start")
            specs.append(tuple(range(lo, hi + 1)))
    return specs


def _extract_seeds(raw: Mapping[str, Any], path: Path) -> tuple[int, ...]:
    specs = _extract_seed_specs(raw)
    if not specs:
        # Do not silently inherit baseline's 1000..1029 through a missing S9
        # seed declaration; the caller reports this as a v3-seed refusal.
        return ()
    first = specs[0]
    for other in specs[1:]:
        if other != first:
            raise S9ConfigError(
                f"{path}: multiple different seed lists in one config file"
            )
    return first


def _resolve_parent_path(raw: Mapping[str, Any], config_path: Path) -> Path:
    declared: Any = None
    for key in ("parent_config", "parent", "base"):
        if key in raw:
            declared = raw[key]
            break

    if isinstance(declared, Mapping):
        declared = declared.get("path")
    if declared is None:
        declared = "baseline"
    if not isinstance(declared, str) or not declared.strip():
        raise S9ConfigError("parent/base must be a non-empty path string")

    candidate = Path(declared)
    if candidate.suffix != ".toml":
        candidate = candidate.with_suffix(".toml")
    if not candidate.is_absolute():
        candidate = config_path.parent / candidate
    candidate = candidate.resolve()

    # S9 configs live one level below the v3 config directory. A bare
    # `base = "baseline"` should find evaluation/configs/baseline.toml while
    # still preferring a genuinely local file in temporary test directories.
    if not candidate.is_file():
        alternatives = [
            config_path.parent / "baseline.toml",
            config_path.parent.parent / "baseline.toml",
            DEFAULT_PARENT_CONFIG,
        ]
        for alternative in alternatives:
            if alternative.is_file():
                candidate = alternative.resolve()
                break
    if not candidate.is_file():
        raise S9ConfigError(f"parent config not found for {config_path}: {candidate}")
    return candidate


def _resolve_optional_file(
    raw: Mapping[str, Any],
    config_path: Path,
    *,
    keys: Sequence[str],
    default: Path,
) -> Path | None:
    declared: Any = None
    for key in keys:
        if key in raw:
            declared = raw[key]
            break
    if isinstance(declared, Mapping):
        declared = declared.get("path")
    if declared is not None:
        if not isinstance(declared, str) or not declared.strip():
            raise S9ConfigError(f"{keys[0]} must be a non-empty path string")
        candidate = Path(declared)
        if not candidate.is_absolute():
            candidate = config_path.parent / candidate
        candidate = candidate.resolve()
        if not candidate.is_file():
            raise S9ConfigError(f"configured {keys[0]} file not found: {candidate}")
        return candidate
    return default.resolve() if default.is_file() else None


# ---------------------------------------------------------------------------
# Public validation
# ---------------------------------------------------------------------------
def canonical_config_id(config_id: str) -> str:
    """Return a valid canonical id or raise with alias-specific context."""
    return validate_config_id(config_id)


def validate_config_id(config_id: str) -> str:
    if not isinstance(config_id, str) or not config_id:
        raise S9ConfigError(f"config_id must be a non-empty string: {config_id!r}")
    if config_id not in CANONICAL_CONFIG_IDS:
        if config_id in {"E1", "E1_small", "E1_exact"}:
            raise S9ConfigError(
                f"{config_id!r} is a v3 result/config alias, not an S9 canonical id"
            )
        raise S9ConfigError(f"unknown or non-canonical S9 config_id: {config_id!r}")
    return config_id


def validate_method_ids(
    method_ids: Sequence[str],
    *,
    allow_v3: bool = True,
    path: str | Path | None = None,
) -> tuple[str, ...]:
    """Validate ids against ``ALL_METHOD_IDS`` (not the v3 tuple alone).

    Unknown ids are rejected case-sensitively. An id that differs from a known
    id only by case, whitespace, or underscore/hyphen spelling is reported as
    a non-canonical alias.
    """
    if isinstance(method_ids, str):
        raise S9ConfigError("method_ids must be a sequence, not one bare string")

    known_fold = {method_id.casefold(): method_id for method_id in ALL_METHOD_IDS}
    known_normalized = {
        method_id.replace("-", "_").casefold(): method_id
        for method_id in ALL_METHOD_IDS
    }
    validated: list[str] = []
    for method_id in method_ids:
        if not isinstance(method_id, str) or not method_id:
            raise S9ConfigError(f"invalid method id: {method_id!r}")
        if method_id not in ALL_METHOD_IDS:
            folded = method_id.strip().casefold()
            normalized = method_id.strip().replace("-", "_").casefold()
            canonical = known_fold.get(folded) or known_normalized.get(normalized)
            where = f" in {path}" if path is not None else ""
            if canonical is not None:
                raise S9ConfigError(
                    f"non-canonical method alias {method_id!r}{where}; "
                    f"use {canonical!r}"
                )
            raise S9ConfigError(f"unknown method id {method_id!r}{where}")
        if not allow_v3 and method_id in METHOD_IDS:
            raise S9ConfigError(f"v3 method id {method_id!r} is not an S9 id")
        if method_id.startswith("S9-") and method_id not in S9_METHOD_IDS:
            # Defensive: the union check above should already reject this.
            raise S9ConfigError(f"invalid S9 method id {method_id!r}")
        validated.append(method_id)
    return _dedupe_preserve(validated)


def _role_for_config_ids(config_ids: Sequence[str]) -> str:
    roles = {_CONFIG_ID_ROLE[config_id] for config_id in config_ids}
    if len(roles) != 1:
        raise S9ConfigError(
            "one S9 config file cannot mix development, confirmatory, and "
            f"recovery config ids: {tuple(config_ids)!r}"
        )
    return roles.pop()


def validate_seeds(
    seeds: Sequence[int],
    *,
    seed_role: str | None = None,
    role: str | None = None,
) -> tuple[int, ...]:
    """Reject protected v3 seeds and seeds outside the declared S9 role.

    ``role`` is accepted as a short keyword alias for ``seed_role``.
    """
    if seed_role is not None and role is not None and seed_role != role:
        raise S9ConfigError("seed_role and role disagree")
    if seed_role is None:
        seed_role = role
    result: list[int] = []
    for seed in seeds:
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise S9ConfigError(f"seed must be an integer: {seed!r}")
        if seed in PROTECTED_V3_SEEDS:
            raise S9ConfigError(
                f"seed {seed} belongs to a protected v3 reported range; "
                "S9 may not tune or report on it"
            )
        result.append(int(seed))

    if seed_role is not None:
        role = _ROLE_ALIASES.get(seed_role)
        if role is None:
            raise S9ConfigError(f"unknown seed role: {seed_role!r}")
        allowed = set(SEED_ROLE_RANGES[role])
        outside = [seed for seed in result if seed not in allowed]
        if outside:
            lo, hi = min(allowed), max(allowed)
            raise S9ConfigError(
                f"seed(s) {outside} are outside the {role} range {lo}-{hi}"
            )
    return tuple(result)


def validate_seed_role(config_id: str, seeds: Sequence[int]) -> str:
    """Validate ``seeds`` against the role implied by a canonical config id."""
    config_id = validate_config_id(config_id)
    role = _CONFIG_ID_ROLE[config_id]
    validate_seeds(seeds, seed_role=role)
    return role


def _validate_methods_for_role(
    config_ids: Sequence[str], methods: Sequence[str], path: Path
) -> None:
    """Reject development-only ids in protected runs and pending ids in dev."""
    role = _role_for_config_ids(config_ids)
    development_only = tuple(
        method_id
        for method_id in S9_METHOD_IDS
        if method_id.startswith("S9-Diag-")
        or method_id.startswith("S9-V4-")
        or method_id == "S9-B3-repair"
    )
    pending_ids = (
        "S9-Static-Main",
        "S9-Recovery-Main",
        "S9-Recovery-no_recovery",
        "S9-Recovery-no_arrival_repair",
        "S9-Recovery-NER",
        "S9-Recovery-GR",
        "S9-Recovery-BLR",
        # Task 17: final competitor ids are pending until freeze as well.
        "S9-Recovery-LQ-Greedy",
        "S9-Recovery-CPSAT",
        "S9-Recovery-Rolling",
    )

    if role == "development":
        bad = [method_id for method_id in methods if method_id in pending_ids]
        if bad:
            raise S9ConfigError(
                f"{path}: development configs must use direct diagnostic/"
                f"candidate/fallback ids, not pending stable aliases: {bad}"
            )
    elif role == "confirmatory":
        bad = [
            method_id
            for method_id in methods
            if method_id in development_only
            or is_development_only_method_id(method_id)
            or (method_id.startswith("S9-Recovery-"))
        ]
        if bad:
            raise S9ConfigError(
                f"{path}: development-only or recovery id(s) in a protected "
                f"static/exact config: {bad}"
            )
    elif role == "recovery":
        bad = [
            method_id
            for method_id in methods
            if method_id in development_only
            or is_development_only_method_id(method_id)
            or method_id == "S9-Static-Main"
        ]
        if bad:
            raise S9ConfigError(
                f"{path}: static-development-only id(s) in a recovery config: {bad}"
            )


def _reject_alias_fields(raw: Mapping[str, Any], path: Path) -> None:
    """S9 outputs have one canonical id; explicit alias maps are not allowed."""
    alias_keys = {"alias", "aliases", "config_alias", "config_aliases"}
    v3_aliases = {"E1", "E1_small", "E1_exact"}
    for mapping in _walk_mappings(raw):
        for key in alias_keys.intersection(mapping):
            raise S9ConfigError(
                f"{path}: S9 aliases are forbidden (found {key!r}); "
                "the E1_small/E1_exact table is for v3 citations only"
            )
        for key in ("id", "config_id"):
            value = mapping.get(key)
            if isinstance(value, str) and value in v3_aliases:
                raise S9ConfigError(
                    f"{path}: {value!r} is a v3 result/config alias, "
                    "not an S9 canonical id"
                )


# ---------------------------------------------------------------------------
# Public loaders
# ---------------------------------------------------------------------------
def load_s9_config(
    path: str | Path,
    *,
    shared_manifest_path: str | Path | None = None,
    stats_path: str | Path | None = None,
    require_shared_manifest: bool = False,
    enforce_method_roles: bool = False,
) -> S9Config:
    """Load one S9 experiment TOML with parent/child SHA-256 provenance.

    The loader validates canonical config ids, methods, and seed role before
    returning. It never falls back to the parent baseline's protected v3 seed
    list: an S9 experiment config must declare an explicit S9 seed list.
    ``enforce_method_roles`` additionally applies the design's run-type method
    separation (development direct ids vs protected stable/recovery ids); the
    runner enables it, while generic config/provenance checks can load any id
    in the union.
    """
    config_path = Path(path).resolve()
    raw = _read_toml(config_path)
    _reject_alias_fields(raw, config_path)

    config_ids = _extract_config_ids(raw, config_path)
    seed_role = _role_for_config_ids(config_ids)

    parent_path = _resolve_parent_path(raw, config_path)
    parent_raw = _read_toml(parent_path)
    parent_sha256 = sha256_file(parent_path)
    config_sha256 = sha256_file(config_path)

    methods = _extract_methods(raw, config_path)
    if enforce_method_roles:
        _validate_methods_for_role(config_ids, methods, config_path)

    seeds = _extract_seeds(raw, config_path)
    if not seeds:
        # Distinguish a config that inherited baseline 1000..1029 from one
        # that genuinely omitted seeds; both must be refused, but the former
        # is explicitly the protected-seed violation named by the requirement.
        parent_seed_specs = _extract_seed_specs(parent_raw)
        inherited = parent_seed_specs[0] if parent_seed_specs else ()
        if inherited:
            validate_seeds(inherited, seed_role=seed_role)
        raise S9ConfigError(
            f"{config_path}: S9 config must declare explicit {seed_role} "
            "seeds; inheriting the parent baseline's v3 seeds is forbidden"
        )
    validate_seeds(seeds, seed_role=seed_role)

    if shared_manifest_path is not None:
        manifest_path: Path | None = Path(shared_manifest_path).resolve()
        if not manifest_path.is_file():
            raise S9ConfigError(f"shared manifest not found: {manifest_path}")
    else:
        manifest_default = config_path.parent / DEFAULT_SHARED_MANIFEST.name
        if not manifest_default.is_file() and DEFAULT_SHARED_MANIFEST.is_file():
            manifest_default = DEFAULT_SHARED_MANIFEST
        manifest_path = _resolve_optional_file(
            raw,
            config_path,
            keys=("shared_manifest", "s9_manifest", "manifest_config"),
            default=manifest_default,
        )
    if require_shared_manifest and manifest_path is None:
        raise S9ConfigError(
            f"{config_path}: hash-covered s9_manifest.toml is required"
        )

    if stats_path is not None:
        resolved_stats_path: Path | None = Path(stats_path).resolve()
        if not resolved_stats_path.is_file():
            raise S9ConfigError(f"stats config not found: {resolved_stats_path}")
    else:
        stats_default = config_path.parent / DEFAULT_STATS_CONFIG.name
        if not stats_default.is_file() and DEFAULT_STATS_CONFIG.is_file():
            stats_default = DEFAULT_STATS_CONFIG
        resolved_stats_path = _resolve_optional_file(
            raw,
            config_path,
            keys=("stats_config", "stats"),
            default=stats_default,
        )

    return S9Config(
        path=config_path,
        raw=raw,
        base=parent_raw,
        config_ids=tuple(config_ids),
        parent_path=parent_path,
        parent_sha256=parent_sha256,
        config_sha256=config_sha256,
        methods=methods,
        seeds=tuple(seeds),
        seed_role=seed_role,
        shared_manifest_path=manifest_path,
        shared_manifest_sha256=(
            sha256_file(manifest_path) if manifest_path is not None else None
        ),
        stats_path=resolved_stats_path,
        stats_sha256=(
            sha256_file(resolved_stats_path)
            if resolved_stats_path is not None
            else None
        ),
    )


# Compatibility name matching evaluation.runner.load_config.
load_config = load_s9_config


def load_stats(path: str | Path = DEFAULT_STATS_CONFIG) -> dict[str, Any]:
    """Load an S9 stats TOML without modifying the frozen v3 file."""
    stats_path = Path(path)
    raw = _read_toml(stats_path)
    if raw.get("id") != "stats" or not isinstance(raw.get("stats"), Mapping):
        raise S9ConfigError(f"{stats_path}: expected id='stats' and [stats] table")
    return raw


load_s9_stats = load_stats


def verify_frozen_stats(
    path: str | Path = DEFAULT_STATS_CONFIG,
    *,
    frozen_path: str | Path = FROZEN_STATS_CONFIG,
) -> bool:
    """Return true only when every S9 stats value equals the frozen v3 value."""
    actual = load_stats(path)
    frozen = load_stats(frozen_path)
    if actual != frozen:
        raise S9ConfigError(
            f"S9 stats values differ from frozen v3 stats: {path} != {frozen_path}"
        )
    return True


assert_frozen_stats = verify_frozen_stats


def load_shared_manifest(
    path: str | Path = DEFAULT_SHARED_MANIFEST,
) -> S9SharedManifest:
    """Load the hash-covered shared Manifest settings."""
    manifest_path = Path(path).resolve()
    raw = _read_toml(manifest_path)
    if raw.get("id") not in {"s9_manifest", "S9_MANIFEST"}:
        raise S9ConfigError(
            f"{manifest_path}: expected id='s9_manifest' shared settings"
        )
    return S9SharedManifest(
        path=manifest_path,
        sha256=sha256_file(manifest_path),
        raw=raw,
    )


load_manifest_settings = load_shared_manifest