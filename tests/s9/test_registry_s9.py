"""S9 registry split, pending-freeze refusal, config provenance, and stats parity.

The v3 public tuple and target map are checked against the pre-change golden
fixture. S9 ids are checked separately so the unchanged v3 fixture never needs
to contain an S9 entry.
"""

from __future__ import annotations

import hashlib
import json
import tomllib
from pathlib import Path

import pytest

from engine.methods import registry
from engine.methods.registry import (
    ALL_METHOD_IDS,
    METHOD_IDS,
    S9_METHOD_IDS,
    S9_PENDING_FREEZE_IDS,
    S9_PENDING_FREEZE_TARGET,
    UnknownMethodError,
    get_method,
)
from engine.methods.s9_pending_freeze import NotFrozenError
from evaluation.s9.config import (
    CANONICAL_CONFIG_IDS,
    CONFIRMATORY_SEEDS,
    DEFAULT_SHARED_MANIFEST,
    DEFAULT_STATS_CONFIG,
    DEVELOPMENT_SEEDS,
    FROZEN_STATS_CONFIG,
    RECOVERY_SEEDS,
    S9_CONFIG_DIR,
    S9ConfigError,
    load_s9_config,
    load_shared_manifest,
    sha256_file,
    validate_method_ids,
    validate_seeds,
    verify_frozen_stats,
)

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests" / "s9" / "fixtures" / "v3_registry.json"
BASELINE = ROOT / "evaluation" / "configs" / "baseline.toml"

EXPECTED_S9_IDS = (
    "S9-Diag-Add-none",
    "S9-Diag-Add-free",
    "S9-Diag-Add-unformed",
    "S9-Diag-Add-surplus",
    "S9-Diag-Add-free_surplus",
    "S9-Diag-Add-unformed_surplus",
    "S9-Diag-Add-all",
    "S9-Diag-Sub-all",
    "S9-Diag-Sub-no_free",
    "S9-Diag-Sub-no_unformed",
    "S9-Diag-Sub-no_surplus",
    "S9-Diag-Sub-none",
    "S9-V4-LS",
    "S9-V4-LS-no_compound",
    "S9-V4-LS-no_donor_macro",
    "S9-V4-LS-no_unformed_rebuild",
    "S9-V4-LS-no_quality",
    "S9-V4-LS-no_surplus",
    "S9-B3-repair",
    "S9-Static-Main",
    "S9-Recovery-Main",
    "S9-Recovery-no_recovery",
    "S9-Recovery-no_arrival_repair",
    "S9-Recovery-NER",
    "S9-Recovery-GR",
    "S9-Recovery-BLR",
    # Task 17: final competitors, S9D- development ids, rolling grid ids.
    "S9-Recovery-LQ-Greedy",
    "S9-Recovery-CPSAT",
    "S9-Recovery-Rolling",
    "S9D-Recovery-Main",
    "S9D-Recovery-no_recovery",
    "S9D-Recovery-no_arrival_repair",
    "S9D-Recovery-NER",
    "S9D-Recovery-GR",
    "S9D-Recovery-BLR",
    "S9D-Recovery-LQ-Greedy",
    "S9D-Recovery-CPSAT",
    "S9D-Recovery-Rolling",
    *(f"S9D-Recovery-Rolling-H{h}-D{d}" for h in (30, 60, 120) for d in (15, 30, 60)),
)

EXPECTED_S9_TARGETS = {
    "S9-Diag-Add-none": "engine.methods.s9_diagnostics:match_add_none",
    "S9-Diag-Add-free": "engine.methods.s9_diagnostics:match_add_free",
    "S9-Diag-Add-unformed": "engine.methods.s9_diagnostics:match_add_unformed",
    "S9-Diag-Add-surplus": "engine.methods.s9_diagnostics:match_add_surplus",
    "S9-Diag-Add-free_surplus": "engine.methods.s9_diagnostics:match_add_free_surplus",
    "S9-Diag-Add-unformed_surplus": "engine.methods.s9_diagnostics:match_add_unformed_surplus",
    "S9-Diag-Add-all": "engine.methods.s9_diagnostics:match_add_all",
    "S9-Diag-Sub-all": "engine.methods.s9_diagnostics:match_sub_all",
    "S9-Diag-Sub-no_free": "engine.methods.s9_diagnostics:match_sub_no_free",
    "S9-Diag-Sub-no_unformed": "engine.methods.s9_diagnostics:match_sub_no_unformed",
    "S9-Diag-Sub-no_surplus": "engine.methods.s9_diagnostics:match_sub_no_surplus",
    "S9-Diag-Sub-none": "engine.methods.s9_diagnostics:match_sub_none",
    "S9-V4-LS": "engine.methods.s9_v4_local_search:match",
    "S9-V4-LS-no_compound": "engine.methods.s9_v4_local_search:match_no_compound",
    "S9-V4-LS-no_donor_macro": "engine.methods.s9_v4_local_search:match_no_donor_macro",
    "S9-V4-LS-no_unformed_rebuild": "engine.methods.s9_v4_local_search:match_no_unformed_rebuild",
    "S9-V4-LS-no_quality": "engine.methods.s9_v4_local_search:match_no_quality",
    "S9-V4-LS-no_surplus": "engine.methods.s9_v4_local_search:match_no_surplus",
    "S9-B3-repair": "engine.methods.s9_b3_repair_fallback:match",
}
for _method_id in S9_PENDING_FREEZE_IDS + registry.S9_RECOVERY_COMPETITOR_IDS:
    EXPECTED_S9_TARGETS[_method_id] = registry.S9_FINAL_STATIC_TARGET
for _method_id in EXPECTED_S9_IDS:
    if _method_id.startswith("S9D-"):
        EXPECTED_S9_TARGETS[_method_id] = "engine.methods.s9_v4_local_search:match"


def _write_parent(tmp_path: Path) -> Path:
    parent = tmp_path / "baseline.toml"
    parent.write_text(BASELINE.read_text(encoding="utf-8"), encoding="utf-8")
    return parent


def _write_config(
    tmp_path: Path,
    *,
    config_id: str = "S9D_STATIC_500x10",
    seed0: int = 1300,
    n_seeds: int = 30,
    methods: str = '["S9-Diag-Add-none", "S9-B3-repair", "Proposed", "B3-repair"]',
    extra: str = "",
) -> Path:
    path = tmp_path / "s9_test.toml"
    path.write_text(
        "id = \"S9D\"\n"
        f"config_id = \"{config_id}\"\n"
        "base = \"baseline\"\n"
        f"{extra}\n"
        "[run]\n"
        f"seed0 = {seed0}\n"
        f"n_seeds = {n_seeds}\n"
        f"methods = {methods}\n",
        encoding="utf-8",
    )
    return path


@pytest.mark.criteria("1.1", "1.3", "1.10")
def test_v3_public_tuple_and_targets_match_golden_fixture():
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert METHOD_IDS == tuple(fixture["method_ids"])
    assert len(METHOD_IDS) == 16
    assert len(set(METHOD_IDS)) == 16
    for method_id in METHOD_IDS:
        assert registry._METHOD_TARGETS[method_id] == fixture["method_targets"][method_id]


@pytest.mark.criteria("1.3", "11.13")
def test_s9_ids_are_exact_and_union_is_duplicate_free():
    assert S9_METHOD_IDS == EXPECTED_S9_IDS
    assert len(S9_METHOD_IDS) == 47
    assert len(set(S9_METHOD_IDS)) == len(S9_METHOD_IDS)
    assert ALL_METHOD_IDS == METHOD_IDS + S9_METHOD_IDS
    assert len(ALL_METHOD_IDS) == 63
    assert len(set(ALL_METHOD_IDS)) == len(ALL_METHOD_IDS)
    assert not set(METHOD_IDS).intersection(S9_METHOD_IDS)


@pytest.mark.criteria("1.3", "11.13")
def test_s9_targets_match_design_table_and_development_avoids_pending():
    for method_id in S9_METHOD_IDS:
        assert registry._METHOD_TARGETS[method_id] == EXPECTED_S9_TARGETS[method_id]
    # Final aliases carry the single final static target: the pending refusal
    # target before freeze, the selected fallback target after freeze.
    for method_id in registry.S9_ALL_PENDING_FREEZE_IDS:
        assert registry._METHOD_TARGETS[method_id] == registry.S9_FINAL_STATIC_TARGET
    if registry.S9_FREEZE_APPLIED:
        assert registry.S9_FINAL_STATIC_TARGET == registry.S9_FROZEN_STATIC_TARGET
    else:
        assert registry.S9_FINAL_STATIC_TARGET == S9_PENDING_FREEZE_TARGET
    for method_id in S9_METHOD_IDS:
        if method_id not in registry.S9_ALL_PENDING_FREEZE_IDS:
            assert registry._METHOD_TARGETS[method_id] != S9_PENDING_FREEZE_TARGET


@pytest.mark.criteria("1.3", "11.13", "13.3")
def test_every_pending_alias_raises_not_frozen_before_freeze(monkeypatch):
    # The pending target itself always refuses.  After the freeze edit the
    # final aliases no longer point at it, so re-point them for this check.
    for method_id in registry.S9_ALL_PENDING_FREEZE_IDS:
        monkeypatch.setitem(
            registry._METHOD_TARGETS, method_id, S9_PENDING_FREEZE_TARGET
        )
    for method_id in registry.S9_ALL_PENDING_FREEZE_IDS:
        match = get_method(method_id)
        with pytest.raises(NotFrozenError, match="R5 method/config freeze"):
            match([], [], object())


@pytest.mark.criteria("11.13")
def test_pending_to_selected_target_transition_is_one_registry_edit(monkeypatch):
    selected = "engine.methods.b3_repair:match"
    for method_id in registry.S9_ALL_PENDING_FREEZE_IDS:
        monkeypatch.setitem(registry._METHOD_TARGETS, method_id, selected)
    for method_id in registry.S9_ALL_PENDING_FREEZE_IDS:
        assert get_method(method_id) is get_method("B3-repair")


@pytest.mark.criteria("1.3", "1.6")
def test_unknown_method_error_behavior_is_still_v3_facing():
    with pytest.raises(UnknownMethodError) as caught:
        get_method("S9-not-a-real-id")
    message = str(caught.value)
    assert "S9-not-a-real-id" in message
    for method_id in METHOD_IDS:
        assert method_id in message
    assert "S9-Static-Main" not in message


@pytest.mark.criteria("1.4")
def test_s9_config_hashes_child_parent_and_records_canonical_id(tmp_path):
    parent = _write_parent(tmp_path)
    config = _write_config(tmp_path)
    loaded = load_s9_config(config)

    assert loaded.config_id == "S9D_STATIC_500x10"
    assert loaded.config_ids == ("S9D_STATIC_500x10",)
    assert loaded.parent_path == parent.resolve()
    assert loaded.parent_sha256 == hashlib.sha256(parent.read_bytes()).hexdigest()
    assert loaded.config_sha256 == hashlib.sha256(config.read_bytes()).hexdigest()
    assert loaded.config_hashes[str(parent.resolve())] == loaded.parent_sha256
    assert loaded.config_hashes[str(config.resolve())] == loaded.config_sha256
    assert loaded.seed_role == "development"
    assert loaded.seeds == DEVELOPMENT_SEEDS


@pytest.mark.criteria("1.4", "2.3", "2.4")
@pytest.mark.parametrize("seed0", [1000, 1100, 1299])
def test_s9_config_rejects_protected_v3_seeds(tmp_path, seed0):
    _write_parent(tmp_path)
    config = _write_config(tmp_path, seed0=seed0, n_seeds=1)
    with pytest.raises(S9ConfigError, match="protected v3 reported range"):
        load_s9_config(config)


@pytest.mark.criteria("1.4", "2.4")
def test_s9_config_rejects_v3_and_method_aliases(tmp_path):
    _write_parent(tmp_path)
    v3_alias = _write_config(tmp_path, config_id="E1_small")
    with pytest.raises(S9ConfigError, match="v3 result/config alias"):
        load_s9_config(v3_alias)

    aliased_method = _write_config(
        tmp_path, methods='["S9-static-main", "Proposed"]'
    )
    with pytest.raises(S9ConfigError, match="non-canonical method alias"):
        load_s9_config(aliased_method)


@pytest.mark.criteria("1.4")
def test_config_method_validation_uses_combined_not_v3_tuple():
    assert validate_method_ids(["Proposed", "S9-Diag-Add-all", "B3-repair"])
    with pytest.raises(S9ConfigError, match="unknown method id"):
        validate_method_ids(["S9-does-not-exist"])
    with pytest.raises(S9ConfigError, match="non-canonical method alias"):
        validate_method_ids(["S9-b3-repair"])


@pytest.mark.criteria("2.1", "2.2", "2.9")
def test_seed_roles_are_disjoint_and_role_checked():
    assert set(DEVELOPMENT_SEEDS).isdisjoint(CONFIRMATORY_SEEDS)
    assert set(DEVELOPMENT_SEEDS).isdisjoint(RECOVERY_SEEDS)
    assert set(CONFIRMATORY_SEEDS).isdisjoint(RECOVERY_SEEDS)
    assert set(DEVELOPMENT_SEEDS).isdisjoint(range(1000, 1300))
    assert validate_seeds([1300, 1329], seed_role="development") == (1300, 1329)
    with pytest.raises(S9ConfigError, match="outside the recovery range"):
        validate_seeds([1400], seed_role="recovery")


@pytest.mark.criteria("1.4")
def test_frozen_stats_copy_is_value_identical_and_hash_covered():
    assert DEFAULT_STATS_CONFIG.is_file()
    assert verify_frozen_stats()
    with DEFAULT_STATS_CONFIG.open("rb") as handle:
        s9_stats = tomllib.load(handle)
    with FROZEN_STATS_CONFIG.open("rb") as handle:
        v3_stats = tomllib.load(handle)
    assert s9_stats == v3_stats
    assert s9_stats["stats"] == {
        "decimals": 6,
        "zero_method": "wilcox",
        "n_resamples": 9999,
        "ci_method": "BCa",
        "rng_seed": 20250602,
        "n_permutations": 9999,
        "perm_seed": 20250603,
    }


@pytest.mark.criteria("1.4")
def test_shared_manifest_settings_are_hash_covered():
    assert DEFAULT_SHARED_MANIFEST == S9_CONFIG_DIR / "s9_manifest.toml"
    manifest = load_shared_manifest()
    assert manifest.sha256 == sha256_file(DEFAULT_SHARED_MANIFEST)
    assert manifest.raw["hash_algorithm"] == "sha256"
    assert manifest.settings["stats_config"] == "stats.toml"
    assert manifest.settings["parent_config"] == "../baseline.toml"
    assert manifest.settings["family_definitions"]["static_primary"] == "S9_PRIMARY_STATIC"


@pytest.mark.criteria("1.3")
def test_canonical_config_id_surface_matches_design_tokens():
    assert "S9D_STATIC_500x10" in CANONICAL_CONFIG_IDS
    assert "S9D_STATIC_250x25" in CANONICAL_CONFIG_IDS
    assert "S9D_EXACT_50x5" in CANONICAL_CONFIG_IDS
    assert "S9D_EXACT_300x30" in CANONICAL_CONFIG_IDS
    assert "S9D_CAND_EXACT_250x25" in CANONICAL_CONFIG_IDS
    assert "S9C_EXACT_300x30" in CANONICAL_CONFIG_IDS
    assert "S9R_p020" in CANONICAL_CONFIG_IDS
    assert "S9R_p030" in CANONICAL_CONFIG_IDS
    assert "E1_small" not in CANONICAL_CONFIG_IDS
    assert "E1_exact" not in CANONICAL_CONFIG_IDS
