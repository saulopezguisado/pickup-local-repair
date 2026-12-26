"""Fixture instances for S10 tests (design "Test helpers"; Fixture_Seeds 0 to 999 only)."""
from __future__ import annotations

import dataclasses
import functools

from hypothesis import strategies as st

from evaluation.s10 import constants as C
from evaluation.s10.config import CellSpec, load_cells
from evaluation.s10.placement import build_instance

#: Seed strategy: Fixture_Seeds only (R2.5).
fixture_seeds = st.integers(min_value=C.FIXTURE_SEED_RANGE[0], max_value=C.FIXTURE_SEED_RANGE[1])


@functools.lru_cache(maxsize=None)
def all_cells() -> dict[str, CellSpec]:
    return {c.config_id: c for c in load_cells("pilot")}


def cell(config_id: str) -> CellSpec:
    return all_cells()[config_id]


def baseline_cell() -> CellSpec:
    return cell(C.BASELINE_CELL)


def small_cell(config_id: str = C.BASELINE_CELL, *, placement_mode: str | None = None) -> CellSpec:
    """The named Cell shrunk to 60 players, 4 games and 4 fields (fast property tests)."""
    base = cell(config_id)
    scenario = dataclasses.replace(base.scenario, n_players=60, n_games=4, n_fields=4)
    return dataclasses.replace(
        base,
        scenario=scenario,
        field_count=4,
        placement_mode=placement_mode or base.placement_mode,
    )


def fixture_instance(config_id: str, seed: int):
    """Instance of a full-size Cell on a Fixture_Seed."""
    assert C.FIXTURE_SEED_RANGE[0] <= seed <= C.FIXTURE_SEED_RANGE[1]
    return build_instance(cell(config_id), seed)
