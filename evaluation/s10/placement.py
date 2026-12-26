"""S10 placement overlay and instance builder (design "Instance builder and placement"; R5).

``build_instance(cell, seed)`` calls ``evaluation.generator.generate`` unchanged. In
the two placement Cells it then replaces only the latitude and longitude of the
initial players, in their original order. Games, availability windows, ids, config
and metadata are untouched (R5.1, R5.12, R5.15). Coordinates come from a stream that
depends only on the seed, the S10 placement tag and the mode code (R5.7); the
generator's own stream is never consumed and ``hash()`` is never used (R5.9).
"""
from __future__ import annotations

import dataclasses
from typing import Any, Optional

import numpy as np

from engine import Instance
from evaluation import generator as gen
from evaluation.s10 import constants as C

MODE_UNIFORM_LAND = 1
MODE_FIELD_CONCENTRATED = 2
MODE_CODES = {"uniform_land": MODE_UNIFORM_LAND, "field_concentrated": MODE_FIELD_CONCENTRATED}
#: Field_Concentrated standard deviation in miles (R5.5).
FIELD_SD_MI = 0.5
REJECTION_FAILURE_PREFIX = "placement_rejection_limit"


class PlacementRejectionError(RuntimeError):
    """The placement did not accept every player within 1,000 rounds (R5.11).

    The runner records it as a failure row whose description starts with
    ``placement_rejection_limit``.
    """


def placement_rng(seed: int, mode: str) -> np.random.Generator:
    """The placement stream: depends only on the seed, the S10 tag and the mode."""
    code = MODE_CODES[mode]
    return np.random.default_rng(np.random.SeedSequence([int(seed), C.PLACEMENT_STREAM_TAG, code]))


def game_pitch_set(games) -> tuple[tuple[float, float], ...]:
    """Distinct (lat, lon) pairs of the games, sorted ascending (Glossary)."""
    return tuple(sorted({(float(g.lat), float(g.lon)) for g in games}))


def place_players(
    inst: Instance,
    scenario: gen.ScenarioParams,
    seed: int,
    mode: str,
    *,
    region: Optional[Any] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """New (lat, lon) arrays for the initial players of ``inst`` in ``mode`` (R5.5, R5.6).

    ``region`` defaults to the scenario's region (``sf_city_land``); tests may pass a stand-in
    with ``contains(lat, lon)``.
    """
    if mode not in MODE_CODES:
        raise ValueError(f"unknown placement mode {mode!r}")
    if region is None:
        region = gen._region_for(scenario.region)
    if region is None:
        raise ValueError("S10 placement needs a city-and-land region (sf_city_land)")
    bbox = tuple(float(v) for v in scenario.bbox)
    min_lat, min_lon, max_lat, max_lon = bbox
    n = len(inst.players)
    rng = placement_rng(seed, mode)

    if mode == "uniform_land":

        def draw(k: int):
            return (
                rng.uniform(min_lat, max_lat, size=k),
                rng.uniform(min_lon, max_lon, size=k),
            )

    else:
        pitches = game_pitch_set(inst.games)
        centre_lats = np.array([p[0] for p in pitches], dtype=float)
        centre_lons = np.array([p[1] for p in pitches], dtype=float)

        def draw(k: int):
            return gen._sample_clustered(rng, k, centre_lats, centre_lons, FIELD_SD_MI, bbox)

    try:
        return gen._rejection_sample(n, draw, bbox, region)
    except RuntimeError as exc:
        if "rejection sampling accepted" in str(exc):
            raise PlacementRejectionError(f"{REJECTION_FAILURE_PREFIX}: {exc}") from exc
        raise


def build_instance(cell, seed: int, *, region: Optional[Any] = None) -> Instance:
    """The Cell's instance for ``seed``: generator output plus the placement overlay."""
    inst = gen.generate(int(seed), cell.scenario)
    if cell.placement_mode == "clustered":
        return inst
    lats, lons = place_players(inst, cell.scenario, int(seed), cell.placement_mode, region=region)
    players = tuple(
        dataclasses.replace(p, lat=float(lats[i]), lon=float(lons[i]))
        for i, p in enumerate(inst.players)
    )
    return Instance(players=players, games=inst.games, config=inst.config, metadata=inst.metadata)
