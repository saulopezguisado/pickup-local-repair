"""Tests for the population-weighted cluster centres (v3, D15).

The block-group file is committed, so these tests need no network access. The Census API is
called only by ``evaluation.realgeo.population`` when the file is rebuilt.
"""

from __future__ import annotations

import csv
import json

import numpy as np
import pytest
from shapely import wkt
from shapely.geometry import Point
from shapely.strtree import STRtree

from evaluation.realgeo.region import BLOCK_GROUPS_CSV, load_region
from evaluation.realgeo.population import ACS_VARIABLE

MANIFEST = BLOCK_GROUPS_CSV.with_suffix(".manifest.json")
BBOX = (37.70, -122.52, 37.83, -122.36)


@pytest.fixture(scope="module")
def rows():
    with BLOCK_GROUPS_CSV.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


@pytest.fixture(scope="module")
def manifest():
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def test_one_row_per_san_francisco_block_group(rows, manifest):
    assert len(rows) == manifest["block_groups"] == 681
    assert all(r["geoid"].startswith("06075") for r in rows)
    assert len({r["geoid"] for r in rows}) == len(rows)


def test_population_total_matches_manifest(rows, manifest):
    assert sum(int(r["population"]) for r in rows) == manifest["population_total"]
    assert manifest["acs_variable"] == ACS_VARIABLE == "B01003_001E"
    zero = sum(1 for r in rows if int(r["population"]) == 0)
    assert zero == manifest["block_groups_with_zero_population"] == 5


def test_centres_lie_on_land_inside_city_and_box():
    region = load_region("sf_city_land")
    rng = np.random.default_rng(11)
    lats, lons = region.sample_centres(rng, 200, BBOX)
    for lat, lon in zip(lats, lons):
        assert BBOX[0] <= lat <= BBOX[2] and BBOX[1] <= lon <= BBOX[3]
        assert region.contains(lat, lon)


def test_centres_follow_block_group_population(rows):
    """Total-variation distance between sampled and population shares is small for many draws.

    With 20,000 draws over 681 block groups the sampling noise is about 0.07, so the bound is 0.12.
    """
    region = load_region("sf_city_land")
    rng = np.random.default_rng(2024)
    lats, lons = region.sample_centres(rng, 20_000, BBOX)

    polys = [wkt.loads(r["wkt"]) for r in rows]
    pops = np.array([float(r["population"]) for r in rows])
    tree = STRtree(polys)
    counts = np.zeros(len(polys))
    for lat, lon in zip(lats, lons):
        hit = tree.query(Point(lon, lat), predicate="intersects")
        assert len(hit) >= 1, "every centre must fall inside a block group"
        counts[int(hit[0])] += 1

    sampled_share = counts / counts.sum()
    population_share = pops / pops.sum()
    tv = 0.5 * np.abs(sampled_share - population_share).sum()
    assert tv < 0.12
    assert counts[pops == 0].sum() == 0, "zero-population block groups must never be chosen"
