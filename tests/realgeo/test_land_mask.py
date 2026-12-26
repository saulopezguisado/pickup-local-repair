"""Tests for the San Francisco land mask (v3, D14 input).

The known-point and pitch checks use the committed derived coastline file, so they need no raw
OpenStreetMap download. The synthetic square checks the land-on-left rule, including corners,
without depending on the data.
"""

from __future__ import annotations

import csv

import pytest

from evaluation.realgeo.extract_pitches import OUT_DIR
from evaluation.realgeo.land_mask import LandMask

PITCHES_CSV = OUT_DIR / "sf_soccer_pitches.csv"

# Expected results were chosen from geography before the mask was run.
KNOWN_POINTS = [
    pytest.param(37.8215, -122.4230, False, id="bay-water-south-of-alcatraz"),
    pytest.param(37.7714, -122.4607, True, id="golden-gate-park-conservatory"),
    pytest.param(37.8270, -122.4230, True, id="alcatraz-island-centre"),
    pytest.param(37.7700, -122.5300, False, id="pacific-offshore-ocean-beach"),
]


@pytest.fixture(scope="module")
def mask() -> LandMask:
    return LandMask.from_csv()


@pytest.mark.parametrize(("lat", "lon", "expected_land"), KNOWN_POINTS)
def test_known_points(mask, lat, lon, expected_land):
    is_land, _ = mask.classify(lat, lon)
    assert is_land is expected_land


def test_every_pitch_is_on_land(mask):
    with PITCHES_CSV.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 97
    water = [
        (r["kind"], r["osm_id"], r["lat"], r["lon"])
        for r in rows
        if not mask.classify(float(r["lat"]), float(r["lon"]))[0]
    ]
    assert water == []


# Square coast traversed counterclockwise, so land is inside (on the left of every edge).
SQUARE = [[(37.70, -122.50), (37.70, -122.40), (37.80, -122.40), (37.80, -122.50), (37.70, -122.50)]]


@pytest.mark.parametrize(
    ("lat", "lon", "expected_land"),
    [
        pytest.param(37.75, -122.45, True, id="inside-square"),
        pytest.param(37.85, -122.45, False, id="outside-north-edge"),
        pytest.param(37.71, -122.49, True, id="inside-near-corner"),
        pytest.param(37.81, -122.51, False, id="outside-near-corner"),
    ],
)
def test_land_is_on_the_left_of_a_counterclockwise_coast(lat, lon, expected_land):
    is_land, _ = LandMask(SQUARE).classify(lat, lon)
    assert is_land is expected_land
