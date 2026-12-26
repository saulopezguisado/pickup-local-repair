"""V3.A11 goal (c): acceptance test for the OSRM road-distance calibration sample.

The offline checks read the committed sample and manifest under
``evaluation/calibration`` and make no network calls.

Nothing is written to disk.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from engine.cost import haversine_mi_np

ROOT = Path(__file__).resolve().parents[2]
CALIB_DIR = ROOT / "evaluation" / "calibration"
SAMPLE_CSV = CALIB_DIR / "osrm_sample.csv"
MANIFEST_JSON = CALIB_DIR / "osrm_calibration_manifest.json"

MILE_M = 1609.344
RATIO_LO = 1.0
RATIO_HI = 3.0
EXPECTED_ROWS = 200
EXPECTED_PER_STRATUM = {"0-2": 67, "2-5": 67, "5-10": 66}

# Fixed known pair: the first sample row, identified by pitch id and block-group GEOID.
KNOWN_PITCH_ID = "relation/14709837"
KNOWN_GEOID = "060750231021"


def _load_rows() -> list[dict]:
    with SAMPLE_CSV.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _load_manifest() -> dict:
    return json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))


def _known_row(rows: list[dict]) -> dict:
    matches = [
        r for r in rows if r["pitch_id"] == KNOWN_PITCH_ID and r["geoid"] == KNOWN_GEOID
    ]
    assert len(matches) == 1, (
        f"expected one row for {KNOWN_PITCH_ID} / {KNOWN_GEOID}, found {len(matches)}"
    )
    return matches[0]


def test_known_pair_road_over_haversine_is_within_band():
    row = _known_row(_load_rows())
    road_m = float(row["road_m"])
    hav_m = float(row["haversine_m"])
    ratio = road_m / hav_m

    assert RATIO_LO <= ratio <= RATIO_HI
    assert road_m >= hav_m


def test_known_pair_haversine_recomputed_matches_csv_within_half_metre():
    row = _known_row(_load_rows())
    hav_mi = float(
        haversine_mi_np(
            float(row["pitch_lat"]),
            float(row["pitch_lon"]),
            float(row["centroid_lat"]),
            float(row["centroid_lon"]),
        )
    )

    assert abs(hav_mi * MILE_M - float(row["haversine_m"])) <= 0.5


def test_every_row_ratio_equals_road_over_haversine():
    for row in _load_rows():
        road_m = float(row["road_m"])
        hav_m = float(row["haversine_m"])
        ratio = float(row["ratio"])
        assert abs(ratio - road_m / hav_m) <= 1e-9, (row["pitch_id"], row["geoid"])


def test_every_row_ratio_is_within_band():
    for row in _load_rows():
        ratio = float(row["ratio"])
        assert RATIO_LO <= ratio <= RATIO_HI, (row["pitch_id"], row["geoid"], ratio)


def test_every_row_stratum_label_matches_manifest_bounds():
    strata = _load_manifest()["sample"]["strata"]
    inclusive = {label for label, s in strata.items() if s["upper_inclusive"]}
    assert inclusive == {"5-10"}

    for row in _load_rows():
        label = row["stratum"]
        assert label in strata, (row["pitch_id"], row["geoid"], label)
        s = strata[label]
        hav_mi = float(row["haversine_mi"])
        lo, hi = s["lower_mi"], s["upper_mi"]
        if s["upper_inclusive"]:
            inside = lo <= hav_mi <= hi
        else:
            inside = lo <= hav_mi < hi
        assert inside, (row["pitch_id"], row["geoid"], label, hav_mi)


def test_sample_counts_and_summary_match_manifest():
    rows = _load_rows()
    manifest = _load_manifest()
    summary = manifest["summary"]
    strata = manifest["sample"]["strata"]

    assert len(rows) == EXPECTED_ROWS
    assert summary["n_pairs"] == EXPECTED_ROWS
    assert dict(Counter(row["stratum"] for row in rows)) == EXPECTED_PER_STRATUM
    for label, expected in EXPECTED_PER_STRATUM.items():
        assert strata[label]["drawn"] == expected

    ratios = np.array([float(row["ratio"]) for row in rows])
    assert abs(float(np.mean(ratios)) - summary["ratio_mean"]) <= 1e-9
    assert abs(float(np.median(ratios)) - summary["ratio_median"]) <= 1e-9
