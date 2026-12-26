"""Haversine reference-fixture test (Requirement 3.3).

Req 3.3 requires that ``engine.cost.haversine_mi`` match every reference value
in a fixture of at least three coordinate pairs -- at least one under 1 mile,
one between 1 and 100 miles, and one over 1000 miles -- within **0.5 % relative
error**, and that the fixture record the *published source* of each reference
value.

No reference value here is invented (project steering: "verify, don't guess;
cite the source"). The references come from two kinds of citable sources, both
of which use the **spherical great-circle (Haversine) model** that the engine
implements -- not an ellipsoidal (Vincenty/geodesic) model -- so they stay well
inside the 0.5 % tolerance:

1.  **Analytic equator references (< 1 mi and 1-100 mi bands).**
    For two points on the equator (latitude 0) separated only in longitude by
    Δλ, the Haversine formula

        a = sin²(Δφ/2) + cos φ₁ · cos φ₂ · sin²(Δλ/2)
        d = 2R · arcsin(√a)

    collapses (φ₁ = φ₂ = 0, Δφ = 0) to the exact closed form

        d = 2R · arcsin(sin(Δλ/2)) = R · Δλ(radians).

    This is a direct consequence of the published Haversine formula
    (Wikipedia, "Haversine formula",
    https://en.wikipedia.org/wiki/Haversine_formula) evaluated with the
    IUGG mean Earth radius R = 6371.0088 km
    (International Union of Geodesy and Geophysics mean radius; see the Rosetta
    Code note below and the engine's own ``R_MI`` derivation). The reference
    distance in miles uses the exact conversion 1 mile = 1.609344 km
    (international mile; NIST Handbook 44 / international yard-and-pound
    agreement of 1959). Because the engine uses this same radius and the same
    spherical formula, these references are exact up to floating-point error
    (observed relative error ~1e-16), not an approximation.

2.  **Published city/airport great-circle reference (> 1000 mi band).**
    Nashville Int'l (BNA, 36.12, -86.67) to Los Angeles Int'l (LAX,
    33.94, -118.40). Rosetta Code's "Haversine formula" task publishes the
    great-circle distance for exactly these coordinates as
    **2886.44444283798329974715782394574671655 km using R = 6371.0 km**
    (the IUGG mean radius), computed with the spherical Haversine formula.
    Source: https://rosettacode.org/wiki/Haversine_formula (task description,
    "6371.0 km -> 2886.44444283798329974715782394574671655 km"). Converted to
    miles with 1 mile = 1.609344 km. The engine (R = 6371.0088 km) differs from
    the R = 6371.0 km reference only by the radius ratio, well under 0.5 %
    (observed relative error ~1.4e-6).

An independent published cross-check in the same > 1000 mi band -- Big Ben,
London (51.5007, -0.1246) to the Statue of Liberty, New York (40.6892,
-74.0445) = **5574.8 km with R = 6371 km** (GeeksforGeeks, "Haversine formula
to find distance between two points on a sphere",
https://www.geeksforgeeks.org/haversine-formula-to-find-distance-between-two-points-on-a-sphere/)
-- is included and also matches within 0.5 % (observed ~8.6e-6), corroborating
that the equator analytic references are sound.

Content from the cited web sources was rephrased for compliance with licensing
restrictions; only the numeric reference values and coordinates are reproduced.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import pytest

from engine.cost import haversine_mi

# Exact international mile, in kilometers (1959 international yard-and-pound
# agreement; NIST Handbook 44). Used to convert km references to miles.
_KM_PER_MILE = 1.609344

# IUGG mean Earth radius in km, used to derive the analytic equator references
# (same radius the engine's R_MI is built from).
_R_KM_IUGG = 6371.0088

# Req 3.3 tolerance: 0.5 % relative error.
_REL_TOL = 0.005


def _equator_longitude_reference_mi(delta_lon_deg: float) -> float:
    """Analytic great-circle distance (miles) for two equator points Δλ apart.

    On the equator the Haversine formula reduces to d = R · Δλ(radians); see the
    module docstring. Returned in miles via the exact 1 mi = 1.609344 km.
    """
    d_km = _R_KM_IUGG * math.radians(delta_lon_deg)
    return d_km / _KM_PER_MILE


@dataclass(frozen=True)
class ReferencePair:
    """One fixture entry: coordinates, reference distance (mi), and its source."""

    name: str
    lat1: float
    lon1: float
    lat2: float
    lon2: float
    expected_mi: float
    source: str


# --------------------------------------------------------------------------- #
# The fixture: >= 3 pairs spanning < 1 mi, 1-100 mi, and > 1000 mi.
# Every ``expected_mi`` is looked up / derived from the cited source; none is
# invented (Req 3.3; project steering "verify, don't guess").
# --------------------------------------------------------------------------- #
REFERENCE_PAIRS: tuple[ReferencePair, ...] = (
    # --- Band 1: under 1 mile -------------------------------------------- #
    ReferencePair(
        name="equator_0p01deg_under_1mi",
        lat1=0.0,
        lon1=0.0,
        lat2=0.0,
        lon2=0.01,
        # d = R(6371.0088 km) · 0.01° in radians, /1.609344 ≈ 0.69093 mi.
        expected_mi=_equator_longitude_reference_mi(0.01),
        source=(
            "Analytic equator case of the Haversine formula "
            "(https://en.wikipedia.org/wiki/Haversine_formula): d = R·Δλ(rad) "
            "with R = 6371.0088 km (IUGG mean radius); 1 mi = 1.609344 km "
            "(1959 international mile, NIST Handbook 44)."
        ),
    ),
    # --- Band 2: between 1 and 100 miles --------------------------------- #
    ReferencePair(
        name="equator_1deg_1_to_100mi",
        lat1=0.0,
        lon1=0.0,
        lat2=0.0,
        lon2=1.0,
        # d = R(6371.0088 km) · 1° in radians, /1.609344 ≈ 69.093 mi.
        expected_mi=_equator_longitude_reference_mi(1.0),
        source=(
            "Analytic equator case of the Haversine formula "
            "(https://en.wikipedia.org/wiki/Haversine_formula): d = R·Δλ(rad) "
            "with R = 6371.0088 km (IUGG mean radius); 1 mi = 1.609344 km "
            "(1959 international mile, NIST Handbook 44)."
        ),
    ),
    # --- Band 3: over 1000 miles ----------------------------------------- #
    ReferencePair(
        name="bna_to_lax_over_1000mi",
        lat1=36.12,
        lon1=-86.67,
        lat2=33.94,
        lon2=-118.40,
        # Rosetta Code publishes 2886.44444283798... km for these exact
        # coordinates with R = 6371.0 km (spherical Haversine). /1.609344 mi.
        expected_mi=2886.44444283798329974715782394574671655 / _KM_PER_MILE,
        source=(
            "Rosetta Code, 'Haversine formula' task "
            "(https://rosettacode.org/wiki/Haversine_formula): BNA "
            "(36.12, -86.67) to LAX (33.94, -118.40) = "
            "2886.44444283798329974715782394574671655 km with R = 6371.0 km "
            "(spherical Haversine); 1 mi = 1.609344 km."
        ),
    ),
    # Independent published cross-check in the > 1000 mi band.
    ReferencePair(
        name="bigben_to_statue_of_liberty_crosscheck",
        lat1=51.5007,
        lon1=-0.1246,
        lat2=40.6892,
        lon2=-74.0445,
        # GeeksforGeeks publishes 5574.8 km for these coordinates with R = 6371
        # km (spherical Haversine). /1.609344 mi.
        expected_mi=5574.8 / _KM_PER_MILE,
        source=(
            "GeeksforGeeks, 'Haversine formula to find distance between two "
            "points on a sphere' "
            "(https://www.geeksforgeeks.org/haversine-formula-to-find-distance-"
            "between-two-points-on-a-sphere/): Big Ben (51.5007, -0.1246) to "
            "Statue of Liberty (40.6892, -74.0445) = 5574.8 km with R = 6371 "
            "km (spherical Haversine); 1 mi = 1.609344 km."
        ),
    ),
)


def _relative_error(got: float, expected: float) -> float:
    """Relative error |got - expected| / |expected| (expected is non-zero)."""
    return abs(got - expected) / abs(expected)


def test_fixture_covers_the_three_required_distance_bands() -> None:
    """The fixture must have >= 1 pair in each required band (Req 3.3)."""
    bands = {"under_1": 0, "between_1_and_100": 0, "over_1000": 0}
    for pair in REFERENCE_PAIRS:
        if pair.expected_mi < 1.0:
            bands["under_1"] += 1
        elif pair.expected_mi <= 100.0:
            bands["between_1_and_100"] += 1
        elif pair.expected_mi > 1000.0:
            bands["over_1000"] += 1

    assert bands["under_1"] >= 1, "fixture needs a pair under 1 mile"
    assert bands["between_1_and_100"] >= 1, "fixture needs a pair in 1-100 miles"
    assert bands["over_1000"] >= 1, "fixture needs a pair over 1000 miles"
    assert len(REFERENCE_PAIRS) >= 3, "fixture needs at least 3 coordinate pairs"


def test_every_reference_pair_records_a_published_source() -> None:
    """Req 3.3: the fixture records the published source of each reference."""
    for pair in REFERENCE_PAIRS:
        assert pair.source.strip(), f"{pair.name} is missing its source"
        # A citation must point at an authority (a URL here).
        assert "http" in pair.source, (
            f"{pair.name} source must cite a published reference (URL)"
        )


# Also validates Req 3.1: this checks that haversine_mi returns the
# Haversine_Distance in miles computed with the Glossary formula and
# R = 3958.7613 (engine.cost.R_MI), by matching each pair against its published
# reference value. The value-computation criterion (3.1) and the fixture-match
# criterion (3.3) are exercised by the same assertion.
@pytest.mark.criteria("3.1", "3.3")
@pytest.mark.parametrize("pair", REFERENCE_PAIRS, ids=lambda p: p.name)
def test_haversine_matches_reference_within_half_percent(
    pair: ReferencePair,
) -> None:
    """``haversine_mi`` matches each reference within 0.5 % relative (Req 3.1, 3.3)."""
    got = haversine_mi(pair.lat1, pair.lon1, pair.lat2, pair.lon2)
    rel = _relative_error(got, pair.expected_mi)
    assert rel <= _REL_TOL, (
        f"{pair.name}: haversine_mi={got:.6f} mi vs reference "
        f"{pair.expected_mi:.6f} mi (source: {pair.source}); relative error "
        f"{rel:.3%} exceeds the 0.5% tolerance of Req 3.3"
    )


@pytest.mark.criteria("3.3")
def test_haversine_is_symmetric_on_the_fixture() -> None:
    """Swapping the two endpoints yields the same distance (sanity check)."""
    for pair in REFERENCE_PAIRS:
        forward = haversine_mi(pair.lat1, pair.lon1, pair.lat2, pair.lon2)
        reverse = haversine_mi(pair.lat2, pair.lon2, pair.lat1, pair.lon1)
        assert abs(forward - reverse) <= 1e-9, (
            f"{pair.name}: distance not symmetric "
            f"({forward!r} vs {reverse!r})"
        )
