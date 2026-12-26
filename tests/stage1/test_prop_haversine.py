# Feature: s2-research-engine, Property 5: Haversine invariants
"""Property test for Haversine_Distance invariants (Req 3.2).

**Property 5: Haversine invariants.** For every pair of valid coordinates
(latitude in [-90, 90], longitude in [-180, 180], finite), the
:func:`engine.cost.haversine_mi` distance in miles is:

(a) finite -- not NaN or infinite, including for antipodal points;
(b) >= 0;
(c) <= pi * R_MI (+ 1e-9), the maximum great-circle distance;
(d) symmetric in its two endpoints within 1e-9 miles absolute; and
(e) == 0 within 1e-9 for identical coordinates.

**Validates: Requirements 3.2**

The strategies deliberately mix ordinary finite floats with the hard edge
cases that stress the ``arcsin`` clamp of Req 3.2: the poles (lat +/-90), the
+/-180 longitude meridian, antipodal points, and identical points. Those cases
are also pinned as explicit ``@example`` decorators so they are always checked
regardless of the Hypothesis profile. The registered ``default`` profile drives
``max_examples``; this module does not override it.
"""

from __future__ import annotations

import math

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from engine.cost import R_MI, haversine_mi

# Maximum possible great-circle distance (antipodes), plus the Req 3.2 slack.
_MAX_DISTANCE_MI = math.pi * R_MI
_ABS_TOL = 1e-9


# Latitude / longitude strategies that blend ordinary finite values with the
# boundary values that matter for the invariants (Req 3.2 edge cases).
_LAT_SPECIAL = (-90.0, -45.0, 0.0, 45.0, 90.0)
_LON_SPECIAL = (-180.0, -90.0, 0.0, 90.0, 180.0)

_lat = st.one_of(
    st.floats(min_value=-90.0, max_value=90.0, allow_nan=False, allow_infinity=False),
    st.sampled_from(_LAT_SPECIAL),
)
_lon = st.one_of(
    st.floats(
        min_value=-180.0, max_value=180.0, allow_nan=False, allow_infinity=False
    ),
    st.sampled_from(_LON_SPECIAL),
)


@pytest.mark.criteria("3.2")
@given(lat1=_lat, lon1=_lon, lat2=_lat, lon2=_lon)
# Poles.
@example(lat1=90.0, lon1=0.0, lat2=-90.0, lon2=0.0)
@example(lat1=90.0, lon1=123.0, lat2=90.0, lon2=-45.0)
# The +/-180 longitude meridian.
@example(lat1=0.0, lon1=180.0, lat2=0.0, lon2=-180.0)
@example(lat1=10.0, lon1=180.0, lat2=10.0, lon2=180.0)
# Antipodal points (opposite ends of a diameter).
@example(lat1=12.0, lon1=34.0, lat2=-12.0, lon2=-146.0)
@example(lat1=0.0, lon1=0.0, lat2=0.0, lon2=180.0)
# Identical points.
@example(lat1=37.0, lon1=-122.0, lat2=37.0, lon2=-122.0)
@example(lat1=0.0, lon1=0.0, lat2=0.0, lon2=0.0)
def test_haversine_invariants(
    lat1: float, lon1: float, lat2: float, lon2: float
) -> None:
    """Haversine distance satisfies invariants (a)-(e) for all coordinates."""
    d = haversine_mi(lat1, lon1, lat2, lon2)

    # (a) finite, including antipodal points.
    assert math.isfinite(d), f"distance not finite: {d!r}"

    # (b) non-negative.
    assert d >= 0.0, f"distance negative: {d!r}"

    # (c) bounded by the maximum great-circle distance.
    assert d <= _MAX_DISTANCE_MI + _ABS_TOL, (
        f"distance {d!r} exceeds max great-circle distance "
        f"{_MAX_DISTANCE_MI!r}"
    )

    # (d) symmetric in its two endpoints.
    d_swapped = haversine_mi(lat2, lon2, lat1, lon1)
    assert abs(d - d_swapped) <= _ABS_TOL, (
        f"distance not symmetric: {d!r} vs {d_swapped!r}"
    )


@pytest.mark.criteria("3.2")
@given(lat=_lat, lon=_lon)
# Identical-point edge cases, including the poles and the +/-180 meridian.
@example(lat=90.0, lon=0.0)
@example(lat=-90.0, lon=180.0)
@example(lat=0.0, lon=-180.0)
@example(lat=0.0, lon=0.0)
def test_haversine_identical_is_zero(lat: float, lon: float) -> None:
    """(e) Identical coordinates give a distance of 0 within 1e-9 miles."""
    d = haversine_mi(lat, lon, lat, lon)
    assert math.isfinite(d), f"distance not finite: {d!r}"
    assert abs(d) <= _ABS_TOL, f"identical-point distance not 0: {d!r}"
