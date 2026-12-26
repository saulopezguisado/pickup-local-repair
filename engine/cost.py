"""Cost components for the PitchUp engine (Req 3).

Three pure functions, each with a vectorized and/or scalar form, so that every
Method scores edges identically:

- :func:`haversine_mi_np` / :func:`haversine_mi` -- Haversine_Distance in miles.
- :func:`temporal_compat` -- Temporal_Compatibility T(i, j) in [0, 1].
- :func:`edge_cost` -- Edge_Cost c_ij in [0, 1].

Design notes (design.md, "Cost functions"):

- ``R_MI = 6371.0088 / 1.609344`` is the IUGG mean Earth radius (6371.0088 km)
  expressed in miles (~ 3958.7613).
- The Haversine ``arcsin`` argument is clamped to [0, 1] via
  ``np.minimum(1.0, np.sqrt(h))`` so antipodal and rounding cases stay finite
  (Req 3.2).
- The scalar :func:`haversine_mi` is defined as the 1-element case of the NumPy
  function, so scalar and vectorized results agree bit-for-bit (Req 3.10).
- :func:`edge_cost` clamps nothing: inside the eligibility graph ``d <= r`` and
  ``T in [0, 1]`` so ``c in [0, 1]`` (Req 3.5).
- Every function validates its arguments and raises
  :class:`engine.model.ValidationError` naming the offending argument before
  returning a value (Req 3.9).

Haversine distance is a reproducible proxy for travel cost; road travel time is
out of scope (P14, Req 3.7 -- see ``engine/LIMITATIONS.md``).

Only the standard library and NumPy are used here (Req 1.2).
"""

from __future__ import annotations

import math

import numpy as np

from engine.model import OVERLAP_NORMS, ValidationError

__all__ = ["R_MI", "haversine_mi_np", "haversine_mi", "temporal_compat", "edge_cost"]

# Mean Earth radius in miles: 6371.0088 km (IUGG mean radius) / 1.609344 km-per-mile.
R_MI = 6371.0088 / 1.609344  # ~ 3958.7613 mi


# ---------------------------------------------------------------------------
# Argument validation helpers
# ---------------------------------------------------------------------------
def _fail(argument: str, message: str) -> "ValidationError":
    """Build a ``ValidationError`` for a bad cost-function argument (Req 3.9)."""
    return ValidationError([("cost", argument, message)])


def _finite_scalar(value, argument: str) -> float:
    """Return ``value`` as a finite float or raise naming ``argument``.

    Rejects booleans, non-numbers, NaN, and infinities (Req 3.9).
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _fail(argument, f"{argument} must be a real number")
    f = float(value)
    if not math.isfinite(f):
        raise _fail(argument, f"{argument} must be finite (not NaN or infinite)")
    return f


def _check_lat(value, argument: str) -> float:
    f = _finite_scalar(value, argument)
    if not (-90.0 <= f <= 90.0):
        raise _fail(argument, f"{argument} (latitude) must be in [-90, 90]")
    return f


def _check_lon(value, argument: str) -> float:
    f = _finite_scalar(value, argument)
    if not (-180.0 <= f <= 180.0):
        raise _fail(argument, f"{argument} (longitude) must be in [-180, 180]")
    return f


# ---------------------------------------------------------------------------
# Haversine distance
# ---------------------------------------------------------------------------
def haversine_mi_np(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Vectorized Haversine_Distance in miles with NumPy broadcasting (Req 3.1).

    Inputs are decimal degrees with latitude in [-90, 90] and longitude in
    [-180, 180]; array-like inputs broadcast against each other. The ``arcsin``
    argument is clamped to [0, 1] so antipodal and rounding cases stay finite
    (Req 3.2). Raises :class:`ValidationError` naming the offending argument on
    any NaN/infinite value or out-of-range coordinate (Req 3.9).
    """
    arrs = {
        "lat1": np.asarray(lat1, dtype=np.float64),
        "lon1": np.asarray(lon1, dtype=np.float64),
        "lat2": np.asarray(lat2, dtype=np.float64),
        "lon2": np.asarray(lon2, dtype=np.float64),
    }

    # Validate before computing (Req 3.9): finiteness and coordinate ranges.
    for name, a in arrs.items():
        if not np.all(np.isfinite(a)):
            raise _fail(name, f"{name} must be finite (not NaN or infinite)")
    for name in ("lat1", "lat2"):
        if not np.all((arrs[name] >= -90.0) & (arrs[name] <= 90.0)):
            raise _fail(name, f"{name} (latitude) must be in [-90, 90]")
    for name in ("lon1", "lon2"):
        if not np.all((arrs[name] >= -180.0) & (arrs[name] <= 180.0)):
            raise _fail(name, f"{name} (longitude) must be in [-180, 180]")

    phi1 = np.radians(arrs["lat1"])
    phi2 = np.radians(arrs["lat2"])
    dphi = np.radians(arrs["lat2"] - arrs["lat1"])
    dlam = np.radians(arrs["lon2"] - arrs["lon1"])

    h = (
        np.sin(dphi / 2.0) ** 2
        + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2.0) ** 2
    )
    # Clamp the arcsin argument to [0, 1] so antipodal / rounding cases are
    # finite (Req 3.2).
    arg = np.minimum(1.0, np.sqrt(h))
    return 2.0 * R_MI * np.arcsin(arg)


def haversine_mi(lat1, lon1, lat2, lon2) -> float:
    """Scalar Haversine_Distance in miles (Req 3.1).

    Defined as the 1-element case of :func:`haversine_mi_np` so scalar and
    vectorized results agree bit-for-bit (Req 3.10). Validation and clamping are
    inherited from the vectorized function (Req 3.2, 3.9).
    """
    # Reject non-scalar inputs so the result is unambiguously a float; the
    # per-argument validation itself happens inside haversine_mi_np.
    for name, value in (
        ("lat1", lat1),
        ("lon1", lon1),
        ("lat2", lat2),
        ("lon2", lon2),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise _fail(name, f"{name} must be a real number")
    result = haversine_mi_np(lat1, lon1, lat2, lon2)
    return float(result)


# ---------------------------------------------------------------------------
# Temporal compatibility
# ---------------------------------------------------------------------------
def temporal_compat(a: int, b: int, s: int, e: int, norm: str = "game") -> float:
    """Temporal_Compatibility T(i, j) in [0, 1] (Req 3.4).

    Operates on integer Engine_Time (seconds). With a Player window [a, b] and a
    Game interval [s, e]::

        T = max(0, (min(b, e) - max(a, s)) / (e - s))

    T = 1 when [s, e] is contained in [a, b]; T = 0 when the intervals do not
    overlap or only touch at a single endpoint. ``norm`` selects the
    denominator (decision D22): ``"game"`` (default) uses ``e - s`` as above;
    ``"player"`` uses ``b - a`` instead. Raises :class:`ValidationError` naming
    the offending argument on any NaN/infinite value, when an interval's start
    is not strictly before its end (Req 3.9), or when ``norm`` is not one of
    :data:`engine.model.OVERLAP_NORMS`.
    """
    if not isinstance(norm, str) or norm not in OVERLAP_NORMS:
        raise _fail("overlap_norm", 'overlap_norm must be "game" or "player"')

    af = _finite_scalar(a, "a")
    bf = _finite_scalar(b, "b")
    sf = _finite_scalar(s, "s")
    ef = _finite_scalar(e, "e")

    if not (af < bf):
        raise _fail("a", "player window start must be before end (a < b)")
    if not (sf < ef):
        raise _fail("s", "game interval start must be before end (s < e)")

    overlap = min(bf, ef) - max(af, sf)
    if overlap <= 0.0:
        return 0.0
    duration = (ef - sf) if norm == "game" else (bf - af)
    t = overlap / duration
    # The contained case can produce values marginally above 1 only through
    # float error; clamp to the [0, 1] contract (Req 3.4). overlap > 0 already
    # rules out values below 0.
    if t > 1.0:
        return 1.0
    return t


# ---------------------------------------------------------------------------
# Edge cost
# ---------------------------------------------------------------------------
def edge_cost(d: float, t: float, r: float, alpha: float) -> float:
    """Edge_Cost c_ij for a Geometry_Based_Edge (Req 3.5, 3.6, 3.8).

    ``c = alpha * (d / r) + (1 - alpha) * (1 - t)``. No clamping is applied:
    inside the eligibility graph ``d <= r`` and ``t in [0, 1]`` so ``c in
    [0, 1]``. When ``alpha = 1`` this is ``d / r``; when ``alpha = 0`` it is
    ``1 - t``. Raises :class:`ValidationError` naming the offending argument on
    any NaN/infinite value, ``r <= 0``, or ``alpha`` outside [0, 1] (Req 3.9).
    """
    df = _finite_scalar(d, "d")
    tf = _finite_scalar(t, "t")
    rf = _finite_scalar(r, "r")
    alphaf = _finite_scalar(alpha, "alpha")

    if not (rf > 0.0):
        raise _fail("r", "r must be > 0")
    if not (0.0 <= alphaf <= 1.0):
        raise _fail("alpha", "alpha must be in [0, 1]")

    return alphaf * (df / rf) + (1.0 - alphaf) * (1.0 - tf)
