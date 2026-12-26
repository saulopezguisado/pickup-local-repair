"""Seeded synthetic Instance generator for the PitchUp research harness (Req 7).

The Generator turns a ``(seed, ScenarioParams)`` pair into a validated
:class:`engine.Instance`. It is the only source of experiment data, so it is
fully reproducible: every random value is drawn from a single
``numpy.random.default_rng(seed)`` in a fixed, documented order, and it never
touches the Python ``random`` module or the legacy ``numpy.random`` global state
(Req 7.1, 7.2, 7.8).

Fixed draw order (documented, Req 7.1, 7.8)
-------------------------------------------
Exactly one ``numpy.random.Generator`` is created from ``seed`` and consumed in
this order, so identical ``(seed, params)`` always yields a byte-identical
serialized Instance:

1. **Cluster centers** - ``n_clusters`` center coordinates inside the bbox
   (drawn even for the uniform distribution, so a given seed selects the same
   population centers regardless of the player distribution; this keeps the
   field set, which is sampled near those centers, stable across distributions).
2. **Players** - for each of ``n_players`` (in index order ``p0000`` ..):
   location draws first, then the availability-window start and duration draws.
3. **Fields** - ``n_fields`` field coordinates sampled near the cluster centers.
4. **Games** - for each of ``n_games`` (in index order ``g0000`` ..): field
   index, then format, then kickoff slot, then day-within-horizon, then
   second-within-slot, then duration.

Coordinates, times, and conversions
------------------------------------
Cluster offsets are given in miles and converted to degrees with a local Earth
radius constant (the Generator does **not** import ``engine.cost``; it only uses
the engine's public API, Req 1.3):

    Delta_phi = Delta_y / (R_MI * pi/180)
    Delta_lambda = Delta_x / (R_MI * pi/180 * cos phi)

All generated instants are produced as **integer Engine_Time seconds** and then
converted to timezone-aware UTC datetimes with zero microseconds, so generated
data never trips the engine's sub-second check (Req 1.10). Kickoff slot hours are
wall-clock hours in America/Los_Angeles (decision D24); each local day's window is
converted to UTC with zoneinfo, so the stored kickoff is still a UTC instant.

This module imports only NumPy, the standard library, and the engine's public
API (Req 1.3): ``from engine import Player, Game, Config, Instance,
ValidationError, dumps``.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Mapping
from zoneinfo import ZoneInfo

import numpy as np

from engine import Config, Game, Instance, Player, ValidationError

__all__ = [
    "R_MI",
    "AvailParams",
    "ScenarioParams",
    "AVAILABILITY_PRESETS",
    "KICKOFF_SLOT_LABELS",
    "generate",
    "params_from_metadata",
]

# Mean Earth radius in miles (6371.0088 km / 1.609344 km/mi). Defined locally in
# evaluation/ so the Generator never imports engine.cost (Req 1.3). This matches
# the engine's own R_MI value, but the two are deliberately kept independent.
R_MI: float = 6371.0088 / 1.609344

# Degrees per mile along a meridian (latitude). One mile north/south changes
# latitude by this many degrees.
_DEG_PER_MI = 1.0 / (R_MI * math.pi / 180.0)

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_SECONDS_PER_DAY = 86_400


# ---------------------------------------------------------------------------
# Availability presets (Req 7.6)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AvailParams:
    """Parameters of a player availability-window distribution.

    ``start_hour_lo``/``start_hour_hi`` bound the window-start hour-of-day (local
    to UTC for reproducibility); the start second is drawn uniformly in that
    range on a day chosen uniformly within the horizon. ``mean_min`` is the mean
    window duration in minutes and the ordering key for the tight/medium/broad
    presets (Req 7.6); ``spread_min`` is the half-width of the uniform duration
    draw around ``mean_min`` (clamped so the duration stays positive).
    """

    mean_min: float
    spread_min: float
    start_hour_lo: float = 6.0
    start_hour_hi: float = 20.0


# Named presets whose *configured mean window durations* satisfy
# tight < medium < broad (Req 7.6).
AVAILABILITY_PRESETS: dict[str, AvailParams] = {
    "tight": AvailParams(mean_min=90.0, spread_min=30.0),
    "medium": AvailParams(mean_min=180.0, spread_min=60.0),
    "broad": AvailParams(mean_min=360.0, spread_min=120.0),
}


# ---------------------------------------------------------------------------
# Kickoff slots (Req 7.5, decision D24)
# ---------------------------------------------------------------------------
# Each known slot label maps to the set of allowed local weekdays (Mon=0 .. Sun=6)
# and an inclusive-exclusive wall-clock hour window [lo, hi) in America/Los_Angeles
# local time (Pacific standard or daylight time, as the local date requires). A
# kickoff drawn for a slot falls on one of the allowed local calendar days within
# the horizon, at a local time in [lo, hi). The window of each local day is
# converted to UTC with zoneinfo, so the UTC instant moves by one hour across the
# daylight-saving changes and no fixed offset is used. "Evening" and "weekend"
# slots are the intended recreational-soccer times (Req 7.5).
_KICKOFF_TZ = ZoneInfo("America/Los_Angeles")
_SlotDef = tuple[tuple[int, ...], float, float]
KICKOFF_SLOT_DEFS: dict[str, _SlotDef] = {
    # Weekday evenings (Mon-Fri, 18:00-22:00 local).
    "weekday_evening": ((0, 1, 2, 3, 4), 18.0, 22.0),
    # Weekend mornings (Sat-Sun, 08:00-12:00 local).
    "weekend_morning": ((5, 6), 8.0, 12.0),
    # Weekend afternoons (Sat-Sun, 12:00-18:00 local).
    "weekend_afternoon": ((5, 6), 12.0, 18.0),
    # Weekend evenings (Sat-Sun, 18:00-22:00 local).
    "weekend_evening": ((5, 6), 18.0, 22.0),
}
KICKOFF_SLOT_LABELS: tuple[str, ...] = tuple(KICKOFF_SLOT_DEFS)


# ---------------------------------------------------------------------------
# ScenarioParams
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ScenarioParams:
    """A fully specified synthetic scenario (Req 7.3-7.9).

    Fields
    ------
    name:
        Scenario name, recorded in the Instance metadata.
    n_players, n_games:
        Positive counts. No hard-coded upper bound (Req 7.8).
    bbox:
        ``(min_lat, min_lon, max_lat, max_lon)`` bounding region; every Player
        and field lies inside it, inclusive (Req 7.3).
    location:
        ``"uniform"``, ``"clustered"``, or ``"mixed"`` (Req 7.3).
    n_clusters:
        Integer >= 1 Gaussian cluster count (used by clustered/mixed, and to
        seed the field set for all distributions) (Req 7.3).
    cluster_sd_mi:
        Cluster standard deviation in miles, > 0 (Req 7.3).
    mixed_uniform_frac:
        Fraction f in [0, 1] of players placed uniformly under ``"mixed"``
        (Req 7.3).
    n_fields:
        Integer >= 1 field count; fields are near population centers (Req 7.4).
    kickoff_slots:
        Weighted ``(slot_label, weight)`` pairs; labels must be in
        :data:`KICKOFF_SLOT_LABELS`; weights > 0 and not all zero (Req 7.5).
    durations_min:
        Non-empty tuple of positive integer game durations in minutes (Req 7.5).
    availability:
        ``"tight"``/``"medium"``/``"broad"`` preset name or an
        :class:`AvailParams` (Req 7.6).
    format_mix:
        ``format -> weight`` mapping (weights > 0, not all zero) (Req 7.7).
    formats:
        ``format -> (L, U)`` roster bounds per format, integer, 1 <= L <= U
        (Req 7.7). Every key used in ``format_mix`` must appear here.
    horizon_days:
        Integer >= 1 planning-horizon length in days from ``epoch_utc`` (Req 7.5).
    epoch_utc:
        ISO-8601 ``...Z`` timestamp (whole seconds) marking day 0 of the horizon.
    """

    name: str
    n_players: int
    n_games: int
    bbox: tuple[float, float, float, float]
    location: str
    n_clusters: int
    cluster_sd_mi: float
    mixed_uniform_frac: float
    n_fields: int
    kickoff_slots: tuple[tuple[str, float], ...]
    durations_min: tuple[int, ...]
    availability: Any  # str preset name | AvailParams
    format_mix: Mapping[str, float]
    formats: Mapping[str, tuple[int, int]]
    horizon_days: int
    epoch_utc: str
    # Placement region (D14). "bbox": box clipping only (the original rule, kept for tests and
    # synthetic scenarios). "sf_city_land": inside the San Francisco city boundary and on land,
    # by rejection sampling inside the box. See evaluation/realgeo/region.py.
    region: str = "bbox"


# ---------------------------------------------------------------------------
# Parameter validation (Req 7.11)
# ---------------------------------------------------------------------------
def _is_int(x: Any) -> bool:
    """True iff ``x`` is a real int (not bool)."""
    return type(x) is int


def _is_finite_number(x: Any) -> bool:
    if isinstance(x, bool):
        return False
    if not isinstance(x, (int, float)):
        return False
    return math.isfinite(float(x))


def _validate(params: ScenarioParams) -> AvailParams:
    """Validate ``params`` (Req 7.11); return the resolved AvailParams.

    Collects every failing check and raises a single ``ValidationError`` whose
    failures each name the offending parameter.
    """
    failures: list[tuple[str, str, str]] = []
    e = "ScenarioParams"

    if not isinstance(params.name, str) or params.name == "":
        failures.append((e, "name", "name must be a non-empty string"))

    if not _is_int(params.n_players) or params.n_players < 1:
        failures.append((e, "n_players", "n_players must be an integer >= 1"))
    if not _is_int(params.n_games) or params.n_games < 1:
        failures.append((e, "n_games", "n_games must be an integer >= 1"))
    if not _is_int(params.n_fields) or params.n_fields < 1:
        failures.append((e, "n_fields", "n_fields must be an integer >= 1"))
    if not _is_int(params.n_clusters) or params.n_clusters < 1:
        failures.append((e, "n_clusters", "n_clusters must be an integer >= 1"))
    if not _is_int(params.horizon_days) or params.horizon_days < 1:
        failures.append((e, "horizon_days", "horizon_days must be an integer >= 1"))

    if not _is_finite_number(params.cluster_sd_mi) or float(params.cluster_sd_mi) <= 0.0:
        failures.append((e, "cluster_sd_mi", "cluster_sd_mi must be finite and > 0"))

    if (
        not _is_finite_number(params.mixed_uniform_frac)
        or not (0.0 <= float(params.mixed_uniform_frac) <= 1.0)
    ):
        failures.append(
            (e, "mixed_uniform_frac", "mixed_uniform_frac must be in [0, 1]")
        )

    if params.location not in ("uniform", "clustered", "mixed"):
        failures.append(
            (e, "location", "location must be 'uniform', 'clustered', or 'mixed'")
        )

    # bbox: four finite numbers with min <= max on each axis.
    bbox = params.bbox
    if (
        not isinstance(bbox, (tuple, list))
        or len(bbox) != 4
        or not all(_is_finite_number(v) for v in bbox)
    ):
        failures.append(
            (e, "bbox", "bbox must be four finite numbers (min_lat, min_lon, max_lat, max_lon)")
        )
    else:
        min_lat, min_lon, max_lat, max_lon = (float(v) for v in bbox)
        if not (-90.0 <= min_lat <= 90.0 and -90.0 <= max_lat <= 90.0):
            failures.append((e, "bbox", "bbox latitudes must be in [-90, 90]"))
        if not (-180.0 <= min_lon <= 180.0 and -180.0 <= max_lon <= 180.0):
            failures.append((e, "bbox", "bbox longitudes must be in [-180, 180]"))
        if min_lat > max_lat:
            failures.append((e, "bbox", "min_lat must not exceed max_lat"))
        if min_lon > max_lon:
            failures.append((e, "bbox", "min_lon must not exceed max_lon"))

    # region: a known placement region name (D14).
    if params.region not in ("bbox", "sf_city_land"):
        failures.append(
            (e, "region", "region must be 'bbox' or 'sf_city_land'")
        )

    # kickoff_slots: non-empty, known labels, positive weights, not all zero.
    slots = params.kickoff_slots
    if not isinstance(slots, (tuple, list)) or len(slots) == 0:
        failures.append(
            (e, "kickoff_slots", "kickoff_slots must be a non-empty sequence of (label, weight)")
        )
    else:
        total_w = 0.0
        for entry in slots:
            if not isinstance(entry, (tuple, list)) or len(entry) != 2:
                failures.append(
                    (e, "kickoff_slots", f"each slot must be a (label, weight) pair, got {entry!r}")
                )
                continue
            label, weight = entry
            if label not in KICKOFF_SLOT_DEFS:
                failures.append(
                    (e, "kickoff_slots", f"unknown kickoff slot label {label!r}; valid: {sorted(KICKOFF_SLOT_DEFS)}")
                )
            if not _is_finite_number(weight) or float(weight) < 0.0:
                failures.append(
                    (e, "kickoff_slots", f"slot weight for {label!r} must be finite and >= 0")
                )
            else:
                total_w += float(weight)
        if total_w <= 0.0:
            failures.append((e, "kickoff_slots", "kickoff slot weights must sum to > 0"))

    # durations_min: non-empty, positive integers.
    durations = params.durations_min
    if not isinstance(durations, (tuple, list)) or len(durations) == 0:
        failures.append(
            (e, "durations_min", "durations_min must be a non-empty sequence of positive integers")
        )
    else:
        for d in durations:
            if not _is_int(d) or d <= 0:
                failures.append(
                    (e, "durations_min", f"each duration must be a positive integer, got {d!r}")
                )

    # availability: preset name or AvailParams.
    resolved_avail: AvailParams | None = None
    avail = params.availability
    if isinstance(avail, AvailParams):
        resolved_avail = avail
    elif isinstance(avail, str):
        if avail in AVAILABILITY_PRESETS:
            resolved_avail = AVAILABILITY_PRESETS[avail]
        else:
            failures.append(
                (e, "availability", f"unknown availability preset {avail!r}; valid: {sorted(AVAILABILITY_PRESETS)}")
            )
    else:
        failures.append(
            (e, "availability", "availability must be a preset name or an AvailParams")
        )
    if resolved_avail is not None:
        if not _is_finite_number(resolved_avail.mean_min) or resolved_avail.mean_min <= 0.0:
            failures.append((e, "availability.mean_min", "mean_min must be finite and > 0"))
        if not _is_finite_number(resolved_avail.spread_min) or resolved_avail.spread_min < 0.0:
            failures.append((e, "availability.spread_min", "spread_min must be finite and >= 0"))

    # formats: integer (L, U), 1 <= L <= U.
    formats = params.formats
    if not isinstance(formats, Mapping) or len(formats) == 0:
        failures.append((e, "formats", "formats must be a non-empty mapping format -> (L, U)"))
        formats = {}
    else:
        for fmt, lu in formats.items():
            if not isinstance(lu, (tuple, list)) or len(lu) != 2:
                failures.append((e, "formats", f"format {fmt!r} must map to an (L, U) pair"))
                continue
            L, U = lu
            if not _is_int(L) or not _is_int(U):
                failures.append((e, "formats", f"format {fmt!r} L and U must be integers"))
            elif not (1 <= L <= U):
                failures.append((e, "formats", f"format {fmt!r} must satisfy 1 <= L <= U"))

    # format_mix: positive weights, not all zero, keys must be in formats.
    mix = params.format_mix
    if not isinstance(mix, Mapping) or len(mix) == 0:
        failures.append((e, "format_mix", "format_mix must be a non-empty mapping format -> weight"))
    else:
        total_mix = 0.0
        for fmt, w in mix.items():
            if fmt not in formats:
                failures.append(
                    (e, "format_mix", f"format {fmt!r} in format_mix has no entry in formats")
                )
            if not _is_finite_number(w) or float(w) < 0.0:
                failures.append((e, "format_mix", f"weight for {fmt!r} must be finite and >= 0"))
            else:
                total_mix += float(w)
        if total_mix <= 0.0:
            failures.append((e, "format_mix", "format mix weights must sum to > 0"))

    # epoch_utc: parseable ISO-8601 ...Z with whole seconds.
    if not isinstance(params.epoch_utc, str):
        failures.append((e, "epoch_utc", "epoch_utc must be an ISO-8601 string"))
    else:
        try:
            _parse_epoch(params.epoch_utc)
        except ValueError as exc:
            failures.append((e, "epoch_utc", f"invalid epoch_utc {params.epoch_utc!r}: {exc}"))

    if failures:
        raise ValidationError(failures)

    assert resolved_avail is not None  # all failure paths set a failure above
    return resolved_avail


def _parse_epoch(text: str) -> int:
    """Parse an ISO-8601 ``...Z`` epoch string to integer Engine_Time seconds.

    Raises ``ValueError`` on bad syntax, missing timezone, or a non-zero
    sub-second component.
    """
    t = text
    if t.endswith("Z"):
        t = t[:-1] + "+00:00"
    parsed = datetime.fromisoformat(t)  # may raise ValueError
    if parsed.tzinfo is None:
        raise ValueError("missing timezone/'Z' suffix")
    parsed_utc = parsed.astimezone(timezone.utc)
    if parsed_utc.microsecond != 0:
        raise ValueError("non-zero sub-second component; whole seconds required")
    return int((parsed_utc - _EPOCH).total_seconds())


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _utc_from_seconds(sec: int) -> datetime:
    """Convert integer Engine_Time seconds to an aware UTC datetime (0 micros)."""
    return _EPOCH + timedelta(seconds=int(sec))


def _clip(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _weighted_choice_indices(
    rng: np.random.Generator, weights: np.ndarray, size: int
) -> np.ndarray:
    """Draw ``size`` indices in [0, len(weights)) with probabilities ∝ weights."""
    probs = weights / weights.sum()
    return rng.choice(len(weights), size=size, p=probs)


# ---------------------------------------------------------------------------
# Generation (Req 7.1-7.9)
# ---------------------------------------------------------------------------
def generate(seed: int, params: ScenarioParams) -> Instance:
    """Generate a validated :class:`engine.Instance` from ``(seed, params)``.

    Uses one ``numpy.random.default_rng(seed)`` consumed in the fixed order
    documented in the module docstring (players -> fields -> games, preceded by
    cluster centers). Never reads any global RNG state (Req 7.1, 7.2, 7.8). The
    result passes every Requirement 2 validation (Req 7.12).
    """
    if not _is_int(seed) or seed < 0:
        raise ValidationError(
            [("ScenarioParams", "seed", "seed must be a non-negative integer")]
        )
    avail = _validate(params)

    rng = np.random.default_rng(seed)

    min_lat, min_lon, max_lat, max_lon = (float(v) for v in params.bbox)
    bbox = (min_lat, min_lon, max_lat, max_lon)
    epoch_s = _parse_epoch(params.epoch_utc)
    horizon_s = params.horizon_days * _SECONDS_PER_DAY
    region = _region_for(params.region)
    if region is not None and params.n_fields > region.n_pitches:
        raise ValidationError(
            [
                (
                    "ScenarioParams",
                    "n_fields",
                    f"n_fields {params.n_fields} exceeds the {region.n_pitches} real pitches "
                    f"available in region {params.region!r}",
                )
            ]
        )

    # --- 1. Cluster centers (drawn for all distributions so the field set is
    # stable across distributions for a given seed) ---------------------------
    if region is None:
        center_lats = rng.uniform(min_lat, max_lat, size=params.n_clusters)
        center_lons = rng.uniform(min_lon, max_lon, size=params.n_clusters)
    else:
        # D15: neighbourhood centres follow the block-group population distribution.
        center_lats, center_lons = region.sample_centres(rng, params.n_clusters, bbox)

    # --- 2. Players -----------------------------------------------------------
    players = _generate_players(
        rng,
        params,
        avail,
        center_lats,
        center_lons,
        bbox,
        epoch_s,
        horizon_s,
        region,
    )

    # --- 3. Fields (near cluster centers) ------------------------------------
    field_lats, field_lons = _generate_fields(
        rng, params, center_lats, center_lons, bbox, region
    )

    # --- 4. Games -------------------------------------------------------------
    games = _generate_games(
        rng, params, field_lats, field_lons, epoch_s, horizon_s
    )

    metadata = _build_metadata(seed, params, avail)
    return Instance(
        players=tuple(players),
        games=tuple(games),
        config=_default_config(seed),
        metadata=metadata,
    )


def _default_config(seed: int) -> Config:
    """A permissive Config for generated instances.

    The Generator produces data, not a specific experiment; the Experiment_Runner
    overrides the Config per experiment. ``radius_mi`` and ``tau`` are set wide so
    a freshly generated Instance has a non-trivial eligibility graph by default.
    """
    return Config(
        radius_mi=50.0,
        tau=0.1,
        alpha=0.5,
        beta=0.0,
        gamma=0.0,
        seed=seed,
    )


def _generate_players(
    rng: np.random.Generator,
    params: ScenarioParams,
    avail: AvailParams,
    center_lats: np.ndarray,
    center_lons: np.ndarray,
    bbox: tuple[float, float, float, float],
    epoch_s: int,
    horizon_s: int,
    region: Any = None,
) -> list[Player]:
    min_lat, min_lon, max_lat, max_lon = bbox
    n = params.n_players

    # --- locations (first draw per player) ---
    lats, lons = _sample_locations(
        rng,
        n,
        params.location,
        params.mixed_uniform_frac,
        center_lats,
        center_lons,
        params.cluster_sd_mi,
        bbox,
        region,
    )

    # --- availability windows (start then duration per player) ---
    # Draw start-day (uniform within horizon), start-hour, and duration.
    hour_lo = avail.start_hour_lo
    hour_hi = avail.start_hour_hi
    start_days = rng.integers(0, params.horizon_days, size=n)
    start_hours = rng.uniform(hour_lo, hour_hi, size=n)
    dur_lo = max(1.0, avail.mean_min - avail.spread_min)
    dur_hi = avail.mean_min + avail.spread_min
    durations = rng.uniform(dur_lo, dur_hi, size=n)

    players: list[Player] = []
    width = len(str(n - 1)) if n > 0 else 1
    for i in range(n):
        start_s = (
            epoch_s
            + int(start_days[i]) * _SECONDS_PER_DAY
            + int(round(float(start_hours[i]) * 3600.0))
        )
        end_s = start_s + int(round(float(durations[i]) * 60.0))
        if end_s <= start_s:
            end_s = start_s + 60  # guarantee a_i < b_i (defensive; dur_lo >= 1)
        players.append(
            Player(
                id=f"p{i:0{width}d}",
                lat=float(lats[i]),
                lon=float(lons[i]),
                avail_start=_utc_from_seconds(start_s),
                avail_end=_utc_from_seconds(end_s),
            )
        )
    return players


def _sample_locations(
    rng: np.random.Generator,
    n: int,
    location: str,
    mixed_uniform_frac: float,
    center_lats: np.ndarray,
    center_lons: np.ndarray,
    cluster_sd_mi: float,
    bbox: tuple[float, float, float, float],
    region: Any = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample ``n`` (lat, lon) locations, clipped to the bbox (Req 7.3).

    With a ``region`` (D14), each location is drawn from the same distribution and redrawn
    until it lies inside the region, instead of being clipped to the bbox.
    """
    min_lat, min_lon, max_lat, max_lon = bbox
    if n == 0:
        return np.empty(0), np.empty(0)

    if region is not None:
        def draw_uniform(k: int):
            return rng.uniform(min_lat, max_lat, size=k), rng.uniform(min_lon, max_lon, size=k)

        def draw_clustered(k: int):
            return _sample_clustered(rng, k, center_lats, center_lons, cluster_sd_mi, bbox)

        if location == "uniform":
            return _rejection_sample(n, draw_uniform, bbox, region)
        if location == "clustered":
            return _rejection_sample(n, draw_clustered, bbox, region)
        n_uniform = min(max(int(round(mixed_uniform_frac * n)), 0), n)
        u_lats, u_lons = _rejection_sample(n_uniform, draw_uniform, bbox, region)
        c_lats, c_lons = _rejection_sample(n - n_uniform, draw_clustered, bbox, region)
        return np.concatenate([u_lats, c_lats]), np.concatenate([u_lons, c_lons])

    if location == "uniform":
        lats = rng.uniform(min_lat, max_lat, size=n)
        lons = rng.uniform(min_lon, max_lon, size=n)
    elif location == "clustered":
        lats, lons = _sample_clustered(
            rng, n, center_lats, center_lons, cluster_sd_mi, bbox
        )
    else:  # "mixed": fraction f uniform, remainder clustered
        n_uniform = int(round(mixed_uniform_frac * n))
        n_uniform = min(max(n_uniform, 0), n)
        n_cluster = n - n_uniform
        u_lats = rng.uniform(min_lat, max_lat, size=n_uniform)
        u_lons = rng.uniform(min_lon, max_lon, size=n_uniform)
        c_lats, c_lons = _sample_clustered(
            rng, n_cluster, center_lats, center_lons, cluster_sd_mi, bbox
        )
        lats = np.concatenate([u_lats, c_lats])
        lons = np.concatenate([u_lons, c_lons])

    lats = np.clip(lats, min_lat, max_lat)
    lons = np.clip(lons, min_lon, max_lon)
    return lats, lons


def _sample_clustered(
    rng: np.random.Generator,
    n: int,
    center_lats: np.ndarray,
    center_lons: np.ndarray,
    cluster_sd_mi: float,
    bbox: tuple[float, float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Sample ``n`` Gaussian-cluster locations around the centers (Req 7.3).

    Each point picks a center, then a Gaussian offset in miles converted to
    degrees via Delta_phi = Delta_y / (R_MI*pi/180),
    Delta_lambda = Delta_x / (R_MI*pi/180*cos phi).
    """
    if n == 0:
        return np.empty(0), np.empty(0)
    n_clusters = len(center_lats)
    idx = rng.integers(0, n_clusters, size=n)
    base_lat = center_lats[idx]
    base_lon = center_lons[idx]
    # Offsets in miles (north/south = y, east/west = x).
    off_y_mi = rng.normal(0.0, cluster_sd_mi, size=n)
    off_x_mi = rng.normal(0.0, cluster_sd_mi, size=n)
    dlat = off_y_mi * _DEG_PER_MI
    cos_phi = np.cos(np.radians(base_lat))
    # Guard against division by ~0 near the poles.
    cos_phi = np.where(np.abs(cos_phi) < 1e-12, 1e-12, cos_phi)
    dlon = off_x_mi * _DEG_PER_MI / cos_phi
    return base_lat + dlat, base_lon + dlon


def _region_for(name: str) -> Any:
    """Return the placement-region object for ``name``, or ``None`` for box-only placement.

    Imported lazily so that box-only use does not need the geographic data (D14).
    """
    from evaluation.realgeo.region import load_region

    return load_region(name)


_MAX_REJECTION_ROUNDS = 1000


def _rejection_sample(
    n: int,
    draw: Callable[[int], tuple[np.ndarray, np.ndarray]],
    bbox: tuple[float, float, float, float],
    region: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the first ``n`` draws that lie in ``bbox`` and inside ``region`` (D14).

    ``draw(k)`` returns ``k`` candidate (lat, lon) pairs from the caller's distribution, using
    the caller's seeded generator, so the result is deterministic for a seed.
    """
    min_lat, min_lon, max_lat, max_lon = bbox
    out_lat: list[float] = []
    out_lon: list[float] = []
    if n == 0:
        return np.empty(0), np.empty(0)
    for _ in range(_MAX_REJECTION_ROUNDS):
        cand_lat, cand_lon = draw(max(2 * (n - len(out_lat)), 32))
        for a, b in zip(cand_lat, cand_lon):
            a = float(a)
            b = float(b)
            if not (min_lat <= a <= max_lat and min_lon <= b <= max_lon):
                continue
            if not region.contains(a, b):
                continue
            out_lat.append(a)
            out_lon.append(b)
            if len(out_lat) == n:
                return np.array(out_lat), np.array(out_lon)
    raise RuntimeError(
        f"placement rejection sampling accepted {len(out_lat)} of {n} points in "
        f"{_MAX_REJECTION_ROUNDS} rounds; the region may be too small for the bbox"
    )


def _generate_fields(
    rng: np.random.Generator,
    params: ScenarioParams,
    center_lats: np.ndarray,
    center_lons: np.ndarray,
    bbox: tuple[float, float, float, float],
    region: Any = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample the field set near population centers, clipped to bbox (Req 7.4).

    With a ``region`` (D14) the fields are redrawn until they lie inside it.
    """
    min_lat, min_lon, max_lat, max_lon = bbox
    # Fields are sampled with the same clustered mechanism around the population
    # centers, so they sit near where players are (Req 7.4).
    if region is not None:
        # D16: under sf_city_land, every field is a real soccer pitch.
        return region.sample_fields(rng, params.n_fields)
    lats, lons = _sample_clustered(
        rng, params.n_fields, center_lats, center_lons, params.cluster_sd_mi, bbox
    )
    lats = np.clip(lats, min_lat, max_lat)
    lons = np.clip(lons, min_lon, max_lon)
    return lats, lons


def _generate_games(
    rng: np.random.Generator,
    params: ScenarioParams,
    field_lats: np.ndarray,
    field_lons: np.ndarray,
    epoch_s: int,
    horizon_s: int,
) -> list[Game]:
    n = params.n_games

    # Field index per game (Req 7.4).
    field_idx = rng.integers(0, params.n_fields, size=n)

    # Format per game by weighted mix (Req 7.7). Sort keys for determinism.
    fmt_keys = sorted(params.format_mix.keys())
    fmt_weights = np.array([float(params.format_mix[k]) for k in fmt_keys], dtype=float)
    fmt_choice = _weighted_choice_indices(rng, fmt_weights, n)

    # Kickoff slot per game by weighted set (Req 7.5).
    slot_labels = [lbl for lbl, _ in params.kickoff_slots]
    slot_weights = np.array([float(w) for _, w in params.kickoff_slots], dtype=float)
    slot_choice = _weighted_choice_indices(rng, slot_weights, n)

    # Day-within-horizon and second-within-slot draws (consumed per game below
    # in order to keep a fixed draw sequence).
    day_draws = rng.random(size=n)
    sec_draws = rng.random(size=n)

    # Duration per game (minutes) (Req 7.5).
    durations = np.array(params.durations_min, dtype=int)
    dur_choice = rng.integers(0, len(durations), size=n)

    games: list[Game] = []
    width = len(str(n - 1)) if n > 0 else 1
    for j in range(n):
        fi = int(field_idx[j])
        fmt = fmt_keys[int(fmt_choice[j])]
        L, U = params.formats[fmt]

        label = slot_labels[int(slot_choice[j])]
        start_s = _sample_kickoff_second(
            epoch_s,
            params.horizon_days,
            label,
            float(day_draws[j]),
            float(sec_draws[j]),
        )
        dur_min = int(durations[int(dur_choice[j])])
        end_s = start_s + dur_min * 60

        games.append(
            Game(
                id=f"g{j:0{width}d}",
                lat=float(field_lats[fi]),
                lon=float(field_lons[fi]),
                start=_utc_from_seconds(start_s),
                end=_utc_from_seconds(end_s),
                min_players=int(L),
                max_players=int(U),
            )
        )
    return games


def _local_hour_to_utc_s(day: date, hour: float) -> int:
    """Engine_Time second of local wall-clock ``hour`` on the local calendar ``day``.

    The zone's daylight-saving rules apply through zoneinfo, so the offset is -8 h
    (PST) or -7 h (PDT) as the date requires. For a nonexistent local time (the
    spring-forward gap) or an ambiguous one (the fall-back overlap), zoneinfo uses
    ``fold=0``, the offset before the transition. Those transitions happen between
    01:00 and 03:00 local, and no slot hour in :data:`KICKOFF_SLOT_DEFS` falls there.
    """
    total = round(hour * 3600.0)
    hh, rem = divmod(total, 3600)
    mm, ss = divmod(rem, 60)
    wall = datetime(day.year, day.month, day.day, hh, mm, ss, tzinfo=_KICKOFF_TZ)
    return int(wall.timestamp())


@functools.lru_cache(maxsize=1024)
def _kickoff_candidate_windows(
    epoch_s: int, horizon_days: int, slot_label: str
) -> tuple[tuple[int, int], ...]:
    """UTC ``[start, end)`` windows, in Engine_Time seconds, that a slot may draw from.

    Each window is one local calendar day's slot hours (``hour_lo`` to ``hour_hi``
    in America/Los_Angeles) on an allowed weekday, converted to UTC with zoneinfo.
    A day counts only when its whole window lies inside the planning horizon
    ``[epoch, epoch + horizon_days)``, so every kickoff drawn from it is inside the
    horizon (Req 7.5). Windows are ordered oldest first.

    Day 0 of the horizon is the Los Angeles calendar date of ``epoch_s``. Local days
    one day before and one day after the horizon are also checked, so no window is
    missed at either edge.

    If no allowed day fits, the horizon is too short to hold the slot's weekdays.
    The fallback is the first local day's slot hours clipped to the horizon. If that
    clip is empty too, the whole horizon is the window. Both keep the kickoff inside
    the horizon, as the earlier UTC rule did.
    """
    weekdays, hour_lo, hour_hi = KICKOFF_SLOT_DEFS[slot_label]
    horizon_end_s = epoch_s + horizon_days * _SECONDS_PER_DAY
    epoch_day = _utc_from_seconds(epoch_s).astimezone(_KICKOFF_TZ).date()

    windows: list[tuple[int, int]] = []
    for offset in range(-1, horizon_days + 1):
        day = epoch_day + timedelta(days=offset)
        if day.weekday() not in weekdays:
            continue
        lo = _local_hour_to_utc_s(day, hour_lo)
        hi = _local_hour_to_utc_s(day, hour_hi)
        if epoch_s <= lo and hi <= horizon_end_s:
            windows.append((lo, hi))
    if windows:
        return tuple(windows)

    lo = max(_local_hour_to_utc_s(epoch_day, hour_lo), epoch_s)
    hi = min(_local_hour_to_utc_s(epoch_day, hour_hi), horizon_end_s)
    if hi > lo:
        return ((lo, hi),)
    return ((epoch_s, horizon_end_s),)


def _sample_kickoff_second(
    epoch_s: int,
    horizon_days: int,
    slot_label: str,
    day_draw: float,
    sec_draw: float,
) -> int:
    """Return an integer Engine_Time (UTC) second for a kickoff in ``slot_label``.

    The day is picked from the candidate windows of
    :func:`_kickoff_candidate_windows` with ``day_draw``, and the second inside that
    window with ``sec_draw``. Both are uniform [0, 1) values supplied by the caller,
    so the RNG draw order stays fixed (no RNG is used here). The window is local
    wall-clock time (Req 7.5, decision D24); the returned instant is UTC (Req 1.8,
    1.9).
    """
    windows = _kickoff_candidate_windows(int(epoch_s), int(horizon_days), slot_label)
    lo, hi = windows[min(int(day_draw * len(windows)), len(windows) - 1)]
    span = max(1, hi - lo)
    return lo + min(int(sec_draw * span), span - 1)


# ---------------------------------------------------------------------------
# Metadata (Req 7.9) and round trip (Req 7.13)
# ---------------------------------------------------------------------------
def _build_metadata(
    seed: int, params: ScenarioParams, avail: AvailParams
) -> dict[str, Any]:
    """Build Instance metadata holding the full parameter set (Req 7.9).

    Everything needed to reconstruct ``(seed, params)`` is stored as
    JSON-serializable values so the metadata survives
    :func:`engine.dumps`/:func:`engine.loads` and
    :func:`params_from_metadata` reproduces a byte-identical Instance (Req 7.13).
    """
    meta: dict[str, Any] = {
        "generator": "pitchup.evaluation.generator",
        "generator_version": 1,
        "seed": int(seed),
        "scenario": {
            "name": params.name,
            "n_players": int(params.n_players),
            "n_games": int(params.n_games),
            "bbox": [float(v) for v in params.bbox],
            "location": params.location,
            "n_clusters": int(params.n_clusters),
            "cluster_sd_mi": float(params.cluster_sd_mi),
            "mixed_uniform_frac": float(params.mixed_uniform_frac),
            "n_fields": int(params.n_fields),
            "kickoff_slots": [[lbl, float(w)] for lbl, w in params.kickoff_slots],
            "durations_min": [int(d) for d in params.durations_min],
            "availability": {
                "mean_min": float(avail.mean_min),
                "spread_min": float(avail.spread_min),
                "start_hour_lo": float(avail.start_hour_lo),
                "start_hour_hi": float(avail.start_hour_hi),
            },
            "availability_preset": (
                params.availability if isinstance(params.availability, str) else None
            ),
            # Per-format L/U recorded in metadata (Req 7.7, 7.9).
            "formats": {
                str(k): [int(v[0]), int(v[1])] for k, v in params.formats.items()
            },
            "format_mix": {str(k): float(v) for k, v in params.format_mix.items()},
            "horizon_days": int(params.horizon_days),
            "epoch_utc": params.epoch_utc,
            "region": params.region,
        },
    }
    if params.region == "sf_city_land":
        # V3.9: source citations for the real-geography inputs. Simulated (bbox) metadata is unchanged.
        from evaluation.realgeo.region import real_geography_citations

        meta["citations"] = real_geography_citations()
    return meta


def params_from_metadata(meta: Mapping[str, Any]) -> tuple[int, ScenarioParams]:
    """Reconstruct ``(seed, ScenarioParams)`` from Instance metadata (Req 7.13).

    ``generate(*params_from_metadata(inst.metadata))`` serializes byte-identically
    to the original Instance.
    """
    if not isinstance(meta, Mapping) or "scenario" not in meta or "seed" not in meta:
        raise ValidationError(
            [("metadata", "scenario", "metadata missing 'seed'/'scenario'; not generator output")]
        )
    seed = int(meta["seed"])
    s = meta["scenario"]

    avail_meta = s["availability"]
    preset = s.get("availability_preset")
    # Prefer the preset name when present (so a round trip keeps the preset
    # label), otherwise rebuild the explicit AvailParams. Both reconstruct the
    # same resolved AvailParams, so generation is byte-identical either way.
    if preset is not None:
        availability: Any = preset
    else:
        availability = AvailParams(
            mean_min=float(avail_meta["mean_min"]),
            spread_min=float(avail_meta["spread_min"]),
            start_hour_lo=float(avail_meta["start_hour_lo"]),
            start_hour_hi=float(avail_meta["start_hour_hi"]),
        )

    params = ScenarioParams(
        name=s["name"],
        n_players=int(s["n_players"]),
        n_games=int(s["n_games"]),
        bbox=tuple(float(v) for v in s["bbox"]),  # type: ignore[arg-type]
        location=s["location"],
        n_clusters=int(s["n_clusters"]),
        cluster_sd_mi=float(s["cluster_sd_mi"]),
        mixed_uniform_frac=float(s["mixed_uniform_frac"]),
        n_fields=int(s["n_fields"]),
        kickoff_slots=tuple((lbl, float(w)) for lbl, w in s["kickoff_slots"]),
        durations_min=tuple(int(d) for d in s["durations_min"]),
        availability=availability,
        format_mix={str(k): float(v) for k, v in s["format_mix"].items()},
        formats={str(k): (int(v[0]), int(v[1])) for k, v in s["formats"].items()},
        horizon_days=int(s["horizon_days"]),
        epoch_utc=s["epoch_utc"],
        region=str(s.get("region", "bbox")),  # metadata written before D14 has no region
    )
    return seed, params
