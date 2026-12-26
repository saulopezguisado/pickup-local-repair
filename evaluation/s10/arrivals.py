"""S10 arrival builders (design "Arrival builders"; R6).

``build_stream`` reproduces the frozen sampler (``evaluation.simulator.sample_event_stream``,
lines 436 to 578) step for step and changes one thing: the source of the arrival minutes.
Attributes and cancellations use the frozen child streams in the frozen order, so a Peak_Hour
or Bursty stream differs from the Constant stream only in when players arrive (R6.9, R6.10).

Modes:

* ``constant``: the frozen arrival function on the frozen arrival child stream. This is the
  R6.15 reference path; its stream hash equals the frozen sampler's.
* ``peak_hour``: rate(t) = c x #{games with kickoff in (t, t + 120]}, c set so the integral over
  the Run_Window equals Expected_Arrivals; sampled by thinning a homogeneous stream at the
  maximum rate (R6.2, R6.4).
* ``bursty``: burst starts are Poisson at lambda / m; each burst has a geometric size on
  {1, 2, ...} with success probability 1 / m; members are uniform over the 10 minutes after the
  start (R6.5).

Times are minutes after the run origin; the Run_Window is ``[0, W)`` with ``W`` the minute of the
latest kickoff.
"""
from __future__ import annotations

import functools
import time
from typing import Callable

import numpy as np

from engine import Event
from evaluation import simulator as sim
from evaluation.s10 import constants as C
from evaluation.s10.substitution import ORIGINAL_SAMPLER

MODE_CONSTANT = "constant"
MODE_PEAK = "peak_hour"
MODE_BURSTY = "bursty"
#: Values fixed in S10_Amendment_V1 before the pilot (R6.19).
PEAK_WINDOW_MIN = 120
BURST_MEAN = 5
BURST_SPREAD_MIN = 10

#: Raw_Row ``stream_builder`` values.
BUILDER_FROZEN = "frozen"
BUILDER_PEAK = "s10_peak_hour"
BUILDER_BURSTY = "s10_bursty"
BUILDER_NAMES = {MODE_CONSTANT: BUILDER_FROZEN, MODE_PEAK: BUILDER_PEAK, MODE_BURSTY: BUILDER_BURSTY}
#: Stream-id components under the arrival tag (R6.12).
_PEAK_STREAM_ID = 1
_BURST_STREAM_ID = 2


# ---------------------------------------------------------------------------
# Run window and Peak_Hour rate
# ---------------------------------------------------------------------------
def run_window_min(inst, params) -> float:
    """Length W in minutes of the Run_Window ``[origin, latest kickoff)``."""
    kick = sim._kickoff_seconds(inst)
    origin_s = sim._origin_s(inst, params)
    return float(sim._minute_of(int(max(kick.values())), origin_s))


def expected_arrivals(inst, params) -> float:
    """Expected_Arrivals = lambda x W (Glossary)."""
    return float(params.arrival_rate_per_min) * run_window_min(inst, params)


def kickoff_minutes(inst, params) -> np.ndarray:
    kick = sim._kickoff_seconds(inst)
    origin_s = sim._origin_s(inst, params)
    return np.array(
        sorted(sim._minute_of(int(k), origin_s) for k in kick.values()), dtype=np.float64
    )


def peak_game_count(kick_min: np.ndarray, t: float, window_min: float = PEAK_WINDOW_MIN) -> int:
    """Number of games whose kickoff lies in (t, t + window]."""
    return int(np.count_nonzero((kick_min > t) & (kick_min <= t + window_min)))


def peak_integral_of_count(
    kick_min: np.ndarray, window_end_min: float, window_min: float = PEAK_WINDOW_MIN
) -> float:
    """Exact integral over ``[0, W)`` of the game count: each game adds the overlap of
    ``[k - window, k)`` with the Run_Window."""
    total = 0.0
    for k in kick_min:
        lo = max(float(k) - window_min, 0.0)
        hi = min(float(k), float(window_end_min))
        total += max(0.0, hi - lo)
    return total


def peak_scale(inst, params, window_min: float = PEAK_WINDOW_MIN) -> float:
    """The constant c with integral of c x count over the Run_Window = Expected_Arrivals."""
    kick_min = kickoff_minutes(inst, params)
    w = run_window_min(inst, params)
    integral = peak_integral_of_count(kick_min, w, window_min)
    if integral <= 0.0:
        return 0.0
    return expected_arrivals(inst, params) / integral


def peak_rate(
    inst, params, t: float, *, window_min: float = PEAK_WINDOW_MIN, c: float | None = None
) -> float:
    """Peak_Hour arrival rate per minute at simulated minute ``t`` (R6.2)."""
    kick_min = kickoff_minutes(inst, params)
    scale = peak_scale(inst, params, window_min) if c is None else c
    return scale * peak_game_count(kick_min, t, window_min)


def peak_rate_integral(inst, params, *, window_min: float = PEAK_WINDOW_MIN) -> float:
    """Numerical integral of the Peak_Hour rate over the Run_Window (test of R6.3).

    The rate is piecewise constant, so the integral is the sum of rate x length over the
    segments between breakpoints, with the rate evaluated at each segment midpoint. It does not
    use the closed-form overlap that fixes ``c``.
    """
    kick_min = kickoff_minutes(inst, params)
    w = run_window_min(inst, params)
    c = peak_scale(inst, params, window_min)
    points = {0.0, float(w)}
    for k in kick_min:
        for b in (float(k) - window_min, float(k)):
            if 0.0 < b < w:
                points.add(b)
    edges = sorted(points)
    total = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        total += c * peak_game_count(kick_min, 0.5 * (a + b), window_min) * (b - a)
    return total


def peak_hour_minutes(
    inst, params, seed: int, *, window_min: float = PEAK_WINDOW_MIN
) -> tuple[list[float], list[float]]:
    """Peak_Hour arrival minutes by thinning (R6.4). Returns ``(accepted, candidates)``.

    ``candidates`` are the points of the homogeneous stream at the maximum rate; ``accepted``
    is the subset kept with probability rate(t) / rate_max.
    """
    kick_min = kickoff_minutes(inst, params)
    w = run_window_min(inst, params)
    c = peak_scale(inst, params, window_min)
    if c <= 0.0 or w <= 0.0:
        return [], []
    breakpoints = [0.0] + [float(k) - window_min for k in kick_min if 0.0 <= float(k) - window_min < w]
    max_count = max(peak_game_count(kick_min, b, window_min) for b in breakpoints)
    lam_max = c * max_count
    if lam_max <= 0.0:
        return [], []
    rng = np.random.default_rng(
        np.random.SeedSequence([int(seed), C.ARRIVAL_STREAM_TAG, _PEAK_STREAM_ID])
    )
    candidates = sim._sample_arrival_times(rng, lam_max, w)
    accepted: list[float] = []
    for t in candidates:
        u = float(rng.random())
        if u * lam_max < c * peak_game_count(kick_min, t, window_min):
            accepted.append(t)
    return accepted, candidates


def bursty_minutes(
    inst,
    params,
    seed: int,
    *,
    burst_mean: int = BURST_MEAN,
    spread_min: float = BURST_SPREAD_MIN,
) -> tuple[list[float], list[float]]:
    """Bursty arrival minutes (R6.5). Returns ``(sorted member minutes, burst starts)``."""
    w = run_window_min(inst, params)
    lam = float(params.arrival_rate_per_min)
    rng = np.random.default_rng(
        np.random.SeedSequence([int(seed), C.ARRIVAL_STREAM_TAG, _BURST_STREAM_ID])
    )
    starts = sim._sample_arrival_times(rng, lam / burst_mean, w)
    members: list[float] = []
    for start in starts:
        size = int(rng.geometric(1.0 / burst_mean))
        offsets = rng.uniform(0.0, spread_min, size=size)
        members.extend(float(start) + float(o) for o in offsets)
    members.sort()
    return members, starts


def expected_bursty_truncation(
    inst, params, *, spread_min: float = BURST_SPREAD_MIN
) -> float:
    """Expected number of Bursty arrivals lost to the latest-kickoff cut (R6.7).

    A burst starting at ``s`` has ``m`` expected members, each beyond ``W`` with probability
    ``(s + spread - W) / spread`` for ``s`` in ``[W - spread, W)``. Integrating over the
    Poisson starts (rate lambda / m) gives ``lambda x (spread^2 - (a + spread - W)^2) / (2 x
    spread)`` with ``a = max(0, W - spread)``; this is lambda x 5 minutes when W >= 10.
    """
    w = run_window_min(inst, params)
    lam = float(params.arrival_rate_per_min)
    a = max(0.0, w - spread_min)
    inner = a + spread_min - w
    return lam * (spread_min**2 - inner**2) / (2.0 * spread_min)


# ---------------------------------------------------------------------------
# Full stream
# ---------------------------------------------------------------------------
def build_stream(
    inst,
    params,
    seed: int,
    *,
    mode: str,
    peak_window_min: int = PEAK_WINDOW_MIN,
    burst_mean: int = BURST_MEAN,
    burst_spread_min: float = BURST_SPREAD_MIN,
) -> "sim.EventStream":
    """Pre-sample the full event stream for ``(inst, params, seed)`` in ``mode`` (R6.13)."""
    if mode not in BUILDER_NAMES:
        raise ValueError(f"unknown arrival mode {mode!r}")
    sim._validate_params(params)
    sim._validate_instance(inst)
    sim._validate_seed(seed)

    kickoffs = sim._kickoff_seconds(inst)
    origin_s = sim._origin_s(inst, params)
    latest_kickoff_s = int(max(kickoffs.values()))
    horizon_end_min = sim._minute_of(latest_kickoff_s, origin_s)

    ss_arr, ss_attr, ss_cancel = np.random.SeedSequence(seed).spawn(3)
    rng_arr = np.random.default_rng(ss_arr)
    rng_attr = np.random.default_rng(ss_attr)
    rng_cancel = np.random.default_rng(ss_cancel)

    scenario, avail = sim._scenario_from_metadata(inst)
    bbox = scenario.bbox if scenario is not None else sim._instance_bbox(inst)

    # --- 1. arrival minutes: the only difference from the frozen sampler ---
    lam = float(params.arrival_rate_per_min)
    if mode == MODE_CONSTANT:
        arrival_mins = sim._sample_arrival_times(rng_arr, lam, horizon_end_min)
    elif mode == MODE_PEAK:
        arrival_mins, _ = peak_hour_minutes(inst, params, seed, window_min=peak_window_min)
    else:
        arrival_mins, _ = bursty_minutes(
            inst, params, seed, burst_mean=burst_mean, spread_min=burst_spread_min
        )

    # --- 2. attributes, one draw per retained arrival, in order (R6.6, R6.9, R6.14) ---
    arriving_players: dict = {}
    width = max(4, len(str(max(1, len(arrival_mins)))))
    arrival_events: list[Event] = []
    for k, minute in enumerate(arrival_mins):
        arrival_s = origin_s + int(round(minute * 60.0))
        if arrival_s >= latest_kickoff_s:
            continue
        pid = f"arr{k:0{width}d}"
        player = sim._sample_arriving_player(
            rng_attr, pid, bbox, avail, arrival_s, origin_s, latest_kickoff_s
        )
        arriving_players[pid] = sim._ArrivingPlayer(player=player, arrival_s=arrival_s)
        arrival_events.append(Event(time_s=arrival_s, kind="arrive_player", entity_id=pid))

    # --- 3. cancellations exactly as the frozen code (R6.10, R6.11) ---
    p = float(params.cancel_prob)
    rho = float(params.correlation_rho)
    arrival_of: dict[str, int] = {pl.id: int(origin_s) for pl in inst.players}
    for pid, ap in arriving_players.items():
        arrival_of[pid] = int(ap.arrival_s)
    needs_eligibility = params.cancel_time_dist == "near_kickoff" or rho > 0.0
    eligible = sim._eligible_games(inst, arriving_players) if needs_eligibility else {}
    cancel_time: dict[str, int] = {}

    def _window(pid: str) -> tuple[int, int]:
        arrival = arrival_of[pid]
        if params.cancel_time_dist == "near_kickoff":
            later = [k for (_gid, k) in eligible.get(pid, ()) if k > arrival]
            if later:
                k_i = min(later)
                return max(arrival, k_i - 3600), k_i
        return arrival, int(latest_kickoff_s)

    def _maybe_cancel(pid: str) -> None:
        decide = float(rng_cancel.random())
        if decide >= p:
            return
        lo_s, hi_s = _window(pid)
        if hi_s <= lo_s:
            return
        frac = float(rng_cancel.random())
        t_s = lo_s + int(round(frac * (hi_s - lo_s)))
        t_s = min(max(t_s, lo_s), hi_s - 1)
        cancel_time[pid] = t_s

    for pl in sorted(inst.players, key=lambda x: x.id):
        _maybe_cancel(pl.id)
    for pid in sorted(arriving_players):
        _maybe_cancel(pid)

    if rho > 0.0:
        game_players: dict[str, list[str]] = {}
        for pid, pairs in eligible.items():
            for gid, _k in pairs:
                game_players.setdefault(gid, []).append(pid)
        for gid in sorted(kickoffs):
            if float(rng_cancel.random()) >= rho:
                continue
            k_s = int(kickoffs[gid])
            for pid in sorted(game_players.get(gid, [])):
                if arrival_of[pid] >= k_s:
                    continue
                if float(rng_cancel.random()) >= 0.5:
                    continue
                lo_s = max(arrival_of[pid], k_s - 3600)
                frac = float(rng_cancel.random())
                t_s = lo_s + int(round(frac * (k_s - lo_s)))
                t_s = min(max(t_s, lo_s), k_s - 1)
                if pid not in cancel_time or t_s < cancel_time[pid]:
                    cancel_time[pid] = t_s

    cancel_events = [
        Event(time_s=t_s, kind="cancel", entity_id=pid) for pid, t_s in cancel_time.items()
    ]
    events = sorted(arrival_events + cancel_events, key=sim._sort_key)
    return sim.EventStream(
        events=tuple(events),
        arriving_players=arriving_players,
        origin_s=origin_s,
        latest_kickoff_s=latest_kickoff_s,
    )


def builder_for_mode(mode: str) -> Callable:
    """A function with the frozen signature ``(inst, params, seed)`` for an arrival mode."""
    if mode not in (MODE_PEAK, MODE_BURSTY):
        raise ValueError(f"mode {mode!r} is served by the frozen sampler; no substitution")
    return functools.partial(build_stream, mode=mode)


def cell_uses_substitution(cell) -> bool:
    return cell.arrival_mode in (MODE_PEAK, MODE_BURSTY)


def cell_stream(cell, inst, seed: int):
    """The Cell's stream built directly, without substitution (reference path, R2.8).

    Returns ``(stream, stream_builder_name, build_seconds)``. The frozen sampler serves every
    Cell except the two arrival Cells.
    """
    start = time.perf_counter()
    if cell_uses_substitution(cell):
        stream = build_stream(inst, cell.sim_params, int(seed), mode=cell.arrival_mode)
    else:
        stream = ORIGINAL_SAMPLER(inst, cell.sim_params, int(seed))
    elapsed = time.perf_counter() - start
    return stream, BUILDER_NAMES[cell.arrival_mode], elapsed
