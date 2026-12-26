"""SimPy discrete-event Simulator for dynamic runs (Req 12).

The Simulator turns a static :class:`engine.Instance` into a dynamic run: it
pre-samples a full stream of arrival and cancellation :class:`engine.Event`
values, then replays that stream through a Method's dynamic handler in simulated
time, logging one :class:`engine.EventRecord` per event. Its output
(:class:`SimRun`) feeds :func:`engine.metrics.dynamic_metrics` (Req 6.5-6.8).

It lives in ``evaluation/`` (not ``engine/``), so unlike the engine it MAY import
SimPy and NumPy. It uses the engine's public API plus two documented engine
internals that are explicitly part of the dynamic contract: the
:class:`~engine.events.Event`/:class:`~engine.events.EventRecord` records (also
re-exported from :mod:`engine`) and the dynamic handlers / :class:`DynamicState`
from :mod:`engine.methods.dynamic_base` (design "Simulator", task 20.1). Arriving
players reuse this package's own :mod:`evaluation.generator` distribution
parameters (recovered from the Instance metadata) so arrivals look like the
scenario's initial population (Req 12.2).

Clock and time convention (Req 12.1, design "Simulator")
--------------------------------------------------------
The SimPy clock is in **minutes**. Simulated minute 0 corresponds to the UTC
instant ``H`` minutes before the earliest Game kickoff ``s_j`` in the Instance;
that instant, in Engine_Time seconds, is the run ``origin_s``::

    origin_s = min_j s_j  -  H * 60

Every event carries an integer Engine_Time ``time_s`` (Req 1.9); its simulated
minute is ``(time_s - origin_s) / 60``. The run ends at the latest kickoff::

    env.run(until=(max_j s_j - origin_s) / 60)

Determinism (Req 12.5, 12.7)
----------------------------
The entire event stream (arrival times, arriving-player attributes, cancellation
decisions, cancellation times) is sampled in :func:`sample_event_stream`
**before any Method runs**, from ``numpy.random.SeedSequence(seed).spawn(...)``
child streams -- one per draw category -- so it is independent of any Method's
own randomness and identical for every Method on a given seed (paired design,
Req 12.7). All continuous times are rounded to whole seconds once, at
pre-sampling, so every event has an integer Engine_Time before replay.

Only NumPy, SimPy, the standard library, the engine public API, and the two
documented dynamic internals are imported here (design "Simulator", Req 1.3).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace as dc_replace
from typing import Optional

import numpy as np
import simpy

from engine import (
    BASELINE_RULES,
    EPOCH,
    DynamicHandler,
    DynamicState,
    Event,
    EventRecord,
    Instance,
    Player,
    ValidationError,
    build_graph,
    check_dynamic_invariants,
    displacement_counts,
    first_viability_at_or_after,
    get_method,
    loss_units,
    make_baseline_handler,
    to_engine_time,
)
from evaluation import generator as gen

__all__ = [
    "SimParams",
    "SimFailure",
    "SimRun",
    "sample_event_stream",
    "run",
    "CANCEL_TIME_DISTS",
    "KIND_ORDER",
]

# Known cancellation-time distributions over [arrival, latest kickoff) (Req 12.3).
CANCEL_TIME_DISTS: tuple[str, ...] = ("uniform", "near_kickoff")

# Equal-time event ordering (Req 12.4): cancel first, then arriving games, then
# arriving players. A smaller value sorts earlier.
KIND_ORDER: dict[str, int] = {"cancel": 0, "arrive_game": 1, "arrive_player": 2}

_SECONDS_PER_DAY = 86_400


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SimParams:
    """Parameters of one dynamic simulation run (design "Simulator", Req 12).

    Fields:

    - ``arrival_rate_per_min`` -- the Poisson arrival rate lambda in arrivals per
      minute; must be finite and ``>= 0`` (Req 12.2, 12.9).
    - ``horizon_min`` -- the horizon ``H`` in minutes before the earliest
      kickoff at which simulated time 0 begins; must be finite and ``> 0`` (Req
      12.1, 12.9).
    - ``cancel_prob`` -- the per-Player cancellation probability ``p``; must be
      in ``[0, 1]`` (Req 12.3, 12.9).
    - ``cancel_time_dist`` -- the distribution used to draw a cancelling
      Player's cancellation time over ``[arrival, latest kickoff)``; one of
      :data:`CANCEL_TIME_DISTS` (Req 12.3).
    """

    arrival_rate_per_min: float
    horizon_min: float
    cancel_prob: float
    cancel_time_dist: str = "uniform"
    # v3 (Req 12.11): correlated-cancellation probability rho; 0 disables it.
    correlation_rho: float = 0.0


# ---------------------------------------------------------------------------
# Run output
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SimFailure:
    """A handler failure that stopped one Replication (Req 12.10).

    When a Method's dynamic handler raises, the Simulator stops that run and
    records the Method, seed, the offending :class:`Event`, the simulated time
    in minutes, and the exception text. Other Replications are unaffected; the
    Experiment_Runner writes this to the failures CSV (Req 16.6).
    """

    method_id: str
    seed: int
    event: Optional[Event]
    sim_time_min: Optional[float]
    error: str


@dataclass(frozen=True)
class SimRun:
    """The result of one dynamic simulation run (design "Simulator").

    Fields:

    - ``method_id`` / ``seed`` -- the Method and Replication seed this run used.
    - ``event_log`` -- the ordered :class:`EventRecord` sequence produced while
      replaying the pre-sampled stream, suitable for
      :func:`engine.metrics.dynamic_metrics` (Req 12.4, 6.5-6.8).
    - ``kickoff_formed`` -- per Game id, whether that Game was a Formed_Game
      (roster size ``n_j >= L_j``) at its frozen kickoff; this is the
      post-cancellation formation value of Req 6.7/12.8.
    - ``origin_s`` -- the run origin in Engine_Time (``earliest kickoff - H``);
      simulated minute of an Engine_Time ``t`` is ``(t - origin_s) / 60``.
    - ``final_assignment`` -- the Raw_Assignment at the end of the run as a
      frozenset of ``(player_id, game_id)`` pairs. With ``lambda = 0`` and
      ``p = 0`` this equals the static ``match`` Final_Assignment (Req 12.6).
    - ``failure`` -- a :class:`SimFailure` when a handler raised, else ``None``
      (Req 12.10). When set, ``event_log`` holds the records up to (not
      including) the failing event.
    - ``recovery_time_by_game`` -- per Game id, the Engine_Time of the first
      viability after that Game's latest cancellation loss (Req 6.6). Absent when the
      Game was not restored. This is one instant per Game, so it describes the latest
      loss only.
    - ``viability_instants_by_game`` -- per Game id, every viability record of that
      Game in event order, as ``(event index, Engine_Time)`` pairs (V3.5). A loss is
      resolved to the first record at or after it, so an earlier loss keeps its own
      repair. :func:`engine.metrics.dynamic_metrics` reads this field.
    - ``arriving_players`` -- the arriving Player objects the event stream
      introduced, in arrival order. With the Instance's initial Players they are
      every Player the run used, so ``final_assignment`` can be scored over all of
      them (Req 11.7).
    """

    method_id: str
    seed: int
    event_log: tuple[EventRecord, ...]
    kickoff_formed: dict[str, bool]
    origin_s: int
    final_assignment: frozenset
    recovery_time_by_game: dict[str, int] = field(default_factory=dict)
    viability_instants_by_game: dict[str, tuple] = field(default_factory=dict)
    failure: Optional[SimFailure] = None
    arriving_players: tuple[Player, ...] = ()


# ---------------------------------------------------------------------------
# Validation (Req 12.9) -- always before any scheduling.
# ---------------------------------------------------------------------------
def _is_finite_number(x: object) -> bool:
    if isinstance(x, bool):
        return False
    if not isinstance(x, (int, float)):
        return False
    return math.isfinite(float(x))


def _validate_params(params: SimParams) -> None:
    """Validate ``params`` before scheduling, naming the bad field (Req 12.9).

    Raises :class:`engine.ValidationError` collecting every failing check:
    ``lambda < 0``, ``H <= 0``, ``p`` outside ``[0, 1]``, or an unknown
    ``cancel_time_dist``.
    """
    failures: list[tuple[str, str, str]] = []
    e = "SimParams"

    lam = params.arrival_rate_per_min
    if not _is_finite_number(lam) or float(lam) < 0.0:
        failures.append(
            (e, "arrival_rate_per_min", "arrival rate lambda must be finite and >= 0")
        )
    h = params.horizon_min
    if not _is_finite_number(h) or float(h) <= 0.0:
        failures.append((e, "horizon_min", "horizon H must be finite and > 0"))
    p = params.cancel_prob
    if not _is_finite_number(p) or not (0.0 <= float(p) <= 1.0):
        failures.append((e, "cancel_prob", "cancellation probability p must be in [0, 1]"))
    rho = params.correlation_rho
    if not _is_finite_number(rho) or not (0.0 <= float(rho) <= 1.0):
        failures.append((e, "correlation_rho", "correlation rho must be in [0, 1]"))
    if params.cancel_time_dist not in CANCEL_TIME_DISTS:
        failures.append(
            (
                e,
                "cancel_time_dist",
                f"unknown cancel_time_dist {params.cancel_time_dist!r}; "
                f"valid: {list(CANCEL_TIME_DISTS)}",
            )
        )

    if failures:
        raise ValidationError(failures)


def _validate_instance(inst: Instance) -> None:
    """Ensure the Instance can host a run (needs at least one Game for a clock)."""
    if not isinstance(inst, Instance):
        raise ValidationError(
            [("Instance", "inst", f"expected an Instance, got {type(inst).__name__}")]
        )
    if len(inst.games) == 0:
        raise ValidationError(
            [("Instance", "games", "a simulation needs at least one Game for the clock")]
        )


def _validate_seed(seed: int) -> None:
    if type(seed) is not int or seed < 0:
        raise ValidationError(
            [("Simulator", "seed", "seed must be a non-negative integer")]
        )


# ---------------------------------------------------------------------------
# Clock helpers
# ---------------------------------------------------------------------------
def _kickoff_seconds(inst: Instance) -> dict[str, int]:
    """Engine_Time kickoff s_j per Game id (already-validated UTC datetimes)."""
    return {g.id: to_engine_time(g.start, g.id, "start") for g in inst.games}


def _origin_s(inst: Instance, params: SimParams) -> int:
    """Run origin in Engine_Time: earliest kickoff minus H minutes (Req 12.1)."""
    earliest = min(_kickoff_seconds(inst).values())
    return int(earliest) - int(round(float(params.horizon_min) * 60.0))


def _minute_of(time_s: int, origin_s: int) -> float:
    """Simulated minute of Engine_Time ``time_s`` relative to ``origin_s``."""
    return (int(time_s) - int(origin_s)) / 60.0


# ---------------------------------------------------------------------------
# Event-stream pre-sampling (Req 12.2, 12.3, 12.7) -- before any Method runs.
# ---------------------------------------------------------------------------
# Metadata for arriving players is stashed on the sampled stream object so the
# run step can materialize the arriving Player objects without re-sampling.
@dataclass(frozen=True)
class _ArrivingPlayer:
    """A pre-sampled arriving Player and its arrival time (Req 12.2)."""

    player: Player
    arrival_s: int


@dataclass(frozen=True)
class EventStream:
    """The full pre-sampled event stream for one (Instance, params, seed).

    Produced by :func:`sample_event_stream` before any Method runs (Req 12.7).
    ``events`` is the time-ordered, equal-time-tie-broken list fed to the
    dispatcher; ``arriving_players`` carries the materialized arriving Player
    objects (so the handler state can learn their eligibility edges on arrival);
    ``origin_s`` and ``latest_kickoff_s`` fix the clock.
    """

    events: tuple[Event, ...]
    arriving_players: dict[str, _ArrivingPlayer]
    origin_s: int
    latest_kickoff_s: int


def _sort_key(ev: Event) -> tuple[int, int, str]:
    """Ordering key for events: (time, kind_order, entity_id) (Req 12.4)."""
    return (int(ev.time_s), KIND_ORDER[ev.kind], ev.entity_id)


def _scenario_from_metadata(inst: Instance):
    """Recover the Generator ScenarioParams/AvailParams from Instance metadata.

    Returns ``(params, avail)`` or ``(None, None)`` when the Instance was not
    produced by :mod:`evaluation.generator` (then arriving-player attributes fall
    back to the Instance's own bounding box and a default availability window).
    """
    try:
        _seed, params = gen.params_from_metadata(inst.metadata)
    except (ValidationError, KeyError, TypeError):
        return None, None
    avail = params.availability
    if isinstance(avail, str):
        avail = gen.AVAILABILITY_PRESETS.get(avail)
    return params, avail


def _instance_bbox(inst: Instance) -> tuple[float, float, float, float]:
    """A fallback bbox from the Instance's own player/field coordinates."""
    lats = [p.lat for p in inst.players] + [g.lat for g in inst.games]
    lons = [p.lon for p in inst.players] + [g.lon for g in inst.games]
    if not lats:
        return (-90.0, -180.0, 90.0, 180.0)
    return (min(lats), min(lons), max(lats), max(lons))


def _sample_arrival_times(
    rng: np.random.Generator, lam: float, horizon_end_min: float
) -> list[float]:
    """Poisson arrival minutes in ``[0, horizon_end_min)`` (exp inter-arrivals).

    Draws exponential inter-arrival gaps with mean ``1/lambda`` until the clock
    passes ``horizon_end_min`` (Req 12.2). ``lambda = 0`` yields no arrivals.
    """
    if lam <= 0.0 or horizon_end_min <= 0.0:
        return []
    times: list[float] = []
    t = 0.0
    while True:
        gap = float(rng.exponential(1.0 / lam))
        t += gap
        if t >= horizon_end_min:
            break
        times.append(t)
    return times


def _sample_arriving_player(
    rng: np.random.Generator,
    pid: str,
    bbox: tuple[float, float, float, float],
    avail,
    arrival_s: int,
    origin_s: int,
    horizon_end_s: int,
) -> Player:
    """Draw one arriving Player's location and availability window (Req 12.2).

    Location is uniform in ``bbox`` (the Generator's simplest placement; the
    arriving stream is a background inflow, not a re-run of clustering). The
    availability window starts at or after the arrival instant and uses the
    scenario's availability-duration parameters when available, so arrivals look
    like the scenario population. The window is clamped to ``[arrival, +)`` with
    ``a < b`` guaranteed.
    """
    min_lat, min_lon, max_lat, max_lon = bbox
    lat = float(rng.uniform(min_lat, max_lat))
    lon = float(rng.uniform(min_lon, max_lon))

    if avail is not None:
        dur_lo = max(1.0, float(avail.mean_min) - float(avail.spread_min))
        dur_hi = float(avail.mean_min) + float(avail.spread_min)
    else:
        dur_lo, dur_hi = 60.0, 180.0
    dur_min = float(rng.uniform(dur_lo, dur_hi))

    start_s = int(arrival_s)
    end_s = start_s + max(60, int(round(dur_min * 60.0)))
    return Player(
        id=pid,
        lat=lat,
        lon=lon,
        avail_start=_utc(start_s),
        avail_end=_utc(end_s),
    )


def _utc(sec: int):
    """Aware UTC datetime for integer Engine_Time seconds (zero microseconds)."""
    from datetime import timedelta

    return EPOCH + timedelta(seconds=int(sec))


def _eligible_games(inst, arriving_players) -> dict:
    """Map each Player (initial or arriving) to ``(game_id, kickoff)`` pairs (v3).

    The pairs are the Games the Player has an Eligible_Edge to under ``inst.config``
    (distance within the radius and temporal compatibility at or above tau). Eligibility
    depends only on the Instance and the Config, never on the Method, so every Method
    still receives the same event stream (Req 12.7).
    """
    players = tuple(inst.players) + tuple(
        ap.player for ap in arriving_players.values()
    )
    full = Instance(
        players=players,
        games=tuple(inst.games),
        config=inst.config,
        metadata=inst.metadata,
    )
    graph = build_graph(full)
    kick = _kickoff_seconds(inst)
    out: dict = {}
    for e in range(int(graph.pi.size)):
        pid = graph.player_ids[int(graph.pi[e])]
        gid = graph.game_ids[int(graph.gj[e])]
        out.setdefault(pid, []).append((gid, int(kick[gid])))
    return out


def sample_event_stream(inst: Instance, params: SimParams, seed: int) -> EventStream:
    """Pre-sample the full event stream for ``(inst, params, seed)`` (Req 12.7).

    Validates ``params`` and the Instance *before* any sampling (Req 12.9), then
    draws, from independent ``SeedSequence(seed).spawn(...)`` child streams and
    in a fixed order, so the stream is deterministic and Method-independent:

    1. **arrivals** -- Poisson arrival minutes over ``[0, latest kickoff)`` from
       exponential inter-arrival gaps with mean ``1/lambda`` (Req 12.2);
    2. **attributes** -- each arriving Player's location and availability window,
       drawn with the Generator's distribution parameters for the Instance (Req
       12.2);
    3. **cancellations** -- for every Player (initial and arriving) an
       independent cancel decision with probability ``p`` and, for those
       selected, a cancellation time over ``[arrival, latest kickoff)`` (Req
       12.3).

    All continuous times are rounded to whole seconds (Engine_Time) here, before
    replay, so every :class:`Event` carries an integer ``time_s`` (Req 1.9). The
    returned :class:`EventStream`'s ``events`` are sorted by
    ``(time, kind_order, entity_id)`` (Req 12.4).
    """
    _validate_params(params)
    _validate_instance(inst)
    _validate_seed(seed)

    kickoffs = _kickoff_seconds(inst)
    origin_s = _origin_s(inst, params)
    latest_kickoff_s = int(max(kickoffs.values()))
    # Decision D5b (revised 2026-11-10): arrivals run over [origin, latest kickoff), so the
    # expected arrival count is lambda * (latest kickoff - origin) (Req 12.2). A cancelled Game
    # can then be refilled by a later arrival, not only by one that comes before the first game.
    horizon_end_min = _minute_of(latest_kickoff_s, origin_s)

    # Independent child streams, one per draw category (Req 12.2, 12.7).
    ss_arr, ss_attr, ss_cancel = np.random.SeedSequence(seed).spawn(3)
    rng_arr = np.random.default_rng(ss_arr)
    rng_attr = np.random.default_rng(ss_attr)
    rng_cancel = np.random.default_rng(ss_cancel)

    scenario, avail = _scenario_from_metadata(inst)
    bbox = scenario.bbox if scenario is not None else _instance_bbox(inst)

    # --- 1. arrival times (minutes -> whole Engine_Time seconds) ---
    lam = float(params.arrival_rate_per_min)
    arrival_mins = _sample_arrival_times(rng_arr, lam, horizon_end_min)

    # --- 2. arriving-player attributes (one draw per arrival, in order) ---
    arriving_players: dict[str, _ArrivingPlayer] = {}
    width = max(4, len(str(max(1, len(arrival_mins)))))
    arrival_events: list[Event] = []
    for k, minute in enumerate(arrival_mins):
        arrival_s = origin_s + int(round(minute * 60.0))
        # Keep arrivals strictly inside [origin, latest kickoff) (D5b revised, Req 12.2).
        if arrival_s >= latest_kickoff_s:
            continue
        pid = f"arr{k:0{width}d}"
        player = _sample_arriving_player(
            rng_attr, pid, bbox, avail, arrival_s, origin_s, latest_kickoff_s
        )
        arriving_players[pid] = _ArrivingPlayer(player=player, arrival_s=arrival_s)
        arrival_events.append(Event(time_s=arrival_s, kind="arrive_player", entity_id=pid))

    # --- 3. cancellation decisions and times for every Player ---
    # Deterministic order: initial Players (sorted by id) then arriving Players
    # (sorted by id), so the cancel RNG is consumed in a fixed sequence.
    p = float(params.cancel_prob)
    rho = float(params.correlation_rho)
    arrival_of: dict[str, int] = {pl.id: int(origin_s) for pl in inst.players}
    for pid, ap in arriving_players.items():
        arrival_of[pid] = int(ap.arrival_s)
    # Eligible Games per Player, built only when a setting needs them, so the
    # default uniform, uncorrelated stream does no extra work.
    needs_eligibility = params.cancel_time_dist == "near_kickoff" or rho > 0.0
    eligible = _eligible_games(inst, arriving_players) if needs_eligibility else {}
    cancel_time: dict[str, int] = {}

    def _window(pid: str) -> tuple[int, int]:
        """Cancellation window [lo, hi) for ``pid`` (Req 12.3, v3 near_kickoff)."""
        arrival = arrival_of[pid]
        if params.cancel_time_dist == "near_kickoff":
            later = [k for (_gid, k) in eligible.get(pid, ()) if k > arrival]
            if later:
                k_i = min(later)
                return max(arrival, k_i - 3600), k_i
        # No eligible Game ahead of the Player: keep the uniform window, so the
        # set of cancelling Players does not change, only the timing does.
        return arrival, int(latest_kickoff_s)

    def _maybe_cancel(pid: str) -> None:
        decide = float(rng_cancel.random())
        if decide >= p:
            return
        lo_s, hi_s = _window(pid)
        if hi_s <= lo_s:
            return
        frac = float(rng_cancel.random())  # uniform [0, 1)
        t_s = lo_s + int(round(frac * (hi_s - lo_s)))
        t_s = min(max(t_s, lo_s), hi_s - 1)
        cancel_time[pid] = t_s

    for pl in sorted(inst.players, key=lambda x: x.id):
        _maybe_cancel(pl.id)
    for pid in sorted(arriving_players):
        _maybe_cancel(pid)

    # v3 (Req 12.11): correlated shocks. Each Game is shocked with probability rho.
    # A shocked Game's eligible Players who arrived before its kickoff cancel with
    # probability 0.5, at a time in the 60 minutes before that kickoff. A Player keeps
    # the earlier of their own cancellation and any shock-induced one.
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

    cancel_events: list[Event] = [
        Event(time_s=t_s, kind="cancel", entity_id=pid)
        for pid, t_s in cancel_time.items()
    ]

    events = sorted(arrival_events + cancel_events, key=_sort_key)
    return EventStream(
        events=tuple(events),
        arriving_players=arriving_players,
        origin_s=origin_s,
        latest_kickoff_s=latest_kickoff_s,
    )


# ---------------------------------------------------------------------------
# Handler resolution
# ---------------------------------------------------------------------------
def _resolve_handler(method_id: str, config) -> DynamicHandler:
    """Return the dynamic handler for ``method_id`` and ``config`` (Req 12.7).

    Baselines ``B1``-``B4`` use :func:`make_baseline_handler`. The Proposed
    method and its dynamic ablations use the Proposed_Dynamic handler, imported
    lazily from :mod:`engine.methods.proposed_dynamic`. The ``config`` is the
    single source of the dynamic ablation flags: the factory
    :func:`~engine.methods.proposed_dynamic.make_dynamic_handler` maps the
    method-id suffix (``"Proposed-no_recovery"`` / ``"Proposed-no_churn_penalty"``)
    into ``config.ablation`` and reads the flags from there, so ``no_recovery``
    and ``no_churn_penalty`` (γ = 0) are set correctly for each id (Req 11.9,
    11.10). ``B5`` has no streaming handler (Req 12.7).

    S9 combined recovery ids are resolved first by the narrow R11.13 adapter.
    ``resolve_handler`` returns ``None`` for every non-S9 id, so the v3
    baseline/B5/Proposed/unknown-id branches below remain unchanged.
    """
    from engine.methods.s9_recovery_dispatch import resolve_handler

    s9_handler = resolve_handler(method_id, config)
    if s9_handler is not None:
        return s9_handler
    if method_id in BASELINE_RULES:
        return make_baseline_handler(method_id)
    if method_id == "B5":
        raise ValidationError(
            [("Simulator", "method_id", "B5 (exact solver) has no dynamic handler")]
        )
    if method_id == "Proposed" or method_id.startswith("Proposed-"):
        try:
            from engine.methods import proposed_dynamic
        except ImportError as exc:  # engine module unavailable
            raise ValidationError(
                [
                    (
                        "Simulator",
                        "method_id",
                        f"Proposed_Dynamic handler not available for {method_id!r}: {exc}",
                    )
                ]
            ) from exc
        try:
            return proposed_dynamic.make_dynamic_handler(method_id, config)
        except ValueError as exc:
            # A "Proposed-"-prefixed id that is not a dynamic variant (e.g. a
            # static-ablation id) has no streaming handler of its own (Req 12.7).
            raise ValidationError(
                [("Simulator", "method_id", str(exc))]
            ) from exc
    raise ValidationError(
        [("Simulator", "method_id", f"unknown method id {method_id!r}")]
    )


# ---------------------------------------------------------------------------
# Static match at time 0
# ---------------------------------------------------------------------------
def _static_assignment(inst: Instance, method_id: str) -> set:
    """Run the Method's static ``match`` at time 0, returning its Raw_Assignment.

    The static assignment is the starting Raw_Assignment the dynamic handler
    then mutates (design "Simulator"). With ``lambda = 0`` and ``p = 0`` no event
    fires, so the end-of-run assignment equals this one (Req 12.6). ``match``
    validates the Instance and builds the graph internally; we read ``.raw``.
    """
    match = get_method(method_id)
    result = match(inst.players, inst.games, inst.config)
    return {(pid, gid) for pid, gid in result.raw}


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------
def run(inst: Instance, params: SimParams, seed: int, method_id: str) -> SimRun:
    """Simulate one dynamic Replication for ``method_id`` (Req 12.1-12.10).

    Steps:

    1. Validate ``params`` and the Instance *before* scheduling (Req 12.9).
    2. Pre-sample the full event stream (Req 12.7) via
       :func:`sample_event_stream`.
    3. Run the Method's static ``match`` at simulated time 0 to seed the
       Raw_Assignment (Req 12.6).
    4. Replay the stream through a single SimPy dispatcher process in
       ``(time, kind_order, entity_id)`` order (Req 12.4), applying each event
       with the Method's dynamic handler and logging an :class:`EventRecord`.
    5. Freeze each Game's roster at its kickoff and record its Formed_Game status
       (Req 12.8); a frozen Game rejects any later assignment change.
    6. End at the latest kickoff (Req 12.1). A handler exception stops only this
       run and is returned as a :class:`SimFailure` (Req 12.10).

    Returns a :class:`SimRun` whose ``event_log`` and ``kickoff_formed`` feed
    :func:`engine.metrics.dynamic_metrics`.
    """
    _validate_params(params)
    _validate_instance(inst)
    _validate_seed(seed)

    stream = sample_event_stream(inst, params, seed)
    origin_s = stream.origin_s
    latest_kickoff_s = stream.latest_kickoff_s
    end_min = _minute_of(latest_kickoff_s, origin_s)

    kickoffs = _kickoff_seconds(inst)
    min_players = {g.id: int(g.min_players) for g in inst.games}

    # The Instance the handler state sees must include arriving players so their
    # eligibility edges exist when they arrive. We build an augmented Instance
    # with the initial + all arriving players (same games/config), then build its
    # graph once. Arriving players have no assignment until their arrival event
    # fires: the arrival times set on the state below keep the handler from adding
    # them earlier (v3 A28). A cancellation/arrival only ever references ids in
    # this graph.
    all_players = list(inst.players) + [
        ap.player for ap in stream.arriving_players.values()
    ]
    sim_inst = Instance(
        players=tuple(all_players),
        games=inst.games,
        config=inst.config,
        metadata=inst.metadata,
    )
    graph = build_graph(sim_inst)

    # Static assignment at time 0 (on the ORIGINAL initial players only, Req
    # 12.6). Arriving players are not present at time 0.
    try:
        assignment = _static_assignment(inst, method_id)
        handler = _resolve_handler(method_id, inst.config)
    except ValidationError as exc:
        # A static/handler validation error is a run-level failure (not a
        # handler exception mid-stream): report it and leave the run empty.
        return SimRun(
            method_id=method_id,
            seed=seed,
            event_log=(),
            kickoff_formed={},
            origin_s=origin_s,
            final_assignment=frozenset(),
            arriving_players=tuple(ap.player for ap in stream.arriving_players.values()),
            failure=SimFailure(
                method_id=method_id,
                seed=seed,
                event=None,
                sim_time_min=None,
                error=f"{type(exc).__name__}: {exc}",
            ),
        )

    # Engine_Time arrival per Player (v3 A28, Req 11.3, 11.14): initial Players are
    # present from the start (0); each arriving Player arrives at its arrival_s.
    arrival_s = {pl.id: 0 for pl in inst.players}
    arrival_s.update(
        {pid: ap.arrival_s for pid, ap in stream.arriving_players.items()}
    )
    state = DynamicState(
        instance=sim_inst, graph=graph, assignment=assignment, arrival_s=arrival_s
    )

    event_log: list[EventRecord] = []
    kickoff_formed: dict[str, bool] = {}
    frozen_games: set[str] = set()
    failure: dict[str, Optional[SimFailure]] = {"value": None}

    # Viability bookkeeping (Req 6.6, 20.2; V3.5). ``viability_by_game`` keeps, for
    # each Game, every instant at which it became viable after an event, in event
    # order, as (event index, Engine_Time). ``latest_loss_index`` holds the event
    # index of each Game's most recent loss. A recovery instant is the first viability
    # record at or after the loss (first_viability_at_or_after), so a later loss never
    # overwrites or clears the repair of an earlier one. The pending->arrival path is
    # covered too, because the record is written by the event that restores viability.
    viability_by_game: dict[str, list[tuple[int, int]]] = {}
    latest_loss_index: dict[str, int] = {}

    # Kickoff instants to freeze, in ascending (time, game_id) order. Freezing a
    # Game records its Formed_Game status (n_j >= L_j) and rejects later changes
    # (Req 12.8); the dispatcher refuses to apply any event whose only effect
    # would touch a frozen Game by snapshotting rosters at freeze time.
    kickoff_order = sorted(kickoffs.items(), key=lambda kv: (kv[1], kv[0]))

    def _freeze_game(gid: str) -> None:
        n_j = state.roster_size(gid)
        kickoff_formed[gid] = n_j >= min_players[gid]
        frozen_games.add(gid)

    def _dispatcher(env: "simpy.Environment"):
        """Single dispatcher: interleaves kickoff freezes and handler events.

        Both kickoffs and events are pre-ordered by Engine_Time; the dispatcher
        advances the SimPy clock with ``env.timeout`` between successive instants
        and processes whichever is due, so ordering never depends on SimPy's
        internal queue (Req 12.4, 12.5). A kickoff due at the same Engine_Time as
        an event is frozen first (so the event cannot change an already-kicked
        game), matching the "freeze at s_j, reject later change" rule (Req 12.8).
        """
        ei = 0  # index into stream.events
        ki = 0  # index into kickoff_order
        events = stream.events

        while ei < len(events) or ki < len(kickoff_order):
            next_event_s = events[ei].time_s if ei < len(events) else None
            next_kick_s = kickoff_order[ki][1] if ki < len(kickoff_order) else None

            # Decide the next instant: kickoffs win ties with events at the same
            # Engine_Time (freeze before applying a same-time event).
            if next_kick_s is None:
                due_s = next_event_s
                do_kick = False
            elif next_event_s is None:
                due_s = next_kick_s
                do_kick = True
            elif next_kick_s <= next_event_s:
                due_s = next_kick_s
                do_kick = True
            else:
                due_s = next_event_s
                do_kick = False

            target_min = _minute_of(int(due_s), origin_s)
            delta = target_min - env.now
            if delta > 0:
                yield env.timeout(delta)

            if do_kick:
                _freeze_game(kickoff_order[ki][0])
                ki += 1
                continue

            ev = events[ei]
            ei += 1
            try:
                rec = _apply_event(ev)
            except Exception as exc:  # noqa: BLE001 -- isolate per Replication (Req 12.10)
                failure["value"] = SimFailure(
                    method_id=method_id,
                    seed=seed,
                    event=ev,
                    sim_time_min=_minute_of(ev.time_s, origin_s),
                    error=f"{type(exc).__name__}: {exc}",
                )
                return
            event_log.append(rec)

    def _apply_event(ev: Event) -> EventRecord:
        """Apply one event via the handler, honoring the kickoff freeze (Req 12.8).

        The handler mutates ``state.assignment`` in place and returns an
        :class:`EventRecord`. After the handler runs, any added/removed pair that
        touches a frozen Game is a rejected change: we roll back those pairs and
        re-mark the record as a no-op on frozen Games. Because kickoffs are
        processed before equal-time events and strictly-earlier events run before
        a Game freezes, this rollback is a defensive guard that normally does
        nothing.
        """
        before = set(state.assignment)
        _t0 = time.perf_counter()
        rec = handler.handle(state, ev)
        _wall = time.perf_counter() - _t0

        # Reject any change to a frozen Game (Req 12.8): undo pairs touching a
        # frozen game and restore the pre-event membership for those games.
        touched_frozen = {
            (pid, gid)
            for (pid, gid) in (set(rec.added) | set(rec.removed))
            if gid in frozen_games
        }
        if touched_frozen:
            frozen_ids = {gid for (_pid, gid) in touched_frozen}
            # Restore every pair of each frozen game to its pre-event state.
            state.assignment -= {
                (pid, gid) for (pid, gid) in state.assignment if gid in frozen_ids
            }
            state.assignment |= {
                (pid, gid) for (pid, gid) in before if gid in frozen_ids
            }

        # v3 (Req 6.8, 20.2, 20.3): counts and wall-clock for every Method, from
        # one definition (engine.events.displacement_counts).
        _churn, _reass, _recruits = displacement_counts(
            before,
            set(state.assignment),
            exclude=ev.entity_id if ev.kind == "cancel" else None,
        )
        rec = dc_replace(
            rec, churn=_churn, reassignments=_reass, recruits=_recruits, wall_s=_wall
        )
        # Req 11.14: executable invariants after every handler call (v3).
        check_dynamic_invariants(state, int(ev.time_s), rec.added, rec.removed)

        # Viability bookkeeping (Req 6.6, 20.2; V3.5), computed on the true post-event,
        # post-freeze state. A Game is viable when n_j >= L_j. This event writes a
        # viability record for a Game that is viable after it and either dipped below
        # L_j during this event (a loss unit with n_before >= L_j and n_after < L_j),
        # or was below L_j before it. ``event_index`` is this event's position in the
        # log, so records and losses share one order. Frozen Games are skipped: their
        # rosters cannot change after kickoff (Req 12.8).
        event_index = len(event_log)
        dipped: set[str] = set()
        if rec.accepted and rec.event.kind == "cancel":
            # v3: every Game the cancelling Player held is tracked (Req 11.1).
            for unit in loss_units(rec):
                gid = unit.affected_game
                if gid is None or unit.n_before is None or unit.n_after is None:
                    continue
                lo = min_players.get(gid, 0)
                if unit.n_before >= lo and unit.n_after < lo:
                    dipped.add(gid)
                    latest_loss_index[gid] = event_index
        # Only a Game whose roster grew in this event can become viable through it.
        added_games = {gid for (_pid, gid) in rec.added}
        for gid in sorted(dipped | added_games):
            if gid in frozen_games:
                continue
            lo = min_players.get(gid, 0)
            if state.roster_size(gid) < lo:
                continue
            was_viable = sum(1 for (_pid, g) in before if g == gid) >= lo
            if gid in dipped or not was_viable:
                viability_by_game.setdefault(gid, []).append(
                    (event_index, int(ev.time_s))
                )
        return rec

    env = simpy.Environment(initial_time=0)
    env.process(_dispatcher(env))
    env.run(until=end_min if end_min > 0 else None)

    # After the run clock reaches the latest kickoff, freeze any games whose
    # kickoff equals the end instant but were not reached inside the loop (the
    # loop processes instants strictly up to end_min via env.run(until)).
    for gid, k_s in kickoff_order:
        if gid not in frozen_games:
            _freeze_game(gid)

    # Single instant per Game (SimRun.recovery_time_by_game): the first viability
    # record at or after the Game's latest loss. This is the same value the older
    # setdefault/pop bookkeeping gave, and it describes that latest loss only.
    recovery_time_by_game: dict[str, int] = {}
    for gid, loss_idx in latest_loss_index.items():
        instant = first_viability_at_or_after(viability_by_game.get(gid, ()), loss_idx)
        if instant is not None:
            recovery_time_by_game[gid] = instant
    viability_instants_by_game = {
        gid: tuple(records) for gid, records in viability_by_game.items()
    }

    return SimRun(
        method_id=method_id,
        seed=seed,
        event_log=tuple(event_log),
        kickoff_formed=kickoff_formed,
        origin_s=origin_s,
        final_assignment=frozenset(state.assignment),
        recovery_time_by_game=recovery_time_by_game,
        viability_instants_by_game=viability_instants_by_game,
        failure=failure["value"],
        arriving_players=tuple(ap.player for ap in stream.arriving_players.values()),
    )
